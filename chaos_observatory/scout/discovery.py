"""Explicit seeds and bounded HTML/OPML discovery, never a general crawler."""

import hashlib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import yaml

from .deduplication import canonical_url
from .models import Candidate, ScoutError, stable_id, utc_stamp
from .validation import FEED_TYPES, safe_xml

FEED_MIME = frozenset(
    {
        "application/rss+xml",
        "application/atom+xml",
        "application/rdf+xml",
        "application/xml",
        "text/xml",
    }
)


class FeedLinks(HTMLParser):
    def __init__(self, base_url):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.links = []
        self.base_seen = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "base" and not self.base_seen and attrs.get("href"):
            try:
                self.base_url = canonical_url(urljoin(self.base_url, attrs["href"]))
                self.base_seen = True
            except ScoutError:
                pass
        if (
            tag == "link"
            and "alternate" in (attrs.get("rel") or "").lower().split()
            and (attrs.get("type") or "").lower().split(";", 1)[0] in FEED_MIME
            and attrs.get("href")
        ):
            try:
                self.links.append(canonical_url(urljoin(self.base_url, attrs["href"])))
            except ScoutError:
                pass


def candidate(
    url: str, method: str, seed: str, now, *, classifications=None
) -> Candidate:
    canonical = canonical_url(url)
    domain = urlsplit(canonical).hostname
    result = Candidate(
        stable_id("feed", canonical),
        stable_id("domain-group", domain),
        domain,
        canonical,
        canonical,
        method,
        seed,
        utc_stamp(now),
    )
    for key, evidence in (classifications or {}).items():
        if (
            key
            not in {
                "region",
                "category",
                "country",
                "language",
                "subcategory",
                "ownership_group",
                "publisher_name",
            }
            or not isinstance(evidence, dict)
            or not evidence.get("provenance")
            or not isinstance(evidence.get("value"), str)
        ):
            raise ScoutError("classification_requires_provenance")
        result.classifications[key] = {**evidence, "recorded_at_utc": utc_stamp(now)}
        setattr(result, key, evidence["value"])
    result.discovery_provenance = [
        {
            "method": method,
            "seed": seed,
            "discovered_at_utc": utc_stamp(now),
            "classifications": result.classifications,
        }
    ]
    return result


def load_seeds(path: Path, *, max_bytes=5_242_880) -> list[dict]:
    if path.stat().st_size > max_bytes:
        raise ScoutError("seed_file_limit")
    body = path.read_bytes()
    if path.suffix.lower() == ".opml":
        root = safe_xml(body)
        if root.tag.lower() != "opml":
            raise ScoutError("invalid_opml")
        seeds = [
            {
                "url": node.attrib["xmlUrl"],
                "kind": "feed",
                "approved": True,
                "method": "opml",
            }
            for node in root.iter("outline")
            if node.attrib.get("xmlUrl")
        ]
    elif path.suffix.lower() in {".yaml", ".yml", ".json"}:
        try:
            parsed = yaml.safe_load(body)
        except yaml.YAMLError:
            raise ScoutError("invalid_seed_file") from None
        seeds = parsed.get("seeds", []) if isinstance(parsed, dict) else parsed
    else:
        seeds = [
            {
                "url": line.strip(),
                "kind": "feed",
                "approved": True,
                "method": "url_list",
            }
            for line in body.decode("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not isinstance(seeds, list):
        raise ScoutError("invalid_seed_file")
    unique = {}
    input_provenance = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    for seed in seeds:
        if not isinstance(seed, dict) or seed.get("kind", "page") not in {
            "page",
            "feed",
        }:
            raise ScoutError("invalid_seed")
        url = canonical_url(seed.get("url"))
        if type(seed.get("approved", False)) is not bool:
            raise ScoutError("invalid_seed_approval")
        unique.setdefault(
            url, {**seed, "url": url, "input_provenance": input_provenance}
        )
    return list(unique.values())


def discover(seeds: list[dict], fetcher, config, now) -> tuple[list[Candidate], dict]:
    found = {}
    summary = {
        "approved_seeds": 0,
        "publisher_pages_examined": 0,
        "errors": [],
        "candidate_limit_reached": False,
        "duplicate_discoveries": 0,
        "seeds_deferred": max(0, len(seeds) - config["max_candidates_per_campaign"]),
    }
    for seed in seeds[: config["max_candidates_per_campaign"]]:
        if not seed.get("approved"):
            summary["errors"].append({"reason": "seed_not_approved"})
            continue
        summary["approved_seeds"] += 1
        urls = []
        conventional = []
        method = seed.get("method", "direct_submission")
        if seed.get("kind", "page") == "feed":
            urls = [seed["url"]]
        else:
            try:
                response = fetcher.fetch(seed["url"], purpose="page")
                summary["publisher_pages_examined"] += 1
                if response.status != 200:
                    raise ScoutError("publisher_page_http_failure")
                try:
                    root = safe_xml(response.body)
                    direct_feed = root.tag in FEED_TYPES
                except ScoutError:
                    direct_feed = False
                if direct_feed:
                    urls = [response.url]
                    method = "direct_feed_detected"
                else:
                    content_type = response.headers.get("content-type", "").lower()
                    if "html" not in content_type:
                        raise ScoutError("unsupported_publisher_page")
                    parser = FeedLinks(response.url)
                    try:
                        parser.feed(response.body.decode("utf-8", errors="replace"))
                        parser.close()
                    except AssertionError:
                        raise ScoutError("malformed_publisher_html") from None
                    urls = parser.links
                    method = "html_autodiscovery"
                    if not urls:
                        summary["errors"].append({"reason": "no_feed_declarations"})
                for path in config["conventional_paths"]:
                    # Only explicit publisher seeds can authorize these bounded probes.
                    conventional.append(urljoin(seed["url"], path))
            except ScoutError as error:
                summary["errors"].append({"reason": error.code})
                continue
        for url, discovery_method in [(url, method) for url in urls] + [
            (url, "conventional_path_probe") for url in conventional
        ]:
            if len(found) >= config["max_candidates_per_campaign"]:
                summary["candidate_limit_reached"] = True
                break
            result = candidate(
                url,
                discovery_method,
                seed["url"],
                now,
                classifications=seed.get("classifications"),
            )
            if seed.get("input_provenance"):
                result.discovery_provenance[0]["input_provenance"] = seed[
                    "input_provenance"
                ]
            if result.candidate_id in found:
                summary["duplicate_discoveries"] += 1
                found[result.candidate_id].discovery_provenance.extend(
                    result.discovery_provenance
                )
            else:
                found[result.candidate_id] = result
    return list(found.values()), summary
