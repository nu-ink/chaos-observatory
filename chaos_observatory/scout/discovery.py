"""Explicit seeds and bounded HTML/OPML discovery, never a general crawler."""

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urljoin, urlsplit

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
ANCHOR_FEED_MIME = FEED_MIME - {"application/xml", "text/xml"}
FEED_SEGMENTS = frozenset({"feed", "feeds", "rss", "atom"})
FEED_QUERY_VALUES = frozenset({"rss", "rss2", "rss1", "rss0.92", "atom"})


def _feed_label(label):
    label = " ".join(label.lower().split())
    return bool(
        re.fullmatch(r"(?:rss|atom)(?:\s*2(?:\.0)?)?", label)
        or re.search(r"\b(?:rss|atom)\s+feeds?\b", label)
        or re.search(r"\bsubscribe\s+(?:via|to)\s+(?:rss|atom)\b", label)
    )


class FeedLinks(HTMLParser):
    def __init__(
        self,
        base_url,
        *,
        max_links=50,
        approved_domains=(),
        collect_anchors=True,
        priority_urls=(),
    ):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.document_url = canonical_url(base_url)
        self.approved_domains = set(approved_domains) or {
            urlsplit(self.document_url).hostname
        }
        # Separate bounded stores let metadata win even when anchors appear first.
        # One extra unique URL is sufficient to signal campaign truncation.
        self.max_links = max_links + 1
        self.collect_anchors = collect_anchors
        self.priority_urls = set(priority_urls)
        self._metadata = {}
        self._anchors = {}
        self.duplicate_links = 0
        self._anchor = None
        self.base_seen = False

    @property
    def links(self):
        return list(self._metadata)

    @property
    def anchors(self):
        return list(self._anchors)

    def _resolve(self, href):
        if not href or not href.strip() or href.lstrip().startswith("#"):
            return None
        # urljoin strips some control characters; reject them before resolution.
        if any(ord(char) < 33 or ord(char) == 127 for char in href):
            return None
        try:
            return canonical_url(urljoin(self.base_url, href))
        except (ScoutError, ValueError):
            return None

    def _record(self, url, *, anchor=False):
        store = self._anchors if anchor else self._metadata
        if url in store:
            self.duplicate_links += 1
        elif len(store) < self.max_links or (
            anchor and (url in self._metadata or url in self.priority_urls)
        ):
            store[url] = None

    def _finish_anchor(self):
        if self._anchor:
            url, labels, text = self._anchor
            if any(_feed_label(label) for label in [*labels, text]):
                self._record(url, anchor=True)
        self._anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "base" and not self.base_seen and attrs.get("href"):
            resolved = self._resolve(attrs["href"])
            if resolved:
                self.base_url = resolved
                self.base_seen = True
        if (
            tag == "link"
            and "alternate" in (attrs.get("rel") or "").lower().split()
            and (attrs.get("type") or "").lower().split(";", 1)[0] in FEED_MIME
            and attrs.get("href")
        ):
            resolved = self._resolve(attrs["href"])
            if resolved:
                self._record(resolved)
        if tag == "a" and self.collect_anchors:
            self._finish_anchor()
            url = self._resolve(attrs.get("href"))
            if (
                not url
                or url == self.document_url
                or urlsplit(url).hostname not in self.approved_domains
            ):
                return
            parts = urlsplit(url)
            path = parts.path.lower()
            mime = (attrs.get("type") or "").lower().split(";", 1)[0].strip()
            strong = (
                bool(FEED_SEGMENTS.intersection(path.split("/")))
                or path.endswith((".rss", ".atom"))
                or mime in ANCHOR_FEED_MIME
                or any(
                    key.lower() == "feed" and value.lower() in FEED_QUERY_VALUES
                    for key, value in parse_qsl(parts.query)
                )
            )
            if strong:
                self._record(url, anchor=True)
            else:
                self._anchor = (
                    url,
                    [(attrs.get(key) or "")[:512] for key in ("title", "aria-label")],
                    "",
                )

    def handle_data(self, data):
        if self._anchor:
            url, labels, text = self._anchor
            self._anchor = (url, labels, (text + data)[:512])

    def handle_endtag(self, tag):
        if tag == "a":
            self._finish_anchor()

    def close(self):
        super().close()
        self._finish_anchor()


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
    approved_domains = set(config["approved_domains"]) | {
        urlsplit(canonical_url(seed["url"])).hostname
        for seed in seeds
        if seed.get("approved")
    }
    summary = {
        "approved_seeds": 0,
        "publisher_pages_examined": 0,
        "publisher_pages_succeeded": 0,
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
        anchors = []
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
                summary["publisher_pages_succeeded"] += 1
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
                    options = {
                        "max_links": config["max_candidates_per_campaign"],
                        "approved_domains": approved_domains,
                    }
                    try:
                        html = response.body.decode("utf-8", errors="replace")
                        # A metadata-only pass prevents earlier anchor truncation
                        # from losing evidence for a later metadata declaration.
                        metadata = FeedLinks(
                            response.url, collect_anchors=False, **options
                        )
                        metadata.feed(html)
                        metadata.close()
                        parser = FeedLinks(
                            response.url,
                            priority_urls=metadata.links
                            + [row.feed_url for row in found.values()],
                            **options,
                        )
                        parser.feed(html)
                        parser.close()
                    except AssertionError:
                        raise ScoutError("malformed_publisher_html") from None
                    urls = parser.links
                    anchors = parser.anchors
                    summary["duplicate_discoveries"] += parser.duplicate_links
                    method = "html_autodiscovery"
                    if not urls and not anchors:
                        summary["errors"].append({"reason": "no_feed_declarations"})
                for path in config["conventional_paths"]:
                    # Only explicit publisher seeds can authorize these bounded probes.
                    conventional.append(urljoin(seed["url"], path))
            except ScoutError as error:
                record = {"reason": error.code}
                if error.code == "publisher_page_http_failure":
                    record["http_status"] = response.status
                summary["errors"].append(record)
                continue
        for url, discovery_method in (
            [(url, method) for url in urls]
            + [(url, "html_anchor") for url in anchors]
            + [(url, "conventional_path_probe") for url in conventional]
        ):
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
                existing = found[result.candidate_id]
                if result.discovery_provenance[0] not in existing.discovery_provenance:
                    existing.discovery_provenance.extend(result.discovery_provenance)
            elif len(found) >= config["max_candidates_per_campaign"]:
                summary["candidate_limit_reached"] = True
            else:
                found[result.candidate_id] = result
    return list(found.values()), summary
