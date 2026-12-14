"""Bounded feed inspection; observations are not publisher credibility claims."""

import calendar
import hashlib
import html
import re
import statistics
import unicodedata
from datetime import datetime, timezone

import feedparser
from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from .deduplication import canonical_url
from .models import ScoutError, stable_id, utc_stamp

FEED_TYPES = {
    "rss": "RSS 2.0",
    "{http://www.w3.org/2005/Atom}feed": "Atom 1.0",
    "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF": "RSS 1.0/RDF",
}
_MARKUP = re.compile(r"<[^<>]*>")
_ENTITY = re.compile(r"&(?:#[xX]?[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
_URL = re.compile(r"https?://", re.IGNORECASE)


def safe_xml(body: bytes):
    # Reject declarations even in UTF-16/32, before either XML parser sees them.
    scan = body.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in scan or b"<!ENTITY" in scan:
        raise ScoutError("unsafe_xml_declaration")
    try:
        return ET.fromstring(
            body, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except DefusedXmlException:
        raise ScoutError("unsafe_xml_declaration") from None
    except (ET.ParseError, ValueError):
        raise ScoutError("malformed_xml") from None


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _article_url(value):
    try:
        return canonical_url(value) if value else None
    except ScoutError:
        return None


def inspect_feed(response, config, now: datetime, *, cached=None) -> dict:
    status = response.status
    base = {
        "valid": False,
        "state": "temporary_failure",
        "http_status": status,
        "documents": [],
        "reason_codes": [],
        "resolved_feed_url": response.url,
    }
    if len(response.body) > config["max_response_bytes"]:
        return {**base, "reason_codes": ["decompressed_response_limit"]}
    if status == 304:
        if cached and cached.get("valid"):
            return {
                **cached,
                "documents": [],
                "state": "not_modified",
                "http_status": 304,
                "resolved_feed_url": cached.get("resolved_feed_url", response.url),
            }
        return {**base, "reason_codes": ["not_modified_without_cached_evidence"]}
    if status != 200:
        state = (
            "rate_limited"
            if status == 429
            else "http_permanent" if 400 <= status < 500 else "temporary_failure"
        )
        return {**base, "state": state, "reason_codes": [state]}
    try:
        root = safe_xml(response.body)
    except ScoutError as error:
        return {**base, "state": "malformed", "reason_codes": [error.code]}
    if root.tag not in FEED_TYPES:
        return {
            **base,
            "state": "unsupported_content",
            "reason_codes": ["not_rss_or_atom"],
        }
    if root.tag == "rss" and root.find("channel") is None:
        return {**base, "state": "malformed", "reason_codes": ["rss_channel_missing"]}
    if (
        root.tag.endswith("RDF")
        and root.find("{http://purl.org/rss/1.0/}channel") is None
    ):
        return {**base, "state": "malformed", "reason_codes": ["rdf_channel_missing"]}
    parsed = feedparser.parse(response.body, resolve_relative_uris=False)
    documents = []
    timestamps = []
    identities = 0
    available = 0
    clean_values = []
    contamination = {"markup": 0, "entities": 0, "urls": 0}
    sample = parsed.entries[: config["max_entries_per_feed"]]
    for entry in sample:
        title = _text(entry.get("title"))
        content = entry.get("content", [])
        raw = (
            "\n".join(
                _text(part.get("value")) for part in content if isinstance(part, dict)
            )
            if isinstance(content, list)
            else ""
        )
        raw = raw or _text(entry.get("summary")) or _text(entry.get("description"))
        indicators = [bool(pattern.search(raw)) for pattern in (_MARKUP, _ENTITY, _URL)]
        for key, present in zip(contamination, indicators, strict=True):
            contamination[key] += int(present)
        visible = " ".join(
            unicodedata.normalize("NFC", html.unescape(_MARKUP.sub(" ", raw))).split()
        )
        available += int(bool(visible))
        clean_values.append((1 / (1 + sum(indicators))) if visible else 0)
        fingerprint = None
        if visible:
            limit = config["fingerprinting"]["maximum_text_characters"]
            content_key = unicodedata.normalize(
                "NFC", title + "\n" + visible
            ).casefold()[:limit]
            fingerprint = hashlib.sha256(content_key.encode("utf-8")).hexdigest()
        guid = _text(entry.get("id")) or _text(entry.get("guid"))
        url = _article_url(entry.get("link"))
        enclosure = next(
            (
                _article_url(value.get("href"))
                for value in entry.get("enclosures", [])
                if _text(value.get("type")).startswith("audio/")
            ),
            None,
        )
        kind, identifier = next(
            (
                (kind, value)
                for kind, value in (
                    ("guid", guid),
                    ("url", url),
                    ("enclosure", enclosure),
                    ("content", fingerprint),
                )
                if value
            ),
            ("missing", None),
        )
        stable = kind in {"guid", "url", "enclosure"}
        identities += int(stable)
        published = None
        stamp = entry.get("published_parsed") or entry.get("updated_parsed")
        if stamp:
            try:
                published = utc_stamp(
                    datetime.fromtimestamp(calendar.timegm(stamp), timezone.utc)
                )
                timestamps.append(published)
            except (ValueError, OverflowError, TypeError):
                pass
        documents.append(
            {
                "document_id": stable_id(kind, identifier) if identifier else None,
                "identity_kind": kind,
                "stable_identity": stable,
                "article_url": url,
                "fingerprint": fingerprint,
                "published_at_utc": published,
                "text_characters": len(visible),
                "title_present": bool(title),
            }
        )
    count = len(sample)
    ordered = sorted({datetime.fromisoformat(value) for value in timestamps})
    intervals = [
        (right - left).total_seconds() for left, right in zip(ordered, ordered[1:])
    ]
    consistency = None
    if len(intervals) >= 2 and statistics.mean(intervals) > 0:
        consistency = 1 / (
            1 + statistics.pstdev(intervals) / statistics.mean(intervals)
        )
    reasons = []
    if parsed.bozo:
        reasons.append("parser_warning")
    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in {
        "application/rss+xml",
        "application/atom+xml",
        "application/rdf+xml",
        "application/xml",
        "text/xml",
    }:
        reasons.append("unexpected_content_type")
    if not parsed.feed.get("title"):
        reasons.append("missing_feed_title")
    if not count:
        reasons.append("valid_empty_feed")
    if len(parsed.entries) > count:
        reasons.append("entry_sample_capped")
    if (
        ordered
        and (now - ordered[-1]).total_seconds() > config["stale_after_days"] * 86400
    ):
        reasons.append("stale_content_advisory")
    if ordered and ordered[-1] > now:
        reasons.append("future_timestamp_advisory")
    unique = {doc["document_id"] for doc in documents if doc["document_id"] is not None}
    return {
        **base,
        "valid": True,
        "state": "valid" if count else "valid_empty",
        "reason_codes": reasons,
        "feed_type": FEED_TYPES[root.tag],
        "feed_title": _text(parsed.feed.get("title"))[:500] or None,
        "feed_description": _text(parsed.feed.get("subtitle"))[:1000] or None,
        "publisher_name": _text(parsed.feed.get("publisher"))[:500] or None,
        "language": _text(parsed.feed.get("language"))[:100] or None,
        "document_count": count,
        "unique_document_count": len(unique),
        "duplicate_entries": sum(doc["document_id"] is not None for doc in documents)
        - len(unique),
        "identity_coverage": identities / count if count else None,
        "timestamp_coverage": len(timestamps) / count if count else None,
        "content_availability": available / count if count else None,
        "content_quality": statistics.mean(clean_values) if count else None,
        "publication_consistency": consistency,
        "observed_median_interval_seconds": (
            statistics.median(intervals) if intervals else None
        ),
        "contamination": contamination,
        "documents": documents,
    }
