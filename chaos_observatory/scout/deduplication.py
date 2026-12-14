"""Conservative URL identity and inverted-index exact-content overlap."""

import ipaddress
from collections import Counter, defaultdict
from urllib.parse import urlsplit, urlunsplit

from ingest.scheduler import normalize_hostname

from .models import ScoutError

_SPECIAL_NETWORKS = tuple(
    ipaddress.ip_network(value)
    for value in (
        "192.0.0.0/24",
        "192.88.99.0/24",
        "2002::/16",
        "2001::/32",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
    )
)


def is_public_ip(address) -> bool:
    """Reject transition/special-use ranges consistently across Python versions."""
    return (
        address.is_global
        and not address.is_multicast
        and not address.is_reserved
        and not any(
            address.version == network.version and address in network
            for network in _SPECIAL_NETWORKS
        )
    )


def canonical_url(url: str) -> str:
    try:
        if not isinstance(url, str) or any(ord(c) < 33 or ord(c) == 127 for c in url):
            raise ValueError
        parts = urlsplit(url)
        if parts.username is not None or parts.password is not None:
            raise ValueError
        host = normalize_hostname(url)
        if host == "localhost" or host.endswith(".localhost"):
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if not is_public_ip(address):
                raise ValueError
        netloc = f"[{host}]" if ":" in host else host
        if (
            parts.port is not None
            and parts.port != {"http": 80, "https": 443}[parts.scheme]
        ):
            netloc += f":{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ScoutError("invalid_public_url") from None


def redacted_url(url: str) -> str:
    try:
        parts = urlsplit(canonical_url(url))
        return urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                parts.path,
                "REDACTED" if parts.query else "",
                "",
            )
        )
    except ScoutError:
        return "[invalid URL]"


def overlap_index(documents: list[dict]) -> dict:
    index = defaultdict(set)
    for document in documents:
        if document.get("fingerprint"):
            index[document["fingerprint"]].add(document["candidate_id"])
    return index


def overlap(candidate_id: str, fingerprints: set[str], index: dict) -> dict:
    counts = Counter()
    for fingerprint in fingerprints:
        counts.update(index.get(fingerprint, set()) - {candidate_id})
    denominator = len(fingerprints)
    maximum = max(counts.values(), default=0)
    return {
        "maximum_overlap": maximum / denominator if denominator else None,
        "matching_candidates": sorted(
            key for key, count in counts.items() if count == maximum
        ),
        "overlapping_documents": sum(
            1 for fp in fingerprints if index.get(fp, set()) - {candidate_id}
        ),
    }
