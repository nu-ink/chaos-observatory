"""Offline ingestion and normalization of the regional and hazard feeds."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ingest import normalize, rss_collector

REGISTRY = Path(__file__).resolve().parents[1] / "ingest" / "sources.yaml"
ARTICLE_URL = "https://example.test/events/1"
TITLE = "Synthetic Observatory event"
SUMMARY = "A fixture entry for offline testing."
RSS_DATE = "Sat, 05 Dec 2026 12:00:00 GMT"
ATOM_DATE = "2026-12-05T12:00:00Z"

RSS = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Test feed</title><link>https://example.test/</link>
  <description>Test feed</description>
  <item>
    <title>{TITLE}</title><link>{ARTICLE_URL}</link>
    <description>{SUMMARY}</description><pubDate>{RSS_DATE}</pubDate>
  </item>
</channel></rss>
""".encode()

ATOM = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <id>https://example.test/feed</id><title>Test feed</title>
  <updated>{ATOM_DATE}</updated><author><name>Fixture</name></author>
  <entry>
    <id>{ARTICLE_URL}</id><title>{TITLE}</title>
    <link href="{ARTICLE_URL}"/><updated>{ATOM_DATE}</updated>
    <summary>{SUMMARY}</summary>
  </entry>
</feed>
""".encode()

SOURCES = {
    "usgs_earthquakes_m45": (
        "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_week.atom",
        "global",
        "disaster.earthquake",
        ATOM,
        ATOM_DATE,
    ),
    "allafrica_africa": (
        "https://allafrica.com/tools/headlines/rdf/africa/headlines.rdf",
        "africa",
        "news.regional",
        RSS,
        RSS_DATE,
    ),
    "mercopress_latin_america": (
        "https://en.mercopress.com/rss/latin-america",
        "latin_america",
        "news.regional",
        RSS,
        RSS_DATE,
    ),
    "boj_updates": (
        "https://www.boj.or.jp/en/rss/whatsnew.xml",
        "asia",
        "financial.central_bank",
        RSS,
        RSS_DATE,
    ),
}


@pytest.mark.parametrize("source_id", SOURCES)
def test_coverage_feed_normalizes_offline(source_id, tmp_path, monkeypatch):
    """Use the shipped source config but replace HTTP with synthetic XML."""
    url, region, category, payload, published = SOURCES[source_id]
    defaults, enabled = rss_collector.load_sources_yaml(REGISTRY)
    sources = [src for src in enabled if src.id == source_id]
    assert len(sources) == 1
    src = sources[0]
    assert (src.kind, src.region, src.category) == ("rss", region, category)
    assert [feed.url for feed in src.feeds] == [url]
    assert Counter(feed.url for s in enabled for feed in s.feeds)[url] == 1

    config = tmp_path / "sources.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "defaults": defaults["defaults"],
                "sources": [
                    row for row in defaults["sources"] if row["id"] == source_id
                ],
            }
        ),
        encoding="utf-8",
    )
    requests = []

    def fake_get(request_url, **_kwargs):
        requests.append(request_url)
        assert request_url == url
        return SimpleNamespace(content=payload, raise_for_status=lambda: None)

    monkeypatch.setattr(rss_collector.requests, "get", fake_get)
    monkeypatch.setattr(
        rss_collector.feedparser, "USER_AGENT", rss_collector.feedparser.USER_AGENT
    )
    raw_root = tmp_path / "raw"
    assert (
        rss_collector.main(
            ["--sources", str(config), "--outdir", str(raw_root), "--sleep", "0"]
        )
        == 0
    )
    assert requests == [url]
    (raw_file,) = raw_root.glob(f"*/{source_id}.jsonl")
    target = tmp_path / "normalized.jsonl"
    assert normalize.main(["--in", str(raw_file), "--out", str(target)]) == 0
    (row,) = [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
    ]
    assert row["source_id"] == source_id
    assert row["source_label"] == src.label
    assert row["region"] == region
    assert row["category"] == category
    assert row["feed_url"] == url
    assert row["title"] == TITLE
    assert row["url"] == ARTICLE_URL
    assert row["published_at_utc"] == published
    assert row["summary"] == SUMMARY
