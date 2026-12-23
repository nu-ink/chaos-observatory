"""Frozen publisher directory acceptance; no candidate endpoints are fetched."""

import csv
import io
import json
from pathlib import Path

import pytest

from chaos_observatory.scout.cli import main
from chaos_observatory.scout.config import Config
from chaos_observatory.scout.discovery import discover
from chaos_observatory.scout.engine import FixtureFetcher
from chaos_observatory.scout.models import Response, stable_id
from chaos_observatory.scout.registry import Registry

FIXTURES = Path(__file__).parent / "fixtures"
DIRECTORY = "https://www.nasa.gov/rss-feeds/"
PUBLISHER = "https://publisher.example/directory/"


def expected_urls():
    # This independent frozen manifest is never supplied to discovery as seeds.
    rows = (FIXTURES / "nasa-expected.txt").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(set(rows)) == 29
    return set(rows)


class PageOnly:
    def __init__(self, body, *, seed=PUBLISHER, final=None):
        self.body = body.encode() if isinstance(body, str) else body
        self.seed = seed
        self.final = final or seed
        self.calls = []

    def fetch(self, url, *, purpose):
        assert (url, purpose) == (self.seed, "page"), "unexpected fetch"
        self.calls.append((url, purpose))
        return Response(self.final, 200, {"content-type": "text/html"}, self.body)


def from_page(body, config, clock, *, seed=PUBLISHER, final=None):
    fetcher = PageOnly(body, seed=seed, final=final)
    found, summary = discover(
        [{"url": seed, "kind": "page", "approved": True}],
        fetcher,
        config,
        clock.now(),
    )
    assert fetcher.calls == [(seed, "page")]
    return found, summary


def assert_exact(found):
    actual = {row.feed_url for row in found}
    expected = expected_urls()
    assert actual == expected, {
        "missing": sorted(expected - actual),
        "unexpected": sorted(actual - expected),
    }
    assert len(found) == len({row.candidate_id for row in found}) == 29
    general = next(row for row in found if row.feed_url == "https://www.nasa.gov/feed/")
    assert general.discovery_method == "html_autodiscovery"
    assert {p["method"] for p in general.discovery_provenance} == {
        "html_autodiscovery",
        "html_anchor",
    }
    assert sum(row.discovery_method == "html_anchor" for row in found) == 28
    assert all(row.candidate_id == stable_id("feed", row.feed_url) for row in found)
    assert all(
        row.lifecycle_status == "DISCOVERED"
        and row.last_checked_at_utc is None
        and row.latest_validation == {}
        and row.quality_score is None
        and row.successful_checks == row.failed_checks == 0
        for row in found
    )


def test_nasa_directory_exact_set(config, clock):
    assert config["conventional_paths"] == []
    found, summary = from_page(
        (FIXTURES / "nasa-directory.html").read_bytes(), config, clock, seed=DIRECTORY
    )
    assert_exact(found)
    assert summary["publisher_pages_examined"] == summary["approved_seeds"] == 1
    assert summary["errors"] == []
    assert summary["duplicate_discoveries"] == 1
    assert not summary["candidate_limit_reached"]


def test_directory_cli_registry_export_and_repeat(tmp_path, capsys, monkeypatch):
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    (fixture_dir / "page.html").write_bytes(
        (FIXTURES / "nasa-directory.html").read_bytes()
    )
    (fixture_dir / "manifest.json").write_text(
        json.dumps(
            {
                DIRECTORY: {
                    "file": "page.html",
                    "status": 200,
                    "headers": {"content-type": "text/html"},
                }
            }
        ),
        encoding="utf-8",
    )
    calls = []
    original = FixtureFetcher.fetch

    def fetch(self, url, **kwargs):
        assert (url, kwargs.get("purpose")) == (DIRECTORY, "page")
        calls.append(url)
        return original(self, url, **kwargs)

    monkeypatch.setattr(FixtureFetcher, "fetch", fetch)
    workspace = tmp_path / "workspace"
    base = ["--workspace", str(workspace)]
    for campaign in ("directory-1", "directory-2"):
        assert (
            main(
                [
                    "discover",
                    *base,
                    "--campaign-id",
                    campaign,
                    "--page",
                    DIRECTORY,
                    "--fixture-dir",
                    str(fixture_dir),
                ]
            )
            == 0
        )
        capsys.readouterr()
        registry = Registry(Config(workspace=workspace).path("database"), readonly=True)
        try:
            assert_exact(registry.candidates())
            assert (
                registry.connection.execute(
                    "SELECT count(*) FROM provenance"
                ).fetchone()[0]
                == 30
            )
            assert (
                registry.connection.execute(
                    "SELECT count(*) FROM observations"
                ).fetchone()[0]
                == 0
            )
        finally:
            registry.close()
        assert main(["export", *base, "--format", "csv"]) == 0
        rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
        assert len(rows) == 29
        assert {row["feed_url"] for row in rows} == expected_urls()
    assert calls == [DIRECTORY, DIRECTORY]


@pytest.mark.parametrize(
    "anchor",
    [
        '<a href="/feed/">Updates</a>',
        '<a href="/feeds/podcast">Podcast</a>',
        '<a href="/rss/latest">Updates</a>',
        '<a href="/atom/">Updates</a>',
        '<a href="/updates.rss">Updates</a>',
        '<a href="/updates.atom?edition=en">Updates</a>',
        '<a href="/updates?feed=rss2&amp;edition=en">Updates</a>',
        '<a href="/updates?feed=atom">Updates</a>',
        '<a href="/updates" type="application/rss+xml; charset=utf-8">Updates</a>',
        '<a href="/updates" type="application/atom+xml">Updates</a>',
        '<a href="/updates" type="application/rdf+xml">Updates</a>',
        '<a href="/updates.xml">RSS feed</a>',
        '<a href="/updates.xml" type="application/xml" aria-label="Atom feed"></a>',
        '<a href="/updates" title="Subscribe via RSS"><span>Subscribe</span></a>',
        '<a href="/updates">RSS</a>',
        '<a href="/updates">Atom</a>',
    ],
)
def test_generic_anchor_evidence(config, clock, anchor):
    found, summary = from_page(anchor, config, clock)
    assert len(found) == 1 and found[0].discovery_method == "html_anchor"
    assert found[0].discovery_provenance[0]["seed"] == PUBLISHER
    assert not summary["errors"]


@pytest.mark.parametrize(
    "anchor",
    [
        '<a href="/news/">News</a>',
        '<a href="/feedback/">Feedback</a>',
        '<a href="/rss-feeds/">Feed directory</a>',
        '<a href="/news/rss-announcement">News</a>',
        '<a href="/news?topic=rss">News</a>',
        '<a href="/news?feed=feedback">News</a>',
        '<a href="/news.xml">News</a>',
        '<a href="/sitemap.xml" type="application/xml">Sitemap</a>',
        '<a href="/news">An article about RSS readers</a>',
        '<a href="#rss">RSS</a>',
        '<a href="">RSS</a>',
        "<a>RSS</a>",
        '<a href="javascript:alert(1)">RSS</a>',
        '<a href="data:text/xml,feed">RSS</a>',
        '<a href="file:///feed">RSS</a>',
        '<a href="mailto:feed@example.org">RSS</a>',
        '<a href="https://user:secret@publisher.example/feed">RSS</a>',
        '<a href="https://[broken/feed">RSS</a>',
        '<a href="https://publisher.example:invalid/feed">RSS</a>',
        '<a href="/bad path/feed">RSS</a>',
        '<a href="http://127.0.0.1/feed">RSS</a>',
        '<a href="http://localhost/feed">RSS</a>',
        '<a href="https://other.example/feed">RSS</a>',
        '<a href="https://sub.publisher.example/feed">RSS</a>',
        '<a href="https://publisher.example.evil.example/feed">RSS</a>',
        '<a href="/directory/">RSS</a>',
    ],
)
def test_irrelevant_unsafe_and_off_policy_anchors(config, clock, anchor):
    found, _ = from_page(anchor, config, clock)
    assert found == []


@pytest.mark.parametrize(
    "body,expected",
    [
        ('<a href="../updates.rss">RSS</a>', "https://publisher.example/updates.rss"),
        (
            '<base href="/editions/"><a href="feed/?edition=en#latest">Updates</a>',
            "https://publisher.example/editions/feed/?edition=en",
        ),
        (
            '<base href="javascript:bad"><base href="/editions/"><a href="feed/">Updates</a>',
            "https://publisher.example/editions/feed/",
        ),
        (
            '<base href="/first/"><base href="/second/"><a href="feed/">Updates</a>',
            "https://publisher.example/first/feed/",
        ),
        (
            '<a href="/updates.xml"><b>RSS</b></a><a href="/news">Unrelated',
            "https://publisher.example/updates.xml",
        ),
        ('<a href="/feed/">unclosed', "https://publisher.example/feed/"),
    ],
)
def test_resolution_base_and_malformed_markup(config, clock, body, expected):
    found, _ = from_page(body, config, clock)
    assert [row.feed_url for row in found] == [expected]


def test_final_response_and_external_base_do_not_grant_hosts(config, clock):
    found, _ = from_page(
        '<a href="feed/">RSS</a>',
        config,
        clock,
        final="https://publisher.example/final/",
    )
    assert found[0].feed_url == "https://publisher.example/final/feed/"
    for final, body in [
        (None, '<base href="https://sub.publisher.example/"><a href="feed/">RSS</a>'),
        ("https://other.example/final/", '<a href="feed/">RSS</a>'),
    ]:
        found, _ = from_page(body, config, clock, final=final)
        assert found == []
    approved = Config(
        {"approved_domains": ["other.example"]}, workspace=config.workspace
    )
    found, _ = from_page(
        '<a href="https://other.example/feed/">Updates</a>', approved, clock
    )
    assert len(found) == 1


@pytest.mark.parametrize("anchor_first", [False, True])
def test_metadata_precedence_cap_duplicates_and_determinism(
    config, clock, anchor_first
):
    metadata = '<link rel="alternate" type="application/rss+xml" href="/feed/">'
    anchors = '<a href="/feed/">RSS</a>' * 1000
    anchors += "".join(f'<a href="/edition-{n}/feed/">Updates</a>' for n in range(10))
    body = anchors + metadata if anchor_first else metadata + anchors
    limited = Config({"max_candidates_per_campaign": 2}, workspace=config.workspace)
    first, summary = from_page(body, limited, clock)
    second, other_summary = from_page(body, limited, clock)
    assert first == second and summary == other_summary
    assert [row.feed_url for row in first] == [
        "https://publisher.example/feed/",
        "https://publisher.example/edition-0/feed/",
    ]
    assert first[0].discovery_method == "html_autodiscovery"
    assert len(first[0].discovery_provenance) == 2
    assert summary["candidate_limit_reached"]


def test_exact_cap_with_repeats_is_not_truncation(config, clock):
    limited = Config({"max_candidates_per_campaign": 1}, workspace=config.workspace)
    found, summary = from_page('<a href="/feed/">RSS</a>' * 1000, limited, clock)
    assert len(found) == len(found[0].discovery_provenance) == 1
    assert summary["duplicate_discoveries"] == 999
    assert not summary["candidate_limit_reached"]


def test_late_metadata_keeps_earlier_anchor_evidence_at_cap(config, clock):
    limited = Config({"max_candidates_per_campaign": 1}, workspace=config.workspace)
    body = "".join(f'<a href="/{n}/feed/">Updates</a>' for n in range(10))
    body += '<link rel="alternate" type="application/rss+xml" href="/9/feed/">'
    found, summary = from_page(body, limited, clock)
    assert [row.feed_url for row in found] == ["https://publisher.example/9/feed/"]
    assert {p["method"] for p in found[0].discovery_provenance} == {
        "html_autodiscovery",
        "html_anchor",
    }
    assert summary["candidate_limit_reached"]


def test_metadata_only_is_unchanged(config, clock):
    found, summary = from_page(
        '<link rel="alternate" type="application/rss+xml" href="/feed/">', config, clock
    )
    assert len(found) == 1 and found[0].discovery_method == "html_autodiscovery"
    assert len(found[0].discovery_provenance) == 1
    assert not summary["errors"]
