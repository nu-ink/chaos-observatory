"""Offline seed discovery, identity and feed-structure evidence."""

from datetime import timedelta

import pytest

from chaos_observatory.scout.config import Config, load_config
from chaos_observatory.scout.deduplication import canonical_url, overlap, overlap_index
from chaos_observatory.scout.discovery import FeedLinks, candidate, discover, load_seeds
from chaos_observatory.scout.engine import FixtureFetcher
from chaos_observatory.scout.models import Response, ScoutError, utc_stamp
from chaos_observatory.scout.validation import inspect_feed


def test_html_relative_multiple_and_invalid_links():
    parser = FeedLinks("https://public.example/news/page")
    parser.feed(
        """<HTML><head><link rel="alternate" type="application/rss+xml" href="../rss.xml">
      <link rel="ALTERNATE other" type="application/atom+xml" href="/atom.xml">
      <link rel="alternate" type="application/xml" href="javascript:unsafe">
      <link rel="stylesheet" type="text/css" href="/style.css"></head>"""
    )
    assert parser.links == [
        "https://public.example/rss.xml",
        "https://public.example/atom.xml",
    ]


def test_complete_fixture_discovery_is_bounded(config, demo_path, clock):
    seeds = load_seeds(demo_path / "seeds.json")
    found, summary = discover(
        seeds, FixtureFetcher(demo_path, config), config, clock.now()
    )
    assert len(found) == 4
    assert {row.discovery_method for row in found} == {"html_autodiscovery"}
    assert all(
        row.lifecycle_status == "DISCOVERED" and row.quality_score is None
        for row in found
    )
    assert all(
        row.discovery_seed == seeds[0]["url"]
        and row.discovered_at_utc == utc_stamp(clock.now())
        for row in found
    )
    assert summary["approved_seeds"] == summary["publisher_pages_examined"] == 1
    limited = Config({"max_candidates_per_campaign": 2}, workspace=config.workspace)
    found, summary = discover(
        seeds, FixtureFetcher(demo_path, limited), limited, clock.now()
    )
    assert len(found) == 2 and summary["candidate_limit_reached"]


@pytest.mark.parametrize("kind", ["yaml", "txt", "opml"])
def test_seed_imports_deduplicate_and_preserve_meaningful_queries(tmp_path, kind):
    path = tmp_path / ("seeds." + kind)
    if kind == "yaml":
        text = (
            'seeds:\n- {url: "https://Public.Example:443/feed?edition=a", kind: feed, approved: true}\n'
            '- {url: "https://public.example/feed?edition=a", kind: feed, approved: true}'
        )
    elif kind == "opml":
        text = (
            '<opml version="2.0"><body><outline text="Group">'
            '<outline xmlUrl="https://public.example/feed?edition=a"/>'
            '<outline xmlUrl="https://public.example/feed?edition=a"/></outline></body></opml>'
        )
    else:
        text = "# comment\nhttps://public.example/feed?edition=a\nhttps://public.example/feed?edition=a\n"
    path.write_text(text, encoding="utf-8")
    seeds = load_seeds(path)
    assert len(seeds) == 1
    assert seeds[0]["url"] == "https://public.example/feed?edition=a"
    assert canonical_url("https://public.example/feed?edition=b") != seeds[0]["url"]


def test_opml_external_entities_and_input_limit(tmp_path):
    path = tmp_path / "seeds.opml"
    path.write_text(
        '<!DOCTYPE opml [<!ENTITY x SYSTEM "file:///private">]><opml>&x;</opml>',
        encoding="utf-8",
    )
    with pytest.raises(ScoutError, match="unsafe_xml_declaration"):
        load_seeds(path)
    with pytest.raises(ScoutError, match="seed_file_limit"):
        load_seeds(path, max_bytes=1)


def test_unapproved_seeds_never_fetch(config, clock):
    class NoFetch:
        def fetch(self, *args, **kwargs):
            raise AssertionError("unapproved seed was fetched")

    found, summary = discover(
        [{"url": "https://public.example/", "kind": "page", "approved": False}],
        NoFetch(),
        config,
        clock.now(),
    )
    assert not found and summary["errors"] == [{"reason": "seed_not_approved"}]


@pytest.mark.parametrize(
    "body,content_type,reason",
    [
        (
            b"<html><head></head><body>no feed</body>",
            "text/html",
            "no_feed_declarations",
        ),
        (b"not a page", "application/octet-stream", "unsupported_publisher_page"),
    ],
)
def test_missing_declarations_and_unsupported_pages(
    config, clock, body, content_type, reason
):
    class Source:
        def fetch(self, url, **kwargs):
            return Response(url, 200, {"content-type": content_type}, body)

    found, summary = discover(
        [{"url": "https://public.example/", "kind": "page", "approved": True}],
        Source(),
        config,
        clock.now(),
    )
    assert not found
    assert summary["errors"][0]["reason"] == reason


def test_direct_feed_detected_and_metadata_not_inferred(config, response, clock):
    class Source:
        def fetch(self, url, **kwargs):
            return response

    found, _ = discover(
        [{"url": response.url, "kind": "page", "approved": True}],
        Source(),
        config,
        clock.now(),
    )
    assert len(found) == 1 and found[0].discovery_method == "direct_feed_detected"
    assert (
        found[0].country is None
        and found[0].ownership_group is None
        and found[0].publisher_name is None
    )
    with pytest.raises(ScoutError, match="classification_requires_provenance"):
        candidate(
            response.url,
            "submission",
            response.url,
            clock.now(),
            classifications={"region": {"value": "guessed"}},
        )


def test_html_base_and_conventional_path_provenance(config, clock):
    parser = FeedLinks("https://public.example/page/")
    parser.feed(
        '<base href="/feeds/"><link rel="alternate" type="application/rss+xml" href="rss.xml">'
    )
    assert parser.links == ["https://public.example/feeds/rss.xml"]
    config = Config({"conventional_paths": ["/feed.xml"]}, workspace=config.workspace)

    class Page:
        def fetch(self, url, **kwargs):
            return Response(
                url,
                200,
                {"content-type": "text/html"},
                b"<html>No advertised feeds</html>",
            )

    found, _ = discover(
        [{"url": "https://public.example/", "kind": "page", "approved": True}],
        Page(),
        config,
        clock.now(),
    )
    assert found[0].feed_url == "https://public.example/feed.xml"
    assert (
        found[0].discovery_method == "conventional_path_probe"
        and found[0].last_checked_at_utc is None
    )


def test_multiple_discovery_origins_are_preserved(config, registry, clock):
    seeds = [
        {"url": "https://public.example/a", "kind": "page", "approved": True},
        {"url": "https://public.example/b", "kind": "page", "approved": True},
    ]

    class Page:
        def fetch(self, url, **kwargs):
            return Response(
                url,
                200,
                {"content-type": "text/html"},
                b'<link rel="alternate" type="application/rss+xml" href="/feed">',
            )

    found, summary = discover(seeds, Page(), config, clock.now())
    assert len(found) == 1 and summary["duplicate_discoveries"] == 1
    registry.discover(found[0])
    assert (
        registry.connection.execute("SELECT count(*) FROM provenance").fetchone()[0]
        == 2
    )


@pytest.mark.parametrize(
    "filename,feed_type,count",
    [
        ("news.xml", "RSS 2.0", 3),
        ("atom.xml", "Atom 1.0", 1),
        ("empty.xml", "RSS 2.0", 0),
    ],
)
def test_feed_types_and_valid_empty(
    config, demo_path, clock, filename, feed_type, count
):
    result = inspect_feed(
        Response(
            "https://public.example/feed",
            200,
            {"content-type": "application/xml"},
            (demo_path / filename).read_bytes(),
        ),
        config,
        clock.now(),
    )
    assert (
        result["valid"]
        and result["feed_type"] == feed_type
        and result["document_count"] == count
    )
    if not count:
        assert result["state"] == "valid_empty"
        assert (
            result["identity_coverage"] is None and result["timestamp_coverage"] is None
        )


def test_rdf_feed(config, clock):
    body = b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/">
      <channel rdf:about="https://public.example/"><title>RDF</title>
      <link>https://public.example/</link><description>RDF fixture</description></channel>
      <item rdf:about="https://public.example/1"><title>RDF entry</title><link>https://public.example/1</link></item></rdf:RDF>"""
    result = inspect_feed(
        Response("https://public.example/feed", 200, {}, body), config, clock.now()
    )
    assert result["valid"] and result["feed_type"] == "RSS 1.0/RDF"


@pytest.mark.parametrize(
    "body,reason",
    [
        (b"<rss>", "malformed_xml"),
        (b"<rss/>", "rss_channel_missing"),
        (b"<html><body>not XML feed</body></html>", "not_rss_or_atom"),
        (
            b'<!DOCTYPE rss [<!ENTITY e "payload">]><rss>&e;</rss>',
            "unsafe_xml_declaration",
        ),
    ],
)
def test_malformed_and_unsafe_xml(config, clock, body, reason):
    result = inspect_feed(
        Response("https://public.example/feed", 200, {}, body), config, clock.now()
    )
    assert not result["valid"] and result["reason_codes"] == [reason]


def test_utf16_entity_declaration_rejected(config, clock):
    body = '<!DOCTYPE rss [<!ENTITY e SYSTEM "https://private.invalid">]><rss>&e;</rss>'.encode(
        "utf-16"
    )
    result = inspect_feed(
        Response("https://public.example/feed", 200, {}, body), config, clock.now()
    )
    assert result["reason_codes"] == ["unsafe_xml_declaration"]


@pytest.mark.parametrize(
    "status,state",
    [(429, "rate_limited"), (404, "http_permanent"), (503, "temporary_failure")],
)
def test_http_outcomes_remain_distinct(config, clock, status, state):
    assert (
        inspect_feed(
            Response("https://public.example/feed", status, {}, b""),
            config,
            clock.now(),
        )["state"]
        == state
    )


def test_podcast_enclosure_fallback_and_missing_fields(config, clock):
    body = b"""<rss version="2.0"><channel><title>Podcast</title><description>Podcast</description>
      <item><title>Episode</title><enclosure url="https://audio.example/episode.mp3?edition=full" type="audio/mpeg" length="123"/></item>
      <item><title>Same title</title></item><item><title>Same title</title></item></channel></rss>"""
    result = inspect_feed(
        Response("https://public.example/feed", 200, {}, body), config, clock.now()
    )
    assert result["documents"][0]["identity_kind"] == "enclosure"
    assert result["documents"][0]["stable_identity"]
    assert (
        result["documents"][1]["document_id"] is None
        and result["documents"][2]["document_id"] is None
    )
    assert result["timestamp_coverage"] == 0 and result["content_availability"] == 0
    assert result["identity_coverage"] == pytest.approx(1 / 3)


def test_duplicate_entries_and_content_fallback(config, clock):
    item = "<item><guid>same-guid</guid><title>Same</title><description>Full content</description></item>"
    body = (
        "<rss><channel><title>Fixture</title>"
        + item * 2
        + "<item><title>Other</title><description>Only content identity</description></item></channel></rss>"
    ).encode()
    result = inspect_feed(
        Response("https://public.example/feed", 200, {}, body), config, clock.now()
    )
    assert result["duplicate_entries"] == 1 and result["unique_document_count"] == 2
    assert result["documents"][-1]["identity_kind"] == "content"
    assert not result["documents"][-1]["stable_identity"]
    assert all(
        set(document)
        <= {
            "document_id",
            "identity_kind",
            "stable_identity",
            "article_url",
            "fingerprint",
            "published_at_utc",
            "text_characters",
            "title_present",
        }
        for document in result["documents"]
    )


def test_staleness_is_advisory_not_retrieval_failure(config, response, clock):
    result = inspect_feed(response, config, clock.now() + timedelta(days=365))
    assert result["valid"] and "stale_content_advisory" in result["reason_codes"]


def test_conditional_304_requires_cached_validity(config, response, clock):
    initial = inspect_feed(response, config, clock.now())
    initial["resolved_feed_url"] = "https://public.example/observed-redirect-target"
    changed = Response(response.url, 304, {}, b"")
    assert not inspect_feed(changed, config, clock.now())["valid"]
    cached = inspect_feed(changed, config, clock.now(), cached=initial)
    assert (
        cached["valid"]
        and cached["documents"] == []
        and cached["identity_coverage"] == initial["identity_coverage"]
        and cached["resolved_feed_url"] == initial["resolved_feed_url"]
    )


def test_exact_overlap_index_does_not_merge_sources():
    documents = [
        {"candidate_id": "a", "fingerprint": "same"},
        {"candidate_id": "b", "fingerprint": "same"},
        {"candidate_id": "a", "fingerprint": "other"},
    ]
    result = overlap("a", {"same", "other"}, overlap_index(documents))
    assert result["maximum_overlap"] == 0.5 and result["matching_candidates"] == ["b"]


@pytest.mark.parametrize(
    "values",
    [
        {"schema_version": 2},
        {"workers": True},
        {"workers": 33},
        {"request_timeout_seconds": 0},
        {"weights": {"reliability": 19}},
        {"weights": {"reliability": float("nan")}},
        {"thresholds": {"recommended": 95}},
        {"probation": {"days": 0}},
        {"minimum_evidence_completeness": 1.1},
        {"coverage_objectives": {"region": {"x": -1}}},
        {"conventional_paths": ["//unapproved.example/feed"]},
        {"fingerprinting": {"algorithm": "md5"}},
        {"database": "storage/production.db"},
        {"reports": "data/normalized"},
    ],
)
def test_configuration_rejects_unsafe_or_inconsistent_limits(tmp_path, values):
    with pytest.raises(ScoutError):
        Config(values, workspace=tmp_path)


def test_config_precedence_and_packaged_defaults_do_not_need_cwd(tmp_path, monkeypatch):
    path = tmp_path / "config" / "scout.yaml"
    path.parent.mkdir()
    path.write_text("workers: 2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config = load_config(path, overrides={"workers": 3})
    assert config["workers"] == 3 and config.workspace == tmp_path
    assert config.path("source_registry").is_file()
    assert Config().path("database").is_absolute()
