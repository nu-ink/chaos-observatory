"""Offline text extraction, preservation and analytical-corpus regressions."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import test_pipeline_source_health as pipeline_fixtures

import run_pipeline
from analyze import frequency_drift
from ingest.normalize import normalize_file, normalize_row
from ingest.text_cleaning import clean_text
from report import weekly_report

ROOT = Path(__file__).resolve().parents[1]
offline_pipeline = pipeline_fixtures.offline_pipeline


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Ordinary strong target blank style link words: 42!",
            "Ordinary strong target blank style link words: 42!",
        ),
        (
            "A <strong>strong</strong> and <em>emphasized</em> argument.",
            "A strong and emphasized argument.",
        ),
        (
            "<div><p>One <span>nested <b>idea</b></span>.</p><p>Next.</p></div>",
            "One nested idea.\nNext.",
        ),
        (
            '<a href="https://example.invalid/?utm_source=feed" target="_blank" rel="noopener noreferrer">Readable anchor</a>',
            "Readable anchor",
        ),
        (
            '<p class="content" style="color:red" data-title="hidden">Visible</p>',
            "Visible",
        ),
        (
            "before<script>malicious words</script><style>css words</style><template>hidden <b>text</b></template>after",
            "before after",
        ),
        ("one<!-- hidden comment -->two", "one two"),
        ("before<!-- unclosed hidden comment", "before"),
        ("before<script><!-- legacy comment</script>after", "before after"),
        ("<p>Unclosed <strong>but readable", "Unclosed but readable"),
        ("before <![bogus]> after", "before <![bogus]> after"),
        ("<![CDATA[<p>Readable content</p>]]>", "Readable content"),
        ("<![CDATA[Unclosed but readable", "Unclosed but readable"),
        ("<p>Keep</p><script>Unclosed hidden payload", "Keep"),
        ("<script/>Keep", "Keep"),
        ("Fish &amp; chips &copy; 2026", "Fish & chips © 2026"),
        ("&#233; &#x4e2d;&#x6587;", "é 中文"),
        ("A&nbsp;B&#160;C\u202fD", "A B C D"),
        ("Read http://example.invalid/path then continue.", "Read then continue."),
        (
            "Read https://example.invalid/path?utm_source=feed&utm_campaign=secret next.",
            "Read next.",
        ),
        ("Read (https://example.invalid/path)next.", "Read ()next."),
        ("Read https://example.invalid/path, then continue!", "Read, then continue!"),
        ("See https://example.invalid/wiki/Name_(test).", "See."),
        ('Say "https://example.invalid/x" then go.', 'Say " " then go.'),
        (
            "cafe\u0301 — العربية 中文 русский 12.5%",
            "café — العربية 中文 русский 12.5%",
        ),
        (
            "2 < 3; 5 > 4; x <= 7; x < y and y > z",
            "2 < 3; 5 > 4; x <= 7; x < y and y > z",
        ),
        ("x<y and z>w", "x<y and z>w"),
        ("a<b and c>d; x<y-z>w", "a<b and c>d; x<y-z>w"),
        ("value <unknown/> remains", "value <unknown/> remains"),
        (
            "<p>First paragraph.</p><p>Second.</p><ul><li>One</li><li>Two</li></ul>",
            "First paragraph.\nSecond.\nOne\nTwo",
        ),
        ("first<br>second\r\n\tthird  word\n\nlast", "first\nsecond\nthird word\nlast"),
        ("&lt;p&gt;Escaped &lt;b&gt;words&lt;/b&gt;&lt;/p&gt;", "Escaped words"),
        (
            "&amp;lt;a href=&amp;quot;https://example.invalid&amp;quot; "
            "rel=&amp;quot;noopener noreferrer&amp;quot;&amp;gt;Display&amp;lt;/a&amp;gt;",
            "Display",
        ),
        ("2 &lt; 3 &amp;&amp; 5 &gt; 4", "2 < 3 && 5 > 4"),
        ("A &amp;amp; B", "A & B"),
        ("Use &lt;b&gt;literal&lt;/b&gt; as an example", "Use literal as an example"),
        ("Unknown <widget>readable</widget> text", "Unknown readable text"),
        ("<not-a-tag>Custom element</not-a-tag>", "Custom element"),
        (
            "Privacy policy debates matter for subscriptions and advertising.",
            "Privacy policy debates matter for subscriptions and advertising.",
        ),
        ("Privacy Policy\nTerms of Service", "Privacy Policy\nTerms of Service"),
        ("Privacy Policy | Terms of Service", "Privacy Policy | Terms of Service"),
        (
            "<h1>Privacy Policy</h1><p>We discuss privacy.</p>",
            "Privacy Policy\nWe discuss privacy.",
        ),
        (
            "Article\nSee Privacy Policy at https://example.invalid/privacy "
            "and California Privacy Notice at https://example.invalid/california.",
            "Article",
        ),
        (
            '<p>Article</p><p><a href="/privacy">Privacy Policy</a> | <a href="/terms">Terms of Service</a></p>',
            "Article",
        ),
        (
            '<p>Discuss <a href="/privacy">Privacy Policy</a> and <a href="/terms">Terms of Service</a> critically.</p>',
            "Discuss Privacy Policy and Terms of Service critically.",
        ),
        (
            "See Privacy Policy at work and California Privacy Notice at issue.",
            "See Privacy Policy at work and California Privacy Notice at issue.",
        ),
        (None, ""),
        ("", ""),
        (" \t\n ", ""),
        ({"value": "not a string"}, ""),
        (["not", "a", "string"], ""),
        (23, ""),
    ],
)
def test_cleaning_and_idempotence(raw, expected):
    result = clean_text(raw)
    assert result.text == expected
    assert clean_text(result.text).text == result.text


def test_unexpected_object_is_not_stringified():
    class NotText:
        def __str__(self):
            raise AssertionError("Unexpected object was stringified")

    assert clean_text(NotText()).text == ""


def test_footer_rules_do_not_apply_to_titles_or_isolated_privacy_discussion():
    footer = (
        '<a href="/privacy">Privacy Policy</a> | <a href="/terms">Terms of Service</a>'
    )
    assert clean_text(footer).boilerplate_removed
    assert clean_text(footer).text == ""
    title = normalize_row({"title": footer})
    assert title["title"] == "Privacy Policy | Terms of Service"
    assert title["original_title"] == footer
    assert not clean_text('<a href="/privacy">Privacy Policy</a>').boilerplate_removed
    assert clean_text('<a href="/privacy">Privacy Policy</a>').text == "Privacy Policy"


def test_deep_entity_encoding_is_bounded_and_documented():
    # Three-level encodings are deliberately outside the two-pass input contract.
    # They must not trigger an unbounded decode loop or an implicit parser decode.
    assert clean_text("&amp;amp;amp;").text == "&amp;"


@pytest.mark.parametrize(
    ("html", "plain"),
    [
        ("<p>Readable <strong>strong</strong> words.</p>", "Readable strong words."),
        ("<p>Readable <strong>words</strong>.</p>", "Readable words."),
        (
            '<p>Read <a href="https://example.invalid">this link</a></p>',
            "Read this link",
        ),
        ("<p>One</p><ul><li>Two</li><li>Three</li></ul>", "One\nTwo\nThree"),
    ],
)
def test_equivalent_html_and_plain_representations(html, plain):
    assert clean_text(html).text == clean_text(plain).text


@pytest.mark.parametrize(
    ("body", "missing", "html", "url", "boilerplate", "empty"),
    [
        (None, True, False, False, False, True),
        ("  ", True, False, False, False, True),
        ("<script>only hidden</script>", False, True, False, False, True),
        (
            "https://example.invalid/?utm_source=tracking",
            False,
            False,
            True,
            False,
            True,
        ),
        ("<p>Visible</p>", False, True, False, False, False),
        (
            "See Privacy Policy at https://example.invalid/p and California Privacy Notice at https://example.invalid/c.",
            False,
            False,
            True,
            True,
            True,
        ),
        (
            '<a href="https://example.invalid">Visible</a>',
            False,
            True,
            True,
            False,
            False,
        ),
    ],
)
def test_normalization_quality_flags(body, missing, html, url, boilerplate, empty):
    row = normalize_row({"summary": body, "title": "Title"})
    assert row["normalization_version"] == 2
    assert row["normalization_quality"] == {
        "original_body_missing": missing,
        "html_encountered": html,
        "embedded_url_encountered": url,
        "boilerplate_removed": boilerplate,
        "empty_body_after_cleaning": empty,
    }
    assert row["body_text"] == row["text"]
    if body is None:
        assert row["body_text"] is None
    elif empty:
        assert row["body_text"] == ""


def test_metadata_summary_title_and_input_are_preserved():
    raw = {
        "source_id": "podcast",
        "source_label": "Publisher",
        "region": "global",
        "category": "research",
        "feed_url": "https://example.invalid/feed?utm_source=rss",
        "title": "<strong>Episode &amp; discussion</strong>",
        "link": "https://example.invalid/episode?utm_source=identity",
        "published_at_utc": "2026-12-13T12:00:00+00:00",
        "ingested_at_utc": "2026-12-13T13:00:00+00:00",
        "summary": '<p>Listen to <a href="https://example.invalid" rel="noopener noreferrer">our guest</a>.</p>',
    }
    before = copy.deepcopy(raw)
    result = normalize_row(raw)
    assert raw == before
    for name in (
        "source_id",
        "source_label",
        "region",
        "category",
        "feed_url",
        "summary",
        "published_at_utc",
        "ingested_at_utc",
    ):
        assert result[name] == raw[name]
    assert result["url"] == raw["link"]
    assert result["title"] == "Episode & discussion"
    assert result["original_title"] == raw["title"]
    assert result["body_text"] == result["text"] == "Listen to our guest."
    assert "original_title" not in normalize_row({"title": "Clean title"})
    assert "original_body" not in result
    assert normalize_row(raw) == result


def test_conservative_title_cleaning_and_unsupported_values():
    title = "Privacy Policy | Terms of Service"
    assert normalize_row({"title": title})["title"] == title
    assert normalize_row({"title": {"unexpected": "object"}})["title"] is None
    result = normalize_row(
        {"content": {"unexpected": "object"}, "summary": "Use readable fallback"}
    )
    assert result["body_text"] == "Use readable fallback"


def test_atom_content_survives_collector_record_shape():
    import feedparser

    from ingest.rss_collector import normalize_entry_minimal

    feed = feedparser.parse(b"""<feed xmlns="http://www.w3.org/2005/Atom">
      <title>Fixture</title><entry><id>entry-1</id><title>Atom title</title>
      <link href="https://example.invalid/atom"/>
      <content type="html">&lt;p&gt;Meaningful &lt;strong&gt;Atom&lt;/strong&gt; body.&lt;/p&gt;</content>
      </entry></feed>""")
    item = normalize_entry_minimal(feed.entries[0])
    raw = {"item": item, "source_id": "atom"}
    before = copy.deepcopy(raw)
    result = normalize_row(raw)
    assert result["body_text"] == result["text"] == "Meaningful Atom body."
    assert result["summary"] == item["summary"]
    assert result["url"] == "https://example.invalid/atom"
    assert not result["normalization_quality"]["original_body_missing"]
    assert raw == before


def test_structured_content_accepts_only_known_text_segments():
    raw = {
        "content": [
            {"type": "text/plain", "value": "First paragraph"},
            {"type": "application/xhtml+xml", "value": "<p>Second paragraph</p>"},
            {"type": "image/png", "value": "not analytical text"},
            {"value": {"unexpected": "object"}},
            23,
        ]
    }
    assert normalize_row(raw)["body_text"] == "First paragraph\nSecond paragraph"


def test_streaming_file_preserves_raw_order_dedup_and_cleaned_empty_documents(tmp_path):
    rows = [
        {"source_id": "a", "link": "https://example.invalid/1", "title": "Title only"},
        {
            "source_id": "a",
            "link": "https://example.invalid/2",
            "summary": "<script>hidden</script>",
        },
        {"source_id": "a", "link": "https://example.invalid/2", "summary": "Duplicate"},
        {
            "source_id": "b",
            "link": "https://example.invalid/2",
            "summary": "Distinct source",
        },
        {"source_id": "a", "title": "Missing identity"},
        {"source_id": "a", "title": "Missing identity"},
    ]
    source = tmp_path / "raw.jsonl"
    out = tmp_path / "normalized.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = source.read_bytes()
    assert normalize_file(source, out) == 5
    first = out.read_bytes()
    assert normalize_file(source, out) == 5
    assert out.read_bytes() == first
    assert source.read_bytes() == before
    normalized = [json.loads(line) for line in first.splitlines()]
    assert [row["source_id"] for row in normalized] == ["a", "a", "b", "a", "a"]
    assert normalized[0]["body_text"] is None
    assert normalized[1]["body_text"] == ""
    assert normalized[1]["summary"] == "<script>hidden</script>"


def test_checkout_script_entry_point(tmp_path):
    source = tmp_path / "raw.jsonl"
    out = tmp_path / "normalized.jsonl"
    source.write_text('{"summary":"<b>Readable</b>"}\n', encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "ingest/normalize.py"),
            "--in",
            str(source),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(out.read_text(encoding="utf-8"))["body_text"] == "Readable"


def test_pipeline_html_fixture_has_no_markup_tokens(offline_pipeline, capsys):
    # The fixture runs both sequential and concurrent ingestion, real normalization,
    # all four analyzers and the weekly reporter, using only synthetic HTTP responses.
    pipeline_fixtures.seed_baseline()

    def podcast_rss(region, count):
        return (
            pipeline_fixtures.populated_rss(region, count)
            .replace(b"<description>", b"<description><![CDATA[<p>")
            .replace(
                b"</description>",
                b' <a href="https://example.invalid/?utm_source=tracking" '
                b'rel="noopener noreferrer" target="_blank">readable discussion</a>'
                b"&nbsp;</p>]]></description>",
            )
        )

    offline_pipeline(
        {
            pipeline_fixtures.SOURCE_A: podcast_rss("north", 12),
            pipeline_fixtures.SOURCE_B: podcast_rss("south", 11),
        },
        regions={
            pipeline_fixtures.SOURCE_A: "north",
            pipeline_fixtures.SOURCE_B: "south",
        },
    )
    assert run_pipeline.main() == 0
    assert pipeline_fixtures.REPORT.is_file()
    raw = [
        json.loads(line)
        for line in (pipeline_fixtures.RAW / "fixture_0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    normalized = [
        json.loads(line)
        for line in (pipeline_fixtures.NORMALIZED / "fixture_0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(raw) == len(normalized) == 12
    assert normalized[0]["summary"] == raw[0]["item"]["summary"]
    assert "href" in raw[0]["item"]["summary"]
    day = weekly_report.parse_ymd(pipeline_fixtures.DAY)
    report_docs = weekly_report.load_docs_from_partitions(
        pipeline_fixtures.NORMALIZED.parent, day, day
    )
    report_counts = weekly_report.term_counts(report_docs)
    analytical_docs = frequency_drift.load_docs(
        pipeline_fixtures.NORMALIZED.parent, day, day
    )
    counts, _, _ = frequency_drift.build_counts(analytical_docs, [1], set(), 1)
    for token in ("href", "noreferrer", "noopener", "nbsp", "utm_source", "blank"):
        assert report_counts[token] == counts[token] == 0
    assert report_counts["readable"] == counts["readable"] == 23
    assert report_counts["discussion"] == counts["discussion"] == 23
