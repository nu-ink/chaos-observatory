"""Offline regressions for worker configuration and sequential collection."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from ingest import rss_collector

URLS = ["https://fixture.invalid/first.xml", "https://fixture.invalid/second.xml"]


@pytest.mark.parametrize(
    ("cli", "defaults", "expected"),
    [
        (None, {}, 1),
        (None, {"workers": 4}, 4),
        (8, {}, 8),
        (8, {"workers": 4}, 8),
        (1, {}, 1),
        (16, {}, 16),
        (None, {"workers": 1}, 1),
        (None, {"workers": 16}, 16),
        (8, {"workers": None}, 8),
    ],
)
def test_resolve_workers(cli, defaults, expected):
    assert rss_collector.resolve_workers(cli, defaults) == expected


@pytest.mark.parametrize("value", [0, -1, 17, True, False, "4", 4.5, None])
def test_resolve_workers_rejects_invalid_yaml(value):
    with pytest.raises(
        ValueError, match="invalid YAML configuration: defaults.workers"
    ):
        rss_collector.resolve_workers(None, {"workers": value})


@pytest.mark.parametrize("value", [0, -1, 17, True, False, "4", 4.5])
def test_resolve_workers_rejects_invalid_cli(value):
    with pytest.raises(ValueError, match="argument --workers:"):
        rss_collector.resolve_workers(value, {})


@pytest.fixture
def worker_collection(tmp_path, monkeypatch):
    registry = tmp_path / "sources.yaml"
    outdir = tmp_path / "raw"

    def configure(worker_setting=""):
        registry.write_text(
            "defaults:\n"
            "  fetch_timeout_sec: 7\n"
            "  user_agent: Worker-Test/1.0\n" + worker_setting + "sources:\n"
            "  - id: fixture\n"
            "    feeds:\n" + "".join(f"      - url: {url}\n" for url in URLS),
            encoding="utf-8",
        )
        return ["--sources", str(registry), "--outdir", str(outdir), "--sleep", "0.25"]

    sleep = Mock()
    monkeypatch.setattr(rss_collector.time, "sleep", sleep)
    return configure, outdir, sleep


@pytest.mark.parametrize(
    ("yaml_setting", "cli", "expected"),
    [
        ("", [], 1),
        ("  workers: 4\n", [], 4),
        ("  workers: 1\n", [], 1),
        ("  workers: 16\n", [], 16),
        ("", ["--workers", "1"], 1),
        ("", ["--workers", "16"], 16),
        ("", ["--workers", "8"], 8),
        ("  workers: 4\n", ["--workers", "8"], 8),
        ("  workers: null\n", ["--workers", "2"], 2),
    ],
)
def test_worker_configuration_selects_execution_mode(
    worker_collection, monkeypatch, capsys, yaml_setting, cli, expected
):
    configure, outdir, sleep = worker_collection
    args = configure(yaml_setting) + cli
    if expected > 1:
        args += ["--sleep", "0"]
    requested = []

    def fake_get(url, *, headers, timeout):
        assert headers == {"User-Agent": "Worker-Test/1.0"}
        assert timeout == 7
        # The previous feed must be written before the next request starts.
        if requested and expected == 1:
            files = list(outdir.glob("*/fixture.jsonl"))
            assert len(files) == 1
            rows = files[0].read_text(encoding="utf-8").splitlines()
            assert [json.loads(row)["item"]["title"] for row in rows] == requested
            sleep.assert_called_once_with(0.25)
        requested.append(url)
        content = (
            '<rss version="2.0"><channel><title>Fixture</title>'
            "<link>https://fixture.invalid/</link><description>Offline</description>"
            f"<item><title>{url}</title><link>{url}</link></item></channel></rss>"
        ).encode()
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    monkeypatch.setattr(rss_collector.requests, "get", fake_get)
    result = rss_collector.collect(args)

    assert requested == URLS
    assert result is not None
    assert (result.status, result.attempted, result.succeeded, result.failed) == (
        "ok",
        2,
        2,
        0,
    )
    assert result.total_written == 2
    rows = (outdir / result.day / "fixture.jsonl").read_text(encoding="utf-8")
    assert [json.loads(row)["item"]["title"] for row in rows.splitlines()] == URLS
    assert sleep.call_args_list == ([call(0.25), call(0.25)] if expected == 1 else [])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["event"] == "collector_start"
    assert events[0]["workers_configured"] == expected
    assert events[0]["workers_effective"] == expected
    assert events[0]["execution_mode"] == (
        "sequential" if expected == 1 else "concurrent"
    )


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "17", "true", "false", "1.0", "4.5", '"4"', "null", "[]", "{}"],
)
def test_invalid_yaml_workers_have_no_collection_side_effects(
    worker_collection, monkeypatch, capsys, value
):
    configure, outdir, sleep = worker_collection
    args = configure(f"  workers: {value}\n")
    request = Mock()
    write = Mock()
    monkeypatch.setattr(rss_collector.requests, "get", request)
    monkeypatch.setattr(rss_collector, "write_jsonl", write)

    assert rss_collector.main(args) == 2

    captured = capsys.readouterr()
    assert "invalid YAML configuration: defaults.workers" in captured.err
    assert "integer between 1 and 16" in captured.err
    assert not captured.out
    request.assert_not_called()
    write.assert_not_called()
    sleep.assert_not_called()
    assert not outdir.exists()


@pytest.mark.parametrize("value", ["0", "-1", "17", "1.5", "true", "null", "text"])
def test_invalid_cli_workers_have_no_collection_side_effects(
    worker_collection, monkeypatch, capsys, value
):
    configure, outdir, sleep = worker_collection
    args = configure("  workers: 4\n") + ["--workers", value]
    request = Mock()
    write = Mock()
    monkeypatch.setattr(rss_collector.requests, "get", request)
    monkeypatch.setattr(rss_collector, "write_jsonl", write)

    with pytest.raises(SystemExit) as error:
        rss_collector.main(args)

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "argument --workers:" in captured.err
    assert not captured.out
    request.assert_not_called()
    write.assert_not_called()
    sleep.assert_not_called()
    assert not outdir.exists()
