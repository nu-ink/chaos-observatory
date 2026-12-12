"""Offline concurrency checks using events and virtual cooldown clocks."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import feedparser
import pytest
import requests
import yaml

from ingest import rss_collector, scheduler


def make_jobs(hosts):
    feeds = [
        rss_collector.FeedConfig(f"https://{host}/{i}.xml")
        for i, host in enumerate(hosts)
    ]
    source = rss_collector.SourceConfig(
        "fixture", "Fixture", "rss", "global", "news", True, feeds
    )
    return [rss_collector.FeedJob(i, source, feed) for i, feed in enumerate(feeds)]


def fetched(job, error=None):
    return rss_collector.FetchResult(
        job,
        None if error else feedparser.FeedParserDict(entries=[], version="rss20"),
        error,
        0.125,
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://EXAMPLE.com/a", "example.com"),
        ("http://example.com.:8080/b", "example.com"),
        ("https://bücher.example/", "xn--bcher-kva.example"),
        ("https://xn--bcher-kva.example/", "xn--bcher-kva.example"),
        ("http://127.0.0.1/a", "127.0.0.1"),
        ("https://[2001:0db8::1]:443/", "2001:db8::1"),
    ],
)
def test_hostname_normalization(url, expected):
    assert scheduler.normalize_hostname(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "missing-host",
        "https:///a",
        "https://[broken/",
        "ftp://example.com/",
        "https://bad host/a",
        "https://example.com:bad/",
        "https://-bad.example/",
        "https://user:password@/private?token=secret",
        None,
    ],
)
def test_invalid_hostname_is_explicit_and_sanitized(url):
    jobs = make_jobs(["valid.example"])
    jobs[0].feed.url = url
    fetch = Mock()
    with pytest.raises(
        ValueError, match="feed job 0 has an invalid configured hostname"
    ) as error:
        list(scheduler.schedule_fetches(jobs, fetch, 4, 0))
    assert "password" not in str(error.value)
    assert "secret" not in str(error.value)
    fetch.assert_not_called()


def test_empty_jobs_do_not_create_a_pool(monkeypatch):
    pool = Mock(side_effect=AssertionError("no pool needed"))
    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", pool)
    assert list(scheduler.schedule_fetches([], fetched, 16, 1)) == []
    pool.assert_not_called()


@pytest.mark.parametrize("workers", [0, 17, True, 2.5])
def test_scheduler_rejects_invalid_capacity(workers):
    with pytest.raises(ValueError, match="workers must be an integer"):
        list(scheduler.schedule_fetches([], fetched, workers, 0))


def test_scheduler_rejects_duplicate_indexes():
    jobs = make_jobs(["a.example"])
    with pytest.raises(ValueError, match="indexes must be unique"):
        list(scheduler.schedule_fetches(jobs + jobs, fetched, 2, 0))


@pytest.mark.parametrize("workers", [2, 4, 16])
def test_actual_parallelism_is_bounded_by_pool_capacity(workers):
    jobs = make_jobs([f"host{i}.example" for i in range(workers * 2)])
    barrier = Barrier(workers)
    lock = Lock()
    active = peak = 0
    main_thread = get_ident()

    def fetch(job):
        nonlocal active, peak
        assert get_ident() != main_thread
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=10)
            return fetched(job)
        finally:
            with lock:
                active -= 1

    stats = scheduler.SchedulerStats()
    results = list(scheduler.schedule_fetches(jobs, fetch, workers, 0, stats))
    assert [result.job.index for result in results] == list(range(len(jobs)))
    assert peak == workers
    assert stats.peak_in_flight <= workers
    assert stats.peak_outstanding <= 2 * workers
    assert stats.distinct_hostnames == len(jobs)


def test_more_workers_than_jobs():
    jobs = make_jobs(["a.example", "b.example"])
    assert [r.job.index for r in scheduler.schedule_fetches(jobs, fetched, 16, 0)] == [
        0,
        1,
    ]


def test_sparse_indexes_are_returned_in_original_sequence_order():
    jobs = make_jobs(["a.example", "b.example"])
    jobs = [
        rss_collector.FeedJob(9, jobs[0].source, jobs[0].feed),
        rss_collector.FeedJob(2, jobs[1].source, jobs[1].feed),
    ]
    assert [r.job.index for r in scheduler.schedule_fetches(jobs, fetched, 4, 0)] == [
        2,
        9,
    ]


def test_cooling_host_can_resume_while_another_host_is_still_active(monkeypatch):
    jobs = make_jobs(["a.example", "a.example", "b.example"])
    now = 0.0
    submissions = []
    pending = {}
    timeouts = []

    class ControlledPool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            assert not pending

        def submit(self, fetch, job):
            future = Future()
            pending[job.index] = (future, fetch, job)
            submissions.append((job.index, now))
            return future

    def complete(index):
        future, fetch, job = pending.pop(index)
        future.set_result(fetch(job))
        return {future}, set()

    def wait(_futures, *, timeout, return_when):
        nonlocal now
        assert return_when == scheduler.FIRST_COMPLETED
        timeouts.append(timeout)
        if 0 in pending:
            return complete(0)
        if timeout is not None:
            now += timeout
            return set(), set()
        if 1 in pending:
            return complete(1)
        now = 10.0
        return complete(2)

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", ControlledPool)
    monkeypatch.setattr(scheduler, "wait", wait)
    results = list(scheduler.schedule_fetches(jobs, fetched, 2, 5, clock=lambda: now))
    assert [r.job.index for r in results] == [0, 1, 2]
    assert submissions == [(0, 0.0), (2, 0.0), (1, 5.0)]
    assert timeouts == [None, 5.0, None, None]


def test_busy_host_does_not_starve_a_later_independent_host():
    jobs = make_jobs(["same.example"] * 12 + ["other.example"])
    other_started = Event()
    lock = Lock()
    active_hosts = set()
    started = []

    def fetch(job):
        host = scheduler.normalize_hostname(job.feed.url)
        with lock:
            assert host not in active_hosts
            active_hosts.add(host)
            started.append(job.index)
        try:
            if job.index == 0:
                assert other_started.wait(10)
            elif job.index == 12:
                other_started.set()
            return fetched(job)
        finally:
            with lock:
                active_hosts.remove(host)

    results = list(scheduler.schedule_fetches(jobs, fetch, 2, 0))
    assert started[:2] == [0, 12]
    assert [r.job.index for r in results] == list(range(13))


@pytest.mark.parametrize("failure", [False, True])
def test_same_host_cooldown_includes_failures_without_busy_waiting(
    monkeypatch, failure
):
    jobs = make_jobs(["EXAMPLE.com", "example.com.", "example.com"])
    now = 0.0
    starts = []
    pauses = []
    original_wait = scheduler.wait
    waits = Mock(wraps=original_wait)
    monkeypatch.setattr(scheduler, "wait", waits)

    def pause(seconds):
        nonlocal now
        assert seconds > 0
        pauses.append(seconds)
        now += seconds

    def fetch(job):
        starts.append(now)
        return fetched(
            job, requests.Timeout("offline") if failure and job.index == 0 else None
        )

    results = list(
        scheduler.schedule_fetches(
            jobs,
            fetch,
            4,
            2.5,
            clock=lambda: now,
            pause=pause,
        )
    )
    assert starts == [0.0, 2.5, 5.0]
    assert pauses == [2.5, 2.5]
    assert waits.call_count == 3
    assert (results[0].error is not None) == failure
    assert [r.schedule_seconds for r in results] == starts


def test_buffer_bound_and_reserved_slot_prevent_deadlock(monkeypatch):
    # Many early same-host jobs plus later independent results exercise the reserve.
    jobs = make_jobs(["slow.example"] * 5 + [f"host{i}.example" for i in range(12)])
    first_release = Event()
    full = Event()
    starts = []
    lock = Lock()
    stats = scheduler.SchedulerStats()
    original_wait = scheduler.wait

    def observe_wait(futures, **kwargs):
        if stats.peak_outstanding == 4:
            full.set()
        return original_wait(futures, **kwargs)

    def fetch(job):
        with lock:
            starts.append(job.index)
        if job.index == 0:
            assert first_release.wait(10)
        return fetched(job)

    monkeypatch.setattr(scheduler, "wait", observe_wait)
    with ThreadPoolExecutor(max_workers=1) as consumer:
        future = consumer.submit(
            list, scheduler.schedule_fetches(jobs, fetch, 2, 0, stats)
        )
        try:
            assert full.wait(10)
            with lock:
                assert len(starts) <= 4
            assert stats.peak_outstanding == 4
        finally:
            first_release.set()
        results = future.result(timeout=10)
    assert [r.job.index for r in results] == list(range(len(jobs)))
    assert stats.peak_outstanding <= 4


def test_cooldown_with_full_reorder_buffer_keeps_next_job_admissible():
    jobs = make_jobs(["same.example"] * 4 + [f"other{i}.example" for i in range(12)])
    now = 0.0

    def pause(seconds):
        nonlocal now
        now += seconds

    stats = scheduler.SchedulerStats()
    results = list(
        scheduler.schedule_fetches(
            jobs,
            fetched,
            2,
            1,
            stats,
            clock=lambda: now,
            pause=pause,
        )
    )
    assert [r.job.index for r in results] == list(range(len(jobs)))
    assert stats.peak_outstanding <= 4
    assert now >= 3


def test_unexpected_exception_joins_running_workers(monkeypatch):
    jobs = make_jobs(["bug.example", "slow.example"])
    second_started = Event()
    release = Event()
    shutdown_started = Event()
    pools = []

    class TrackingPool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

        def shutdown(self, *args, **kwargs):
            shutdown_started.set()
            return super().shutdown(*args, **kwargs)

    def fetch(job):
        if job.index == 0:
            assert second_started.wait(10)
            raise RuntimeError("programming bug")
        second_started.set()
        assert release.wait(10)
        return fetched(job)

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", TrackingPool)
    with ThreadPoolExecutor(max_workers=1) as consumer:
        future = consumer.submit(list, scheduler.schedule_fetches(jobs, fetch, 2, 0))
        try:
            assert shutdown_started.wait(10)
            assert not future.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="programming bug"):
            future.result(timeout=10)
    assert len(pools) == 1
    assert all(not thread.is_alive() for thread in pools[0]._threads)


@pytest.fixture
def offline_collection(tmp_path, monkeypatch):
    urls = ["https://a.example/0", "https://b.example/1", "https://a.example/2"]
    registry = tmp_path / "sources.yaml"
    registry.write_text(
        yaml.safe_dump(
            {"sources": [{"id": "fixture", "feeds": [{"url": url} for url in urls]}]}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(rss_collector, "_utc_now_iso", lambda: "fixed timestamp")
    sleep = Mock()
    monkeypatch.setattr(rss_collector.time, "sleep", sleep)
    return urls, registry, tmp_path, sleep


@pytest.mark.parametrize("workers", [1, 4])
def test_collection_equivalence_order_and_serialized_persistence(
    offline_collection, monkeypatch, capsys, workers
):
    urls, registry, tmp_path, sleep = offline_collection
    main_thread = get_ident()
    original_agent = feedparser.USER_AGENT
    later_finished = Event()
    original_normalize = rss_collector.normalize_entry_minimal
    original_write = rss_collector.write_jsonl
    original_emit = rss_collector.emit_event
    normalized = []

    def get(url, **_kwargs):
        if workers > 1:
            assert get_ident() != main_thread
            if url == urls[0]:
                assert later_finished.wait(10)
            if url == urls[1]:
                later_finished.set()
        else:
            assert get_ident() == main_thread
        xml = (
            '<rss version="2.0"><channel><title>Fixture</title>'
            "<link>https://fixture.invalid/</link><description>Offline</description>"
            f"<item><title>{url}</title><link>{url}</link></item></channel></rss>"
        ).encode()
        return SimpleNamespace(content=xml, raise_for_status=lambda: None)

    def normalize(entry):
        assert get_ident() == main_thread
        value = original_normalize(entry)
        normalized.append(value)
        return value

    def write(path, rows):
        assert get_ident() == main_thread
        return original_write(path, rows)

    def log(event, **kwargs):
        assert get_ident() == main_thread
        original_emit(event, **kwargs)

    monkeypatch.setattr(rss_collector.requests, "get", get)
    monkeypatch.setattr(rss_collector, "normalize_entry_minimal", normalize)
    monkeypatch.setattr(rss_collector, "write_jsonl", write)
    monkeypatch.setattr(rss_collector, "emit_event", log)
    if workers == 1:
        monkeypatch.setattr(
            scheduler,
            "ThreadPoolExecutor",
            Mock(side_effect=AssertionError("sequential")),
        )
    result = rss_collector.collect(
        [
            "--sources",
            str(registry),
            "--outdir",
            str(tmp_path / "raw"),
            "--workers",
            str(workers),
            "--sleep",
            "0",
        ]
    )
    assert (
        result.status,
        result.attempted,
        result.succeeded,
        result.failed,
        result.total_written,
    ) == ("ok", 3, 3, 0, 3)
    rows = [
        json.loads(line)
        for line in (tmp_path / "raw" / result.day / "fixture.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["item"]["link"] for row in rows] == urls
    assert [row["item"] for row in rows] == normalized
    assert [row["item"] for row in rows] == [
        {
            "title": url,
            "link": url,
            "published": None,
            "summary": None,
            "raw": {
                "title": url,
                "title_detail": {
                    "type": "text/plain",
                    "language": None,
                    "base": "",
                    "value": url,
                },
                "links": [{"rel": "alternate", "type": "text/html", "href": url}],
                "link": url,
            },
        }
        for url in urls
    ]
    assert feedparser.USER_AGENT == original_agent
    assert sleep.call_count == (3 if workers == 1 else 0)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["workers_effective"] == workers
    assert events[0]["execution_mode"] == (
        "sequential" if workers == 1 else "concurrent"
    )
    assert events[-1]["ingestion_seconds"] >= 0
    assert all(
        event["schedule_seconds"] >= 0
        for event in events
        if event["event"] == "feed_fetched"
    )


def test_processing_bug_closes_scheduler_and_joins_pool(
    offline_collection, monkeypatch
):
    _urls, registry, tmp_path, _sleep = offline_collection
    pools = []

    class TrackingPool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", TrackingPool)
    monkeypatch.setattr(
        rss_collector,
        "fetch_job",
        lambda job, **_kwargs: rss_collector.FetchResult(
            job,
            feedparser.FeedParserDict(entries=[{"title": "item"}], version="rss20"),
            None,
            0.1,
        ),
    )
    monkeypatch.setattr(
        rss_collector, "normalize_entry_minimal", Mock(side_effect=TypeError("bug"))
    )
    with pytest.raises(TypeError, match="bug"):
        rss_collector.collect(
            [
                "--sources",
                str(registry),
                "--outdir",
                str(tmp_path / "raw"),
                "--workers",
                "4",
                "--sleep",
                "0",
            ]
        )
    assert pools
    assert all(not thread.is_alive() for pool in pools for thread in pool._threads)
    assert not (tmp_path / "raw").exists()
