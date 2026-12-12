"""Bounded retrieval scheduling; callers process ordered results on their thread.

Only configured hostnames are throttled: redirects, shared backend infrastructure,
and different domains belonging to one publisher are outside this guarantee.
Hostnames are case-folded, IDNA encoded, and stripped of a trailing DNS dot; ports
and schemes do not split host groups. Invalid HTTP(S) hostnames fail validation
before any jobs are submitted, with only the job index in the error message.

Job metadata uses O(number of feeds) memory. At most 2 * workers jobs are submitted
but not yet yielded, including at most workers in-flight futures. Parsed results
therefore use O(workers * feed size) memory, plus the one result held by the caller.
The limit bounds result count, not individual HTTP response size. Backpressure can
reduce parallelism behind a slow early feed. One admission slot is reserved for
the next ordered job whenever it is still pending, so backpressure cannot deadlock.

Cooldown uses the high-resolution monotonic perf_counter clock. It starts when
the scheduling thread observes completion (including expected
failures), conservatively extending the minimum delay if the caller is processing.
Scheduling delay measures time from scheduler start to submission, including host
cooldown, capacity waits, and consumer backpressure. workers_effective in collector
logs is configured pool capacity; peak_in_flight counts submitted, unharvested
futures, rather than claiming that all were executing simultaneously.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from ipaddress import ip_address
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from concurrent.futures import Future

    from ingest.rss_collector import FeedJob, FetchResult


@dataclass
class SchedulerStats:
    distinct_hostnames: int = 0
    peak_in_flight: int = 0
    peak_outstanding: int = 0


def normalize_hostname(url: str) -> str:
    """Return a canonical configured HTTP(S) hostname, or reject invalid input."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme not in ("http", "https") or not host:
            raise ValueError("missing HTTP(S) hostname")
        # Accessing port also rejects malformed or out-of-range ports.
        if parts.port is not None and parts.port == 0:
            raise ValueError("invalid port")
        host = host.removesuffix(".").encode("idna").decode("ascii").lower()
        try:
            return str(ip_address(host))
        except ValueError:
            if len(host) > 253 or not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in host.split(".")
            ):
                raise ValueError("invalid DNS hostname") from None
        return host
    except (ValueError, UnicodeError, TypeError, AttributeError):
        raise ValueError("invalid configured HTTP(S) hostname") from None


def schedule_fetches(
    jobs: Iterable[FeedJob],
    fetch: Callable[[FeedJob], FetchResult],
    workers: int,
    cooldown: float,
    stats: SchedulerStats | None = None,
    *,
    clock: Callable[[], float] = time.perf_counter,
    pause: Callable[[float], None] = time.sleep,
) -> Generator[FetchResult, None, None]:
    """Fetch eligible hosts with bounded admission and yield in original order.

    Close this generator on consumer errors to join the pool before returning.
    Exceptions from fetch propagate through Future.result(); no retries are made.
    """
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer between 1 and 16")
    ordered = sorted(jobs, key=lambda job: job.index)
    if len({job.index for job in ordered}) != len(ordered):
        raise ValueError("feed job indexes must be unique")
    queues: dict[str, deque[FeedJob]] = {}
    for job in ordered:
        try:
            host = normalize_hostname(job.feed.url)
        except ValueError:
            raise ValueError(
                f"feed job {job.index} has an invalid configured hostname"
            ) from None
        queues.setdefault(host, deque()).append(job)
    stats = stats if stats is not None else SchedulerStats()
    stats.distinct_hostnames = len(queues)
    if not ordered:
        return

    cooldown = max(cooldown, 0.0)
    limit = 2 * workers
    started = clock()
    active: dict[Future[FetchResult], tuple[str, FeedJob, float]] = {}
    busy_hosts: set[str] = set()
    ready_at: dict[str, float] = {}
    buffered: dict[int, FetchResult] = {}
    position = 0
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="rss-fetch"
    ) as pool:
        while position < len(ordered):
            while position < len(ordered) and ordered[position].index in buffered:
                result = buffered.pop(ordered[position].index)
                position += 1
                yield result
                # Do not retain an extra parsed result after the consumer resumes.
                del result
            if position == len(ordered):
                break
            needed = ordered[position].index

            while len(active) < workers and len(active) + len(buffered) < limit:
                now = clock()
                outstanding = len(active) + len(buffered)
                needed_pending = not any(
                    job.index == needed for _, job, _ in active.values()
                )
                eligible = [
                    (queue[0].index, host)
                    for host, queue in queues.items()
                    if queue
                    and host not in busy_hosts
                    and ready_at.get(host, started) <= now
                    and (
                        not needed_pending
                        or outstanding < limit - 1
                        or queue[0].index == needed
                    )
                ]
                if not eligible:
                    break
                _index, host = min(eligible)
                job = queues[host].popleft()
                future = pool.submit(fetch, job)
                active[future] = (host, job, now)
                busy_hosts.add(host)
                stats.peak_in_flight = max(stats.peak_in_flight, len(active))
                stats.peak_outstanding = max(stats.peak_outstanding, outstanding + 1)

            now = clock()
            outstanding = len(active) + len(buffered)
            needed_pending = not any(
                job.index == needed for _, job, _ in active.values()
            )
            deadlines = [
                ready_at[host]
                for host, queue in queues.items()
                if queue
                and host not in busy_hosts
                and len(active) < workers
                and outstanding < limit
                and (
                    not needed_pending
                    or outstanding < limit - 1
                    or queue[0].index == needed
                )
                and ready_at.get(host, started) > now
            ]
            delay = min(deadlines) - now if deadlines else None
            if active:
                done, _pending = wait(
                    active, timeout=delay, return_when=FIRST_COMPLETED
                )
                while done:
                    future = done.pop()
                    host, job, submitted = active.pop(future)
                    busy_hosts.remove(host)
                    ready_at[host] = clock() + cooldown
                    buffered[job.index] = replace(
                        future.result(), schedule_seconds=submitted - started
                    )
                    del future
            elif delay is not None:
                pause(delay)
            else:
                raise RuntimeError("feed scheduler cannot make progress")
