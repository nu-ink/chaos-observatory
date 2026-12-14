"""Scout tests are socket-disabled and use explicit, synthetic evidence."""

import socket
from datetime import datetime, timedelta, timezone
from importlib.resources import files
from pathlib import Path

import pytest

from chaos_observatory.scout.config import Config
from chaos_observatory.scout.discovery import candidate
from chaos_observatory.scout.models import Response
from chaos_observatory.scout.registry import Registry


class Clock:
    def __init__(self):
        self.seconds = 0.0
        self.start = datetime(2026, 12, 1, tzinfo=timezone.utc)

    def now(self):
        return self.start + timedelta(seconds=self.seconds)

    def monotonic(self):
        return self.seconds

    def pause(self, seconds):
        self.seconds += seconds


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Scout regression attempted a real network connection")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def config(tmp_path):
    return Config(
        {
            "per_host_cooldown_seconds": 0,
            "coverage_objectives": {
                "region": {"fixture-region": 2},
                "category": {"fixture-topic": 2},
            },
        },
        workspace=tmp_path,
    )


@pytest.fixture
def demo_path():
    return Path(str(files("chaos_observatory.scout").joinpath("demo")))


@pytest.fixture
def rss(demo_path):
    return (demo_path / "news.xml").read_bytes()


@pytest.fixture
def response(rss):
    return Response(
        "https://public.example/feed", 200, {"content-type": "application/rss+xml"}, rss
    )


@pytest.fixture
def registry(config):
    value = Registry(config.path("database"))
    yield value
    value.close()


@pytest.fixture
def discovered(registry, clock):
    value = candidate(
        "https://public.example/feed",
        "test_fixture",
        "https://public.example/",
        clock.now(),
        classifications={
            "region": {
                "value": "fixture-region",
                "provenance": "synthetic test classification",
            },
            "category": {
                "value": "fixture-topic",
                "provenance": "synthetic test classification",
            },
        },
    )
    registry.discover(value)
    return value
