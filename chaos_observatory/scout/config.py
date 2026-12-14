"""Packaged defaults and explicit, validated configuration overlays."""

import copy
import json
import math
from importlib.resources import files
from pathlib import Path

import yaml

from .models import ScoutError


def _merge(base: dict, overlay: dict) -> dict:
    for key, value in overlay.items():
        if key not in base:
            raise ScoutError("unknown_configuration_key")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ScoutError("invalid_configuration_mapping")
            if key == "coverage_objectives":
                if set(value) - set(base[key]):
                    raise ScoutError("unknown_coverage_dimension")
                base[key].update(value)
            else:
                _merge(base[key], value)
        else:
            base[key] = value
    return base


class Config:
    def __init__(self, values: dict | None = None, *, workspace: Path | None = None):
        defaults = json.loads(
            files(__package__).joinpath("defaults.json").read_text(encoding="utf-8")
        )
        self.values = _merge(defaults, copy.deepcopy(values or {}))
        self.workspace = (workspace or Path.home() / ".chaos-observatory").resolve()
        self.validate()

    def __getitem__(self, key):
        return self.values[key]

    def path(self, key: str) -> Path:
        if key == "source_registry" and self[key] is None:
            return Path(str(files("ingest").joinpath("sources.yaml")))
        path = Path(self[key]).expanduser()
        return (
            path.resolve() if path.is_absolute() else (self.workspace / path).resolve()
        )

    def validate(self):
        if self["source_registry"] is not None and (
            not isinstance(self["source_registry"], str)
            or not self["source_registry"].strip()
        ):
            raise ScoutError("invalid_source_registry_path")
        if self["schema_version"] != 1:
            raise ScoutError("unsupported_configuration_version")
        integers = (
            "workers",
            "per_host_concurrency",
            "max_redirects",
            "max_retries",
            "max_requests_per_campaign",
            "max_candidates_per_campaign",
            "max_response_bytes",
            "max_compressed_bytes",
            "max_entries_per_feed",
            "suspension_consecutive_failures",
        )
        for key in integers:
            value = self[key]
            minimum = 0 if key in {"max_redirects", "max_retries"} else 1
            if type(value) is not int or not minimum <= value <= 100_000_000:
                raise ScoutError("invalid_integer_limit")
        if self["workers"] > 32 or self["per_host_concurrency"] > self["workers"]:
            raise ScoutError("invalid_worker_limit")
        if self["max_redirects"] > 10 or self["max_retries"] > 10:
            raise ScoutError("invalid_retry_or_redirect_limit")
        for key in (
            "per_host_cooldown_seconds",
            "request_timeout_seconds",
            "retry_backoff_seconds",
            "max_retry_after_seconds",
            "stale_after_days",
            "maximum_evidence_age_hours",
        ):
            value = self[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ScoutError("invalid_time_limit")
        if self["request_timeout_seconds"] <= 0:
            raise ScoutError("invalid_timeout")
        if (
            not isinstance(self["user_agent"], str)
            or not self["user_agent"].strip()
            or any(char in self["user_agent"] for char in "\r\n")
        ):
            raise ScoutError("invalid_user_agent")
        weights = self["weights"]
        if (
            any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
                for v in weights.values()
            )
            or sum(weights.values()) != 100
        ):
            raise ScoutError("invalid_scoring_weights")
        thresholds = self["thresholds"]
        ordered = [
            thresholds[name]
            for name in ("investigate", "extended", "recommended", "excellent")
        ]
        if (
            any(type(v) not in (int, float) or not math.isfinite(v) for v in ordered)
            or not 0 <= ordered[0] < ordered[1] < ordered[2] < ordered[3] <= 100
        ):
            raise ScoutError("invalid_recommendation_thresholds")
        probation = self["probation"]
        for name in (
            "days",
            "minimum_observations",
            "minimum_distinct_dates",
            "minimum_interval_hours",
        ):
            if type(probation[name]) is not int or probation[name] < 1:
                raise ScoutError("invalid_probation_limit")
        for value in (
            probation["minimum_success_rate"],
            probation["minimum_identity_coverage"],
            probation["minimum_timestamp_coverage"],
            self["minimum_evidence_completeness"],
            self["overlap_threshold"],
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ScoutError("invalid_evidence_threshold")
        if not isinstance(self["approved_domains"], list) or any(
            not isinstance(v, str) for v in self["approved_domains"]
        ):
            raise ScoutError("invalid_approved_domains")
        if (
            not isinstance(self["conventional_paths"], list)
            or len(self["conventional_paths"]) > 10
            or any(
                not isinstance(v, str) or not v.startswith("/") or v.startswith("//")
                for v in self["conventional_paths"]
            )
        ):
            raise ScoutError("invalid_conventional_paths")
        for key in ("database", "reports"):
            if not isinstance(self[key], str) or not self[key]:
                raise ScoutError("invalid_storage_path")
            output = self.path(key)
            if output == self.path("source_registry"):
                raise ScoutError("production_registry_is_read_only")
            for root in (
                self.workspace / "data",
                self.workspace / "reports",
                self.workspace / "storage",
                self.workspace / "ingest",
            ):
                if output.is_relative_to(root) and not (
                    output.is_relative_to(self.workspace / "data/scout")
                    or output.is_relative_to(self.workspace / "reports/scout")
                ):
                    raise ScoutError("protected_operational_output_path")
        if (
            self["fingerprinting"]["algorithm"] != "sha256"
            or type(self["fingerprinting"]["maximum_text_characters"]) is not int
            or self["fingerprinting"]["maximum_text_characters"] < 1
        ):
            raise ScoutError("invalid_fingerprint_settings")
        for dimension, targets in self["coverage_objectives"].items():
            if (
                dimension not in {"region", "category"}
                or not isinstance(targets, dict)
                or any(
                    not isinstance(k, str) or type(v) is not int or v < 1
                    for k, v in targets.items()
                )
            ):
                raise ScoutError("invalid_coverage_objectives")


def load_config(
    path: Path | None = None,
    *,
    workspace: Path | None = None,
    overrides: dict | None = None,
) -> Config:
    values = {}
    if path is not None:
        path = path.resolve()
        try:
            values = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            raise ScoutError("invalid_configuration_file") from None
        if not isinstance(values, dict):
            raise ScoutError("invalid_configuration_file")
        if workspace is None:
            workspace = (
                path.parent.parent if path.parent.name == "config" else path.parent
            )
    if overrides:
        values.update({k: v for k, v in overrides.items() if v is not None})
    return Config(values, workspace=workspace)
