"""One measured collector subprocess; normalization is outside this process."""

import argparse
import json
from pathlib import Path

from benchmarks.resources import process_resources
from ingest import rss_collector


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", type=Path, required=True)
    args, collector_args = parser.parse_known_args(argv)
    try:
        return rss_collector.main(collector_args)
    finally:
        args.resources.write_text(
            json.dumps(process_resources(), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    raise SystemExit(main())
