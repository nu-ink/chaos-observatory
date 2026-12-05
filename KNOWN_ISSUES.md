# Known issues

This is a public register of verified defects and technical debt. Keep sensitive security findings out of this file. Items that still need validation belong in [Roadmap](ROADMAP.md), not in the confirmed list.

| ID | Priority | Status | Finding and impact | Next step |
| --- | --- | --- | --- | --- |
| CO-001 | P0 | Open | [GitHub Actions workflow](.github/workflows/pylint.yml) runs Pylint on Python 3.8–3.10, but [project metadata](pyproject.toml) requires 3.11+. The workflow does not run pytest. | Align the matrix and install the suite's dependencies; verify the resulting GitHub check. |
| CO-002 | P0 | Open | On a fresh checkout, the health-check test fails if `data/raw`, `data/normalized` or `reports` is absent. This reproduced on the unmodified baseline and the feed patch. | Initialize these directories in the test environment or isolate the health-check fixture. See [Testing](TESTING.md). |
| CO-003 | P1 | Open | [The source registry](ingest/sources.yaml) contains 20 repeated enabled source IDs with the same URLs. [The collector](ingest/rss_collector.py) iterates each row and appends to the same source/day JSONL path, so repeated polling can add duplicate raw records. | Validate duplicate handling and rerun behavior before removing entries; compare analyzer counts on fixed fixtures. |
| CO-004 | P1 | Open | [The main runner](run_pipeline.py) passes fixed paths and report-window flags; editing [the runtime configuration](config/chaos.yaml) does not override those arguments. | Inventory configuration ownership and document or consolidate the sources of truth. |

When closing an issue, record the commit and validation result rather than silently removing the entry.
