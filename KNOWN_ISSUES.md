# Known issues

This is a public register of verified defects and technical debt. Keep sensitive security findings out of this file. Items that still need validation belong in [Roadmap](ROADMAP.md), not in the confirmed list.

| ID | Priority | Status | Finding and impact | Next step |
| --- | --- | --- | --- | --- |
| CO-001 | P0 | Closed | The former workflow ran Pylint on Python 3.8–3.10 without pytest, but [project metadata](pyproject.toml) requires 3.11+. [The updated workflow](.github/workflows/pylint.yml) runs focused lint and pytest on 3.11 and 3.12. | [Hosted lint and pytest passed on both versions](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890). |
| CO-002 | P0 | Closed | The health-check test failed in a fresh checkout without runtime directories. | Tests now stage a temporary project and CI no longer bootstraps runtime directories. Real preflight validation is unchanged. See [Testing](TESTING.md). |
| CO-003 | P1 | Fixed | Repeated enabled source IDs and URLs caused duplicate polling. The registry cleanup in [8138f6c](https://github.com/nu-ink/chaos-observatory/commit/8138f6c1ceb91963133cd6f13c2705ac58665d24) removed that configuration issue. | Same-day replay is a separate issue (CO-DATA-001). |
| CO-004 | P1 | Open | [The main runner](run_pipeline.py) passes fixed paths and report-window flags; editing [the runtime configuration](config/chaos.yaml) does not override those arguments. | Inventory configuration ownership and document or consolidate the sources of truth. |
| CO-PKG-001 | P1 High | Fix implemented | Setuptools rejected editable installs after detecting multiple top-level directories in the flat layout. | [Explicit discovery](pyproject.toml) now limits source packages; the CI matrix installs editable, builds a wheel and checks its contents. See [Testing](TESTING.md). |
| CO-ING-001 | P1 | Fixed | The collector could return zero after all feeds failed, allowing the pipeline to publish a report from stale same-day raw data. | [Offline regression tests](tests/test_pipeline_source_health.py) verify nonzero exits and unchanged prior output after total failure. |
| CO-ING-002 | P1 | Fixed | A partial collection outage could produce the same silence indicators as a valid empty feed, without disclosing the known gap. | Pipeline-produced reports now identify partial collection for that UTC run date. Historical coverage and term-level attribution are not tracked. See [Testing](TESTING.md). |
| CO-DATA-001 | P1 | Fixed | Same-day feed replays appended repeated raw observations and inflated normalized, analyzer and report counts. | Normalization keeps the first row per source and exact URL in each input file. Raw observations are unchanged; cross-day and semantic matches are out of scope. |

When closing an issue, record the commit and validation result rather than silently removing the entry.
