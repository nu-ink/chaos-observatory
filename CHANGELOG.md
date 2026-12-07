# Changelog

Record completed changes only. Entries use UTC dates, newest first. Link to a commit or test evidence where available.

## 2026-12-07

- CO-ING-001: Stop the deterministic pipeline before normalization or report generation when no feed is usable. Report attempted, successful and failed feed counts. Valid empty feeds and partial outages still proceed. Added offline pipeline tests for populated, empty, partial, malformed, unconfigured and total-outage cases. The baseline reproduced a false success with existing raw data; the patched suite passed all 69 tests on Python 3.11 and 3.12. Performance was not measured.

## 2026-12-06

- CO-PKG-001: Configured setuptools package discovery, excluded runtime data and logs from wheels, and added editable-install and wheel validation to CI on Python 3.11 and 3.12.

## 2026-12-05

- Updated GitHub Actions for Python 3.11 and 3.12: focused syntax/undefined-name lint, runtime-directory setup and full pytest on pushes and pull requests. Added a workflow regression test. Both matrix versions passed locally and in [hosted CI](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890) (59 tests each).

- Added four enabled feeds: USGS magnitude 4.5+ earthquakes, AllAfrica, MercoPress Latin America, and Bank of Japan. Added four offline tests that cover collection and normalization. Full suite: **58 passed** on Python 3.12 after creating the required runtime directories in the test checkout. [Feed and test commit](https://github.com/nu-ink/chaos-observatory/commit/70ccc92a6104a137062438ed3dbac2ebb5e9ce11).
- Clarified README setup, CLI behavior, test instructions and systemd scheduling. Validated shell syntax for 19 embedded command examples. [README commit](https://github.com/nu-ink/chaos-observatory/commit/7deb4ae802c6c9321a69dd374f529d64789366e8).
- Established the project roadmap, known-issues register, architecture guide, test procedures and research notes, with a documentation index in the README.
