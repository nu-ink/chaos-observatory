# Behemoth Scout operations (CO-SRC-004)

The installation described here is prepared for deployment. Its actual deployment
and timer state are recorded in [the validation report](CO-SRC-004.md); these
instructions alone do not establish that Behemoth is running Scout.

## Architecture and boundaries

One systemd calendar timer starts the existing Scout `run` command in operational
mode. Each invocation uses a new UUID, discovers from reviewed pages, merges existing
candidate identities, validates eligible candidates, evaluates stored evidence,
writes reports and exits. There is no daemon, cron entry or workstation scheduler.
The existing database campaign lock also covers manual CLI invocations. Operational
runs skip candidates on current human rejection, suspension or quarantine holds;
explicit operator reevaluation remains available through the existing CLI.

The calendar is `*-*-* 00/2:00:00 UTC`, with no randomized delay, one-minute accuracy
and `Persistent=true`. Its twelve UTC slots are 00, 02, 04, 06, 08, 10, 12, 14, 16,
18, 20 and 22 hours. Systemd coalesces missed calendar events and does not start a
second instance of an already running oneshot. See the upstream
[timer semantics](https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html).
The 45-minute start timeout bounds the whole service invocation. The service exits
between campaigns. Never enable `scout.service` as a continuously running process.

| Location | Ownership / purpose |
| --- | --- |
| `/opt/chaos-observatory/releases/<sha>` | root-owned, directories 0755; exact committed source, manifest, native venv and installed wheel |
| `/opt/chaos-observatory/current` | atomic pointer to a versioned release |
| `/etc/chaos` | root:chaos-scout, 0750 |
| `/etc/chaos/scout.yaml` | root:chaos-scout, 0640; validated configuration |
| `/etc/chaos/reviewed-scout-seeds.yaml` | root:chaos-scout, 0640; reviewed page seeds |
| `/etc/chaos/source-registry.yaml` | root:chaos-scout, 0640; verified read-only production-registry snapshot for duplicate detection |
| `/var/lib/chaos-scout` | chaos-scout:chaos-scout, 0750; persistent workspace |
| `/var/lib/chaos-scout/data/scout/scout.db` | dedicated SQLite evidence, shared across upgrades |
| `/var/lib/chaos-scout/reports/scout` | per-campaign Markdown/JSON and explicit exports |
| `/var/backups/chaos-scout` | administrator-only deployment snapshots and consistent backups |
| `/etc/systemd/system/scout.service`, `scout.timer` | root-owned, 0644 |

The system account has no interactive shell, SSH keys, sudo rights or extra groups.
Code and configuration are read only to it; service hardening additionally uses
`ProtectSystem=strict`, `ProtectHome`, private temporary/device namespaces, no new
privileges, empty capabilities and restricted address families. Only the workspace
is writable through the service's `ReadWritePaths`. Actual target compatibility
must be established by deployment validation; see
[systemd execution controls](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html).

## Release preparation and authorized target checks

Do development only on `feature/co-src-004-autonomous-scout`. This branch depends on
the committed and validated CO-SRC-003 implementation; it is not based on current
main, which lacks Scout. Do not push or merge as part of deployment.

From the clean, tested checkout, package the exact committed release:

```bash
RELEASE_ARCHIVE=/var/tmp/co-src-004-release.tar
python3 scripts/scout_deployment.py package --output "$RELEASE_ARCHIVE"
sha256sum "$RELEASE_ARCHIVE"
```

The packager refuses dirty worktrees and existing output files. It reads source
bytes from `git show <commit>:<path>`, includes per-file SHA-256 provenance and the
full commit in `REVISION`, and excludes environments, runtime data and experiments.
Retain the printed commit/digest with the artifact. The digest is an integrity
check supplied by the trusted operator, not a substitute for authenticating SSH.
If the artifact was prepared on Windows, transfer that exact artifact and its
recorded digest to I-exist; do not expect the unpushed branch to exist remotely.

Run on I-exist using its existing authorized SSH trust and key:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes \
  sicada@behemoth.local 'hostname; uname -m; python3 --version; uptime'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
  sicada@behemoth.local 'sudo -n true && echo SUDO_AVAILABLE'
```

Require hostname `behemoth` and architecture `aarch64`. Record Debian/Python versions,
existing Scout units/timers, identities, filesystem permissions and available disk.
Inspect `systemctl cat chaos-observatory.service` and the deployed pipeline's actual
configuration to establish its authoritative source registry. Do not assume that a
development registry copy is authoritative. The example below uses the existing
project registry path only after that verification.

Verify the artifact digest before extracting its fixed deployment inputs on I-exist:

```bash
STAGE=$(mktemp -d)
tar -xf "$RELEASE_ARCHIVE" -C "$STAGE" scripts/scout_deployment.py \
  scripts/deploy_scout_behemoth.sh scripts/verify_scout_behemoth.sh \
  scripts/rollback_scout_behemoth.sh config/scout-behemoth.example.yaml \
  config/reviewed-scout-seeds.example.yaml
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes sicada@behemoth.local \
  'umask 077; mkdir -p /home/sicada/co-src-004-stage'
scp -o BatchMode=yes -o StrictHostKeyChecking=yes "$RELEASE_ARCHIVE" \
  "$STAGE/scripts/scout_deployment.py" "$STAGE/config/scout-behemoth.example.yaml" \
  "$STAGE/config/reviewed-scout-seeds.example.yaml" \
  sicada@behemoth.local:/home/sicada/co-src-004-stage/
```

Do not disable host checking, change SSH/firewall settings, transfer keys or reboot.
If trust or access is unavailable, stop remote work and retain the local artifact.

## Installation and upgrades

On the verified target, set `RELEASE_SHA` and `ARTIFACT_SHA256` to the packager's
actual values. Run the following first with `--dry-run`, then without that flag:

```bash
cd /home/sicada/co-src-004-stage
sudo -n python3 scout_deployment.py deploy \
  --archive /home/sicada/co-src-004-stage/co-src-004-release.tar \
  --commit "$RELEASE_SHA" --sha256 "$ARTIFACT_SHA256" \
  --config /home/sicada/co-src-004-stage/scout-behemoth.example.yaml \
  --seeds /home/sicada/co-src-004-stage/reviewed-scout-seeds.example.yaml \
  --registry /home/sicada/projects/chaos-observatory/ingest/sources.yaml \
  --dry-run
```

Use the actual transferred archive basename if different. Deployment verifies the
host/architecture, complete archive hashes and safe member paths. Offline preflight
uses the authorized existing project interpreter read only; it never changes that
directory or its environment. `--preflight-python` can select a separately verified
native interpreter with the existing Scout dependencies. Dry-run does not install
units, create the runtime account, change configuration or activate the timer.

Native `python3 -m venv` support, pip/build tooling and PyPI access are prerequisites.
The installer builds a dedicated native environment, installs `requirements-scout.txt`,
builds the standard project wheel and installs it with `--no-deps`. This is an
explicit Scout-only runtime closure, following the project's CI pattern; it does
not install or validate the separate ML dependency stack. No development venv is
copied to ARM64. Import and CLI checks run under `chaos-scout` outside the checkout.

Existing reviewed configuration must match byte for byte. To deliberately replace
it, review all three input files and use `--replace-reviewed-config`; otherwise
the installer fails before replacement. Existing database history is never reset.
The installer refuses an active/activating/deactivating service, snapshots previous
configuration/units/release/timer state, stops future timer activations, checks again
for a running service and backs up an existing database through SQLite's backup API.
It switches the release atomically, verifies units and runtime permissions, runs one
live service smoke campaign, and only then enables the timer. A transaction failure
attempts rollback; retain the printed snapshot path and inspect the exit status.

After successful installation, verify the actual deployed artifact and units:

```bash
readlink -f /opt/chaos-observatory/current
cat /opt/chaos-observatory/current/REVISION
sudo -n systemd-analyze verify /etc/systemd/system/scout.service /etc/systemd/system/scout.timer
systemd-analyze calendar --iterations=13 '*-*-* 00/2:00:00 UTC'
sudo -n python3 /home/sicada/co-src-004-stage/scout_deployment.py verify
```

Confirm exactly one Scout scheduling mechanism by inspecting `systemctl list-timers
--all`, Scout unit files, the runtime account's crontab if cron exists, and existing
system cron entries. Investigate any competing mechanism before activation; never
disable an unrelated service automatically. The installer itself creates only the
single named timer. Inspect logs and outcomes before leaving it enabled.

## Reviewed configuration and governance

`config/scout-behemoth.example.yaml` uses the supported Config schema: two workers,
one same-host request at a time, two-second cooldown, 15-second I/O timeout, 100
requests, 50 candidates, 5 MiB compressed/decompressed limits, 200 entries, three
redirects, two retries, two-second retry backoff and 300-second Retry-After policy.
It authorizes only `www.nasa.gov`, with no conventional paths. The initial seed is
the one approved PAGE `https://www.nasa.gov/rss-feeds/`. No candidate URLs are seeds.
Anchors, redirects and base tags cannot authorize subdomains or other hosts.

All unspecified settings inherit packaged defaults. Operational preflight refuses
missing/empty/unapproved/non-page seeds, unauthorized hosts, unsupported config,
unsafe outputs and weaker probation/evidence-completeness thresholds. Fourteen
observed days, ten dates/independent observations, 24-hour spacing and existing
coverage/reliability gates remain. Two-hour checks do not count as independent days.
Fixture observations never qualify live candidates. Scores never approve sources.

Additional publishers and production admissions require separate human review.
Keep the root-owned registry snapshot current after separately reviewed production
changes; the snapshot is not an automatic mirror. Neither scheduling nor rollback
edits the authoritative production source registry or human decisions.

## Monitoring and operational exit status

```bash
systemctl status scout.timer --no-pager
systemctl list-timers --all scout.timer
systemctl status scout.service --no-pager
systemctl show scout.service -p Result -p ExecMainStatus -p ExecMainStartTimestamp -p ExecMainExitTimestamp
systemctl show scout.timer -p ActiveState -p SubState -p NextElapseUSecRealtime -p LastTriggerUSec
sudo -n journalctl -u scout.service -n 100 --no-pager
sudo -n journalctl -u scout.service -f
```

Use the production identity, configuration and workspace for every query:

```bash
sudo -n -u chaos-scout -- /opt/chaos-observatory/current/.venv/bin/python -m chaos_observatory.scout status --config /etc/chaos/scout.yaml --workspace /var/lib/chaos-scout
sudo -n -u chaos-scout -- /opt/chaos-observatory/current/.venv/bin/python -m chaos_observatory.scout recommend --config /etc/chaos/scout.yaml --workspace /var/lib/chaos-scout --limit 50
sudo -n -u chaos-scout -- /opt/chaos-observatory/current/.venv/bin/python -m chaos_observatory.scout export --config /etc/chaos/scout.yaml --workspace /var/lib/chaos-scout --format csv --output /var/lib/chaos-scout/reports/scout/candidates.csv
```

Status reports the latest campaign, discovered/valid/probation counts and cumulative
retrieval failures. Campaign summaries include new candidates, duplicate evidence,
validation successes/failures, requests, evaluations, holds skipped, probation and
recommendation populations, hostname, deployment commit and engine duration.
Use `status --candidate-id ID` for exact observation history and recent failure times.
Recommendations are proposals ready for review, not admission decisions.

| Operational outcome | Exit | Service interpretation |
| --- | ---: | --- |
| COMPLETE | 0 | success |
| PARTIAL | 2 | accepted terminal result via `SuccessExitStatus=2`; inspect every reason |
| FAILED / fatal input or storage error | 1 | failure; do not treat as a successful campaign |
| DEFERRED / lock contention | 75 | non-success, logged; next timer activation can retry with a new ID |

A successful oneshot normally becomes inactive. Read `Result`, `ExecMainStatus` and
the persisted campaign together. A zero-new-candidate campaign is legitimate; a
successfully fetched page without feed declarations records that informational
reason and may complete. A total network outage fails. Publisher 429s and exhausted
budgets defer. Operational exit mapping is opt-in; existing demo/manual semantics
are retained. Lock contention cannot replace the active campaign's history.

Record resources before and after smoke testing: `hostname`, `uptime`, `free -h`,
`df -h /`, `vcgencmd measure_temp`, `vcgencmd get_throttled`, `systemctl --failed`;
then `systemctl show scout.service -p CPUUsageNSec -p MemoryPeak`, database size and
`du -sh /var/lib/chaos-scout/reports/scout`. Record unavailable metrics as unavailable.
Engine duration excludes CLI report-writing time; service timestamps measure the
whole invocation. Investigate OOM, thermal/undervoltage changes or new failed units.
History/reports grow across campaigns: monitor capacity; this ticket does not delete
evidence or claim a long-term retention policy.

## Autonomous and boot acceptance

After the manual smoke, observe at least one genuine calendar-triggered activation.
Record timer `LastTriggerUSec`, the new campaign ID, reused database, preserved
history, service result and next UTC/local activation. A manual start proves only
manual execution. Until this evidence exists, use the disposition
`DEPLOYED — SCHEDULED EXECUTION VERIFICATION PENDING` only if deployment itself is
verified. If access is blocked, use `VALIDATED — DEPLOYMENT BLOCKED` instead.
Enablement demonstrates configured boot persistence; physical reboot verification
remains pending without separate reboot authorization.

See [recovery](BEHEMOTH_RECOVERY.md) for consistent backups, upgrades and rollback.
