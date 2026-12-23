# Scout backup, upgrade and recovery (CO-SRC-004)

Operate only on the dedicated production installation. Never touch
`/home/sicada/scout-pilot`, `scout-validation`, `scout-test-*` or
`scout-nasa-discovery-*`. Keep the existing project/development environment intact.

## Stop scheduling and inspect the active campaign

```bash
sudo -n systemctl disable --now scout.timer
systemctl show scout.service -p ActiveState -p SubState -p Result -p ExecMainStatus
sudo -n journalctl -u scout.service -n 150 --no-pager
```

Stopping the timer prevents future activations; it does not stop an active campaign.
Prefer waiting for completion. When a stop is necessary, `sudo -n systemctl stop
scout.service` applies the 60-second stop timeout and control-group kill policy.
Never remove a campaign lock file to bypass a running process. The OS releases the
existing file lock after termination; the next run records abandoned RUNNING
campaigns as INTERRUPTED and retains committed observations.

## Consistent backup and isolated restore verification

Back up the dedicated database before any operation that will modify existing
production evidence. Do not copy only the main file while ignoring WAL state.
The deployment tool takes a verified SQLite API backup before its smoke campaign.
For an additional administrator backup:

```bash
SCOUT_BACKUP=/var/backups/chaos-scout/scout-$(date -u +%Y%m%dT%H%M%S%NZ).db
sudo -n /opt/chaos-observatory/current/.venv/bin/python \
  -m chaos_observatory.scout.operations backup \
  --database /var/lib/chaos-scout/data/scout/scout.db --output "$SCOUT_BACKUP"
```

The helper opens the source read only, verifies Scout application/schema identity
and SQLite integrity, uses `Connection.backup`, checks the backup and refuses to
overwrite an existing artifact. Backups are created with mode 0600.

Validate recovery into a fresh isolated workspace, never over the live database:

```bash
RESTORE_WORKSPACE=$(mktemp -d /var/tmp/scout-restore-XXXXXXXX)
sudo -n mkdir -p "$RESTORE_WORKSPACE/data/scout"
sudo -n cp -- "$SCOUT_BACKUP" "$RESTORE_WORKSPACE/data/scout/scout.db"
sudo -n /opt/chaos-observatory/current/.venv/bin/python -m chaos_observatory.scout \
  status --config /etc/chaos/scout.yaml --workspace "$RESTORE_WORKSPACE"
```

Use SQLite `PRAGMA integrity_check` and compare candidate/history counts against the
backup baseline. This is an isolated drill; it does not restore production. Current
schema is version 1 with no migration in this ticket. Older/incompatible databases
are refused. Restoring an older database over newer evidence requires separate,
explicit authorization and a preservation plan for current DB/WAL state.

## Upgrade and transactional rollback

Deploy a new clean, tested commit through the same
[versioned installer](BEHEMOTH_OPERATIONS.md#installation-and-upgrades). Keep the
existing workspace and all earlier release/backup directories. Existing reviewed
configuration is preserved by default. Explicit replacements must be reviewed.

Before switching, deployment records a root-owned snapshot under
`/var/backups/chaos-scout/<UTC-time>-<sha>/`, including prior configuration, registry
snapshot, service/timer units, current-release identity, timer enable/active state and
a consistent database backup when a database already exists. Record the printed
snapshot path. Application dependencies are built natively for the new release;
they never replace a development or experimental environment.

To roll back with no active campaign:

```bash
sudo -n python3 /home/sicada/co-src-004-stage/scout_deployment.py rollback \
  --snapshot /var/backups/chaos-scout/RECORDED-SNAPSHOT
```

If an active campaign must be stopped, explicitly add `--stop-active`. The helper
first disables future timer execution, safely stops an active/activating campaign
when authorized, restores prior managed files/permissions, checks that the previous
release can read the CURRENT database, restores the release pointer, reloads systemd
and restores the previous timer state. An initial installation with no previous
release removes only its managed pointer/units/configuration as indicated by the
snapshot. Versioned releases, runtime evidence, reports and backups remain.

Normal rollback **preserves the newest database**. It does not copy the saved older
database back. On compatibility, restoration or permission failure, leave scheduling
disabled, inspect the printed failure and snapshot, and perform reviewed manual
recovery. Do not claim rollback completed after a failed helper exit. Refresh the
read-only registry snapshot through review if the authoritative registry has changed.

Verify after rollback:

```bash
readlink -f /opt/chaos-observatory/current
systemctl show scout.service -p Result -p ExecMainStatus
systemctl status scout.timer --no-pager
systemctl list-timers --all scout.timer
sudo -n journalctl -u scout.service -n 100 --no-pager
```

The isolated test suite covers committed WAL backup, overwrite refusal, integrity,
lock release after process kill, interrupted-run recovery, file restoration,
previous-release restoration, timer-state restoration, active-run stop semantics and
preservation of newer evidence. Actual Behemoth rollback, reboot persistence and
resource behavior require target evidence; consult [the engineering report](CO-SRC-004.md).
