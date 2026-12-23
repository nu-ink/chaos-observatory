"""Verified, versioned Scout installation. Production commands run only on Behemoth."""

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

MANAGED_FILES = (
    "etc/chaos/scout.yaml",
    "etc/chaos/reviewed-scout-seeds.yaml",
    "etc/chaos/source-registry.yaml",
    "etc/systemd/system/scout.service",
    "etc/systemd/system/scout.timer",
)


class Layout:
    # Alternate roots are a library-only test seam, never a deployment CLI option.
    def __init__(self, root=Path("/")):
        self.root = Path(root).resolve()

    def path(self, relative):
        path = self.root / relative
        if (
            not path.absolute().is_relative_to(self.root)
            or ".." in Path(relative).parts
        ):
            raise ValueError("path outside installation root")
        for parent in path.parents:
            if parent == self.root:
                break
            if parent.is_symlink():
                raise ValueError("installation parent must not be a symlink")
        return path


def run(*args, check=True, **kwargs):
    result = subprocess.run(
        [str(arg) for arg in args],
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **kwargs,
    )
    return result


def verify_target():
    if (
        platform.node().split(".", 1)[0] != "behemoth"
        or platform.machine() != "aarch64"
    ):
        raise ValueError("deployment requires verified behemoth / aarch64")
    if platform.system() != "Linux" or sys.version_info < (3, 11):
        raise ValueError("Linux with Python 3.11+ required")


def regular_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular file: " + str(path))
    return path.read_bytes()


def extract_release(archive, digest, commit, target):
    """Authenticate supplied bytes against the operator's digest; reject unsafe tar entries."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(
        r"[0-9a-f]{64}", digest
    ):
        raise ValueError("full commit and artifact digest required")
    if Path(archive).stat().st_size > 110 * 1024 * 1024:
        raise ValueError("archive size limit")
    if hashlib.sha256(regular_file(Path(archive))).hexdigest() != digest:
        raise ValueError("artifact digest mismatch")
    with tarfile.open(archive, "r:") as bundle:
        files = {}
        total = 0
        for member in bundle.getmembers():
            path = PurePosixPath(member.name)
            if (
                path.is_absolute()
                or not path.parts
                or path.as_posix() != member.name
                or ".." in path.parts
                or "\\" in member.name
                or ":" in member.name
                or not member.isfile()
            ):
                raise ValueError("unsafe artifact member")
            if member.name in files or member.size > 20 * 1024 * 1024:
                raise ValueError("duplicate or oversized artifact member")
            total += member.size
            if total > 100 * 1024 * 1024:
                raise ValueError("artifact size limit")
            files[member.name] = bundle.extractfile(member).read()
        manifest = json.loads(files.pop("RELEASE-MANIFEST.json"))
        hashes = {
            name: hashlib.sha256(body).hexdigest() for name, body in files.items()
        }
        if manifest != {"commit": commit, "files": hashes}:
            raise ValueError("source provenance mismatch")
        # Validate everything before creating the versioned destination.
        target.mkdir(parents=True, exist_ok=False)
        for name, body in {
            **files,
            "RELEASE-MANIFEST.json": json.dumps(manifest, sort_keys=True).encode(),
        }.items():
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            dest.chmod(0o644)


def release_member(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        return False
    if (
        path.parts[0]
        in {"analyze", "chaos_observatory", "ingest", "ml", "report", "storage"}
        and path.suffix == ".py"
    ):
        return True
    if (
        name.startswith("chaos_observatory/scout/demo/")
        and len(path.parts) == 4
        and path.suffix in {".xml", ".html", ".json"}
    ):
        return True
    return name in {
        "pyproject.toml",
        "requirements-scout.txt",
        "ingest/sources.yaml",
        "ingest/sources_retry.yaml",
        "storage/schema.sql",
        "chaos_observatory/scout/defaults.json",
        "config/scout-behemoth.example.yaml",
        "config/reviewed-scout-seeds.example.yaml",
        "systemd/scout.service",
        "systemd/scout.timer",
        "scripts/scout_deployment.py",
        "scripts/deploy_scout_behemoth.sh",
        "scripts/verify_scout_behemoth.sh",
        "scripts/rollback_scout_behemoth.sh",
    }


def package_release(output):
    root = Path(__file__).resolve().parents[1]
    if run("git", "status", "--porcelain", cwd=root).stdout.strip():
        raise ValueError("commit and validate the complete release before packaging")
    commit = run("git", "rev-parse", "HEAD", cwd=root).stdout.strip()
    names = run("git", "ls-files", "-z", cwd=root).stdout.split("\0")
    files = {}
    for name in names:
        if name and release_member(name):
            # Use committed bytes, never a possibly changed working-tree file.
            files[name] = subprocess.check_output(
                ["git", "show", commit + ":" + name], cwd=root
            )
    files["REVISION"] = (commit + "\n").encode()
    manifest = {
        "commit": commit,
        "files": {
            name: hashlib.sha256(body).hexdigest() for name, body in files.items()
        },
    }
    files["RELEASE-MANIFEST.json"] = json.dumps(manifest, sort_keys=True).encode()
    with (
        Path(output).open("xb") as stream,
        tarfile.open(fileobj=stream, mode="w") as bundle,
    ):
        for name, body in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(body)
            entry.mode = 0o644
            bundle.addfile(entry, io.BytesIO(body))
    print(
        json.dumps(
            {
                "commit": commit,
                "archive": str(output),
                "sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            }
        )
    )


def save_files(layout, snapshot):
    snapshot.mkdir(parents=True, exist_ok=False)
    snapshot.chmod(0o700)
    metadata = {}
    for name in MANAGED_FILES:
        path = layout.path(name)
        if path.is_symlink():
            raise ValueError("managed configuration must not be a symlink")
        if path.exists():
            content = regular_file(path)
            info = path.stat()
            dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            metadata[name] = {
                "mode": stat.S_IMODE(info.st_mode),
                "uid": info.st_uid,
                "gid": info.st_gid,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        else:
            metadata[name] = None
    (snapshot / "files.json").write_text(json.dumps(metadata), encoding="utf-8")


def restore_files(layout, snapshot):
    metadata = json.loads(regular_file(snapshot / "files.json"))
    if set(metadata) != set(MANAGED_FILES):
        raise ValueError("invalid rollback file inventory")
    for name, info in metadata.items():
        destination = layout.path(name)
        if destination.is_symlink():
            raise ValueError("refusing configuration symlink")
        if info is None:
            destination.unlink(missing_ok=True)
        else:
            content = regular_file(snapshot / name)
            if hashlib.sha256(content).hexdigest() != info["sha256"]:
                raise ValueError("rollback file integrity failure")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            destination.chmod(info["mode"])
            if hasattr(os, "chown"):
                os.chown(destination, info["uid"], info["gid"])


def switch_release(layout, release):
    current = layout.path("opt/chaos-observatory/current")
    if current.exists() and not current.is_symlink():
        raise ValueError("current must be a release symlink")
    temporary = current.with_name("current.next-" + uuid.uuid4().hex)
    temporary.symlink_to(release)
    temporary.replace(current)


def account(create=True):
    import grp
    import pwd

    try:
        user = pwd.getpwnam("chaos-scout")
    except KeyError:
        if not create:
            return None
        group = run("getent", "group", "chaos-scout", check=False)
        flags = ["--gid", "chaos-scout"] if group.returncode == 0 else ["--user-group"]
        run(
            "useradd",
            "--system",
            *flags,
            "--home-dir",
            "/var/lib/chaos-scout",
            "--no-create-home",
            "--shell",
            "/usr/sbin/nologin",
            "chaos-scout",
        )
        user = pwd.getpwnam("chaos-scout")
    group = grp.getgrnam("chaos-scout")
    if (
        not 0 < user.pw_uid < 1000
        or user.pw_gid != group.gr_gid
        or user.pw_shell not in {"/usr/sbin/nologin", "/bin/false"}
    ):
        raise ValueError("existing runtime identity is unsafe")
    if set(run("id", "-nG", "chaos-scout").stdout.split()) != {"chaos-scout"}:
        raise ValueError("unexpected runtime supplementary groups")
    if (Path(user.pw_dir) / ".ssh/authorized_keys").exists():
        raise ValueError("runtime account has SSH authorized keys")
    sudo = run("sudo", "-n", "-l", "-U", "chaos-scout", check=False)
    if sudo.returncode == 0:
        raise ValueError("runtime account has sudo privileges")
    return user.pw_uid, group.gr_gid


def cli_command(release, *arguments):
    return [
        release / ".venv/bin/python",
        "-m",
        "chaos_observatory.scout",
        *arguments,
        "--config",
        "/etc/chaos/scout.yaml",
        "--workspace",
        "/var/lib/chaos-scout",
    ]


def active():
    result = run(
        "systemctl",
        "show",
        "scout.service",
        "-p",
        "ActiveState",
        "--value",
        check=False,
    )
    return result.stdout.strip() in {
        "active",
        "activating",
        "deactivating",
        "reloading",
    }


def check_schedulers(layout):
    inventory = run(
        "systemctl", "list-unit-files", "*scout*", "--no-legend", "--no-pager"
    ).stdout
    if any(
        line.split()[0] not in {"scout.service", "scout.timer"}
        for line in inventory.splitlines()
        if line.strip()
    ):
        raise ValueError("unexpected Scout unit requires review before activation")
    cron_files = [layout.path("etc/crontab")]
    cron_files.extend(layout.path("etc/cron.d").glob("*"))
    for user in ("root", "sicada", "chaos-scout"):
        cron_files.append(layout.path("var/spool/cron/crontabs/" + user))
    for path in cron_files:
        if path.is_file() or path.is_symlink():
            for line in (
                regular_file(path).decode("utf-8", errors="replace").splitlines()
            ):
                if not line.lstrip().startswith("#") and any(
                    token in line.lower()
                    for token in (
                        "chaos_observatory.scout",
                        "scout.service",
                        "scout.timer",
                    )
                ):
                    raise ValueError("existing Scout cron activation requires review")


def rollback(layout, snapshot, stop_active=False):
    state = json.loads(regular_file(snapshot / "state.json"))
    run("systemctl", "disable", "--now", "scout.timer", check=False)
    if active():
        if not stop_active:
            raise ValueError(
                "timer stopped; active campaign requires --stop-active or waiting"
            )
        run("systemctl", "stop", "scout.service")
    restore_files(layout, snapshot)
    current = layout.path("opt/chaos-observatory/current")
    if state["previous"]:
        previous = layout.path("opt/chaos-observatory/releases") / state["previous"]
        if (
            not re.fullmatch(r"[0-9a-f]{40}", state["previous"])
            or not previous.is_dir()
        ):
            raise ValueError("previous release unavailable; timer remains disabled")
        database = layout.path("var/lib/chaos-scout/data/scout/scout.db")
        if database.exists():
            run("runuser", "-u", "chaos-scout", "--", *cli_command(previous, "status"))
        switch_release(layout, previous)
    elif current.is_symlink():
        current.unlink()
    run("systemctl", "daemon-reload")
    if state["enabled"]:
        run("systemctl", "enable", "scout.timer")
    if state["active"]:
        run("systemctl", "start", "scout.timer")
    print(
        json.dumps(
            {
                "rollback": "completed",
                "database": "preserved",
                "snapshot": str(snapshot),
            }
        )
    )


def preflight_release(python, release, args):
    script = """import pathlib,sys,yaml
sys.path.insert(0,sys.argv[4])
from chaos_observatory.scout.config import Config
from chaos_observatory.scout.discovery import load_seeds
from chaos_observatory.scout.operations import validate_inputs
values=yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())
if values.get('source_registry') != '/etc/chaos/source-registry.yaml':
    raise ValueError('verified read-only registry path required')
values['source_registry']=sys.argv[3]
validate_inputs(Config(values,workspace=pathlib.Path('/var/lib/chaos-scout')),load_seeds(pathlib.Path(sys.argv[2])))
"""
    run(
        python,
        "-I",
        "-c",
        script,
        args.config,
        args.seeds,
        args.registry,
        release,
        cwd="/",
    )


def deploy(args):
    layout = Layout()
    check_schedulers(layout)
    for name in (
        "opt/chaos-observatory",
        "opt/chaos-observatory/releases",
        "etc/chaos",
        "var/lib/chaos-scout",
        "var/backups/chaos-scout",
    ):
        if layout.path(name).is_symlink():
            raise ValueError("installation directory must not be a symlink")
    with tempfile.TemporaryDirectory(prefix="scout-stage-") as scratch:
        staged = Path(scratch) / "release"
        extract_release(args.archive, args.sha256, args.commit, staged)
        if regular_file(staged / "REVISION").decode().strip() != args.commit:
            raise ValueError("release revision mismatch")
        inputs = {
            "scout.yaml": args.config,
            "reviewed-scout-seeds.yaml": args.seeds,
            "source-registry.yaml": args.registry,
        }
        for name, source in inputs.items():
            content = regular_file(source)
            existing = layout.path("etc/chaos/" + name)
            if (
                existing.exists()
                and regular_file(existing) != content
                and not args.replace_reviewed_config
            ):
                raise ValueError(
                    "reviewed configuration differs; explicit replacement required"
                )
        preflight_release(args.preflight_python, staged, args)
        # Dedicated runtime environment is created on this architecture, never copied.
        release = layout.path("opt/chaos-observatory/releases") / args.commit
        if args.dry_run:
            account(create=False)
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "commit": args.commit,
                        "target": str(release),
                        "configuration": "preserved unless explicit replacement",
                        "timer": "enable after smoke",
                    }
                )
            )
            return
        if active():
            raise ValueError("wait for the active Scout campaign before upgrading")
        uid, gid = account()
        if release.exists():
            for path in [release, *release.rglob("*")]:
                if not path.is_symlink() and (
                    path.stat().st_uid != 0 or path.stat().st_mode & 0o022
                ):
                    raise ValueError(
                        "existing application release is writable or not root-owned"
                    )
            if regular_file(release / "RELEASE-MANIFEST.json") != regular_file(
                staged / "RELEASE-MANIFEST.json"
            ):
                raise ValueError("existing release provenance mismatch")
            manifest = json.loads(regular_file(release / "RELEASE-MANIFEST.json"))
            for name, digest in manifest["files"].items():
                if hashlib.sha256(regular_file(release / name)).hexdigest() != digest:
                    raise ValueError("existing release modified")
        else:
            release.parent.mkdir(parents=True, exist_ok=True)
            release.mkdir(mode=0o755)
            shutil.copytree(staged, release, dirs_exist_ok=True)
        if not (release / ".INSTALL-COMPLETE").is_file():
            run("python3", "-m", "venv", release / ".venv")
            python = release / ".venv/bin/python"
            run(
                python,
                "-m",
                "pip",
                "install",
                "-r",
                release / "requirements-scout.txt",
                "setuptools>=68",
                "wheel",
            )
            wheels = release / "wheels"
            run(
                python,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                wheels,
                release,
            )
            (wheel,) = wheels.glob("chaos_observatory-*.whl")
            run(python, "-m", "pip", "install", "--no-deps", wheel)
            (release / "release.env").write_text(
                "CHAOS_DEPLOYMENT_COMMIT=" + args.commit + "\n", encoding="utf-8"
            )
            (release / ".INSTALL-COMPLETE").write_text(
                args.commit + "\n", encoding="utf-8"
            )
            # Application files are root-owned. Runtime writes stay in the workspace.
            for path in [release, *release.rglob("*")]:
                if not path.is_symlink():
                    os.chown(path, 0, 0)
                    path.chmod(
                        0o755 if path.is_dir() or os.access(path, os.X_OK) else 0o644
                    )
        python = release / ".venv/bin/python"
        preflight_release(python, release, args)
        backup_root = layout.path("var/backups/chaos-scout")
        backup_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        current = layout.path("opt/chaos-observatory/current")
        previous = current.resolve().name if current.is_symlink() else None
        if current.is_symlink() and not current.exists():
            raise ValueError("existing current release is missing")
        if current.exists() and (
            not current.is_symlink()
            or not re.fullmatch(r"[0-9a-f]{40}", previous or "")
            or current.resolve().parent != release.parent
        ):
            raise ValueError("invalid existing current release")
        snapshot = backup_root / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + args.commit
        )
        save_files(layout, snapshot)
        state = {
            "previous": previous,
            "enabled": run(
                "systemctl", "is-enabled", "--quiet", "scout.timer", check=False
            ).returncode
            == 0,
            "active": run(
                "systemctl", "is-active", "--quiet", "scout.timer", check=False
            ).returncode
            == 0,
        }
        (snapshot / "state.json").write_text(json.dumps(state), encoding="utf-8")
        print(json.dumps({"rollback_snapshot": str(snapshot)}), flush=True)
        run("systemctl", "stop", "scout.timer", check=False)
        try:
            if active():
                raise ValueError("campaign started during upgrade preflight")
            database = layout.path("var/lib/chaos-scout/data/scout/scout.db")
            if database.exists():
                if database.resolve() != database.absolute():
                    raise ValueError(
                        "production database path must not contain symlinks"
                    )
                run(
                    python,
                    "-m",
                    "chaos_observatory.scout.operations",
                    "backup",
                    "--database",
                    database,
                    "--output",
                    snapshot / "scout.db",
                )
            configuration = layout.path("etc/chaos")
            configuration.mkdir(parents=True, exist_ok=True, mode=0o750)
            os.chown(configuration, 0, gid)
            configuration.chmod(0o750)
            for name, source in inputs.items():
                dest = configuration / name
                dest.write_bytes(regular_file(source))
                os.chown(dest, 0, gid)
                dest.chmod(0o640)
            workspace = layout.path("var/lib/chaos-scout")
            workspace.mkdir(parents=True, exist_ok=True, mode=0o750)
            os.chown(workspace, uid, gid)
            workspace.chmod(0o750)
            for name in ("scout.service", "scout.timer"):
                dest = layout.path("etc/systemd/system/" + name)
                dest.write_bytes(regular_file(release / "systemd" / name))
                os.chown(dest, 0, 0)
                dest.chmod(0o644)
            switch_release(layout, release)
            run(
                "systemd-analyze",
                "verify",
                *[
                    layout.path("etc/systemd/system/" + name)
                    for name in ("scout.service", "scout.timer")
                ],
            )
            run(
                "runuser",
                "-u",
                "chaos-scout",
                "--",
                python,
                "-I",
                "-c",
                "import chaos_observatory.scout.cli; print('installed Scout import verified')",
                cwd="/",
            )
            permissions = """import os,pathlib,sys
release=pathlib.Path(sys.argv[1])
paths=[release,release/'chaos_observatory/scout/engine.py',pathlib.Path('/etc/chaos'),
       pathlib.Path('/etc/chaos/scout.yaml'),pathlib.Path('/etc/chaos/reviewed-scout-seeds.yaml'),
       pathlib.Path('/etc/chaos/source-registry.yaml')]
for path in paths:
    if not os.access(path,os.R_OK) or os.access(path,os.W_OK):
        raise PermissionError('runtime code/configuration isolation failed')
if not os.access('/var/lib/chaos-scout',os.W_OK):
    raise PermissionError('runtime workspace is not writable')
"""
            run(
                "runuser",
                "-u",
                "chaos-scout",
                "--",
                python,
                "-I",
                "-c",
                permissions,
                release,
                cwd="/",
            )
            run("systemctl", "daemon-reload")
            run("systemctl", "start", "scout.service")
            if (
                run(
                    "systemctl", "show", "scout.service", "-p", "Result", "--value"
                ).stdout.strip()
                != "success"
            ):
                raise ValueError("service smoke test failed")
            run("systemctl", "enable", "--now", "scout.timer")
            verify()
        except BaseException:
            rollback(layout, snapshot, stop_active=True)
            raise


def verify():
    for args in [
        (
            "systemctl",
            "show",
            "scout.service",
            "-p",
            "Result",
            "-p",
            "ExecMainStatus",
            "-p",
            "CPUUsageNSec",
            "-p",
            "MemoryPeak",
        ),
        ("systemctl", "list-timers", "--all", "scout.timer", "--no-pager"),
    ]:
        print(run(*args).stdout)
    run("systemctl", "is-enabled", "--quiet", "scout.timer")
    run("systemctl", "is-active", "--quiet", "scout.timer")
    release = Path("/opt/chaos-observatory/current").resolve()
    print(
        run(
            "runuser", "-u", "chaos-scout", "--", *cli_command(release, "status")
        ).stdout
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package")
    package.add_argument("--output", type=Path, required=True)
    install = commands.add_parser("deploy")
    for name in ("archive", "config", "seeds", "registry"):
        install.add_argument("--" + name, type=Path, required=True)
    install.add_argument("--commit", required=True)
    install.add_argument("--sha256", required=True)
    install.add_argument("--dry-run", action="store_true")
    install.add_argument("--replace-reviewed-config", action="store_true")
    install.add_argument(
        "--preflight-python",
        type=Path,
        default=Path("/home/sicada/projects/chaos-observatory/.venv/bin/python"),
    )
    commands.add_parser("verify")
    undo = commands.add_parser("rollback")
    undo.add_argument("--snapshot", type=Path, required=True)
    undo.add_argument("--stop-active", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "package":
            package_release(args.output)
            return 0
        verify_target()
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            raise ValueError("administrative execution required")
        if args.command == "deploy":
            deploy(args)
        elif args.command == "verify":
            verify()
        else:
            if (
                args.snapshot.resolve().parent != Path("/var/backups/chaos-scout")
                or args.snapshot.is_symlink()
                or args.snapshot.stat().st_uid != 0
            ):
                raise ValueError("rollback requires a root-owned deployment snapshot")
            rollback(Layout(), args.snapshot.resolve(), args.stop_active)
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        # Do not echo captured command stderr, credentials, URLs or arbitrary headers.
        print(
            json.dumps(
                {
                    "deployment_error": type(error).__name__,
                    "detail": (
                        str(error)
                        if isinstance(error, ValueError)
                        else "command_or_filesystem_failure"
                    ),
                }
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
