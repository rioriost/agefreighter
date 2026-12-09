#!/usr/bin/env python3
"""Launch one admitted PostgreSQL recovery phase on the private loader."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import time


ROOT = Path("/var/lib/agefreighter-p2")
RESULTS = ROOT / "postgresql-results"
ADMISSION = ROOT / "postgresql-clean-admission.json"
RESTART = ROOT / "postgresql-restart-evidence.json"
BINARY = Path("/usr/local/lib/agefreighter-p2-postgresql/qualification.test")
CANDIDATE = Path("/var/lib/agefreighter-p2-postgresql-build/candidate")
UNIT = "agefreighter-p2-postgresql-recovery-"
CLIENT = "agefreighter-p2-postgresql-client.service"
DROPIN = Path("/etc/needrestart/conf.d/99-agefreighter-p2-postgresql-recovery.conf")
FIXTURE = Path("/mnt/agefreighter-p2")
FIXTURE_LUN = Path("/dev/disk/azure/scsi1/lun0")
FIXTURE_UNIT = r"mnt-agefreighter\x2dp2.mount"
FIXTURE_OPTIONS = {"ro", "noload", "nosuid", "nodev"}
SHA = re.compile(r"[0-9a-f]{64}")
ACTION = "microsoft.compute/virtualmachines/restart/action"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def utc(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() != timedelta(0):
        raise ValueError("recovery requires UTC timestamps")
    return result


def write_once(path, text):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def verify_process(path, proof, digest_key):
    record = read(path)
    if type(record["exitCode"]) is not int or record["exitCode"] != 0 or record[digest_key] != digest(proof):
        raise ValueError("require the original phase's linked exit-zero process receipt")


def normalized_admission(record):
    return {**record, **{key: utc(record[key]) for key in ("deadlineUtc", "writerReadyAtUtc")}}


def recovery_window(admission, phase, results, restart, restart_sha, boot, now):
    lease = utc(admission["deadlineUtc"])
    if phase == "initial":
        if now + timedelta(hours=5, minutes=1) > lease:
            raise ValueError("the original lease cannot accommodate PostgreSQL recovery")
    else:
        if digest(restart) != restart_sha:
            raise ValueError("the staged restart evidence does not match the collected digest")
        arm_path = results / "recovery-arm.json"
        arm = read(arm_path)
        receipt = read(restart)
        if receipt["recoveryArmSha256"] != digest(arm_path):
            raise ValueError("the staged restart evidence does not bind the original arm")
        major = admission["postgresqlMajor"]
        if (boot != arm["before"]["loaderBootId"]) != (major == 18):
            raise ValueError("the loader boot does not match the admitted interruption")
        if major == 17:
            prior = results / "recovery-initial"
            verify_process(prior / "process-completed.json", prior / "interrupted.json", "proofSha256")
        starts = [utc(event["eventTimestamp"]) for event in receipt["events"] if
                  event["operationName"].lower() == ACTION and event["status"] == "Started"
                  and event["resourceId"].lower() == arm["restartResourceId"].lower()
                  and event["correlationId"].lower() == receipt["activityCorrelationId"].lower()]
        if len(starts) != 1 or not starts[0] <= now < starts[0] + timedelta(minutes=15) or (
            now >= utc(arm["startedAtUtc"]) + timedelta(hours=3)
        ):
            raise ValueError("resume launch is outside the original restart or attempt window")
    seconds = int((lease - now - timedelta(minutes=15)).total_seconds())
    if seconds <= 0:
        raise ValueError("recovery lease has reached its retirement reserve")
    return seconds


def state(unit, key):
    return subprocess.check_output(["systemctl", "show", unit, "-p", key, "--value"],
                                   text=True, timeout=5).strip()


def pg18_fixture(admission, *, restore):
    raw = (ROOT / "fixture-receipt.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != admission["fixtureReceiptSha256"]:
        raise ValueError("the PG18 fixture receipt differs from the clean admission")
    uuid = json.loads(raw)["fixtureDiskUUID"]
    if not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", uuid):
        raise ValueError("the PG18 fixture receipt does not identify an ext4 filesystem")
    device = FIXTURE_LUN.resolve(strict=True)
    disk = device.stat()
    if not stat.S_ISBLK(disk.st_mode) or subprocess.check_output(
        ["blkid", "-p", "-s", "UUID", "-o", "value", str(device)], text=True, timeout=5,
    ).strip() != uuid:
        raise ValueError("the PG18 fixture differs from the original LUN 0 filesystem")
    devno = f"{os.major(disk.st_rdev)}:{os.minor(disk.st_rdev)}"
    probe = ["findmnt", "-rn", "-o", "MAJ:MIN,FSTYPE,OPTIONS", "--mountpoint", str(FIXTURE)]
    mounted = subprocess.run(probe, capture_output=True, text=True, timeout=5)
    if restore and mounted.returncode == 1 and not (mounted.stdout.strip() or mounted.stderr.strip()):
        if FIXTURE.resolve(strict=True) != FIXTURE or not FIXTURE.is_dir() or any(FIXTURE.iterdir()):
            raise ValueError("the PG18 fixture mountpoint is not the original empty directory")
        if (state(FIXTURE_UNIT, "What") not in (f"/dev/disk/by-uuid/{uuid}", str(device))
                or state(FIXTURE_UNIT, "Where") != str(FIXTURE) or state(FIXTURE_UNIT, "Type") != "ext4"
                or set(state(FIXTURE_UNIT, "Options").split(",")) != FIXTURE_OPTIONS):
            raise ValueError("the PG18 fixture mount unit differs from the original read-only configuration")
        try:
            subprocess.run(["systemctl", "start", FIXTURE_UNIT], check=True, timeout=30)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
            raise ValueError("the exact PG18 fixture mount unit did not start") from err
        mounted = subprocess.run(probe, capture_output=True, text=True, timeout=5)
    fields = mounted.stdout.split()
    if (mounted.returncode or len(fields) != 3 or fields[:2] != [devno, "ext4"]
            or "ro" not in fields[2].split(",")):
        raise ValueError("the original PG18 fixture is not mounted read-only")


def preflight(phase, restart_sha, *, restore_fixture=False):
    admission = read(ADMISSION)
    wave, major = admission["waveId"], admission["postgresqlMajor"]
    if not re.fullmatch(r"[0-9]{8}-w(0[1-9]|[1-9][0-9])", wave) or type(major) is not int or major not in (17, 18) or (
        socket.gethostname() != f"afhp2-{wave}-postgresql-pg{major}"
    ):
        raise ValueError("not the admitted PostgreSQL loader")
    if digest(BINARY) != admission["executableSha256"] or (
        normalized_admission(read(RESULTS / "admission.json")) != normalized_admission(admission)
    ):
        raise ValueError("the executable or migration admission differs from the clean suite")
    verify_process(RESULTS / "process-completed.json", RESULTS / "clean-suite.json", "suiteSha256")
    if state(CLIENT, "ActiveState") != "active":
        raise ValueError("require the restored TPM-sealed source client")
    if phase == "resume":
        if not (ROOT / f"{UNIT}initial-claimed").is_file() or state(f"{UNIT}initial.service", "ActiveState") != "inactive":
            raise ValueError("the initial phase must have been claimed and must no longer be active")
        metadata = RESTART.lstat()
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600 or metadata.st_uid != 0:
            raise ValueError("restart evidence must be a root-owned regular file with mode 0600")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if phase == "resume" and major == 18:
        recovery_window(admission, phase, RESULTS, RESTART, restart_sha, boot, datetime.now(timezone.utc))
        pg18_fixture(admission, restore=restore_fixture)
    else:
        options = subprocess.check_output(
            ["findmnt", "-rn", "-o", "OPTIONS", "--mountpoint", str(FIXTURE)], text=True, timeout=5,
        )
        if "ro" not in options.strip().split(","):
            raise ValueError("require the read-only fixture mount")
    return recovery_window(admission, phase, RESULTS, RESTART, restart_sha, boot, datetime.now(timezone.utc))


def start(phase, restart_sha, unit, claim, log):
    if claim.exists() or log.exists() or (RESULTS / f"recovery-{phase}").exists():
        raise ValueError("refusing to replay an existing recovery phase")
    seconds = preflight(phase, restart_sha, restore_fixture=True)
    if phase == "initial":
        if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
            raise ValueError("an unattended upgrade is already active")
        write_once(DROPIN, r"$nrconf{override_rc}{qr(^agefreighter-p2-postgresql-recovery-(initial|resume)\.service$)} = 0;" + "\n")
        if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
            raise ValueError("an unattended upgrade started before recovery admission")
    elif not DROPIN.is_file():
        raise ValueError("the admitted recovery unit's needrestart exclusion is missing")
    command = [
        "systemd-run", f"--unit={unit}", "--no-block",
        f"--property=RuntimeMaxSec={seconds}", "--property=Restart=no", "--property=LimitCORE=0",
        "--property=UMask=0077", "--property=MemoryMax=3G", "--property=MemorySwapMax=0",
        f"--property=StandardOutput=append:{log}", "--property=StandardError=inherit",
        f"--working-directory={CANDIDATE}", sys.executable, str(Path(__file__).resolve()), "run", phase,
    ]
    subprocess.run(command + ([restart_sha] if restart_sha else []), check=True, timeout=10)
    for _ in range(8):
        if claim.is_file() and state(unit, "ActiveState") == "active":
            print(f"P2_POSTGRESQL_RECOVERY_STARTED {phase} active")
            return
        time.sleep(2)
    raise ValueError("recovery service did not become active; preserve and inspect its private log")


def run(phase, restart_sha, unit, claim, seconds):
    invocation = os.environ.get("INVOCATION_ID")
    if not invocation or state(unit, "InvocationID") != invocation:
        raise ValueError("recovery must run from the exact systemd service invocation")
    write_once(claim, invocation + "\n")
    env = dict(os.environ)
    env.pop("AGEFREIGHTER_HORIZON_P2_POSTGRES_WORKER", None)
    env.update(AGEFREIGHTER_HORIZON_P2_POSTGRES_MIGRATION_ADMISSION=str(ADMISSION),
               AGEFREIGHTER_HORIZON_P2_POSTGRES_RECOVERY_PHASE=phase)
    if restart_sha:
        env["AGEFREIGHTER_HORIZON_P2_POSTGRES_RESTART_RECEIPT"] = str(RESTART)
    subprocess.run([str(BINARY), "-test.v", "-test.run=^TestHorizonDBP2PostgreSQLMigrateRecovery$",
                    f"-test.timeout={seconds}s"], env=env, check=True)
    result = RESULTS / f"recovery-{phase}"
    proof = result / ("interrupted.json" if phase == "initial" else "recovery-suite.json")
    write_once(result / "process-completed.json", json.dumps({
        "proofSha256": digest(proof), "exitCode": 0, "recordedAtUtc": datetime.now(timezone.utc).isoformat(),
    }, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "run"))
    parser.add_argument("phase", choices=("initial", "resume"))
    parser.add_argument("restart_sha", nargs="?")
    args = parser.parse_args()
    if not ((args.phase == "initial" and args.restart_sha is None) or
            (args.phase == "resume" and SHA.fullmatch(args.restart_sha or ""))):
        parser.error("supply the independently collected restart evidence SHA only for resume")
    if sys.platform != "linux" or os.geteuid() != 0:
        parser.error("require the dedicated Linux loader and root")
    os.umask(0o077)
    name = UNIT + args.phase
    unit, claim = name + ".service", ROOT / (name + "-claimed")
    try:
        if args.command == "start":
            start(args.phase, args.restart_sha, unit, claim, ROOT / (name + ".log"))
        else:
            seconds = preflight(args.phase, args.restart_sha)
            run(args.phase, args.restart_sha, unit, claim, seconds)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as err:
        parser.exit(1, f"PostgreSQL recovery launch: {err}\n")


if __name__ == "__main__":
    main()
