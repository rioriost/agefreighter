#!/usr/bin/env python3
"""Launch one independently admitted Neo4j 5.26 loader reboot attempt."""

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import time

from horizondb_p2_launcher import checked_json, publish, require_private_file, sha, start_unit, state, write_receipt


ROOT = Path("/var/lib/agefreighter-p2")
SOURCE = ROOT / "neo4j-source-admission.json"
WRITER = ROOT / "neo4j-migration-admission.json"
ADMISSION = ROOT / "neo4j-loader-reboot-admission.json"
LAUNCH = ROOT / "neo4j-clean-launch.json"
RESULTS = ROOT / "neo4j-loader-reboot"
BEFORE = ROOT / "neo4j-source-before" / "receipt.json"
AFTER = ROOT / "neo4j-source-loader-reboot-after" / "receipt.json"
EVENTS = ROOT / "neo4j-loader-reboot-events.json"
FIXTURE_RECEIPT = ROOT / "fixture-receipt.json"
FIXTURE = Path("/mnt/agefreighter-p2")
FIXTURE_LUN = Path("/dev/disk/azure/scsi1/lun0")
FIXTURE_UNIT = r"mnt-agefreighter\x2dp2.mount"
FIXTURE_OPTIONS = {"ro", "noload", "nosuid", "nodev"}
BINARY = Path("/usr/local/lib/agefreighter-p2-neo4j/qualification.test")
PASSWORD = Path("/run/agefreighter-p2-neo4j-client/password")
BOOT = Path("/proc/sys/kernel/random/boot_id")
DROPIN = Path("/etc/needrestart/conf.d/99-agefreighter-p2-neo4j-reboot.conf")
RULE = r"$nrconf{override_rc}{qr(^agefreighter-p2-neo4j-reboot-(initial|resume)\.service$)} = 0;" + "\n"
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SHA = re.compile(r"[0-9a-f]{64}")
ACTION = "microsoft.compute/virtualmachines/restart/action"
WINDOW = timedelta(hours=3)
SOURCE_AND_RETIREMENT = timedelta(hours=3, minutes=31)
RESERVES = WINDOW + timedelta(minutes=15) + SOURCE_AND_RETIREMENT


def utc(value):
    at = datetime.fromisoformat(value)
    if at.utcoffset() != timedelta(0):
        raise ValueError("Neo4j reboot evidence times must be UTC")
    return at


def now():
    return datetime.now(timezone.utc)


def unit(phase):
    return f"agefreighter-p2-neo4j-reboot-{phase}.service"


def intent_path(phase):
    return LAUNCH if phase == "initial" else ROOT / "neo4j-loader-reboot-resume-launch.json"


def claim_path(phase):
    return ROOT / f"neo4j-loader-reboot-{phase}-claimed.json"


def matching_restart(events, arm, arm_sha, boot, current):
    correlation = events["activityCorrelationId"]
    records = events["events"]
    if events["recoveryArmSha256"] != arm_sha or not UUID.fullmatch(correlation) or (
        not UUID.fullmatch(boot) or not UUID.fullmatch(arm["loaderBootId"]) or arm["loaderBootId"] == boot
    ) or not isinstance(records, list) or len(records) != 2:
        raise ValueError("restart evidence must bind the original arm and a new loader boot")
    matched = {}
    for event in records:
        if not isinstance(event, dict) or not all(isinstance(event.get(key), str) for key in (
            "status", "eventDataId", "correlationId", "category", "operationName", "resourceId",
            "eventTimestamp", "submissionTimestamp",
        )):
            raise ValueError("malformed Neo4j loader restart activity")
        status = event["status"]
        if status not in ("Started", "Succeeded") or status in matched or not (
            UUID.fullmatch(event["eventDataId"]) and event["correlationId"] == correlation
            and event["category"] == "Administrative" and event["operationName"].lower() == ACTION
            and event["resourceId"].lower() == arm["restartResourceId"].lower()
        ):
            raise ValueError("require the exact loader restart's Administrative Started and Succeeded events")
        matched[status] = event
    start, finish = matched["Started"], matched["Succeeded"]
    armed, started, finished = (utc(arm["observedAtUtc"]), utc(start["eventTimestamp"]),
                                utc(finish["eventTimestamp"]))
    posted_start, posted_finish = utc(start["submissionTimestamp"]), utc(finish["submissionTimestamp"])
    if start["eventDataId"] == finish["eventDataId"] or not (
        utc(arm["startedAtUtc"]) <= armed <= started < armed + timedelta(minutes=2)
        and started < finished <= posted_finish <= current
        and started <= posted_start <= current < started + timedelta(minutes=15)
    ):
        raise ValueError("loader restart or resume is outside the original Neo4j attempt window")
    return started


def fixture(digest, *, restore):
    uuid = checked_json(FIXTURE_RECEIPT, digest)["fixtureDiskUUID"]
    if not UUID.fullmatch(uuid):
        raise ValueError("Neo4j fixture receipt does not identify an ext4 filesystem")
    device = FIXTURE_LUN.resolve(strict=True)
    disk = device.stat()
    if not stat.S_ISBLK(disk.st_mode) or subprocess.check_output(
        ["blkid", "-p", "-s", "UUID", "-o", "value", str(device)], text=True, timeout=5,
    ).strip() != uuid:
        raise ValueError("Neo4j fixture differs from the original LUN 0 filesystem")
    if (state(FIXTURE_UNIT, "What") not in (f"/dev/disk/by-uuid/{uuid}", str(device))
            or state(FIXTURE_UNIT, "Where") != str(FIXTURE) or state(FIXTURE_UNIT, "Type") != "ext4"
            or set(state(FIXTURE_UNIT, "Options").split(",")) != FIXTURE_OPTIONS):
        raise ValueError("Neo4j fixture mount unit differs from the original read-only configuration")
    probe = ["findmnt", "-rn", "-o", "MAJ:MIN,FSTYPE,OPTIONS", "--mountpoint", str(FIXTURE)]
    mounted = subprocess.run(probe, capture_output=True, text=True, timeout=5)
    if restore and mounted.returncode == 1 and not (mounted.stdout.strip() or mounted.stderr.strip()):
        if FIXTURE.resolve(strict=True) != FIXTURE or not FIXTURE.is_dir() or any(FIXTURE.iterdir()):
            raise ValueError("the Neo4j fixture mountpoint is not the original empty directory")
        subprocess.run(["systemctl", "start", FIXTURE_UNIT], check=True, timeout=30)
        mounted = subprocess.run(probe, capture_output=True, text=True, timeout=5)
    devno = f"{os.major(disk.st_rdev)}:{os.minor(disk.st_rdev)}"
    fields = mounted.stdout.split()
    options = set(fields[2].split(",")) if len(fields) == 3 else set()
    if mounted.returncode or fields[:2] != [devno, "ext4"] or not (
        {"ro", "nosuid", "nodev"} <= options and {"noload", "norecovery"} & options
    ):
        raise ValueError("the original Neo4j fixture is not mounted read-only")


def launch_record(phase, source, writer, admission, event):
    return {"phase": phase, "sourceAdmissionSha256": source, "writerAdmissionSha256": writer,
            "admissionSha256": admission, "restartEvidenceSha256": event}


def preflight(record, *, launching):
    phase = record["phase"]
    source_sha, writer_sha, admission_sha = (record[key] for key in
                                              ("sourceAdmissionSha256", "writerAdmissionSha256", "admissionSha256"))
    source, writer = checked_json(SOURCE, source_sha), checked_json(WRITER, writer_sha)
    admission = checked_json(ADMISSION, admission_sha)
    wave, major = source["waveId"], source["postgresqlMajor"]
    host = f"afhp2-{wave}-neo4j526-pg{major}"
    group = f"rg-agefreighter-horizon-p2-{wave}-neo4j526-pg{major}"
    subscription = writer["subscriptionId"]
    fixture_sha = admission["loaderFixtureReceiptSha256"]
    loader = f"/subscriptions/{subscription}/resourceGroups/{group}/providers/Microsoft.Compute/virtualMachines/{host}"
    if source["source"] != "neo4j526" or type(major) is not int or major not in (17, 18) or (
        not re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave) or not UUID.fullmatch(subscription)
        or socket.gethostname() != host or not SHA.fullmatch(fixture_sha)
    ) or not UUID.fullmatch(source["leaseId"]) or admission != {
        "format": "agefreighter-horizondb-p2-neo4j-loader-reboot-v1", "source": "neo4j526",
        "leaseId": source["leaseId"], "writerAdmissionSha256": writer_sha,
        "loaderResourceId": loader, "loaderFixtureReceiptSha256": fixture_sha,
    } or writer["sourceAdmissionSha256"] != source_sha:
        raise ValueError("require the exact independent Neo4j 5.26 loader reboot admission")
    datetime.strptime(wave[:8], "%Y%m%d")
    begin, deadline, current = utc(source["startedAtUtc"]), utc(source["deadlineUtc"]), now()
    if not begin <= current < deadline or deadline - begin > timedelta(hours=24):
        raise ValueError("the original Neo4j loader lease is not active")
    before_sha = writer["sourceBeforeSha256"]
    if checked_json(BEFORE, before_sha)["admissionSha256"] != source_sha:
        raise ValueError("source-before proof does not match the admitted Neo4j source")
    require_private_file(BINARY, 0o700)
    if sha(BINARY) != source["executableSha256"]:
        raise ValueError("Neo4j executable differs from the pinned candidate")
    require_private_file(PASSWORD, 0o600)
    if not re.fullmatch(rb"[0-9a-f]{64}", PASSWORD.read_bytes()) or subprocess.check_output(
        ["findmnt", "-rn", "-o", "FSTYPE", "--target", str(PASSWORD)], text=True, timeout=5,
    ).strip() != "tmpfs":
        raise ValueError("require the original Neo4j password restaged in private tmpfs")
    if phase == "resume":
        initial = claim_path("initial")
        claimed = checked_json(initial, sha(initial))
        if any(claimed.get(key) != record[key] for key in
               ("sourceAdmissionSha256", "writerAdmissionSha256", "admissionSha256")) or (
            claimed.get("phase") != "initial" or state(unit("initial"), "ActiveState") not in ("inactive", "failed")
        ):
            raise ValueError("resume requires the original claimed initial attempt to have been interrupted")
        arm_path = RESULTS / "recovery-arm.json"
        ready_path = RESULTS / "recovery-arm-ready.json"
        arm_sha = checked_json(ready_path, sha(ready_path))["recoveryArmSha256"]
        arm = checked_json(arm_path, arm_sha)
        if arm["restartResourceId"] != loader or arm["admissionSha256"] != admission_sha or not (
            begin <= utc(arm["startedAtUtc"]) <= current < utc(arm["startedAtUtc"]) + WINDOW
            <= deadline - SOURCE_AND_RETIREMENT
        ):
            raise ValueError("the original Neo4j arm is not in this loader lease")
        matching_restart(checked_json(EVENTS, record["restartEvidenceSha256"]), arm, arm_sha,
                         BOOT.read_text().strip(), now())
    fixture(fixture_sha, restore=phase == "resume" and launching)
    current = now()
    if phase == "initial" and deadline - current < RESERVES + (timedelta(seconds=30) if launching else timedelta()):
        raise ValueError("the original lease cannot accommodate the Neo4j reboot and source-after reserves")
    seconds = int((deadline - current - timedelta(minutes=15)).total_seconds())
    if seconds <= 0:
        raise ValueError("the loader lease has reached its retirement reserve")
    return before_sha, deadline, seconds


def checkpoint_matches(armed, durable, final, job):
    return (
        armed["ID"] == durable["ID"] == final["ID"] == job
        and armed["Status"] == "running" and durable["Status"] in ("running", "failed")
        and final["Status"] == "committed"
        and SHA.fullmatch(armed["ConfigFingerprint"])
        and armed["ConfigFingerprint"] == durable["ConfigFingerprint"] == final["ConfigFingerprint"]
        and type(armed["GraphGenerationID"]) is int and armed["GraphGenerationID"] > 0
        and armed["GraphGenerationID"] == durable["GraphGenerationID"] == final["GraphGenerationID"]
        and 42_000_000 <= armed["CommittedRows"] <= durable["CommittedRows"] < 44_800_000
        and final["CommittedRows"] == 56_000_000
        and armed["CommittedBytes"] <= durable["CommittedBytes"] <= final["CommittedBytes"]
        and 1 < armed["NextBatchID"] <= durable["NextBatchID"] < final["NextBatchID"]
        and all(row["ResumeToken"] and row["RejectedRows"] == row["SourceRejectedRows"] == 0
                for row in (armed, durable, final))
        and final["ResumeToken"] != durable["ResumeToken"]
        and (durable["NextBatchID"] > armed["NextBatchID"] or (
            durable["ResumeToken"] == armed["ResumeToken"] and durable["CommittedRows"] == armed["CommittedRows"]))
    )


def completion(record, before_sha, deadline, current):
    output = RESULTS / "resume"
    suite_path = output / "recovery-suite.json"
    suite_sha = sha(suite_path)
    suite = checked_json(suite_path, suite_sha)
    arm = checked_json(RESULTS / "recovery-arm.json", suite["armSha256"])
    started = checked_json(output / "resume-started.json", suite["resumeStartedSha256"])
    target = checked_json(output / "verification.json", suite["targetVerificationSha256"])
    before, after = checked_json(BEFORE, before_sha), checked_json(AFTER, suite["sourceAfterSha256"])
    report, job = target["comparison"], suite["jobId"]
    restart_at = matching_restart(checked_json(EVENTS, record["restartEvidenceSha256"]), arm, suite["armSha256"],
                                  suite["loaderBootId"], utc(started["resumedAtUtc"]))
    if not (suite["rebootAdmissionSha256"] == record["admissionSha256"] == arm["admissionSha256"]
            and suite["sourceBeforeSha256"] == before_sha
            and suite["armSha256"] == started["armSha256"]
            and started["restartEvidenceSha256"] == record["restartEvidenceSha256"]
            and started["loaderBootId"] == suite["loaderBootId"] == BOOT.read_text().strip()
            and utc(suite["restart"]["startedAtUtc"]) == restart_at
            and job == started["jobId"] == target["jobId"] == arm["jobId"]
            and started["checkpoint"] == target["before"]
            and checkpoint_matches(arm["checkpoint"], target["before"], target["after"], job)
            and all(before[key] == after[key] for key in ("admissionSha256", "version", "certificateSha256", "datasets"))
            and after["admissionSha256"] == record["sourceAdmissionSha256"]
            and report["status"] == "pass" and report["leaves"] == 561
            and report["expectedRows"] == report["actualRows"] == 56_000_000
            and report["expectedRootSha256"] == report["actualRootSha256"] == before["datasets"]["base"]["rootSha256"]
            and utc(before["finishedAtUtc"]) <= utc(arm["startedAtUtc"]) <= restart_at <= utc(started["resumedAtUtc"])
            <= utc(target["verifiedAtUtc"]) <= utc(after["startedAtUtc"]) < utc(after["finishedAtUtc"]) <= utc(suite["finishedAtUtc"])
            <= current <= deadline - timedelta(minutes=30)):
        raise ValueError("Neo4j reboot completion does not prove the same job, full target or unchanged source")
    return {"suiteSha256": suite_sha, "exitCode": 0, "jobId": job, "recordedAtUtc": current.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run"))
    parser.add_argument("phase", choices=("initial", "resume"))
    parser.add_argument("source_admission_sha256")
    parser.add_argument("writer_admission_sha256")
    parser.add_argument("reboot_admission_sha256")
    parser.add_argument("--restart-evidence-sha256")
    args = parser.parse_args()
    event = args.restart_evidence_sha256
    digests = (args.source_admission_sha256, args.writer_admission_sha256, args.reboot_admission_sha256)
    if sys.platform != "linux" or os.geteuid() != 0 or not all(SHA.fullmatch(pin) for pin in digests) or (
        (args.phase == "resume") != (event is not None) or (event is not None and not SHA.fullmatch(event))
    ):
        parser.error("require root on the dedicated Linux loader, exact admission pins and resume-only restart evidence")
    record = launch_record(args.phase, *digests, event)
    phase = args.phase
    os.umask(0o077)
    try:
        if args.action == "start" and any(os.path.lexists(path) for path in (intent_path(phase), claim_path(phase))):
            raise ValueError("an existing Neo4j reboot phase cannot be replayed")
        if args.action == "start" and state("apt-daily-upgrade.service", "ActiveState") != "inactive":
            raise ValueError("wait for the guest's current unattended upgrade to finish")
        if args.action == "run" or phase == "resume":
            require_private_file(DROPIN, 0o600)
            if DROPIN.read_text() != RULE:
                raise ValueError("Neo4j reboot service exclusion differs from the original launch")
        elif os.path.lexists(DROPIN):
            raise ValueError("an existing Neo4j reboot service exclusion cannot be replayed")
        before, deadline, seconds = preflight(record, launching=args.action == "start")
        if args.action == "start":
            write_receipt(intent_path(phase), record)
            if phase == "initial":
                publish(DROPIN, RULE)
            if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
                raise ValueError("an unattended upgrade started before admission")
            extra = ["--restart-evidence-sha256", event] if event else []
            start_unit(unit(phase), seconds, ROOT, ROOT / f"neo4j-loader-reboot-{phase}.log",
                       __file__, ["run", phase, *digests, *extra])
            for _ in range(8):
                if claim_path(phase).is_file() and state(unit(phase), "ActiveState") == "active":
                    print(f"P2_NEO4J_LOADER_REBOOT_{phase.upper()}_STARTED active", flush=True)
                    return
                time.sleep(2)
            raise ValueError("Neo4j reboot service did not become active; preserve the log and do not replay")
        invocation = os.environ.get("INVOCATION_ID", "")
        intent = intent_path(phase)
        if checked_json(intent, sha(intent)) != record or not re.fullmatch(r"[a-f0-9]{32}", invocation) or (
            state(unit(phase), "InvocationID") != invocation
        ):
            raise ValueError("require the exact admitted Neo4j reboot systemd invocation")
        write_receipt(claim_path(phase), {**record, "invocationId": invocation})
        env = {k: v for k, v in os.environ.items() if not k.startswith("AGEFREIGHTER_HORIZON_")}
        env.update(AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_ADMISSION=str(SOURCE),
                   AGEFREIGHTER_HORIZON_P2_NEO4J_MIGRATION_ADMISSION=str(WRITER),
                   AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_PHASE=phase,
                   AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_ADMISSION_SHA256=digests[2],
                   AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_EVIDENCE_SHA256=event or "")
        subprocess.run([str(BINARY), "-test.v", "-test.run=^TestHorizonDBP2Neo4jMigrateLoaderReboot$",
                        f"-test.timeout={seconds}s"], env=env, check=True)
        if phase != "resume":
            raise ValueError("initial Neo4j process exited without the approved loader reboot")
        write_receipt(RESULTS / "resume" / "process-completed.json", completion(record, before, deadline, now()))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Neo4j loader reboot: {err}\n")


if __name__ == "__main__":
    main()
