#!/usr/bin/env python3
"""Launch one admitted Neo4j P2 clean or recovery suite on its dedicated loader."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from horizondb_p2_launcher import checked_json, instance_metadata, publish, require_private_file, sha, source_tls_env, start_unit, state, write_receipt


ROOT = Path("/var/lib/agefreighter-p2")
SOURCE = ROOT / "neo4j-source-admission.json"
SOURCE_CA = ROOT / "neo4j-staging" / "source-ca.pem"
WRITER = ROOT / "neo4j-migration-admission.json"
PRIVATE_SQL = ROOT / "neo4j-writer-private-sql.json"
RECOVERY = ROOT / "neo4j-process-recovery-admission.json"
TARGET_RECOVERY = ROOT / "neo4j-target-recovery-admission.json"
SOURCE_RECOVERY = ROOT / "neo4j-source-recovery-admission.json"
BEFORE = ROOT / "neo4j-source-before" / "receipt.json"
AFTER = ROOT / "neo4j-source-after" / "receipt.json"
RESULTS = ROOT / "neo4j-results"
RECOVERY_RESULTS = ROOT / "neo4j-process-recovery"
RECOVERY_AFTER = ROOT / "neo4j-source-process-recovery-after" / "receipt.json"
TARGET_RESULTS = ROOT / "neo4j-target-recovery"
TARGET_AFTER = ROOT / "neo4j-source-target-recovery-after" / "receipt.json"
SOURCE_RESULTS = ROOT / "neo4j-source-recovery"
SOURCE_AFTER = ROOT / "neo4j-source-source-recovery-after" / "receipt.json"
LAUNCH = ROOT / "neo4j-clean-launch.json"
RUN = ROOT / "neo4j-clean-claimed.json"
LOG = ROOT / "neo4j-clean.log"
BINARY = Path("/usr/local/lib/agefreighter-p2-neo4j/qualification.test")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
UNIT = "agefreighter-p2-neo4j-clean.service"
DROPIN = Path("/etc/needrestart/conf.d/99-agefreighter-p2-neo4j-clean.conf")
RULE = r"$nrconf{override_rc}{qr(^agefreighter-p2-neo4j-clean\.service$)} = 0;" + "\n"
SHA = re.compile(r"[0-9a-f]{64}")
SUITE_WINDOW = timedelta(hours=13, minutes=46)
SHORT_CLEAN_WAVE = "20261202-w01"
SHORT_CLEAN_PROFILE = SHORT_CLEAN_WAVE + "-neo4j44-clean-6h"
SHORT_SUITE_WINDOW = timedelta(hours=9, minutes=46)
STARTED_MARKER = "P2_NEO4J_CLEAN_STARTED "
RECOVERY_WINDOW = timedelta(hours=6, minutes=46)
RETIREMENT = timedelta(minutes=15)
EVIDENCE = timedelta(minutes=15)


def now():
    return datetime.now(timezone.utc)


def utc(value):
    at = datetime.fromisoformat(value)
    if at.utcoffset() != timedelta(0):
        raise ValueError("Neo4j evidence times must be UTC")
    return at


def read(path):
    return json.loads(path.read_bytes())


def clean_window(source, writer, recovery):
    profile = writer.get("cleanProfile", "")
    if profile == "" and source["waveId"] != SHORT_CLEAN_WAVE:
        return RECOVERY_WINDOW if recovery else SUITE_WINDOW
    if (recovery or profile != SHORT_CLEAN_PROFILE or source["waveId"] != SHORT_CLEAN_WAVE
            or source["source"] != "neo4j44"
            or source.get("sourceIPv4") != {17: "10.86.2.36", 18: "10.86.2.52"}.get(source["postgresqlMajor"])
            or not timedelta(0) < utc(source["deadlineUtc"]) - utc(source["startedAtUtc"]) <= timedelta(hours=16)):
        raise ValueError("the shorter clean window is restricted to the approved Neo4j 4.4 clean pair")
    return SHORT_SUITE_WINDOW


def require_private_writer(writer, loader):
    host = writer["writerHost"]
    address = ipaddress.IPv4Address(writer["writerPrivateIPv4"])
    subnet = ipaddress.IPv4Network("10.86.1.0/24")
    if not re.fullmatch(re.escape(loader) + r"\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com", host) or not (
        subnet.network_address + 4 <= address < subnet.broadcast_address
    ):
        raise ValueError("the private writer admission must bind the exact loader and endpoint subnet")
    records = subprocess.check_output(["getent", "ahosts", host], text=True, timeout=5).splitlines()
    if {line.split()[0] for line in records if line.strip()} != {str(address)}:
        raise ValueError("the writer FQDN must resolve only to its admitted private endpoint")


def require_private_sql(source, writer, current):
    digest = writer.get("writerSqlSha256", "")
    if not SHA.fullmatch(digest):
        raise ValueError("require the independently observed private-writer SQL receipt")
    proof = checked_json(PRIVATE_SQL, digest)
    if not (proof["host"] == writer["writerHost"] and proof["writerPrivateIPv4"] == writer["writerPrivateIPv4"]
            and proof["identityClientId"] == writer["identityClientId"] and proof["leaseId"] == source["leaseId"]
            and proof["loaderVmId"].lower() == writer["loaderVmId"]
            and proof["writerTlsVerified"] is True and proof["writerReadyAtUtc"] == writer["writerReadyAtUtc"]
            and utc(source["startedAtUtc"]) <= utc(proof["writerReadyAtUtc"]) <= current
            and utc(proof["tokenExpiresAtUtc"]) >= utc(source["deadlineUtc"]) + timedelta(minutes=5)):
        raise ValueError("private writer SQL receipt differs from the original lane or lease")


def require_original_loader(writer, hostname):
    subscription, vm = writer["subscriptionId"], writer["loaderVmId"]
    path = (f"/subscriptions/{subscription}/resourceGroups/rg-agefreighter-horizon-p2-{hostname.removeprefix('afhp2-')}"
            f"/providers/Microsoft.Compute/virtualMachines/{hostname}")
    identity = instance_metadata()
    if not (identity["name"] == hostname and identity["resourceId"].lower() == path.lower()
            and identity["vmId"].lower() == vm):
        raise ValueError("clean launch requires the original loader VM")


def lease_window(source, hostname, current, starting, recovery=False, *, window=None):
    wave, version, major = source["waveId"], source["source"], source["postgresqlMajor"]
    if not re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave) or version not in ("neo4j44", "neo4j526") or (
        type(major) is not int or major not in (17, 18)
    ) or hostname != f"afhp2-{wave}-{version}-pg{major}":
        raise ValueError("not the exact admitted Neo4j loader")
    datetime.strptime(wave[:8], "%Y%m%d")
    begin, deadline = utc(source["startedAtUtc"]), utc(source["deadlineUtc"])
    minimum = window if window is not None else (RECOVERY_WINDOW if recovery else SUITE_WINDOW)
    if starting:
        minimum += timedelta(seconds=30)
    if not begin <= current <= deadline - minimum or deadline - begin > timedelta(hours=24):
        raise ValueError("the original lease cannot accommodate the Neo4j run and evidence reserves")
    return deadline


def recovery_paths(kind):
    return {
        "process": (RECOVERY, RECOVERY_RESULTS, RECOVERY_AFTER, "neo4j44"),
        "target": (TARGET_RECOVERY, TARGET_RESULTS, TARGET_AFTER, "neo4j526"),
        "source": (SOURCE_RECOVERY, SOURCE_RESULTS, SOURCE_AFTER, "neo4j44"),
    }[kind]


def preflight(source_sha, writer_sha, starting, recovery_sha=None, *, kind="process"):
    source = checked_json(SOURCE, source_sha)
    writer = checked_json(WRITER, writer_sha)
    window = clean_window(source, writer, recovery_sha is not None)
    hostname = socket.gethostname()
    deadline = lease_window(source, hostname, now(), starting, window=window)
    if source["waveId"] == SHORT_CLEAN_WAVE:
        require_original_loader(writer, hostname)
        require_private_writer(writer, hostname)
        require_private_sql(source, writer, now())
        source_tls_env(SOURCE_CA, source["sourceCertificateSha256"])
    if recovery_sha is not None:
        path, _, _, version = recovery_paths(kind)
        recovery = checked_json(path, recovery_sha)
        expected = {
            "format": f"agefreighter-horizondb-p2-neo4j-{kind}-recovery-v1",
            "leaseId": source["leaseId"], "writerAdmissionSha256": writer_sha,
        }
        if kind != "process":
            expected["source"] = version
        if kind == "source":
            container, started = recovery["containerId"], recovery["containerStartedAtUtc"]
            if not SHA.fullmatch(container) or not utc(source["startedAtUtc"]) <= utc(started) < now():
                raise ValueError("require the independently admitted frozen Neo4j container from this lease")
            expected.update(containerId=container, containerStartedAtUtc=started)
        if source["source"] != version or recovery != expected:
            raise ValueError("require the independently approved Neo4j fault, source, lease and writer")
    if writer["sourceAdmissionSha256"] != source_sha or not SHA.fullmatch(writer["sourceBeforeSha256"]):
        raise ValueError("target admission does not bind the original Neo4j source and before readback")
    before = checked_json(BEFORE, writer["sourceBeforeSha256"])
    if before["admissionSha256"] != source_sha:
        raise ValueError("source-before readback does not match the original Neo4j lane")
    require_private_file(BINARY, 0o700)
    if sha(BINARY) != source["executableSha256"]:
        raise ValueError("qualification binary does not match the admitted executable")
    options = subprocess.check_output(
        ["findmnt", "-rn", "-o", "OPTIONS", "--mountpoint", "/mnt/agefreighter-p2"], text=True, timeout=5,
    )
    if "ro" not in options.strip().split(","):
        raise ValueError("require the dedicated read-only Neo4j fixture mount")
    seconds = int((deadline - now() - RETIREMENT).total_seconds())
    if seconds < (window - RETIREMENT).total_seconds():
        raise ValueError("Neo4j preflight exhausted the setup window")
    return writer["sourceBeforeSha256"], deadline, seconds


def launch(source_sha, writer_sha, seconds, recovery_sha=None, *, kind="process", retain_exit=False):
    if any(os.path.lexists(path) for path in (LAUNCH, RUN, LOG, RESULTS, AFTER.parent,
                                              RECOVERY_RESULTS, RECOVERY_AFTER.parent,
                                              TARGET_RESULTS, TARGET_AFTER.parent,
                                              SOURCE_RESULTS, SOURCE_AFTER.parent, DROPIN)):
        raise ValueError("an existing Neo4j attempt or service exclusion cannot be replayed")
    if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
        raise ValueError("wait for the guest's current unattended upgrade to finish")
    write_receipt(LAUNCH, {"sourceAdmissionSha256": source_sha, "migrationAdmissionSha256": writer_sha,
                           "claimedAtUtc": now().isoformat(),
                           **({"recoveryAdmissionSha256": recovery_sha} if recovery_sha is not None else {}),
                           **({"recoveryKind": kind} if kind != "process" else {})})
    publish(DROPIN, RULE)
    if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
        raise ValueError("an unattended upgrade started before admission")
    extra = [f"--{kind}-recovery-sha256", recovery_sha] if recovery_sha is not None else []
    start_unit(UNIT, seconds, ROOT, LOG, __file__, ["run", source_sha, writer_sha, *extra], retain_exit=retain_exit)
    for _ in range(8):
        if RUN.is_file() and state(UNIT, "ActiveState") == "active":
            marker = f"{kind.upper()}_RECOVERY" if recovery_sha is not None else "CLEAN"
            if retain_exit:
                require_private_file(RUN, 0o600)
                raw = RUN.read_bytes()
                claim = json.loads(raw)
                invocation = claim["invocationId"]
                if not re.fullmatch(r"[a-f0-9]{32}", invocation) or state(UNIT, "InvocationID") != invocation:
                    raise ValueError("the active unit differs from the original clean invocation")
                summary = {"claim": claim, "claimSha256": hashlib.sha256(raw).hexdigest(),
                           "bootId": BOOT_ID.read_text().strip()}
                print(STARTED_MARKER + json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
            else:
                print(f"P2_NEO4J_{marker}_STARTED active", flush=True)
            return
        time.sleep(2)
    raise ValueError("Neo4j service did not become active; preserve the private log and do not replay")


def completion(source_sha, writer_sha, before_sha, cutoff, current):
    target_path, suite_path = RESULTS / "clean-cases.json", RESULTS / "clean-suite.json"
    target, suite, after = read(target_path), read(suite_path), read(AFTER)
    if target["modes"] != ["create", "replace", "append", "upsert"] or (
        type(target["activeGeneration"]) is not int or target["activeGeneration"] <= 0
    ) or target["admissionSha256"] != writer_sha or target["sourceBeforeSha256"] != before_sha or (
        suite["admissionSha256"] != writer_sha or suite["targetCleanSha256"] != sha(target_path)
    ) or suite["sourceAfterSha256"] != sha(AFTER) or after["admissionSha256"] != source_sha or not (
        utc(target["finishedAtUtc"]) <= utc(after["startedAtUtc"]) < utc(after["finishedAtUtc"])
        <= utc(suite["finishedAtUtc"]) <= current <= cutoff
    ):
        raise ValueError("require the four target cases and linked unchanged-source proof before the evidence cutoff")
    return {"suiteSha256": sha(suite_path), "exitCode": 0, "recordedAtUtc": current.isoformat()}


def source_fault_matches(results, fault, approval, restored, resumed):
    source = checked_json(SOURCE_RECOVERY, approval)
    evidence = {}
    for kind in ("Arm", "Exit", "Restart"):
        path = results / f"resume-source-{kind.lower()}.json"
        evidence[kind] = checked_json(path, fault[f"source{kind}Sha256"])
    arm, failure, restart = (evidence[kind] for kind in ("Arm", "Exit", "Restart"))
    arm_sha, job = fault["sourceArmSha256"], fault["jobId"]
    return (
        fault.get("signal") is None and fault["fault"] == "Neo4j source container stop/start"
        and arm["recoveryAdmissionSha256"] == approval and arm["jobId"] == failure["jobId"] == job
        and failure["armSha256"] == restart["armSha256"] == arm_sha
        and arm["containerId"] == source["containerId"]
        and restart["sourceHost"] == arm["sourceHost"] == f"{socket.gethostname()}-source"
        and restart["startedContainerId"] == restart["stoppedContainerId"] == arm["containerId"]
        and utc(restart["originalContainerStartedAtUtc"]) == utc(arm["containerStartedAtUtc"]) == utc(source["containerStartedAtUtc"])
        and failure["sourceProbeFailure"] in ("connection-refused", "connection-reset")
        and 22_400_000 <= arm["committedRows"] == fault["committedBeforeInterruption"] <= fault["durableCommittedRows"] < 25_200_000
        and arm["generation"] == fault["generation"] and arm["jobConfigSha256"] == fault["jobConfigSha256"]
        and utc(arm["armedAtUtc"]) <= utc(restart["stopSubmittedAtUtc"]) == utc(fault["injectedAtUtc"])
        <= utc(restart["stoppedAtUtc"]) <= utc(restart["startSubmittedAtUtc"])
        <= utc(restart["containerStartedAtUtc"]) == restored <= utc(restart["verifiedAtUtc"])
        < utc(arm["armedAtUtc"]) + timedelta(minutes=10)
        and utc(restart["verifiedAtUtc"]) <= resumed
        and utc(restart["stopSubmittedAtUtc"]) <= utc(failure["observedAtUtc"]) < utc(restart["startSubmittedAtUtc"])
    )


def recovery_completion(source_sha, before_sha, recovery_sha, cutoff, current, *, kind="process"):
    _, results, source_after, _ = recovery_paths(kind)
    suite_path = results / f"{kind}-recovery-suite.json"
    proof_paths = {
        "faultSha256": results / "resume-fault.json",
        "resumeSha256": results / "resume-restart.json",
        "targetVerificationSha256": results / "resume-verification.json",
        "sourceAfterSha256": source_after,
    }
    suite = read(suite_path)
    if (suite["recoveryAdmissionSha256"], suite["sourceBeforeSha256"]) != (recovery_sha, before_sha) or (
        sha(BEFORE) != before_sha or any(suite[key] != sha(path) for key, path in proof_paths.items())
    ):
        raise ValueError("Neo4j recovery proof differs from its admitted evidence")
    fault, resume, target, after = (read(path) for path in proof_paths.values())
    before = read(BEFORE)
    if after["admissionSha256"] != source_sha or any(
        after[key] != before[key] for key in ("admissionSha256", "version", "certificateSha256", "datasets")
    ):
        raise ValueError("Neo4j source identity or canonical ranges changed after recovery")
    comparison = target["comparison"]
    if not (comparison["status"] == "pass"
            and comparison["expectedRows"] == comparison["actualRows"] == target["committedRows"] == 56_000_000
            and comparison["expectedRootSha256"] == comparison["actualRootSha256"] == before["datasets"]["base"]["rootSha256"]):
        raise ValueError("require the complete Neo4j target comparison against the admitted base")
    generation, job = suite["activeGeneration"], suite["jobId"]
    injected, restored = utc(fault["injectedAtUtc"]), utc(resume["restoredAtUtc"])
    cleared = injected
    if kind == "target":
        cleared = utc(fault["restoredAtUtc"])
        matched_fault = (
            fault.get("signal") is None and fault["fault"] == "lane-local target connectivity"
            and type(fault["closedConnections"]) is int and fault["closedConnections"] > 0
            and type(fault["rejectedConnections"]) is int and fault["rejectedConnections"] >= 0
            and 33_600_000 <= fault["committedBeforeInterruption"] <= fault["durableCommittedRows"] < 39_200_000
            and cleared == restored
        )
    elif kind == "source":
        cleared = utc(fault["restoredAtUtc"])
        matched_fault = cleared == restored and source_fault_matches(
            results, fault, recovery_sha, restored, utc(resume["resumedAtUtc"]))
    else:
        matched_fault = (
            fault.get("fault") is None and fault["signal"] == "SIGKILL"
            and 14_000_000 <= fault["committedBeforeKill"] <= fault["durableCommittedRows"] < 16_800_000
        )
    if not (type(generation) is int and generation > 0
            and fault["generation"] == resume["generation"] == target["generation"] == generation
            and fault["jobId"] == resume["jobId"] == target["jobId"] == job
            and matched_fault
            and fault["durableCheckpoint"] and fault["durableCheckpoint"] == resume["checkpoint"] and target["mode"] == "resume"
            and utc(before["finishedAtUtc"]) <= utc(target["startedAtUtc"]) <= injected <= restored
            <= utc(resume["resumedAtUtc"]) < cleared + timedelta(minutes=15)
            and utc(resume["resumedAtUtc"]) <= utc(target["verifiedAtUtc"]) <= utc(after["startedAtUtc"])
            < utc(after["finishedAtUtc"]) <= utc(suite["finishedAtUtc"]) <= current <= cutoff):
        raise ValueError("require the same Neo4j recovery job, durable checkpoint, target and unchanged source within the lease")
    return {"suiteSha256": sha(suite_path), "exitCode": 0, "recordedAtUtc": current.isoformat()}


def run(source_sha, writer_sha, before_sha, deadline, seconds, recovery_sha=None, *, kind="process"):
    invocation = os.environ.get("INVOCATION_ID", "")
    if not re.fullmatch(r"[a-f0-9]{32}", invocation) or state(UNIT, "InvocationID") != invocation:
        raise ValueError("Neo4j must run from the exact systemd service invocation")
    intent = read(LAUNCH)
    if (intent["sourceAdmissionSha256"], intent["migrationAdmissionSha256"], intent.get("recoveryAdmissionSha256")) != (
        source_sha, writer_sha, recovery_sha
    ) or intent.get("recoveryKind") != (kind if kind != "process" else None) or DROPIN.read_text() != RULE:
        raise ValueError("Neo4j service differs from its original launch claim")
    write_receipt(RUN, {**intent, "invocationId": invocation})
    env = dict(os.environ)
    for key in ("AGEFREIGHTER_HORIZON_P2_NEO4J_WORKER", "AGEFREIGHTER_HORIZON_P2_NEO4J_PROCESS_RECOVERY_ADMISSION",
                "AGEFREIGHTER_HORIZON_P2_NEO4J_TARGET_RECOVERY_ADMISSION",
                "AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_RECOVERY_ADMISSION",
                "AGEFREIGHTER_HORIZON_P2_RESUME", "AGEFREIGHTER_HORIZON_P2_JOB_ID"):
        env.pop(key, None)
    env.update(AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_ADMISSION=str(SOURCE),
               AGEFREIGHTER_HORIZON_P2_NEO4J_MIGRATION_ADMISSION=str(WRITER))
    source = checked_json(SOURCE, source_sha)
    if source["waveId"] == SHORT_CLEAN_WAVE:
        env.update(source_tls_env(SOURCE_CA, source["sourceCertificateSha256"]))
    mode = "Clean"
    if recovery_sha is not None:
        mode = f"{kind.title()}Recovery"
        env[f"AGEFREIGHTER_HORIZON_P2_NEO4J_{kind.upper()}_RECOVERY_ADMISSION"] = str(recovery_paths(kind)[0])
    subprocess.run([str(BINARY), "-test.v", f"-test.run=^TestHorizonDBP2Neo4jMigrate{mode}$",
                    f"-test.timeout={seconds}s"], env=env, check=True)
    cutoff = deadline - RETIREMENT - EVIDENCE
    if recovery_sha is not None:
        _, result, _, _ = recovery_paths(kind)
        proof = recovery_completion(source_sha, before_sha, recovery_sha, cutoff, now(), kind=kind)
    else:
        result, proof = RESULTS, completion(source_sha, writer_sha, before_sha, cutoff, now())
    write_receipt(result / "process-completed.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "run"))
    parser.add_argument("source_admission_sha256")
    parser.add_argument("migration_admission_sha256")
    recovery_options = parser.add_mutually_exclusive_group()
    for kind in ("process", "target", "source"):
        recovery_options.add_argument(f"--{kind}-recovery-sha256")
    args = parser.parse_args()
    source, writer = args.source_admission_sha256, args.migration_admission_sha256
    kind, recovery = next(((kind, value) for kind, value in (
        ("process", args.process_recovery_sha256), ("target", args.target_recovery_sha256),
        ("source", args.source_recovery_sha256),
    ) if value is not None), ("process", None))
    if sys.platform != "linux" or os.geteuid() != 0 or not SHA.fullmatch(source) or not SHA.fullmatch(writer) or (
        recovery is not None and not SHA.fullmatch(recovery)
    ):
        parser.error("require root on the dedicated Linux loader and exact approved admission hashes")
    os.umask(0o077)
    try:
        before, deadline, seconds = preflight(source, writer, args.phase == "start", recovery, kind=kind)
        if args.phase == "start":
            admitted = checked_json(WRITER, writer)
            launch(source, writer, seconds, recovery, kind=kind, retain_exit=admitted.get("cleanProfile") == SHORT_CLEAN_PROFILE)
        else:
            run(source, writer, before, deadline, seconds, recovery, kind=kind)
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Neo4j launch: {err}\n")


if __name__ == "__main__":
    main()
