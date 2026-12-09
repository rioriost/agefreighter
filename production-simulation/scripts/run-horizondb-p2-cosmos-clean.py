#!/usr/bin/env python3
"""Launch one admitted Cosmos P2 clean group on its dedicated HorizonDB loader."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from horizondb_p2_launcher import checked_json, publish, require_private_file, sha, start_unit, state, write_receipt


ROOT = Path("/var/lib/agefreighter-p2")
SOURCE = ROOT / "cosmos-source-admission.json"
WRITER = ROOT / "cosmos-migration-admission.json"
STAGING = ROOT / "cosmos-staging"
BEFORE = ROOT / "cosmos-source-before" / "receipt.json"
AFTER = ROOT / "cosmos-source-after" / "receipt.json"
RESULTS = ROOT / "cosmos-results"
LAUNCH = ROOT / "cosmos-clean-launch.json"
RUN = ROOT / "cosmos-clean-claimed.json"
LOG = ROOT / "cosmos-clean.log"
BINARY = Path("/usr/local/lib/agefreighter-p2-cosmos/qualification.test")
UNIT = "agefreighter-p2-cosmos-clean.service"
DROPIN = Path("/etc/needrestart/conf.d/99-agefreighter-p2-cosmos-clean.conf")
RULE = r"$nrconf{override_rc}{qr(^agefreighter-p2-cosmos-clean\.service$)} = 0;" + "\n"
SHA = re.compile(r"[0-9a-f]{64}")
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
GROUPS = {"create-replace": ["create", "replace"], "create-append-upsert": ["create", "append", "upsert"]}
DATASETS = {"base": (56_000_000, 561), "append": (560_000, 18), "upsert": (560_000, 18)}
RETIREMENT = timedelta(minutes=15)
EVIDENCE = timedelta(minutes=15)
HANDOFF = timedelta(seconds=30)


def now():
    return datetime.now(timezone.utc)


def utc(value):
    at = datetime.fromisoformat(value)
    if at.utcoffset() != timedelta(0):
        raise ValueError("Cosmos evidence times must be UTC")
    return at


def read(path):
    require_private_file(path, 0o600)
    return json.loads(path.read_bytes())


def scan_limit(source):
    seconds, ru = source["maxScanSeconds"], source["maxScanRequestUnits"]
    if type(seconds) is not int or not 1 <= seconds <= 86400 or type(ru) not in (int, float) or not (
        ru > 0 and math.isfinite(ru)
    ):
        raise ValueError("require explicit Cosmos scan time and RU limits")
    return timedelta(seconds=seconds)


def proof_identities(proof, source, source_sha, phase, before_sha=None):
    charge = proof["requestCharge"]
    if (proof["phase"], proof["admissionSha256"], proof["seedReadbackSha256"], proof.get("beforeReceiptSha256")) != (
        phase, source_sha, source["seedReadbackSha256"], before_sha
    ) or not (type(charge) in (int, float) and 0 < charge <= source["maxScanRequestUnits"]) or (
        not timedelta(0) < utc(proof["finishedAtUtc"]) - utc(proof["startedAtUtc"]) <= scan_limit(source)
    ):
        raise ValueError("Cosmos scan receipt does not match the admitted source, phase, or bounds")
    snapshots = proof["datasets"]
    if snapshots.keys() != DATASETS.keys():
        raise ValueError("Cosmos scan lacks a complete set of source datasets")
    role = "cosmos-gremlin-etag" if source["source"] == "gremlin" else "cosmos-nosql-etag"
    identities = {}
    for name, (rows, leaves) in DATASETS.items():
        snapshot = snapshots[name]
        identity = snapshot["identity"]
        if (snapshot["container"] != name or identity["source"] != role or identity["recordCount"] != rows
                or identity["rangeRows"] != 100_000 or len(identity["leaves"]) != leaves
                or not SHA.fullmatch(identity["rootSha256"])):
            raise ValueError(f"Cosmos {name} scan does not contain every admitted source range")
        identities[name] = identity
    return identities


def preflight(source_sha, writer_sha, starting):
    source = checked_json(SOURCE, source_sha)
    writer = checked_json(WRITER, writer_sha)
    wave, layout, major = source["waveId"], source["source"], source["postgresqlMajor"]
    source_wave = source.get("sourceWaveId") or wave
    loader = f"afhp2-{wave}-{layout}-pg{major}"
    if not re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave) or not re.fullmatch(
        r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", source_wave
    ) or layout not in ("cosmos", "gremlin") or (
        type(major) is not int or major not in (17, 18) or socket.gethostname() != loader
    ) or not UUID.fullmatch(source["leaseId"]):
        raise ValueError("not the exact admitted Cosmos loader and lease")
    datetime.strptime(wave[:8], "%Y%m%d")
    datetime.strptime(source_wave[:8], "%Y%m%d")
    if writer["sourceAdmissionSha256"] != source_sha or not SHA.fullmatch(writer["sourceBeforeSha256"]) or not (
        re.fullmatch(re.escape(loader) + r"\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com", writer["writerHost"])
    ):
        raise ValueError("Cosmos writer does not bind the exact source-before proof and lane")
    modes = GROUPS.get(writer["cleanGroup"])
    seconds = writer["caseSeconds"]
    if modes is None or seconds.keys() != set(modes) or any(type(n) is not int or not 1 <= n <= 86400 for n in seconds.values()):
        raise ValueError("Cosmos clean group requires an exact time bound for each selected case")
    datasets = {"base", "append", "upsert"} if "upsert" in modes else {"base"}
    for name in ("portableManifestSha256", "targetOracleSha256"):
        pins = writer[name]
        if pins.keys() != datasets or not all(SHA.fullmatch(pin) for pin in pins.values()):
            raise ValueError(f"Cosmos clean group requires the exact pins in {name}")
    before = checked_json(BEFORE, writer["sourceBeforeSha256"])
    proof_identities(before, source, source_sha, "before")
    begin, deadline = utc(source["startedAtUtc"]), utc(source["deadlineUtc"])
    target_cutoff = deadline - RETIREMENT - EVIDENCE - scan_limit(source) - timedelta(minutes=1)
    latest = target_cutoff - timedelta(minutes=15, seconds=sum(seconds.values()))
    if starting:
        latest -= HANDOFF
    ready = utc(writer["writerReadyAtUtc"])
    if deadline - begin > timedelta(hours=24) or not (
        begin <= utc(before["startedAtUtc"]) < utc(before["finishedAtUtc"]) <= ready < now() <= latest
    ):
        raise ValueError("Cosmos clean group does not fit before the full source-after and retirement reserves")
    require_private_file(BINARY, 0o700)
    if sha(BINARY) != source["executableSha256"]:
        raise ValueError("Cosmos qualification binary differs from its admission")
    options = subprocess.check_output(
        ["findmnt", "-rn", "-o", "VFS-OPTIONS", "--mountpoint", "/mnt/agefreighter-p2"], text=True, timeout=5,
    )
    if "ro" not in options.strip().split(","):
        raise ValueError("require the dedicated read-only Cosmos fixture mount")
    for dataset in datasets:
        for suffix, key in (("portable", "portableManifestSha256"), ("target-oracle", "targetOracleSha256")):
            checked_json(STAGING / f"{dataset}-{suffix}.json", writer[key][dataset])
    current = now()
    if current > latest:
        raise ValueError("Cosmos preflight exhausted the setup window")
    original = {"waveId": wave, "source": layout, "postgresqlMajor": major, "leaseId": source["leaseId"],
                "sourceAdmissionSha256": source_sha, "migrationAdmissionSha256": writer_sha,
                "sourceBeforeSha256": writer["sourceBeforeSha256"], "cleanGroup": writer["cleanGroup"]}
    return source, writer, original, int((deadline - RETIREMENT - current).total_seconds()), target_cutoff


def launch(original, seconds):
    if any(os.path.lexists(path) for path in (LAUNCH, RUN, LOG, RESULTS, AFTER.parent, DROPIN)):
        raise ValueError("an existing Cosmos clean attempt or service exclusion cannot be replayed")
    if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
        raise ValueError("wait for the guest's current unattended upgrade to finish")
    write_receipt(LAUNCH, {**original, "claimedAtUtc": now().isoformat()})
    publish(DROPIN, RULE)
    if state("apt-daily-upgrade.service", "ActiveState") != "inactive":
        raise ValueError("an unattended upgrade started before admission")
    start_unit(UNIT, seconds, ROOT, LOG, __file__,
               ["run", original["sourceAdmissionSha256"], original["migrationAdmissionSha256"]])
    for _ in range(8):
        if RUN.is_file() and state(UNIT, "ActiveState") == "active":
            claim = read(RUN)
            if not all(claim[key] == value for key, value in original.items()) or (
                claim["invocationId"] != state(UNIT, "InvocationID")
            ):
                raise ValueError("active Cosmos service differs from the original claim; do not replay")
            print("P2_COSMOS_CLEAN_STARTED active", flush=True)
            return
        time.sleep(2)
    raise ValueError("Cosmos service did not become active; preserve the private log and do not replay")


def comparison_matches(comparison, oracle):
    return (
        comparison["status"] == "pass"
        and comparison["expectedRows"] == comparison["actualRows"] == oracle["recordCount"]
        and comparison["expectedRootSha256"] == comparison["actualRootSha256"] == oracle["rootSha256"]
        and comparison["fixtureRootSha256"] == oracle["fixtureRootSha256"]
        and comparison["leaves"] == len(oracle["leaves"])
    )


def completion(source, writer, original, target_cutoff):
    target_path, suite_path = RESULTS / "clean-cases.json", RESULTS / "clean-suite.json"
    target, suite = read(target_path), read(suite_path)
    source_sha, writer_sha, before_sha = (original[key] for key in
                                          ("sourceAdmissionSha256", "migrationAdmissionSha256", "sourceBeforeSha256"))
    group = writer["cleanGroup"]
    modes = GROUPS[group]
    target_sha, after_sha = sha(target_path), sha(AFTER)
    active = target["activeGeneration"]
    if (target["admissionSha256"], target["sourceBeforeSha256"], target["cleanGroup"], target["modes"]) != (
        writer_sha, before_sha, group, modes
    ) or type(active) is not int or active <= 0 or (
        suite["admissionSha256"], suite["sourceAdmissionSha256"], suite["cleanGroup"],
        suite["targetCleanSha256"], suite["sourceAfterSha256"]
    ) != (writer_sha, source_sha, group, target_sha, after_sha):
        raise ValueError("Cosmos terminal suite does not bind every selected case to this lease and source")
    before = checked_json(BEFORE, before_sha)
    after = checked_json(AFTER, after_sha)
    if proof_identities(before, source, source_sha, "before") != proof_identities(after, source, source_sha, "after", before_sha):
        raise ValueError("Cosmos document identity or ETag ranges changed during migration")
    cutoff = utc(source["deadlineUtc"]) - RETIREMENT - EVIDENCE
    finished = utc(target["finishedAtUtc"])
    suite_finished = utc(suite["finishedAtUtc"])
    if not (finished <= target_cutoff and finished <= utc(after["startedAtUtc"]) < utc(after["finishedAtUtc"])
            <= suite_finished):
        raise ValueError("Cosmos terminal evidence exceeded the admitted window")
    hashes, jobs = {}, set()
    generation, previous = None, utc(writer["writerReadyAtUtc"])
    for mode in modes:
        dataset = mode if mode in ("append", "upsert") else "base"
        oracle = checked_json(STAGING / f"{dataset}-target-oracle.json", writer["targetOracleSha256"][dataset])
        path = RESULTS / f"{mode}-verification.json"
        evidence = read(path)
        job, current_generation = evidence["jobId"], evidence["generation"]
        if evidence["mode"] != mode or not UUID.fullmatch(job) or job in jobs or type(current_generation) is not int or (
            current_generation <= 0 or (mode == "replace" and current_generation == generation)
            or (mode in ("append", "upsert") and current_generation != generation)
            or not previous <= utc(evidence["startedAtUtc"]) <= utc(evidence["verifiedAtUtc"]) <= finished
            or not comparison_matches(evidence["comparison"], oracle)
        ):
            raise ValueError(f"Cosmos {mode} did not verify the admitted target case and graph generation")
        jobs.add(job)
        generation, previous = current_generation, utc(evidence["verifiedAtUtc"])
        hashes[path.name] = sha(path)
        if mode == "replace":
            backup_path, visibility_path = RESULTS / "replace-backup.json", RESULTS / "replace-visibility.json"
            backup = read(backup_path)
            visibility = read(visibility_path)
            if not comparison_matches(backup["comparison"], oracle) or not visibility["backupGraph"] or (
                backup["backup"]["graph"] != visibility["backupGraph"]
            ):
                raise ValueError("Cosmos replace lacks the verified retained backup")
            hashes.update({item.name: sha(item) for item in (backup_path, visibility_path)})
    if generation != active:
        raise ValueError("Cosmos active generation differs from the last selected case")
    suite_sha = sha(suite_path)
    current = now()
    if not suite_finished <= current < cutoff:
        raise ValueError("Cosmos terminal evidence exceeded the admitted window")
    return {**original, "suiteSha256": suite_sha, "targetProofsSha256": hashes,
            "exitCode": 0, "recordedAtUtc": current.isoformat()}


def run(source, writer, original, seconds, target_cutoff):
    invocation = os.environ.get("INVOCATION_ID", "")
    if not re.fullmatch(r"[a-f0-9]{32}", invocation) or state(UNIT, "InvocationID") != invocation:
        raise ValueError("Cosmos clean group must run from the exact systemd service invocation")
    intent = read(LAUNCH)
    if not all(intent[key] == value for key, value in original.items()) or DROPIN.read_text() != RULE:
        raise ValueError("Cosmos clean service differs from the original launch claim")
    write_receipt(RUN, {**intent, "invocationId": invocation})
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root", "LANG": "C.UTF-8",
        "AZURE_TOKEN_CREDENTIALS": "ManagedIdentityCredential",
        "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_ADMISSION": str(SOURCE),
        "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_ADMISSION_SHA256": original["sourceAdmissionSha256"],
        "AGEFREIGHTER_HORIZON_P2_COSMOS_MIGRATION_ADMISSION": str(WRITER),
        "AGEFREIGHTER_HORIZON_P2_COSMOS_MIGRATION_ADMISSION_SHA256": original["migrationAdmissionSha256"],
    }
    subprocess.run([str(BINARY), "-test.v", "-test.run=^TestHorizonDBP2CosmosMigrateClean$",
                    f"-test.timeout={seconds}s"], env=env, check=True)
    proof = completion(source, writer, original, target_cutoff)
    write_receipt(RESULTS / "process-completed.json", {**proof, "invocationId": invocation})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "run"))
    parser.add_argument("source_admission_sha256")
    parser.add_argument("migration_admission_sha256")
    args = parser.parse_args()
    source_sha, writer_sha = args.source_admission_sha256, args.migration_admission_sha256
    if sys.platform != "linux" or os.geteuid() != 0 or not SHA.fullmatch(source_sha) or not SHA.fullmatch(writer_sha):
        parser.error("require root on the dedicated Linux loader and both approved admission hashes")
    os.umask(0o077)
    try:
        source, writer, original, seconds, target_cutoff = preflight(source_sha, writer_sha, args.phase == "start")
        if args.phase == "start":
            launch(original, seconds)
        else:
            run(source, writer, original, seconds, target_cutoff)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Cosmos clean launch: {err}\n")


if __name__ == "__main__":
    main()
