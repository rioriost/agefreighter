#!/usr/bin/env python3
"""Verify the frozen Neo4j 4.4 source on the original loader and emit only compact evidence."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import sys

from horizondb_p2_launcher import checked_json, instance_metadata, publish, require_private_file, sha, source_tls_env


ROOT = Path("/var/lib/agefreighter-p2")
TOOLS = Path("/usr/local/lib/agefreighter-p2-neo4j")
BOOT = ROOT / "neo4j-source-boot.json"
FIXTURE = ROOT / "fixture-receipt.json"
FIXTURE_DISK = Path("/dev/disk/azure/scsi1/lun0")
STAGING = ROOT / "neo4j-staging"
SOURCE = ROOT / "neo4j-source-admission.json"
CA = STAGING / "source-ca.pem"
OUTPUT = ROOT / "neo4j-source-before"
LOG = ROOT / "neo4j-source-before.log"
MARKER = "P2_NEO4J44_SOURCE_BEFORE "
WAVE = "20261202-w01"
IP = {17: "10.86.2.36", 18: "10.86.2.52"}
HANDOFF = "agefreighter-horizondb-p2-neo4j44-handoff-v1"
RUNWAY = timedelta(hours=9, minutes=46, seconds=30)
COMMAND_SECONDS = 90 * 60
MINIMUM_SCAN = timedelta(minutes=30)
SHA = re.compile(r"[a-f0-9]{64}")
DATASETS = {
    "base": (
        56_000_000, 561, "561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780",
        "c546ef41943f957299ede2d8e07d42925ee58ee69ed13a425e18c922ff67ddd3",
    ),
    "append": (
        560_000, 18, "fba47f5963ae0a3d71e443ce34a8d33e165f2e1f7a1b451c594d21b651b5f42f",
        "855cd7a592675e52684b6cf8f94f3abc64166d9f7f3fd6f6dfcb1a3dfc34c8ac",
    ),
    "upsert": (
        560_000, 18, "994dd124bc2f8d6aa2b9da2f4fef996bffbe402b53f17520413d9a5729239c65",
        "ce9b79943ec482f60a4af59d33b35748292bc6e0cb60784b208411fc7ee3cd36",
    ),
}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def utc(value):
    stamp = datetime.fromisoformat(value)
    need(stamp.utcoffset() == timedelta(0), "source evidence must use UTC")
    return stamp


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def admission(boot):
    return json_bytes({
        "waveId": WAVE, "source": "neo4j44", "postgresqlMajor": boot["major"], "leaseId": boot["leaseId"],
        "startedAtUtc": boot["startedAtUtc"], "deadlineUtc": boot["deadlineUtc"], "sourceIPv4": boot["sourceIPv4"],
        "sourceCertificateSha256": boot["sourceCertificateSha256"], "guardConfigSha256": boot["guardConfigSha256"],
        "sourceFixtureReceiptSha256": boot["sourceFixtureSha256"], "executableSha256": boot["qualificationSha256"],
    })


def expected_datasets():
    return {name: {"rows": rows, "ranges": ranges, "fixtureRootSha256": raw, "rootSha256": root}
            for name, (rows, ranges, raw, root) in DATASETS.items()}


def compact(receipt, boot, boot_sha, receipt_sha):
    admission_sha = digest(admission(boot))
    need(receipt["version"] == "4.4.48" and receipt["admissionSha256"] == admission_sha
         and receipt["certificateSha256"] == boot["sourceCertificateSha256"]
         and receipt["datasets"].keys() == DATASETS.keys(), "source receipt does not identify this frozen Neo4j admission")
    datasets = {}
    for mode, expected in expected_datasets().items():
        row = receipt["datasets"][mode]
        dataset = {"rows": row["recordCount"], "ranges": len(row["leaves"]), "fixtureRootSha256": row["fixtureRootSha256"],
                   "rootSha256": row["rootSha256"]}
        need(dataset == expected and row["version"] == 1 and row["source"] == "neo4j"
             and row["rangeRows"] == 100_000 and row["canonicalVersion"] == "agefreighter-production-simulation-v1",
             f"{mode}: require complete live Neo4j parity against the standalone source oracle")
        datasets[mode] = dataset
    return {"bootedSha256": boot_sha, "fixtureReceiptSha256": boot["fixtureReceiptSha256"],
            "sourceFixtureSha256": boot["sourceFixtureSha256"],
            "admissionSha256": admission_sha, "sourceBeforeSha256": receipt_sha, "version": receipt["version"],
            "certificateSha256": receipt["certificateSha256"], "datasets": datasets,
            "startedAtUtc": receipt["startedAtUtc"], "finishedAtUtc": receipt["finishedAtUtc"]}


def guest(boot_sha, *, now=lambda: datetime.now(timezone.utc), inspect=instance_metadata):
    boot = checked_json(BOOT, boot_sha)
    major = boot["major"]
    worker = f"afhp2-{WAVE}-neo4j44-pg{major}"
    identity = inspect()
    start, deadline, observed = (utc(boot[key]) for key in ("startedAtUtc", "deadlineUtc", "observedAtUtc"))
    cutoff = deadline - RUNWAY
    need(boot["format"] == HANDOFF and boot["phase"] == "booted" and boot["sourceParityVerified"] is False
         and type(major) is int and boot["sourceIPv4"] == IP.get(major)
         and identity["name"] == socket.gethostname() == worker and identity["resourceId"].lower() == boot["loaderId"].lower()
         and identity["vmId"].lower() == boot["loaderVmId"] and deadline - start == timedelta(hours=16)
         and start <= observed <= now() < cutoff - MINIMUM_SCAN,
         "source-before requires the exact original loader and at least 30 minutes before the prelaunch cutoff")
    require_private_file(TOOLS / "qualification.test", 0o700)
    need(sha(TOOLS / "qualification.test") == boot["qualificationSha256"], "source qualification executable differs from the sealed candidate")
    trust_path = TOOLS / "horizondb-p2-neo4j44-trust.py"
    require_private_file(trust_path, 0o600)
    need(sha(trust_path) == boot["sourceTrustSha256"], "source TLS verifier differs from the sealed candidate")
    device, options = subprocess.check_output(
        ["findmnt", "-rn", "-o", "SOURCE,OPTIONS", "--mountpoint", "/mnt/agefreighter-p2"], text=True, timeout=5,
    ).split()
    need(Path(device) == FIXTURE_DISK.resolve(strict=True) and "ro" in options.split(","),
         "source-before requires the original LUN 0 fixture mounted read-only")
    fixture = checked_json(FIXTURE, boot["fixtureReceiptSha256"])
    source_fixture = checked_json(STAGING / "source-fixture.json", boot["sourceFixtureSha256"])
    portable = {}
    for mode, (_, _, raw, _) in DATASETS.items():
        dataset = fixture["datasets"][mode]
        need(dataset["raw"] == raw and SHA.fullmatch(dataset["portableSha256"]), f"{mode}: fixture differs from P2")
        portable[mode] = dataset["portableSha256"]
    prepared = utc(fixture["preparedAtUtc"])
    need(start <= prepared <= observed and source_fixture == {"preparedAtUtc": prepared.isoformat(),
                                                              "portableManifestSha256": portable},
         "fixture does not match the loaded Neo4j source")
    for path in (SOURCE, CA, OUTPUT, LOG):
        need(not os.path.lexists(path), "source-before has already been attempted; do not replay")
    raw_admission = admission(boot)
    pin = runpy.run_path(str(trust_path))["pin"]
    actual = pin(boot["sourceTlsMarker"], str(major), boot["leaseId"], boot["sourceStoreSha256"], CA)
    need(actual == boot["sourceCertificateSha256"], "source TLS pin differs from boot readback")
    publish(SOURCE, raw_admission.decode("ascii"))
    seconds = min(COMMAND_SECONDS - 30, int((cutoff - now()).total_seconds()) - 10)
    need(seconds > 0, "source-before exhausted its prelaunch runway")
    env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "LC_ALL": "C",
           "AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_ADMISSION": str(SOURCE),
           "AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_PHASE": "before", **source_tls_env(CA, actual)}
    with LOG.open("xb") as log:
        subprocess.run([str(TOOLS / "qualification.test"), "-test.v", "-test.run=^TestHorizonDBP2Neo4jSource$",
                        f"-test.timeout={seconds}s"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=seconds + 5, check=True)
    receipt = OUTPUT / "receipt.json"
    require_private_file(receipt, 0o600)
    raw = receipt.read_bytes()
    proof = compact(json.loads(raw), boot, boot_sha, digest(raw))
    need(observed <= utc(proof["startedAtUtc"]) < utc(proof["finishedAtUtc"]) <= now() < cutoff,
         "source-before did not finish in the original prelaunch window")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("booted_sha256")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0 or not SHA.fullmatch(args.booted_sha256):
        parser.error("require root on the original Linux loader and the reviewed boot receipt SHA-256")
    os.umask(0o077)
    try:
        proof = guest(args.booted_sha256)
        line = MARKER + json.dumps(proof, separators=(",", ":"), allow_nan=False)
        need(len(line.encode()) <= 3800, "source-before proof does not fit the ARM instance view")
        print(line, flush=True)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 source before: {type(error).__name__}; inspect private loader evidence\n")


if __name__ == "__main__":
    main()
