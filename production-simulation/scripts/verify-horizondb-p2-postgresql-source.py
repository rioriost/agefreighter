#!/usr/bin/env python3
"""Verify read-only mutual-TLS PostgreSQL source parity for one admitted P2 lane."""

import argparse
from datetime import timedelta
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
APPLY = "apply-horizondb-p2-postgresql-source.py"
CLIENT = "horizondb-p2-postgresql-client.sh"
TOOLS = "/usr/local/lib/agefreighter-p2-postgresql"
EVIDENCE = "/var/lib/agefreighter-p2"
MARKER = "P2_POSTGRESQL_SOURCE_VERIFIED"
DATASETS = {"base": (56_000_000, 561), "append": (560_000, 18), "upsert": (560_000, 18)}
CLEAN_AND_WRITER = timedelta(hours=12, minutes=56)
MIN_SCAN = timedelta(minutes=45)


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def oracles(fixture, standalone):
    rows = [item for item in fixture["digests"] if item["layout"] == "ordinary" and item["mode"] == "base"]
    base, = rows
    expected = {"base": base, **standalone}
    need(set(standalone) == {"append", "upsert"} and set(fixture["fixtureRoots"]) == set(DATASETS),
         "Require the independent base and standalone delta oracles")
    result = {}
    for mode, (count, ranges) in DATASETS.items():
        item = expected[mode]
        leaves = item["leaves"] if mode == "base" else len(item["leaves"])
        root, raw = item["rootSha256"], item["fixtureRootSha256"]
        need(item["recordCount"] == count and leaves == ranges and valid_sha(root) and valid_sha(raw)
             and raw == fixture["fixtureRoots"][mode], f"{mode}: wrong independent P2 source oracle")
        result[mode] = {"status": "pass", "expectedRows": count, "actualRows": count, "leaves": ranges,
                        "expectedRootSha256": root, "actualRootSha256": root, "fixtureRootSha256": raw}
    return result


def reconcile(proof, expected, bundle, certificate, admission, dsn):
    header = {"bundleSha256": bundle, "certificateSha256": certificate, "admissionSha256": admission, "readerDsnSha256": dsn}
    need(set(proof) == {*header, "receiptSha256", "datasets"} and all(proof[key] == v for key, v in header.items())
         and valid_sha(proof["receiptSha256"]) and set(proof["datasets"]) == set(expected),
         "Source parity does not bind the exact mTLS lane and original receipt")
    for mode, oracle in expected.items():
        comparison = proof["datasets"][mode]
        need(set(comparison) == {*oracle, "comparisonSha256"} and valid_sha(comparison["comparisonSha256"])
             and all(comparison[key] == value for key, value in oracle.items()),
             f"{mode}: live COPY differs from the independent source oracle")


def admission_text(major, wave, deadline, guard, bundle):
    admit = {"postgresqlMajor": major, "waveId": wave, "deadlineUtc": deadline.isoformat(),
             "guardConfigSha256": guard, "bundleSha256": bundle}
    return json.dumps(admit, separators=(",", ":"), allow_nan=False)


def reader_dsn(ip):
    return (f"postgresql://p2_reader@{ip}:5432/source?sslmode=verify-full"
            "&sslrootcert=/etc/agefreighter-p2-postgresql-client/source.crt"
            "&sslcert=/etc/agefreighter-p2-postgresql-client/client.crt"
            "&sslkey=/run/agefreighter-p2-postgresql-client/client.key&connect_timeout=10")


def guest(source, admission, fingerprint, client_hash, test_seconds):
    bundle = source.handoff["bundleSha256"]
    pin = f"P2_POSTGRESQL_SOURCE_READY pg{source.major} {bundle} {fingerprint}"
    boot_marker = EVIDENCE + "/postgresql-staging/source-boot-marker.txt"
    admission_path = EVIDENCE + "/postgresql-source-admission.json"
    return f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C P2_POSTGRESQL_WAVE_ID={shlex.quote(source.wave)}
[[ "$(id -u)" == 0 && "$(hostname -s)" == {shlex.quote(source.name)} ]]
[[ ",$(findmnt -rn -o OPTIONS --mountpoint /mnt/agefreighter-p2)," == *,ro,* ]]
test ! -e {EVIDENCE}/postgresql-source-before
printf '%s  %s\\n' '{source.handoff["executableSha256"]}' '{TOOLS}/qualification.test' \\
    '{client_hash}' '{TOOLS}/{CLIENT}' '{source.approval["trustToolSha256"]}' '{TOOLS}/{source.trust["__file__"].rsplit("/", 1)[1]}' |
    sha256sum --check --status
set -o noclobber
printf '%s\\n' {shlex.quote(pin)} >{boot_marker}
printf '%s\\n' {shlex.quote(admission)} >{admission_path}
/bin/bash {TOOLS}/{CLIENT} pin {bundle} {boot_marker} >{EVIDENCE}/postgresql-client-pin.log 2>&1
export AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_ADMISSION={admission_path}
export AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_PHASE=before
{TOOLS}/qualification.test -test.run='^TestHorizonDBP2PostgreSQLSource$' -test.v -test.timeout={test_seconds}s \\
    >{EVIDENCE}/postgresql-source-before.log 2>&1
grep -q '^--- PASS: TestHorizonDBP2PostgreSQLSource ' {EVIDENCE}/postgresql-source-before.log
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path({EVIDENCE!r})
out = root / 'postgresql-source-before'
raw = (out / 'receipt.json').read_bytes()
receipt = json.loads(raw)
proof = {{key: receipt[key] for key in ('bundleSha256', 'certificateSha256', 'readerDsnSha256')}}
proof['admissionSha256'] = hashlib.sha256((root / 'postgresql-source-admission.json').read_bytes()).hexdigest()
proof['receiptSha256'] = hashlib.sha256(raw).hexdigest()
proof['datasets'] = {{}}
for mode in ('base', 'append', 'upsert'):
    raw = (out / (mode + '-comparison.json')).read_bytes()
    comparison = json.loads(raw)
    manifest = receipt['datasets'][mode]
    if not (
        comparison['actualRootSha256'] == manifest['rootSha256']
        and comparison['fixtureRootSha256'] == manifest['fixtureRootSha256']
        and comparison['leaves'] == len(manifest['leaves'])
        and comparison['actualRows'] == manifest['recordCount']
    ):
        raise SystemExit('comparison does not match the original COPY manifest')
    proof['datasets'][mode] = dict(comparison, comparisonSha256=hashlib.sha256(raw).hexdigest())
line = {MARKER!r} + ' ' + json.dumps(proof, separators=(',', ':'))
if len(line.encode()) > 3800:
    raise SystemExit('source proof would not fit in the ARM instance view')
print(line, flush=True)
PY
"""


def collect(source, boot_sha, client_hash, expected, *, markers_factory, save, pinned, sha, at):
    out = source.out
    need(valid_sha(client_hash) and valid_sha(source.handoff["executableSha256"]), "Require pinned guest executables")
    need(not (out / "source-parity-verified.json").exists(), "Source parity already recorded")
    boot = json.loads(pinned(out / "source-boot-ready.json", boot_sha))
    bundle, certificate = boot["bundleSha256"], boot["certificateSha256"]
    need(boot["sourceVm"] == source.vm and boot["leaseId"] == source.lease and boot["sourceParityVerified"] is False
         and bundle == source.handoff["bundleSha256"] and valid_sha(bundle) and valid_sha(certificate)
         and source.start <= at(boot["observedAtUtc"]) <= source.now(), "Source boot proof differs from this lease")
    log = pinned(out / "source-boot.log", boot["bootLogSha256"]).decode()
    need(source.trust["fingerprint"](log, str(source.major), bundle) == certificate,
         "Source boot log does not bind the admitted certificate")
    cutoff = source.deadline - CLEAN_AND_WRITER
    launch_by = cutoff - MIN_SCAN
    binding = SimpleNamespace(loader=source.loader, lease_id=source.lease, guard_sha=source.gate.digest,
                              start=source.start, deadline=source.deadline)
    need(source.start <= source.now() < launch_by, "Insufficient time for COPY parity and the clean admission")
    need(source.verify_vm(launch_by) == boot["vmId"], "Source VM identity changed since boot")
    scheduled = source.gate(binding, CLEAN_AND_WRITER + MIN_SCAN)
    need(source.now() < launch_by, "Insufficient time for COPY parity after the scheduled guard check")
    admission = admission_text(source.major, source.wave, source.deadline, source.gate.digest, bundle)
    admission_sha = sha((admission + "\n").encode())
    seconds = min(90 * 60, int((cutoff - source.now()).total_seconds()) - 90)
    markers = markers_factory(source.loader, out, source.start, source.deadline, now=source.now)
    line, observed, record = markers.marker("p2-postgres-source-parity", guest(source, admission, certificate, client_hash, seconds),
                                            MARKER, cutoff, seconds + 60, period=10)
    proof = json.loads(line)
    reconcile(proof, expected, bundle, certificate, admission_sha, sha(reader_dsn(source.ip).encode()))
    need(source.verify_vm(cutoff) == boot["vmId"], "Source VM identity changed during COPY parity")
    return save(out, "source-parity-verified.json", {
        **proof, "sourceParityVerified": True, "sourceBootSha256": boot_sha, "sourceVm": source.vm,
        "vmId": boot["vmId"], "loader": source.loader, "loaderVmId": source.worker["vmId"],
        "leaseId": source.lease, "commandId": record["id"], "observedAtUtc": observed.isoformat(),
        "scheduledGuard": scheduled,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval", "source-approval", "fixture-oracle", "standalone-oracle"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        raw = args.approval.read_bytes()
        need(hashlib.sha256(raw).hexdigest() == args.approval_sha256, "Source parity approval changed")
        approval = json.loads(raw)
        need(approval["format"] == "agefreighter-postgresql-p2-source-parity-v1"
             and approval["verifyReadOnlySource"] is True and approval["stateDir"] == str(args.state_dir),
             "Require a separate pinned source parity approval")
        need(hashlib.sha256((HERE / APPLY).read_bytes()).hexdigest() == approval["sourceExecutorSha256"],
             "Source executor changed")
        executor = runpy.run_path(str(HERE / APPLY))
        pinned = executor["pinned"]
        pinned(Path(__file__), approval["executorSha256"])
        source = executor["Source"](args.state_dir, args.source_approval, approval["sourceApprovalSha256"])
        need(approval["major"] == source.major and approval["waveId"] == source.wave
             and approval["executableSha256"] == source.handoff["executableSha256"]
             and valid_sha(approval["clientToolSha256"]), "Source parity approval differs from the exact booted lane")
        expected = oracles(*(json.loads(pinned(path, approval[digest])) for path, digest in (
            (args.fixture_oracle, "fixtureOracleSha256"), (args.standalone_oracle, "standaloneOracleSha256"))))
        digest = collect(source, approval["sourceBootSha256"], approval["clientToolSha256"], expected,
                         markers_factory=executor["automation"]["_transport"]["RecoveryMarkers"],
                         save=executor["readback"]["save"], pinned=pinned, sha=executor["sha"], at=executor["at"])
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Source COPY parity not verified: {err}\n")
    print(f"Source mutual-TLS COPY parity verified: sha256={digest}. Writer authorization is separate.")


if __name__ == "__main__":
    main()
