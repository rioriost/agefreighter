#!/usr/bin/env python3
"""Stage the pinned fixtures and offline PostgreSQL bundle on an admitted private loader."""

import argparse
import base64
from datetime import timedelta
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
HANDOFF = "detach-horizondb-p2-postgresql-source.py"
COMMIT = "fb7210b3dc961df26949db905943e083f8c5e4d0"
GO_ARCHIVE = "7226736c2339719cda28fbf3a54d71aa63bcefe376e98cef00034268dab24840"
GO_SOURCE = "https://go.dev/dl/go1.27.4.linux-amd64.tar.gz"
REPO = "https://github.com/rioriost/agefreighter.git"
BUILD = "/var/lib/agefreighter-p2-postgresql-build"
TOOLS = "/usr/local/lib/agefreighter-p2-postgresql"
EVIDENCE = "/var/lib/agefreighter-p2"
FIXTURE_SCRIPT = "scripts/bootstrap-horizondb-p2-csv.sh"
FIXTURE_OVERLAY = ("cmd/portablefixture/main.go", *(
    f"internal/rangedigest/{name}.go" for name in ("fixture", "compare", "csv", "gremlin_fixture", "gremlin_documents", "scenario")
))
TEST_SUPPORT = (
    "horizondb_p1_csv_test.go", "horizondb_p1_telemetry_test.go", "horizondb_p2_csv_test.go", "horizondb_p2_fault_test.go",
)
GUEST_TOOLS = (
    "stage-horizondb-p2-postgresql.sh", "horizondb-p2-postgresql-bundle.py",
    "horizondb-p2-postgresql-client.sh", "horizondb-p2-postgresql-trust.py",
)
TEST_OVERLAY = (
    "horizondb_p2_postgres_test.go", "horizondb_p2_postgres_migration_test.go", "horizondb_p2_postgres_fault_test.go",
    *(f"scripts/{name}" for name in GUEST_TOOLS),
)
MINIMUM_AFTER = timedelta(hours=14, minutes=10)
PHASES = {
    "fixtures": ("P2_POSTGRESQL_FIXTURE", 3600, 2700, 22 * 60),
    "overlay": ("P2_POSTGRESQL_SOURCE_OVERLAY", 90, 90, 20 * 60),
    "bundle": ("P2_POSTGRESQL_BUNDLE", 18 * 60, 12 * 60, 0),
}
COUNTS = {"base": 56_000_000, "append": 56_560_000, "upsert": 56_560_000}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    need(sha(raw) == digest, f"{path.name}: differs from review")
    return raw


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def overlay(changes):
    raw = json.dumps({name: text.decode() for name, text in changes.items()}, separators=(",", ":"), sort_keys=True).encode()
    digest = sha(raw)
    encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
    return digest, f"""python3 - <<'PY'
import base64
import gzip
import hashlib
import json
from pathlib import Path

raw = gzip.decompress(base64.b64decode({encoded!r}, validate=True))
if hashlib.sha256(raw).hexdigest() != {digest!r}:
    raise SystemExit('pinned qualification-only overlay changed')
files = json.loads(raw)
if set(files) != set({tuple(changes)!r}):
    raise SystemExit('unexpected qualification overlay paths')
for name, text in files.items():
    path = Path(name)
    if path.is_symlink() or path.parent.resolve() != path.parent.absolute():
        raise SystemExit('unexpected overlay symlink')
    path.write_bytes(text.encode())
PY
"""


def payloads(lane, root):
    policy = lane.approval
    expected = {*FIXTURE_OVERLAY, FIXTURE_SCRIPT, *TEST_SUPPORT, *TEST_OVERLAY}
    need(policy["candidateCommit"] == COMMIT and policy["overlaySha256"].keys() == expected
         and all(is_sha(policy[name]) for name in ("fixtureExecutableSha256", "executableSha256")),
         "Require the pinned build and exact PostgreSQL-only overlay")
    files = {name: pinned(root / name, policy["overlaySha256"][name]) for name in expected}
    _, fixture_overlay = overlay({name: files[name] for name in (*FIXTURE_OVERLAY, FIXTURE_SCRIPT)})
    support_sha, support = overlay({name: files[name] for name in TEST_SUPPORT})
    _, tests = overlay({name: files[name] for name in TEST_OVERLAY})
    scope = f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C P2_POSTGRESQL_WAVE_ID={lane.wave}
[[ "$(id -u)" == 0 && "$(hostname -s)" == {lane.name} ]]
[[ "$(wc -l </proc/swaps)" == 1 ]]
grep -qx 'oom_kill 0' /proc/vmstat
"""
    build_env = f"""export PATH="{BUILD}/go/bin:$PATH" GOTOOLCHAIN=local CGO_ENABLED=0 GOAMD64=v1
export GOPATH={BUILD}/gopath GOCACHE={BUILD}/go-cache
"""
    checkout = f"""cd {BUILD}/candidate
[[ "$(git rev-parse HEAD)" == {COMMIT} ]]
[[ ",$(findmnt -rn -o OPTIONS --mountpoint /mnt/agefreighter-p2)," == *,ro,* ]]
cd production-simulation
"""
    fixtures = scope + f"""test ! -e {EVIDENCE}
test ! -e {TOOLS}
mkdir -m 0700 {BUILD} {TOOLS}
exec 3>&1
exec >{BUILD}/build-fixtures.log 2>&1
trap 'echo "P2 fixture build failed at line $LINENO; inspect the original loader log" >&3' ERR
cd {BUILD}
curl -fsSL --connect-timeout 10 --max-time 150 --retry 2 {GO_SOURCE} -o go.tar.gz
printf '%s\\n' '{GO_ARCHIVE}  go.tar.gz' | sha256sum --check
tar -xzf go.tar.gz
rm -- go.tar.gz
git init -q candidate
timeout --kill-after=10s 3m git -C candidate fetch --quiet --depth=1 {REPO} {COMMIT}
[[ "$(git -C candidate rev-parse FETCH_HEAD)" == {COMMIT} ]]
git -C candidate checkout --quiet --detach {COMMIT}
{build_env}
cd candidate/production-simulation
{fixture_overlay}
cd ..
timeout --kill-after=15s 12m go build -trimpath -buildvcs=false -o {TOOLS}/portablefixture-delta ./production-simulation/cmd/portablefixture
printf '%s  %s\\n' '{policy["fixtureExecutableSha256"]}' '{TOOLS}/portablefixture-delta' | sha256sum --check --status
exec /bin/bash production-simulation/{FIXTURE_SCRIPT} --postgresql-fixtures {policy["fixtureExecutableSha256"]} >&3
"""
    shared = scope + checkout + support + f"printf 'P2_POSTGRESQL_SOURCE_OVERLAY %s\\n' '{support_sha}'\n"
    installers = " ".join(f"production-simulation/scripts/{name}" for name in GUEST_TOOLS)
    bundle = scope + checkout + tests + f"""cd ..
{build_env}
exec 3>&1
exec >{BUILD}/build-qualification.log 2>&1
trap 'echo "P2 qualification build failed at line $LINENO; inspect the original loader log" >&3' ERR
test ! -e {TOOLS}/qualification.test
timeout --kill-after=15s 12m go test -c -trimpath -buildvcs=false -o {TOOLS}/qualification.test ./production-simulation
printf '%s  %s\\n' '{policy["executableSha256"]}' '{TOOLS}/qualification.test' | sha256sum --check --status
install -m 0600 {installers} {TOOLS}/
exec /bin/bash {TOOLS}/stage-horizondb-p2-postgresql.sh >&3
"""
    scripts = {"fixtures": fixtures, "overlay": shared, "bundle": bundle}
    for mode, script in scripts.items():
        need(len(script.encode()) <= 48_000 and "\0" not in script, f"{mode}: payload exceeds the approved Run Command cap")
        status = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, timeout=5)
        need(status.returncode == 0, f"{mode}: invalid guest shell")
    return scripts, support_sha


def source_oracles(fixture):
    rows = [item for item in fixture["digests"] if item["layout"] == "ordinary"]
    expected = {item["mode"]: item for item in rows}
    roots = fixture["fixtureRoots"]
    need(len(rows) == len(COUNTS) and set(expected) == set(roots) == set(COUNTS)
         and all(is_sha(root) for root in roots.values())
         and (fixture["phase"], fixture["seed"], fixture["shards"]) == ("p2", 20260829, 64),
         "Require the independent original P2 fixture oracles")
    result = {}
    for mode, oracle in expected.items():
        # ScenarioManifest binds all contributing roots; the guest reports the standalone input separately.
        scenario = roots["base"] if mode == "base" else sha("\0".join(
            ("scenario-v1", roots["base"], roots["append"], roots["upsert"] if mode == "upsert" else "")
        ).encode())
        need(oracle["recordCount"] == COUNTS[mode] and is_sha(oracle["rootSha256"])
             and oracle["fixtureRootSha256"] == scenario,
             f"{mode}: fixture oracle differs from the original P2 shape")
        result[mode] = {"raw": roots[mode], "canonical": oracle["rootSha256"], "finalRows": COUNTS[mode]}
    return result


def run_stage(lane, scripts, support_sha, expected, save, at, is_uuid, *, observe_only):
    need(lane.start <= lane.worker_checked <= lane.now() < lane.cutoff, "Outside the original loader staging window")
    out = lane.out
    hashes = {mode: sha(script.encode()) for mode, script in scripts.items()}
    if observe_only:
        lane.require_private_stage()
        intent = json.loads((out / "bundle-stage-intent.json").read_bytes())
        need(intent["approvalSha256"] == lane.approval_sha and intent["scriptSha256"] == hashes
             and intent["loaderVmId"] == lane.worker["vmId"], "Observe only the original staging intent")
    else:
        need(not out.exists(), "Loader staging already attempted; reconcile only")
        lane.guard_check(MINIMUM_AFTER + timedelta(minutes=67))
        disk = lane.attached_disk()
        out.mkdir(mode=0o700)
        intent = {"approvalSha256": lane.approval_sha, "scriptSha256": hashes, "loaderVmId": lane.worker["vmId"], "diskUniqueId": disk}
        save(out, "bundle-stage-intent.json", intent)
    need(not (out / "bundle-stage-verified.json").exists(), "Source bundle already verified")
    markers = lane.markers(lane.loader, out, lane.start, lane.deadline, now=lane.now, read_token=lane.read_token, sleep=lane.sleep)
    receipts = {}
    for mode, (prefix, maximum, minimum, after) in PHASES.items():
        receipt = out / (mode + "-stage-receipt.json")
        phase_cutoff = lane.cutoff - timedelta(seconds=after)
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            need(saved["scriptSha256"] == hashes[mode] and saved["commandId"] == lane.loader + "/runCommands/p2-postgres-source-" + mode
                 and lane.start <= at(saved["observedAtUtc"]) < phase_cutoff, f"{mode}: receipt differs from the original staging stage")
            value, observed = saved["value"], at(saved["observedAtUtc"])
        else:
            need(lane.attached_disk() == intent["diskUniqueId"], f"{mode}: source disk identity changed during staging")
            # GET-only reconciliation can read an existing marker but never start a missing phase.
            if not observe_only:
                reserve = MINIMUM_AFTER + timedelta(seconds=minimum + after + 45)
                lane.guard_check(reserve)
            seconds = min(maximum, int((phase_cutoff - lane.now()).total_seconds()) - 30)
            need(seconds >= (1 if observe_only else minimum), f"{mode}: insufficient runway for the original staging stage")
            value, observed, command = markers.marker("p2-postgres-source-" + mode, scripts[mode], prefix, phase_cutoff,
                                                       seconds, period=10, observe_only=observe_only)
            need(observed < phase_cutoff, f"{mode}: original staging cutoff expired")
            save(out, receipt.name, {"value": value, "observedAtUtc": observed.isoformat(),
                                    "scriptSha256": hashes[mode], "commandId": command["id"]})
        receipts[mode] = sha(receipt.read_bytes())
        if mode == "fixtures":
            validate_fixture(json.loads(value), expected, lane, observed, at, is_uuid)
        elif mode == "overlay":
            need(value == support_sha, "Qualification test-support overlay differs from review")
        else:
            tag, filesystem, bundle = value.split()
            need(tag == f"pg{lane.major}" and is_uuid(filesystem) and is_sha(bundle), "Bundle marker differs from the exact lane")
    need(lane.attached_disk() == intent["diskUniqueId"], "Source physical disk changed before handoff")
    return save(out, "bundle-stage-verified.json", {
        "disk": lane.disk, "diskUniqueId": intent["diskUniqueId"], "lease": lane.lease, "loaderVmId": lane.worker["vmId"],
        "filesystemUUID": filesystem, "bundleSha256": bundle, "executableSha256": lane.approval["executableSha256"],
        "observedAtUtc": observed.isoformat(), "stageReceiptsSha256": receipts,
    })


def validate_fixture(record, expected, lane, observed, at, is_uuid):
    need(record["candidateCommit"] == COMMIT and record["portableDeltaExecutableSha256"] == lane.approval["fixtureExecutableSha256"]
         and is_uuid(record["fixtureDiskUUID"]) and is_sha(record["receiptSha256"])
         and lane.worker_checked <= at(record["preparedAtUtc"]) <= observed
         and set(record["datasets"]) == set(expected), "Fixture receipt differs from the original loader and executable")
    for mode, oracle in expected.items():
        got = record["datasets"][mode]
        need(all(got[key] == value for key, value in oracle.items())
             and is_sha(got["oracleSha256"]) and is_sha(got["portableSha256"]), f"{mode}: fixture parity differs from the independent oracle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state-dir", "approval", "overlay-root", "fixture-oracle"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "apply", "reconcile"):
        action.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        need(approval["format"] == "agefreighter-postgresql-p2-loader-staging-v1" and approval["stateDir"] == str(args.state_dir)
             and approval["stagePrivateLoader"] is True, "Require a separately pinned loader staging approval")
        pinned(Path(__file__), approval["executorSha256"])
        pinned(HERE / HANDOFF, approval["handoffExecutorSha256"])
        handoff = runpy.run_path(str(HERE / HANDOFF))
        lane = handoff["LoaderHandoff"](args.state_dir, approval, args.approval_sha256, MINIMUM_AFTER)
        scripts, support_sha = payloads(lane, args.overlay_root)
        expected = source_oracles(json.loads(pinned(args.fixture_oracle, approval["fixtureOracleSha256"])))
        if args.check:
            print("Exact loader staging payloads verified; no Azure requests.")
            return
        result = run_stage(lane, scripts, support_sha, expected, handoff["readback"]["save"], handoff["at"],
                           handoff["preview"]["is_uuid"], observe_only=args.reconcile)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Private loader staging not verified: {err}\n")
    print(f"Private loader's offline source bundle verified: sha256={result}. The disk is still attached.")


if __name__ == "__main__":
    main()
