#!/usr/bin/env python3
"""Run one explicitly approved recovery on an already provisioned PostgreSQL P2 lane."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ARTIFACTS = {
    "horizondb-p2-postgresql-dispatch-gate.py",
    "horizondb-p2-postgresql-clean-evidence.py",
    "horizondb-p2-postgresql-guard-readback.py",
    "horizondb-p2-postgresql-marker-transport.py",
    "horizondb-p2-postgresql-restart-evidence.py",
    "horizondb-scale-guard.py",
    "run-horizondb-p2-postgresql-operator.py",
    "run-horizondb-p2-postgresql-recovery.py",
    "qualification.test",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path.name}: differs from the independently pinned SHA-256")
    return raw


def prepare(approval_path, approval_sha, enrollment_path, admission_path, oracle_path, state, major, *,
            allow_clean_only=False, here=HERE):
    approval = json.loads(read_pinned(approval_path, approval_sha))
    if approval["format"] != "agefreighter-postgresql-p2-recovery-v1" or (
        approval["region"] != "japaneast" or approval["stateDir"] != str(state)
    ) or not (
        approval["restartFaults"] is True or (allow_clean_only and approval["restartFaults"] is False)
    ):
        raise ValueError("require independently approved successor PostgreSQL scope for the selected operation")
    pins = approval["artifactsSha256"]
    if set(pins) != ARTIFACTS or any(sha(here / name) != expected for name, expected in pins.items()):
        raise ValueError("operator or guest artifact differs from the approved recovery candidate")
    enrollment = read_pinned(enrollment_path, approval["enrollmentSha256"])
    scopes = [entry for entry in approval["lanes"] if entry["postgresqlMajor"] == major]
    if len(scopes) != 1:
        raise ValueError("approval does not select exactly one lane for the requested PostgreSQL major")
    selected, = scopes
    admission = read_pinned(admission_path, selected["admissionSha256"])
    oracle = read_pinned(oracle_path, approval["oracleSha256"])
    gate = runpy.run_path(str(here / "horizondb-p2-postgresql-dispatch-gate.py"))
    clean = runpy.run_path(str(here / "horizondb-p2-postgresql-clean-evidence.py"))
    guard = runpy.run_path(str(here / "horizondb-p2-postgresql-guard-readback.py"))["GuardReadback"](
        enrollment, approval["enrollmentSha256"], approval["projectedMtdUSD"]
    )
    lane = gate["ApprovedLane"](
        selected["loaderId"], selected["restartResourceId"], selected["leaseId"],
        gate["_timestamp"](approval["leaseStartUtc"]), gate["_timestamp"](approval["leaseDeadlineUtc"]),
        approval["guardConfigSha256"], pins["qualification.test"], selected["admissionSha256"],
        pins[gate["COLLECTOR"]], pins[gate["LAUNCHER"]],
    )
    scope = gate["_scope"](lane, state)
    if (scope["wave"], scope["subscription"], int(scope["major"])) != (approval["waveId"], approval["subscriptionId"], major):
        raise ValueError("the exact VM differs from the approved wave, subscription, or PostgreSQL major")
    guard.verify_lane(lane)
    gate["_admission"](lane, admission, scope)
    clean["_read_oracles"](oracle, approval["oracleSha256"])
    return lane, guard, admission, oracle, approval["oracleSha256"], clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify local scope and artifact pins; no Azure requests")
    mode.add_argument("--run", action="store_true", help="execute the exact admitted lane; never provisions or retires resources")
    mode.add_argument("--observe-clean", action="store_true", help="GET only: reconcile the original clean observer, never dispatch")
    mode.add_argument("--collect-clean", action="store_true", help="collect the original clean proof without dispatching recovery")
    parser.add_argument("--wait-clean", action="store_true", help="start or observe one bounded command that waits for the clean suite")
    parser.add_argument("--clean-proof-sha256", help="--run: consume the exact previously reconciled clean receipt")
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--enrollment", required=True, type=Path)
    parser.add_argument("--admission", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--major", required=True, type=int, choices=(17, 18))
    args = parser.parse_args()
    if args.check and args.wait_clean:
        parser.error("--wait-clean requires --run, --collect-clean or --observe-clean")
    if args.clean_proof_sha256 and (not args.run or args.wait_clean):
        parser.error("--clean-proof-sha256 requires --run without --wait-clean")
    os.umask(0o077)
    try:
        lane, guard, admission, oracle, oracle_sha, clean = prepare(
            args.approval, args.approval_sha256, args.enrollment, args.admission, args.oracle, args.state_dir, args.major,
            allow_clean_only=args.check or args.observe_clean or args.collect_clean,
        )
        if args.check:
            print(f"{guard.wave} PG{args.major}: approval and local pins verified; no Azure requests")
            return
        if args.observe_clean or args.collect_clean:
            if args.collect_clean:
                guard(lane, clean["_gate"]["_MINIMUM"])
            clean["collect_clean"](lane, admission, args.state_dir, oracle, oracle_sha,
                                   wait=args.wait_clean, observe=args.observe_clean)
            path = args.state_dir / f"pg{args.major}-recovery-verified-clean.json"
            print(f"{guard.wave} PG{args.major}: terminal clean verified sha256={sha(path)}; no restart dispatched")
            return
        terminal = clean["recover_approved_lane"](lane, admission, args.state_dir, oracle, oracle_sha, guard,
                                                  wait=args.wait_clean, receipt_sha=args.clean_proof_sha256)
        print(f"{guard.wave} PG{args.major}: recovered job {terminal['suite']['jobId']} verified; retirement pending")
    except (OSError, ValueError, KeyError) as err:
        parser.exit(1, f"PostgreSQL recovery not qualified: {err}\n")


if __name__ == "__main__":
    main()
