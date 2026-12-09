#!/usr/bin/env python3
"""Prepare and reconcile Neo4j 4.4 terminal clean evidence with ARM GETs only."""

import argparse
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
clean = runpy.run_path(str(HERE / "review-horizondb-p2-neo4j44-clean.py"))
source = clean["source"]
Handoff, prep, at, require, pinned, sha = (source[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
GUEST = "horizondb-p2-neo4j44-clean-evidence.py"
COMMAND = "p2-neo4j44-clean-evidence"
REVIEW = "agefreighter-horizondb-p2-neo4j44-clean-evidence-review-v1"
VERIFIED = "agefreighter-horizondb-p2-neo4j44-clean-verified-v1"
START_WINDOW = timedelta(minutes=5)


def load_inputs(check, state, start_sha, launcher, guest):
    major = check.major
    review = json.loads(pinned(state / f"clean-start-pg{major}-review.json", start_sha))
    parity, writer = (json.loads(pinned(state / f"{name}-pg{major}-verified.json", review[key]))
                      for name, key in (("source-before", "sourceParityReadbackSha256"), ("writer-sql", "writerSqlReadbackSha256")))
    _, boot = source["input_bytes"](check, state, parity["bootedSha256"])
    body, admission, digest = clean["clean_body"](check, boot, parity, writer, launcher)
    original = clean["record"](check, clean["CLEAN_REVIEW"], clean["CLEAN_COMMAND"], body)
    reviewed = at(review["observedAtUtc"])
    cutoff = check.deadline - prep["CLEAN_RUNWAY"]
    guard_at = at(review["latestScheduledRetain"]["checkedAtUtc"])
    require(all(review[key] == value for key, value in original.items() if key != "observedAtUtc")
            and review["migrationVerified"] is False
            and review["migrationAdmission"] == admission and review["migrationAdmissionSha256"] == digest
            and at(review["startBeforeUtc"]) == cutoff
            and check.observed_enrollment <= guard_at <= reviewed < cutoff,
            "expected the exact reviewed start, original clean admissions and paired guard")
    start, begun, _, evidence_end = source["terminal_command"](
        check, clean["CLEAN_COMMAND"], body, reviewed, min(cutoff, guard_at + START_WINDOW),
        cutoff + timedelta(seconds=clean["START_SECONDS"]), launcher["STARTED_MARKER"],
        observe_by=check.deadline - launcher["RETIREMENT"], allow_same_second=True,
    )
    marker = json.loads(start)
    claim = marker["claim"]
    invocation, boot_id = claim["invocationId"], marker["bootId"]
    claim_raw = (json.dumps(claim, separators=(",", ":"), allow_nan=False) + "\n").encode()
    require(set(marker) == {"claim", "claimSha256", "bootId"}
            and set(claim) == {"invocationId", "claimedAtUtc", "sourceAdmissionSha256", "migrationAdmissionSha256"}
            and re.fullmatch(r"[a-f0-9]{32}", invocation) and guest["UUID"].fullmatch(boot_id)
            and marker["claimSha256"] == sha(claim_raw)
            and (claim["sourceAdmissionSha256"], claim["migrationAdmissionSha256"]) == (parity["sourceAdmissionSha256"], digest)
            and begun <= at(claim["claimedAtUtc"]) <= min(evidence_end, cutoff),
            "clean start did not persist the original service invocation and admission")
    return {**claim, "format": guest["REQUEST_FORMAT"], "sourceBeforeSha256": parity["sourceBeforeSha256"],
            "claimSha256": marker["claimSha256"], "bootId": boot_id}, parity, boot


def evidence_body(check, request, seconds, launcher, guest):
    raw = prep["json_bytes"](request)
    tools = clean["TOOLS"]
    helper, executable = source["HELPER"], clean["LAUNCHER"]
    checks = {tools / GUEST: check.plan["cleanEvidenceToolSha256"][GUEST],
              **{tools / name: check.plan["sourceBeforeToolSha256"][name] for name in (helper, executable)},
              launcher["SOURCE"]: request["sourceAdmissionSha256"], launcher["WRITER"]: request["migrationAdmissionSha256"],
              launcher["RUN"]: request["claimSha256"]}
    return source["guest_command"](check, checks, guest["REQUEST"], raw, tools / GUEST, [sha(raw)], seconds)


def prepare(check, request, start_sha, launcher, guest):
    cutoff = check.deadline - launcher["RETIREMENT"]
    reviewed = check.now()
    seconds = int((cutoff - reviewed).total_seconds()) - 30
    require(120 < seconds <= 16 * 3600, "terminal observation cannot fit before the retirement reserve")
    body = evidence_body(check, request, seconds, launcher, guest)
    source["new_command"](check, COMMAND, body)
    return {**clean["record"](check, REVIEW, COMMAND, body), "reviewedAtUtc": reviewed.isoformat(),
            "cleanStartReviewSha256": start_sha, "request": request, "cutoffUtc": cutoff.isoformat()}


def review_binding(check, request, start_sha, review, launcher, guest):
    cutoff = check.deadline - launcher["RETIREMENT"]
    reviewed = at(review["reviewedAtUtc"])
    seconds = int((cutoff - reviewed).total_seconds()) - 30
    body = evidence_body(check, request, seconds, launcher, guest)
    expected = clean["record"](check, REVIEW, COMMAND, body)
    require(120 < seconds <= 16 * 3600 and review["request"] == request and review["cleanStartReviewSha256"] == start_sha
            and at(review["cutoffUtc"]) == cutoff
            and at(request["claimedAtUtc"]) <= reviewed <= at(review["observedAtUtc"]) < check.now()
            and all(review[key] == value for key, value in expected.items() if key != "observedAtUtc"),
            "terminal observer does not match the reviewed command and original launch")
    return body, cutoff, min(reviewed + START_WINDOW, cutoff - timedelta(minutes=2))


def verify(check, request, parity, boot, start_sha, review, review_sha, launcher, guest):
    body, cutoff, launch_by = review_binding(check, request, start_sha, review, launcher, guest)
    value, _, _, evidence_end = source["terminal_command"](
        check, COMMAND, body, at(review["observedAtUtc"]), launch_by, cutoff, guest["MARKER"],
        allow_same_second=True,
    )
    report = json.loads(value)
    receipts = guest["reconcile"](report, request, parity["datasets"], check.major, cutoff - launcher["EVIDENCE"], evidence_end)
    require(check.loader_proof(False)["loaderVmId"] == boot["loaderVmId"]
            and check.compute(check.vm)["properties"]["vmId"].lower() == boot["sourceVmId"]
            and check.disk_id(check.vm) == boot["dataDiskUniqueId"],
            "loader, frozen source or original physical disk changed during final readback")
    return {**check.receipt("clean-verified"), **receipts, "format": VERIFIED, "migrationVerified": True,
            "commandId": review["commandId"], "commandReviewSha256": review_sha, "cleanStartReviewSha256": start_sha,
            "migrationAdmissionSha256": request["migrationAdmissionSha256"], "sourceBeforeSha256": request["sourceBeforeSha256"],
            "invocationId": request["invocationId"], "loaderVmId": boot["loaderVmId"], "sourceVmId": boot["sourceVmId"],
            "summary": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--clean-start-review-sha256", required=True)
    parser.add_argument("--evidence-review-sha256", help="verify the original terminal command instead of preparing its review")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "terminal evidence requires the original private state directory")
        base = f"clean-evidence-pg{args.major}"
        review_path = state / f"{base}-review.json"
        verified = args.evidence_review_sha256
        output = state / f"{base}-verified.json" if verified else review_path
        require(not os.path.lexists(output), "preserve the existing terminal review or verification; do not replay")
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major, terminal=True)
        for name in prep["CLEAN_EVIDENCE_TOOLS"]:
            pinned(HERE / name, check.plan["cleanEvidenceToolSha256"][name])
        pinned(HERE / prep["CLEAN_REVIEW_TOOL"], check.plan["cleanReviewToolSha256"])
        for name in prep["SOURCE_BEFORE_TOOLS"]:
            pinned(HERE / name, check.plan["sourceBeforeToolSha256"][name])
        launcher = runpy.run_path(str(HERE / clean["LAUNCHER"]))
        require(launcher["RETIREMENT"] == source["handoff"]["RETIREMENT_RESERVE"],
                "terminal verifier and clean launcher must reserve identical retirement runway")
        guest = runpy.run_path(str(HERE / GUEST))
        original = args.clean_start_review_sha256
        request, parity, boot = load_inputs(check, state, original, launcher, guest)
        if verified:
            review = json.loads(pinned(review_path, verified))
            receipt = verify(check, request, parity, boot, original, review, verified, launcher, guest)
        else:
            receipt = prepare(check, request, original, launcher, guest)
        data = prep["json_bytes"](receipt)
        prep["write_new"](output, data)
        print(sha(data))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 terminal clean verification: {error}\n")


if __name__ == "__main__":
    main()
