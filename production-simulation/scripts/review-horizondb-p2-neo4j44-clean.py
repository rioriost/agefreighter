#!/usr/bin/env python3
"""Review private writer and clean-launch commands, or verify terminal writer readiness using GETs."""

import argparse
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
source = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-before.py"))
writer = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-writer-link.py"))
Handoff, prep, at, require, pinned, sha = (source[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
WRITER_GUEST = "horizondb-p2-neo4j44-writer-guest.py"
LAUNCHER = "run-horizondb-p2-neo4j-clean.py"
TOOLS = Path("/usr/local/lib/agefreighter-p2-neo4j")
ROOT = Path("/var/lib/agefreighter-p2")
WRITER_COMMAND = "p2-neo4j44-writer-sql"
CLEAN_COMMAND = "p2-neo4j44-clean-start"
WRITER_REVIEW = "agefreighter-horizondb-p2-neo4j44-writer-sql-review-v1"
WRITER_VERIFIED = "agefreighter-horizondb-p2-neo4j44-writer-sql-verified-v1"
CLEAN_REVIEW = "agefreighter-horizondb-p2-neo4j44-clean-start-review-v1"
WRITER_SECONDS, START_SECONDS = 75, 45


def original_control(check, state, setup_sha):
    _, link, original = prep["writer_setup_receipt"](state, check, "admin", setup_sha, check.now())
    read = writer["handoff_reader"](check)
    proof = writer["writer_link"](check.retained, check.lane, check.scope, read)
    actual = writer["writer_state"](check.lane, check.scope, read, "admin")
    require(all(link[key] == value for key, value in proof.items()) and actual == original
            and actual["loaderVmId"].lower() == check.loader_proof(False)["loaderVmId"],
            "configured writer or endpoint does not belong to the original private loader")
    identity = {key: actual[key] for key in ("loaderId", "loaderVmId", "identityClientId", "identityPrincipalId", "tenantId")}
    return {**proof, **identity, "format": writer["READY"], "sqlReady": False, "waveId": prep["WAVE"],
            "preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha,
            "writerSetupSha256": setup_sha,
            "startedAtUtc": check.lane["startedAtUtc"], "deadlineUtc": check.lane["deadlineUtc"],
            "probeSha256": check.plan["writerProbeSha256"], "observedAtUtc": check.now().isoformat()}


def writer_body(check, control, guest):
    raw = prep["json_bytes"](control)
    control_sha = sha(raw)
    tool = TOOLS / WRITER_GUEST
    files = {tool: check.plan["writerGuestSha256"],
             TOOLS / source["HELPER"]: check.plan["sourceBeforeToolSha256"][source["HELPER"]],
             guest["PROBE"]: control["probeSha256"]}
    body = source["guest_command"](check, files, guest["CONTROL"], raw, tool, [control_sha], WRITER_SECONDS)
    return body, control_sha


def record(check, format_, name, body):
    return {**check.receipt(name), "format": format_, "deploymentAuthorized": False,
            "commandId": check.loader + "/runCommands/" + name, "body": body,
            "scriptSha256": sha(body["properties"]["source"]["script"].encode())}


def review_writer(check, control, guest):
    cutoff = check.deadline - guest["MINIMUM"]
    require(check.now() + timedelta(seconds=WRITER_SECONDS) < cutoff, "insufficient time to check the private writer")
    body, control_sha = writer_body(check, control, guest)
    source["new_command"](check, WRITER_COMMAND, body)
    result = record(check, WRITER_REVIEW, WRITER_COMMAND, body)
    require(at(result["observedAtUtc"]) + timedelta(seconds=WRITER_SECONDS) < cutoff, "private writer review exhausted its runway")
    return {**result, "control": control, "writerControlSha256": control_sha, "cutoffUtc": cutoff.isoformat()}


def writer_binding(check, control_now, guest, review):
    control = review["control"]
    original_at, reviewed = at(control["observedAtUtc"]), at(review["observedAtUtc"])
    cutoff = check.deadline - guest["MINIMUM"]
    body, control_sha = writer_body(check, control, guest)
    expected = record(check, WRITER_REVIEW, WRITER_COMMAND, body)
    require(all(review[key] == value for key, value in expected.items() if key != "observedAtUtc")
            and control.keys() == control_now.keys()
            and all(value == control_now[key] for key, value in control.items() if key != "observedAtUtc")
            and review["writerControlSha256"] == control_sha and at(review["cutoffUtc"]) == cutoff
            and check.observed_enrollment <= original_at <= reviewed < cutoff,
            "private writer control, loader identity, or reviewed command changed")
    return body, control_sha, reviewed, cutoff, original_at


def verify_writer(check, control_now, guest, review, review_sha):
    body, control_sha, reviewed, cutoff, original_at = writer_binding(check, control_now, guest, review)
    control = review["control"]
    marker, started, ended, evidence_end = source["terminal_command"](
        check, WRITER_COMMAND, body, reviewed, min(cutoff, original_at + timedelta(minutes=5)),
        check.deadline - prep["CLEAN_RUNWAY"], guest["READY_MARKER"],
    )
    digest, _, text = marker.partition(" ")
    require(sha((text + "\n").encode()) == digest, "terminal writer SQL receipt bytes do not match their SHA-256")
    sql = json.loads(text)
    sql_fields = {*guest["IDENTITY"], "host", "version", "age", "tlsVersion", "tokenExpiresAtUtc", "writerTlsVerified", "writerPrivateIPv4"}
    require(set(sql) == sql_fields | {"leaseId", "loaderVmId", "writerControlSha256", "writerReadyAtUtc"}
            and sql["leaseId"] == check.lease and sql["loaderVmId"] == control["loaderVmId"]
            and sql["writerControlSha256"] == control_sha and started <= at(sql["writerReadyAtUtc"]) < cutoff
            and at(sql["writerReadyAtUtc"]) <= evidence_end,
            "private writer SQL receipt does not identify this invocation, loader, or window")
    guest["check_sql"](guest["MARKER"] + json.dumps({key: sql[key] for key in sql_fields}), control, check.deadline)
    require(check.loader_proof(False)["loaderVmId"] == control["loaderVmId"].lower(), "loader changed during private writer readback")
    return {**check.receipt("writer-sql"), "format": WRITER_VERIFIED, "sqlReady": True,
            "commandId": review["commandId"], "commandReviewSha256": review_sha, "control": control,
            "writerSqlSha256": digest, "sql": sql, "commandStartedAtUtc": started.isoformat(), "commandEndedAtUtc": ended.isoformat()}


def match_observation(check, saved, live):
    require(saved.keys() == live.keys() and all(value == live[key] for key, value in saved.items() if key != "observedAtUtc")
            and check.observed_enrollment <= at(saved["observedAtUtc"]) <= at(live["observedAtUtc"]),
            "saved evidence differs from the original terminal readback")


def clean_body(check, boot, parity, writer_ready, launcher):
    sql, control = writer_ready["sql"], writer_ready["control"]
    require(boot["loaderVmId"] == parity["loaderVmId"] == sql["loaderVmId"].lower()
            and boot["startedAtUtc"] == control["startedAtUtc"] and boot["deadlineUtc"] == control["deadlineUtc"]
            and boot["leaseId"] == sql["leaseId"] == check.lease and writer_ready["sqlReady"] is True
            and parity["sourceParityVerified"] is True, "source and writer proofs are not from the same original lane")
    oracles = check.plan["targetOracleSha256"]
    require(set(oracles) == set(prep["TARGET_ORACLES"]), "require three sealed final-graph target oracles")
    admission = {
        "subscriptionId": check.subscription, "identityClientId": sql["identityClientId"], "writerHost": sql["host"],
        "writerReadyAtUtc": sql["writerReadyAtUtc"], "sourceAdmissionSha256": parity["sourceAdmissionSha256"],
        "sourceBeforeSha256": parity["sourceBeforeSha256"], "targetOracleSha256": oracles,
        "cleanProfile": launcher["SHORT_CLEAN_PROFILE"], "writerPrivateIPv4": sql["writerPrivateIPv4"],
        "writerSqlSha256": writer_ready["writerSqlSha256"], "loaderVmId": boot["loaderVmId"],
    }
    raw = prep["json_bytes"](admission)
    admission_sha = sha(raw)
    tool = TOOLS / LAUNCHER
    pins = check.plan["sourceBeforeToolSha256"]
    files = {tool: pins[LAUNCHER], TOOLS / source["HELPER"]: pins[source["HELPER"]],
             launcher["BINARY"]: boot["qualificationSha256"], launcher["SOURCE"]: parity["sourceAdmissionSha256"],
             launcher["BEFORE"]: parity["sourceBeforeSha256"], launcher["PRIVATE_SQL"]: writer_ready["writerSqlSha256"],
             **{ROOT / "neo4j-staging" / f"{mode}-target-oracle.json": digest for mode, digest in oracles.items()}}
    body = source["guest_command"](check, files, launcher["WRITER"], raw, tool,
                                   ["start", admission["sourceAdmissionSha256"], admission_sha], START_SECONDS)
    return body, admission, admission_sha


def scheduled_retain(check, state, cutoff):
    automation = writer["automation"]
    guard = automation["GuardReadback"](
        pinned(state / "live-enrollment.json", check.enrollment_sha), check.enrollment_sha,
        check.plan["approvedProjectedMtdUSD"], source="neo4j44", now=check.now,
        read_token=lambda subscription, _seconds: (
            (check.token, check.token_expires) if subscription == check.subscription else ("", check.now())
        ),
    )
    lane = SimpleNamespace(loader=check.loader, lease_id=check.lease, guard_sha=guard.digest,
                           start=check.started, deadline=check.deadline)
    return guard(lane, check.deadline - cutoff, max_wait=automation["NEO4J_COMMAND_READBACK_WINDOW"])


def saved_sql(check, state, digest):
    return json.loads(pinned(state / f"writer-sql-pg{check.major}-verified.json", digest))


def review_clean(check, state, control, guest, writer_sha, source_sha, *, guard_readback=scheduled_retain):
    proof = json.loads(pinned(state / f"source-before-pg{check.major}-verified.json", source_sha))
    ready = saved_sql(check, state, writer_sha)
    raw, boot = source["input_bytes"](check, state, proof["bootedSha256"])
    source_guest = runpy.run_path(str(HERE / source["GUEST"]))
    source_body = source["command_body"](check, raw, proof["bootedSha256"], source_guest)
    source_review = json.loads(pinned(state / f"source-before-pg{check.major}-review.json", proof["commandReviewSha256"]))
    match_observation(check, proof, source["verify"](
        check, boot, proof["bootedSha256"], source_body, source_guest, source_review, proof["commandReviewSha256"],
    ))
    writer_review = json.loads(pinned(state / f"writer-sql-pg{check.major}-review.json", ready["commandReviewSha256"]))
    match_observation(check, ready, verify_writer(check, control, guest, writer_review, ready["commandReviewSha256"]))

    pinned(HERE / LAUNCHER, check.plan["sourceBeforeToolSha256"][LAUNCHER])
    launcher = runpy.run_path(str(HERE / LAUNCHER))
    require(launcher["SHORT_CLEAN_WAVE"] == prep["WAVE"]
            and launcher["SHORT_SUITE_WINDOW"] + timedelta(seconds=30) == prep["CLEAN_RUNWAY"],
            "operator and launcher must bind the same approved lane and runway")
    launch_by = check.deadline - prep["CLEAN_RUNWAY"]
    review_by = min(check.cutoff, launch_by - timedelta(seconds=START_SECONDS))
    require(check.now() < review_by, "clean launch does not fit its original lease")
    body, admission, digest = clean_body(check, boot, proof, ready, launcher)
    retain = guard_readback(check, state, review_by)
    command = source["new_command"](check, CLEAN_COMMAND, body)
    require(check.now() < review_by, "clean launch review exhausted the original setup window")
    return {**record(check, CLEAN_REVIEW, CLEAN_COMMAND, body), "commandId": command, "migrationVerified": False,
            "sourceParityReadbackSha256": source_sha, "writerSqlReadbackSha256": writer_sha,
            "migrationAdmission": admission, "migrationAdmissionSha256": digest,
            "latestScheduledRetain": retain, "startBeforeUtc": launch_by.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("writer-review", "writer-verify", "clean-review"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--writer-setup-sha256", help="pin the terminal Entra setup receipt for the original writer")
    parser.add_argument("--writer-review-sha256")
    parser.add_argument("--writer-sql-sha256", help="hash of the independent writer readback, not the guest SQL receipt")
    parser.add_argument("--source-before-sha256", help="hash of the independent source parity readback, not the guest receipt")
    args = parser.parse_args()
    pins = (args.writer_setup_sha256, args.writer_review_sha256, args.writer_sql_sha256, args.source_before_sha256)
    required = {"writer-review": (True, False, False, False), "writer-verify": (False, True, False, False),
                "clean-review": (False, False, True, True)}
    if tuple(pin is not None for pin in pins) != required[args.phase]:
        parser.error("provide only the reviewed input hashes for the requested stage")
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "clean review requires the original private state directory")
        review = state / f"writer-sql-pg{args.major}-review.json"
        verified = state / f"writer-sql-pg{args.major}-verified.json"
        launch = state / f"clean-start-pg{args.major}-review.json"
        path = {"writer-review": review, "writer-verify": verified, "clean-review": launch}[args.phase]
        require(not os.path.lexists(path), "preserve the existing review or verified receipt; do not replay")
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        for name, pin in ((prep["CLEAN_REVIEW_TOOL"], check.plan["cleanReviewToolSha256"]),
                          (Path(writer["__file__"]).name, check.plan["writerLinkVerifierSha256"]),
                          (WRITER_GUEST, check.plan["writerGuestSha256"])):
            pinned(HERE / name, pin)
        for name in (Path(source["__file__"]).name, source["HELPER"]):
            pinned(HERE / name, check.plan["sourceBeforeToolSha256"][name])
        guest = runpy.run_path(str(HERE / WRITER_GUEST))
        if args.phase == "writer-review":
            control = original_control(check, state, args.writer_setup_sha256)
            result = review_writer(check, control, guest)
        elif args.phase == "writer-verify":
            original = json.loads(pinned(review, args.writer_review_sha256))
            control = original_control(check, state, original["control"]["writerSetupSha256"])
            result = verify_writer(check, control, guest, original, args.writer_review_sha256)
        else:
            setup_sha = saved_sql(check, state, args.writer_sql_sha256)["control"]["writerSetupSha256"]
            control = original_control(check, state, setup_sha)
            result = review_clean(check, state, control, guest, args.writer_sql_sha256, args.source_before_sha256)
        data = prep["json_bytes"](result)
        prep["write_new"](path, data)
        print(sha(data))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 clean review: {error}\n")


if __name__ == "__main__":
    main()
