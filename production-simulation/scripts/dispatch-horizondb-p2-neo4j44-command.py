#!/usr/bin/env python3
"""Submit one separately approved Neo4j clean Run Command, or reconcile it without replay."""

import argparse
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
import uuid


HERE = Path(__file__).resolve().parent
terminal = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-clean.py"))
staging = runpy.run_path(str(HERE / "review-horizondb-p2-neo4j44-staging.py"))
clean, source = terminal["clean"], terminal["source"]
Handoff, prep, at, require, pinned, sha = (source[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
COMMANDS = {"source-before": source["COMMAND"], "writer-sql": clean["WRITER_COMMAND"],
            "clean-start": clean["CLEAN_COMMAND"], "clean-evidence": terminal["COMMAND"], **staging["COMMANDS"]}
APPROVAL = "agefreighter-horizondb-p2-neo4j44-run-command-approval-v1"
INTENT = "agefreighter-horizondb-p2-neo4j44-run-command-intent-v1"
DISPATCH_MARGIN = timedelta(seconds=15)
APPROVAL_WINDOW = timedelta(minutes=5)


def original_tools(plan):
    for name, digest in {**plan["sourceBeforeToolSha256"], **plan["cleanEvidenceToolSha256"],
                         **plan["commandDependenciesSha256"],
                         prep["CLEAN_REVIEW_TOOL"]: plan["cleanReviewToolSha256"],
                         prep["COMMAND_TOOL"]: plan["commandToolSha256"],
                         clean["WRITER_GUEST"]: plan["writerGuestSha256"],
                         Path(clean["writer"]["__file__"]).name: plan["writerLinkVerifierSha256"]}.items():
        pinned(HERE / name, digest)


def operator_binding(check, state, stage, review, *, guard_readback=clean["scheduled_retain"]):
    start_limit = check.deadline - prep["CLEAN_RUNWAY"]
    if stage in staging["COMMANDS"]:
        reviewed = at(review["reviewedAtUtc"])
        fresh, _, launch_by, _ = staging["binding"](check, state, stage, review["workersVerifiedSha256"],
                                                  review["prerequisiteSha256"], reviewed)
        require(fresh == review, "loader staging review differs from the original inputs and worker")
        body, loader = fresh["body"], fresh["worker"]["loaderVmId"]
    elif stage == "source-before":
        boot_sha = review["bootedSha256"]
        raw, boot = source["input_bytes"](check, state, boot_sha)
        guest = runpy.run_path(str(HERE / source["GUEST"]))
        body = source["command_body"](check, raw, boot_sha, guest)
        reviewed, boundary, _ = source["review_binding"](check, boot, boot_sha, body, guest, review)
        launch_by = boundary - guest["MINIMUM_SCAN"]
        loader = boot["loaderVmId"]
    elif stage in ("writer-sql", "clean-start"):
        guest = runpy.run_path(str(HERE / clean["WRITER_GUEST"]))
        if stage == "writer-sql":
            prior = review
        else:
            prior = clean["saved_sql"](check, state, review["writerSqlReadbackSha256"])
        control = clean["original_control"](check, state, prior["control"]["writerSetupSha256"])
        if stage == "writer-sql":
            body, _, reviewed, boundary, original = clean["writer_binding"](check, control, guest, review)
            launch_by = min(original + APPROVAL_WINDOW, boundary - timedelta(seconds=clean["WRITER_SECONDS"]))
            loader = control["loaderVmId"].lower()
        else:
            fresh = clean["review_clean"](check, state, control, guest, review["writerSqlReadbackSha256"],
                                          review["sourceParityReadbackSha256"], guard_readback=guard_readback)
            reviewed = at(review["observedAtUtc"])
            guard = review["latestScheduledRetain"]
            require(review.keys() == fresh.keys()
                    and all(review[key] == value for key, value in fresh.items() if key not in ("observedAtUtc", "latestScheduledRetain"))
                    and check.observed_enrollment <= at(guard["checkedAtUtc"]) <= reviewed,
                    "clean launch review differs from fresh source and writer evidence")
            launch_by = min(at(guard["checkedAtUtc"]) + APPROVAL_WINDOW,
                            start_limit - timedelta(seconds=clean["START_SECONDS"]))
            return fresh["body"], reviewed, launch_by, fresh["latestScheduledRetain"], fresh["migrationAdmission"]["loaderVmId"]
    elif stage == "clean-evidence":
        launcher = runpy.run_path(str(HERE / clean["LAUNCHER"]))
        guest = runpy.run_path(str(HERE / terminal["GUEST"]))
        start_sha = review["cleanStartReviewSha256"]
        request, _, boot = terminal["load_inputs"](check, state, start_sha, launcher, guest)
        body, _, launch_by = terminal["review_binding"](check, request, start_sha, review, launcher, guest)
        reviewed = at(review["observedAtUtc"])
        loader = boot["loaderVmId"]
    else:
        raise ValueError("unapproved command phase")
    cutoff = min(check.cutoff, launch_by - DISPATCH_MARGIN)
    require(check.now() < cutoff, "the exact command no longer fits its reviewed start window")
    return body, reviewed, launch_by, guard_readback(check, state, cutoff), loader


def validate_approval(check, state, stage, review, review_sha, approval, *, submit):
    command = check.loader + "/runCommands/" + COMMANDS[stage]
    bound = {"format": APPROVAL, "allowOneShot": True, "stateDir": str(state), "stage": stage, "commandId": command,
             "subscriptionId": check.subscription, "waveId": prep["WAVE"], "major": check.major, "leaseId": check.lease,
             "preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha, "reviewSha256": review_sha}
    require(set(approval) == {*bound, "loaderVmId", "approvedAtUtc", "expiresAtUtc"}
            and approval["allowOneShot"] is True and type(approval["major"]) is int
            and str(uuid.UUID(approval["loaderVmId"])) == approval["loaderVmId"]
            and all(approval[key] == value for key, value in bound.items())
            and review["deploymentAuthorized"] is False and review["commandId"] == command
            and (review["preparedSha256"], review["enrollmentSha256"]) == (check.prepared_sha, check.enrollment_sha),
            "require separate approval for the original lane, review and exact Run Command")
    approved, expires = (at(approval[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
    require(check.observed_enrollment <= approved <= check.now() and approved < expires <= min(check.deadline, approved + APPROVAL_WINDOW)
            and (not submit or check.now() < expires), "Run Command approval is expired or outside the original lease")
    return command, approved, expires


def reviewed_body(review):
    body = review["body"]
    props = body["properties"]
    script = props["source"]["script"].encode()
    seconds = props["timeoutInSeconds"]
    require(set(body) == {"location", "properties"} and body["location"] == "japaneast"
            and set(props) == {"source", "asyncExecution", "timeoutInSeconds"} and props["asyncExecution"] is True
            and set(props["source"]) == {"script"} and 0 < len(script) <= 48_000 and b"\0" not in script
            and sha(script) == review["scriptSha256"] and type(seconds) is int and 0 < seconds <= 16 * 3600,
            "expected one bounded inline command without parameters or external output")
    return body


def intent_binding(command, loader, review, review_sha, approval_sha, raw):
    return {"format": INTENT, "commandId": command, "loaderVmId": loader, "reviewSha256": review_sha,
            "approvalSha256": approval_sha, "scriptSha256": review["scriptSha256"], "bodySha256": sha(raw)}


def original_loader(check, loader):
    require(check.compute(check.loader)["properties"]["vmId"].lower() == loader,
            "original physical loader changed; do not dispatch or attribute this command")


def dispatch(check, state, stage, review, review_sha, approval, approval_sha, *, binding=operator_binding):
    command, approved, expires = validate_approval(check, state, stage, review, review_sha, approval, submit=True)
    claim = state / f"{stage}-pg{check.major}-command-intent.json"
    require(not os.path.lexists(claim), "Run Command intent already exists; observe the original request without replay")
    original = reviewed_body(review)
    body, reviewed, launch_by, retain, loader = binding(check, state, stage, review)
    raw = prep["json_bytes"](body)
    require(body == original and loader == approval["loaderVmId"] and check.observed_enrollment <= reviewed <= approved,
            "approved review does not match the live reconstructed command and loader")
    checked = at(retain["checkedAtUtc"])
    require(check.observed_enrollment <= checked <= check.now() < checked + APPROVAL_WINDOW,
            "no fresh paired scheduled retain within the approved command window")
    cutoff = min(expires, check.cutoff, launch_by - DISPATCH_MARGIN, checked + APPROVAL_WINDOW)
    require(check.now() < cutoff, "the exact command no longer fits its approved dispatch window")
    source["new_command"](check, COMMANDS[stage], body)
    claimed = check.now()
    require(claimed < cutoff, "dispatch window elapsed before the durable claim; nothing was sent")
    nonce = str(uuid.uuid4())
    intent = {**intent_binding(command, loader, review, review_sha, approval_sha, raw), "clientRequestId": nonce,
              "claimedAtUtc": claimed.isoformat(), "submitBeforeUtc": cutoff.isoformat(),
              "launchBeforeUtc": launch_by.isoformat(), "latestScheduledRetain": retain}
    data = prep["json_bytes"](intent)
    prep["write_new"](claim, data)
    directory = os.open(state, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

    def seconds_left():
        seconds = (cutoff - check.now()).total_seconds()
        require(seconds > 0, "dispatch window elapsed after intent; keep the claim and do not replay")
        return min(8, seconds)

    seconds_left()
    original_loader(check, loader)
    if stage in staging["COMMANDS"]:
        require(staging["original_worker"](check, state, review["workersVerifiedSha256"]) == review["worker"],
                "original staging disks changed after intent; do not dispatch or replay")
    seconds_left()
    # PUT can update an existing command; repeat the absence read after syncing the intent.
    require(check.resource(command, source["API"], missing=True) is None,
            "Run Command appeared after intent; preserve the claim and do not overwrite or replay")
    seconds = seconds_left()
    try:
        status = check.request(check.token, "PUT", command + "?api-version=" + source["API"],
                               seconds, nonce, cutoff, body=raw)
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise ValueError(f"Run Command submission not confirmed; preserve {claim.name} and observe without replay") from error
    require(status in (200, 201), f"Run Command returned HTTP {status}; preserve {claim.name} and do not replay")
    return {"commandId": command, "intentSha256": sha(data), "httpStatus": status, "executionVerified": False}


def observe(check, state, stage, review, review_sha, approval, approval_sha, intent_sha, *, verify_stage=False):
    command, approved, expires = validate_approval(check, state, stage, review, review_sha, approval, submit=False)
    body = reviewed_body(review)
    raw = prep["json_bytes"](body)
    claim = json.loads(pinned(state / f"{stage}-pg{check.major}-command-intent.json", intent_sha))
    loader = approval["loaderVmId"]
    expected = intent_binding(command, loader, review, review_sha, approval_sha, raw)
    claimed, submitted_by, launch_by = (at(claim[key]) for key in ("claimedAtUtc", "submitBeforeUtc", "launchBeforeUtc"))
    checked = at(claim["latestScheduledRetain"]["checkedAtUtc"])
    require(set(claim) == {*expected, "clientRequestId", "claimedAtUtc", "submitBeforeUtc", "launchBeforeUtc", "latestScheduledRetain"}
            and all(claim[key] == value for key, value in expected.items())
            and approved <= claimed < submitted_by <= min(expires, launch_by - DISPATCH_MARGIN, checked + APPROVAL_WINDOW)
            and check.observed_enrollment <= checked <= claimed <= check.now() and launch_by <= check.deadline
            and str(uuid.UUID(claim["clientRequestId"])) == claim["clientRequestId"],
            "point read must reconcile the original durable Run Command intent")
    original_loader(check, loader)
    row = check.resource(command, source["API"], query="&$expand=instanceView", missing=True)
    require(row is not None, "original Run Command is not visible; submission remains unconfirmed, do not replay")
    require(source["matches_body"](row, body), "Run Command differs from the original claimed body; do not overwrite")
    properties = row["properties"]
    view = properties.get("instanceView") or {}
    provision, execution = properties["provisioningState"], view.get("executionState", "Unknown")
    start = view.get("startTime")
    require((start and claimed <= at(start) < launch_by and at(start) <= check.now())
            or (not start and execution in ("Unknown", "Pending")),
            "point read returned an execution outside the original intent window")
    exit_code = view.get("exitCode")
    require(provision in ("Creating", "Updating", "Accepted", "Running", "Succeeded")
            and execution in ("Unknown", "Pending", "Running", "Succeeded")
            and (exit_code is None or type(exit_code) is int and exit_code == 0),
            "original Run Command did not succeed; preserve diagnostics and do not replay")
    if verify_stage:
        require(stage in staging["COMMANDS"], "staging verification is only for loader assets, fixtures or seed")
        result = staging["verify"](check, state, stage, review, review_sha, claim, intent_sha)
        raw = prep["json_bytes"](result)
        prep["write_new"](state / f"{stage}-pg{check.major}-verified.json", raw)
        return {**result, "verifiedSha256": sha(raw)}
    return {"commandId": command, "intentSha256": intent_sha, "provisioningState": provision,
            "executionState": execution, "executionVerified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(COMMANDS))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--submit", action="store_true", help="send exactly one separately authorized command")
    mode.add_argument("--observe-intent-sha256", help="read back the original intent using GET only")
    mode.add_argument("--verify-staging-intent-sha256", help="verify terminal loader asset, fixture or seed evidence using GET only")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "Run Command requires the original private state directory")
        review = json.loads(pinned(state / f"{args.stage}-pg{args.major}-review.json", args.review_sha256))
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        # Leave time to bind the intent and recheck the original command before writing.
        command_read_by = at(approval["expiresAtUtc"]) - DISPATCH_MARGIN if args.submit else None
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major,
                        terminal=(not args.submit and not args.verify_staging_intent_sha256) or args.stage == "clean-evidence",
                        command_read_by=command_read_by)
        original_tools(check.plan)
        values = (check, state, args.stage, review, args.review_sha256, approval, args.approval_sha256)
        result = dispatch(*values) if args.submit else observe(
            *values, args.observe_intent_sha256 or args.verify_staging_intent_sha256,
            verify_stage=args.verify_staging_intent_sha256 is not None,
        )
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 Run Command: {error}\n")


if __name__ == "__main__":
    main()
