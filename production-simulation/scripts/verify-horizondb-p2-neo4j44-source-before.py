#!/usr/bin/env python3
"""Review the private source-before command or verify its terminal result with ARM GETs only."""

import argparse
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess


HERE = Path(__file__).resolve().parent
handoff = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-handoff.py"))
Handoff, prep, at, require, pinned, sha = (handoff[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
GUEST = "horizondb-p2-neo4j44-source-before.py"
HELPER = "horizondb_p2_launcher.py"
COMMAND = "p2-neo4j44-source-before"
API = "2024-07-01"
REVIEW = "agefreighter-horizondb-p2-neo4j44-source-before-review-v1"
PARITY = "agefreighter-horizondb-p2-neo4j44-source-before-verified-v1"
WHOLE_SECOND_UTC = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0+)?(?:Z|\+00:00)")


def input_bytes(check, state, boot_sha):
    raw = pinned(state / f"source-handoff-pg{check.major}-booted.json", boot_sha)
    boot = json.loads(raw)
    prior = handoff["source"]["detached_receipt"](state, check.plan, check.major, boot["previousSha256"])
    claim = json.loads(pinned(state / f"source-apply-pg{check.major}-intent.json", boot["sourceApplyIntentSha256"]))
    expected_deployment = (check.scope + f"/providers/Microsoft.Resources/deployments/p2-{prep['WAVE']}-neo4j44-source-pg{check.major}")
    require(claim["format"] == prep["SOURCE_INTENT"] and claim["deploymentId"] == boot["sourceDeploymentId"] == expected_deployment
            and all(claim[key] == boot[key] for key in ("major", "preparedSha256", "enrollmentSha256", "leaseId",
                                                         "loaderVmId", "dataDiskUniqueId"))
            and claim["detachedSha256"] == boot["previousSha256"]
            and at(prior["observedAtUtc"]) <= at(claim["claimedAtUtc"]) <= at(boot["observedAtUtc"]),
            "frozen source evidence does not bind the exact original placement intent")
    fresh = check.booted(prior, boot["previousSha256"])
    # Serial diagnostics can grow after boot; the exact public certificate and physical resources cannot change.
    variable = {"observedAtUtc", "bootLogSha256"}
    require(boot.keys() == fresh.keys() | {"sourceApplyIntentSha256", "sourceDeploymentId"}
            and all(boot[key] == fresh[key] for key in fresh.keys() - variable)
            and check.observed_enrollment <= at(boot["observedAtUtc"]) <= at(fresh["observedAtUtc"]),
            "frozen source VM, original disk, lane, or boot certificate changed after the reviewed handoff")
    for name in (Path(__file__).name, GUEST, HELPER):
        pinned(HERE / name, check.plan["sourceBeforeToolSha256"][name])
    return raw, boot


def guest_command(check, checks, destination, raw, program, args, seconds):
    require(all(handoff["SHA"].fullmatch(digest) for digest in checks.values()), "invalid reviewed guest file digest")
    sums = "".join(f"{digest}  {path}\n" for path, digest in checks.items())
    argv = shlex.join(("/usr/bin/python3", "-EsB", str(program), *args))
    path = shlex.quote(str(destination))
    script = f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin
[[ "$(id -u)" == 0 && "$(hostname -s)" == {shlex.quote(check.name)} ]]
ulimit -c 0
printf '%s' {shlex.quote(sums)} | sha256sum --strict --check --status
set -o noclobber
[[ ! -e {path} && ! -L {path} ]] || {{ echo 'Guest command already claimed; do not replay' >&2; exit 1; }}
printf '%s' {shlex.quote(raw.decode("ascii"))} >{path}
sync -f {path}
exec {argv}
"""
    require(len(script.encode()) <= 48_000 and "\0" not in script, "script exceeds the reviewed guest payload")
    return {"location": "japaneast", "properties": {
        "source": {"script": script}, "asyncExecution": True, "timeoutInSeconds": seconds,
    }}


def command_body(check, raw, boot_sha, guest):
    tools = guest["TOOLS"]
    checks = {tools / name: check.plan["sourceBeforeToolSha256"][name] for name in (GUEST, HELPER)}
    return guest_command(check, checks, guest["BOOT"], raw, tools / GUEST, [boot_sha], guest["COMMAND_SECONDS"])


def new_command(check, name, body):
    command = check.loader + "/runCommands/" + name
    script = body["properties"]["source"]["script"]
    subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=True, timeout=check.seconds())
    require(check.resource(command, API, missing=True) is None, f"{name} command already exists; do not overwrite or replay")
    return command


def matches_body(record, body):
    p = record["properties"]
    props = body["properties"]
    return (record["location"] == body["location"] and p["source"]["script"] == props["source"]["script"]
            and all(value is None for key, value in p["source"].items() if key != "script")
            and not any(p.get(key) for key in ("parameters", "protectedParameters", "runAsUser", "runAsPassword",
                                               "outputBlobUri", "errorBlobUri", "outputBlobManagedIdentity",
                                               "errorBlobManagedIdentity", "treatFailureAsDeploymentFailure"))
            and p.get("asyncExecution") is True and p.get("timeoutInSeconds") == props["timeoutInSeconds"])


def terminal_command(check, name, body, reviewed, launch_by, cutoff, marker, *, observe_by=None, allow_same_second=False):
    path = check.loader + "/runCommands/" + name
    record = check.resource(path, API, query="&$expand=instanceView")
    p = record["properties"]
    view = p.get("instanceView") or {}
    props = body["properties"]
    require(matches_body(record, body) and p["provisioningState"] == view.get("executionState") == "Succeeded"
            and type(view.get("exitCode")) is int and view["exitCode"] == 0
            and not view.get("error"), f"require terminal exit zero from the exact reviewed {name} command")
    timestamps = (view["startTime"], view["endTime"])
    started, ended = map(at, timestamps)
    # Inspect the raw values: datetime truncates sub-microsecond fractions.
    valid_duration = started < ended or (allow_same_second and started == ended
                                         and all(WHOLE_SECOND_UTC.fullmatch(value) for value in timestamps))
    observed = check.now()
    require(reviewed <= started < launch_by and valid_duration and ended < cutoff
            and ended <= observed < (cutoff if observe_by is None else observe_by)
            and ended - started <= timedelta(seconds=props["timeoutInSeconds"]), f"{name} command ran outside its admitted window")
    output = view["output"].removesuffix("\n")
    require(output.startswith(marker) and "\n" not in output and "\r" not in output and len(output.encode()) <= 3800,
            f"{name} did not publish exactly one compact terminal marker")
    evidence_end = ended
    if "." not in timestamps[1] and WHOLE_SECOND_UTC.fullmatch(timestamps[1]):
        # ARM can omit fractional seconds; the guest marker still has microsecond precision.
        evidence_end += timedelta(seconds=1) - timedelta.resolution
    return output[len(marker):], started, ended, min(evidence_end, observed, cutoff - timedelta.resolution)


def prepare(check, boot, boot_sha, body, guest):
    cutoff = check.deadline - prep["CLEAN_RUNWAY"]
    now = check.now()
    require(now + guest["MINIMUM_SCAN"] < cutoff, "insufficient time for full source parity and the clean-suite reserve")
    script = body["properties"]["source"]["script"]
    command = new_command(check, COMMAND, body)
    return {"format": REVIEW, "deploymentAuthorized": False, "commandId": command, "body": body,
            "reviewedAtUtc": now.isoformat(), "cutoffUtc": cutoff.isoformat(), "bootedSha256": boot_sha,
            "preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha,
            "sourceAdmissionSha256": sha(guest["admission"](boot)), "scriptSha256": sha(script.encode())}


def review_binding(check, boot, boot_sha, body, guest, review):
    command = check.loader + "/runCommands/" + COMMAND
    script = body["properties"]["source"]["script"]
    cutoff = check.deadline - prep["CLEAN_RUNWAY"]
    reviewed = at(review["reviewedAtUtc"])
    admission_sha = sha(guest["admission"](boot))
    require(review["format"] == REVIEW and review["deploymentAuthorized"] is False
            and review["commandId"] == command and review["body"] == body and review["scriptSha256"] == sha(script.encode())
            and review["bootedSha256"] == boot_sha and review["sourceAdmissionSha256"] == admission_sha
            and review["preparedSha256"] == check.prepared_sha and review["enrollmentSha256"] == check.enrollment_sha
            and at(review["cutoffUtc"]) == cutoff and at(boot["observedAtUtc"]) <= reviewed < cutoff - guest["MINIMUM_SCAN"],
            "source-before readback differs from the original command review, lease, or source admission")
    return reviewed, cutoff, admission_sha


def verify(check, boot, boot_sha, body, guest, review, review_sha):
    reviewed, cutoff, admission_sha = review_binding(check, boot, boot_sha, body, guest, review)
    output, started, ended, evidence_end = terminal_command(
        check, COMMAND, body, reviewed, cutoff - guest["MINIMUM_SCAN"], cutoff, guest["MARKER"],
    )
    proof = json.loads(output)
    expected = {"bootedSha256": boot_sha, "fixtureReceiptSha256": boot["fixtureReceiptSha256"],
                "sourceFixtureSha256": boot["sourceFixtureSha256"], "admissionSha256": admission_sha, "version": "4.4.48",
                "certificateSha256": boot["sourceCertificateSha256"], "datasets": guest["expected_datasets"]()}
    require(set(proof) == {*expected, "sourceBeforeSha256", "startedAtUtc", "finishedAtUtc"}
            and all(proof[key] == value for key, value in expected.items())
            and guest["SHA"].fullmatch(proof["sourceBeforeSha256"])
            and started <= at(proof["startedAtUtc"]) < at(proof["finishedAtUtc"]) <= evidence_end,
            "live Neo4j counts, canonical ranges, receipt hashes, or execution times differ from the original source")
    loader = check.loader_proof(staged=False)
    require(loader["loaderVmId"] == boot["loaderVmId"] and loader["loaderIPv4"] == boot["loaderIPv4"]
            and check.compute(check.vm)["properties"]["vmId"].lower() == boot["sourceVmId"]
            and check.disk_id(check.vm) == boot["dataDiskUniqueId"],
            "original loader, source VM, or physical data disk changed during the terminal readback")
    return {**proof, **check.receipt("source-before"), "format": PARITY, "sourceParityVerified": True,
            "commandId": review["commandId"], "commandReviewSha256": review_sha, "scriptSha256": review["scriptSha256"],
            "commandStartedAtUtc": started.isoformat(), "commandEndedAtUtc": ended.isoformat(),
            "sourceAdmissionSha256": admission_sha, "loaderVmId": boot["loaderVmId"], "sourceVmId": boot["sourceVmId"],
            "dataDiskUniqueId": boot["dataDiskUniqueId"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--booted-sha256", required=True)
    parser.add_argument("--review-sha256", help="read terminal evidence from the original reviewed Run Command; never dispatch")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "source-before requires the original private state directory")
        base = f"source-before-pg{args.major}"
        review_path = state / f"{base}-review.json"
        output = state / f"{base}-verified.json" if args.review_sha256 else review_path
        require(not os.path.lexists(output), "preserve the existing source-before review or receipt; do not replay")
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        raw, boot = input_bytes(check, state, args.booted_sha256)
        guest = runpy.run_path(str(HERE / GUEST))
        require(guest["RUNWAY"] == prep["CLEAN_RUNWAY"], "guest and operator must reserve identical clean runway")
        body = command_body(check, raw, args.booted_sha256, guest)
        if args.review_sha256:
            review = json.loads(pinned(review_path, args.review_sha256))
            receipt = verify(check, boot, args.booted_sha256, body, guest, review, args.review_sha256)
        else:
            receipt = prepare(check, boot, args.booted_sha256, body, guest)
        content = prep["json_bytes"](receipt)
        prep["write_new"](output, content)
        print(sha(content))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 source-before: {error}\n")


if __name__ == "__main__":
    main()
