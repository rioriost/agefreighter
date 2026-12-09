#!/usr/bin/env python3
"""Apply separately authorized empty lane enrollment and guard publication, never workers."""

import argparse
from contextlib import closing
from datetime import timedelta
from decimal import Decimal
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import time
import uuid


HERE = Path(__file__).resolve().parent
readback = runpy.run_path(str(HERE / "reconcile-horizondb-p2-postgresql-enrollment.py"))
prepare, preview, guard = (readback[key] for key in ("prepare", "preview", "guard"))
require, pinned, at = (readback[key] for key in ("require", "pinned", "at"))
automation = readback["automation"]
API = "?api-version=2024-10-23"


def arm(token, method, path, body, timeout):
    headers = {"Authorization": "Bearer " + token}
    if method == "POST" and "/providers/Microsoft.CostManagement/query?" in path:
        headers["ClientType"] = "AgefreighterHorizonQualification"
    if isinstance(body, bytes):
        headers["Content-Type"] = "text/plain; charset=utf-8"
    elif body is not None:
        body = json.dumps(body, allow_nan=False).encode()
        headers["Content-Type"] = "application/json"
    with closing(http.client.HTTPSConnection("management.azure.com", timeout=timeout)) as conn:
        conn.request(method, path, body=body, headers=headers)
        with conn.getresponse() as res:
            return res.status, res.read()


def apply(state, activation_path, activation_sha, validation_path, review_path, *, now=automation["_utc"],
          read_token=automation["_transport"]["read_arm_token"], request=arm, run=subprocess.check_output,
          quota=readback["capacity"], sleep=time.sleep):
    activation = json.loads(pinned(activation_path, activation_sha))
    require(activation["format"] == "agefreighter-postgresql-p2-enrollment-activation-v1"
            and activation["applyEmptyEnrollment"] is True and activation["stateDir"] == str(state),
            "Require independently authorized scoped enrollment activation")
    plan_sha = activation["preparedSha256"]
    plan = readback["load_plan"](state, plan_sha)
    require(not (state / "enrollment-apply-intent.json").exists(), "Enrollment already attempted; reconcile without replay")
    wave, sub = plan["waveId"], plan["subscriptionId"]
    require(activation["waveId"] == wave and activation["subscriptionId"] == sub, "Activation targets a different wave")
    start = at(plan["firstScheduledUtc"])
    cutoff = start - timedelta(minutes=5)

    def remaining(limit):
        seconds = min(limit, (cutoff - now()).total_seconds())
        require(seconds > 0, "Insufficient time before the original Automation schedules")
        return seconds

    checked = now()
    cost_tool = runpy.run_path(str(HERE / prepare["COST"]))
    require(prepare["predecessor"](wave)[2] < checked and (checked.year, checked.month) == (start.year, start.month)
            and checked < start - timedelta(minutes=15)
            and timedelta(0) <= checked - at(plan["postedCostRequestedAtUtc"]) <= cost_tool["MAX_AGE"]
            and timedelta(0) <= checked - at(plan["preparedAtUtc"]) <= timedelta(hours=1),
            "Not within the approved billing month, fresh cost and setup windows, or schedule lead time")
    preview["check_validation"](validation_path, activation["validationSha256"], {
        "format": "agefreighter-postgresql-p2-enrollment-validation-v1", "passed": True, "preparedSha256": plan_sha,
        "enrollReviewSha256": activation["enrollReviewSha256"], "stage": "enroll",
    }, ("enroll",), checked, "Missing successor Provider and policy validation receipt")
    review_sha = activation["enrollReviewSha256"]
    require(review_sha == plan["enrollReviewSha256"], "Activation does not pin the prepared enrollment review")
    template = state / "wave.arm.json"
    params = state / "enroll.parameters.json"
    review, template_bytes, parameter_bytes = preview["reviewed_inputs"](review_path, review_sha, template, params)
    settings = plan["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    scopes = [scope for _, scope in lanes]
    account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    digest = guard["settings_sha256"](settings)
    runbook = f"EnforceP2-{wave}-{digest[:16]}"
    rb = account + "/runbooks/" + runbook
    deadline, = {at(lane["deadlineUtc"]) for lane, _ in lanes}
    schedules = prepare["schedule_plan"](account, wave, runbook, start, deadline)
    require(plan["schedules"] == schedules and plan["accountId"] == account
            and plan["guard"]["runbook"] == runbook and plan["guard"]["guardConfigSha256"] == digest
            and plan["guard"]["enrolledDeletionScopes"] == scopes and settings["startedAtUtc"] == plan["firstScheduledUtc"]
            and [(lane["source"], lane["targetMajor"]) for lane, _ in lanes] == [("postgresql", 17), ("postgresql", 18)]
            and review["templateSha256"] == plan["compiledTemplateSha256"]["wave.arm.json"]
            and review["parametersSha256"] == plan["parametersSha256"]["enroll.parameters.json"]
            and review["stage"] == "enroll" and review["waveId"] == wave and review["subscriptionId"] == sub
            and review["automationPrincipal"] == plan["principal"] and review["ignoredResourceIds"] == []
            and review["fallbackShutdownTime"] == deadline.strftime("%H%M")
            and review["lanes"] == [{"major": lane["targetMajor"], "lease_id": lane["leaseId"]} for lane, _ in lanes],
            "Activation differs from the exact paired stage and guard")
    source = pinned(state / "guard.py", plan["guard"]["sourceSha256"])
    old_groups, source_subnets, snapshots = prepare["predecessor_evidence"](
        pinned(state / "predecessor-retirement.json", plan["retirementSha256"]),
        pinned(state / "predecessor-physical-snapshots.json", plan["physicalSnapshotsSha256"]),
        sub, retained, at, checked, wave=wave,
    )
    require(source_subnets == plan["sourceSubnetIds"], "Source subnet scope differs from the retired predecessor")
    token, expires = read_token(sub, remaining(8))
    require(expires > cutoff, "ARM token cannot cover the approved enrollment window")

    def call(method, path, expected, *, api=API, body=None):
        status, data = request(token, method, path + api, body, remaining(10))
        require(status in expected, f"{method} {path}: unexpected HTTP {status}; do not replay uncertain mutations")
        return data

    def get(path, api=API):
        val = json.loads(call("GET", path, {200}, api=api))
        require(val["id"].lower() == path.lower(), "Point read returned a different Azure resource")
        return val

    resources_api = "?api-version=" + guard["RESOURCE_API"]
    for path in (*old_groups, *scopes):
        call("GET", path, {404}, api=resources_api)
    for group in old_groups:
        writer = group.rsplit("/", 1)[-1].replace("rg-agefreighter-horizon-p2-", "afhp2-", 1)
        call("GET", group + "/providers/Microsoft.HorizonDb/clusters/" + writer,
             {404}, api="?api-version=" + guard["HORIZON_API"])
    for sid, disk in sorted(snapshots.items()):
        snapshot = get(sid, "?api-version=" + guard["SNAPSHOT_API"])
        props = snapshot["properties"]
        creation = props["creationData"]
        require(snapshot["location"] == "japaneast" and snapshot["sku"]["name"] == "Standard_LRS"
                and props["provisioningState"] == "Succeeded" and props["diskSizeGB"] == 128 and props["incremental"] is True
                and props["publicNetworkAccess"] == "Disabled" and props["networkAccessPolicy"] == "DenyAll"
                and creation["createOption"] == "Copy" and creation["sourceResourceId"].lower() == disk["diskId"].lower()
                and prepare["physical_id"](creation.get("sourceUniqueId")) == disk["diskUniqueId"],
                "Predecessor snapshot is no longer private or from the original physical OS disk")
    deployment_name = f"p2-{wave}-postgresql-enroll"
    deployment_id = f"/subscriptions/{sub}/providers/Microsoft.Resources/deployments/{deployment_name}"
    call("GET", deployment_id, {404}, api=resources_api)
    for path in source_subnets:
        call("GET", path, {404}, api="?api-version=2024-07-01")
    require(get(account)["identity"]["principalId"].lower() == plan["principal"], "Retained Automation principal changed")
    disk = get(settings["preservedEvidenceDiskId"], "?api-version=" + guard["DISK_API"])
    require(disk["properties"]["provisioningState"] == "Succeeded", "Preserved evidence disk is not ready")
    for path in (rb, *(item[key] for item in schedules for key in ("schedule", "link"))):
        call("GET", path, {404})

    queried_at = now()
    cost_path, cost_api, cost_body = cost_tool["query_inputs"](sub, wave, queried_at)
    cost_raw = call("POST", cost_path, {200}, api=cost_api, body=cost_body)
    allow_empty = guard["p2_estimate_if_empty"](settings)
    posted = cost_tool["posted_total"](json.loads(cost_raw, parse_float=Decimal), sub, queried_at, allow_empty=allow_empty)
    amount = cost_tool["amount"]
    additional = amount(plan["additionalCommitmentsUSD"])
    committed = additional if posted is None else posted + additional
    require(committed <= amount(settings["baselineCostUSD"]),
            "Fresh posted cost plus reviewed commitments exceeds the approved baseline")
    capacity = quota(sub, remaining(30))

    def az(argv, *, timeout):
        return run(argv, timeout=remaining(timeout))

    preflight_id = uuid.uuid4().hex
    live_preview = state / f"enroll-preview-{preflight_id}.json"
    proof = preview["capture_preview"](review_path, review_sha, live_preview, template, params, run=az)
    # Use newly pinned, private copies of the same bytes for the apply.
    require(now() < start - timedelta(minutes=10), "Need at least ten minutes after preflight")
    cost_readback = f"enroll-posted-cost-response-{preflight_id}.json"
    prepare["write_new"](state / cost_readback, cost_raw)
    readback["save"](state, "enrollment-apply-intent.json", {
        "preparedSha256": plan_sha, "activationSha256": activation_sha, "checkedAtUtc": now().isoformat(),
        "providerPreview": proof, "postedMtdUSD": None if posted is None else str(posted), "regionalQuota": capacity,
        "liveCostQueryPeriod": cost_body["timePeriod"], "liveCostResponse": cost_readback,
        "liveCostResponseSha256": prepare["sha"](cost_raw),
        "committedMtdUSD": str(committed), "costEvidenceSha256": plan["costEvidenceSha256"],
        "predecessorPhysicalSnapshotsSha256": plan["physicalSnapshotsSha256"], "predecessorSnapshotsRechecked": sorted(snapshots),
    })
    with tempfile.TemporaryDirectory() as work:
        arm_file, param_file = (Path(work) / name for name in ("template.json", "parameters.json"))
        arm_file.write_bytes(template_bytes)
        param_file.write_bytes(parameter_bytes)
        deployment = json.loads(az([
            "az", "deployment", "sub", "create", "--subscription", sub, "--location", "japaneast",
            "--name", deployment_name, "--template-file", str(arm_file),
            "--parameters", "@" + str(param_file), "--only-show-errors", "-o", "json",
        ], timeout=240))
    require(deployment["id"].lower() == deployment_id.lower()
            and deployment["properties"]["provisioningState"] == "Succeeded", "Empty-lane ARM deployment did not succeed")

    call("GET", rb, {404})
    call("PUT", rb, {200, 201}, body={
        "location": "japaneast", "tags": {"application": "agefreighter", "phase": "p2", "waveId": wave, "source": "postgresql"},
        "properties": {"runbookType": "Python", "runtimeEnvironment": "qualification-python310", "draft": {},
                       "logProgress": False, "logVerbose": False},
    })
    call("PUT", rb + "/draft/content", {202}, body=source)
    while True:
        status, data = request(token, "GET", rb + "/draft/content" + API, None, remaining(10))
        require(status in {200, 404}, "Unexpected draft point read")
        if status == 200 and data in (source, source.removesuffix(b"\n")):
            break
        sleep(min(5, remaining(5)))
    call("POST", rb + "/publish", {202})
    while True:
        state_ = get(rb)["properties"]["state"]
        if state_ == "Published":
            break
        require(state_ not in {"Failed", "Canceled"}, "Azure runbook publication failed")
        sleep(min(5, remaining(5)))
    require(call("GET", rb + "/content", {200}) in (source, source.removesuffix(b"\n")),
            "Azure published content differs from original guard")
    for entry in schedules:
        call("GET", entry["schedule"], {404})
        call("PUT", entry["schedule"], {200, 201}, body=entry["scheduleBody"])
        call("GET", entry["link"], {404})
        call("PUT", entry["link"], {201}, body=entry["linkBody"])

    def verified_get(credential, path, timeout):
        status, content = request(credential, "GET", path, None, min(timeout, remaining(8)))
        require(status == 200, f"Azure enrollment point read returned HTTP {status}")
        return content

    return readback["reconcile"](state, plan_sha, now=now, read_token=read_token, get=verified_get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("state-dir", "activation", "validation", "review"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--activation-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        digest = apply(args.state_dir, args.activation, args.activation_sha256, args.validation, args.review)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Successor enrollment not verified: {err}\n")
    print(f"Live enrollment verified: sha256={digest}. No workers or writers deployed.")


if __name__ == "__main__":
    main()
