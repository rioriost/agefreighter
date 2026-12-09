#!/usr/bin/env python3
"""Recheck the approved Neo4j enrollment prerequisites without enrolling resources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from decimal import Decimal
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
validation = runpy.run_path(str(HERE / "validate-horizondb-p2-neo4j44-stage.py"))
prep, guard, preview = (validation[key] for key in ("prep", "guard", "preview"))
require, pinned, sha, at = (validation[key] for key in ("require", "pinned", "sha", "at"))
common = validation["common"]
readback = common["readback"]
transport = readback["automation"]["_transport"]
CAPACITY = {"cores": 32, "standardDDSv5Family": 16, "standardEBDSv5Family": 16}
COMMITMENTS = "agefreighter-neo4j44-p2-cost-commitments-v1"
PREFLIGHT = "agefreighter-neo4j44-p2-enrollment-preflight-v1"
AUTH_API = "2024-10-23"
NETWORK_API = "2024-07-01"


def enrollment_targets(state, plan, review, lanes, started, deadline):
    settings = plan["settings"]
    sub, wave = (settings[key] for key in ("subscriptionId", "waveId"))
    retained, _ = guard["validate_p2_wave"](settings)
    account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    digest = guard["settings_sha256"](settings)
    runbook = f"EnforceP2-{wave}-{digest[:16]}"
    receipt = plan["guard"]
    scopes = [scope for _, scope in lanes]
    schedules = prep["common"]["schedule_plan"](account, wave, runbook, started, deadline, source="neo4j44")
    vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    subnets = {str(major): f"{vnet}/subnets/p2-neo4j44-pg{major}" for major in (17, 18)}
    settings_raw = pinned(state / "guard.settings.json", plan["artifactSha256"]["guard.settings.json"])
    require(json.loads(settings_raw) == settings and plan["automationAccount"] == account
            and receipt["runbook"] == runbook and receipt["guardConfigSha256"] == digest
            and receipt["enrolledDeletionScopes"] == scopes and plan["schedules"] == schedules
            and plan["sourceSubnets"] == subnets and at(plan["firstScheduledUtc"]) == started
            and at(plan["expiresUtc"]) == deadline + timedelta(hours=4)
            and review["automationPrincipal"] == plan["automationPrincipal"] and review["ignoredResourceIds"] == [],
            "enrollment inputs do not match the original guard, schedules and resource scope")
    source = pinned(state / "guard.py", receipt["sourceSha256"])
    deployment = f"/subscriptions/{sub}/providers/Microsoft.Resources/deployments/{preview['deployment_args'](review)[2]}"
    rb = account + "/runbooks/" + runbook
    absent = {
        **dict.fromkeys([deployment, *scopes], guard["RESOURCE_API"]),
        **dict.fromkeys(subnets.values(), NETWORK_API),
        **dict.fromkeys([rb, *(entry[key] for entry in schedules for key in ("schedule", "link"))], AUTH_API),
    }
    return deployment, account, rb, source, absent


def preflight(state, plan_sha, validation_path, validation_sha, commitments_path, commitments_sha, out, *,
              now=validation["utc"], run=subprocess.check_output, read_token=transport["read_arm_token"],
              request=transport["command_request"]):
    plan, lanes, _, started, deadline = validation["load"](state, plan_sha, "enroll", None)
    tools = plan["preflightToolsSha256"]
    require(tools.keys() == set(prep["PREFLIGHT_TOOLS"]), "incomplete pinned Neo4j preflight tools")
    for name, digest in tools.items():
        pinned(HERE / name, digest)
    cost = runpy.run_path(str(HERE / "horizondb-p2-postgresql-cost.py"))
    inputs = validation["stage_inputs"](state, plan_sha, "enroll", None, None)
    sub, wave, lower, validation_cutoff, _, hashes, bindings, _, expected = inputs
    began = now()
    preflight_cutoff = started - timedelta(minutes=10)
    bound = min(preflight_cutoff, began + timedelta(minutes=2))
    require(lower <= began < bound, "outside the original enrollment window")
    intent = state / "enrollment-apply-intent.json"
    require(not os.path.lexists(intent), "enrollment has already been attempted; reconcile without replay")
    preview["check_validation"](validation_path, validation_sha, expected, ("enroll",), began,
                                "exact fresh enrollment validation is required")
    validated = json.loads(pinned(validation_path, validation_sha))
    completed = at(validated["completedAtUtc"])
    require(lower <= completed < validation_cutoff, "validation did not finish in its original window")
    review, _, parameters = bindings["enroll"]
    keep = validated["evidenceSha256"]
    common["provider_result"](review, pinned(validation_path.parent / "enroll-provider.json", keep["enroll-provider.json"]))
    what_if = preview["verify_bytes"](review, hashes["enroll"], pinned(
        validation_path.parent / "enroll-what-if.json", keep["enroll-what-if.json"]
    ), parameters)
    common["new_output"](out)

    settings = plan["settings"]
    commitments = json.loads(pinned(commitments_path, commitments_sha), parse_float=Decimal)
    as_of = at(commitments["reviewedAtUtc"])
    require(commitments["format"] == COMMITMENTS and commitments["preparedSha256"] == plan_sha
            and commitments["subscriptionId"] == sub and commitments["waveId"] == wave
            and commitments["billingMonthUtc"] == began.strftime("%Y-%m") == as_of.strftime("%Y-%m")
            and timedelta(0) <= began - as_of <= cost["MAX_AGE"],
            "commitments must be reviewed for the exact prepared wave and current UTC billing month")
    additional = cost["additional_commitments"](commitments["additionalCommitments"])
    baseline, lag, projection = (cost["amount"](value) for value in (settings["baselineCostUSD"], settings["lagReserveUSD"],
                                                                      plan["approvedProjectedMtdUSD"]))
    limit = guard["p2_monthly_limit"](settings)
    reserve = max(lag + prep["EXECUTION_COST_USD"], prep["RESERVE_USD"])
    require(baseline + reserve <= projection < limit, "projection does not cover the original guard envelope")

    deployment, account, _, source, absent = enrollment_targets(state, plan, review, lanes, started, deadline)

    def seconds(limit):
        remaining = min(limit, (bound - now()).total_seconds())
        require(remaining > 0, "enrollment preflight cutoff expired")
        return remaining

    def az(argv, *, timeout):
        raw = run(argv, timeout=seconds(timeout))
        seconds(1)
        return raw

    def check_arm():
        token, expires = read_token(sub, seconds(8))
        require(expires > bound, "ARM token cannot cover the enrollment preflight")

        def get(path, api):
            body = request(token, "GET", path + "?api-version=" + api, seconds(8))
            seconds(1)
            return body

        for path, api in absent.items():
            require(get(path, api) is None, f"enrollment target already exists: {path}; reconcile instead of replaying")
        document = get(account, AUTH_API)
        require(document is not None and document["id"].lower() == account.lower()
                and document["location"] == "japaneast"
                and "SystemAssigned" in document["identity"]["type"].split(", ")
                and document["identity"]["principalId"].lower() == plan["automationPrincipal"],
                "retained Automation account or principal differs from review")
        evidence = settings["preservedEvidenceDiskId"]
        disk = get(evidence, guard["DISK_API"])
        require(disk is not None and disk["id"].lower() == evidence.lower() and disk["location"] == "japaneast"
                and disk["properties"]["provisioningState"] == "Succeeded", "retained evidence disk is not ready")

    def check_cost():
        queried = now()
        path, api, body = cost["query_inputs"](sub, wave, queried)
        raw = az(["az", "rest", "--method", "post", "--subscription", sub,
                  "--url", "https://management.azure.com" + path + api, "--body", json.dumps(body),
                  "--headers", "ClientType=AgefreighterHorizonQualification", "--only-show-errors", "-o", "json"], timeout=45)
        posted = cost["posted_total"](json.loads(raw, parse_float=Decimal), sub, queried, allow_empty=False)
        require(posted + additional <= baseline, "fresh posted cost plus reviewed commitments exceeds the approved baseline")
        return posted, body["timePeriod"], raw

    with ThreadPoolExecutor(max_workers=3) as pool:
        arm_check = pool.submit(check_arm)
        cost_check = pool.submit(check_cost)
        quota_check = pool.submit(readback["capacity"], sub, seconds(30), run=az, requested=CAPACITY)
        arm_check.result()
        posted, period, raw_cost = cost_check.result()
        quota = quota_check.result()
    checked = now()
    require(began <= checked < bound and not os.path.lexists(intent), "enrollment was attempted or the preflight window expired")
    result = {
        "format": PREFLIGHT, "deploymentAuthorized": False,
        "waveId": wave, "subscriptionId": sub, "preparedSha256": plan_sha,
        "validationSha256": validation_sha, "commitmentsSha256": commitments_sha,
        "checkedAtUtc": checked.isoformat(), "preflightCutoffUtc": preflight_cutoff.isoformat(),
        "deploymentId": deployment, "automationAccount": account, "automationPrincipal": plan["automationPrincipal"],
        "guardSourceSha256": sha(source), "absentResourceIds": list(absent),
        "costResponseSha256": sha(raw_cost), "costQueryPeriod": period,
        "postedMtdUSD": str(posted), "additionalCommitmentsUSD": str(additional), "committedMtdUSD": str(posted + additional),
        "guardReserveUSD": str(reserve),
        "regionalQuota": quota, "whatIf": what_if,
    }
    out.mkdir(mode=0o700)
    prep["write_new"](out / "posted-cost-response.json", raw_cost)
    return readback["save"](out, "preflight.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state", "validation", "commitments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prepared", "validation", "commitments"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        digest = preflight(args.state, args.prepared_sha256, args.validation, args.validation_sha256,
                           args.commitments, args.commitments_sha256, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, http.client.HTTPException,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 enrollment preflight: {error}\n")
    print(f"Neo4j enrollment preflight: sha256={digest}. No Azure resources deployed.")


if __name__ == "__main__":
    main()
