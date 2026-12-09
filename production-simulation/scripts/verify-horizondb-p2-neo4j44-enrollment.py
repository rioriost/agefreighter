#!/usr/bin/env python3
"""Verify the exact Neo4j clean guard and empty groups before any billable stage."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import uuid


HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
automation = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
guard = prep["guard"]
require, sha, pinned, write_new = (prep[name] for name in ("require", "sha", "pinned", "write_new"))
CONTRIBUTOR = "b24988ac-6180-42a0-ab88-20f7382dd24c"


def empty_groups(lanes, account, subscription, principal, read):
    roles = []
    for lane, scope in lanes:
        group = read(scope, "?api-version=2022-09-01")
        require(group["id"].lower() == scope.lower() and group["location"] == "japaneast"
                and group["tags"]["qualificationLease"] == lane["leaseId"]
                and not any(k.lower() == "costcontrol" for k in group["tags"])
                and group["properties"]["provisioningState"] == "Succeeded",
                "group differs from the original clean scope or applies an unapproved AutoStop exception")
        guard["verify_p2_group"](group, lane)
        resources = read(scope + "/resources", "?api-version=2022-09-01")
        require(resources["value"] == [] and not (resources.get("nextLink") or resources.get("@odata.nextLink")),
                "guard must precede all billable lane resources")
        assignments = read(scope + "/providers/Microsoft.Authorization/roleAssignments",
                           "?api-version=2022-04-01&%24filter=atScope%28%29")
        require(not (assignments.get("nextLink") or assignments.get("@odata.nextLink")), "incomplete scoped guard role inventory")
        expected = f"/subscriptions/{subscription}/providers/Microsoft.Authorization/roleDefinitions/{CONTRIBUTOR}"
        direct = [item for item in assignments["value"] if item["properties"]["scope"].lower() == scope.lower()
                  and item["properties"]["principalId"].lower() == principal]
        role_id, _ = prep["preview"]["role"](scope, account, "horizon-p2-lease-guard", "/subscriptions/" + subscription, CONTRIBUTOR)
        require(len(direct) == 1 and direct[0]["id"].lower() == role_id.lower()
                and direct[0]["properties"]["roleDefinitionId"].lower() == expected.lower()
                and direct[0]["properties"]["principalType"] == "ServicePrincipal",
                "retained Automation identity lacks the exact lane-scoped retirement role")
        roles.append(role_id)
    return roles


def verify(state, prepared_sha, *, enrollment_sha=None, now=automation["_utc"], get=automation["_get"],
           read_token=automation["_transport"]["read_arm_token"]):
    plan = json.loads(pinned(state / "prepared.json", prepared_sha))
    live = json.loads(pinned(state / "live-enrollment.json", enrollment_sha)) if enrollment_sha is not None else None
    require(plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and plan["live"] is False
            and plan["source"] == "neo4j44", "expected the pinned offline Neo4j clean enrollment")
    pinned(Path(__file__), plan["verifierSha256"])
    settings, receipt = plan["settings"], plan["guard"]
    preserved, lanes = guard["validate_p2_wave"](settings)
    require(settings["waveId"] == guard["P2_NEO4J44_CLEAN_WAVE"], "not the approved clean wave")
    account = preserved + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    require(plan["automationAccount"] == account, "unexpected Automation account")
    started = guard["timestamp"](settings["startedAtUtc"])
    deadline, = {guard["timestamp"](lane["deadlineUtc"]) for lane, _ in lanes}
    last_prelaunch = deadline - prep["CLEAN_RUNWAY"]
    current = now()
    cutoff = min(current + timedelta(minutes=2), last_prelaunch)
    require(guard["timestamp"](plan["lastPrelaunchUtc"]) == last_prelaunch and started <= current < cutoff,
            "verification would consume the approved prelaunch runway")
    source = pinned(state / "guard.py", receipt["sourceSha256"])
    subscription = settings["subscriptionId"]
    token, token_expires = read_token(subscription, min(8, (cutoff - current).total_seconds()))
    require(token_expires > cutoff, "ARM token cannot cover the approved enrollment check")

    def read(path, query, *, raw=False):
        timeout = min(8, (cutoff - now()).total_seconds())
        require(timeout > 0, "enrollment readback cutoff expired")
        value = get(token, path + query, timeout)
        require(now() < cutoff, "enrollment readback cutoff expired")
        return value if raw else json.loads(value)

    document = read(account, "?api-version=2024-10-23")
    require(document["id"].lower() == account.lower() and document["location"] == "japaneast"
            and "SystemAssigned" in document["identity"]["type"].split(", "),
            "retained Automation account identity differs")
    principal = str(uuid.UUID(document["identity"]["principalId"]))
    require(principal == plan["automationPrincipal"], "retained Automation principal changed after review")
    roles = empty_groups(lanes, account, subscription, principal, read)

    published_path = account + "/runbooks/" + receipt["runbook"] + "/content"
    published = read(published_path, "?api-version=2024-10-23", raw=True)
    require(published in (source, source.removesuffix(b"\n")), "published guard content differs from the sealed runbook")
    enrollment = {"settings": settings, "firstScheduledUtc": plan["firstScheduledUtc"], "expiresUtc": plan["expiresUtc"],
                  "schedules": plan["schedules"], "guard": {**receipt, "publishedSourceSha256": sha(published)}}
    encoded = prep["json_bytes"](enrollment)
    gate = automation["GuardReadback"](
        encoded, sha(encoded), plan["approvedProjectedMtdUSD"], source="neo4j44", now=now,
        read_token=lambda sub, _seconds: (token, token_expires) if sub == subscription else ("", current),
        get=get,
    )
    lane, scope = lanes[0]
    witness = SimpleNamespace(
        loader=f"{scope}/providers/Microsoft.Compute/virtualMachines/afhp2-{settings['waveId']}-neo4j44-pg17",
        start=started, deadline=deadline, lease_id=lane["leaseId"], guard_sha=receipt["guardConfigSha256"],
    )
    checked = gate(witness, prep["CLEAN_RUNWAY"])
    result = {**enrollment, "format": "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1", "live": True,
              "preparedSha256": prepared_sha, "principal": principal, "scopedRoleAssignmentIds": roles,
              "latestScheduledRetain": checked, "checkedAtUtc": now().isoformat()}
    if live is None:
        return result
    times = (guard["timestamp"](live["checkedAtUtc"]), guard["timestamp"](result["checkedAtUtc"]))
    require({k: v for k, v in live.items() if k not in ("checkedAtUtc", "latestScheduledRetain")}
            == {k: v for k, v in result.items() if k not in ("checkedAtUtc", "latestScheduledRetain")}
            and started <= times[0] <= times[1] < last_prelaunch,
            "worker review requires the same original empty enrollment")
    return worker_reviews(state, plan, prepared_sha, enrollment_sha, preserved, lanes, read, now, checked)


def worker_reviews(state, plan, prepared_sha, enrollment_sha, retained, lanes, read, now, checked):
    """Derive Ignore allowlists independently of Azure What-if."""
    inventory = read(retained + "/resources", "?api-version=2022-09-01")
    inventory_ids = prep["inventory_ids"](retained, inventory)
    ids = {rid.lower() for rid in inventory_ids}
    vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    network = read(vnet, "?api-version=2024-07-01")
    require(network["id"].lower() == vnet.lower() and vnet.lower() in ids
            and network["properties"]["provisioningState"] == "Succeeded", "retained network differs from the inventory")
    absent = {f"{vnet}/subnets/p2-neo4j44-pg{lane['targetMajor']}".lower() for lane, _ in lanes}
    actual_subnets = {row["id"].lower() for row in network["properties"]["subnets"]}
    require(absent == {path.lower() for path in plan["sourceSubnets"].values()}
            and absent.isdisjoint(actual_subnets) and absent.isdisjoint(ids),
            "a proposed source subnet already exists or differs from the sealed plan")
    substitutions = {"subnets": inventory_ids, "workers": [scope for _, scope in lanes]}
    reviews = {}
    for stage, allowed in substitutions.items():
        name = f"{stage}.review.json"
        initial = json.loads(pinned(state / name, plan["artifactSha256"][name]))
        require(initial["stage"] == stage and initial["ignoredResourceIds"] == [],
                "offline worker review must not supply its own Ignore list")
        reviews[name] = {**initial, "ignoredResourceIds": allowed}
    receipt = {"format": "agefreighter-horizondb-p2-neo4j44-worker-reviews-v1", "preparedSha256": prepared_sha,
               "enrollmentSha256": enrollment_sha, "checkedAtUtc": now().isoformat(), "latestScheduledRetain": checked,
               "retainedVnetId": vnet, "reviewsSha256": {name: sha(prep["json_bytes"](body)) for name, body in reviews.items()}}
    return receipt, reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--worker-reviews", metavar="ENROLLMENT_SHA256",
                        help="read back the current empty lanes and pin fresh subnet and worker preview inputs")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "verification state must be private and operator-owned")
        if args.worker_reviews is not None:
            output = state / "worker-reviews"
            require(not os.path.lexists(output), "preserve the existing worker review inputs")
            receipt, reviews = verify(state, args.prepared_sha256, enrollment_sha=args.worker_reviews)
            raw = prep["json_bytes"](receipt)
            output.mkdir(mode=0o700)
            for name, review in reviews.items():
                write_new(output / name, prep["json_bytes"](review))
            write_new(output / "review-inputs.json", raw)
        else:
            raw = prep["json_bytes"](verify(state, args.prepared_sha256))
            write_new(state / "live-enrollment.json", raw)
        print(sha(raw))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError) as error:
        parser.exit(1, f"Neo4j 4.4 enrollment verification: {error}\n")


if __name__ == "__main__":
    main()
