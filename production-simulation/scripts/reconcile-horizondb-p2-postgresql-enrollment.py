#!/usr/bin/env python3
"""Verify an applied successor enrollment using only Azure GETs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
prepare = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-enrollment.py"))
automation = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
preview = runpy.run_path(str(HERE / "horizondb-p2-postgresql-what-if.py"))
source_network = runpy.run_path(str(HERE / "horizondb-p2-postgresql-network.py"))
require, sha, pinned = (prepare[key] for key in ("require", "sha", "pinned"))
guard = automation["_guard"]
at = guard["timestamp"]
READERS = {Path(__file__).name, "horizondb-p2-postgresql-guard-readback.py"}


def load_plan(state, plan_sha):
    require(state.is_absolute() and state.resolve(strict=True) == state and state.is_dir()
            and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
            "Require the original, private enrollment state directory")
    raw = (state / "prepared.json").read_bytes()
    original_sha = sha(raw)
    plan = json.loads(raw)
    require(plan["format"] == "agefreighter-postgresql-p2-prepared-v2" and plan["live"] is False,
            "Not a pinned offline preparation receipt")
    tools = plan["toolSha256"]
    require(tools.keys() == prepare["TOOLS"], "Incomplete pinned enrollment tools")
    if plan_sha != original_sha:
        # A reviewed reader-only correction may reconcile an already attempted enrollment without
        # rewriting the original plan or becoming an authorization to replay enrollment.
        review = json.loads(pinned(state / "enrollment-reader-review.json", plan_sha))
        require(review["format"] == "agefreighter-postgresql-p2-enrollment-reader-review-v1"
                and review["preparedSha256"] == original_sha and review["waveId"] == plan["waveId"]
                and review["stateDir"] == str(state) and review["readersSha256"].keys() == READERS,
                "Reader review changes more than the exact original enrollment readers")
        intent = json.loads(pinned(state / "enrollment-apply-intent.json", review["originalApplyIntentSha256"]))
        require(intent["preparedSha256"] == original_sha, "Reader review requires the original durable apply intent")
        for name, pair in review["readersSha256"].items():
            require(pair["original"] == tools[name] and pair["original"] != pair["corrected"],
                    "Reader review does not name both original and corrected bytes")
            tools[name] = pair["corrected"]
    for name, digest in tools.items():
        pinned(HERE / name, digest)
    costs = plan["costEvidenceSha256"]
    require(costs.keys() == prepare["COST_FILES"], "Incomplete pinned cost evidence")
    for name, digest in costs.items():
        pinned(state / name, digest)
    return plan


def save(state, name, result):
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    prepare["write_new"](state / name, data)
    fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha(data)


def reconcile(state, plan_sha, *, now=automation["_utc"], read_token=automation["_transport"]["read_arm_token"],
              get=automation["_get"]):
    plan = load_plan(state, plan_sha)
    require(not (state / "live-enrollment.json").exists(), "Enrollment readback is already recorded")
    settings = plan["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    sub, wave = (settings[key] for key in ("subscriptionId", "waveId"))
    account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    start = at(settings["startedAtUtc"])
    deadline, = {at(lane["deadlineUtc"]) for lane, _ in lanes}
    expires = deadline + timedelta(hours=4)
    scopes = [scope for _, scope in lanes]
    digest = guard["settings_sha256"](settings)
    runbook = f"EnforceP2-{wave}-{digest[:16]}"
    expected_guard = plan["guard"]
    schedules = prepare["schedule_plan"](account, wave, runbook, start, deadline)
    require(plan["subscriptionId"] == sub and plan["waveId"] == wave and plan["accountId"] == account
            and plan["schedules"] == schedules and expected_guard["guardConfigSha256"] == digest
            and expected_guard["runbook"] == runbook and expected_guard["enrolledDeletionScopes"] == scopes
            and at(plan["firstScheduledUtc"]) == start and at(plan["expiresUtc"]) == expires
            and [(lane["source"], lane["targetMajor"]) for lane, _ in lanes] == [("postgresql", 17), ("postgresql", 18)]
            and preview["is_uuid"](plan["principal"]), "Prepared control-plane scope differs from the exact paired lease")
    source = pinned(state / "guard.py", expected_guard["sourceSha256"])
    read_at = now()
    cutoff = min(start + timedelta(minutes=8), read_at + timedelta(minutes=2))
    require(at(plan["preparedAtUtc"]) <= read_at < cutoff and prepare["predecessor"](wave)[2] < read_at and (
        (read_at.year, read_at.month) == (start.year, start.month)), "Outside the original enrollment window")
    token, token_expires = read_token(sub, min(8, (cutoff - read_at).total_seconds()))
    require(token_expires > cutoff, "ARM token cannot cover enrollment readback")

    def read(path, version="2024-10-23", *, raw=False):
        timeout = min(8, (cutoff - now()).total_seconds())
        require(timeout > 0, "Enrollment readback cutoff expired")
        value = get(token, path + "?api-version=" + version, timeout)
        require(now() < cutoff, "Enrollment readback cutoff expired")
        return value if raw else json.loads(value)

    def resource(path, version="2024-10-23"):
        value = read(path, version)
        require(value["id"].lower() == path.lower(), "Readback returned a different resource: " + path)
        return value

    principal = plan["principal"]
    account_state = resource(account)
    require(account_state["location"] == "japaneast"
            and account_state["identity"]["principalId"].lower() == principal, "Retained Automation principal changed")
    rb = account + "/runbooks/" + runbook
    require(resource(rb)["properties"]["state"] == "Published", "Exact runbook is not published")
    published = read(rb + "/content", raw=True)
    require(published in (source, source.removesuffix(b"\n")), "Published runbook content differs from pinned source")

    for entry in schedules:
        schedule = resource(entry["schedule"])["properties"]
        link = resource(entry["link"])["properties"]
        want = entry["linkBody"]["properties"]
        require(schedule["isEnabled"] is True and schedule["frequency"] == "Hour" and schedule["interval"] == 1
                and schedule.get("timeZone") in automation["UTC_SCHEDULE_ZONES"]
                and at(schedule["startTime"]) == at(entry["startUtc"])
                and at(schedule["expiryTime"]) == expires
                and link["schedule"]["name"] == want["schedule"]["name"] and link["runbook"]["name"] == runbook
                and not link.get("parameters") and not link.get("runOn"), "Guard schedule or runbook link differs from the exact lease")

    for lane, scope in lanes:
        group = resource(scope, guard["RESOURCE_API"])
        guard["verify_p2_group"](group, lane)
        require(group["location"] == "japaneast" and group["tags"]["qualificationLease"] == lane["leaseId"]
                and group["tags"].get("CostControl") == "Ignore" and group["properties"]["provisioningState"] == "Succeeded",
                "Disposable group differs from the exact lease")
        role_id, expected = preview["role"](scope, account, "horizon-p2-lease-guard", f"/subscriptions/{sub}", preview["GUARD_ROLE"])
        role = resource(role_id, "2022-04-01")["properties"]
        require(role["scope"].lower() == scope.lower() and role["principalId"].lower() == principal
                and role["roleDefinitionId"].lower() == expected["properties"]["roleDefinitionId"].lower(),
                "Disposable group guard role differs from the exact principal or scope")
        listing = read(scope + "/resources", guard["RESOURCE_API"])
        require(listing["value"] == [] and not listing.get("nextLink"), "Lane is not verifiably empty before worker admission")

    result = {
        "preparedSha256": plan_sha, "verifiedAtUtc": now().isoformat(),
        "settings": settings, "principal": principal,
        "guard": {**expected_guard, "publishedSourceSha256": sha(published)},
        "firstScheduledUtc": plan["firstScheduledUtc"], "expiresUtc": plan["expiresUtc"],
        "schedules": [{key: entry[key] for key in ("schedule", "link", "startUtc")} for entry in schedules],
    }
    raw = json.dumps(result).encode()
    automation["GuardReadback"](raw, sha(raw), plan["approvedProjectedMtdUSD"])
    return save(state, "live-enrollment.json", result)


def capacity(subscription, timeout, *, run=subprocess.check_output, requested=None):
    if requested is None:
        requested = {"cores": 48, "standardDDSv5Family": 16, "standardEBDSv5Family": 32}
    scope = f"/subscriptions/{subscription}/providers/Microsoft.Compute/locations/japaneast"

    def fetch(args, prop):
        blob = run(["az", "quota", *args, "--scope", scope, "--only-show-errors", "-o", "json"], timeout=timeout)
        document = json.loads(blob)
        require(isinstance(document, list), "Expected a complete regional quota response")
        counters = {}
        for item in document:
            name = item["name"]
            if name in requested:
                value = item["properties"][prop]["value"]
                require(name not in counters and type(value) is int and value >= 0, "Invalid or duplicate quota value")
                counters[name] = value
        require(counters.keys() == requested.keys(), "Incomplete VM quota or usage response")
        return counters

    with ThreadPoolExecutor(max_workers=2) as pool:
        limits = pool.submit(fetch, ("list",), "limit")
        usage = pool.submit(fetch, ("usage", "list"), "usages")
        maximum, used = limits.result(), usage.result()
    require(all(used[name] + needed <= maximum[name] for name, needed in requested.items()),
            "Insufficient Japan East quota for both reviewed source and loader pairs")
    return {"limit": maximum, "used": used, "requested": requested}


def worker_reviews(state, plan_sha, enrollment_sha, *, now=automation["_utc"],
                   read_token=automation["_transport"]["read_arm_token"], get=automation["_get"]):
    """Pin Ignore IDs from an independent retained-group inventory, not from What-if."""
    plan = load_plan(state, plan_sha)
    raw = pinned(state / "live-enrollment.json", enrollment_sha)
    live = json.loads(raw)
    require(live["preparedSha256"] == plan_sha and live["settings"] == plan["settings"]
            and live["principal"] == plan["principal"] and live["guard"]["sourceSha256"] == plan["guard"]["sourceSha256"],
            "Worker review requires the exact reread enrollment")
    gate = automation["GuardReadback"](raw, enrollment_sha, plan["approvedProjectedMtdUSD"])
    out = state / "worker-reviews"
    initial = now()
    bound = min(gate.started + timedelta(minutes=2), initial + timedelta(seconds=30))
    require(at(live["verifiedAtUtc"]) <= initial < bound and not out.exists(),
            "Worker reviews are already recorded or outside the original review window")

    def seconds():
        remaining = min(8, (bound - now()).total_seconds())
        require(remaining > 0, "Original worker inventory review window expired")
        return remaining

    token, expires = read_token(gate.sub, seconds())
    require(expires > bound, "ARM token cannot cover the worker inventory")
    retained, lanes = guard["validate_p2_wave"](plan["settings"])
    path = retained + "/resources?api-version=" + guard["RESOURCE_API"]
    response = json.loads(get(token, path, seconds()))
    require(not (response.get("nextLink") or response.get("@odata.nextLink")), "Retained group inventory is incomplete")
    rows = response["value"]
    ids = {row["id"].lower(): row["id"] for row in rows}
    require(len(ids) == len(rows) and all(rid.startswith(retained.lower() + "/providers/") and not any(
        char in rid for char in ("?", "#")) for rid in ids), "Retained inventory contains duplicate or foreign IDs")
    vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    published = plan["accountId"] + "/runbooks/" + plan["guard"]["runbook"]
    require({vnet.lower(), published.lower()} <= ids.keys()
            and not any(rid.lower() in ids for rid in plan["sourceSubnetIds"]),
            "Retained inventory does not include the new guard or the expected subnet baseline")
    scopes = [scope for _, scope in lanes]
    specs = {"subnets": prepare["initial_review"](plan, "subnets", (ids[key] for key in sorted(ids))),
             "workers": prepare["initial_review"](plan, "workers", scopes)}
    seconds()
    out.mkdir(mode=0o700)
    hashes = {stage: save(out, f"{stage}-review.json", spec) for stage, spec in specs.items()}
    return save(out, "review-inputs.json", {
        "preparedSha256": plan_sha, "enrollmentSha256": enrollment_sha, "checkedAtUtc": now().isoformat(),
        "subscriptionId": gate.sub, "waveId": gate.wave, "retainedScope": retained, "reviewsSha256": hashes,
    })


def admit_workers(state, plan_sha, enrollment_sha, *, now=automation["_utc"], check_capacity=capacity,
                  guard_readback=automation["GuardReadback"]):
    plan = load_plan(state, plan_sha)
    require(not (state / "workers-read-admission.json").exists(), "Worker admission already recorded")
    raw = pinned(state / "live-enrollment.json", enrollment_sha)
    enrollment = json.loads(raw)
    require(enrollment["preparedSha256"] == plan_sha and enrollment["settings"] == plan["settings"]
            and enrollment["principal"] == plan["principal"] and enrollment["guard"]["sourceSha256"] == plan["guard"]["sourceSha256"],
            "Live enrollment differs from pinned preparation")
    gate = guard_readback(raw, enrollment_sha, plan["approvedProjectedMtdUSD"], now=now)
    bound = gate.started + timedelta(minutes=8)
    seen = now()
    require(gate.started <= seen < bound, "Outside the original eight-minute worker admission window")
    require(len(gate.scopes) == 2 and {lane["targetMajor"] for lane in gate.scopes.values()} == {17, 18},
            "Worker admission requires both PostgreSQL lanes")
    scope, = (scope for scope, lane in gate.scopes.items() if lane["targetMajor"] == 17)
    lane = SimpleNamespace(
        loader=scope + f"/providers/Microsoft.Compute/virtualMachines/afhp2-{gate.wave}-postgresql-pg17",
        lease_id=gate.scopes[scope]["leaseId"], guard_sha=gate.digest, start=gate.started, deadline=gate.deadline,
    )
    remaining = gate.deadline - bound
    with ThreadPoolExecutor(max_workers=2) as pool:
        checked_quota = pool.submit(check_capacity, gate.sub, min(30, (bound - seen).total_seconds()))
        scheduled = pool.submit(gate, lane, remaining)
        quota, retained = checked_quota.result(), scheduled.result()
    checked = now()
    require(checked < bound, "Worker admission window expired during live reads")
    return save(state, "workers-read-admission.json", {
        "preparedSha256": plan_sha, "enrollmentSha256": enrollment_sha, "waveId": gate.wave,
        "checkedAtUtc": checked.isoformat(), "expiresUtc": min(bound, checked + timedelta(minutes=2)).isoformat(),
        "scheduledGuard": retained, "regionalQuota": quota, "deployed": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--admit-workers", action="store_true", help="read scheduled retain and VM quota; never deploy resources")
    mode.add_argument("--prepare-worker-reviews", action="store_true", help="record independently inventoried exact reviews; no deployment")
    parser.add_argument("--enrollment-sha256")
    args = parser.parse_args()
    if (args.admit_workers or args.prepare_worker_reviews) != bool(args.enrollment_sha256):
        parser.error("Worker modes require --enrollment-sha256, which is not used in enrollment readback")
    try:
        if args.prepare_worker_reviews:
            digest = worker_reviews(args.state_dir, args.prepared_sha256, args.enrollment_sha256)
            print(f"Worker and subnet review inputs recorded: sha256={digest}. No resources deployed.")
            return
        if args.admit_workers:
            digest = admit_workers(args.state_dir, args.prepared_sha256, args.enrollment_sha256)
            print(f"Worker guard and quota admission verified: sha256={digest}. No resources deployed.")
            return
        digest = reconcile(args.state_dir, args.prepared_sha256)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ArithmeticError, subprocess.SubprocessError) as err:
        parser.exit(1, f"PostgreSQL enrollment/admission not verified: {err}\n")
    print(f"Live enrollment verified: sha256={digest}. Scheduled retain still required before workers.")


if __name__ == "__main__":
    main()
