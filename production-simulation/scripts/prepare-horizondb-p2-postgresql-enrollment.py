#!/usr/bin/env python3
"""Prepare an exact PostgreSQL successor. Never contact Azure or authorize deployment."""

import argparse
import base64
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import uuid


HERE = Path(__file__).resolve().parent
W04 = ("20261127-w04", "2026-11-27T01:58:00+00:00")
W01 = ("20261128-w01", "2026-11-28T01:45:00+00:00")
W01_RETRY = ("20261129-w01", "2026-11-29T05:10:00+00:00")
W01_FOLLOWUP = ("20261130-w01", "2026-11-30T00:55:00+00:00")
SOURCE_SUBMIT_RUNWAY = timedelta(hours=14)
SOURCE_PAIR_INTENT = "source-pair-apply-intent.json"
GUARD = "horizondb-scale-guard.py"
RENDER = "horizondb-p2-render-guard.py"
WHAT_IF = "horizondb-p2-postgresql-what-if.py"
COST = "horizondb-p2-postgresql-cost.py"
COST_FILES = {"posted-cost.json", "cost-commitments.json"}
TOOLS = {
    Path(__file__).name, GUARD, RENDER, WHAT_IF, COST,
    "apply-horizondb-p2-postgresql-enrollment.py", "reconcile-horizondb-p2-postgresql-enrollment.py",
    "horizondb-p2-postgresql-guard-readback.py", "horizondb-p2-postgresql-marker-transport.py",
    "horizondb-p2-postgresql-restart-evidence.py", "horizondb-p2-postgresql-network.py",
    "validate-horizondb-p2-postgresql-stage.py",
}
TEMPLATES = {"wave.arm.json", "subnets.arm.json", "source.arm.json"}
PARAMETERS_SCHEMA = "https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f"{path.name}: does not match the reviewed SHA-256")
    return raw


def predecessor(wave):
    require(wave in (W01[0], W01_RETRY[0]) or wave > W01_RETRY[0], "Cannot enroll an older PostgreSQL wave")
    history = {W01[0]: W04, W01_RETRY[0]: W01, W01_FOLLOWUP[0]: W01_RETRY}
    prior, started = history.get(wave, W01_FOLLOWUP if wave > W01_FOLLOWUP[0] else W01_RETRY)
    deadline = datetime.fromisoformat(started) + timedelta(hours=16)
    return prior, started, deadline


def predecessor_inventory(sub, preserved, wave):
    prior, started, _ = predecessor(wave)
    groups, inventory = [], {}
    for major in (17, 18):
        group = f"/subscriptions/{sub}/resourceGroups/rg-agefreighter-horizon-p2-{prior}-postgresql-pg{major}"
        groups.append(group)
        name = f"afhp2-{prior}-postgresql-pg{major}"
        compute = group + "/providers/Microsoft.Compute"
        for vm in (name, name + "-source"):
            disk = compute + f"/disks/{vm}-os"
            suffix = sha((started + disk.lower()).encode())[:16]
            snapshot = preserved + f"/providers/Microsoft.Compute/snapshots/afhs-20261118-{suffix}"
            inventory[snapshot] = {"diskId": disk, "vmId": compute + "/virtualMachines/" + vm}
    vnet = preserved + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    return groups, [vnet + f"/subnets/p2-postgres-pg{major}" for major in (17, 18)], inventory


def physical_id(value):
    require(isinstance(value, str), "Missing physical OS disk UUID")
    parsed = uuid.UUID(value)
    require(str(parsed) == value.lower() and parsed.int != 0, "Invalid physical OS disk UUID")
    return str(parsed)


def predecessor_evidence(retirement_raw, provenance_raw, sub, retained, at, now, *, wave):
    retirement, provenance = json.loads(retirement_raw), json.loads(provenance_raw)
    prior, started, deadline = predecessor(wave)
    groups, subnets, inventory = predecessor_inventory(sub, retained, wave)
    retired_at = at(retirement["verifiedAtUtc"])
    require(retirement.get("groupsAndWritersAbsent") == groups and retirement.get("sourceSubnetsAbsent") == subnets
            and retirement.get("privateSnapshots") == sorted(inventory) and retirement.get("retainedNetworkUnchanged") is True
            and deadline <= retired_at <= now,
            f"{prior} retirement lacks exact groups, source subnets, or four private snapshots")
    if prior == W04[0]:
        require(provenance["format"] == "w04-physical-snapshot-provenance-v1"
                and provenance["independentRetirementSha256"] == sha(retirement_raw)
                and re.fullmatch(r"[a-f0-9]{64}", provenance["preCutoffDiskProvenanceSha256"])
                and retired_at <= at(provenance["verifiedAtUtc"]) <= now,
                "w04 physical snapshot proof does not bind the independent retirement")
        rows = provenance["snapshots"]
    else:
        require(retirement.get("waveId") == prior and retirement.get("sourceNeverSubmitted") is False
                and provenance.get("sourceNeverSubmitted") is False
                and retirement.get("frozenSha256") == sha(provenance_raw)
                and retirement["approvalSha256"] == provenance["approvalSha256"]
                and re.fullmatch(r"[a-f0-9]{64}", provenance["approvalSha256"])
                and at(started) <= at(provenance["observedAtUtc"]) < deadline,
                f"{prior} physical snapshot proof does not bind the independent retirement and original full freeze")
        rows = ({"snapshotId": row["snapshot"], "diskId": row["disk"], "vmId": row["vm"],
                 "diskUniqueId": row["diskUniqueId"]} for row in provenance["osDisks"])
    snapshots = {}
    for row in rows:
        sid = row["snapshotId"]
        require(sid in inventory and sid not in snapshots
                and {key: row.get(key) for key in ("diskId", "vmId")} == inventory[sid],
                f"{prior} physical snapshot proof has an unexpected disk, VM or snapshot")
        snapshots[sid] = {**inventory[sid], "diskUniqueId": physical_id(row.get("diskUniqueId"))}
    require(snapshots.keys() == inventory.keys() and len({row["diskUniqueId"] for row in snapshots.values()}) == 4,
            f"{prior} physical snapshot proof must cover four distinct original OS disks")
    return groups, subnets, snapshots


def schedule_plan(account, wave, runbook, start, deadline, *, source="postgresql"):
    require(source == "postgresql" or (source, wave) == ("neo4j44", "20261202-w01"),
            "Schedules must preserve the reviewed PostgreSQL or Neo4j 4.4 clean wave scope")
    expiry = deadline + timedelta(hours=4)
    entries = []
    for slot in range(4):
        label = f"p2-{wave}-{source}-q{slot}"
        path = account + "/schedules/" + label
        link = account + "/jobSchedules/" + str(uuid.uuid5(uuid.NAMESPACE_URL, path + "/" + runbook))
        tick = (start + timedelta(minutes=15 * slot)).isoformat()
        entries.append({
            "schedule": path, "link": link, "startUtc": tick,
            "scheduleBody": {"properties": {"startTime": tick, "expiryTime": expiry.isoformat(),
                                            "timeZone": "UTC", "frequency": "Hour", "interval": 1, "isEnabled": True}},
            "linkBody": {"properties": {"runbook": {"name": runbook}, "schedule": {"name": label}, "parameters": {}}},
        })
    return entries


def parameters(values):
    return {"$schema": PARAMETERS_SCHEMA, "contentVersion": "1.0.0.0",
            "parameters": {key: {"value": value} for key, value in values.items()}}


def write_new(path, raw):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def initial_review(plan, stage, ignored=()):
    require(stage in {"enroll", "subnets", "workers"}, "Invalid bootstrap preview stage")
    lanes = plan["settings"]["lanes"]
    names = {"enroll": "wave.arm.json", "subnets": "subnets.arm.json", "workers": "wave.arm.json"}
    return {
        "format": "agefreighter-postgresql-p2-preview-v1", "stage": stage,
        "subscriptionId": plan["subscriptionId"], "waveId": plan["waveId"],
        "fallbackShutdownTime": datetime.fromisoformat(lanes[0]["deadlineUtc"]).astimezone(timezone.utc).strftime("%H%M"),
        "templateSha256": plan["compiledTemplateSha256"][names[stage]],
        "parametersSha256": plan["parametersSha256"][stage + ".parameters.json"],
        "lanes": [{"major": lane["targetMajor"], "lease_id": lane["leaseId"]} for lane in lanes],
        "ignoredResourceIds": list(ignored),
        **({"automationPrincipal": plan["principal"]} if stage == "enroll" else {}),
    }


def prepare(proposal_path, proposal_sha, retirement_path, provenance_path, templates, output, *,
            posted_cost_path, commitments_path, now=None, here=HERE):
    now = datetime.now(timezone.utc) if now is None else now
    proposal = json.loads(pinned(proposal_path, proposal_sha))
    require(proposal["format"] == "agefreighter-postgresql-p2-enrollment-v2" and proposal["region"] == "japaneast"
            and proposal["stageSourceSubnets"] is True and proposal["allowApprovedNatFallback"] is True
            and proposal["postgresqlAutoStopException"] is True and proposal["stateDir"] == str(output),
            "Proposal does not bind the exact continued PostgreSQL scope")
    require(output.is_absolute() and output == output.resolve() and not output.exists()
            and output.parent.is_dir(), "Enrollment state must be a new canonical directory")
    pins = proposal["artifactsSha256"]
    require(pins.keys() == TOOLS | TEMPLATES, "Proposal must pin the enrollment tools and all three compiled ARM templates")
    for name in TOOLS:
        pinned(here / name, pins[name])
    compiled = {name: pinned(templates / name, pins[name]) for name in TEMPLATES}

    guard = runpy.run_path(str(here / GUARD))
    settings = proposal["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    start = guard["timestamp"](settings["startedAtUtc"])
    deadline, = {guard["timestamp"](lane["deadlineUtc"]) for lane, _ in lanes}
    wave, sub = settings["waveId"], settings["subscriptionId"]
    jst = timezone(timedelta(hours=9))
    expiry = deadline + timedelta(hours=4)
    require(settings["date"] == "20261118" and [(lane["source"], lane["targetMajor"]) for lane, _ in lanes]
            == [("postgresql", 17), ("postgresql", 18)] and start > predecessor(wave)[2]
            and str(uuid.UUID(sub)) == sub and all(
                original["leaseId"] == normalized["leaseId"]
                for original, (normalized, _) in zip(settings["lanes"], lanes, strict=True))
            and wave[:8] == start.astimezone(jst).strftime("%Y%m%d")
            and deadline - start == timedelta(hours=16) and start.second == start.microsecond == 0
            and start - now > timedelta(minutes=15)
            and (expiry.year, expiry.month) == (start.year, start.month),
            "The exact paired 16-hour schedule or enrollment lead time is invalid")

    retirement = pinned(retirement_path, proposal["predecessorRetirementSha256"])
    provenance = pinned(provenance_path, proposal["predecessorPhysicalSnapshotsSha256"])
    _, source_subnets, _ = predecessor_evidence(retirement, provenance, sub, retained, guard["timestamp"], now, wave=wave)

    book = proposal["cost"]
    quoted_at = guard["timestamp"](book["checkedAtUtc"])
    cap = guard["p2_monthly_limit"](settings)
    allow_empty = guard["p2_estimate_if_empty"](settings)
    costs = runpy.run_path(str(here / COST))
    amount = costs["amount"]
    baseline, lag = (amount(settings[key]) for key in ("baselineCostUSD", "lagReserveUSD"))
    committed, approved = (amount(book[key]) for key in ("committedMtdUSD", "approvedProjectedMtdUSD"))
    posted = None if allow_empty and book["postedMtdUSD"] is None else amount(book["postedMtdUSD"])
    cost_hashes = book["evidenceSha256"]
    require(cost_hashes.keys() == COST_FILES, "Cost envelope must pin both independently reviewed cost inputs")
    cost_evidence = {name: pinned(path, cost_hashes[name]) for name, path in (
        ("posted-cost.json", posted_cost_path), ("cost-commitments.json", commitments_path),
    )}
    posted_actual, posted_requested, posted_at = costs["posted_proof"](
        cost_evidence["posted-cost.json"], sub, wave, now, allow_empty=allow_empty)
    additional = costs["commitment_total"](cost_evidence["cost-commitments.json"], cost_hashes["posted-cost.json"],
                                            posted_at, sub, wave, now)
    rates = [(amount(lane["maxHourlyUSD"]), amount(lane["deletionReserveUSD"])) for lane, _ in lanes]
    forecast = baseline + lag + sum(Decimal("16.5") * rate + reserve for rate, reserve in rates)
    require(quoted_at == posted_at and posted == posted_actual
            and committed == (additional if posted_actual is None else posted_actual + additional)
            and (not allow_empty or additional > 0)
            and baseline >= committed and lag >= 150
            and all(rate >= 10 and reserve >= 30 for rate, reserve in rates)
            and max(forecast, baseline + 475) <= approved < cap,
            "No fresh approved same-month cost envelope for both lanes")

    principal = proposal["automationPrincipal"]
    require(isinstance(principal, str) and str(uuid.UUID(principal)) == principal, "Invalid retained Automation principal")
    public_key = proposal["sshPublicKey"]
    require(isinstance(public_key, str) and re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]+={0,2}(?: [ -~]*)?", public_key),
            "Use the reviewed Ed25519 public key")
    key_data = base64.b64decode(public_key.split(" ")[1], validate=True)
    require(len(key_data) == 51 and key_data.startswith(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"),
            "Use the reviewed Ed25519 public key")
    values = {"source": "postgresql", "wave": wave, "sshPublicKey": public_key,
              "fallbackShutdownTime": deadline.strftime("%H%M"), "postgresqlAutoStopException": True,
              **{f"pg{lane['targetMajor']}LeaseId": lane["leaseId"] for lane, _ in lanes}}
    generated = {
        f"{stage}.parameters.json": parameters({**values, "stage": stage, "allowApprovedNatFallback": stage == "writers"})
        for stage in ("enroll", "workers", "writers")
    }
    generated["subnets.parameters.json"] = parameters({})
    generated["guard.settings.json"] = settings
    account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    output.mkdir(mode=0o700)
    for name, raw in compiled.items():
        write_new(output / name, raw)
    write_new(output / "predecessor-retirement.json", retirement)
    write_new(output / "predecessor-physical-snapshots.json", provenance)
    for name, raw in cost_evidence.items():
        write_new(output / name, raw)
    hashes = {}
    for name, payload in generated.items():
        raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
        write_new(output / name, raw)
        hashes[name] = sha(raw)
    rendered = runpy.run_path(str(here / RENDER))["render"](output / "guard.settings.json", output / "guard.py")
    schedule = schedule_plan(account, wave, rendered["runbook"], start, deadline)
    plan = {
        "format": "agefreighter-postgresql-p2-prepared-v2", "live": False,
        "proposalSha256": proposal_sha, "preparedAtUtc": now.isoformat(),
        "retirementSha256": proposal["predecessorRetirementSha256"], "subscriptionId": sub, "waveId": wave,
        "physicalSnapshotsSha256": proposal["predecessorPhysicalSnapshotsSha256"],
        "settings": settings, "principal": principal, "accountId": account, "guard": rendered,
        "firstScheduledUtc": start.isoformat(), "expiresUtc": expiry.isoformat(), "schedules": schedule,
        "sourceSubnetIds": source_subnets, "forecastMtdUSD": str(forecast), "approvedProjectedMtdUSD": str(approved),
        "postedCostRequestedAtUtc": posted_requested.isoformat(), "additionalCommitmentsUSD": str(additional),
        "costEvidenceSha256": cost_hashes,
        "parametersSha256": hashes, "compiledTemplateSha256": {name: pins[name] for name in sorted(TEMPLATES)},
        "toolSha256": {name: pins[name] for name in sorted(TOOLS)},
    }
    spec = (json.dumps(initial_review(plan, "enroll"), indent=2) + "\n").encode()
    write_new(output / "enroll-review.json", spec)
    plan["enrollReviewSha256"] = sha(spec)
    write_new(output / "prepared.json", (json.dumps(plan, indent=2) + "\n").encode())
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("proposal", "retirement", "physical-snapshots", "templates", "state-dir", "posted-cost", "cost-commitments"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--proposal-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        plan = prepare(args.proposal, args.proposal_sha256, args.retirement, args.physical_snapshots,
                       args.templates, args.state_dir, posted_cost_path=args.posted_cost,
                       commitments_path=args.cost_commitments)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as err:
        parser.exit(1, f"PostgreSQL enrollment not prepared: {err}\n")
    print(f"{plan['waveId']}: prepared pinned enrollment only; no Azure requests")


if __name__ == "__main__":
    main()
