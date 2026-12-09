#!/usr/bin/env python3
"""Render immutable enrollment inputs for the approved Neo4j clean pair, offline only."""

import argparse
import base64
from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path
import re
import runpy
import uuid


HERE = Path(__file__).resolve().parent
common = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-enrollment.py"))
render = runpy.run_path(str(HERE / "horizondb-p2-render-guard.py"))["render"]
guard = runpy.run_path(str(HERE / "horizondb-scale-guard.py"))
preview = runpy.run_path(str(HERE / "horizondb-p2-postgresql-what-if.py"))
loader_assets = runpy.run_path(str(HERE / "horizondb-p2-neo4j44-assets.py"))
require, sha, pinned, write_new = (common[name] for name in ("require", "sha", "pinned", "write_new"))
WAVE = guard["P2_NEO4J44_CLEAN_WAVE"]
ADMINISTRATOR = "azureuser"
CLEAN_RUNWAY = timedelta(hours=9, minutes=46, seconds=30)
EXECUTION_COST_USD = 390
RESERVE_USD = 475
VALIDATION_TOOLS = (
    "validate-horizondb-p2-neo4j44-stage.py",
    "validate-horizondb-p2-postgresql-stage.py",
    "reconcile-horizondb-p2-postgresql-enrollment.py",
    "horizondb-p2-postgresql-what-if.py",
)
PREFLIGHT_TOOLS = ("check-horizondb-p2-neo4j44-enrollment.py", "horizondb-p2-postgresql-cost.py")
ENROLL_APPLY_TOOL = "apply-horizondb-p2-neo4j44-enrollment.py"
WORKERS_APPLY_TOOL = "apply-horizondb-p2-neo4j44-workers.py"
STAGING_TOOL = "review-horizondb-p2-neo4j44-staging.py"
DETACH_TOOL = "detach-horizondb-p2-neo4j44-source.py"
DETACH_API = "2025-11-01"
DETACH_RUNWAY = CLEAN_RUNWAY + timedelta(minutes=60)
DETACH_INTENT = "agefreighter-horizondb-p2-neo4j44-detach-intent-v1"
SOURCE_APPLY_TOOL = "apply-horizondb-p2-neo4j44-source.py"
SOURCE_INTENT = "agefreighter-horizondb-p2-neo4j44-source-apply-intent-v1"
WRITERS_APPLY_TOOL = "apply-horizondb-p2-neo4j44-writers.py"
WRITERS_INTENT = "agefreighter-horizondb-p2-neo4j44-writers-apply-intent-v1"
WRITERS_VERIFIED = "agefreighter-horizondb-p2-neo4j44-writers-verified-v1"
LINK_INTENT = "agefreighter-horizondb-p2-neo4j44-writer-link-apply-intent-v1"
LINK_VERIFIED = "agefreighter-horizondb-p2-neo4j44-writer-link-verified-v1"
WRITER_SETUP_TOOL = "configure-horizondb-p2-neo4j44-writer.py"
SETUP_INTENT = "agefreighter-horizondb-p2-neo4j44-writer-setup-intent-v1"
SETUP_VERIFIED = "agefreighter-horizondb-p2-neo4j44-writer-setup-verified-v1"
RETIRE_TOOL = "retire-horizondb-p2-neo4j44.py"
WORKERS_VERIFIED = "agefreighter-neo4j44-p2-workers-verified-v1"
LOADER_IDENTITY_FIELDS = {"major", "leaseId", "loaderId", "loaderVmId", "identityId",
                          "identityClientId", "identityPrincipalId", "tenantId"}
TEMPLATES = {
    "wave.arm.json": "infra/horizondb-p2-csv-wave.arm.json",
    "subnets.arm.json": "infra/horizondb-p2-postgresql-source-subnets.arm.json",
    "source.arm.json": "infra/horizondb-p2-postgresql-source.arm.json",
    "writer-link.arm.json": "infra/horizondb-p2-neo4j44-writer-link.arm.json",
    "source-bootstrap.sh": "bootstrap-horizondb-p2-neo4j44.sh",
}
SOURCE_BEFORE_TOOLS = (
    "verify-horizondb-p2-neo4j44-source-before.py", "horizondb-p2-neo4j44-source-before.py",
    "horizondb_p2_launcher.py", "run-horizondb-p2-neo4j-clean.py",
)
CLEAN_REVIEW_TOOL = "review-horizondb-p2-neo4j44-clean.py"
CLEAN_EVIDENCE_TOOLS = ("verify-horizondb-p2-neo4j44-clean.py", "horizondb-p2-neo4j44-clean-evidence.py")
COMMAND_TOOL = "dispatch-horizondb-p2-neo4j44-command.py"
COMMAND_DEPENDENCIES = (
    "horizondb-scale-guard.py", "horizondb-p2-postgresql-guard-readback.py",
    "horizondb-p2-postgresql-marker-transport.py", "horizondb-p2-postgresql-restart-evidence.py",
    "prepare-horizondb-p2-postgresql-enrollment.py",
    "horizondb-p2-neo4j44-assets.py", STAGING_TOOL,
)
TARGET_ORACLES = ("base", "append", "upsert")


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def detach_body(disk):
    return {"dataDisksToDetach": [{"diskId": disk}]}


def detach_binding(attached, attached_sha):
    return {**{key: attached[key] for key in ("major", "preparedSha256", "enrollmentSha256", "leaseId", "loaderId",
                                              "loaderVmId", "dataDiskId", "dataDiskUniqueId", "fixtureDiskUniqueId")},
            "apiVersion": DETACH_API, "actionId": attached["loaderId"] + "/attachDetachDataDisks",
            "attachedSha256": attached_sha, "bodySha256": sha(json_bytes(detach_body(attached["dataDiskId"])))}


def worker_receipt(state, digest, prepared, enrollment, wave, start, observed_by):
    receipt = json.loads(pinned(state / "workers-live-verified.json", digest))
    require(receipt["format"] == WORKERS_VERIFIED and receipt["workersVerified"] is True
            and receipt["preparedSha256"] == prepared and receipt["enrollmentSha256"] == enrollment
            and receipt["waveId"] == wave and start <= guard["timestamp"](receipt["observedAtUtc"]) <= observed_by,
            "expected original live worker verification")
    return receipt


def writer_receipt(state, digest, prepared, enrollment, start, observed_by):
    receipt = json.loads(pinned(state / "writers-live-verified.json", digest))
    claim = json.loads(pinned(state / "writers-apply-intent.json", receipt["writersApplyIntentSha256"]))
    expected = {"preparedSha256": prepared, "enrollmentSha256": enrollment, "waveId": WAVE}
    binding = (*expected, "subscriptionId", "reviewSha256", "deploymentId", "bodySha256", "workersVerifiedSha256")
    at = guard["timestamp"]
    require(receipt["format"] == WRITERS_VERIFIED and receipt["writersVerified"] is True and receipt["sqlReady"] is False
            and claim["format"] == WRITERS_INTENT and all(receipt[key] == claim[key] for key in binding)
            and all(receipt[key] == value for key, value in expected.items())
            and start <= at(claim["claimedAtUtc"]) <= at(receipt["observedAtUtc"]) <= observed_by,
            "expected original paired private writer placement and durable deployment intent")
    workers = worker_receipt(state, receipt["workersVerifiedSha256"], prepared, enrollment, WAVE, start,
                             at(claim["claimedAtUtc"]))
    require([lane["major"] for lane in receipt["lanes"]] == [17, 18]
            and all(all(lane[key] == worker[key] for key in LOADER_IDENTITY_FIELDS)
                    for lane, worker in zip(receipt["lanes"], workers["lanes"], strict=True)),
            "paired private writer placement is not bound to the original verified workers")
    return receipt


def writer_link_receipt(state, check, digest, observed_by):
    base = f"writer-link-pg{check.major}"
    receipt = json.loads(pinned(state / f"{base}-verified.json", digest))
    claim = json.loads(pinned(state / f"{base}-apply-intent.json", receipt["writerLinkApplyIntentSha256"]))
    expected = {"preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha, "waveId": WAVE,
                "major": check.major, "leaseId": check.lease, "subscriptionId": check.subscription}
    binding = (*expected, "reviewSha256", "deploymentId", "bodySha256", "writersVerifiedSha256", "writerId", "loaderVmId")
    at = guard["timestamp"]
    require(receipt["format"] == LINK_VERIFIED and receipt["writerLinkVerified"] is True and receipt["sqlReady"] is False
            and claim["format"] == LINK_INTENT and all(receipt[key] == claim[key] for key in binding)
            and all(receipt[key] == value for key, value in expected.items())
            and check.observed_enrollment <= at(claim["claimedAtUtc"]) <= at(receipt["observedAtUtc"]) <= observed_by,
            "expected original private writer endpoint and durable deployment intent")
    original = writer_receipt(state, receipt["writersVerifiedSha256"], check.prepared_sha, check.enrollment_sha,
                              check.observed_enrollment, at(claim["claimedAtUtc"]))["lanes"][check.major - 17]
    require(all(receipt[key] == original[key] for key in ("major", "leaseId", "loaderVmId", "writerId", "writerHost"))
            and original["loaderId"] == check.loader, "private endpoint is not bound to the original writer and loader")
    return receipt, original


def writer_setup_binding(check, link_sha, original, step, previous_sha):
    cluster = original["writerId"]
    if step == "age":
        require(previous_sha is None, "AGE setup must precede Entra")
        method, target = "PATCH", original["writerPoolId"]
        properties = {"parameterGroup": {"parameterGroupResourceId": original["ageParameterGroupId"], "applyMethod": "Immediate"}}
    else:
        require(step == "admin" and previous_sha is not None, "Entra setup requires independently verified AGE association")
        method, target = "PUT", cluster + "/microsoftEntraAdministrators/" + original["identityPrincipalId"]
        properties = {"tenantId": original["tenantId"], "principalName": cluster.rsplit("/", 1)[1], "principalType": "ServicePrincipal"}
    body = {"properties": properties}
    return {
        "subscriptionId": check.subscription, "waveId": WAVE, "major": check.major, "leaseId": check.lease,
        "preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha, "step": step,
        "writerLinkVerifiedSha256": link_sha, "ageVerifiedSha256": previous_sha, "loaderVmId": original["loaderVmId"],
        "resourceId": target, "method": method, "bodySha256": sha(json_bytes(body)),
    }, body


def writer_setup_receipt(state, check, step, digest, observed_by):
    base = f"writer-{step}-pg{check.major}"
    receipt = json.loads(pinned(state / f"{base}-verified.json", digest))
    claim = json.loads(pinned(state / f"{base}-intent.json", receipt["intentSha256"]))
    at = guard["timestamp"]
    claimed = at(claim["claimedAtUtc"])
    link_sha, previous_sha = (receipt[key] for key in ("writerLinkVerifiedSha256", "ageVerifiedSha256"))
    link, original = writer_link_receipt(state, check, link_sha, claimed)
    if step == "admin":
        earlier, _, _ = writer_setup_receipt(state, check, "age", previous_sha, claimed)
        require(earlier["writerLinkVerifiedSha256"] == link_sha, "Entra setup requires AGE on the same writer endpoint")
    binding, _ = writer_setup_binding(check, link_sha, original, step, previous_sha)
    require(receipt["format"] == SETUP_VERIFIED and receipt["verified"] is True and receipt["sqlReady"] is False
            and claim["format"] == SETUP_INTENT and all(receipt[key] == claim[key] == value for key, value in binding.items())
            and at(link["observedAtUtc"]) <= claimed <= at(receipt["observedAtUtc"]) <= observed_by,
            "expected original writer setup and durable intent")
    return receipt, link, original


def inventory_ids(scope, document):
    require(isinstance(document, dict) and not any(document.get(key) for key in ("error", "nextLink", "@odata.nextLink")),
            "resource inventory is incomplete")
    rows = document["value"]
    require(isinstance(rows, list), "expected a resource inventory list")
    ids = [row["id"] for row in rows]
    prefix = scope.lower() + "/providers/"
    require(all(isinstance(rid, str) and rid.lower().startswith(prefix) and re.fullmatch(
        r"[^/?#\\\s]+(?:/[^/?#\\\s]+){2,}", rid[len(prefix):]
    ) for rid in ids) and len({rid.lower() for rid in ids}) == len(ids),
            "resource inventory contains duplicate, invalid, or foreign IDs")
    return sorted(ids, key=str.lower)


def preview_review(plan, stage, template, params, bindings, ignored):
    _, lanes = guard["validate_p2_wave"](plan["settings"])
    deadline, = {guard["timestamp"](lane["deadlineUtc"]) for lane, _ in lanes}
    return {
        "format": preview["NEO4J44_PREVIEW"], "stage": stage, "subscriptionId": plan["settings"]["subscriptionId"],
        "waveId": WAVE, "fallbackShutdownTime": deadline.strftime("%H%M"),
        "templateSha256": plan["artifactSha256"][template], "parametersSha256": sha(params),
        "ignoredResourceIds": ignored, "lanes": bindings,
    }


def template_inputs(candidate, manifest_sha):
    entries = {}
    for line in pinned(candidate / "SHA256SUMS", manifest_sha).decode().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  \./([A-Za-z0-9_./-]+)", line)
        require(match is not None, "malformed sealed candidate manifest")
        digest, name = match.groups()
        require(name not in entries and all(part not in ("", ".", "..") for part in name.split("/")),
                "duplicate or noncanonical candidate asset")
        entries[name] = digest
    for asset in (*COMMAND_DEPENDENCIES, "horizondb-p2-render-guard.py", Path(__file__).name,
                  "horizondb-p2-postgresql-network.py",
                  *VALIDATION_TOOLS, *PREFLIGHT_TOOLS, ENROLL_APPLY_TOOL, WORKERS_APPLY_TOOL, DETACH_TOOL, SOURCE_APPLY_TOOL,
                  WRITERS_APPLY_TOOL, WRITER_SETUP_TOOL, RETIRE_TOOL,
                  "verify-horizondb-p2-neo4j44-enrollment.py",
                  "verify-horizondb-p2-neo4j44-source-handoff.py",
                  *SOURCE_BEFORE_TOOLS, CLEAN_REVIEW_TOOL, *CLEAN_EVIDENCE_TOOLS, COMMAND_TOOL,
                  "verify-horizondb-p2-neo4j44-writer-link.py",
                  "horizondb-p2-neo4j44-writer-guest.py",
                  "verify-horizondb-p2-neo4j44-retirement.py",
                  "horizondb-p2-neo4j44-trust.py", "prepare-horizondb-p2-neo4j44-source.py"):
        require(sha((HERE / asset).read_bytes()) == entries.get(asset),
                f"local {asset} differs from the sealed candidate")
    probe_sha = entries["horizon-writer-probe"]
    pinned(candidate / "horizon-writer-probe", probe_sha)
    qualification_sha = entries["qualification.test"]
    pinned(candidate / "qualification.test", qualification_sha)
    portable_sha = entries["portablefixture-delta"]
    pinned(candidate / "portablefixture-delta", portable_sha)
    oracles = {mode: entries[f"{mode}-target-oracle.json"] for mode in TARGET_ORACLES}
    for mode, digest in oracles.items():
        pinned(candidate / f"{mode}-target-oracle.json", digest)
    files = {name: pinned(candidate / asset, entries[asset]) for name, asset in TEMPLATES.items()}
    build = loader_assets["BUILD"]
    files[build] = pinned(candidate / build, entries[build])
    for name in loader_assets["GUEST_FILES"]:
        pinned(HERE / name, entries[name])
    parts = loader_assets["pack"](candidate, entries, pinned, require, wave=WAVE, source_ips={
        major: preview["NEO4J44_SOURCES"][major][1] for major in (17, 18)
    })
    return {**files, **parts}, probe_sha, qualification_sha, portable_sha, oracles, list(parts)


def prepare(proposal, candidate, candidate_digest, output):
    require(output.is_absolute() and output == output.resolve() and not output.exists()
            and output.parent.is_dir(), "expected a new private plan directory")
    settings = proposal["guardSettings"]
    require(settings["waveId"] == WAVE, "expected the approved Neo4j clean wave")
    retained, lanes = guard["validate_p2_wave"](settings)
    start = guard["timestamp"](settings["startedAtUtc"])
    deadline, = {guard["timestamp"](lane["deadlineUtc"]) for lane, _ in lanes}
    require(start.second == 0 and start.microsecond == 0, "Azure guard schedules must start at a whole UTC minute")

    projected = proposal["approvedProjectedMtdUSD"]
    require(type(projected) in (int, float), "expected a numeric reviewed cost projection")
    baseline = Decimal(str(settings["baselineCostUSD"]))
    lag = Decimal(str(settings["lagReserveUSD"]))
    require(Decimal(str(projected)).is_finite()
            and baseline + max(lag + EXECUTION_COST_USD, RESERVE_USD) <= Decimal(str(projected)) < guard["P2_APPROVED_LIMIT_USD"],
            "projection must cover the approved reserve and the full two-lane guard envelope")
    public_key = proposal["sshPublicKey"]
    require(isinstance(public_key, str) and re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]+={0,2}(?: [ -~]*)?", public_key),
            "expected the reviewed Ed25519 public key")
    key_data = base64.b64decode(public_key.split(" ")[1], validate=True)
    require(len(key_data) == 51 and key_data.startswith(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"),
            "invalid Ed25519 public key")
    require(proposal["allowApprovedNatFallback"] is False, "this wave requires a private writer without a NAT fallback")
    principal = proposal["automationPrincipal"]
    require(preview["is_uuid"](principal) and str(uuid.UUID(principal)) == principal,
            "expected the reviewed retained Automation principal")
    templates, probe_sha, qualification_sha, portable_sha, oracles, parts = template_inputs(candidate, candidate_digest)

    common_params = {"source": "neo4j44", "wave": WAVE, "sshPublicKey": public_key, "administratorUsername": ADMINISTRATOR,
                     "fallbackShutdownTime": deadline.strftime("%H%M"), "postgresqlAutoStopException": False,
                     **{f"pg{lane['targetMajor']}LeaseId": lane["leaseId"] for lane, _ in lanes}}
    params = common["parameters"]
    assets = {**templates, "guard.settings.json": json_bytes(settings),
              "subnets.parameters.json": json_bytes(params({"source": "neo4j44"}))}
    for stage in ("enroll", "workers", "writers"):
        assets[f"{stage}.parameters.json"] = json_bytes(params({
            **common_params, "stage": stage, "allowApprovedNatFallback": False,
        }))
    for lane, _ in lanes:
        major = str(lane["targetMajor"])
        assets[f"writer-link-pg{major}.parameters.json"] = json_bytes(params({
            "major": major, "leaseId": lane["leaseId"],
        }))
    for stage, template in (("enroll", "wave"), ("workers", "wave"), ("subnets", "subnets")):
        assets[f"{stage}.review.json"] = json_bytes({
            "format": preview["NEO4J44_PREVIEW"], "stage": stage, "subscriptionId": settings["subscriptionId"],
            "waveId": WAVE, "fallbackShutdownTime": deadline.strftime("%H%M"), "ignoredResourceIds": [],
            "automationPrincipal": principal,
            "lanes": [{"major": lane["targetMajor"], "lease_id": lane["leaseId"]} for lane, _ in lanes],
            "templateSha256": sha(assets[f"{template}.arm.json"]),
            "parametersSha256": sha(assets[f"{stage}.parameters.json"]),
        })
    output.mkdir(mode=0o700)
    for name, raw in assets.items():
        write_new(output / name, raw)
    runbook = render(output / "guard.settings.json", output / "guard.py")
    expires = deadline + timedelta(hours=4)
    account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
    vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    result = {
        "format": "agefreighter-horizondb-p2-neo4j44-prepared-v1", "live": False,
        "settings": settings, "source": "neo4j44", "candidateManifestSha256": candidate_digest,
        "verifierSha256": sha((HERE / "verify-horizondb-p2-neo4j44-enrollment.py").read_bytes()),
        "writerLinkVerifierSha256": sha((HERE / "verify-horizondb-p2-neo4j44-writer-link.py").read_bytes()),
        "writerGuestSha256": sha((HERE / "horizondb-p2-neo4j44-writer-guest.py").read_bytes()),
        "writerProbeSha256": probe_sha,
        "retirementVerifierSha256": sha((HERE / "verify-horizondb-p2-neo4j44-retirement.py").read_bytes()),
        "sourceHandoffVerifierSha256": sha((HERE / "verify-horizondb-p2-neo4j44-source-handoff.py").read_bytes()),
        "sourceBeforeToolSha256": {name: sha((HERE / name).read_bytes()) for name in SOURCE_BEFORE_TOOLS},
        "qualificationSha256": qualification_sha,
        "portableDeltaSha256": portable_sha,
        "loaderParts": parts,
        "targetOracleSha256": oracles,
        "cleanReviewToolSha256": sha((HERE / CLEAN_REVIEW_TOOL).read_bytes()),
        "cleanEvidenceToolSha256": {name: sha((HERE / name).read_bytes()) for name in CLEAN_EVIDENCE_TOOLS},
        "commandToolSha256": sha((HERE / COMMAND_TOOL).read_bytes()),
        "commandDependenciesSha256": {name: sha((HERE / name).read_bytes()) for name in COMMAND_DEPENDENCIES},
        "sourceTrustSha256": sha((HERE / "horizondb-p2-neo4j44-trust.py").read_bytes()),
        "sourceRendererSha256": sha((HERE / "prepare-horizondb-p2-neo4j44-source.py").read_bytes()),
        "validationToolsSha256": {name: sha((HERE / name).read_bytes()) for name in VALIDATION_TOOLS},
        "preflightToolsSha256": {name: sha((HERE / name).read_bytes()) for name in PREFLIGHT_TOOLS},
        "enrollmentApplyToolSha256": sha((HERE / ENROLL_APPLY_TOOL).read_bytes()),
        "workersApplyToolSha256": sha((HERE / WORKERS_APPLY_TOOL).read_bytes()),
        "detachToolSha256": sha((HERE / DETACH_TOOL).read_bytes()),
        "sourceApplyToolSha256": sha((HERE / SOURCE_APPLY_TOOL).read_bytes()),
        "writersApplyToolSha256": sha((HERE / WRITERS_APPLY_TOOL).read_bytes()),
        "writerSetupToolSha256": sha((HERE / WRITER_SETUP_TOOL).read_bytes()),
        "retirementToolSha256": sha((HERE / RETIRE_TOOL).read_bytes()),
        "networkVerifierSha256": sha((HERE / "horizondb-p2-postgresql-network.py").read_bytes()),
        "artifactSha256": {name: sha(raw) for name, raw in assets.items()},
        "firstScheduledUtc": start.isoformat(), "lastPrelaunchUtc": (deadline - CLEAN_RUNWAY).isoformat(),
        "expiresUtc": expires.isoformat(), "approvedProjectedMtdUSD": projected,
        "guard": runbook, "automationAccount": account, "automationPrincipal": principal, "schedules": common["schedule_plan"](
            account, WAVE, runbook["runbook"], start, deadline, source="neo4j44"),
        "sourceSubnets": {str(major): f"{vnet}/subnets/p2-neo4j44-pg{major}" for major in (17, 18)},
    }
    raw = json_bytes(result)
    write_new(output / "prepared.json", raw)
    return sha(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--proposal-sha256", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        proposal = json.loads(pinned(args.proposal, args.proposal_sha256))
        print(prepare(proposal, args.candidate, args.candidate_manifest_sha256, args.output))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Neo4j 4.4 enrollment preparation: {error}\n")


if __name__ == "__main__":
    main()
