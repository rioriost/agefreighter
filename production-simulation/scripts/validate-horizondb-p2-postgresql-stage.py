#!/usr/bin/env python3
"""Issue private PostgreSQL P2 receipts from Azure validation, never deployment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
readback = runpy.run_path(str(HERE / "reconcile-horizondb-p2-postgresql-enrollment.py"))
prepare, preview, guard = (readback[key] for key in ("prepare", "preview", "guard"))
require, pinned, sha, at = (readback[key] for key in ("require", "pinned", "sha", "at"))
utc = readback["automation"]["_utc"]
SCAN = {"workers": ("wave.arm.json", ("CKV_AZURE_50", "CKV_AZURE_93")),
        "source": ("source.arm.json", ()), "writers": ("active-writer-scan.arm.json", ())}


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def policy_scopes(plan, stage, major):
    settings = plan["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    if stage == "enroll":
        return [f"/subscriptions/{settings['subscriptionId']}"]
    if stage == "workers":
        return [retained, *(scope for _, scope in lanes)]
    if stage == "source":
        require(type(major) is int and major in preview["SOURCES"], "Source policy requires PG17 or PG18")
        return [scope for lane, scope in lanes if lane["targetMajor"] == major]
    require(stage == "writers", "Invalid PostgreSQL P2 policy stage")
    return [scope for _, scope in lanes]


def stage_inputs(state, plan_sha, stage, input_sha, major):
    plan = readback["load_plan"](state, plan_sha)
    settings = plan["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    sub, wave = settings["subscriptionId"], settings["waveId"]
    start = at(settings["startedAtUtc"])
    deadline, = {at(lane["deadlineUtc"]) for lane, _ in lanes}
    root = state
    requested = [stage]
    receipt = {"passed": True}
    if stage == "enroll":
        require(input_sha is None and major is None, "Enrollment uses the pinned plan alone")
        lower = at(plan["preparedAtUtc"])
        cutoff = start - timedelta(minutes=15)
        hashes = {"enroll": plan["enrollReviewSha256"]}
        receipt.update(preparedSha256=plan_sha, stage="enroll", enrollReviewSha256=hashes["enroll"])
        label = "enrollment"
    elif stage == "workers":
        require(input_sha and major is None, "Pin the worker review input receipt")
        root = state / "worker-reviews"
        inputs = json.loads(pinned(root / "review-inputs.json", input_sha))
        require(inputs["preparedSha256"] == plan_sha and inputs["retainedScope"] == retained
                and inputs["subscriptionId"] == sub and inputs["waveId"] == wave, "Worker reviews are for a different lease")
        live = json.loads(pinned(state / "live-enrollment.json", inputs["enrollmentSha256"]))
        require(live["preparedSha256"] == plan_sha and live["settings"] == settings, "Worker enrollment changed")
        lower, cutoff = at(inputs["checkedAtUtc"]), start + timedelta(minutes=6)
        requested = ["subnets", "workers"]
        hashes = inputs["reviewsSha256"]
        require(hashes.keys() == set(requested), "Require both independently inventoried worker reviews")
        receipt.update(preparedSha256=plan_sha, enrollmentSha256=inputs["enrollmentSha256"], reviewsSha256=hashes)
        label = "worker"
    elif stage == "source":
        require(input_sha and type(major) is int and major in preview["SOURCES"], "Pin the source handoff for one exact major")
        root = state / f"source-pg{major}"
        inputs = json.loads(pinned(root / "source-prepared.json", input_sha))
        require(inputs["live"] is False and inputs["major"] == major and inputs["waveId"] == wave, "Source handoff is for a different lease")
        lower, cutoff = max(start, at(inputs["preparedAtUtc"])), deadline - timedelta(hours=14)
        hashes = {stage: inputs["sourceReviewSha256"]}
        receipt.update(sourcePreparedSha256=input_sha, sourceReviewSha256=hashes[stage])
        label = stage
    elif stage == "writers":
        require(input_sha and major is None, "Pin the paired writers preparation")
        root = state / "writers"
        inputs = json.loads(pinned(root / "writers-prepared.json", input_sha))
        require(inputs["live"] is False and inputs["preparedSha256"] == plan_sha and inputs["subscriptionId"] == sub
                and inputs["waveId"] == wave, "Writer input is for a different lease")
        lower, cutoff = max(start, at(inputs["preparedAtUtc"])), deadline - timedelta(hours=12, minutes=47)
        hashes = {stage: inputs["writerReviewSha256"]}
        receipt.update(writersPreparedSha256=input_sha, writerReviewSha256=hashes[stage],
                       activeWriterScanSha256=inputs["activeWriterScanSha256"])
        label = "writer"
    else:
        raise ValueError("Invalid PostgreSQL P2 validation stage")

    bindings = {}
    for key in requested:
        filename = {"subnets": "subnets.arm.json", "source": "source.arm.json"}.get(key, "wave.arm.json")
        params = key + ".parameters.json"
        review, arm, values = preview["reviewed_inputs"](
            root / f"{'writer' if key == 'writers' else key}-review.json", hashes[key], state / filename,
            (root if key == "source" else state) / params,
        )
        selected = [(lane["targetMajor"], lane["leaseId"]) for lane, _ in lanes
                    if key != "source" or lane["targetMajor"] == major]
        require(review["stage"] == key and review["subscriptionId"] == sub and review["waveId"] == wave
                and review["fallbackShutdownTime"] == deadline.strftime("%H%M")
                and [(lane["major"], lane["lease_id"]) for lane in review["lanes"]] == selected
                and review["templateSha256"] == plan["compiledTemplateSha256"][filename]
                and review["parametersSha256"] == (inputs["parametersSha256"] if key == "source" else plan["parametersSha256"][params]),
                "Validation review differs from the original stage")
        bindings[key] = (review, arm, values)

    receipt["format"] = f"agefreighter-postgresql-p2-{label}-validation-v1"
    scan = None
    if stage in SCAN:
        name, exceptions = SCAN[stage]
        digest = receipt["activeWriterScanSha256"] if stage == "writers" else plan["compiledTemplateSha256"][name]
        scan = pinned((root if stage == "writers" else state) / name, digest), exceptions
    return sub, wave, lower, cutoff, policy_scopes(plan, stage, major), hashes, bindings, scan, receipt


def provider_result(review, raw):
    kind, args, name, sub = preview["deployment_args"](review)
    scope = f"/subscriptions/{sub}" + ("/resourceGroups/" + args[-1] if kind == "group" else "")
    document = json.loads(raw)
    props = document["properties"]
    require(document["id"].lower() == (scope + "/providers/Microsoft.Resources/deployments/" + name).lower()
            and props["provisioningState"] == "Succeeded"
            and not any(value.get(key) for value in (document, props) for key in ("error", "diagnostics")),
            "Provider validation failed, returned diagnostics, or used a different deployment scope")


def policy_at(scope, sub, az):
    url = f"https://management.azure.com{scope}/providers/Microsoft.Authorization/policyAssignments?api-version=2024-04-01&%24filter=atScope%28%29"
    result = json.loads(az(["az", "rest", "--method", "get", "--url", url,
                            "--subscription", sub, "--only-show-errors", "-o", "json"], timeout=20))
    require(not any(result.get(key) for key in ("error", "nextLink", "@odata.nextLink")), "Policy assignment readback is incomplete")
    values = result["value"]
    require(isinstance(values, list), "Expected a list of effective policy assignments")
    seen = set()
    for item in values:
        rid = item["id"].lower()
        parent, kind, name = rid.partition("/providers/microsoft.authorization/policyassignments/")
        ancestor = parent and (scope.lower() == parent or scope.lower().startswith(parent + "/"))
        management = parent.startswith("/providers/microsoft.management/managementgroups/") and parent.count("/") == 4
        require(kind and name and "/" not in name and (ancestor or management) and rid not in seen
                and isinstance(item["properties"]["policyDefinitionId"], str), "Invalid, foreign, or duplicate policy assignment")
        seen.add(rid)
    return sorted(values, key=lambda item: item["id"].lower())


def policy_document(sub, wave, scopes):
    return {"format": "agefreighter-postgresql-p2-policy-review-v1", "subscriptionId": sub,
            "waveId": wave, "scopesSha256": scopes}


def new_output(path):
    require(path.is_absolute() and path == path.resolve() and not path.exists() and path.parent.is_dir(),
            "Output must be a new private directory")


def inspect_policy(state, plan_sha, stage, major, out, *, run=subprocess.check_output):
    plan = readback["load_plan"](state, plan_sha)
    sub, wave = plan["subscriptionId"], plan["waveId"]
    new_output(out)
    scopes = policy_scopes(plan, stage, major)
    with ThreadPoolExecutor(max_workers=len(scopes)) as pool:
        rows = dict(zip(scopes, pool.map(lambda scope: policy_at(scope, sub, run), scopes), strict=True))
    out.mkdir(mode=0o700)
    readback["save"](out, "policy-assignments.json", rows)
    return readback["save"](out, "policy-candidate.json", policy_document(sub, wave, {
        scope: sha(json_bytes(assignments)) for scope, assignments in rows.items()
    }))


def checkov(scan, run, stage):
    arm, exceptions = scan
    with tempfile.TemporaryDirectory() as work:
        template = Path(work) / "stage.arm.json"
        template.write_bytes(arm)
        result = run(["checkov", "--framework", "arm", "--skip-download", "--skip-results-upload",
                      "--quiet", "-o", "json", "-f", str(template),
                      *(["--skip-check", ",".join(exceptions)] if exceptions else [])],
                     timeout=45, cwd=work, env={key: val for key, val in os.environ.items()
                     if not key.startswith(("CHECKOV_", "CKV_", "PRISMA_")) and key not in {"BC_API_KEY", "BC_SOURCE"}})
    document = json.loads(result)
    summary = document.get("summary", document)
    require(summary["failed"] == summary["parsing_errors"] == summary["skipped"] == 0
            and (stage == "writers" or summary["passed"] > 0),
            "Checkov failed or lacked expected coverage; writer coverage also requires the exact Provider preview")
    return result


def validate(state, plan_sha, stage, input_sha, major, policy_path, policy_sha, out, *, now=utc, run=subprocess.check_output):
    return validate_inputs(stage_inputs(state, plan_sha, stage, input_sha, major), stage, policy_path, policy_sha, out,
                           policy_document, now=now, run=run)


def validate_inputs(inputs, stage, policy_path, policy_sha, out, policy_document, *, now, run):
    sub, wave, lower, cutoff, scopes, hashes, bindings, scan, receipt = inputs
    policy = json.loads(pinned(policy_path, policy_sha))
    expected = policy["scopesSha256"]
    require(policy == policy_document(sub, wave, expected) and expected.keys() == set(scopes),
            "Policy review does not cover exactly this stage")
    begin = now()
    bound = min(cutoff, begin + timedelta(minutes=3))
    require(lower <= begin < bound and (begin.year, begin.month) == (lower.year, lower.month),
            "Outside the original validation window")
    new_output(out)

    def bounded(argv, *, timeout, **kwargs):
        remaining = min(timeout, (bound - now()).total_seconds())
        require(remaining > 0, "Stage validation deadline expired")
        raw = run(argv, timeout=remaining, **kwargs)
        require(now() < bound, "Stage validation deadline expired")
        return raw

    def probe(key, operation):
        review, arm, params = bindings[key]
        raw = preview["deployment_probe"](review, arm, params, operation, run=bounded)
        if operation == "validate":
            provider_result(review, raw)
        else:
            preview["verify_bytes"](review, hashes[key], raw, params)
        return raw

    with ThreadPoolExecutor(max_workers=8) as pool:
        proofs = {f"{key}-{suffix}.json": pool.submit(probe, key, op)
                  for key in bindings for suffix, op in (("provider", "validate"), ("what-if", "what-if"))}
        policies = {scope: pool.submit(policy_at, scope, sub, bounded) for scope in scopes}
        if scan:
            proofs[f"{stage}-checkov.json"] = pool.submit(checkov, scan, bounded, stage)
        documents = {scope: item.result() for scope, item in policies.items()}
        require({scope: sha(json_bytes(rows)) for scope, rows in documents.items()} == expected,
                "Effective Azure Policy assignments differ from the independently pinned review")
        evidence = {name: result.result() for name, result in proofs.items()}
    evidence["policy-readback.json"] = json_bytes({"policyReviewSha256": policy_sha, "scopes": documents})
    checked = now()
    require(begin <= checked < bound, "Stage validation deadline expired")
    out.mkdir(mode=0o700)
    for name, raw in evidence.items():
        prepare["write_new"](out / name, raw)
    return readback["save"](out, "validation.json", {**receipt, "completedAtUtc": checked.isoformat(),
                            "evidenceSha256": {name: sha(raw) for name, raw in evidence.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("enroll", "workers", "source", "writers"), required=True)
    parser.add_argument("--major", type=int, choices=sorted(preview["SOURCES"]))
    for name in ("state-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy-review", type=Path)
    mode.add_argument("--inspect-policy", action="store_true", help="read assignments without authorizing or validating a stage")
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--policy-review-sha256")
    parser.add_argument("--input-sha256")
    args = parser.parse_args()
    if (args.stage == "source") != bool(args.major):
        parser.error("--major is required only for source")
    if bool(args.policy_review) != bool(args.policy_review_sha256) or (args.inspect_policy and args.input_sha256):
        parser.error("Validation requires --policy-review-sha256; policy inspection takes no input SHA-256")
    os.umask(0o077)
    try:
        if args.inspect_policy:
            digest = inspect_policy(args.state_dir, args.prepared_sha256, args.stage, args.major, args.output)
            print(f"Policy inventory candidate: sha256={digest}. Review the assignments; no validation or deployment performed.")
            return
        digest = validate(args.state_dir, args.prepared_sha256, args.stage, args.input_sha256, args.major,
                          args.policy_review, args.policy_review_sha256, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration, subprocess.SubprocessError) as err:
        parser.exit(1, f"PostgreSQL stage validation failed: {err}\n")
    print(f"PostgreSQL stage validated: sha256={digest}. No Azure resources deployed.")


if __name__ == "__main__":
    main()
