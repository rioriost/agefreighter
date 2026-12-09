#!/usr/bin/env python3
"""Verify exact Neo4j clean stage inputs with Azure, without deploying resources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
common = runpy.run_path(str(HERE / "validate-horizondb-p2-postgresql-stage.py"))
guard, preview = (prep[key] for key in ("guard", "preview"))
require, pinned, sha, write_new = (prep[key] for key in ("require", "pinned", "sha", "write_new"))
utc, at = common["utc"], guard["timestamp"]
STAGES = ("enroll", "workers", "source", "writers", "writer-link")
SINGLE_LANE = {"source", "writer-link"}


def load(state, plan_sha, stage, major):
    require(state.is_absolute() and state.resolve(strict=True) == state and state.is_dir()
            and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
            "require the original private enrollment state directory")
    plan = json.loads(pinned(state / "prepared.json", plan_sha))
    require(plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and plan["live"] is False
            and plan["source"] == "neo4j44" and plan["settings"]["waveId"] == prep["WAVE"],
            "expected the pinned offline Neo4j clean enrollment")
    tools = plan["validationToolsSha256"]
    require(tools.keys() == set(prep["VALIDATION_TOOLS"]), "incomplete pinned Neo4j validation tools")
    for name, digest in tools.items():
        pinned(HERE / name, digest)
    require(stage in STAGES and (type(major) is int and major in (17, 18) if stage in SINGLE_LANE else major is None),
            "stage must select exactly the approved lane or pair")
    settings = plan["settings"]
    retained, lanes = guard["validate_p2_wave"](settings)
    selected = [(lane, scope) for lane, scope in lanes if major is None or lane["targetMajor"] == major]
    start = at(settings["startedAtUtc"])
    deadline, = {at(lane["deadlineUtc"]) for lane, _ in lanes}
    require(at(plan["lastPrelaunchUtc"]) == deadline - prep["CLEAN_RUNWAY"], "prepared runway differs from the original lease")
    if stage == "enroll":
        scopes = [f"/subscriptions/{settings['subscriptionId']}"]
    else:
        scopes = [scope for _, scope in selected]
        if stage != "writers":
            scopes.insert(0, retained)
    return plan, selected, scopes, start, deadline


def stage_inputs(state, plan_sha, stage, major, input_sha):
    plan, lanes, scopes, start, deadline = load(state, plan_sha, stage, major)
    settings, artifacts = plan["settings"], plan["artifactSha256"]
    sub, wave = settings["subscriptionId"], settings["waveId"]
    cutoff = deadline - prep["CLEAN_RUNWAY"]
    lower, enrollment_sha = start, None
    names = [(stage, state / f"{stage}.review.json", f"{stage}.parameters.json", "wave.arm.json")]
    if stage == "enroll":
        require(input_sha is None, "enrollment uses only the pinned prepared inputs")
        hashes = {"enroll": artifacts["enroll.review.json"]}
        lower = max(start - timedelta(hours=1), start.replace(day=1, hour=0, minute=0, second=0, microsecond=0))
        cutoff = start - timedelta(minutes=15)
    elif stage == "workers":
        root = state / "worker-reviews"
        receipt = json.loads(pinned(root / "review-inputs.json", input_sha))
        require(receipt["format"] == "agefreighter-horizondb-p2-neo4j44-worker-reviews-v1"
                and receipt["preparedSha256"] == plan_sha, "worker reviews are for a different enrollment")
        enrollment_sha = receipt["enrollmentSha256"]
        lower = at(receipt["checkedAtUtc"])
        hashes = receipt["reviewsSha256"]
        require(hashes.keys() == {"subnets.review.json", "workers.review.json"}, "require both pinned worker reviews")
        hashes = {key: hashes[key + ".review.json"] for key in ("subnets", "workers")}
        names = [(key, root / f"{key}.review.json", f"{key}.parameters.json", template)
                 for key, template in (("subnets", "subnets.arm.json"), ("workers", "wave.arm.json"))]
    else:
        if stage == "source":
            base = f"source-pg{major}.parameters"
            names = [(stage, state / f"{base}.review.json", base + ".json", "source.arm.json")]
        elif stage == "writer-link":
            base = f"writer-link-pg{major}"
            names = [(stage, state / f"{base}.review.json", base + ".parameters.json", "writer-link.arm.json")]
        inputs = json.loads(pinned(names[0][1], input_sha))
        require(inputs["preparedSha256"] == plan_sha, "stage review is for a different enrollment")
        enrollment_sha = inputs["enrollmentSha256"]
        lower = at(inputs["observedAtUtc"])
        hashes = {stage: input_sha}
        if stage == "source":
            pinned(HERE / "prepare-horizondb-p2-neo4j44-source.py", plan["sourceRendererSha256"])
            source = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-source.py"))
            params, review = source["review_inputs"](state, plan_sha, major, inputs["handoffSha256"])
            require(review == inputs and sha(params) == inputs["parametersSha256"],
                    "source review does not match the original detached disk and cloud-init")
    if stage != "enroll":
        live = json.loads(pinned(state / "live-enrollment.json", enrollment_sha))
        require(live["format"] == "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1" and live["live"] is True
                and live["preparedSha256"] == plan_sha and live["settings"] == settings
                and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings)
                and start <= at(live["checkedAtUtc"]) <= lower < cutoff, "stage is outside the original enrolled window")
        if stage == "writers":
            workers = prep["worker_receipt"](state, inputs["workersVerifiedSha256"], plan_sha, enrollment_sha, wave,
                                             at(live["checkedAtUtc"]), lower)
            require(workers["workersDeploymentId"] == inputs["workerDeploymentId"] and len(workers["lanes"]) == len(lanes)
                    and len(inputs["loaderIdentities"]) == len(lanes)
                    and all(identity.keys() == prep["LOADER_IDENTITY_FIELDS"]
                            and all(saved[key] == value for key, value in identity.items())
                            for saved, identity in zip(workers["lanes"], inputs["loaderIdentities"], strict=True)),
                    "paired writer validation must use the original worker verification")
        if stage == "writer-link":
            prep["writer_receipt"](state, inputs["writersVerifiedSha256"], plan_sha, enrollment_sha,
                                   at(live["checkedAtUtc"]), lower)

    bindings = {}
    for key, path, param_file, template in names:
        review, arm, params = preview["reviewed_inputs"](path, hashes[key], state / template, state / param_file)
        require(review["format"] == preview["NEO4J44_PREVIEW"] and review["stage"] == key
                and review["waveId"] == wave and review["subscriptionId"] == sub
                and review["fallbackShutdownTime"] == deadline.strftime("%H%M")
                and review["templateSha256"] == artifacts[template]
                and (key == "source" or review["parametersSha256"] == artifacts[param_file])
                and [(binding["major"], binding["lease_id"]) for binding in review["lanes"]]
                == [(lane["targetMajor"], lane["leaseId"]) for lane, _ in lanes],
                "review does not match the compiled template, parameters or original lanes")
        if stage == "workers":
            initial_name = key + ".review.json"
            original = json.loads(pinned(state / initial_name, artifacts[initial_name]))
            require(original == {**review, "ignoredResourceIds": []}
                    and (key != "workers" or review["ignoredResourceIds"] == [scope for _, scope in lanes]),
                    "worker review changes more than the independently inventoried Ignore list")
        bindings[key] = (review, arm, params)
    result = {"format": "agefreighter-neo4j44-p2-stage-validation-v1", "passed": True, "stage": stage,
              "major": major, "waveId": wave, "subscriptionId": sub, "preparedSha256": plan_sha,
              "enrollmentSha256": enrollment_sha, "inputSha256": input_sha, "reviewsSha256": hashes}
    return sub, wave, lower, cutoff, scopes, hashes, bindings, None, result


def policy_document(sub, wave, scopes, *, plan_sha, stage, major):
    return {"format": "agefreighter-neo4j44-p2-policy-review-v1", "subscriptionId": sub,
            "waveId": wave, "preparedSha256": plan_sha, "stage": stage, "major": major, "scopesSha256": scopes}


def inspect_policy(state, plan_sha, stage, major, out, *, now=utc, run=subprocess.check_output):
    plan, _, scopes, start, deadline = load(state, plan_sha, stage, major)
    sub, wave = (plan["settings"][key] for key in ("subscriptionId", "waveId"))
    begin = now()
    bound = min(begin + timedelta(seconds=30), start - timedelta(minutes=15) if stage == "enroll"
                else deadline - prep["CLEAN_RUNWAY"])
    require(start - timedelta(hours=1) <= begin < bound, "outside the original policy review window")
    common["new_output"](out)

    def bounded(argv, *, timeout):
        remaining = min(timeout, (bound - now()).total_seconds())
        require(remaining > 0, "policy review deadline expired")
        return run(argv, timeout=remaining)

    with ThreadPoolExecutor(max_workers=len(scopes)) as pool:
        rows = dict(zip(scopes, pool.map(lambda scope: common["policy_at"](scope, sub, bounded), scopes), strict=True))
    require(begin <= now() < bound, "policy review deadline expired")
    out.mkdir(mode=0o700)
    save = common["readback"]["save"]
    save(out, "policy-assignments.json", rows)
    return save(out, "policy-candidate.json", policy_document(sub, wave, {
        scope: sha(common["json_bytes"](data)) for scope, data in rows.items()
    }, plan_sha=plan_sha, stage=stage, major=major))


def validate(state, plan_sha, stage, major, input_sha, policy_path, policy_sha, out, *, now=utc, run=subprocess.check_output):
    inputs = stage_inputs(state, plan_sha, stage, major, input_sha)
    document = partial(policy_document, plan_sha=plan_sha, stage=stage, major=major)
    return common["validate_inputs"](inputs, stage, policy_path, policy_sha, out, document, now=now, run=run)


def approved_policy(inputs, stage, path, digest, latest, now):
    _, _, lower, _, scopes, hashes, bindings, _, expected = inputs
    preview["check_validation"](path, digest, expected, (stage,), now, f"exact fresh {stage} validation required")
    result = json.loads(pinned(path, digest))
    require(lower <= at(result["completedAtUtc"]) < latest, f"{stage} validation was outside its original runway")
    proofs = result["evidenceSha256"]
    review, _, params = bindings[stage]
    provider, what_if = (f"{stage}-{kind}.json" for kind in ("provider", "what-if"))
    common["provider_result"](review, pinned(path.parent / provider, proofs[provider]))
    preview["verify_bytes"](review, hashes[stage], pinned(path.parent / what_if, proofs[what_if]), params)
    saved = json.loads(pinned(path.parent / "policy-readback.json", proofs["policy-readback.json"]))["scopes"]
    require(saved.keys() == set(scopes), f"effective Policy readback does not cover the original {stage} scopes")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--major", type=int, choices=(17, 18))
    for name in ("state", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy-review", type=Path)
    mode.add_argument("--inspect-policy", action="store_true", help="capture effective policy for independent review")
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--policy-review-sha256")
    parser.add_argument("--input-sha256", help="review-inputs.json SHA-256 for workers, review SHA-256 for other post-enrollment stages")
    args = parser.parse_args()
    if (args.major is not None) != (args.stage in SINGLE_LANE):
        parser.error("--major is required only for source and writer-link")
    if bool(args.policy_review) != bool(args.policy_review_sha256):
        parser.error("validation requires --policy-review-sha256")
    if bool(args.input_sha256) != (not args.inspect_policy and args.stage != "enroll"):
        parser.error("--input-sha256 is required only for post-enrollment validation")
    os.umask(0o077)
    shared = (args.state, args.prepared_sha256, args.stage, args.major)
    try:
        if args.inspect_policy:
            digest = inspect_policy(*shared, args.output)
            print(f"Policy inventory candidate: sha256={digest}. No validation or deployment performed.")
        else:
            digest = validate(*shared, args.input_sha256, args.policy_review, args.policy_review_sha256, args.output)
            print(f"Neo4j stage validated: sha256={digest}. No Azure resources deployed.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 stage validation: {error}\n")


if __name__ == "__main__":
    main()
