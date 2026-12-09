#!/usr/bin/env python3
"""Review the exact original loader asset, fixture, and seed commands."""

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
source = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-before.py"))
Handoff, prep, at, require, pinned, sha = (source[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
assets = prep["loader_assets"]
INLINE_COMMANDS = {f"loader-part-{i}": f"p2-neo4j44-loader-part-{i}" for i in range(1, assets["CHUNK_LIMIT"] + 1)}
COMMANDS = {**INLINE_COMMANDS, "fixtures": "p2-neo4j44-fixtures", "seed": source["handoff"]["STAGE"]}
REVIEW = "agefreighter-horizondb-p2-neo4j44-staging-review-v1"
VERIFIED = "agefreighter-horizondb-p2-neo4j44-staging-verified-v1"
TIMING = {"fixtures": (105 * 60, 180 * 60), "seed": (95 * 60, 75 * 60)}
TOOLS, PARTS = assets["TOOLS"], assets["PARTS"]
EVIDENCE = "/var/lib/agefreighter-p2"


def original_worker(check, state, workers_sha):
    paired = prep["worker_receipt"](state, workers_sha, check.prepared_sha, check.enrollment_sha,
                                    prep["WAVE"], check.started, check.now())
    lane, = [row for row in paired["lanes"] if row["major"] == check.major]
    loader = check.loader_proof(staged=True)
    disks = {"fixture": check.fixture, "source": check.disk}
    unique = {"fixture": check.fixture_id(), "source": check.disk_id(check.loader)}
    require(len(set(unique.values())) == 2 and lane["leaseId"] == check.lease
            and all(lane[key] == value for key, value in loader.items())
            and all(lane["diskIds"][kind] == rid and lane["diskUniqueIds"][kind] == unique[kind] for kind, rid in disks.items()),
            "loader or physical fixture/source disk differs from the original worker placement")
    return {**loader, "fixtureDiskUniqueId": unique["fixture"], "dataDiskUniqueId": unique["source"]}


def prerequisites(check, state, stage, worker_sha, worker, inputs, reviewed):
    parts = [Path(name).stem for name in check.plan["loaderParts"]]
    needed = parts if stage == "fixtures" else ["fixtures"] if stage == "seed" else []
    require(set(inputs) == set(needed), "missing or unexpected loader staging prerequisites")
    results = {}
    for name in needed:
        receipt = json.loads(pinned(state / f"{name}-pg{check.major}-verified.json", inputs[name]))
        require(receipt["format"] == VERIFIED and receipt["stage"] == name and receipt["workersVerifiedSha256"] == worker_sha
                and receipt["preparedSha256"] == check.prepared_sha and receipt["enrollmentSha256"] == check.enrollment_sha
                and receipt["leaseId"] == check.lease and receipt["major"] == check.major
                and receipt["commandId"] == check.loader + "/runCommands/" + COMMANDS[name]
                and receipt["worker"] == worker and check.observed_enrollment <= at(receipt["observedAtUtc"]) <= reviewed,
                "staging prerequisite belongs to a different physical loader, disk or lease")
        results[name] = receipt["proof"]
    return results


def script(check, state, stage, worker, inputs, finish, seconds):
    def file(name):
        return pinned(state / name, check.plan["artifactSha256"][name])

    def check_files(files):
        sums = "".join(f"{digest}  {path}\n" for path, digest in files.items())
        return f"printf '%s' {shlex.quote(sums)} | sha256sum --strict -c --status\n"

    header = f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin
trap 'echo "Neo4j loader staging failed at line $LINENO; inspect private evidence" >&2' ERR
[[ "$(id -u)" == 0 && "$(hostname -s)" == {shlex.quote(check.name)} ]]
vm=$(curl -fsS --noproxy '*' --connect-timeout 2 --max-time 5 -H 'Metadata: true' \\
    'http://169.254.169.254/metadata/instance/compute/vmId?api-version=2021-02-01&format=text')
[[ "${{vm,,}}" == {shlex.quote(worker["loaderVmId"])} ]]
[[ $(date -u +%s) -lt {int(finish.timestamp()) - seconds} ]]
ulimit -c 0
set -o noclobber
"""
    marker = None
    if stage in INLINE_COMMANDS:
        name = f"{stage}.b64"
        require(name in check.plan["loaderParts"], "part is absent from the sealed inline delivery")
        data = file(name).decode("ascii")
        require(re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", data), "invalid sealed inline source encoding")
        part = f"{PARTS}/{name}"
        commands = f"""[[ ! -L {PARTS} && ! -e {part} && ! -L {part} ]]
install -d -m 0700 {PARTS}
printf '%s' {shlex.quote(data)} >{part}
"""
        commands += check_files({part: sha(data.encode())})
        marker = f"P2_NEO4J44_ASSET {stage} {sha(data.encode())}"
        commands += f"sync -f {part}\nprintf '%s\\n' {shlex.quote(marker)}\n"
    elif stage == "fixtures":
        paths = {f"{PARTS}/{name}": check.plan["artifactSha256"][name] for name in check.plan["loaderParts"]}
        require(all(inputs[Path(path).stem] == {"partSha256": digest} for path, digest in paths.items()),
                "delivered source does not match the reviewed parts")
        builder = assets["BUILD"]
        build_path = f"{PARTS}/{builder}"
        commands = check_files(paths)
        commands += f"""cat -- {shlex.join(paths)} | base64 --decode >{PARTS}/bundle.gz
printf '%s' {shlex.quote(file(builder).decode("ascii"))} >{build_path}
"""
        commands += check_files({build_path: check.plan["artifactSha256"][builder]})
        argv = [check.plan[key] for key in ("qualificationSha256", "writerProbeSha256", "portableDeltaSha256")]
        argv += [check.plan["targetOracleSha256"][mode] for mode in prep["TARGET_ORACLES"]]
        commands += f"exec /bin/bash {shlex.join([build_path, *argv])}\n"
    else:
        marker = "P2_NEO4J44_HANDOFF "
        fixture_sha = inputs["fixtures"]["receiptSha256"]
        fixture_probe = f"{EVIDENCE}/fixture-receipt.json"
        oracles = {f"{EVIDENCE}/{name}-digest.json": digest for name, digest in check.plan["targetOracleSha256"].items()}
        seed = f"{TOOLS}/bootstrap-horizondb-p2-neo4j44.sh"
        plan = check.plan
        commands = check_files({seed: plan["artifactSha256"]["source-bootstrap.sh"], fixture_probe: fixture_sha,
                                f"{TOOLS}/qualification.test": plan["qualificationSha256"], **oracles})
        guard_sha = prep["guard"]["settings_sha256"](plan["settings"])
        times = [stamp.strftime("%Y-%m-%dT%H:%M:%SZ") for stamp in (check.started, check.deadline)]
        argv = [seed, "stage", check.lease, *times, guard_sha, plan["qualificationSha256"], fixture_sha]
        output = f"{PARTS}/seed-status.txt"
        commands += f"/bin/bash {shlex.join(argv)} >{output}\n"
        for mode in prep["TARGET_ORACLES"]:
            destination = f"{EVIDENCE}/neo4j-staging/{mode}-target-oracle.json"
            commands += f"cat -- {EVIDENCE}/{mode}-digest.json >{destination}\n"
        commands += f"sync -f {EVIDENCE}/neo4j-staging\ncat -- {output}\n"
    return header + commands, marker


def binding(check, state, stage, workers_sha, inputs, reviewed):
    worker = original_worker(check, state, workers_sha)
    previous = prerequisites(check, state, stage, workers_sha, worker, inputs, reviewed)
    seconds, reserve = TIMING.get(stage, (120, TIMING["fixtures"][0] + TIMING["fixtures"][1] + 15 * 60))
    finish = check.deadline - prep["CLEAN_RUNWAY"] - timedelta(seconds=reserve)
    launch = finish - timedelta(seconds=seconds)
    code, marker = script(check, state, stage, worker, previous, finish, seconds)
    require(len(code.encode()) <= 48_000 and "\0" not in code, "loader command exceeds the reviewed inline limit")
    body = {"location": "japaneast", "properties": {"source": {"script": code}, "asyncExecution": True, "timeoutInSeconds": seconds}}
    review = {"format": REVIEW, "deploymentAuthorized": False, "stage": stage, "body": body, "scriptSha256": sha(code.encode()),
              "commandId": check.loader + "/runCommands/" + COMMANDS[stage], "workersVerifiedSha256": workers_sha,
              "prerequisiteSha256": inputs, "worker": worker, "preparedSha256": check.prepared_sha,
              "enrollmentSha256": check.enrollment_sha, "reviewedAtUtc": reviewed.isoformat()}
    return review, marker, launch, finish


def verify(check, state, stage, review, review_sha, intent, intent_sha):
    reviewed = at(review["reviewedAtUtc"])
    fresh, marker, launch, finish = binding(check, state, stage, review["workersVerifiedSha256"], review["prerequisiteSha256"], reviewed)
    require(fresh == review and check.observed_enrollment <= reviewed <= at(intent["claimedAtUtc"]) < launch
            and at(intent["launchBeforeUtc"]) == launch, "staging intent differs from the original command, inputs or lease")
    prefix = "P2_NEO4J44_FIXTURE " if stage == "fixtures" else marker
    inline_part = stage in INLINE_COMMANDS
    output, started, ended, evidence_end = source["terminal_command"](
        check, COMMANDS[stage], fresh["body"], at(intent["claimedAtUtc"]), launch, finish, prefix,
        observe_by=check.deadline - prep["CLEAN_RUNWAY"], allow_same_second=inline_part,
    )
    if inline_part:
        require(output == "", "inline asset marker differs from the original source part")
        proof = {"partSha256": check.plan["artifactSha256"][f"{stage}.b64"]}
    elif stage == "fixtures":
        proof = json.loads(output)
        require(proof["candidateCommit"] == assets["BASE"] and source["handoff"]["SHA"].fullmatch(proof["receiptSha256"])
                and proof["portableDeltaExecutableSha256"] == check.plan["portableDeltaSha256"]
                and started <= at(proof["preparedAtUtc"]) <= evidence_end
                and {mode: record["oracleSha256"] for mode, record in proof["datasets"].items()} == check.plan["targetOracleSha256"],
                "fixture receipt differs from the pinned portable exporter or independent oracles")
    else:
        handoff = prefix + output
        match = source["handoff"]["source"]["HANDOFF"].fullmatch(handoff)
        expected = prerequisites(check, state, stage, review["workersVerifiedSha256"], review["worker"],
                                 review["prerequisiteSha256"], reviewed)["fixtures"]["receiptSha256"]
        require(match is not None and match.group(1, 2, 5) == (str(check.major), check.lease, expected),
                "seed marker does not bind the original fixture receipt and lane")
        proof = {"handoffMarker": handoff}
    return {**check.receipt(stage), **{key: review[key] for key in (
        "stage", "commandId", "workersVerifiedSha256", "worker", "scriptSha256",
    )}, "format": VERIFIED, "proof": proof, "commandReviewSha256": review_sha, "commandIntentSha256": intent_sha,
        "commandStartedAtUtc": started.isoformat(), "commandEndedAtUtc": ended.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(COMMANDS))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--workers-verified-sha256", required=True)
    parser.add_argument("--prerequisite", nargs=2, action="append", default=[], metavar=("STAGE", "SHA256"))
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "staging requires the original private state directory")
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        pinned(HERE / Path(__file__).name, check.plan["commandDependenciesSha256"][Path(__file__).name])
        inputs = dict(args.prerequisite)
        require(len(inputs) == len(args.prerequisite), "duplicate staging prerequisite")
        review, _, launch, _ = binding(check, state, args.stage, args.workers_verified_sha256, inputs, check.now())
        require(check.now() < launch, "loader staging no longer fits before the clean reserve")
        source["new_command"](check, COMMANDS[args.stage], review["body"])
        raw = prep["json_bytes"](review)
        prep["write_new"](state / f"{args.stage}-pg{args.major}-review.json", raw)
        print(sha(raw))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 loader staging: {error}\n")


if __name__ == "__main__":
    main()
