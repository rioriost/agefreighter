#!/usr/bin/env python3
"""Observe one exact clean invocation and report bounded, reconcilable terminal evidence."""

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import sys
import time

from horizondb_p2_launcher import checked_json, require_private_file


HERE = Path(__file__).resolve().parent
REQUEST = Path("/var/lib/agefreighter-p2/neo4j-clean-evidence-request.json")
MARKER = "P2_NEO4J44_CLEAN_VERIFIED "
MODES = {"create": "base", "replace": "base", "append": "append", "upsert": "upsert"}
RESULTS = {"clean-cases": {"activeGeneration", "sourceBeforeSha256", "modes", "finishedAtUtc", "admissionSha256"},
           "clean-suite": {"targetCleanSha256", "sourceAfterSha256", "admissionSha256", "finishedAtUtc"},
           "process-completed": {"suiteSha256", "exitCode", "recordedAtUtc"}}
COMPARISON = ("status", "fixtureRootSha256", "expectedRootSha256", "actualRootSha256", "expectedRows", "actualRows", "leaves")
SWITCH = ("status", "committedRows", "liveGraphOid", "backupGraphOid", "activeGeneration", "replacementGeneration", "oldGenerationRetired")
UNIT_FIELDS = ("LoadState", "ActiveState", "SubState", "Result", "ExecMainCode", "ExecMainStatus", "MainPID", "NRestarts", "InvocationID")
UNIT_EXIT = dict(zip(UNIT_FIELDS[:-1], ("loaded", "active", "exited", "success", "1", "0", "0", "0"), strict=True))
SHA = re.compile(r"[a-f0-9]{64}")
UUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
REQUEST_FORMAT = "agefreighter-horizondb-p2-neo4j44-clean-evidence-request-v1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def utc(value):
    instant = datetime.fromisoformat(value)
    require(instant.utcoffset() == timedelta(0), "clean evidence requires UTC timestamps")
    return instant


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def unit_status(unit):
    text = subprocess.check_output(["systemctl", "show", f"--property={','.join(UNIT_FIELDS)}", unit],
                                   text=True, timeout=5)
    return dict(line.split("=", 1) for line in text.splitlines())


def await_exit(invocation, boot_id, cutoff, launcher, *, status=unit_status,
               now=lambda: datetime.now(timezone.utc), sleep=time.sleep):
    while now() < cutoff:
        require(launcher["BOOT_ID"].read_text().strip() == boot_id, "clean loader rebooted after the original launch")
        observed = status(launcher["UNIT"])
        if observed == {**UNIT_EXIT, "InvocationID": invocation}:
            require(now() < cutoff, "clean exit was observed after the evidence cutoff")
            return observed
        require(observed.get("InvocationID") == invocation and observed.get("LoadState") == "loaded"
                and observed.get("NRestarts") == "0" and observed.get("ActiveState") in ("activating", "active")
                and observed.get("SubState") in ("start", "running") and observed.get("Result") == "success",
                "original Neo4j clean invocation failed, disappeared, or was restarted")
        sleep(min(5, max(0, (cutoff - now()).total_seconds())))
    raise ValueError("original Neo4j clean invocation did not exit within the evidence window")


def original(path):
    require_private_file(path, 0o600)
    raw = path.read_bytes()
    require(len(raw) <= 1024, f"{path.name} exceeds compact evidence limit")
    return base64.b64encode(raw).decode("ascii")


def load_report(request, launcher, source, migration, unit):
    results = launcher["RESULTS"]
    before = checked_json(launcher["BEFORE"], migration["sourceBeforeSha256"])
    after_path = launcher["AFTER"]
    require_private_file(after_path, 0o600)
    raw = after_path.read_bytes()
    after = json.loads(raw)
    require(before["datasets"] == after["datasets"] and before["admissionSha256"] == after["admissionSha256"]
            == request["sourceAdmissionSha256"] and before["version"] == after["version"] == "4.4.48"
            and before["certificateSha256"] == after["certificateSha256"] == source["sourceCertificateSha256"],
            "Neo4j source changed after clean migration")

    def evidence(name):
        path = results / f"{name}.json"
        require_private_file(path, 0o600)
        return json.loads(path.read_bytes())

    cases = {}
    for mode in MODES:
        row = evidence(f"{mode}-verification")
        version = re.match(r"PostgreSQL ([0-9]+\.[0-9]+(?:\.[0-9]+)?)(?:\s|$)", row["postgresql"])
        require(version is not None, f"{mode}: missing original PostgreSQL version")
        cases[mode] = [row["jobId"], row["mode"], version[1], row["age"], row["generation"], row["committedRows"]]
        cases[mode].append([row["comparison"][key] for key in COMPARISON])
    backup, switch = evidence("replace-backup"), evidence("replace-visibility")
    return {"claimSha256": request["claimSha256"], "bootId": request["bootId"],
            "migrationAdmissionSha256": request["migrationAdmissionSha256"], "unit": unit, "cases": cases,
            "terminal": {name: original(results / f"{name}.json") for name in RESULTS},
            "sourceAfter": [digest(raw), after["startedAtUtc"], after["finishedAtUtc"]],
            "switch": [[switch[phase][key] for key in SWITCH] for phase in ("before", "during", "after")],
            "backup": [backup["backup"]["jobId"], bool(switch["backupGraph"]) and backup["backup"]["graph"] == switch["backupGraph"],
                       [backup["comparison"][key] for key in COMPARISON]]}


def target_comparisons(source_datasets):
    base, append, upsert = (source_datasets[mode]["fixtureRootSha256"] for mode in ("base", "append", "upsert"))
    totals = {
        "base": (base, source_datasets["base"]["rootSha256"], 56_000_000, 561),
        "append": (digest(f"scenario-v1\0{base}\0{append}\0".encode()),
                   "939dfba9f415ad045c3f21b0b1d291cbc5fe85c599b75128212178f1a34da6ec", 56_560_000, 577),
        "upsert": (digest(f"scenario-v1\0{base}\0{append}\0{upsert}".encode()),
                   "3dd805cafc0d2dceff87c7dd85fa79edc5898125e16472fd47f15a52a53f6ab1", 56_560_000, 577),
    }
    return {name: ["pass", raw, root, root, rows, rows, ranges] for name, (raw, root, rows, ranges) in totals.items()}


def reconcile(summary, request, before_datasets, major, cutoff, observed):
    require(set(summary) == {"claimSha256", "bootId", "migrationAdmissionSha256", "unit", "cases", "terminal",
                             "sourceAfter", "switch", "backup"}
            and all(summary[key] == request[key] for key in ("claimSha256", "bootId", "migrationAdmissionSha256"))
            and summary["unit"] == {**UNIT_EXIT, "InvocationID": request["invocationId"]},
            "terminal unit does not identify the original restart-free clean invocation and exit zero")
    require(set(summary["terminal"]) == set(RESULTS), "missing original clean terminal bytes")
    raw = {name: base64.b64decode(value, validate=True) for name, value in summary["terminal"].items()}
    records = {name: json.loads(value) for name, value in raw.items()}
    require(all(len(raw[name]) <= 1024 and set(records[name]) == keys for name, keys in RESULTS.items()),
            "unexpected clean terminal receipt shape")
    target, suite, process = (records[name] for name in RESULTS)
    after_sha, after_started, after_finished = summary["sourceAfter"]
    require(target["admissionSha256"] == suite["admissionSha256"] == request["migrationAdmissionSha256"]
            and target["modes"] == list(MODES) and target["sourceBeforeSha256"] == request["sourceBeforeSha256"]
            and suite["targetCleanSha256"] == digest(raw["clean-cases"])
            and suite["sourceAfterSha256"] == after_sha and SHA.fullmatch(after_sha)
            and process["suiteSha256"] == digest(raw["clean-suite"]) and type(process["exitCode"]) is int and process["exitCode"] == 0
            and utc(request["claimedAtUtc"]) <= utc(target["finishedAtUtc"]) <= utc(after_started) < utc(after_finished)
            <= utc(suite["finishedAtUtc"]) <= utc(process["recordedAtUtc"]) <= min(cutoff, observed),
            "clean receipts do not link every case, unchanged source, and process exit before the cutoff")

    comparisons = target_comparisons(before_datasets)
    cases = summary["cases"]
    require(set(cases) == set(MODES), "require all four clean case proofs")
    jobs, generations = set(), {}
    for mode, dataset in MODES.items():
        job, action, pg, age, gen, rows, comparison = cases[mode]
        require(UUID.fullmatch(job) and job not in jobs and action == mode
                and re.fullmatch(rf"{major}\.[0-9]+(?:\.[0-9]+)?", pg) and re.fullmatch(r"1\.8\.[0-9]+", age)
                and type(gen) is int and gen > 0 and rows == (56_000_000 if dataset == "base" else 560_000)
                and comparison == comparisons[dataset], f"{mode}: graph proof differs from the original PostgreSQL/AGE case and oracle")
        jobs.add(job)
        generations[mode] = gen
    old, new = generations["create"], generations["replace"]
    require(old != new and generations["append"] == generations["upsert"] == new == target["activeGeneration"],
            "replace did not promote the generation used by both incremental cases")
    first, during, last = summary["switch"]
    first_oid, last_oid = first[2], last[2]
    require(type(first_oid) is type(last_oid) is int and min(first_oid, last_oid) > 0 and first_oid != last_oid
            and first == ["", 0, first_oid, 0, old, 0, False] and 0 < during[1] < 56_000_000
            and during == ["running", during[1], first_oid, 0, old, new, False]
            and last == ["committed", 56_000_000, last_oid, first_oid, new, new, True],
            "replace did not prove the atomic live/backup switch")
    backup_job, matches, backup = summary["backup"]
    require(backup_job == cases["create"][0] and matches is True and backup == comparisons["base"],
            "retained backup does not match the original graph")
    return {"cleanSuiteSha256": digest(raw["clean-suite"]), "targetCleanSha256": digest(raw["clean-cases"]),
            "processCompletedSha256": digest(raw["process-completed"]), "sourceAfterSha256": after_sha, "casesVerified": list(MODES)}


def guest(request_sha):
    launcher = runpy.run_path(str(HERE / "run-horizondb-p2-neo4j-clean.py"))
    request = checked_json(REQUEST, request_sha)
    source = checked_json(launcher["SOURCE"], request["sourceAdmissionSha256"])
    migration = checked_json(launcher["WRITER"], request["migrationAdmissionSha256"])
    claim = checked_json(launcher["RUN"], request["claimSha256"])
    current = datetime.now(timezone.utc)
    deadline = utc(source["deadlineUtc"])
    require(request["format"] == REQUEST_FORMAT and migration["cleanProfile"] == launcher["SHORT_CLEAN_PROFILE"]
            and source["waveId"] == launcher["SHORT_CLEAN_WAVE"] and source["source"] == "neo4j44"
            and migration["sourceBeforeSha256"] == request["sourceBeforeSha256"]
            and all(request[key] == claim[key] for key in ("sourceAdmissionSha256", "migrationAdmissionSha256", "invocationId", "claimedAtUtc"))
            and utc(claim["claimedAtUtc"]) <= current < deadline - launcher["RETIREMENT"] - timedelta(minutes=2),
            "terminal observation requires the original admitted clean invocation and retirement reserve")
    name = f"afhp2-{source['waveId']}-neo4j44-pg{source['postgresqlMajor']}"
    require(socket.gethostname() == name, "terminal observation requires the exact original loader")
    launcher["require_original_loader"](migration, name)
    unit = await_exit(request["invocationId"], request["bootId"], deadline - launcher["RETIREMENT"] - timedelta(minutes=2), launcher)
    return load_report(request, launcher, source, migration, unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_sha256")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0 or not SHA.fullmatch(args.request_sha256):
        parser.error("require root on the original Linux loader and the reviewed evidence request")
    try:
        message = MARKER + json.dumps(guest(args.request_sha256), separators=(",", ":"), allow_nan=False)
        require(len(message.encode()) <= 3800, "clean proof does not fit the ARM instance view")
        print(message, flush=True)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 clean evidence: {type(error).__name__}; inspect private loader evidence\n")


if __name__ == "__main__":
    main()
