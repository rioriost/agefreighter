#!/usr/bin/env python3
"""Prepare offline HorizonDB writer validation inputs from both original PostgreSQL source proofs."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
readback = runpy.run_path(str(HERE / "reconcile-horizondb-p2-postgresql-enrollment.py"))
prepare, guard, preview = (readback[key] for key in ("prepare", "guard", "preview"))
require, pinned, sha, at = (readback[key] for key in ("require", "pinned", "sha", "at"))
PARITY = "verify-horizondb-p2-postgresql-source.py"
WRITER_RUNWAY = timedelta(hours=12, minutes=51)
SOURCE_COMMANDS = ("fixtures", "overlay", "bundle", "detach-ready", "parity")
PARITY_FIELDS = ("bundleSha256", "certificateSha256", "admissionSha256", "readerDsnSha256", "receiptSha256", "datasets")
LANE_PINS = {"sourcePreparedSha256", "sourceBootSha256", "sourceParitySha256"}


def scan_template(arm):
    top = arm["resources"]
    require(len(top) == 2 and top[0]["type"] == "Microsoft.Resources/resourceGroups"
            and top[0]["condition"] == "[equals(parameters('stage'), 'enroll')]"
            and top[1]["type"] == "Microsoft.Resources/deployments" and top[1]["properties"]["mode"] == "Incremental",
            "Writer stage no longer isolates the existing disposable groups")
    lane = top[1]["properties"]["template"]
    require(lane["variables"]["deployWorker"] == "[equals(parameters('stage'), 'workers')]"
            and lane["variables"]["deployWriter"] == "[equals(parameters('stage'), 'writers')]"
            and lane["variables"]["deployPool"] == "[or(variables('deployWriter'), equals(parameters('stage'), 'writerPools'))]",
            "Writer stage effective conditions changed")
    active = {"[variables('deployWriter')]", "[variables('deployPool')]",
              "[and(variables('deployPool'), parameters('allowApprovedNatFallback'))]"}
    inactive = {"[equals(parameters('stage'), 'enroll')]", "[variables('deployWorker')]",
                "[and(variables('deployWorker'), variables('stageSourceDisk'))]"}
    require(all(r["condition"] in active | inactive for r in lane["resources"]), "Unrecognized writer deployment condition")
    resources = [r for r in lane["resources"] if r["condition"] in active]
    require(sorted(r["type"] for r in resources) == [
        "Microsoft.Authorization/roleAssignments", "Microsoft.HorizonDb/clusters", "Microsoft.HorizonDb/clusters/authentications",
        "Microsoft.HorizonDb/clusters/authentications", "Microsoft.HorizonDb/clusters/pools",
        "Microsoft.HorizonDb/clusters/pools/firewallRules", "Microsoft.HorizonDb/parameterGroups",
    ], "Unexpected effective resource in the writer policy scan")
    return {**lane, "resources": resources}


def prepare_writers(state, review_path, review_sha, oracle_path, standalone_path, *, now=readback["automation"]["_utc"]):
    review = json.loads(pinned(review_path, review_sha))
    require(review["format"] == "agefreighter-postgresql-p2-writer-input-v1" and review["stateDir"] == str(state),
            "Require independently pinned writer-stage inputs")
    pinned(Path(__file__), review["preparerSha256"])
    pinned(HERE / PARITY, review["parityToolSha256"])
    parity_tools = runpy.run_path(str(HERE / PARITY))
    expected = parity_tools["oracles"](json.loads(pinned(oracle_path, review["fixtureOracleSha256"])),
                                       json.loads(pinned(standalone_path, review["standaloneOracleSha256"])))
    plan = readback["load_plan"](state, review["preparedSha256"])
    settings = plan["settings"]
    _, lanes = guard["validate_p2_wave"](settings)
    sub, wave = settings["subscriptionId"], settings["waveId"]
    start = at(settings["startedAtUtc"])
    deadline, = {at(lane["deadlineUtc"]) for lane, _ in lanes}
    checked = now()
    require(review["subscriptionId"] == sub and review["waveId"] == wave
            and [(lane["source"], lane["targetMajor"]) for lane, _ in lanes] == [("postgresql", 17), ("postgresql", 18)]
            and start <= checked < deadline - WRITER_RUNWAY and set(review["lanes"]) == {"17", "18"},
            "Require both live PostgreSQL sources within the original writer runway")
    out = state / "writers"
    require(not out.exists(), "Writer review already prepared")
    live = json.loads(pinned(state / "live-enrollment.json", review["enrollmentSha256"]))
    require(live["preparedSha256"] == review["preparedSha256"] and live["settings"] == settings and live["principal"] == plan["principal"],
            "Writer input does not match the live guard enrollment")
    workers = json.loads(pinned(state / "workers-live-verified.json", review["workersVerifiedSha256"]))
    require(workers["waveId"] == wave and workers["enrollmentSha256"] == review["enrollmentSha256"]
            and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings)
            and len(workers["lanes"]) == 2, "Writer input does not match the original paired workers and guard")
    template = pinned(state / "wave.arm.json", plan["compiledTemplateSha256"]["wave.arm.json"])
    raw_params = pinned(state / "writers.parameters.json", plan["parametersSha256"]["writers.parameters.json"])
    params = {name: raw["value"] for name, raw in json.loads(raw_params)["parameters"].items()}
    require(params["source"] == "postgresql" and params["stage"] == "writers" and params["wave"] == wave
            and params["allowApprovedNatFallback"] is True and params["fallbackShutdownTime"] == deadline.strftime("%H%M"),
            "Writer parameters do not select the original paired stage and approved NAT")
    active = scan_template(json.loads(template))
    bindings, inventory, proof = [], set(), []
    for lane, scope in lanes:
        major, lease = lane["targetMajor"], lane["leaseId"]
        pins = review["lanes"][str(major)]
        require(pins.keys() == LANE_PINS, "Writer input must pin only the three original source receipts")
        require(params[f"pg{major}LeaseId"] == lease, "Writer parameters refer to a different lease")
        loader, = [v for v in workers["lanes"] if v["major"] == major and v["scope"] == scope]
        name = f"afhp2-{wave}-postgresql-pg{major}"
        compute = scope + "/providers/Microsoft.Compute/"
        network = scope + "/providers/Microsoft.Network/"
        shutdown = scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-"
        worker_vm = compute + "virtualMachines/" + name
        worker_ids = {"vm": worker_vm, "os": compute + "disks/" + name + "-os",
                      "fixture": compute + "disks/" + name + "-fixture", "source": compute + "disks/" + name + "-source-data",
                      "nic": network + "networkInterfaces/" + name + "-nic", "shutdown": shutdown + name,
                      "uami": scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + name}
        require(loader["lease"] == lease and loader["resources"] == worker_ids
                and preview["is_uuid"](loader["vmId"]) and preview["is_uuid"](loader["loaderPrincipal"]),
                f"PG{major}: loader binding differs from the original wave")
        source_vm = worker_vm + "-source"
        source_ip = preview["SOURCES"][major][1]
        source_dir = state / f"source-pg{major}"
        handoff = json.loads(pinned(source_dir / "source-prepared.json", pins["sourcePreparedSha256"]))
        boot = json.loads(pinned(source_dir / "source-boot-ready.json", pins["sourceBootSha256"]))
        parity = json.loads(pinned(source_dir / "source-parity-verified.json", pins["sourceParitySha256"]))
        bundle = handoff["bundleSha256"]
        certificate = boot["certificateSha256"]
        command = worker_vm + "/runCommands/p2-postgres-source-parity"
        require(handoff["live"] is False and handoff["waveId"] == wave and handoff["major"] == major and handoff["loader"] == worker_vm
                and handoff["disk"] == worker_ids["source"] and handoff["sourceIp"] == source_ip
                and handoff["executableSha256"] == review["executableSha256"] and parity_tools["valid_sha"](review["executableSha256"])
                and boot["sourceVm"] == parity["sourceVm"] == source_vm and boot["leaseId"] == parity["leaseId"] == lease
                and preview["is_uuid"](boot["vmId"]) and boot["vmId"] == parity["vmId"]
                and boot["bundleSha256"] == bundle and boot["sourceParityVerified"] is False
                and parity["sourceBootSha256"] == pins["sourceBootSha256"] and parity["sourceParityVerified"] is True
                and parity["loader"] == worker_vm and parity["loaderVmId"] == loader["vmId"] and parity["commandId"] == command
                and start <= at(workers["checkedAtUtc"]) <= at(boot["observedAtUtc"]) <= at(parity["observedAtUtc"]) <= checked
                and at(parity["observedAtUtc"]) < deadline - parity_tools["CLEAN_AND_WRITER"]
                and all(parity_tools["valid_sha"](digest) for digest in (bundle, certificate)),
                f"PG{major}: source COPY proof does not bind the same live lease and pinned build")
        admit = parity_tools["admission_text"](major, wave, deadline, live["guard"]["guardConfigSha256"], bundle)
        parity_tools["reconcile"]({key: parity[key] for key in PARITY_FIELDS}, expected, bundle, certificate,
                                  sha((admit + "\n").encode()), sha(parity_tools["reader_dsn"](source_ip).encode()))
        inventory.update((scope, *worker_ids.values(), source_vm, compute + "disks/" + name + "-source-os",
                          shutdown + name + "-source", network + "networkInterfaces/" + name + "-source-nic",
                          network + "networkSecurityGroups/" + name + "-source-nsg",
                          *(worker_vm + "/runCommands/p2-postgres-source-" + item for item in SOURCE_COMMANDS)))
        bindings.append({"major": major, "lease_id": lease, "loader_principal": loader["loaderPrincipal"]})
        proof.append({"major": major, "scope": scope, "lease": lease, "loader": worker_vm, "loaderVmId": loader["vmId"],
                      "sourceVm": source_vm, "sourceVmId": boot["vmId"], "sourceBeforeSha256": parity["receiptSha256"], **pins})
    spec = {"format": "agefreighter-postgresql-p2-preview-v1", "stage": "writers", "subscriptionId": sub, "waveId": wave,
            "fallbackShutdownTime": deadline.strftime("%H%M"), "templateSha256": sha(template), "parametersSha256": sha(raw_params),
            "ignoredResourceIds": sorted(inventory), "lanes": bindings}
    spec_bytes, scan = ((json.dumps(item, indent=2, allow_nan=False) + "\n").encode() for item in (spec, active))
    require(now() < deadline - WRITER_RUNWAY, "Original writer runway expired during preparation")
    out.mkdir(mode=0o700)
    prepare["write_new"](out / "writer-review.json", spec_bytes)
    prepare["write_new"](out / "active-writer-scan.arm.json", scan)
    return readback["save"](out, "writers-prepared.json", {
        "format": "agefreighter-postgresql-p2-writers-prepared-v1", "live": False, "waveId": wave, "subscriptionId": sub,
        "writerReviewSha256": sha(spec_bytes), "activeWriterScanSha256": sha(scan), "inputSha256": review_sha,
        "preparedSha256": review["preparedSha256"], "enrollmentSha256": review["enrollmentSha256"],
        "workersVerifiedSha256": review["workersVerifiedSha256"], "executableSha256": review["executableSha256"],
        "lanes": proof, "preparedAtUtc": now().isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state-dir", "review", "fixture-oracle", "standalone-oracle"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--review-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        digest = prepare_writers(args.state_dir, args.review, args.review_sha256, args.fixture_oracle, args.standalone_oracle)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError) as err:
        parser.exit(1, f"Writer inputs not prepared: {err}\n")
    print(f"Writer validation inputs prepared: sha256={digest}. No Azure requests.")


if __name__ == "__main__":
    main()
