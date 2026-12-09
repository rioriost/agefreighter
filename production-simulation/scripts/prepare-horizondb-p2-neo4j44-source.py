#!/usr/bin/env python3
"""Render source custom data from the sealed launcher and original disk handoff, offline only."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
guard = prep["guard"]
require, pinned, sha = (prep[name] for name in ("require", "pinned", "sha"))
HANDOFF = re.compile(r"P2_NEO4J44_HANDOFF pg(17|18) ([a-f0-9-]{36}) "
                     r"([a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})"
                     r" ([a-f0-9]{64}) ([a-f0-9]{64}) ([a-f0-9]{64})")
HANDOFF_FORMAT = "agefreighter-horizondb-p2-neo4j44-handoff-v1"
SCRIPT = "/usr/local/lib/agefreighter-p2-neo4j/bootstrap-horizondb-p2-neo4j44.sh"


def detached_receipt(state, plan, major, digest):
    prefix = f"source-handoff-pg{major}"
    result = json.loads(pinned(state / f"{prefix}-detached.json", digest))
    require(result["format"] == HANDOFF_FORMAT and result["phase"] == "detached" and result["major"] == major,
            "require readback of the exact lane and original detached disk")
    previous_sha = result["previousSha256"]
    attached = json.loads(pinned(state / f"{prefix}-attached.json", previous_sha))
    intent = json.loads(pinned(state / f"source-detach-pg{major}-intent.json", result["detachIntentSha256"]))
    bound = prep["detach_binding"](attached, previous_sha)
    observed = guard["timestamp"](result["observedAtUtc"])
    at = guard["timestamp"]
    require(attached["format"] == HANDOFF_FORMAT and attached["phase"] == "attached"
            and all(result[key] == value for key, value in attached.items() if key not in ("phase", "observedAtUtc"))
            and intent["format"] == prep["DETACH_INTENT"] and all(intent[key] == value for key, value in bound.items())
            and at(attached["observedAtUtc"]) <= at(intent["claimedAtUtc"]) <= observed
            and at(intent["claimedAtUtc"]) < at(intent["submitBeforeUtc"])
            and max(observed, at(intent["submitBeforeUtc"])) <= at(plan["lastPrelaunchUtc"]) - (
                prep["DETACH_RUNWAY"] - prep["CLEAN_RUNWAY"]),
            "detached readback does not match the original attached disk and detach intent in the enrolled window")
    return result


def render(state, prepared_sha, major, handoff_sha):
    plan = json.loads(pinned(state / "prepared.json", prepared_sha))
    require(plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and plan["source"] == "neo4j44"
            and plan["settings"]["waveId"] == prep["WAVE"], "require the sealed Neo4j 4.4 clean enrollment")
    pinned(Path(__file__), plan["sourceRendererSha256"])
    _, lanes = guard["validate_p2_wave"](plan["settings"])
    lane, scope = next(item for item in lanes if item[0]["targetMajor"] == major)
    name = f"afhp2-{prep['WAVE']}-neo4j44-pg{major}"
    compute = scope + "/providers/Microsoft.Compute/"
    handoff = detached_receipt(state, plan, major, handoff_sha)
    require(handoff["format"] == HANDOFF_FORMAT and handoff["phase"] == "detached" and handoff["major"] == major
            and handoff["preparedSha256"] == prepared_sha and handoff["leaseId"] == lane["leaseId"]
            and handoff["loaderId"] == compute + "virtualMachines/" + name
            and handoff["dataDiskId"] == compute + "disks/" + name + "-source-data"
            and prep["preview"]["is_uuid"](handoff["loaderVmId"]) and prep["preview"]["is_uuid"](handoff["dataDiskUniqueId"]),
            "require readback of the exact lane and original detached disk")
    live = json.loads(pinned(state / "live-enrollment.json", handoff["enrollmentSha256"]))
    require(live["format"] == "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1" and live["live"] is True
            and live["preparedSha256"] == prepared_sha and live["settings"] == plan["settings"]
            and guard["timestamp"](live["checkedAtUtc"]) <= guard["timestamp"](handoff["observedAtUtc"])
            < guard["timestamp"](plan["lastPrelaunchUtc"]), "source handoff is not from the original enrolled window")
    pinned(state / "source.arm.json", plan["artifactSha256"]["source.arm.json"])
    boot = pinned(state / "source-bootstrap.sh", plan["artifactSha256"]["source-bootstrap.sh"])
    worker = json.loads(pinned(state / "workers.parameters.json", plan["artifactSha256"]["workers.parameters.json"]))["parameters"]
    addr = ipaddress.IPv4Address(handoff["loaderIPv4"])
    subnet = ipaddress.IPv4Network("10.86.1.0/24")
    require(subnet.network_address + 4 <= addr < subnet.broadcast_address, "loader is not in the approved retained subnet")
    marker = HANDOFF.fullmatch(handoff["handoffMarker"])
    require(marker is not None and marker.group(1, 2) == (str(major), lane["leaseId"]),
            "require the exact lane and original lease in the terminal disk handoff")
    uuid, disk_sha = marker.group(3, 4)
    start, deadline = (guard["timestamp"](lane[key]) for key in ("startedAtUtc", "deadlineUtc"))
    utc = "%Y-%m-%dT%H:%M:%SZ"
    cloud_init = "#cloud-config\n" + json.dumps({
        "package_update": False, "package_upgrade": False,
        "write_files": [{"path": SCRIPT, "owner": "root:root", "permissions": "0600", "content": boot.decode("ascii")}],
        "runcmd": [["/bin/bash", SCRIPT, "boot", lane["leaseId"], start.strftime(utc), deadline.strftime(utc), uuid, disk_sha]],
    }, separators=(",", ":")) + "\n"
    require(len(cloud_init.encode("ascii")) <= 32000, "Neo4j cloud-init exceeds the staged source template's data limit")
    return prep["common"]["parameters"]({
        "major": str(major), "source": "neo4j44", "wave": prep["WAVE"], "leaseId": lane["leaseId"],
        "loaderIpv4": str(addr), "bootstrapCloudInit": cloud_init, "sshPublicKey": worker["sshPublicKey"]["value"],
        "administratorUsername": worker["administratorUsername"]["value"], "fallbackShutdownTime": deadline.strftime("%H%M"),
        "reuseExistingSourceResources": False,
    })


def review_inputs(state, prepared_sha, major, handoff_sha):
    parameters = render(state, prepared_sha, major, handoff_sha)
    raw = prep["json_bytes"](parameters)
    plan = json.loads(pinned(state / "prepared.json", prepared_sha))
    handoff = detached_receipt(state, plan, major, handoff_sha)
    scope = handoff["loaderId"].split("/providers/", 1)[0]
    ignored = prep["inventory_ids"](scope, {"value": [{"id": rid} for rid in handoff["laneInventoryIds"]]})
    values = parameters["parameters"]
    binding = {"major": major, "lease_id": handoff["leaseId"], "loader_ipv4": values["loaderIpv4"]["value"],
               "cloud_init_sha256": sha(values["bootstrapCloudInit"]["value"].encode())}
    review = prep["preview_review"](plan, "source", "source.arm.json", raw, [binding], [scope, *ignored])
    return raw, {**review, "preparedSha256": prepared_sha, "enrollmentSha256": handoff["enrollmentSha256"],
                 "handoffSha256": handoff_sha, "observedAtUtc": handoff["observedAtUtc"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="parameter file; also writes a sibling .review.json file")
    args = parser.parse_args()
    try:
        review_path = args.output.with_suffix(".review.json")
        require(review_path != args.output and not any(os.path.lexists(p) for p in (args.output, review_path)),
                "source parameters and review require two new files")
        body, review = review_inputs(args.state, args.prepared_sha256, args.major, args.handoff_sha256)
        review_raw = prep["json_bytes"](review)
        prep["write_new"](args.output, body)
        prep["write_new"](review_path, review_raw)
        print(f"parametersSha256={sha(body)} reviewSha256={sha(review_raw)}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Neo4j 4.4 source preparation: {error}\n")


if __name__ == "__main__":
    main()
