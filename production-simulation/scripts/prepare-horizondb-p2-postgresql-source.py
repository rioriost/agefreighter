#!/usr/bin/env python3
"""Prepare only the exact, offline PostgreSQL source deployment input for one lane."""

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
readback = runpy.run_path(str(HERE / "reconcile-horizondb-p2-postgresql-enrollment.py"))
prepare, guard, what_if = (readback[key] for key in ("prepare", "guard", "preview"))
require, pinned, sha, at = (readback[key] for key in ("require", "pinned", "sha", "at"))
RENDER = "horizondb-p2-render-postgresql-source.py"
TOOLS = {
    RENDER, "bootstrap-horizondb-p2-postgresql.sh", "horizondb-p2-postgresql-bundle.py",
    "horizondb-p2-postgresql-seed.py",
}


def prepare_source(state, approval_path, approval_sha, handoff_path, detach_path, ca_path, *, now=readback["automation"]["_utc"],
                   here=HERE):
    review = json.loads(pinned(approval_path, approval_sha))
    require(review["format"] == "agefreighter-postgresql-p2-source-input-v1" and review["stateDir"] == str(state),
            "Require independently pinned source handoff input")
    pinned(here / Path(__file__).name, review["preparerSha256"])
    major = review["major"]
    require(type(major) is int and major in what_if["SOURCES"], "Source handoff must select PG17 or PG18")
    out = state / f"source-pg{major}"
    require(not out.exists(), "Source handoff is already prepared")
    plan = readback["load_plan"](state, review["preparedSha256"])
    settings = plan["settings"]
    _, lanes = guard["validate_p2_wave"](settings)
    lane, scope = next(item for item in lanes if item[0]["targetMajor"] == major and item[0]["source"] == "postgresql")
    wave, subscription = settings["waveId"], settings["subscriptionId"]
    require(review["waveId"] == wave and review["subscriptionId"] == subscription,
            "Source approval differs from the original wave")
    worker = json.loads(pinned(state / "workers-live-verified.json", review["workersVerifiedSha256"]))
    exact, = [item for item in worker["lanes"] if item["major"] == major and item["scope"] == scope]
    vm_name = f"afhp2-{wave}-postgresql-pg{major}"
    compute = scope + "/providers/Microsoft.Compute/"
    loader = compute + "virtualMachines/" + vm_name
    disk = compute + "disks/" + vm_name + "-source-data"
    require(worker["waveId"] == wave and worker["enrollmentSha256"] == review["enrollmentSha256"]
            and exact["lease"] == lane["leaseId"] and exact["resources"]["vm"] == loader
            and exact["resources"]["source"] == disk and what_if["is_uuid"](exact["vmId"]),
            "Worker receipt not bound to the exact loader and source disk")
    pinned(state / "live-enrollment.json", review["enrollmentSha256"])
    handoff = json.loads(pinned(handoff_path, review["handoffSha256"]))
    detached = json.loads(pinned(detach_path, review["detachedSha256"]))
    cert = pinned(ca_path, review["clientCaSha256"])
    expected_executable = review["executableSha256"]
    require(handoff["disk"] == detached["disk"] == disk and detached["lease"] == lane["leaseId"]
            and detached["handoffSha256"] == review["handoffSha256"] and detached["publicCaSha256"] == review["clientCaSha256"]
            and what_if["is_uuid"](detached["diskUniqueId"])
            and handoff["executableSha256"] == expected_executable
            and re.fullmatch(r"[a-f0-9]{64}", expected_executable), "Bundle and detachment proofs do not match the reviewed disk")
    start, deadline, detached_at = (at(value) for value in (settings["startedAtUtc"], lane["deadlineUtc"], detached["observedAtUtc"]))
    checked = now()
    require(start <= at(worker["checkedAtUtc"]) <= detached_at <= checked
            and deadline - checked > prepare["SOURCE_SUBMIT_RUNWAY"],
            "Source handoff is stale or no longer has the original 14h submission runway")
    require(len(cert) < 2000, "Pass only the lane's public CA certificate")
    required = review["sourceToolsSha256"]
    require(required.keys() == TOOLS, "Incomplete pinned source renderer and guest tools")
    scripts = {name: pinned(here / name, digest) for name, digest in required.items()}
    template = pinned(state / "source.arm.json", plan["compiledTemplateSha256"]["source.arm.json"])
    arm = json.loads(template)
    vm, = [item for item in arm["resources"] if item["type"] == "Microsoft.Compute/virtualMachines"]
    attach, = vm["properties"]["storageProfile"]["dataDisks"]
    require(arm["variables"]["baseName"] == "[format('afhp2-{0}-postgresql-pg{1}', parameters('wave'), parameters('major'))]"
            and attach == {"lun": 0, "name": "[format('{0}-source-data', variables('baseName'))]", "createOption": "Attach",
                           "managedDisk": {"id": "[resourceId('Microsoft.Compute/disks', format('{0}-source-data', variables('baseName')))]"},
                           "caching": "None", "deleteOption": "Detach"}, "Source ARM does not attach exactly the handed-off disk")
    loader_params = json.loads(pinned(state / "workers.parameters.json", plan["parametersSha256"]["workers.parameters.json"]))["parameters"]
    with tempfile.TemporaryDirectory() as work:
        private = Path(work)
        for name, raw in scripts.items():
            prepare["write_new"](private / name, raw)
        ca = private / "public-ca.crt"
        prepare["write_new"](ca, cert)
        rendered = private / "source.yaml"
        runpy.run_path(str(private / RENDER))["render"](
            str(major), exact["vmIPv4"], handoff["filesystemUUID"], handoff["bundleSha256"], ca, rendered, wave,
        )
        body = rendered.read_bytes()
    values = {"major": str(major), "wave": wave, "leaseId": lane["leaseId"], "loaderIpv4": exact["vmIPv4"],
              "bootstrapCloudInit": body.decode(), "sshPublicKey": loader_params["sshPublicKey"]["value"],
              "administratorUsername": "azureuser", "fallbackShutdownTime": deadline.strftime("%H%M"),
              "reuseExistingSourceResources": False}
    params = (json.dumps(prepare["parameters"](values), indent=2) + "\n").encode()
    ignored = review["ignoredResourceIds"]
    allowed_ignores = {scope.lower(), *(rid.lower() for rid in exact["resources"].values())}
    require(isinstance(ignored, list) and len(ignored) == len({rid.lower() for rid in ignored}) and all(
        rid.lower() in allowed_ignores or rid.lower().startswith(loader.lower() + "/runcommands/") for rid in ignored
    ), "Source review contains an unrelated ignored resource")
    preview_input = {
        "format": "agefreighter-postgresql-p2-preview-v1", "stage": "source", "subscriptionId": subscription,
        "waveId": wave, "fallbackShutdownTime": values["fallbackShutdownTime"], "templateSha256": sha(template),
        "parametersSha256": sha(params), "ignoredResourceIds": ignored,
        "lanes": [{"major": major, "lease_id": lane["leaseId"], "loader_ipv4": exact["vmIPv4"], "cloud_init_sha256": sha(body)}],
    }
    out.mkdir(mode=0o700)
    prepare["write_new"](out / "source.parameters.json", params)
    prepare["write_new"](out / "source-review.json", (json.dumps(preview_input, indent=2) + "\n").encode())
    return readback["save"](out, "source-prepared.json", {
        "live": False, "waveId": wave, "major": major, "disk": disk, "loader": loader, "sourceIp": what_if["SOURCES"][major][1],
        "preparedAtUtc": now().isoformat(),
        "diskUniqueId": detached["diskUniqueId"],
        "filesystemUUID": handoff["filesystemUUID"], "bundleSha256": handoff["bundleSha256"], "cloudInitSha256": sha(body),
        "approvalSha256": approval_sha, "executableSha256": expected_executable, "parametersSha256": sha(params),
        "sourceReviewSha256": sha((out / "source-review.json").read_bytes()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval", "handoff", "detached", "client-ca"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = prepare_source(args.state_dir, args.approval, args.approval_sha256, args.handoff, args.detached, args.client_ca)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration, subprocess.SubprocessError) as err:
        parser.exit(1, f"Source deployment input not prepared: {err}\n")
    print(f"Source input prepared: sha256={result}. No Azure requests.")


if __name__ == "__main__":
    main()
