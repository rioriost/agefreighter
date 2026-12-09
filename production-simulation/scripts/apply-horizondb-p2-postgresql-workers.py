#!/usr/bin/env python3
"""Apply or reconcile the exact successor source-subnet and loader stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import http.client
import ipaddress
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import time
from types import SimpleNamespace
import uuid


HERE = Path(__file__).resolve().parent
enrollment = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-enrollment.py"))
readback, prepare, preview, guard, automation = (enrollment[k] for k in ("readback", "prepare", "preview", "guard", "automation"))
require, pinned, at = (readback[k] for k in ("require", "pinned", "at"))
NETWORK = "2024-07-01"
STAGES = {"subnets": ("group", "subnets.arm.json"), "workers": ("sub", "wave.arm.json")}
TINY_NET = ipaddress.IPv4Network("10.86.1.0/24")


class Workers:
    def __init__(self, state, approval, approval_sha, *, now=automation["_utc"], request=enrollment["arm"],
                 read_token=automation["_transport"]["read_arm_token"], quota=readback["capacity"],
                 az=subprocess.check_output, sleep=time.sleep):
        approval = json.loads(pinned(approval, approval_sha))
        require(approval["format"] == "agefreighter-postgresql-p2-worker-activation-v1"
                and approval["applyPrivateWorkers"] is True and approval["stateDir"] == str(state),
                "Require a separately pinned worker approval")
        pinned(Path(__file__), approval["executorSha256"])
        self.state, self.approval_sha, self.approval = state, approval_sha, approval
        self.plan_sha, self.enrollment_sha = approval["preparedSha256"], approval["enrollmentSha256"]
        self.plan = readback["load_plan"](state, self.plan_sha)
        raw = pinned(state / "live-enrollment.json", self.enrollment_sha)
        live = json.loads(raw)
        settings = self.plan["settings"]
        require(live["preparedSha256"] == self.plan_sha and live["settings"] == settings
                and live["principal"] == self.plan["principal"]
                and live["guard"]["sourceSha256"] == self.plan["guard"]["sourceSha256"],
                "Live enrollment differs from pinned preparation")
        self.retained, self.lanes = guard["validate_p2_wave"](settings)
        self.sub, self.wave = settings["subscriptionId"], settings["waveId"]
        self.vnet = self.retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
        self.start = at(settings["startedAtUtc"])
        self.submit_by = self.start + timedelta(minutes=20)
        self.deadline, = {at(lane["deadlineUtc"]) for lane, _ in self.lanes}
        self.read_by = min(self.start + timedelta(minutes=30), self.deadline)
        self.now, self.request, self.read_token, self.quota, self.az, self.sleep = now, request, read_token, quota, az, sleep
        self.token, self.expires = None, None
        require(approval["waveId"] == self.wave and approval["subscriptionId"] == self.sub
                and [(lane["source"], lane["targetMajor"]) for lane, _ in self.lanes] == [("postgresql", 17), ("postgresql", 18)]
                and self.plan["sourceSubnetIds"] == [self.vnet + f"/subnets/p2-postgres-pg{m}" for m in (17, 18)],
                "Worker activation does not match the paired lease")
        self.gate = automation["GuardReadback"](
            raw, self.enrollment_sha, self.plan["approvedProjectedMtdUSD"], now=now, read_token=read_token, get=self.guard_get,
        )

    def seconds(self, maximum, cutoff=None):
        seconds = min(maximum, ((self.read_by if cutoff is None else cutoff) - self.now()).total_seconds())
        require(seconds > 0, "Original worker stage cutoff expired")
        return seconds

    def guard_get(self, token, uri, timeout):
        status, data = self.request(token, "GET", uri, None, timeout)
        require(status == 200, f"Guard point read returned HTTP {status}")
        return data

    def get(self, path, api, *, missing=False, transient_missing=False, collection=False):
        if self.token is None or self.expires <= self.now() + timedelta(seconds=10):
            self.token, self.expires = self.read_token(self.sub, self.seconds(8))
            require(self.expires > self.now() + timedelta(seconds=10), "ARM token cannot cover a point read")
        status, raw = self.request(self.token, "GET", path + "?api-version=" + api, None, self.seconds(8))
        if missing:
            require(status == 404, f"Expected an absent resource, got HTTP {status}: {path}")
            return
        if transient_missing and status == 404:
            return
        require(status == 200, f"Point read returned HTTP {status}: {path}")
        data = json.loads(raw)
        require(collection or data["id"].lower() == path.lower(), "Point read returned a different resource")
        return data

    def deployment(self, stage):
        parent = self.retained if stage == "subnets" else f"/subscriptions/{self.sub}"
        return parent + f"/providers/Microsoft.Resources/deployments/p2-{self.wave}-postgresql-{stage}"

    def check_guard_and_quota(self, until):
        lane, scope = self.lanes[0]
        binding = SimpleNamespace(loader=scope + f"/providers/Microsoft.Compute/virtualMachines/afhp2-{self.wave}-postgresql-pg17",
                                  lease_id=lane["leaseId"], guard_sha=self.gate.digest, start=self.start, deadline=self.deadline)
        with ThreadPoolExecutor(max_workers=2) as pool:
            retain = pool.submit(self.gate, binding, self.deadline - until)
            quota = pool.submit(self.quota, self.sub, self.seconds(30, until))
            return {"scheduledGuard": retain.result(), "regionalQuota": quota.result()}

    def check_groups(self, *, empty=False):
        for lane, scope in self.lanes:
            group = self.get(scope, guard["RESOURCE_API"])
            guard["verify_p2_group"](group, lane)
            require(group["tags"]["qualificationLease"] == lane["leaseId"] and group["tags"]["CostControl"] == "Ignore"
                    and group["properties"]["provisioningState"] == "Succeeded", "Worker group lost its exact lease")
            if empty:
                listing = self.get(scope + "/resources", guard["RESOURCE_API"], collection=True)
                require(listing["value"] == [] and not listing.get("nextLink"), "Worker scope is not empty")

    def tiny(self):
        result = self.get(self.vnet + "/subnets/tiny", NETWORK)["properties"]
        nat = self.retained + "/providers/Microsoft.Network/natGateways/afht-20261118-nat"
        require(result["provisioningState"] == "Succeeded" and result["defaultOutboundAccess"] is False
                and result["addressPrefix"] == str(TINY_NET)
                and result["natGateway"]["id"].lower() == nat.lower(),
                "Existing loader subnet is not in the reviewed state")
        return {key: result.get(key) for key in ("addressPrefix", "defaultOutboundAccess", "natGateway", "networkSecurityGroup", "routeTable")}

    def check_subnets(self):
        for major in (17, 18):
            readback["source_network"]["check_subnet"](lambda path: self.get(path, NETWORK), self.vnet, major, empty=True)

    def input_for(self, stage, path):
        arm_file, params_name = STAGES[stage][1], stage + ".parameters.json"
        reviewed = self.approval["reviewsSha256"][stage]
        template, params = (self.state / name for name in (arm_file, params_name))
        review, arm_bytes, param_bytes = preview["reviewed_inputs"](path, reviewed, template, params)
        require(review["templateSha256"] == self.plan["compiledTemplateSha256"][arm_file]
                and review["parametersSha256"] == self.plan["parametersSha256"][params_name]
                and review["stage"] == stage and review["waveId"] == self.wave and review["subscriptionId"] == self.sub
                and review["fallbackShutdownTime"] == self.deadline.strftime("%H%M")
                and review["lanes"] == [{"major": lane["targetMajor"], "lease_id": lane["leaseId"]} for lane, _ in self.lanes],
                "Preview review differs from exact worker-stage inputs")
        return (path, reviewed, template, params), (arm_bytes, param_bytes)

    def az_until(self, argv, *, timeout):
        return self.az(argv, timeout=self.seconds(timeout, self.submit_by))

    def create(self, stage, inputs):
        kind = STAGES[stage][0]
        scope = ["--location", "japaneast"] if kind == "sub" else [
            "--resource-group", self.retained.rsplit("/", 1)[1], "--mode", "Incremental",
        ]
        with tempfile.TemporaryDirectory() as work:
            arm, params = (Path(work) / name for name in ("template.json", "parameters.json"))
            for dest, data in zip((arm, params), inputs, strict=True):
                dest.write_bytes(data)
            result = self.az_until([
                "az", "deployment", kind, "create", *scope, "--subscription", self.sub,
                "--name", self.deployment(stage).rsplit("/", 1)[1], "--template-file", str(arm),
                "--parameters", "@" + str(params), "--only-show-errors", "-o", "json",
                *(["--no-wait"] if stage == "workers" else []),
            ], timeout=240 if stage == "subnets" else 60)
        if stage == "subnets":
            result = json.loads(result)
            require(result["id"].lower() == self.deployment(stage).lower()
                    and result["properties"]["provisioningState"] == "Succeeded", "Exact source-subnet deployment did not succeed")

    def apply(self, validation, reviews):
        require(not (self.state / "worker-apply-intent.json").exists(), "Worker deployment already attempted; reconcile only")
        require(self.start <= self.now() < self.start + timedelta(minutes=8), "Not in the original worker-start window")
        require(self.approval["reviewsSha256"].keys() == STAGES.keys(), "Both stage reviews are required")
        preview["check_validation"](validation, self.approval["validationSha256"], {
            "format": "agefreighter-postgresql-p2-worker-validation-v1", "passed": True,
            "preparedSha256": self.plan_sha, "enrollmentSha256": self.enrollment_sha,
            "reviewsSha256": self.approval["reviewsSha256"],
        }, tuple(STAGES), self.now(), "Missing exact successor worker validation", scans=("workers",))
        expected = self.tiny()
        self.check_groups(empty=True)
        for subnet in self.plan["sourceSubnetIds"]:
            self.get(subnet, NETWORK, missing=True)
        for stage in STAGES:
            self.get(self.deployment(stage), guard["RESOURCE_API"], missing=True)
        bindings = {stage: self.input_for(stage, reviews[stage]) for stage in STAGES}

        def capture(stage):
            path, review_sha, template, params = bindings[stage][0]
            output = self.state / f"{stage}-preview-{uuid.uuid4().hex}.json"
            return preview["capture_preview"](path, review_sha, output, template, params, run=self.az_until)

        with ThreadPoolExecutor(max_workers=2) as pool:
            passes = dict(zip(STAGES, pool.map(capture, STAGES), strict=True))
        authorization = self.check_guard_and_quota(self.start + timedelta(minutes=8))
        self.seconds(1, self.start + timedelta(minutes=8))
        self.check_groups(empty=True)
        self.seconds(1, self.start + timedelta(minutes=8))
        readback["save"](self.state, "worker-apply-intent.json", {
            "approvalSha256": self.approval_sha, "enrollmentSha256": self.enrollment_sha,
            "previews": passes, "retainedTiny": expected, "admission": authorization, "atUtc": self.now().isoformat(),
        })
        self.create("subnets", bindings["subnets"][1])
        self.check_subnets()
        require(self.tiny() == expected, "Existing loader subnet changed during source-subnet deployment")
        self.check_groups(empty=True)
        second = self.check_guard_and_quota(self.submit_by)
        self.get(self.deployment("workers"), guard["RESOURCE_API"], missing=True)
        readback["save"](self.state, "worker-submit-intent.json", {
            "approvalSha256": self.approval_sha, "deploymentId": self.deployment("workers"),
            "admission": second, "atUtc": self.now().isoformat(),
        })
        self.create("workers", bindings["workers"][1])

    def verify(self, *, wait=False):
        initial = json.loads((self.state / "worker-apply-intent.json").read_bytes())
        submit = json.loads((self.state / "worker-submit-intent.json").read_bytes())
        require(initial["approvalSha256"] == submit["approvalSha256"] == self.approval_sha
                and initial["enrollmentSha256"] == self.enrollment_sha and submit["deploymentId"] == self.deployment("workers"),
                "Reconciliation must use the original worker intents")
        require(not (self.state / "workers-live-verified.json").exists(), "Worker reconciliation already recorded")
        while True:
            deployment = self.get(self.deployment("workers"), guard["RESOURCE_API"], transient_missing=wait)
            provisioning = deployment["properties"]["provisioningState"] if deployment else None
            if provisioning == "Succeeded":
                break
            require(wait and provisioning in {None, "Accepted", "Running"}, "Worker deployment not succeeded; never resubmit")
            self.sleep(self.seconds(5))
        self.check_subnets()
        require(self.tiny() == initial["retainedTiny"], "Original loader subnet changed")
        self.check_groups()
        verified = [self.verify_lane(lane, scope) for lane, scope in self.lanes]
        require(len({lane["vmIPv4"] for lane in verified}) == 2, "Duplicate loader private IP")
        return readback["save"](self.state, "workers-live-verified.json", {
            "waveId": self.wave, "enrollmentSha256": self.enrollment_sha, "checkedAtUtc": self.now().isoformat(), "lanes": verified,
        })

    def verify_lane(self, lane, scope):
        major = lane["targetMajor"]
        name = f"afhp2-{self.wave}-postgresql-pg{major}"
        compute = scope + "/providers/Microsoft.Compute/"
        ids = {
            "vm": compute + "virtualMachines/" + name, "os": compute + "disks/" + name + "-os",
            "fixture": compute + "disks/" + name + "-fixture", "source": compute + "disks/" + name + "-source-data",
            "nic": scope + "/providers/Microsoft.Network/networkInterfaces/" + name + "-nic",
            "uami": scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + name,
            "shutdown": scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + name,
        }
        vm = self.get(ids["vm"], guard["COMPUTE_API"])
        props = vm["properties"]
        disks = props["storageProfile"]
        system = props["securityProfile"]
        nics = [nic["id"].lower() for nic in props["networkProfile"]["networkInterfaces"]]
        power = {value["code"] for value in self.get(ids["vm"] + "/instanceView", guard["COMPUTE_API"], collection=True)["statuses"]}
        nic = self.get(ids["nic"], NETWORK)["properties"]
        ip, = [v["properties"] for v in nic["ipConfigurations"]]
        identity = self.get(ids["uami"], "2024-11-30")["properties"]["principalId"]
        shutdown = self.get(ids["shutdown"], "2018-09-15")["properties"]
        resources = self.get(scope + "/resources", guard["RESOURCE_API"], collection=True)
        require({"PowerState/running", "ProvisioningState/succeeded"} <= power and vm["zones"] == ["1"]
                and vm["tags"]["qualificationLease"] == lane["leaseId"] and props["hardwareProfile"]["vmSize"] == "Standard_D8ds_v5"
                and system["securityType"] == "TrustedLaunch" and system["encryptionAtHost"] is True
                and system["uefiSettings"]["secureBootEnabled"] is system["uefiSettings"]["vTpmEnabled"] is True
                and disks["osDisk"]["managedDisk"]["id"].lower() == ids["os"].lower() and len(disks["dataDisks"]) == 2
                and {disk["lun"]: (disk["managedDisk"]["id"].lower(), disk["deleteOption"]) for disk in disks["dataDisks"]}
                == {0: (ids["fixture"].lower(), "Delete"), 1: (ids["source"].lower(), "Detach")}
                and nics == [ids["nic"].lower()] and not ip.get("publicIPAddress")
                and ip["subnet"]["id"].lower() == (self.vnet + "/subnets/tiny").lower()
                and ipaddress.IPv4Address(ip["privateIPAddress"]) in TINY_NET
                and vm["identity"]["type"] == "UserAssigned" and {key.lower() for key in vm["identity"]["userAssignedIdentities"]} == {ids["uami"].lower()}
                and preview["is_uuid"](props["vmId"]) and preview["is_uuid"](identity) and shutdown["status"] == "Enabled"
                and shutdown["targetResourceId"].lower() == ids["vm"].lower() and shutdown["timeZoneId"] == "UTC"
                and shutdown["dailyRecurrence"]["time"] == self.deadline.strftime("%H%M")
                and not resources.get("nextLink") and {r["id"].lower() for r in resources["value"]} == {i.lower() for i in ids.values()},
                f"PG{major}: live worker differs from the private VM, disk, identity, network or shutdown scope")
        os_disk_unique_id = None
        for kind, size, sku in (("os", 128, "Premium_LRS"), ("fixture", 256, "Premium_LRS"), ("source", 1024, "PremiumV2_LRS")):
            disk = self.get(ids[kind], guard["DISK_API"])
            dp = disk["properties"]
            require(dp["provisioningState"] == "Succeeded" and disk["managedBy"].lower() == ids["vm"].lower()
                    and dp["diskSizeGB"] == size and disk["sku"]["name"] == sku
                    and (kind == "os" or (dp["publicNetworkAccess"] == "Disabled" and dp["networkAccessPolicy"] == "DenyAll")),
                    f"PG{major}: {kind} disk does not have exact live provenance")
            if kind == "os":
                os_disk_unique_id = dp.get("uniqueId")
        require(preview["is_uuid"](os_disk_unique_id), f"PG{major}: missing physical loader OS disk identity")
        return {"major": major, "scope": scope, "lease": lane["leaseId"], "vmIPv4": ip["privateIPAddress"],
                "loaderPrincipal": identity, "vmId": props["vmId"], "osDiskUniqueId": os_disk_unique_id,
                "resources": ids, "power": sorted(power)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    for arg in ("validation", "subnets-review", "workers-review"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if args.apply and not (args.validation and args.subnets_review and args.workers_review):
        parser.error("--apply requires successor validation and both stage reviews")
    os.umask(0o077)
    try:
        run = Workers(args.state_dir, args.approval, args.approval_sha256)
        if args.apply:
            run.apply(args.validation, {"subnets": args.subnets_review, "workers": args.workers_review})
        digest = run.verify(wait=args.apply)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Private workers not verified: {err}\n")
    print(f"Private PostgreSQL P2 workers verified: sha256={digest}. No source or writer deployed.")


if __name__ == "__main__":
    main()
