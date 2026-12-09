#!/usr/bin/env python3
"""Apply the exact pair of private sources or observe one original lane."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import http.client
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
readback, preview, guard, automation = (enrollment[k] for k in ("readback", "preview", "guard", "automation"))
require, pinned, sha, at = (readback[k] for k in ("require", "pinned", "sha", "at"))
NETWORK = "2024-07-01"
MIN_SOURCE_RUNWAY = enrollment["prepare"]["SOURCE_SUBMIT_RUNWAY"]
TRUST = "horizondb-p2-postgresql-trust.py"
PAIR_INTENT = enrollment["prepare"]["SOURCE_PAIR_INTENT"]
boot_log = automation["_transport"]["boot_log"]


def source_quota(subscription, timeout, *, run=subprocess.check_output):
    keys = {"cores", "standardEBDSv5Family"}
    scope = f"/subscriptions/{subscription}/providers/Microsoft.Compute/locations/japaneast"

    def counts(args, property_):
        blob = run(["az", "quota", *args, "--scope", scope, "--only-show-errors", "-o", "json"], timeout=timeout)
        document = json.loads(blob)
        require(isinstance(document, list), "Expected a complete source VM quota response")
        counters = {}
        for item in document:
            name = item["name"]
            if name in keys:
                v = item["properties"][property_]["value"]
                require(name not in counters and type(v) is int and v >= 0, "Invalid source VM quota counter")
                counters[name] = v
        return counters

    with ThreadPoolExecutor(max_workers=2) as pool:
        limits = pool.submit(counts, ("list",), "limit")
        usage = pool.submit(counts, ("usage", "list"), "usages")
        maximum, used = limits.result(), usage.result()
    require(maximum.keys() == used.keys() == keys and all(used[k] + 32 <= maximum[k] for k in keys),
            "Current VM vCPU quotas no longer cover the paired source reservation")
    return {"limit": maximum, "used": used, "requested": dict.fromkeys(sorted(keys), 32)}


class Source:
    def __init__(self, state, approval_path, approval_sha, *, now=automation["_utc"], request=enrollment["arm"],
                 read_token=automation["_transport"]["read_arm_token"], az=subprocess.check_output, get_boot=boot_log, sleep=time.sleep):
        approval = json.loads(pinned(approval_path, approval_sha))
        require(approval["format"] == "agefreighter-postgresql-p2-source-activation-v1"
                and approval["applyPrivateSource"] is True and approval["stateDir"] == str(state),
                "Require a separately pinned source apply approval")
        pinned(Path(__file__), approval["executorSha256"])
        pinned(HERE / TRUST, approval["trustToolSha256"])
        self.trust = runpy.run_path(str(HERE / TRUST))
        self.state, self.approval, self.approval_sha = state, approval, approval_sha
        self.plan = readback["load_plan"](state, approval["preparedSha256"])
        self.major = approval["major"]
        require(type(self.major) is int and self.major in preview["SOURCES"], "Source approval selects an invalid lane")
        self.out = state / f"source-pg{self.major}"
        require(self.out == self.out.resolve(strict=True) and self.out.is_dir()
                and self.out.stat().st_uid == os.getuid() and self.out.stat().st_mode & 0o777 == 0o700,
                "Require the original private source handoff directory")
        self.handoff = json.loads(pinned(self.out / "source-prepared.json", approval["sourcePreparedSha256"]))
        settings = self.plan["settings"]
        retained, lanes = guard["validate_p2_wave"](settings)
        self.lane, self.scope = next(item for item in lanes if item[0]["targetMajor"] == self.major and item[0]["source"] == "postgresql")
        self.lease = self.lane["leaseId"]
        self.start, self.deadline = at(settings["startedAtUtc"]), at(self.lane["deadlineUtc"])
        self.sub, self.wave = settings["subscriptionId"], settings["waveId"]
        self.vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
        self.subnet = self.vnet + f"/subnets/p2-postgres-pg{self.major}"
        self.prefix, self.ip = preview["SOURCES"][self.major]
        self.name = f"afhp2-{self.wave}-postgresql-pg{self.major}"
        compute = self.scope + "/providers/Microsoft.Compute/"
        network = self.scope + "/providers/Microsoft.Network/"
        self.loader = compute + "virtualMachines/" + self.name
        self.disk = compute + "disks/" + self.name + "-source-data"
        self.vm = self.loader + "-source"
        self.nsg, self.nic = network + "networkSecurityGroups/" + self.name + "-source-nsg", network + "networkInterfaces/" + self.name + "-source-nic"
        self.shutdown = self.scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + self.name + "-source"
        self.os_disk = compute + "disks/" + self.name + "-source-os"
        self.deployment = self.scope + f"/providers/Microsoft.Resources/deployments/p2-{self.wave}-postgresql-source-pg{self.major}"
        require(self.handoff["live"] is False and self.handoff["waveId"] == approval["waveId"] == self.wave
                and self.handoff["major"] == self.major and approval["subscriptionId"] == self.sub
                and self.handoff["disk"] == self.disk and self.handoff["loader"] == self.loader and self.handoff["sourceIp"] == self.ip
                and preview["is_uuid"](self.handoff["diskUniqueId"]),
                "Source handoff targets a different lane")
        raw = pinned(state / "live-enrollment.json", approval["enrollmentSha256"])
        live = json.loads(raw)
        require(live["preparedSha256"] == approval["preparedSha256"] and live["settings"] == settings,
                "Source live enrollment differs from pinned preparation")
        workers = json.loads(pinned(state / "workers-live-verified.json", approval["workersVerifiedSha256"]))
        self.worker, = [item for item in workers["lanes"] if item["major"] == self.major and item["scope"] == self.scope]
        require(workers["waveId"] == self.wave and workers["enrollmentSha256"] == approval["enrollmentSha256"]
                and self.worker["lease"] == self.lease and self.worker["resources"]["vm"] == self.loader
                and self.worker["resources"]["source"] == self.disk, "Worker inventory differs from the original source handoff")
        self.now, self.request, self.read_token, self.az, self.get_boot, self.sleep = now, request, read_token, az, get_boot, sleep
        self.token, self.expires = None, None
        self.gate = automation["GuardReadback"](
            raw, approval["enrollmentSha256"], self.plan["approvedProjectedMtdUSD"], now=now,
            read_token=read_token, get=self.guard_get,
        )
        self.submit_by = self.deadline - MIN_SOURCE_RUNWAY
        self.read_by = self.deadline - timedelta(minutes=15)
        self.review_path = self.out / "source-review.json"
        self.template_path, self.parameters_path = state / "source.arm.json", self.out / "source.parameters.json"
        review, self.template, self.parameters = preview["reviewed_inputs"](
            self.review_path, self.handoff["sourceReviewSha256"], self.template_path, self.parameters_path,
        )
        require(review["stage"] == "source" and review["waveId"] == self.wave and review["subscriptionId"] == self.sub
                and review["templateSha256"] == self.plan["compiledTemplateSha256"]["source.arm.json"]
                and review["parametersSha256"] == self.handoff["parametersSha256"]
                and review["fallbackShutdownTime"] == self.deadline.strftime("%H%M") and review["lanes"] == [{
                    "major": self.major, "lease_id": self.lease, "loader_ipv4": self.worker["vmIPv4"],
                    "cloud_init_sha256": self.handoff["cloudInitSha256"],
                }], "Source What-if inputs do not bind the exact worker and disk handoff")

    def seconds(self, maximum, cutoff=None):
        seconds = min(maximum, ((self.read_by if cutoff is None else cutoff) - self.now()).total_seconds())
        require(seconds > 0, "Source operation exceeded the original cutoff")
        return seconds

    def guard_get(self, token, uri, timeout):
        status, data = self.request(token, "GET", uri, None, timeout)
        require(status == 200, f"Source guard point read returned HTTP {status}")
        return data

    def get(self, path, api, *, absent=False, pending=False, cutoff=None):
        if self.token is None or self.expires <= self.now() + timedelta(seconds=10):
            self.token, self.expires = self.read_token(self.sub, self.seconds(8, cutoff))
            require(self.expires > self.now() + timedelta(seconds=10), "ARM token cannot cover a source point read")
        status, raw = self.request(self.token, "GET", path + "?api-version=" + api, None, self.seconds(8, cutoff))
        self.seconds(1, cutoff)
        if absent:
            require(status == 404, f"Expected an absent source resource, got HTTP {status}: {path}")
            return
        if pending and status == 404:
            return
        require(status == 200, f"Source point read returned HTTP {status}: {path}")
        data = json.loads(raw)
        require(data["id"].lower() == path.lower(), "Source point read returned a different resource")
        return data

    def scope_check(self, *, before, cutoff):
        group = self.get(self.scope, guard["RESOURCE_API"], cutoff=cutoff)
        guard["verify_p2_group"](group, self.lane)
        require(group["tags"]["qualificationLease"] == self.lease and group["tags"]["CostControl"] == "Ignore"
                and group["properties"]["provisioningState"] == "Succeeded", "Exact source group lease changed")
        loader = self.get(self.loader, guard["COMPUTE_API"], cutoff=cutoff)
        nic = self.get(self.worker["resources"]["nic"], NETWORK, cutoff=cutoff)["properties"]
        ip, = [ip["properties"] for ip in nic["ipConfigurations"]]
        require(loader["properties"]["vmId"] == self.worker["vmId"] and loader["tags"]["qualificationLease"] == self.lease
                and ip["privateIPAddress"] == self.worker["vmIPv4"] and not ip.get("publicIPAddress")
                and ip["subnet"]["id"].lower() == (self.vnet + "/subnets/tiny").lower(), "Original loader identity or NIC changed")
        data_disk, = loader["properties"]["storageProfile"]["dataDisks"]
        require(data_disk["lun"] == 0 and data_disk["managedDisk"]["id"].lower() == self.worker["resources"]["fixture"].lower(),
                "Original loader fixture LUN changed after source detachment")
        subnet = readback["source_network"]["check_subnet"](
            lambda path: self.get(path, NETWORK, cutoff=cutoff), self.vnet, self.major, empty=before)
        if not before:
            require([v["id"].lower() for v in subnet["properties"]["ipConfigurations"]]
                    == [(self.nic + "/ipConfigurations/private").lower()],
                    "Source subnet has a foreign consumer")
        disk = self.get(self.disk, guard["DISK_API"], cutoff=cutoff)
        props = disk["properties"]
        require(disk["zones"] == ["1"] and disk["tags"]["qualificationLease"] == self.lease
                and disk["sku"]["name"] == "PremiumV2_LRS" and props["provisioningState"] == "Succeeded" and props["diskSizeGB"] == 1024
                and props["uniqueId"] == self.handoff["diskUniqueId"]
                and props["networkAccessPolicy"] == "DenyAll" and props["publicNetworkAccess"] == "Disabled",
                "Original source-data disk is not an eligible private disk")
        if before:
            require(not disk.get("managedBy") and props["diskState"] == "Unattached", "Exact source disk is still attached")
        else:
            require(disk["managedBy"].lower() == self.vm.lower() and props["diskState"] == "Attached",
                    "Detached disk was not attached to the approved source")

    def az_until(self, argv, *, timeout):
        return self.az(argv, timeout=self.seconds(timeout, self.submit_by))

    def preflight(self, validation_path):
        require(self.start <= self.now() < self.submit_by, "Outside the original source admission window")
        preview["check_validation"](validation_path, self.approval["validationSha256"], {
            "format": "agefreighter-postgresql-p2-source-validation-v1", "passed": True,
            "sourcePreparedSha256": self.approval["sourcePreparedSha256"],
            "sourceReviewSha256": self.handoff["sourceReviewSha256"],
        }, ("source",), self.now(), "Missing exact successor source validation", scans=("source",))
        self.scope_check(before=True, cutoff=self.submit_by)
        for rid, api in ((self.vm, guard["COMPUTE_API"]), (self.os_disk, guard["DISK_API"]),
                         (self.nic, NETWORK), (self.nsg, NETWORK), (self.shutdown, "2018-09-15"),
                         (self.deployment, guard["RESOURCE_API"])):
            self.get(rid, api, absent=True, cutoff=self.submit_by)
        return preview["capture_preview"](
            self.review_path, self.handoff["sourceReviewSha256"], self.out / f"source-preview-{uuid.uuid4().hex}.json",
            self.template_path, self.parameters_path, run=self.az_until,
        )

    def recheck(self):
        self.scope_check(before=True, cutoff=self.submit_by)
        self.get(self.deployment, guard["RESOURCE_API"], absent=True, cutoff=self.submit_by)

    def guard_retain(self):
        binding = SimpleNamespace(loader=self.loader, lease_id=self.lease, guard_sha=self.gate.digest,
                                  start=self.start, deadline=self.deadline)
        return self.gate(binding, MIN_SOURCE_RUNWAY)

    def intent_binding(self):
        return {"major": self.major, "approvalSha256": self.approval_sha,
                "sourcePreparedSha256": self.approval["sourcePreparedSha256"], "deploymentId": self.deployment}

    def submit(self):
        with tempfile.TemporaryDirectory() as work:
            arm, params = (Path(work) / name for name in ("source.arm.json", "source.parameters.json"))
            arm.write_bytes(self.template)
            params.write_bytes(self.parameters)
            self.az_until(["az", "deployment", "group", "create", "--mode", "Incremental", "--subscription", self.sub,
                           "--resource-group", self.scope.rsplit("/", 1)[1], "--name", self.deployment.rsplit("/", 1)[1],
                           "--template-file", str(arm), "--parameters", "@" + str(params),
                           "--no-wait", "--only-show-errors", "-o", "none"], timeout=60)

    def verify_vm(self, cutoff):
        self.scope_check(before=False, cutoff=cutoff)
        vm = self.get(self.vm, guard["COMPUTE_API"], cutoff=cutoff)
        p = vm["properties"]
        storage = p["storageProfile"]
        data, = storage["dataDisks"]
        nic = self.get(self.nic, NETWORK, cutoff=cutoff)["properties"]
        ip, = [ip["properties"] for ip in nic["ipConfigurations"]]
        stop = self.get(self.shutdown, "2018-09-15", cutoff=cutoff)["properties"]
        rules = self.get(self.nsg, NETWORK, cutoff=cutoff)["properties"]["securityRules"]
        actual = {(row["name"], r["direction"], r["access"], r["priority"], r["protocol"], r["sourceAddressPrefix"],
                   r["sourcePortRange"], r["destinationAddressPrefix"], r["destinationPortRange"])
                  for row in rules for r in (row["properties"],)}
        expected = {
            ("lane-loader-postgresql-only", "Inbound", "Allow", 100, "Tcp", self.worker["vmIPv4"] + "/32", "*", self.ip + "/32", "5432"),
            ("deny-other-inbound", "Inbound", "Deny", 110, "*", "*", "*", "*", "*"),
            ("deny-internet-outbound", "Outbound", "Deny", 100, "*", "*", "*", "Internet", "*"),
        }
        image, linux, os_disk = storage["imageReference"], p["osProfile"]["linuxConfiguration"], storage["osDisk"]
        require(preview["is_uuid"](p["vmId"]) and vm["zones"] == ["1"] and vm["tags"]["qualificationLease"] == self.lease
                and vm["location"] == "japaneast"
                and p["provisioningState"] == "Succeeded" and p["hardwareProfile"]["vmSize"] == "Standard_E16bds_v5"
                and p["securityProfile"]["securityType"] == "TrustedLaunch" and p["securityProfile"]["encryptionAtHost"] is True
                and p["securityProfile"]["uefiSettings"]["vTpmEnabled"] is p["securityProfile"]["uefiSettings"]["secureBootEnabled"] is True
                and p["diagnosticsProfile"]["bootDiagnostics"]["enabled"] is True and p["osProfile"]["allowExtensionOperations"] is False
                and linux["provisionVMAgent"] is False and linux["disablePasswordAuthentication"] is True
                and not vm.get("identity") and storage["diskControllerType"] == "SCSI"
                and (image["publisher"], image["offer"], image["sku"], image["exactVersion"])
                == ("Canonical", "ubuntu-24_04-lts", "server", "24.04.202610250")
                and os_disk["managedDisk"]["id"].lower() == self.os_disk.lower()
                and os_disk["diskSizeGB"] == 128 and os_disk["managedDisk"]["storageAccountType"] == "Premium_LRS"
                and data["lun"] == 0 and data["deleteOption"] == "Detach" and data["caching"] == "None"
                and data["managedDisk"]["id"].lower() == self.disk.lower()
                and [n["id"].lower() for n in p["networkProfile"]["networkInterfaces"]] == [self.nic.lower()]
                and nic["enableAcceleratedNetworking"] is True and nic["enableIPForwarding"] is False
                and nic["networkSecurityGroup"]["id"].lower() == self.nsg.lower() and nic["virtualMachine"]["id"].lower() == self.vm.lower()
                and ip["privateIPAddress"] == self.ip and not ip.get("publicIPAddress") and ip["subnet"]["id"].lower() == self.subnet.lower()
                and ip["privateIPAllocationMethod"] == "Static" and ip["privateIPAddressVersion"] == "IPv4"
                and all(not row["properties"].get(key) for row in rules for key in
                        ("sourcePortRanges", "destinationPortRanges", "sourceAddressPrefixes", "destinationAddressPrefixes",
                         "sourceApplicationSecurityGroups", "destinationApplicationSecurityGroups"))
                and len(rules) == len(expected) and actual == expected and stop["status"] == "Enabled"
                and stop["taskType"] == "ComputeVmShutdownTask"
                and stop["targetResourceId"].lower() == self.vm.lower() and stop["timeZoneId"] == "UTC"
                and stop["dailyRecurrence"]["time"] == self.deadline.strftime("%H%M"), "Live source wiring differs from the approved offline VM")
        return p["vmId"]

    def observe_infrastructure(self, *, wait, retirement=False):
        raw = (self.state / PAIR_INTENT).read_bytes()
        intent = json.loads(raw)
        require(intent["format"] == "agefreighter-postgresql-p2-source-pair-intent-v1"
                and intent["preparedSha256"] == self.approval["preparedSha256"]
                and intent["enrollmentSha256"] == self.approval["enrollmentSha256"]
                and [item["major"] for item in intent["lanes"]] == [17, 18]
                and all(intent["lanes"][self.major - 17].get(key) == value for key, value in self.intent_binding().items()),
                "Observe only the original paired source apply")
        require(not (wait and retirement), "Retirement infrastructure observation is point-read only")
        observed = self.now()
        cutoff = (min(self.deadline, observed + timedelta(minutes=2)) if retirement
                  else min(self.read_by, at(intent["atUtc"]) + timedelta(minutes=100)))
        require(self.start <= at(intent["atUtc"]) <= observed < cutoff, "Outside the original source observation window")
        self.seconds(1, cutoff)
        while True:
            result = self.get(self.deployment, guard["RESOURCE_API"], pending=wait, cutoff=cutoff)
            provisioning = result["properties"]["provisioningState"] if result else None
            if provisioning == "Succeeded":
                break
            require(wait and provisioning in {None, "Accepted", "Running"}, "Source deployment not succeeded; never resubmit")
            self.sleep(self.seconds(10, cutoff))
        vm_id = self.verify_vm(cutoff)
        disk = self.get(self.os_disk, guard["DISK_API"], cutoff=cutoff)
        props = disk["properties"]
        require(disk["location"] == "japaneast" and disk["managedBy"].lower() == self.vm.lower()
                and props["provisioningState"] == "Succeeded" and props["diskSizeGB"] == 128
                and preview["is_uuid"](props.get("uniqueId")), "Missing original physical source OS disk")
        name = "source-infrastructure-verified.json"
        proof = {
            "format": "agefreighter-postgresql-p2-source-infrastructure-v1",
            "major": self.major, "waveId": self.wave, "leaseId": self.lease, "sourceVm": self.vm,
            "vmId": vm_id, "osDisk": self.os_disk, "osDiskUniqueId": props["uniqueId"], "deploymentId": self.deployment,
            "pairedIntentSha256": sha(raw), "guestBootVerified": False,
        }
        self.seconds(1, cutoff)
        path = self.out / name
        if path.exists():
            saved_raw = path.read_bytes()
            saved = json.loads(saved_raw)
            require(saved == {**proof, "observedAtUtc": saved["observedAtUtc"]}
                    and at(intent["atUtc"]) <= at(saved["observedAtUtc"]) <= self.now(),
                    "Original infrastructure receipt no longer matches the source VM or OS disk")
            return sha(saved_raw), vm_id, cutoff
        return readback["save"](self.out, name, {**proof, "observedAtUtc": self.now().isoformat()}), vm_id, cutoff

    def observe(self, *, wait):
        require(not (self.out / "source-boot-ready.json").exists(), "Source boot proof already recorded")
        require(not (self.out / "source-boot-rejected.json").exists(), "Original source boot was rejected; do not retry")
        infrastructure_sha, vm_id, cutoff = self.observe_infrastructure(wait=wait)
        bundle = self.handoff["bundleSha256"]
        while True:
            log = self.get_boot(self.vm, self.sub, self.seconds(90, cutoff))
            if log and (f"P2_POSTGRESQL_SOURCE_READY pg{self.major} {bundle} " in log
                        or f"P2_POSTGRESQL_SOURCE_FAILED pg{self.major} {bundle} " in log):
                self.seconds(1, cutoff)
                try:
                    fingerprint = self.trust["fingerprint"](log, str(self.major), bundle)
                except ValueError as err:
                    readback["save"](self.out, "source-boot-rejected.json", {
                        "sourceVm": self.vm, "vmId": vm_id, "leaseId": self.lease, "bundleSha256": bundle,
                        "infrastructureSha256": infrastructure_sha,
                        "bootLogSha256": sha(log.encode()), "reason": str(err), "observedAtUtc": self.now().isoformat(),
                    })
                    raise
                observed_id = self.get(self.vm, guard["COMPUTE_API"], cutoff=cutoff)["properties"]["vmId"]
                require(observed_id == vm_id, "Source VM identity changed during boot diagnostics")
                self.seconds(1, cutoff)
                readback["prepare"]["write_new"](self.out / "source-boot.log", log.encode())
                return readback["save"](self.out, "source-boot-ready.json", {
                    "sourceVm": self.vm, "vmId": vm_id, "leaseId": self.lease, "bundleSha256": bundle,
                    "infrastructureSha256": infrastructure_sha,
                    "bootLogSha256": sha(log.encode()), "certificateSha256": fingerprint, "observedAtUtc": self.now().isoformat(),
                    "sourceParityVerified": False,
                })
            require(wait, "Original source does not have a qualified boot marker yet")
            self.sleep(self.seconds(45, cutoff))


def apply_pair(sources, validations, *, quota=source_quota):
    pair = sorted(zip(sources, validations, strict=True), key=lambda item: item[0].major)
    require([source.major for source, _ in pair] == [17, 18], "Source apply requires one PG17 and one PG18 approval")
    first, second = [source for source, _ in pair]
    require(first.state == second.state and first.sub == second.sub and first.wave == second.wave
            and first.submit_by == second.submit_by
            and first.handoff["executableSha256"] == second.handoff["executableSha256"]
            and first.handoff["diskUniqueId"] != second.handoff["diskUniqueId"]
            and all(first.approval[key] == second.approval[key]
                    for key in ("preparedSha256", "enrollmentSha256", "workersVerifiedSha256")),
            "Source approvals must bind the same paired enrollment, workers, and build with distinct disks")
    require(not (first.state / PAIR_INTENT).exists()
            and all(not (source.out / "source-apply-intent.json").exists() for source, _ in pair),
            "Paired source apply already attempted; observe only")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(source.preflight, validation) for source, validation in pair]
        previews = [job.result() for job in jobs]
    with ThreadPoolExecutor(max_workers=3) as pool:
        retained = pool.submit(first.guard_retain)
        checks = [pool.submit(source.recheck) for source, _ in pair]
        scheduled = retained.result()
        for check in checks:
            check.result()
    # Check before either submission can be counted against the shared quota.
    capacity = quota(first.sub, first.seconds(30, first.submit_by))
    for source, _ in pair:
        source.seconds(1, source.submit_by)
    readback["save"](first.state, PAIR_INTENT, {
        "format": "agefreighter-postgresql-p2-source-pair-intent-v1", "atUtc": first.now().isoformat(),
        "preparedSha256": first.approval["preparedSha256"], "enrollmentSha256": first.approval["enrollmentSha256"],
        "scheduledGuard": scheduled, "regionalQuota": capacity,
        "lanes": [{**source.intent_binding(), "preview": proof} for (source, _), proof in zip(pair, previews, strict=True)],
    })
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(source.submit) for source, _ in pair]
        for job in jobs:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("state-dir", "approval"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--observe", action="store_true")
    mode.add_argument("--observe-infrastructure", action="store_true",
                      help="verify the original Azure VM and disk wiring without reading the guest boot log")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--peer-approval", type=Path)
    parser.add_argument("--peer-approval-sha256")
    parser.add_argument("--peer-validation", type=Path)
    args = parser.parse_args()
    peer_inputs = (args.validation, args.peer_approval, args.peer_approval_sha256, args.peer_validation)
    if (args.apply and not all(peer_inputs)) or (not args.apply and any(peer_inputs)):
        parser.error("--apply requires both approvals and validation receipts; observation uses one original approval")
    os.umask(0o077)
    try:
        source = Source(args.state_dir, args.approval, args.approval_sha256)
        if args.apply:
            peer = Source(args.state_dir, args.peer_approval, args.peer_approval_sha256)
            sources = (source, peer)
            apply_pair(sources, (args.validation, args.peer_validation))
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(lane.observe, wait=True) for lane in sources]
                for lane, job in zip(sources, jobs, strict=True):
                    print(f"PG{lane.major} private source boot verified: sha256={job.result()}. SQL parity is still required.")
            return
        if args.observe_infrastructure:
            digest, _, _ = source.observe_infrastructure(wait=False, retirement=True)
            print(f"PG{source.major} private source infrastructure verified: sha256={digest}. No guest boot or SQL proof.")
            return
        digest = source.observe(wait=False)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Private source boot not verified: {err}\n")
    print(f"Private source boot verified: sha256={digest}. Source SQL parity is still required.")


if __name__ == "__main__":
    main()
