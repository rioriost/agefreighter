#!/usr/bin/env python3
"""Reconcile the exact Neo4j data disk on the loader, detached, and on the source."""

import argparse
from datetime import timedelta
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import uuid


HERE = Path(__file__).resolve().parent
source = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-source.py"))
automation = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
network = runpy.run_path(str(HERE / "horizondb-p2-postgresql-network.py"))
prep, guard = source["prep"], source["guard"]
require, pinned, sha = (prep[key] for key in ("require", "pinned", "sha"))
transport = automation["_transport"]
at = guard["timestamp"]
FORMAT = source["HANDOFF_FORMAT"]
SHA = re.compile(r"[a-f0-9]{64}")
STAGE = "p2-neo4j44-stage-source"
RETIREMENT_RESERVE = timedelta(minutes=15)


class Handoff:
    def __init__(self, state, prepared_sha, enrollment_sha, major, *, terminal=False, command_read_by=None, now=transport["utc"],
                 read_token=transport["read_arm_token"], request=transport["command_request"], boot_log=transport["boot_log"]):
        self.plan = json.loads(pinned(state / "prepared.json", prepared_sha))
        require(self.plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and self.plan["live"] is False
                and self.plan["source"] == "neo4j44", "require the sealed offline Neo4j clean plan")
        pinned(Path(__file__), self.plan["sourceHandoffVerifierSha256"])
        settings = self.plan["settings"]
        retained, lanes = guard["validate_p2_wave"](settings)
        require(settings["waveId"] == prep["WAVE"] and type(major) is int and major in (17, 18),
                "not the approved Neo4j clean lane")
        self.lane, self.scope = next(item for item in lanes if item[0]["targetMajor"] == major)
        self.settings, self.retained = settings, retained
        live = json.loads(pinned(state / "live-enrollment.json", enrollment_sha))
        self.started, self.deadline = (at(self.lane[key]) for key in ("startedAtUtc", "deadlineUtc"))
        self.observed_enrollment = at(live["checkedAtUtc"])
        cutoff = self.deadline - prep["CLEAN_RUNWAY"]
        read_until = self.deadline - RETIREMENT_RESERVE if terminal else cutoff
        current = now()
        require(live["format"] == "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1" and live["live"] is True
                and live["preparedSha256"] == prepared_sha and live["settings"] == settings
                and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings)
                and at(self.plan["lastPrelaunchUtc"]) == cutoff
                and self.started <= self.observed_enrollment < cutoff and self.observed_enrollment <= current < read_until,
                "handoff requires original enrollment and remaining readback runway")
        self.major, self.lease, self.subscription = major, self.lane["leaseId"], settings["subscriptionId"]
        self.prepared_sha, self.enrollment_sha = prepared_sha, enrollment_sha
        self.now, self.request, self.boot_log = now, request, boot_log
        if command_read_by is None:
            command_read_by = current + automation["READBACK_WINDOW"]
        else:
            require(current < command_read_by <= current + automation["NEO4J_COMMAND_READBACK_WINDOW"],
                    "Run Command readback must fit the original approval window")
        self.cutoff = min(read_until, command_read_by)
        self.token, self.token_expires = read_token(self.subscription, self.seconds())
        require(self.token_expires > self.cutoff, "ARM token cannot cover the original handoff readback")
        self.name = f"afhp2-{prep['WAVE']}-neo4j44-pg{major}"
        compute = self.scope + "/providers/Microsoft.Compute/"
        self.loader, self.vm = (compute + "virtualMachines/" + name for name in (self.name, self.name + "-source"))
        self.disk, self.fixture = (compute + "disks/" + self.name + suffix for suffix in ("-source-data", "-fixture"))
        self.nic = self.scope + "/providers/Microsoft.Network/networkInterfaces/" + self.name + "-nic"
        net = self.scope + "/providers/Microsoft.Network/"
        self.source_nic = net + "networkInterfaces/" + self.name + "-source-nic"
        self.source_nsg = net + "networkSecurityGroups/" + self.name + "-source-nsg"
        self.source_os = compute + "disks/" + self.name + "-source-os"
        self.source_schedule = self.scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + self.name + "-source"
        self.vnet = network["network_base"](retained) + "/virtualNetworks/" + network["VNET_NAME"]
        self.subnet = self.vnet + f"/subnets/p2-neo4j44-pg{major}"
        self.ip = prep["preview"]["NEO4J44_SOURCES"][major][1]
        group = self.resource(self.scope, guard["RESOURCE_API"])
        guard["verify_p2_group"](group, self.lane)
        require(group["location"] == "japaneast" and group["tags"]["qualificationLease"] == self.lease
                and group["properties"]["provisioningState"] == "Succeeded"
                and not any(k.lower() == "costcontrol" for k in group["tags"]), "Neo4j handoff group lease changed")

    def seconds(self, maximum=8):
        remaining = min(maximum, (self.cutoff - self.now()).total_seconds())
        require(remaining > 0, "Neo4j handoff readback cutoff expired")
        return remaining

    def get(self, path, api, query="", *, cutoff=None):
        bound = self.cutoff if cutoff is None else min(self.cutoff, cutoff)
        return transport["point_read"](self.request, self.token, path + "?api-version=" + api + query,
                                       bound, now=self.now)

    def resource(self, path, api=network["NETWORK"], *, missing=False, query=""):
        row = self.get(path, api, query)
        if row is None and missing:
            return None
        require(row is not None and row["id"].lower() == path.lower(), "missing or different handoff resource: " + path)
        return row

    def compute(self, path, *, missing=False):
        vm = self.resource(path, guard["COMPUTE_API"], missing=missing)
        if vm is not None:
            p = vm["properties"]
            require(vm["location"] == "japaneast" and vm["zones"] == ["1"] and vm["tags"]["qualificationLease"] == self.lease
                    and p["provisioningState"] == "Succeeded" and p["storageProfile"]["diskControllerType"] == "SCSI",
                    "handoff VM has a different lease, zone, or disk controller")
        return vm

    def disk_id(self, owner):
        disk = self.resource(self.disk, guard["DISK_API"])
        p = disk["properties"]
        require(disk["location"] == "japaneast" and disk["zones"] == ["1"] and disk["sku"]["name"] == "PremiumV2_LRS"
                and disk["tags"]["qualificationLease"] == self.lease and (disk.get("managedBy") or "").lower() == owner.lower()
                and not disk.get("managedByExtended") and p.get("maxShares", 1) == 1
                and p["diskSizeGB"] == 1024 and p["provisioningState"] == "Succeeded"
                and p["publicNetworkAccess"] == "Disabled" and p["networkAccessPolicy"] == "DenyAll"
                and p["diskState"] == ("Attached" if owner else "Unattached"), "original sealed data disk is not in the expected state")
        return str(uuid.UUID(p["uniqueId"]))

    def fixture_id(self):
        body = self.resource(self.fixture, guard["DISK_API"])
        p = body["properties"]
        require(body["location"] == "japaneast" and body["zones"] == ["1"] and body["sku"]["name"] == "Premium_LRS"
                and body["tags"]["qualificationLease"] == self.lease and (body.get("managedBy") or "").lower() == self.loader.lower()
                and not body.get("managedByExtended") and p["diskSizeGB"] == 256 and p["diskState"] == "Attached"
                and p["provisioningState"] == "Succeeded" and p["publicNetworkAccess"] == "Disabled"
                and p["networkAccessPolicy"] == "DenyAll", "original fixture disk is not privately attached to the original loader")
        return str(uuid.UUID(p["uniqueId"]))

    @staticmethod
    def attachments(vm):
        rows = vm["properties"]["storageProfile"]["dataDisks"]
        result = {d["lun"]: (d["managedDisk"]["id"].lower(), d["deleteOption"], d["caching"]) for d in rows}
        require(len(result) == len(rows), "VM reported duplicate LUNs")
        return result

    def loader_proof(self, staged):
        loader = self.compute(self.loader)
        require([n["id"].lower() for n in loader["properties"]["networkProfile"]["networkInterfaces"]] == [self.nic.lower()],
                "loader network interface changed")
        nic = self.resource(self.nic)["properties"]
        ip, = [item["properties"] for item in nic["ipConfigurations"]]
        addr = ipaddress.IPv4Address(ip["privateIPAddress"])
        tiny = ipaddress.IPv4Network("10.86.1.0/24")
        require(nic["provisioningState"] == "Succeeded" and nic["virtualMachine"]["id"].lower() == self.loader.lower()
                and not ip.get("publicIPAddress") and ip["subnet"]["id"].lower() == (self.vnet + "/subnets/tiny").lower()
                and tiny.network_address + 4 <= addr < tiny.broadcast_address, "loader is not on its approved private network")
        expected = {0: (self.fixture.lower(), "Delete", "None")}
        if staged:
            expected[1] = (self.disk.lower(), "Detach", "None")
        require(self.attachments(loader) == expected, "loader LUNs differ from the expected handoff state")
        return {"loaderId": self.loader, "loaderVmId": str(uuid.UUID(loader["properties"]["vmId"])), "loaderIPv4": str(addr)}

    def receipt(self, phase):
        self.seconds()
        return {"format": FORMAT, "phase": phase, "major": self.major, "leaseId": self.lease,
                "preparedSha256": self.prepared_sha, "enrollmentSha256": self.enrollment_sha, "observedAtUtc": self.now().isoformat()}

    def attached(self, state, seed_sha):
        require(self.compute(self.vm, missing=True) is None, "source VM already exists before the verified seed handoff")
        pinned(HERE / prep["STAGING_TOOL"], self.plan["commandDependenciesSha256"][prep["STAGING_TOOL"]])
        staging = runpy.run_path(str(HERE / prep["STAGING_TOOL"]))
        seed = json.loads(pinned(state / f"seed-pg{self.major}-verified.json", seed_sha))
        review_sha, intent_sha = (seed[key] for key in ("commandReviewSha256", "commandIntentSha256"))
        review = json.loads(pinned(state / f"seed-pg{self.major}-review.json", review_sha))
        intent = json.loads(pinned(state / f"seed-pg{self.major}-command-intent.json", intent_sha))
        fresh = staging["verify"](self, state, "seed", review, review_sha, intent, intent_sha)
        require(seed.keys() == fresh.keys() and all(seed[key] == value for key, value in fresh.items() if key != "observedAtUtc")
                and at(seed["commandEndedAtUtc"]) <= at(seed["observedAtUtc"]) <= at(fresh["observedAtUtc"])
                and intent["commandId"] == seed["commandId"] and intent["loaderVmId"] == seed["worker"]["loaderVmId"]
                and intent["reviewSha256"] == review_sha and intent["scriptSha256"] == seed["scriptSha256"]
                and intent["bodySha256"] == sha(prep["json_bytes"](review["body"])),
                "attached handoff differs from the original verified seed intent and terminal evidence")
        loader = self.loader_proof(staged=True)
        disk_uuid = self.disk_id(self.loader)
        require(all(seed["worker"][key] == value for key, value in loader.items())
                and seed["worker"]["dataDiskUniqueId"] == disk_uuid, "original seed loader or physical source disk changed")
        return {**self.receipt("attached"), **loader, "dataDiskId": self.disk, "dataDiskUniqueId": disk_uuid,
                "fixtureDiskUniqueId": seed["worker"]["fixtureDiskUniqueId"],
                "stageCommandId": seed["commandId"], "stageScriptSha256": seed["scriptSha256"], "seedVerifiedSha256": seed_sha,
                "handoffMarker": seed["proof"]["handoffMarker"]}

    def prior(self, prior, phase, loader, disk_uuid):
        require(all(prior[key] == value for key, value in self.receipt(phase).items() if key != "observedAtUtc"),
                "handoff receipt belongs to a different stage or lease")
        require(all(prior[key] == value for key, value in loader.items()) and prior["dataDiskId"] == self.disk
                and prior["dataDiskUniqueId"] == disk_uuid and self.observed_enrollment <= at(prior["observedAtUtc"]) <= self.now(),
                "loader or physical source data disk changed after the original handoff")
        require(prior["fixtureDiskUniqueId"] == self.fixture_id(), "physical fixture disk changed after the original handoff")
        return {k: prior[k] for k in ("dataDiskId", "dataDiskUniqueId", "stageCommandId", "stageScriptSha256",
                                      "seedVerifiedSha256", "handoffMarker", "fixtureDiskUniqueId")}

    def detached(self, prior, prior_sha):
        require(self.compute(self.vm, missing=True) is None, "source VM exists before detached handoff readback")
        loader = self.loader_proof(staged=False)
        disk = self.prior(prior, "attached", loader, self.disk_id(""))
        network["check_subnet"](self.resource, self.vnet, self.major, empty=True, source="neo4j44")
        inventory = self.get(self.scope + "/resources", guard["RESOURCE_API"])
        ids = prep["inventory_ids"](self.scope, inventory)
        actual = {rid.lower() for rid in ids}
        require({rid.lower() for rid in (self.loader, self.disk, self.fixture, self.nic)} <= actual,
                "source review inventory lacks the original loader, NIC, or disks")
        require(actual.isdisjoint(rid.lower() for rid in (self.vm, self.source_os, self.source_nic, self.source_nsg, self.source_schedule)),
                "source resources already exist before the reviewed deployment")
        return {**self.receipt("detached"), **loader, **disk, "previousSha256": prior_sha, "laneInventoryIds": ids}

    def source_network(self, vm, loader_ip):
        nic_id, nsg_id = self.source_nic, self.source_nsg
        nic = self.resource(nic_id)["properties"]
        item, = nic["ipConfigurations"]
        ip = item["properties"]
        require([n["id"].lower() for n in vm["properties"]["networkProfile"]["networkInterfaces"]] == [nic_id.lower()]
                and nic["provisioningState"] == "Succeeded" and nic["virtualMachine"]["id"].lower() == self.vm.lower()
                and nic["networkSecurityGroup"]["id"].lower() == nsg_id.lower() and nic["enableIPForwarding"] is False
                and ip["subnet"]["id"].lower() == self.subnet.lower() and ip["privateIPAddress"] == self.ip
                and ip["privateIPAllocationMethod"] == "Static" and not ip.get("publicIPAddress"),
                "frozen source uses unexpected private networking")
        subnet = network["check_subnet"](self.resource, self.vnet, self.major, empty=False, source="neo4j44")
        require([row["id"].lower() for row in subnet["properties"]["ipConfigurations"]] == [item["id"].lower()],
                "source subnet is shared with another consumer")
        nsg = self.resource(nsg_id)["properties"]
        keys = ("priority", "direction", "access", "protocol", "sourceAddressPrefix",
                "sourcePortRange", "destinationAddressPrefix", "destinationPortRange")
        rules = nsg["securityRules"]
        actual = {tuple(row["properties"][key] for key in keys) for row in rules}
        expected = {
            (100, "Inbound", "Allow", "Tcp", loader_ip + "/32", "*", self.ip + "/32", "7687"),
            (110, "Inbound", "Deny", "*", "*", "*", "*", "*"),
            (100, "Outbound", "Deny", "*", "*", "*", "Internet", "*"),
        }
        require(nsg["provisioningState"] == "Succeeded" and len(rules) == len(expected) and actual == expected
                and all(not row["properties"].get(key) for row in rules for key in (
                    "sourcePortRanges", "destinationPortRanges", "sourceAddressPrefixes", "destinationAddressPrefixes",
                    "sourceApplicationSecurityGroups", "destinationApplicationSecurityGroups")),
                "frozen source NSG does not admit only the original loader's Bolt connection")

    def booted(self, prior, prior_sha):
        loader = self.loader_proof(staged=False)
        disk = self.prior(prior, "detached", loader, self.disk_id(self.vm))
        vm = self.compute(self.vm)
        p = vm["properties"]
        require(self.attachments(vm) == {0: (self.disk.lower(), "Detach", "None")}
                and p["hardwareProfile"]["vmSize"] == "Standard_E8bds_v5" and not vm.get("identity")
                and p["osProfile"]["allowExtensionOperations"] is False
                and p["diagnosticsProfile"]["bootDiagnostics"]["enabled"] is True,
                "source VM does not match the isolated frozen data disk and boot contract")
        power = self.get(self.vm + "/instanceView", guard["COMPUTE_API"])
        require(power is not None and {"ProvisioningState/succeeded", "PowerState/running"}
                <= {status["code"] for status in power["statuses"]}, "original frozen source VM is not running")
        schedule = self.resource(self.source_schedule, "2018-09-15")
        shutdown = schedule["properties"]
        require(schedule["tags"]["qualificationLease"] == self.lease
                and shutdown["status"] == "Enabled" and shutdown["taskType"] == "ComputeVmShutdownTask"
                and shutdown["timeZoneId"] == "UTC" and shutdown["dailyRecurrence"]["time"] == self.deadline.strftime("%H%M")
                and shutdown["targetResourceId"].lower() == self.vm.lower(), "source shutdown schedule differs from the original lease")
        self.source_network(vm, loader["loaderIPv4"])
        vm_uuid, os_uuid = guard["neo4j44_os_disk"](
            self.vm, vm, self.source_os, self.resource(self.source_os, guard["DISK_API"]), self.lane)
        pinned(HERE / "horizondb-p2-neo4j44-trust.py", self.plan["sourceTrustSha256"])
        certificate = runpy.run_path(str(HERE / "horizondb-p2-neo4j44-trust.py"))["certificate"]
        log = self.boot_log(self.vm, self.subscription, self.seconds(60))
        require(isinstance(log, str), "boot diagnostics are not yet available for the exact source VM")
        handoff = source["HANDOFF"].fullmatch(disk["handoffMarker"])
        require(handoff is not None and handoff.group(1, 2) == (str(self.major), self.lease), "invalid original disk marker")
        _, fingerprint = certificate(log, str(self.major), self.lease, handoff.group(4))
        prefix = f"P2_NEO4J44_SOURCE_TLS pg{self.major} {self.lease} {handoff.group(4)} {fingerprint} "
        marker = next(line for line in log.splitlines() if line.startswith(prefix))
        require(self.compute(self.vm)["properties"]["vmId"].lower() == vm_uuid and self.disk_id(self.vm) == disk["dataDiskUniqueId"],
                "source VM or data disk changed during boot diagnostics readback")
        return {**self.receipt("booted"), **loader, **disk, "previousSha256": prior_sha, "sourceVmId": vm_uuid,
                "sourceId": self.vm, "sourceOsDiskUniqueId": os_uuid, "sourceIPv4": self.ip, "bootLogSha256": sha(log.encode()),
                "sourceTlsMarker": marker, "sourceCertificateSha256": fingerprint, "sourceParityVerified": False,
                "sourceStoreSha256": handoff[4], "fixtureReceiptSha256": handoff[5], "sourceFixtureSha256": handoff[6],
                "startedAtUtc": self.lane["startedAtUtc"], "deadlineUtc": self.lane["deadlineUtc"],
                "guardConfigSha256": guard["settings_sha256"](self.settings),
                "qualificationSha256": self.plan["qualificationSha256"], "sourceTrustSha256": self.plan["sourceTrustSha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("attached",))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--input-sha256", required=True, help="verified original seed receipt SHA-256")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "handoff requires the original private state directory")
        prefix = f"source-handoff-pg{args.major}"
        output = state / f"{prefix}-{args.phase}.json"
        require(not os.path.lexists(output), "preserve the existing handoff receipt")
        handoff = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        result = handoff.attached(state, args.input_sha256)
        raw = prep["json_bytes"](result)
        prep["write_new"](output, raw)
        print(sha(raw))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 source handoff: {error}\n")


if __name__ == "__main__":
    main()
