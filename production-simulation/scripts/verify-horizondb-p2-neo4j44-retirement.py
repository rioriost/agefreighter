#!/usr/bin/env python3
"""Verify snapshot-first retirement of the exact full Neo4j clean pair using only Azure GETs."""

import argparse
from contextlib import closing
from datetime import timedelta
import http.client
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
automation = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
network = runpy.run_path(str(HERE / "horizondb-p2-postgresql-network.py"))
guard = prep["guard"]
require, pinned, sha = (prep[name] for name in ("require", "pinned", "sha"))
at = guard["timestamp"]


def _read(token, path, seconds):
    with closing(http.client.HTTPSConnection("management.azure.com", timeout=seconds)) as connection:
        connection.request("GET", path, headers={"Authorization": "Bearer " + token})
        with connection.getresponse() as response:
            return response.status, response.read()


class Retirement:
    def __init__(self, state, prepared_sha, enrollment_sha, *, now=automation["_utc"], read=_read,
                 read_token=automation["_transport"]["read_arm_token"]):
        plan = json.loads(pinned(state / "prepared.json", prepared_sha))
        require(plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and plan["source"] == "neo4j44"
                and plan["settings"]["waveId"] == prep["WAVE"], "require the sealed Neo4j clean enrollment")
        pinned(Path(__file__), plan["retirementVerifierSha256"])
        live = json.loads(pinned(state / "live-enrollment.json", enrollment_sha))
        settings = plan["settings"]
        require(live["format"] == "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1" and live["live"] is True
                and live["preparedSha256"] == prepared_sha and live["settings"] == settings
                and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings),
                "retirement requires the original enrolled lease")
        retained, self.lanes = guard["validate_p2_wave"](settings)
        self.started, self.enrolled = at(settings["startedAtUtc"]), at(live["checkedAtUtc"])
        self.deadline, = {at(lane["deadlineUtc"]) for lane, _ in self.lanes}
        self.expiry = self.deadline + timedelta(hours=4)
        self.prepared_sha, self.enrollment_sha = prepared_sha, enrollment_sha
        self.plan, self.subscription = plan, settings["subscriptionId"]
        self.now, self.read, self.read_token = now, read, read_token
        base = network["network_base"](retained)
        self.vnet = base + "/virtualNetworks/" + network["VNET_NAME"]
        self.nat = base + "/natGateways/afht-20261118-nat"
        self.nsg = base + "/networkSecurityGroups/afht-20261118-nsg"
        self.subnets = {major: f"{self.vnet}/subnets/p2-neo4j44-pg{major}" for major in (17, 18)}
        require(plan["sourceSubnets"] == {str(k): v for k, v in self.subnets.items()}, "retirement subnet scope changed")
        self.disks, self.absent, self.tiny_members = [], [], set()
        for lane, scope in self.lanes:
            name = f"afhp2-{prep['WAVE']}-neo4j44-pg{lane['targetMajor']}"
            provider = scope + "/providers/"
            endpoint = provider + "Microsoft.Network/privateEndpoints/" + name + "-pe"
            self.absent += [(scope, guard["RESOURCE_API"]),
                            (provider + "Microsoft.HorizonDb/clusters/" + name, guard["HORIZON_API"]),
                            (endpoint, network["NETWORK"])]
            self.tiny_members.update({
                endpoint.lower(), (provider + "Microsoft.Network/networkInterfaces/" + name + "-nic").lower(),
                (provider + "Microsoft.Network/networkInterfaces/" + name + "-pe-nic").lower(),
            })
            for worker in (name, name + "-source"):
                disk = provider + "Microsoft.Compute/disks/" + worker + "-os"
                suffix = sha((settings["startedAtUtc"] + disk.lower()).encode())[:16]
                self.disks.append((lane, provider + "Microsoft.Compute/virtualMachines/" + worker, disk,
                                   retained + "/providers/Microsoft.Compute/snapshots/afhs-" + lane["date"] + "-" + suffix))

    def reader(self, boundary):
        cutoff = min(self.now() + timedelta(minutes=2), boundary)

        def seconds():
            remaining = min(8, (cutoff - self.now()).total_seconds())
            require(remaining > 0, "Neo4j retirement readback cutoff expired")
            return remaining

        token, expiry = self.read_token(self.subscription, seconds())
        require(expiry > cutoff, "ARM token cannot cover the retirement readback")

        def get(path, api=network["NETWORK"], *, missing=False, collection=False):
            status, body = self.read(token, path + "?api-version=" + api, seconds())
            seconds()
            if status == 404 and missing:
                return None
            require(status == 200, f"Neo4j retirement GET {path} returned HTTP {status}")
            doc = json.loads(body)
            if collection:
                require(not (doc.get("nextLink") or doc.get("@odata.nextLink")), "incomplete Neo4j lane inventory")
            else:
                require(doc["id"].lower() == path.lower(), "retirement readback returned a different resource")
            return doc

        return get

    def retained_network(self, get, *, absent_subnets=(), retired=False):
        body = get(self.vnet)
        p = body["properties"]
        require(body["location"] == "japaneast" and p["provisioningState"] == "Succeeded", "retained VNet is not ready")
        owned_subnets = {rid.lower() for rid in self.subnets.values()}
        require({rid.lower() for rid in absent_subnets}.isdisjoint(s["id"].lower() for s in p["subnets"]),
                "a retired source subnet still appears in the retained VNet")
        subnets = {s["id"].lower(): s["properties"] for s in p["subnets"] if s["id"].lower() not in owned_subnets}
        tiny = subnets[self.vnet.lower() + "/subnets/tiny"]
        require(tiny["natGateway"]["id"].lower() == self.nat.lower() and tiny["networkSecurityGroup"]["id"].lower() == self.nsg.lower(),
                "retained tiny subnet no longer has the original NAT and NSG")
        for field in ("ipConfigurations", "privateEndpoints"):
            keep = []
            for entry in tiny.get(field, []):
                rid = entry["id"].lower().split("/ipconfigurations/", 1)[0]
                require(not retired or rid not in self.tiny_members, "an original lane endpoint or NIC still uses the retained tiny subnet")
                if rid not in self.tiny_members:
                    keep.append(entry["id"].lower())
            tiny[field] = sorted(keep)
        nat, nsg = (get(id_)["properties"] for id_ in (self.nat, self.nsg))
        require(nat["provisioningState"] == nsg["provisioningState"] == "Succeeded", "retained NAT or NSG is not ready")
        return {"vnet": {k: v for k, v in p.items() if k != "subnets"}, "tags": body.get("tags", {}),
                "subnets": subnets, "nat": nat, "nsg": nsg}

    def freeze(self, state, workers_sha, sources_sha):
        require(self.started <= self.now() < self.deadline, "freeze the original workers before their retirement")
        observed_by = self.now()
        workers = prep["worker_receipt"](state, workers_sha, self.prepared_sha, self.enrollment_sha,
                                         prep["WAVE"], self.enrolled, observed_by)
        originals = {}
        for (lane, scope), worker in zip(self.lanes, workers["lanes"], strict=True):
            major = lane["targetMajor"]
            loader = scope + f"/providers/Microsoft.Compute/virtualMachines/afhp2-{prep['WAVE']}-neo4j44-pg{major}"
            boot = json.loads(pinned(state / f"source-handoff-pg{major}-booted.json", sources_sha[major]))
            claim = json.loads(pinned(state / f"source-apply-pg{major}-intent.json", boot["sourceApplyIntentSha256"]))
            deployment = scope + f"/providers/Microsoft.Resources/deployments/p2-{prep['WAVE']}-neo4j44-source-pg{major}"
            require(claim["format"] == prep["SOURCE_INTENT"] and claim["deploymentId"] == boot["sourceDeploymentId"] == deployment
                    and claim["major"] == boot["major"] == worker["major"] == major
                    and claim["leaseId"] == boot["leaseId"] == worker["leaseId"] == lane["leaseId"]
                    and claim["preparedSha256"] == boot["preparedSha256"] == self.prepared_sha
                    and claim["enrollmentSha256"] == boot["enrollmentSha256"] == self.enrollment_sha
                    and worker["loaderId"] == boot["loaderId"] == loader and boot["sourceId"] == loader + "-source"
                    and claim["loaderVmId"] == boot["loaderVmId"] == worker["loaderVmId"]
                    and boot["phase"] == "booted" and at(workers["observedAtUtc"]) <= at(claim["claimedAtUtc"])
                    <= at(boot["observedAtUtc"]) <= observed_by, "retirement requires original worker and source placement receipts")
            originals[loader] = (worker["loaderVmId"].lower(), worker["diskUniqueIds"]["os"].lower())
            originals[loader + "-source"] = (boot["sourceVmId"].lower(), boot["sourceOsDiskUniqueId"].lower())
        get = self.reader(self.deadline)
        for lane, scope in self.lanes:
            group = get(scope, guard["RESOURCE_API"])
            guard["verify_p2_group"](group, lane)
            require(group["tags"]["qualificationLease"] == lane["leaseId"], "retirement group belongs to another lease")
            records = get(scope + "/resources", guard["RESOURCE_API"], collection=True)["value"]
            actual = sorted(r["id"].lower() for r in records if r["type"].lower() == "microsoft.compute/virtualmachines")
            expected = sorted(vm.lower() for target, vm, _, _ in self.disks if target == lane)
            require(actual == expected, "full retirement inventory requires both original VMs in each lane")
        inventory = []
        for lane, vm, disk, snapshot in self.disks:
            vm_uuid, disk_uuid = guard["neo4j44_os_disk"](
                vm, get(vm, guard["COMPUTE_API"]), disk, get(disk, guard["DISK_API"]), lane,
            )
            require((vm_uuid, disk_uuid) == originals[vm], "physical Neo4j VM or OS disk changed since placement")
            inventory.append({"vm": vm, "vmId": vm_uuid, "disk": disk, "diskUniqueId": disk_uuid, "snapshot": snapshot})
        require(len({row["diskUniqueId"] for row in inventory}) == 4, "physical OS disks are not independent")
        return {"format": "agefreighter-horizondb-p2-neo4j44-retirement-frozen-v1", "osDisks": inventory,
                "preparedSha256": self.prepared_sha, "enrollmentSha256": self.enrollment_sha,
                "workersVerifiedSha256": workers_sha, "sourcesBootedSha256": {str(k): v for k, v in sources_sha.items()},
                "retainedNetwork": self.retained_network(get), "observedAtUtc": self.now().isoformat()}

    def observe(self, state, frozen_sha, *, get=None):
        frozen = json.loads(pinned(state / "retirement-frozen.json", frozen_sha))
        observed = at(frozen["observedAtUtc"])
        require(frozen["format"] == "agefreighter-horizondb-p2-neo4j44-retirement-frozen-v1"
                and frozen["preparedSha256"] == self.prepared_sha and frozen["enrollmentSha256"] == self.enrollment_sha
                and self.started <= observed < min(self.deadline, self.now()), "retirement requires the original OS disk freeze")
        if get is None:
            get = self.reader(self.expiry)
        for path, api in self.absent:
            require(get(path, api, missing=True) is None, f"the original resource is still present: {path}")
        snapshots = []
        for row, (_, vm, disk, snapshot) in zip(frozen["osDisks"], self.disks, strict=True):
            require((row["vm"], row["disk"], row["snapshot"]) == (vm, disk, snapshot), "frozen OS disk scope changed")
            result = get(snapshot, guard["SNAPSHOT_API"])
            props = result["properties"]
            metadata = props["creationData"]
            require(result["location"] == "japaneast" and result["sku"]["name"] == "Standard_LRS"
                    and props["provisioningState"] == "Succeeded" and props["incremental"] is True
                    and props["publicNetworkAccess"] == "Disabled" and props["networkAccessPolicy"] == "DenyAll"
                    and metadata["createOption"] == "Copy" and metadata["sourceResourceId"].lower() == disk.lower()
                    and metadata["sourceUniqueId"].lower() == row["diskUniqueId"]
                    and observed <= at(props["timeCreated"]) <= self.now(), "snapshot does not preserve the original private OS disk")
            snapshots.append(snapshot)
        empty, absent = {}, []
        for major, subnet in self.subnets.items():
            if get(subnet, missing=True) is None:
                absent.append(subnet)
            else:
                row = network["check_subnet"](get, self.vnet, major, empty=True, source="neo4j44")
                empty[subnet] = row["etag"]
        require(self.retained_network(get, absent_subnets=absent, retired=True) == frozen["retainedNetwork"],
                "retained VNet, subnet, NAT or NSG changed")
        return {"format": "agefreighter-horizondb-p2-neo4j44-retirement-readback-v1",
                "frozenSha256": frozen_sha, "verifiedAtUtc": self.now().isoformat(),
                "privateSnapshots": snapshots, "laneResourcesAbsent": [p for p, _ in self.absent],
                "emptySourceSubnets": empty, "sourceSubnetsAbsent": absent, "retainedNetworkUnchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--enrollment-sha256", required=True)
    for arg in ("workers-verified-sha256", "pg17-booted-sha256", "pg18-booted-sha256"):
        parser.add_argument("--" + arg)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--frozen-sha256")
    args = parser.parse_args()
    pins = (args.workers_verified_sha256, args.pg17_booted_sha256, args.pg18_booted_sha256)
    if any((value is not None) != args.freeze for value in pins):
        parser.error("--freeze requires the original worker receipt and both booted source receipts")
    try:
        runner = Retirement(args.state, args.prepared_sha256, args.enrollment_sha256)
        if args.freeze:
            raw = prep["json_bytes"](runner.freeze(args.state, pins[0], {17: pins[1], 18: pins[2]}))
            prep["write_new"](args.state / "retirement-frozen.json", raw)
            print(sha(raw))
        else:
            print(json.dumps(runner.observe(args.state, args.frozen_sha256), indent=2))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"Neo4j 4.4 retirement: {error}\n")


if __name__ == "__main__":
    main()
