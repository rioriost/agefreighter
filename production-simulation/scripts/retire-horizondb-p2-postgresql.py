#!/usr/bin/env python3
"""Verify snapshot-first guard retirement and remove only the two exact empty subnet children."""

import argparse
from copy import deepcopy
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess


HERE = Path(__file__).resolve().parent
enrollment = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-enrollment.py"))
readback, guard, automation, preview = (enrollment[k] for k in ("readback", "guard", "automation", "preview"))
need, pin, at, save, sha = (readback[k] for k in ("require", "pinned", "at", "save", "sha"))
network = readback["source_network"]
NETWORK = network["NETWORK"]
FULL = "agefreighter-postgresql-p2-retirement-v2"
LOADERS_ONLY = "agefreighter-postgresql-p2-retirement-loaders-only-v1"
SOURCE_PAIR_INTENT = enrollment["prepare"]["SOURCE_PAIR_INTENT"]
SOURCE_RUNWAY = enrollment["prepare"]["SOURCE_SUBMIT_RUNWAY"]


class Retirement:
    def __init__(self, state, approval_path, approval_sha, *, now=automation["_utc"], request=enrollment["arm"],
                 read_token=automation["_transport"]["read_arm_token"]):
        approval = json.loads(pin(approval_path, approval_sha))
        need(approval["format"] in (FULL, LOADERS_ONLY)
             and approval["removeExactEmptySourceSubnets"] is True and approval["stateDir"] == str(state),
             "Require a separately pinned snapshot-first retirement approval")
        self.loaders_only = approval["format"] == LOADERS_ONLY
        self.state, self.approval_sha = state, approval_sha
        pin(Path(__file__), approval["executorSha256"])
        plan = readback["load_plan"](state, approval["preparedSha256"])
        settings = plan["settings"]
        live = json.loads(pin(state / "live-enrollment.json", approval["enrollmentSha256"]))
        self.retained, self.lanes = guard["validate_p2_wave"](settings)
        self.start, self.started_raw = at(settings["startedAtUtc"]), settings["startedAtUtc"]
        self.deadline, = {at(lane["deadlineUtc"]) for lane, _ in self.lanes}
        self.expiry = self.deadline + timedelta(hours=4)
        self.sub, self.wave, self.date = (settings[k] for k in ("subscriptionId", "waveId", "date"))
        self.network = network["network_base"](self.retained)
        self.vnet = self.network + "/virtualNetworks/" + network["VNET_NAME"]
        self.subnets = {major: self.vnet + f"/subnets/p2-postgres-pg{major}" for major in (17, 18)}
        self.nat = self.network + "/natGateways/afht-20261118-nat"
        self.tiny_nsg = self.network + "/networkSecurityGroups/afht-20261118-nsg"
        need(live["preparedSha256"] == approval["preparedSha256"] and live["settings"] == settings
             and live["principal"] == plan["principal"] and at(live["expiresUtc"]) == self.expiry
             and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings)
             and live["guard"]["enrolledDeletionScopes"] == [scope for _, scope in self.lanes]
             and [lane["deleteTargets"] for lane, _ in self.lanes] == [[scope] for _, scope in self.lanes]
             and [(lane["source"], lane["targetMajor"]) for lane, _ in self.lanes] == [("postgresql", 17), ("postgresql", 18)]
             and self.sub == approval["subscriptionId"] and self.wave == approval["waveId"]
             and plan["sourceSubnetIds"] == list(self.subnets.values()), "Retirement escaped the original paired scopes or lease")
        if self.loaders_only:
            need(not {"sourcePairIntentSha256", "sourceInfrastructureSha256"}.intersection(approval),
                 "A loaders-only approval cannot claim any source deployment evidence")
            self.no_dependent_attempt()
        else:
            pair_sha = approval["sourcePairIntentSha256"]
            pair = json.loads(pin(state / SOURCE_PAIR_INTENT, pair_sha))
            need(approval["sourceInfrastructureSha256"].keys() == {"17", "18"}
                 and pair["format"] == "agefreighter-postgresql-p2-source-pair-intent-v1"
                 and pair["preparedSha256"] == approval["preparedSha256"] and pair["enrollmentSha256"] == approval["enrollmentSha256"]
                 and self.start <= at(pair["atUtc"]) < self.deadline and [item["major"] for item in pair["lanes"]] == [17, 18],
                 "Retirement requires the original durable paired source intent")
        workers = json.loads(pin(state / "workers-live-verified.json", approval["workersVerifiedSha256"]))
        need(workers["enrollmentSha256"] == approval["enrollmentSha256"] and workers["waveId"] == self.wave
             and len(workers["lanes"]) == 2 and self.start <= at(workers["checkedAtUtc"]) < self.deadline,
             "Retirement does not bind the exact worker inventory")
        self.inventory = []
        self.writers = []
        self.unsubmitted = []
        for lane, scope in self.lanes:
            major = lane["targetMajor"]
            lease = lane["leaseId"]
            worker_name = f"afhp2-{self.wave}-postgresql-pg{major}"
            worker, = [v for v in workers["lanes"] if (v["major"], v["scope"], v["lease"]) == (major, scope, lease)]
            compute = scope + "/providers/Microsoft.Compute"
            loader = compute + "/virtualMachines/" + worker_name
            source = loader + "-source"
            writer = scope + "/providers/Microsoft.HorizonDb/clusters/" + worker_name
            deployment = scope + f"/providers/Microsoft.Resources/deployments/p2-{self.wave}-postgresql-source-pg{major}"
            source_disk = compute + "/disks/" + worker_name + "-source-os"
            need(worker["resources"]["vm"] == loader and worker["resources"]["os"] == compute + "/disks/" + worker_name + "-os",
                 "Retirement requires the original loader resource IDs")
            members = [(worker_name, worker)]
            if self.loaders_only:
                self.unsubmitted.append((scope, loader, (
                    (source, guard["COMPUTE_API"]), (source_disk, guard["DISK_API"]),
                    (deployment, guard["RESOURCE_API"]), (writer, guard["HORIZON_API"]),
                )))
            else:
                src = json.loads(pin(state / f"source-pg{major}" / "source-infrastructure-verified.json",
                                     approval["sourceInfrastructureSha256"][str(major)]))
                need(src["format"] == "agefreighter-postgresql-p2-source-infrastructure-v1"
                     and src["major"] == major and src["waveId"] == self.wave and src["pairedIntentSha256"] == pair_sha
                     and src["sourceVm"] == source and src["leaseId"] == lease and src["guestBootVerified"] is False
                     and src["osDisk"] == source_disk and src["deploymentId"] == pair["lanes"][major - 17]["deploymentId"] == deployment
                     and at(workers["checkedAtUtc"]) <= at(pair["atUtc"]) <= at(src["observedAtUtc"]) < self.deadline,
                     "Retirement requires the original source infrastructure receipt")
                members.append((worker_name + "-source", src))
            for name, info in members:
                need(all(preview["is_uuid"](info.get(key)) for key in ("vmId", "osDiskUniqueId")),
                     "Retirement requires the original VM and physical OS disk IDs")
                vm = compute + "/virtualMachines/" + name
                disk = compute + "/disks/" + name + "-os"
                suffix = sha((self.started_raw + disk.lower()).encode())[:16]
                snap = self.retained + f"/providers/Microsoft.Compute/snapshots/afhs-{self.date}-{suffix}"
                self.inventory.append({"vm": vm, "vmId": info["vmId"], "disk": disk, "diskUniqueId": info["osDiskUniqueId"],
                                       "snapshot": snap, "lease": lease})
            self.writers.append((scope, writer))
        self.now, self.request, self.read_token = now, request, read_token
        self.token, self.expires = None, None
        self.read_by = self.expiry

    def no_dependent_attempt(self):
        attempts = [self.state / SOURCE_PAIR_INTENT, self.state / "writers" / "writer-apply-intent.json"]
        attempts.extend(self.state / f"source-pg{major}" / "source-apply-intent.json" for major in (17, 18))
        need(not any(path.exists() or path.is_symlink() for path in attempts),
             "A source or writer apply was attempted; loaders-only retirement is not available")

    def seconds(self, cutoff):
        remaining = min(8, (cutoff - self.now()).total_seconds())
        need(remaining > 0, "Original retirement window expired")
        return remaining

    def send(self, method, path, api, cutoff):
        if self.token is None or self.expires <= self.now() + timedelta(seconds=10):
            self.token, self.expires = self.read_token(self.sub, self.seconds(cutoff))
            need(self.expires > self.now() + timedelta(seconds=10), "ARM token cannot cover retirement readback")
        result = self.request(self.token, method, path + "?api-version=" + api, None, self.seconds(cutoff))
        self.seconds(cutoff)
        return result

    def get(self, path, api=NETWORK, *, cutoff=None, missing=False, collection=False):
        status, raw = self.send("GET", path, api, self.read_by if cutoff is None else cutoff)
        if missing and status == 404:
            return None
        need(status == 200, f"Retirement point read returned HTTP {status}: {path}")
        row = json.loads(raw)
        need(collection or row["id"].lower() == path.lower(), "Retirement GET returned a different resource")
        return row

    def freeze(self):
        need(self.start <= self.now() < self.deadline, "Freeze physical OS disk evidence before the guard retires the wave")
        need(not (self.state / "retirement-frozen.json").exists(), "Original retirement evidence already frozen")
        if self.loaders_only:
            need(self.now() >= self.deadline - SOURCE_RUNWAY, "Wait until the original source-submit window has closed")
            self.no_dependent_attempt()
        for lane, scope in self.lanes:
            row = self.get(scope, guard["RESOURCE_API"], cutoff=self.deadline)
            guard["verify_p2_group"](row, lane)
            need(row["tags"]["qualificationLease"] == lane["leaseId"], "Retirement lane changed before OS disk freeze")
        if self.loaders_only:
            for scope, loader, expected_absent in self.unsubmitted:
                rows = self.get(scope + "/resources", guard["RESOURCE_API"], cutoff=self.deadline, collection=True)
                vms = [r["id"].lower() for r in rows["value"] if r["type"].lower() == "microsoft.compute/virtualmachines"]
                need(not rows.get("nextLink") and vms == [loader.lower()],
                     "Loaders-only retirement requires exactly one original VM per lane in the complete inventory")
                for rid, api in expected_absent:
                    need(self.get(rid, api, cutoff=self.deadline, missing=True) is None,
                         "Source deployment, VM, OS disk or writer exists; loaders-only retirement blocked")
        for entry in self.inventory:
            vm = self.get(entry["vm"], guard["COMPUTE_API"], cutoff=self.deadline)
            disk = self.get(entry["disk"], guard["DISK_API"], cutoff=self.deadline)
            props, storage = disk["properties"], vm["properties"]["storageProfile"]["osDisk"]
            need(vm["properties"]["vmId"] == entry["vmId"] and vm["tags"]["qualificationLease"] == entry["lease"]
                 and vm["location"] == disk["location"] == "japaneast"
                 and disk["managedBy"].lower() == entry["vm"].lower() and storage["managedDisk"]["id"].lower() == entry["disk"].lower()
                 and props["provisioningState"] == "Succeeded" and props["diskSizeGB"] == 128
                 and props["uniqueId"] == entry["diskUniqueId"],
                 "Original 128GiB OS disk does not match the admitted VM")
        need(len({row["diskUniqueId"].lower() for row in self.inventory}) == len(self.inventory), "Duplicate physical OS disks")
        if self.loaders_only:
            self.no_dependent_attempt()
        self.seconds(self.deadline)
        return save(self.state, "retirement-frozen.json", {
            "approvalSha256": self.approval_sha, "observedAtUtc": self.now().isoformat(), "osDisks": self.inventory,
            "sourceNeverSubmitted": self.loaders_only,
        })

    def evidence(self, digest):
        need(self.deadline <= self.now() < self.read_by, "Retirement verification has not reached cutoff or timed out")
        frozen = json.loads(pin(self.state / "retirement-frozen.json", digest))
        need(frozen["approvalSha256"] == self.approval_sha and self.start <= at(frozen["observedAtUtc"]) < self.deadline,
             "Use the original frozen physical OS disk inventory")
        need(frozen["sourceNeverSubmitted"] is self.loaders_only, "Frozen retirement scope differs from the original mode")
        if self.loaders_only:
            self.no_dependent_attempt()
            need(at(frozen["observedAtUtc"]) >= self.deadline - SOURCE_RUNWAY,
                 "Loaders-only retirement evidence predates the source-submit cutoff")
        for scope, writer in self.writers:
            for rid, api in ((scope, guard["RESOURCE_API"]), (writer, guard["HORIZON_API"])):
                need(self.get(rid, api, missing=True) is None, f"Guard has not retired the exact group or writer: {rid}")
        for entry, row in zip(self.inventory, frozen["osDisks"], strict=True):
            need(row == entry, "Original OS disk inventory differs")
            snap = self.get(entry["snapshot"], guard["SNAPSHOT_API"])
            p = snap["properties"]
            c = p["creationData"]
            need(p["provisioningState"] == "Succeeded" and p["incremental"] is True
                 and p["publicNetworkAccess"] == "Disabled" and p["networkAccessPolicy"] == "DenyAll"
                 and snap["sku"]["name"] == "Standard_LRS" and snap["location"] == "japaneast"
                 and c["createOption"] == "Copy" and c["sourceResourceId"].lower() == entry["disk"].lower()
                 and c["sourceUniqueId"].lower() == row["diskUniqueId"].lower()
                 and at(frozen["observedAtUtc"]) <= at(p["timeCreated"]) <= self.now(),
                 "Guard snapshot lacks private provenance from the original physical OS disk")
        return frozen["osDisks"]

    def protected(self, *, subnets_absent=False):
        parent = self.get(self.vnet)
        p = parent["properties"]
        need(parent["location"] == "japaneast" and p["provisioningState"] == "Succeeded", "Retained VNet is not ready")
        source_ids = {rid.lower() for rid in self.subnets.values()}
        need(not subnets_absent or source_ids.isdisjoint(v["id"].lower() for v in p["subnets"]),
             "Original source subnet still appears in the retained VNet")
        subnets = {v["name"]: v["properties"] for v in p["subnets"] if v["id"].lower() not in source_ids}
        tiny = subnets["tiny"]
        need(tiny["natGateway"]["id"].lower() == self.nat.lower() and tiny["networkSecurityGroup"]["id"].lower() == self.tiny_nsg.lower(),
             "Retained tiny subnet no longer has the original NAT and NSG")
        nat = self.get(self.nat)
        np = nat["properties"]
        public, = [v["id"] for v in np["publicIpAddresses"]]
        need(np["provisioningState"] == "Succeeded" and not np.get("publicIpPrefixes")
             and public.lower().startswith(self.network.lower() + "/publicipaddresses/"), "Retained NAT differs")
        ip = self.get(public)["properties"]
        need(ip["ipAddress"] == preview["NAT_IP"] and ip["publicIPAllocationMethod"] == "Static", "Retained NAT IP differs")
        policy_nsgs = {network["policy_nsg"](self.vnet, major): subnet for major, subnet in self.subnets.items()}
        nsgs = {rid: self.get(rid, missing=True) for rid in (self.tiny_nsg, *policy_nsgs)}
        need(nsgs[self.tiny_nsg] is not None, "Original retained NSG is missing")
        protected_nsg = {}
        for rid, row in nsgs.items():
            if row is not None:
                np = row["properties"]
                need(row["location"] == "japaneast" and np["provisioningState"] == "Succeeded", "Retained NSG is not ready")
                if rid in policy_nsgs:
                    need(not np.get("networkInterfaces") and all(v["id"].lower() == policy_nsgs[rid].lower()
                             for v in np.get("subnets", ())), "Retained policy NSG is associated with a foreign resource")
                protected_nsg[rid] = {"tags": row.get("tags", {}), "properties": {
                    k: v for k, v in np.items() if k != "subnets" or rid == self.tiny_nsg
                }}
        return {"networkTags": parent.get("tags", {}), "networkProperties": {k: v for k, v in p.items() if k != "subnets"},
                "retainedSubnets": subnets, "nat": {"id": nat["id"], "properties": nat["properties"]}, "retainedNsgs": protected_nsg}

    def claim_path(self, major):
        return self.state / f"retirement-subnet-delete-intent-pg{major}.json"

    def require_protected_unchanged(self, baseline, current, removed):
        if baseline == current:
            return
        expected = deepcopy(baseline)
        for major in removed:
            rid = network["policy_nsg"](self.vnet, major)
            before = expected["retainedNsgs"].get(rid, {}).get("properties", {}).get("defaultSecurityRules")
            after = current["retainedNsgs"].get(rid, {}).get("properties", {}).get("defaultSecurityRules")
            if before == after or before is None or after is None or len(before) != len(after):
                continue
            nsg = self.get(rid)
            props = nsg["properties"]
            need(not props.get("subnets") and not props.get("networkInterfaces") and props.get("securityRules") == []
                 and props["defaultSecurityRules"] == after, "Detached policy NSG no longer matches the exact readback")
            # Subnet detach can advance default-rule ETags to the retained NSG's revision.
            for old, live in zip(before, after, strict=True):
                if old.get("etag") != live.get("etag"):
                    need(isinstance(nsg.get("etag"), str) and live.get("etag") == nsg["etag"],
                         "Default-rule ETag does not match the detached policy NSG")
                    old["etag"] = live["etag"]
        need(expected == current, "Retained VNet, subnet, NAT or NSG changed")

    def claims(self, digest):
        results = []
        for major, rid in self.subnets.items():
            path = self.claim_path(major)
            if path.exists():
                row = json.loads(path.read_bytes())
                need(row["approvalSha256"] == self.approval_sha and row["frozenSha256"] == digest and row["subnetId"] == rid
                     and self.deadline <= at(row["atUtc"]) < self.expiry, "Subnet deletion claim differs from the original retirement")
                results.append(row)
        return results

    def remove_subnet(self, major, digest):
        path = self.claim_path(major)
        need(not path.exists(), "Subnet deletion already attempted; observe only")
        need(self.deadline <= self.now() < self.expiry, "Subnet deletion is outside the original cutoff and guard expiry")
        self.read_by = self.expiry
        self.evidence(digest)
        protected = self.protected()
        claims = self.claims(digest)
        need(len(claims) == major - 17, "Remove PG17 first and verify its 404 before removing PG18")
        for previous, claim in zip(self.subnets, claims):
            need(self.get(claim["subnetId"], missing=True) is None, "The original subnet deletion has not reached 404")
            self.require_protected_unchanged(claim["protected"], protected, (previous,))
        target = network["check_subnet"](self.get, self.vnet, major, empty=True)
        rid = self.subnets[major]
        save(self.state, path.name, {
            "approvalSha256": self.approval_sha, "frozenSha256": digest, "subnetId": rid, "atUtc": self.now().isoformat(),
            "protected": protected, "subnetEtag": target["etag"],
        })
        need(network["check_subnet"](self.get, self.vnet, major, empty=True)["etag"] == target["etag"],
             "Approved empty subnet changed before deletion; do not replay")
        try:
            status, _ = self.send("DELETE", rid, NETWORK, self.expiry)
        except (OSError, http.client.HTTPException) as err:
            raise RuntimeError("Subnet deletion outcome unknown; only observe the original request") from err
        need(status in (200, 202, 204), f"Subnet DELETE returned HTTP {status}; only observe the original request")

    def observe(self, digest):
        path = "retirement-independently-verified.json"
        need(not (self.state / path).exists(), "Retirement verification already recorded")
        self.read_by = self.now() + timedelta(minutes=2)
        evidence = self.evidence(digest)
        claims = self.claims(digest)
        need(len(claims) == 2, "Cannot verify retirement before both original subnet deletion claims")
        for rid in self.subnets.values():
            need(self.get(rid, missing=True) is None, "Original subnet deletion has not reached 404")
        protected = self.protected(subnets_absent=True)
        for claim in claims:
            self.require_protected_unchanged(claim["protected"], protected, self.subnets)
        self.seconds(self.read_by)
        return save(self.state, path, {
            "waveId": self.wave, "verifiedAtUtc": self.now().isoformat(), "groupsAndWritersAbsent": [scope for scope, _ in self.writers],
            "sourceSubnetsAbsent": list(self.subnets.values()), "privateSnapshots": sorted(v["snapshot"] for v in evidence),
            "retainedNetworkUnchanged": True, "frozenSha256": digest, "approvalSha256": self.approval_sha,
            "sourceNeverSubmitted": self.loaders_only,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--frozen-sha256")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--remove-subnet", type=int, choices=(17, 18))
    mode.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    if not args.freeze and not args.frozen_sha256:
        parser.error("Subnet deletion and observation require the original --frozen-sha256")
    os.umask(0o077)
    try:
        retirement = Retirement(args.state_dir, args.approval, args.approval_sha256)
        if args.freeze:
            digest = retirement.freeze()
            print(f"{len(retirement.inventory)} original OS disk identities frozen: sha256={digest}. No Azure changes.")
        elif args.observe:
            digest = retirement.observe(args.frozen_sha256)
            print(f"Snapshot-first retirement verified: sha256={digest}")
        else:
            retirement.remove_subnet(args.remove_subnet, args.frozen_sha256)
            print("One empty subnet DELETE accepted; reconcile only after completion.")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Exact retirement not verified: {err}\n")


if __name__ == "__main__":
    main()
