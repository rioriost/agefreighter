#!/usr/bin/env python3
"""Apply the approved Neo4j source subnets and paired loaders, or verify them without replay."""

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
import time
from types import SimpleNamespace
import uuid


HERE = Path(__file__).resolve().parent
enroll = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-enrollment.py"))
retire = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-retirement.py"))
writer = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-writer-link.py"))
handoff = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-handoff.py"))
ArmWindow, prep, verify, guard, validation, require, pinned, sha, at, save, utc = (
    enroll[key] for key in ("ArmWindow", "prep", "verify", "guard", "validation", "require", "pinned", "sha", "at", "save", "utc")
)
preview, network, automation = prep["preview"], retire["network"], verify["automation"]
RESOURCES = guard["RESOURCE_API"]
NETWORK = network["NETWORK"]
STAGES = ("subnets", "workers")
APPROVAL = "agefreighter-neo4j44-p2-private-workers-approval-v1"
INTENT = "agefreighter-neo4j44-p2-worker-stage-intent-v1"


class Workers(ArmWindow):
    def __init__(self, state, prepared_sha, input_sha, *, now=utc, request=enroll["arm"],
                 read_token=automation["_transport"]["read_arm_token"], sleep=time.sleep, run=subprocess.check_output):
        plan, lanes, _, started, deadline = validation["load"](state, prepared_sha, "workers", None)
        sub, wave, lower, cutoff, scopes, reviews, bindings, _, expected = validation["stage_inputs"](
            state, prepared_sha, "workers", None, input_sha)
        for name, digest in {
            prep["ENROLL_APPLY_TOOL"]: plan["enrollmentApplyToolSha256"],
            prep["WORKERS_APPLY_TOOL"]: plan["workersApplyToolSha256"],
            Path(verify["__file__"]).name: plan["verifierSha256"],
            Path(retire["__file__"]).name: plan["retirementVerifierSha256"],
            Path(writer["__file__"]).name: plan["writerLinkVerifierSha256"],
            Path(handoff["__file__"]).name: plan["sourceHandoffVerifierSha256"],
            "horizondb-p2-postgresql-network.py": plan["networkVerifierSha256"],
            **plan["commandDependenciesSha256"],
        }.items():
            pinned(HERE / name, digest)
        super().__init__(sub, now, read_token, request, sleep)
        self.state, self.plan, self.lanes, self.wave, self.started, self.deadline = state, plan, lanes, wave, started, deadline
        self.lower, self.last_prelaunch, self.scopes = lower, cutoff, scopes
        self.reviews, self.bindings, self.expected, self.run = reviews, bindings, expected, run
        self.enrollment_sha = expected["enrollmentSha256"]
        self.live = pinned(state / "live-enrollment.json", self.enrollment_sha)
        self.retained = retire["Retirement"](state, prepared_sha, self.enrollment_sha, now=now)
        self.bound = {"preparedSha256": prepared_sha, "enrollmentSha256": self.enrollment_sha, "inputSha256": input_sha,
                      "subscriptionId": sub, "waveId": wave}
        self.deployments = {}
        self.bodies = {}
        for stage, (review, arm, params) in bindings.items():
            _, _, name, _ = preview["deployment_args"](review)
            parent = scopes[0] if stage == "subnets" else f"/subscriptions/{sub}"
            self.deployments[stage] = parent + "/providers/Microsoft.Resources/deployments/" + name
            self.bodies[stage] = enroll["deployment_body"](arm, params, subscription=stage == "workers")

    def guard_get(self, token, uri, timeout):
        require(token == self.token, "scheduled guard not using the original ARM token")
        status, raw = self.request(token, "GET", uri, min(timeout, self.seconds()))
        require(status == 200 and self.seconds() > 0, f"scheduled guard GET returned HTTP {status}")
        return raw

    def az(self, argv, *, timeout):
        raw = self.run(argv, timeout=self.seconds(timeout))
        self.seconds()
        return raw

    def guard_and_quota(self):
        gate = automation["GuardReadback"](self.live, self.enrollment_sha, self.plan["approvedProjectedMtdUSD"],
                                            source="neo4j44", now=self.now, sleep=self.sleep, get=self.guard_get,
                                            read_token=lambda *_: (self.token, self.token_expires))
        lane, scope = self.lanes[0]
        witness = SimpleNamespace(loader=scope + f"/providers/Microsoft.Compute/virtualMachines/afhp2-{self.wave}-neo4j44-pg17",
                                  lease_id=lane["leaseId"], guard_sha=gate.digest, start=self.started, deadline=self.deadline)
        with ThreadPoolExecutor(max_workers=2) as pool:
            retain = pool.submit(gate, witness, self.deadline - self.cutoff)
            quota = pool.submit(enroll["preflight"]["readback"]["capacity"], self.sub, self.seconds(30), run=self.az,
                                requested=enroll["preflight"]["CAPACITY"])
            return {"scheduledRetain": retain.result(), "regionalQuota": quota.result()}

    def original_reviews(self):
        preflight, reviews = verify["verify"](self.state, self.bound["preparedSha256"], enrollment_sha=self.enrollment_sha,
                                             now=self.now, get=self.guard_get,
                                             read_token=lambda *_: (self.token, self.token_expires))
        require(preflight["reviewsSha256"] == {f"{key}.review.json": digest for key, digest in self.reviews.items()}
                and all(reviews[key + ".review.json"] == self.bindings[key][0] for key in STAGES),
                "current empty groups and retained inventory differ from the original worker reviews")
        return preflight["latestScheduledRetain"]

    def absent(self, path, api=RESOURCES):
        require(self.get(path, api, missing=True) is None, f"worker target already exists: {path}; do not overwrite or replay")

    def network_get(self, path):
        return self.get(path, NETWORK)

    def subnets(self):
        for major in (17, 18):
            network["check_subnet"](self.network_get, self.retained.vnet, major, empty=True, source="neo4j44")

    def policy(self, saved, scopes):
        common = validation["common"]
        with ThreadPoolExecutor(max_workers=len(scopes)) as pool:
            live = dict(zip(scopes, pool.map(lambda scope: common["policy_at"](scope, self.sub, self.az), scopes), strict=True))
        require(all(live[scope] == saved[scope] for scope in scopes), "effective Policy changed after worker validation")

    def validation_evidence(self, path, digest):
        preview["check_validation"](path, digest, self.expected, STAGES, self.now(), "exact fresh paired worker validation required")
        result = json.loads(pinned(path, digest))
        require(self.lower <= at(result["completedAtUtc"]) < self.last_prelaunch, "worker validation was outside the original lease")
        for stage, (review, _, params) in self.bindings.items():
            evidence = result["evidenceSha256"]
            provider = stage + "-provider.json"
            what_if = stage + "-what-if.json"
            validation["common"]["provider_result"](review, pinned(path.parent / provider, evidence[provider]))
            preview["verify_bytes"](review, self.reviews[stage], pinned(path.parent / what_if, evidence[what_if]), params)
        policy = json.loads(pinned(path.parent / "policy-readback.json", result["evidenceSha256"]["policy-readback.json"]))["scopes"]
        require(policy.keys() == set(self.scopes), "worker validation policy scopes differ from the reviewed scopes")
        return policy

    def intent_binding(self, stage):
        return {"format": INTENT, **self.bound, "stage": stage, "deploymentId": self.deployments[stage],
                "bodySha256": sha(enroll["wire_bytes"](self.bodies[stage]))}

    def claim(self, stage, receipt, approval_sha, **extra):
        self.seconds()
        request_id = str(uuid.uuid4())
        path = self.deployments[stage]
        digest = save(self.state, f"{stage}-apply-intent.json", {
            **self.intent_binding(stage), "approvalSha256": approval_sha, "clientRequestId": request_id,
            "claimedAtUtc": self.now().isoformat(), "submitBeforeUtc": self.cutoff.isoformat(), **receipt, **extra,
        })
        self.absent(path)
        status = self.submit_once(path, "PUT", RESOURCES, self.bodies[stage], request_id, (200, 201))
        return digest, status

    def deployment_ready(self, stage, row, claimed):
        if row is None:
            return False
        props = row["properties"]
        require(props["mode"] == "Incremental" and not props.get("error")
                and props["provisioningState"] in ("Accepted", "Running", "Succeeded")
                and (stage == "subnets" or row["location"] == "japaneast"),
                f"{stage} deployment failed or no longer matches the original request")
        if props["provisioningState"] != "Succeeded":
            return False
        require(claimed <= at(props["timestamp"]) <= self.now(), f"{stage} deployment timestamp differs from the original intent")
        return True

    def apply(self, approval_path, approval_sha, validation_path):
        require(not any(os.path.lexists(self.state / f"{stage}-apply-intent.json") for stage in STAGES),
                "worker placement already attempted; observe the original intents without replay")
        approval = json.loads(pinned(approval_path, approval_sha))
        bound = {"format": APPROVAL, **self.bound, "applyPrivateWorkers": True, "stateDir": str(self.state),
                 "deployments": self.deployments}
        require(set(approval) == {*bound, "validationSha256", "approvedAtUtc", "expiresAtUtc"}
                and approval["applyPrivateWorkers"] is True and all(approval[key] == value for key, value in bound.items()),
                "separate approval must bind the original worker stage and both deployment IDs")
        approved, expires = (at(approval[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(self.lower <= approved <= self.now() < expires <= min(self.last_prelaunch, approved + timedelta(minutes=10)),
                "worker placement approval expired or outside the original setup window")
        policy = self.validation_evidence(validation_path, approval["validationSha256"])
        self.connect(expires)
        self.policy(policy, self.scopes)
        baseline = self.retained.retained_network(self.network_get)
        self.absent(self.deployments["workers"])
        for subnet in self.plan["sourceSubnets"].values():
            self.absent(subnet, NETWORK)
        retain = self.original_reviews()
        claimed = self.now()
        subnets, _ = self.claim("subnets", {"scheduledRetain": retain}, approval_sha, retainedNetwork=baseline,
                                 validationSha256=approval["validationSha256"])
        self.wait(lambda: self.get(self.deployments["subnets"], RESOURCES, missing=True),
                  lambda row: self.deployment_ready("subnets", row, claimed))
        self.subnets()
        require(self.retained.retained_network(self.network_get) == baseline, "retained network changed during subnet placement")
        verify["empty_groups"](self.lanes, self.plan["automationAccount"], self.sub, self.plan["automationPrincipal"],
                               lambda path, query: json.loads(self.get_bytes(path, query)))
        self.policy(policy, self.scopes)
        grant = self.guard_and_quota()
        workers, status = self.claim("workers", grant, approval_sha, subnetsIntentSha256=subnets)
        return {"subnetsIntentSha256": subnets, "workersIntentSha256": workers, "httpStatus": status, "workersVerified": False}

    def lane_proof(self, lane, scope):
        major = lane["targetMajor"]
        name = f"afhp2-{self.wave}-neo4j44-pg{major}"
        prefix = scope + "/providers/"
        compute = prefix + "Microsoft.Compute/"
        disks = {kind: compute + "disks/" + name + suffix for kind, suffix in (("os", "-os"), ("fixture", "-fixture"), ("source", "-source-data"))}
        nic = prefix + "Microsoft.Network/networkInterfaces/" + name + "-nic"
        schedule = prefix + "Microsoft.DevTestLab/schedules/shutdown-computevm-" + name
        writer["original_group"](lane, scope, self.get)
        identity = writer["loader_identity"](lane, scope, name, self.get)
        vm_id = identity["loaderId"]
        vm = self.get(vm_id, guard["COMPUTE_API"])
        p = vm["properties"]
        storage = p["storageProfile"]
        required = preview["vm_resources"](scope, name, {}, self.retained.vnet + "/subnets/tiny", self.deadline.strftime("%H%M"))[vm_id]["properties"]
        vm_uuid, os_uuid = guard["neo4j44_os_disk"](vm_id, vm, disks["os"], self.get(disks["os"], guard["DISK_API"]), lane)
        view = json.loads(self.get_bytes(vm_id + "/instanceView", "?api-version=" + guard["COMPUTE_API"]))
        power = {row["code"] for row in view["statuses"]}
        require(vm["zones"] == ["1"] and vm_uuid == identity["loaderVmId"].lower()
                and preview["matches"](p, {key: required[key] for key in ("hardwareProfile", "securityProfile", "osProfile")})
                and preview["matches"](storage, {"diskControllerType": "SCSI", "imageReference": required["storageProfile"]["imageReference"],
                                                 "osDisk": {"deleteOption": "Delete"}})
                and handoff["Handoff"].attachments(vm) == {0: (disks["fixture"].lower(), "Delete", "None"),
                                                          1: (disks["source"].lower(), "Detach", "None")}
                and [item["id"].lower() for item in p["networkProfile"]["networkInterfaces"]] == [nic.lower()]
                and {"ProvisioningState/succeeded", "PowerState/running"} <= power, f"PG{major}: original loader is not ready")

        nic_row = self.get(nic, NETWORK)
        np = nic_row["properties"]
        interface, = np["ipConfigurations"]
        ip = interface["properties"]
        address = ipaddress.IPv4Address(ip["privateIPAddress"])
        tiny = writer["TINY"]
        require(nic_row["location"] == "japaneast" and nic_row["tags"]["qualificationLease"] == lane["leaseId"]
                and np["provisioningState"] == "Succeeded" and np["enableAcceleratedNetworking"] is True
                and np["virtualMachine"]["id"].lower() == vm_id.lower() and not np.get("networkSecurityGroup")
                and not ip.get("publicIPAddress") and ip["privateIPAllocationMethod"] == "Dynamic"
                and ip["subnet"]["id"].lower() == (self.retained.vnet + "/subnets/tiny").lower()
                and tiny.network_address + 4 <= address < tiny.broadcast_address, f"PG{major}: worker NIC differs from the reviewed private NIC")
        unique = {"os": os_uuid}
        for kind, sku, size in (("fixture", "Premium_LRS", 256), ("source", "PremiumV2_LRS", 1024)):
            body = self.get(disks[kind], guard["DISK_API"])
            dp = body["properties"]
            require(body["location"] == "japaneast" and body["zones"] == ["1"] and body["sku"]["name"] == sku
                    and body["tags"]["qualificationLease"] == lane["leaseId"] and body["managedBy"].lower() == vm_id.lower()
                    and not body.get("managedByExtended") and dp["diskState"] == "Attached"
                    and dp["provisioningState"] == "Succeeded" and dp["diskSizeGB"] == size
                    and dp["publicNetworkAccess"] == "Disabled" and dp["networkAccessPolicy"] == "DenyAll",
                    f"PG{major}: {kind} disk differs from the reviewed private attachment")
            unique[kind] = str(uuid.UUID(dp["uniqueId"]))
        stop = self.get(schedule, "2018-09-15")
        shutdown = stop["properties"]
        require(shutdown["status"] == "Enabled" and shutdown["taskType"] == "ComputeVmShutdownTask"
                and shutdown["timeZoneId"] == "UTC" and shutdown["dailyRecurrence"]["time"] == self.deadline.strftime("%H%M")
                and shutdown["targetResourceId"].lower() == vm_id.lower()
                and stop["tags"]["qualificationLease"] == lane["leaseId"], f"PG{major}: worker shutdown differs from the original lease")
        inventory = json.loads(self.get_bytes(scope + "/resources", "?api-version=" + RESOURCES))
        allowed = {vm_id, nic, schedule, identity["identityId"], *disks.values()}
        require({rid.lower() for rid in prep["inventory_ids"](scope, inventory)} == {rid.lower() for rid in allowed},
                f"PG{major}: lane inventory has unexpected resources")
        return {**identity, "major": major, "leaseId": lane["leaseId"], "loaderIPv4": str(address),
                "diskIds": disks, "diskUniqueIds": unique, "shutdownId": schedule}

    def observe(self, subnets_sha, workers_sha):
        receipts = {}
        for stage, digest in zip(STAGES, (subnets_sha, workers_sha), strict=True):
            receipt = json.loads(pinned(self.state / f"{stage}-apply-intent.json", digest))
            require(all(receipt[key] == value for key, value in self.intent_binding(stage).items())
                    and self.lower <= at(receipt["claimedAtUtc"]) < at(receipt["submitBeforeUtc"]) <= self.last_prelaunch
                    and at(receipt["claimedAtUtc"]) <= self.now()
                    and str(uuid.UUID(receipt["clientRequestId"])) == receipt["clientRequestId"],
                    "readback must use the original worker stage intent")
            receipts[stage] = receipt
        subnets, workers = (receipts[stage] for stage in STAGES)
        require(workers["subnetsIntentSha256"] == subnets_sha and workers["approvalSha256"] == subnets["approvalSha256"]
                and workers["submitBeforeUtc"] == subnets["submitBeforeUtc"]
                and at(subnets["claimedAtUtc"]) <= at(workers["claimedAtUtc"]), "worker submission does not follow the original subnet intent")
        self.connect(min(self.now() + timedelta(minutes=2), self.last_prelaunch))
        for stage in STAGES:
            require(self.deployment_ready(stage, self.get(self.deployments[stage], RESOURCES, missing=True),
                                          at(receipts[stage]["claimedAtUtc"])), f"{stage} deployment is unconfirmed or nonterminal; do not replay")
        self.subnets()
        require(self.retained.retained_network(self.network_get) == subnets["retainedNetwork"], "retained network changed during worker placement")
        with ThreadPoolExecutor(max_workers=2) as pool:
            lanes = list(pool.map(lambda pair: self.lane_proof(*pair), self.lanes))
        require(all(len({row[key].lower() for row in lanes}) == 2 for key in (
            "loaderVmId", "loaderIPv4", "identityPrincipalId", "identityClientId"
        )) and len({disk for row in lanes for disk in row["diskUniqueIds"].values()}) == 6
                and len({row["tenantId"].lower() for row in lanes}) == 1, "paired worker identities or physical disks are not independent")
        return {**self.bound, "format": prep["WORKERS_VERIFIED"], "workersDeploymentId": self.deployments["workers"], "workersVerified": True,
                "observedAtUtc": self.now().isoformat(), "subnetsIntentSha256": subnets_sha, "workersIntentSha256": workers_sha,
                "lanes": lanes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--input-sha256", required=True, help="hash of worker-reviews/review-inputs.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approval", type=Path)
    mode.add_argument("--observe-workers-intent-sha256")
    parser.add_argument("--observe-subnets-intent-sha256")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--approval-sha256")
    args = parser.parse_args()
    if bool(args.approval) != bool(args.validation) or bool(args.approval) != bool(args.approval_sha256):
        parser.error("--approval requires --validation and --approval-sha256 for submit only")
    if bool(args.observe_workers_intent_sha256) != bool(args.observe_subnets_intent_sha256):
        parser.error("observation requires both original intent hashes")
    os.umask(0o077)
    try:
        operator = Workers(args.state, args.prepared_sha256, args.input_sha256)
        if args.approval:
            print(json.dumps(operator.apply(args.approval, args.approval_sha256, args.validation), indent=2))
        else:
            receipt = operator.observe(args.observe_subnets_intent_sha256, args.observe_workers_intent_sha256)
            print(save(args.state, "workers-live-verified.json", receipt))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, ArithmeticError, http.client.HTTPException,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 worker placement: {error}\n")


if __name__ == "__main__":
    main()
