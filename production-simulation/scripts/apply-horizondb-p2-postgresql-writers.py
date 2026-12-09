#!/usr/bin/env python3
"""Submit once and reconcile the paired, separately authorized HorizonDB writer creation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from functools import partial
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
import uuid


HERE = Path(__file__).resolve().parent
enrollment = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-enrollment.py"))
readback, preview, guard, automation = (enrollment[k] for k in ("readback", "preview", "guard", "automation"))
require, pinned, sha, at = (readback[k] for k in ("require", "pinned", "sha", "at"))
NETWORK = "2024-07-01"
HORIZON = guard["HORIZON_API"]
RESOURCE = guard["RESOURCE_API"]
COMPUTE = guard["COMPUTE_API"]
SUBMIT_RESERVE = timedelta(hours=12, minutes=47)
ARM_READY_RESERVE = timedelta(hours=12, minutes=24)
MODEL = {"type": "Provisioned", "computeProcessor": "Intel", "computeGeneration": 1, "vCores": 8}
AGE = {"azure.extensions": "age", "shared_preload_libraries": "age"}


class Writers:
    def __init__(self, state, approval_path, approval_sha, *, now=automation["_utc"], request=enrollment["arm"],
                 read_token=automation["_transport"]["read_arm_token"], az=subprocess.check_output, sleep=time.sleep):
        approval = json.loads(pinned(approval_path, approval_sha))
        require(approval["format"] == "agefreighter-postgresql-p2-writer-activation-v1"
                and approval["applyPairedWriters"] is True and approval["stateDir"] == str(state),
                "Require a separately pinned writer approval")
        pinned(Path(__file__), approval["executorSha256"])
        self.plan = readback["load_plan"](state, approval["preparedSha256"])
        self.out = state / "writers"
        require(self.out == self.out.resolve(strict=True) and self.out.is_dir()
                and self.out.stat().st_uid == os.getuid() and self.out.stat().st_mode & 0o777 == 0o700,
                "Require the original private writer state")
        self.inputs = json.loads(pinned(self.out / "writers-prepared.json", approval["writersPreparedSha256"]))
        self.review_path = self.out / "writer-review.json"
        self.template_path, self.parameters_path = state / "wave.arm.json", state / "writers.parameters.json"
        self.review_sha = self.inputs["writerReviewSha256"]
        review, self.template, self.params = preview["reviewed_inputs"](
            self.review_path, self.review_sha, self.template_path, self.parameters_path)
        pinned(self.out / "active-writer-scan.arm.json", self.inputs["activeWriterScanSha256"])
        settings = self.plan["settings"]
        self.sub, self.wave = settings["subscriptionId"], settings["waveId"]
        self.subscription = f"/subscriptions/{self.sub}"
        self.retained, self.lanes = guard["validate_p2_wave"](settings)
        self.start = at(settings["startedAtUtc"])
        self.deadline, = {at(lane["deadlineUtc"]) for lane, _ in self.lanes}
        self.submit_by, self.read_by = self.deadline - SUBMIT_RESERVE, self.deadline - ARM_READY_RESERVE
        self.tiny = self.retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"
        self.nat = self.retained + "/providers/Microsoft.Network/natGateways/afht-20261118-nat"
        self.deployment = self.subscription + f"/providers/Microsoft.Resources/deployments/p2-{self.wave}-postgresql-writers"
        require(self.inputs["format"] == "agefreighter-postgresql-p2-writers-prepared-v1" and self.inputs["live"] is False
                and self.inputs["preparedSha256"] == approval["preparedSha256"]
                and self.inputs["enrollmentSha256"] == approval["enrollmentSha256"]
                and self.inputs["waveId"] == approval["waveId"] == review["waveId"] == self.wave
                and self.inputs["subscriptionId"] == approval["subscriptionId"] == review["subscriptionId"] == self.sub
                and review["stage"] == "writers" and review["fallbackShutdownTime"] == self.deadline.strftime("%H%M")
                and review["templateSha256"] == self.plan["compiledTemplateSha256"]["wave.arm.json"]
                and review["parametersSha256"] == self.plan["parametersSha256"]["writers.parameters.json"]
                and [item["major"] for item in self.inputs["lanes"]] == [17, 18]
                and [(lane["source"], lane["targetMajor"]) for lane, _ in self.lanes] == [("postgresql", 17), ("postgresql", 18)],
                "Writer activation does not bind the exact paired inputs and original lease")
        raw = pinned(state / "live-enrollment.json", approval["enrollmentSha256"])
        live = json.loads(raw)
        require(live["preparedSha256"] == approval["preparedSha256"] and live["settings"] == settings
                and live["principal"] == self.plan["principal"], "Writer guard enrollment changed")
        workers = json.loads(pinned(state / "workers-live-verified.json", self.inputs["workersVerifiedSha256"]))
        require(workers["waveId"] == self.wave and workers["enrollmentSha256"] == approval["enrollmentSha256"]
                and len(workers["lanes"]) == 2, "Writer private loader inventory changed")
        self.bindings = []
        for (lane, scope), binding, item in zip(self.lanes, self.inputs["lanes"], review["lanes"], strict=True):
            major = lane["targetMajor"]
            worker, = [v for v in workers["lanes"] if v["major"] == major and v["scope"] == scope]
            name = f"afhp2-{self.wave}-postgresql-pg{major}"
            loader = scope + "/providers/Microsoft.Compute/virtualMachines/" + name
            cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + name
            role, role_shape = preview["role"](cluster, worker["resources"]["uami"], "horizon-p2-monitoring-reader",
                                               self.subscription, preview["METRICS_ROLE"])
            path = state / f"source-pg{major}"
            prepared = json.loads(pinned(path / "source-prepared.json", binding["sourcePreparedSha256"]))
            pinned(path / "source-boot-ready.json", binding["sourceBootSha256"])
            pinned(path / "source-parity-verified.json", binding["sourceParitySha256"])
            require(binding["scope"] == scope and binding["lease"] == lane["leaseId"] == worker["lease"]
                    and binding["loader"] == worker["resources"]["vm"] == loader and binding["sourceVm"] == loader + "-source"
                    and binding["loaderVmId"] == worker["vmId"] and prepared["disk"] == worker["resources"]["source"]
                    and prepared["executableSha256"] == self.inputs["executableSha256"]
                    and preview["is_uuid"](prepared["diskUniqueId"])
                    and item == {"major": major, "lease_id": binding["lease"], "loader_principal": worker["loaderPrincipal"]},
                    "Writer role or source proof escaped one of the original lanes")
            self.bindings.append(SimpleNamespace(
                **binding, worker=worker, lane=lane, name=name, cluster=cluster, pool=cluster + "/pools/writer", role=role,
                metrics_role=role_shape["properties"]["roleDefinitionId"], disk_id=prepared["diskUniqueId"],
                bundle=prepared["bundleSha256"],
                age=scope + "/providers/Microsoft.HorizonDb/parameterGroups/" + name + "-age",
                default=self.subscription + f"/providers/Microsoft.HorizonDb/locations/japaneast/parameterGroups/default_pg{major}",
            ))
        self.approval, self.approval_sha = approval, approval_sha
        self.now, self.request, self.read_token, self.az, self.sleep = now, request, read_token, az, sleep
        self.token, self.expires = None, None
        self.token_lock = Lock()
        self.gate = automation["GuardReadback"](raw, approval["enrollmentSha256"], self.plan["approvedProjectedMtdUSD"],
                                               now=now, read_token=read_token, get=self.guard_get)

    def seconds(self, maximum, cutoff):
        remaining = min(maximum, (cutoff - self.now()).total_seconds())
        require(remaining > 0, "Original writer cutoff expired")
        return remaining

    def guard_get(self, token, uri, timeout):
        status, raw = self.request(token, "GET", uri, None, timeout)
        require(status == 200, f"Writer guard point read returned HTTP {status}")
        return raw

    def arm_token(self, cutoff):
        with self.token_lock:
            if self.token is None or self.expires <= self.now() + timedelta(seconds=10):
                self.token, self.expires = self.read_token(self.sub, self.seconds(8, cutoff))
                require(self.expires > self.now() + timedelta(seconds=10), "ARM token cannot cover a writer request")
            return self.token

    def get(self, path, api=HORIZON, *, cutoff=None, absent=False, pending=False, collection=False):
        cutoff = self.read_by if cutoff is None else cutoff
        status, raw = self.request(self.arm_token(cutoff), "GET", path + "?api-version=" + api, None, self.seconds(8, cutoff))
        self.seconds(1, cutoff)
        if absent:
            require(status == 404, f"Writer scope is not empty (HTTP {status}): {path}")
            return
        if pending and status == 404:
            return
        require(status == 200, f"Writer point read returned HTTP {status}: {path}")
        data = json.loads(raw)
        if collection:
            require(not (data.get("nextLink") or data.get("@odata.nextLink")), "Writer collection is incomplete: " + path)
            return data["value"]
        require(data["id"].lower() == path.lower(), "Writer point read returned a different resource")
        return data

    def scope_check(self, binding, cutoff):
        group = self.get(binding.scope, RESOURCE, cutoff=cutoff)
        guard["verify_p2_group"](group, binding.lane)
        require(group["tags"]["qualificationLease"] == binding.lease and group["tags"]["CostControl"] == "Ignore"
                and group["properties"]["provisioningState"] == "Succeeded", "Writer lane lost its exact lease")
        ids = binding.worker["resources"]
        worker = self.get(binding.loader, COMPUTE, cutoff=cutoff)
        source = self.get(binding.sourceVm, COMPUTE, cutoff=cutoff)
        d = self.get(ids["source"], guard["DISK_API"], cutoff=cutoff)
        nic = self.get(ids["nic"], NETWORK, cutoff=cutoff)["properties"]
        ip, = [cfg["properties"] for cfg in nic["ipConfigurations"]]
        identity = self.get(ids["uami"], "2024-11-30", cutoff=cutoff)["properties"]
        wi, = worker["identity"]["userAssignedIdentities"].items()
        wp, sp = worker["properties"], source["properties"]
        (fixture,), (handoff,) = (v["storageProfile"]["dataDisks"] for v in (wp, sp))
        require(worker["properties"]["vmId"] == binding.loaderVmId and source["properties"]["vmId"] == binding.sourceVmId
                and all(v["tags"]["qualificationLease"] == binding.lease and v["properties"]["provisioningState"] == "Succeeded"
                        for v in (worker, source))
                and nic["virtualMachine"]["id"].lower() == binding.loader.lower()
                and [item["id"].lower() for item in wp["networkProfile"]["networkInterfaces"]] == [ids["nic"].lower()]
                and ip["privateIPAddress"] == binding.worker["vmIPv4"] and not ip.get("publicIPAddress")
                and ip["subnet"]["id"].lower() == self.tiny.lower()
                and worker["identity"]["type"] == "UserAssigned" and wi[0].lower() == ids["uami"].lower()
                and wi[1]["principalId"] == identity["principalId"] == binding.worker["loaderPrincipal"]
                and wi[1]["clientId"] == identity["clientId"]
                and preview["is_uuid"](identity["clientId"]) and preview["is_uuid"](identity["tenantId"])
                and fixture["lun"] == handoff["lun"] == 0 and fixture["managedDisk"]["id"].lower() == ids["fixture"].lower()
                and handoff["managedDisk"]["id"].lower() == ids["source"].lower()
                and d["managedBy"].lower() == binding.sourceVm.lower() and d["properties"]["diskState"] == "Attached"
                and d["properties"]["uniqueId"] == binding.disk_id
                and d["properties"]["publicNetworkAccess"] == "Disabled" and d["properties"]["networkAccessPolicy"] == "DenyAll",
                f"PG{binding.major}: original source disk, loader, or identity changed")
        return identity

    def verify_nat(self, cutoff):
        subnet = self.get(self.tiny, NETWORK, cutoff=cutoff)["properties"]
        require(subnet["defaultOutboundAccess"] is False and subnet["natGateway"]["id"].lower() == self.nat.lower(),
                "Retained loader subnet no longer has the exact NAT")
        nat = self.get(self.nat, NETWORK, cutoff=cutoff)["properties"]
        public, = [v["id"] for v in nat["publicIpAddresses"]]
        require(public.lower().startswith(self.retained.lower() + "/providers/microsoft.network/publicipaddresses/")
                and not nat.get("publicIpPrefixes"), "Retained NAT allows another egress scope")
        ip = self.get(public, NETWORK, cutoff=cutoff)["properties"]
        require(ip["ipAddress"] == preview["NAT_IP"] and ip["publicIPAllocationMethod"] == "Static",
                "Retained NAT address changed")

    def prerequisites(self, cutoff):
        self.verify_nat(cutoff)
        provider = self.get(self.subscription + "/providers/Microsoft.HorizonDb", "2021-04-01", cutoff=cutoff)
        clusters, = [v for v in provider["resourceTypes"] if v["resourceType"].lower() == "clusters"]
        require(provider["registrationState"] == "Registered" and "Japan East" in clusters["locations"],
                "HorizonDB provider does not advertise Japan East")
        for binding in self.bindings:
            self.scope_check(binding, cutoff)
            self.get(binding.cluster, cutoff=cutoff, absent=True)
            self.get(binding.age, cutoff=cutoff, absent=True)
            defaults = self.get(binding.default, cutoff=cutoff)["properties"]
            require(defaults["postgreSqlVersion"] == str(binding.major), "Regional default group major differs")
        self.get(self.deployment, RESOURCE, cutoff=cutoff, absent=True)

    def az_until(self, argv, *, timeout):
        return self.az(argv, timeout=self.seconds(timeout, self.submit_by))

    def apply(self, validation_path):
        require(not (self.out / "writer-apply-intent.json").exists(), "Writer apply already attempted; observe only")
        require(self.start <= at(self.inputs["preparedAtUtc"]) <= self.now() < self.submit_by,
                "Outside the original paired writer submission window")
        preview["check_validation"](validation_path, self.approval["validationSha256"], {
            "format": "agefreighter-postgresql-p2-writer-validation-v1", "passed": True,
            "writersPreparedSha256": self.approval["writersPreparedSha256"], "writerReviewSha256": self.review_sha,
            "activeWriterScanSha256": self.inputs["activeWriterScanSha256"],
        }, ("writers",), self.now(), "Missing exact writer Provider and policy validation", scans=("writers",))
        self.prerequisites(self.submit_by)
        proof = preview["capture_preview"](self.review_path, self.review_sha, self.out / f"writer-preview-{uuid.uuid4().hex}.json",
                                           self.template_path, self.parameters_path, run=self.az_until)
        first = self.bindings[0]
        retain = self.gate(SimpleNamespace(loader=first.loader, lease_id=first.lease, guard_sha=self.gate.digest,
                                          start=self.start, deadline=self.deadline), SUBMIT_RESERVE)
        self.prerequisites(self.submit_by)
        readback["save"](self.out, "writer-apply-intent.json", {
            "approvalSha256": self.approval_sha, "writersPreparedSha256": self.approval["writersPreparedSha256"],
            "deploymentId": self.deployment, "atUtc": self.now().isoformat(), "preview": proof, "scheduledGuard": retain,
        })
        with tempfile.TemporaryDirectory() as work:
            arm, params = (Path(work) / name for name in ("wave.arm.json", "writers.parameters.json"))
            arm.write_bytes(self.template)
            params.write_bytes(self.params)
            self.az_until(["az", "deployment", "sub", "create", "--subscription", self.sub, "--location", "japaneast",
                           "--name", self.deployment.rsplit("/", 1)[1], "--template-file", str(arm), "--parameters",
                           "@" + str(params), "--no-wait", "--only-show-errors", "-o", "none"], timeout=45)

    def actual_writer(self, binding, *, configured=False, cutoff=None):
        cutoff = self.read_by if cutoff is None else cutoff
        get = partial(self.get, cutoff=cutoff)
        identity = self.scope_check(binding, cutoff)
        cluster = get(binding.cluster)
        age = get(binding.age)
        c, g = cluster["properties"], age["properties"]
        require(all(v["location"] == "japaneast" and v["tags"]["qualificationLease"] == binding.lease for v in (cluster, age))
                and c["state"] == "Ready" and c["postgreSqlVersion"] == str(binding.major) and c["network"]["publicAccess"] == "Enabled"
                and c["backup"]["geoRedundancy"] == "Disabled" and c["backup"]["retentionDays"] == 7
                and g["provisioningState"] == "Succeeded" and g["postgreSqlVersion"] == str(binding.major)
                and {item["name"]: item["value"] for item in g["parameters"] if item["name"] in AGE} == AGE,
                "Exact writer cluster or AGE parameter group differs")
        require([v["id"].lower() for v in get(binding.cluster + "/pools", collection=True)] == [binding.pool.lower()],
                "Writer cluster did not have just one pool")
        p = get(binding.pool)["properties"]
        active = binding.age if configured else binding.default
        require(p["state"] == "Ready" and p["nodeCount"] == 1 and p["computeModel"] == MODEL
                and p["highAvailability"]["mode"] == "Disabled"
                and p["parameterGroup"]["parameterGroupResourceId"].lower() == active.lower()
                and (not configured or p["parameterGroup"]["applyMethod"] == "Immediate"),
                "Writer is not the exact ready single node with the expected parameter group")
        firewall, = get(binding.pool + "/firewallRules", collection=True)
        require(firewall["id"].lower() == (binding.pool + "/firewallRules/approved-runner-nat-only").lower()
                and all(firewall["properties"][k] == preview["NAT_IP"] for k in ("startIpAddress", "endIpAddress")),
                "Writer firewall is not the sole approved NAT IP")
        for name, state, allowed in (("microsoftEntra", "Enabled", ("Succeeded",)), ("passwordMethod", "Disabled", ("Succeeded", None))):
            props = get(binding.cluster + "/authentications/" + name)["properties"]
            require(props["state"] == state and props.get("provisioningState") in allowed, "Writer authentication differs")
        admin_path = binding.cluster + "/microsoftEntraAdministrators"
        admins = get(admin_path, collection=True)
        if configured:
            admin, = admins
            want = {"tenantId": identity["tenantId"], "principalName": binding.name, "principalType": "ServicePrincipal",
                    "objectId": identity["principalId"], "provisioningState": "Succeeded"}
            require(admin["id"].lower() == (admin_path + "/" + identity["principalId"]).lower()
                    and all(admin["properties"].get(key) == value for key, value in want.items()),
                    "Writer Entra administrator differs from the original lane")
        else:
            require(not admins, "Writer already has an administrator")
        role = get(binding.role, "2022-04-01")["properties"]
        require(role["scope"].lower() == binding.cluster.lower() and role["principalId"] == identity["principalId"]
                and role["roleDefinitionId"].lower() == binding.metrics_role.lower(), "Metrics role differs from the exact loader identity")
        host, = [v["properties"]["fullyQualifiedDomainName"] for v in get(binding.cluster + "/endpoints", collection=True)
                 if v["properties"]["scope"] == "Cluster" and v["properties"]["role"] == "ReadWrite"]
        require(re.fullmatch(re.escape(binding.name) + r"\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com", host),
                "Writer endpoint did not bind the exact lane")
        return {
            "major": binding.major, "lease": binding.lease, "loader": binding.loader, "loaderVmId": binding.loaderVmId,
            "writerId": binding.cluster, "writerPoolId": binding.pool, "ageParameterGroupId": binding.age,
            "defaultParameterGroupId": binding.default, "writerHost": host, "sourceBeforeSha256": binding.sourceBeforeSha256,
            "identityClientId": identity["clientId"], "identityPrincipalId": identity["principalId"], "tenantId": identity["tenantId"],
        }

    def observe(self, *, wait):
        require(not (self.out / "writers-arm-verified.json").exists(), "Writer ARM receipt already recorded")
        intent = json.loads((self.out / "writer-apply-intent.json").read_bytes())
        require(intent["approvalSha256"] == self.approval_sha and intent["deploymentId"] == self.deployment
                and intent["writersPreparedSha256"] == self.approval["writersPreparedSha256"]
                and self.start <= at(intent["atUtc"]) < self.submit_by, "Observe only the original paired writer deployment")
        while True:
            row = self.get(self.deployment, RESOURCE, pending=wait)
            state = row["properties"]["provisioningState"] if row else None
            if state == "Succeeded":
                break
            require(wait and state in (None, "Accepted", "Running", "Ready", "Creating"), "Writer deployment not succeeded; never resubmit")
            self.sleep(self.seconds(10, self.read_by))
        with ThreadPoolExecutor(max_workers=2) as pool:
            lanes = list(pool.map(self.actual_writer, self.bindings))
        require(self.seconds(3, self.read_by) == 3, "Insufficient time to record terminal writer ARM evidence")
        return readback["save"](self.out, "writers-arm-verified.json", {
            "approvalSha256": self.approval_sha, "writersPreparedSha256": self.approval["writersPreparedSha256"],
            "deploymentId": self.deployment, "observedAtUtc": self.now().isoformat(), "lanes": lanes, "sqlReady": False,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--observe", action="store_true")
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    if args.apply and not args.validation:
        parser.error("--apply requires the original writer-stage validation")
    os.umask(0o077)
    try:
        writers = Writers(args.state_dir, args.approval, args.approval_sha256)
        if args.apply:
            writers.apply(args.validation)
        result = writers.observe(wait=args.apply)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Paired writer creation not verified: {err}\n")
    print(f"Paired ARM writers verified: sha256={result}. AGE association, Entra administrator and SQL proof are still required.")


if __name__ == "__main__":
    main()
