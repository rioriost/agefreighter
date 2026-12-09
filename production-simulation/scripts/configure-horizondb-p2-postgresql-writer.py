#!/usr/bin/env python3
"""Associate AGE and the single original loader Entra administrator on one verified writer."""

import argparse
from datetime import timedelta
import hashlib
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
APPLY = "apply-horizondb-p2-postgresql-writers.py"
MINIMUM_START = timedelta(hours=12, minutes=23)
MINIMUM_READY = timedelta(hours=12, minutes=19)


class Configure:
    def __init__(self, writers, approval, approval_sha, readback):
        self.writers, self.approval_sha, self.readback = writers, approval_sha, readback
        self.need, self.pinned, self.at = (readback[key] for key in ("require", "pinned", "at"))
        self.need(approval["major"] in (17, 18) and type(approval["major"]) is int
                  and approval["writerActivationSha256"] == writers.approval_sha
                  and approval["waveId"] == writers.wave and approval["subscriptionId"] == writers.sub,
                  "Writer configuration does not bind the exact paired activation")
        self.major = approval["major"]
        self.binding, = [v for v in writers.bindings if v.major == self.major]
        self.arm_sha = approval["writersArmSha256"]
        arm = json.loads(self.pinned(writers.out / "writers-arm-verified.json", self.arm_sha))
        self.original, = [v for v in arm["lanes"] if v["major"] == self.major]
        self.need(arm["approvalSha256"] == writers.approval_sha and arm["deploymentId"] == writers.deployment
                  and arm["writersPreparedSha256"] == writers.approval["writersPreparedSha256"] and arm["sqlReady"] is False
                  and writers.start <= self.at(arm["observedAtUtc"]) < writers.read_by
                  and self.original["writerId"] == self.binding.cluster and self.original["writerPoolId"] == self.binding.pool
                  and self.original["ageParameterGroupId"] == self.binding.age and self.original["lease"] == self.binding.lease,
                  "Configuration requires the original terminal ARM writer receipt")
        self.start_by = writers.deadline - MINIMUM_START
        self.cutoff = writers.deadline - MINIMUM_READY
        self.admins = self.binding.cluster + "/microsoftEntraAdministrators"
        self.admin = self.admins + "/" + self.original["identityPrincipalId"]
        self.admin_properties = {"tenantId": self.original["tenantId"], "principalName": self.binding.name, "principalType": "ServicePrincipal"}
        self.age_body = {"properties": {"parameterGroup": {"parameterGroupResourceId": self.binding.age, "applyMethod": "Immediate"}}}
        self.admin_body = {"properties": self.admin_properties}

    def file(self, phase):
        return f"writer-{phase}-pg{self.major}.json"

    def get(self, path, *, collection=False):
        return self.writers.get(path, cutoff=self.cutoff, collection=collection)

    def send(self, phase, method, path, body, retain):
        w = self.writers
        self.need(not (w.out / self.file(phase + "-intent")).exists(), f"Writer {phase} already attempted; observe only")
        token = w.arm_token(self.cutoff)
        self.readback["save"](w.out, self.file(phase + "-intent"), {
            "approvalSha256": self.approval_sha, "writersArmSha256": self.arm_sha, "resourceId": path,
            "method": method, "body": body, "atUtc": w.now().isoformat(), "scheduledGuard": retain,
        })
        try:
            status, _ = w.request(token, method, path + "?api-version=" + self.readback["guard"]["HORIZON_API"],
                                  body, w.seconds(8, self.cutoff))
        except (OSError, http.client.HTTPException) as err:
            raise RuntimeError(f"Writer {phase} outcome unknown; the submitted operation must never be replayed") from err
        self.need(status in (200, 201, 202, 204), f"Writer {phase} returned HTTP {status}; do not resubmit")

    def wait_for_age(self, *, wait):
        while True:
            pool = self.get(self.binding.pool)["properties"]
            selected = pool["parameterGroup"]["parameterGroupResourceId"].lower()
            self.need(selected in (self.binding.age.lower(), self.binding.default.lower()) and pool["state"] != "Failed",
                      "Writer AGE association failed or selected a different group")
            if selected == self.binding.age.lower() and pool["state"] == "Ready":
                return
            self.need(wait, "Writer AGE association has not reached Ready")
            self.writers.sleep(self.writers.seconds(5, self.cutoff))

    def wait_for_admin(self, *, wait):
        while True:
            admins = self.get(self.admins, collection=True)
            if admins:
                row, = admins
                p = row["properties"]
                self.need(row["id"].lower() == self.admin.lower()
                          and all(p.get(key) == value for key, value in self.admin_properties.items())
                          and p["objectId"] == self.original["identityPrincipalId"] and p["provisioningState"] != "Failed",
                          "Writer administrator does not match the sole original loader")
                if p["provisioningState"] == "Succeeded":
                    return
            self.need(wait, "Original writer administrator is not ready")
            self.writers.sleep(self.writers.seconds(5, self.cutoff))

    def apply(self):
        w, lane = self.writers, self.binding
        self.need(w.start <= w.now() < self.start_by, "Writer configuration would consume the clean-admission window")
        self.need(not any((w.out / self.file(stage + "-intent")).exists() for stage in ("age", "admin")),
                  "Writer configuration already attempted; observe only")
        w.verify_nat(self.start_by)
        self.need(w.actual_writer(lane, cutoff=self.start_by) == self.original, "Writer identity or network changed before configuration")
        binding = SimpleNamespace(loader=lane.loader, lease_id=lane.lease, guard_sha=w.gate.digest,
                                  start=w.start, deadline=w.deadline)
        scheduled = w.gate(binding, MINIMUM_START)
        w.seconds(1, self.start_by)
        self.send("age", "PATCH", lane.pool, self.age_body, scheduled)
        self.wait_for_age(wait=True)
        scheduled = w.gate(binding, MINIMUM_READY)
        self.need(not self.get(self.admins, collection=True), "Refusing to overwrite an existing writer administrator")
        self.send("admin", "PUT", self.admin, self.admin_body, scheduled)

    def observe(self, *, wait):
        w = self.writers
        filename = self.file("controlplane-ready")
        self.need(not (w.out / filename).exists(), "Writer configuration receipt already recorded")
        claims = []
        for phase, path, method, body in (("age", self.binding.pool, "PATCH", self.age_body),
                                          ("admin", self.admin, "PUT", self.admin_body)):
            file = w.out / self.file(phase + "-intent")
            self.need(file.is_file(), f"Writer {phase} was not submitted; observation cannot start it")
            claim = json.loads(file.read_bytes())
            self.need(claim["approvalSha256"] == self.approval_sha and claim["writersArmSha256"] == self.arm_sha
                      and claim["resourceId"] == path and claim["method"] == method and claim["body"] == body,
                      "Observe only the original paired writer configuration")
            claims.append(self.at(claim["atUtc"]))
        self.need(w.start <= claims[0] < self.start_by and claims[0] <= claims[1] <= w.now() < self.cutoff,
                  "Original writer setup observation window expired")
        self.wait_for_age(wait=wait)
        self.wait_for_admin(wait=wait)
        original = w.actual_writer(self.binding, configured=True, cutoff=self.cutoff)
        self.need(original == self.original, "Writer identity changed during AGE and Entra setup")
        self.need(w.seconds(3, self.cutoff) == 3, "Insufficient time to record writer setup")
        return self.readback["save"](w.out, filename, {
            **original, "setupApprovalSha256": self.approval_sha, "writersArmSha256": self.arm_sha,
            "writerReadyAtUtc": w.now().isoformat(), "sqlReady": False,
        })


def load_approved(state, approval_path, approval_sha, activation):
    raw = approval_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != approval_sha:
        raise ValueError("Writer setup approval differs from review")
    approval = json.loads(raw)
    if approval["format"] != "agefreighter-postgresql-p2-writer-setup-v1" or approval["configureExactWriter"] is not True or (
        approval["stateDir"] != str(state)
    ):
        raise ValueError("Require separately pinned exact writer setup")
    if hashlib.sha256((HERE / APPLY).read_bytes()).hexdigest() != approval["writerExecutorSha256"]:
        raise ValueError("Writer executor differs from review")
    mod = runpy.run_path(str(HERE / APPLY))
    mod["pinned"](Path(__file__), approval["executorSha256"])
    writers = mod["Writers"](state, activation, approval["writerActivationSha256"])
    return Configure(writers, approval, approval_sha, mod["readback"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval", "writer-activation"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        step = load_approved(args.state_dir, args.approval, args.approval_sha256, args.writer_activation)
        if args.apply:
            step.apply()
        digest = step.observe(wait=args.apply)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Writer control-plane setup not verified: {err}\n")
    print(f"Writer AGE and Entra control plane verified: sha256={digest}. SQL readiness is not yet proven.")


if __name__ == "__main__":
    main()
