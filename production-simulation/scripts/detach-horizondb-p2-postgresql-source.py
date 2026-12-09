#!/usr/bin/env python3
"""Verify a sealed source bundle, prepare the loader CA and detach only its exact disk."""

import argparse
import base64
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
enrollment = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-enrollment.py"))
readback, guard, automation, preview = (enrollment[k] for k in ("readback", "guard", "automation", "preview"))
require, pinned, sha, at = (readback[k] for k in ("require", "pinned", "sha", "at"))
TRANSPORT = automation["_transport"]
CLIENT = "horizondb-p2-postgresql-client.sh"
TRUST = "horizondb-p2-postgresql-trust.py"
TOOLS = "/usr/local/lib/agefreighter-p2-postgresql"
STAGED = "/var/lib/agefreighter-p2/postgresql-staging"
MARKER = "P2_POSTGRESQL_DETACH_READY"
MIN_REMAINING = timedelta(hours=14, minutes=5)


class LoaderHandoff:
    def __init__(self, state, approval, approval_sha, minimum, *, now=automation["_utc"], request=enrollment["arm"],
                 read_token=TRANSPORT["read_arm_token"], markers=TRANSPORT["RecoveryMarkers"],
                 az=subprocess.check_output, sleep=time.sleep):
        self.major = approval["major"]
        require(type(self.major) is int and self.major in (17, 18), "Invalid PostgreSQL source lane")
        self.out = state / f"source-staging-pg{self.major}"
        plan = readback["load_plan"](state, approval["preparedSha256"])
        settings = plan["settings"]
        retained, lanes = guard["validate_p2_wave"](settings)
        self.lane, self.scope = next(item for item in lanes if item[0]["targetMajor"] == self.major and item[0]["source"] == "postgresql")
        self.lease = self.lane["leaseId"]
        self.wave, self.sub = settings["waveId"], settings["subscriptionId"]
        require(approval["waveId"] == self.wave and approval["subscriptionId"] == self.sub, "Handoff approval is for a different wave")
        self.start, self.deadline = at(settings["startedAtUtc"]), at(self.lane["deadlineUtc"])
        self.cutoff = self.deadline - minimum
        self.name = f"afhp2-{self.wave}-postgresql-pg{self.major}"
        compute = self.scope + "/providers/Microsoft.Compute/"
        self.loader = compute + "virtualMachines/" + self.name
        self.source = self.loader + "-source"
        self.disk = compute + "disks/" + self.name + "-source-data"
        self.fixture = compute + "disks/" + self.name + "-fixture"
        self.nic = self.scope + "/providers/Microsoft.Network/networkInterfaces/" + self.name + "-nic"
        self.tiny = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"
        raw = pinned(state / "live-enrollment.json", approval["enrollmentSha256"])
        live = json.loads(raw)
        require(live["preparedSha256"] == approval["preparedSha256"] and live["settings"] == settings,
                "Live enrollment differs from the original paired wave")
        workers = json.loads(pinned(state / "workers-live-verified.json", approval["workersVerifiedSha256"]))
        self.worker, = [item for item in workers["lanes"] if item["major"] == self.major and item["scope"] == self.scope]
        require(workers["waveId"] == self.wave and workers["enrollmentSha256"] == approval["enrollmentSha256"]
                and self.worker["lease"] == self.lease and preview["is_uuid"](self.worker["vmId"])
                and all(self.worker["resources"][k] == v for k, v in
                        {"vm": self.loader, "fixture": self.fixture, "source": self.disk, "nic": self.nic}.items()),
                "Worker inventory differs from the exact source handoff")
        self.worker_checked = at(workers["checkedAtUtc"])
        self.now, self.request, self.read_token, self.markers, self.az, self.sleep = now, request, read_token, markers, az, sleep
        self.approval, self.approval_sha = approval, approval_sha
        self.token, self.expires = None, None
        self.gate = automation["GuardReadback"](raw, approval["enrollmentSha256"], plan["approvedProjectedMtdUSD"],
                                               now=now, read_token=read_token, get=self.guard_get)

    def require_private_stage(self):
        require(self.out == self.out.resolve(strict=True) and self.out.is_dir()
                and self.out.stat().st_uid == os.getuid() and self.out.stat().st_mode & 0o777 == 0o700,
                "Require the original private loader staging directory")

    def guard_check(self, minimum):
        binding = SimpleNamespace(loader=self.loader, lease_id=self.lease, guard_sha=self.gate.digest,
                                  start=self.start, deadline=self.deadline)
        return self.gate(binding, minimum)

    def seconds(self, maximum):
        seconds = min(maximum, (self.cutoff - self.now()).total_seconds())
        require(seconds > 0, "Disk handoff exceeded the original cutoff")
        return seconds

    def guard_get(self, token, uri, timeout):
        status, raw = self.request(token, "GET", uri, None, timeout)
        require(status == 200, f"Source handoff guard GET returned HTTP {status}")
        return raw

    def get(self, path, api, *, absent=False):
        if self.token is None or self.expires <= self.now() + timedelta(seconds=10):
            self.token, self.expires = self.read_token(self.sub, self.seconds(8))
            require(self.expires > self.now() + timedelta(seconds=10), "ARM token cannot cover a disk point read")
        status, raw = self.request(self.token, "GET", path + "?api-version=" + api, None, self.seconds(8))
        self.seconds(1)
        if absent:
            require(status == 404, "Source VM already exists; refusing to detach its data disk")
            return
        require(status == 200, f"Disk handoff GET returned HTTP {status}: {path}")
        resource = json.loads(raw)
        require(resource["id"].lower() == path.lower(), "Disk handoff GET returned a different resource")
        return resource

    def inspect(self):
        group = self.get(self.scope, guard["RESOURCE_API"])
        guard["verify_p2_group"](group, self.lane)
        require(group["tags"]["qualificationLease"] == self.lease and group["tags"]["CostControl"] == "Ignore"
                and group["properties"]["provisioningState"] == "Succeeded", "Disk handoff lease changed")
        self.get(self.source, guard["COMPUTE_API"], absent=True)
        loader = self.get(self.loader, guard["COMPUTE_API"])
        props = loader["properties"]
        storage = props["storageProfile"]
        require(props["vmId"] == self.worker["vmId"] and loader["tags"]["qualificationLease"] == self.lease
                and storage["diskControllerType"] == "SCSI"
                and [item["id"].lower() for item in props["networkProfile"]["networkInterfaces"]] == [self.nic.lower()],
                "Original loader identity, disk controller or NIC changed")
        ip, = [i["properties"] for i in self.get(self.nic, "2024-07-01")["properties"]["ipConfigurations"]]
        require(ip["privateIPAddress"] == self.worker["vmIPv4"] and not ip.get("publicIPAddress")
                and ip["subnet"]["id"].lower() == self.tiny.lower(), "Original loader endpoint changed")
        disk = self.get(self.disk, guard["DISK_API"])
        p = disk["properties"]
        require(disk["zones"] == ["1"] and disk["sku"]["name"] == "PremiumV2_LRS" and disk["tags"]["qualificationLease"] == self.lease
                and p["diskSizeGB"] == 1024 and p["publicNetworkAccess"] == "Disabled"
                and p["networkAccessPolicy"] == "DenyAll" and preview["is_uuid"](p["uniqueId"]),
                "Disk handoff no longer references the exact eligible private source disk")
        disks = {d["lun"]: (d["managedDisk"]["id"].lower(), d["deleteOption"]) for d in storage["dataDisks"]}
        require(len(disks) == len(storage["dataDisks"]), "Unexpected duplicated loader LUN")
        return disk, disks

    def attached_disk(self):
        disk, disks = self.inspect()
        require(disks == {0: (self.fixture.lower(), "Delete"), 1: (self.disk.lower(), "Detach")}
                and disk.get("managedBy", "").lower() == self.loader.lower()
                and disk["properties"]["provisioningState"] == "Succeeded" and disk["properties"]["diskState"] == "Attached",
                "Source handoff disk is not the exact attached loader LUN1")
        return disk["properties"]["uniqueId"]


class Detach(LoaderHandoff):
    def __init__(self, state, approval_path, approval_sha, **kwargs):
        approval = json.loads(pinned(approval_path, approval_sha))
        require(approval["format"] == "agefreighter-postgresql-p2-detach-v1" and approval["stateDir"] == str(state)
                and approval["detachSealedSourceDisk"] is True, "Require a separately pinned source disk detach approval")
        pinned(Path(__file__), approval["executorSha256"])
        super().__init__(state, approval, approval_sha, MIN_REMAINING, **kwargs)
        self.require_private_stage()
        self.handoff = json.loads(pinned(self.out / "bundle-stage-verified.json", approval["handoffSha256"]))
        self.bundle, self.filesystem = self.handoff["bundleSha256"], self.handoff["filesystemUUID"]
        require(self.handoff["disk"] == self.disk and self.handoff["lease"] == self.lease
                and self.handoff["loaderVmId"] == self.worker["vmId"] and preview["is_uuid"](self.filesystem)
                and preview["is_uuid"](self.handoff["diskUniqueId"])
                and self.worker_checked <= at(self.handoff["observedAtUtc"]) <= self.now()
                and all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in (
                    self.bundle, self.handoff["executableSha256"], approval["clientToolSha256"], approval["trustToolSha256"])),
                "The pinned bundle receipt does not bind the exact worker and disk")

    def guest(self):
        binding = f"P2_POSTGRESQL_BUNDLE pg{self.major} {self.filesystem} {self.bundle}"
        return f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C P2_POSTGRESQL_WAVE_ID={self.wave}
[[ "$(id -u)" == 0 && "$(hostname -s)" == {self.name} ]]
[[ "$(cat {STAGED}/handoff.txt)" == '{binding}' ]]
printf '%s  %s\\n' '{self.bundle}' '{STAGED}/bundle-receipt.json' \\
    '{self.approval["clientToolSha256"]}' '{TOOLS}/{CLIENT}' '{self.approval["trustToolSha256"]}' '{TOOLS}/{TRUST}' |
    sha256sum --check --status
disk=$(readlink -e /dev/disk/azure/scsi1/lun1)
[[ -b "$disk" && "$(blkid -s UUID -o value "$disk")" == '{self.filesystem}' ]]
[[ "$(blockdev --getsize64 "$disk")" == 1099511627776 && -z "$(lsblk -nr -o MOUNTPOINT "$disk")" ]]
ca=$(/bin/bash {TOOLS}/{CLIENT} prepare)
[[ -z "$(lsblk -nr -o MOUNTPOINT "$disk")" ]]
printf '{MARKER} %s %s %s\\n' '{self.filesystem}' '{self.bundle}' "$(printf '%s\\n' "$ca" | base64 -w 0)"
"""

    def apply(self):
        require(self.start <= self.now() < self.cutoff, "Outside the original disk handoff window")
        intent = self.out / "source-detach-intent.json"
        ca_path = self.out / "client-public-ca.crt"
        require(not intent.exists() and not ca_path.exists(), "Source detach already attempted; reconcile only")
        self.guard_check(MIN_REMAINING + timedelta(minutes=5))
        before = self.attached_disk()
        require(before == self.handoff["diskUniqueId"], "Source physical disk differs from the original bundle handoff")
        client = self.markers(self.loader, self.out, self.start, self.deadline, now=self.now,
                              read_token=self.read_token, sleep=self.sleep)
        result, observed, command = client.marker("p2-postgres-source-detach-ready", self.guest(), MARKER,
                                                  min(self.now() + timedelta(minutes=3), self.cutoff), 120)
        filesystem, bundle, encoded = result.split()
        ca = base64.b64decode(encoded, validate=True)
        require(filesystem == self.filesystem and bundle == self.bundle and len(ca) < 2000
                and re.fullmatch(rb"-----BEGIN CERTIFICATE-----\n[A-Za-z0-9/+=\n]+-----END CERTIFICATE-----\n", ca),
                "Guest did not return only the approved sealed-disk proof and public CA")
        scheduled = self.guard_check(MIN_REMAINING)
        require(self.attached_disk() == before and timedelta(0) <= self.now() - observed < timedelta(minutes=3),
                "Disk identity changed or guest unmount proof is stale")
        readback["prepare"]["write_new"](ca_path, ca)
        readback["save"](self.out, intent.name, {
            "approvalSha256": self.approval_sha, "handoffSha256": self.approval["handoffSha256"],
            "disk": self.disk, "diskUniqueId": before, "loaderVmId": self.worker["vmId"], "lease": self.lease,
            "publicCaSha256": sha(ca), "guestCommandId": command["id"], "observedAtUtc": observed.isoformat(),
            "submittedAtUtc": self.now().isoformat(), "scheduledGuard": scheduled,
        })
        self.az(["az", "vm", "disk", "detach", "--subscription", self.sub,
                 "--resource-group", self.scope.rsplit("/", 1)[1], "--vm-name", self.name,
                 "--name", self.disk.rsplit("/", 1)[1], "--only-show-errors", "-o", "none"], timeout=self.seconds(180))

    def reconcile(self, *, wait):
        path = self.out / "source-disk-detached.json"
        require(not path.exists(), "Disk detachment already verified")
        intent = json.loads((self.out / "source-detach-intent.json").read_bytes())
        require(intent["approvalSha256"] == self.approval_sha and intent["disk"] == self.disk
                and intent["lease"] == self.lease and intent["handoffSha256"] == self.approval["handoffSha256"]
                and intent["loaderVmId"] == self.worker["vmId"], "Observe only the original disk detach intent")
        pinned(self.out / "client-public-ca.crt", intent["publicCaSha256"])
        began = at(intent["submittedAtUtc"])
        require(self.start <= began <= self.now() < self.cutoff, "Original detach observation window expired")
        while True:
            disk, disks = self.inspect()
            props = disk["properties"]
            require(props["uniqueId"] == intent["diskUniqueId"], "Source disk has different physical identity")
            if not disk.get("managedBy") and props["diskState"] == "Unattached" and props["provisioningState"] == "Succeeded":
                require(disks == {0: (self.fixture.lower(), "Delete")}, "Detachment did not preserve the exact fixture LUN0")
                return readback["save"](self.out, path.name, {
                    "disk": self.disk, "diskUniqueId": intent["diskUniqueId"], "lease": self.lease,
                    "observedAtUtc": self.now().isoformat(), "publicCaSha256": intent["publicCaSha256"],
                    "handoffSha256": intent["handoffSha256"],
                })
            require(wait and self.now() < began + timedelta(minutes=4)
                    and (not disk.get("managedBy") or disk["managedBy"].lower() == self.loader.lower()),
                    "Detach outcome not verified; do not resubmit it")
            self.sleep(self.seconds(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        stage = Detach(args.state_dir, args.approval, args.approval_sha256)
        if args.apply:
            stage.apply()
        digest = stage.reconcile(wait=args.apply)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Private source disk detachment not verified: {err}\n")
    print(f"Exact source disk detached: sha256={digest}. The source and writer were not deployed.")


if __name__ == "__main__":
    main()
