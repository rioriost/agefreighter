#!/usr/bin/env python3
"""Verify the writer using a read-only SQL probe on the original Entra loader."""

import argparse
import base64
from datetime import timedelta
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
SETUP = "configure-horizondb-p2-postgresql-writer.py"
PROBE = HERE.parent / "cmd/horizon-writer-probe/main.go"
LOADER_BUILD = "/var/lib/agefreighter-p2-postgresql-build"
MARKER = "P2_POSTGRESQL_WRITER_SQL"
RESERVE = timedelta(hours=12, minutes=17)
COMMAND_SECONDS = 75


def guest(step, writer, probe, probe_sha, commit):
    args = (writer["writerHost"], str(step.major), writer["identityClientId"], writer["identityPrincipalId"],
            writer["tenantId"], step.writers.deadline.isoformat())
    return f"""#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C P2_POSTGRESQL_WAVE_ID={shlex.quote(step.writers.wave)}
[[ "$(id -u)" == 0 && "$(hostname -s)" == {shlex.quote(step.binding.name)} ]]
dir=$(mktemp -d -- {LOADER_BUILD}/probe.XXXXXXXX)
trap 'rm -f -- "$dir/main.go" "$dir/probe" "$dir/build.log"; rmdir -- "$dir"' EXIT
printf '%s' {shlex.quote(base64.b64encode(probe).decode())} | base64 -d >"$dir/main.go"
printf '%s  %s\\n' {shlex.quote(probe_sha)} "$dir/main.go" | sha256sum --check --status
cd {LOADER_BUILD}/candidate
[[ "$(git rev-parse HEAD)" == {shlex.quote(commit)} ]]
git diff --quiet HEAD -- go.mod go.sum
export GOTOOLCHAIN=local GOWORK=off CGO_ENABLED=0 GOAMD64=v1 GOPATH={LOADER_BUILD}/gopath GOCACHE={LOADER_BUILD}/go-cache GOPROXY=off GOSUMDB=off
if ! timeout --kill-after=3s 30s {LOADER_BUILD}/go/bin/go build -trimpath -buildvcs=false -o "$dir/probe" "$dir/main.go" >"$dir/build.log" 2>&1; then
    echo 'Could not build the pinned read-only writer probe with the staged Go cache' >&2
    exit 1
fi
"$dir/probe" {shlex.join(args)}
"""


def validate(step, writer, proof):
    fields = ("identityClientId", "identityPrincipalId", "tenantId")
    version = rf"{step.major}\.[0-9]+(?:\.[0-9]+)?(?: \(Azure HorizonDB \([a-f0-9]{{7,40}}\)\(release\)\))?"
    step.need(set(proof) == {*fields, "host", "version", "age", "tlsVersion", "tokenExpiresAtUtc", "writerTlsVerified"}
              and all(proof[k] == writer[k] for k in fields) and proof["host"] == writer["writerHost"]
              and type(proof["tlsVersion"]) is int and proof["tlsVersion"] in (771, 772) and proof["writerTlsVerified"] is True
              and re.fullmatch(version, proof["version"])
              and re.fullmatch(r"1\.8\.[0-9]+", proof["age"])
              and step.at(proof["tokenExpiresAtUtc"]) >= step.writers.deadline + timedelta(minutes=5),
              "SQL proof did not verify the admitted writer, PostgreSQL major, AGE 1.8, TLS and credential lifetime")


def staged_build(step, stage_sha, ready_at):
    w, lane = step.writers, step.binding
    folder = w.out.parent / f"source-staging-pg{step.major}"
    stage = json.loads(step.pinned(folder / "bundle-stage-verified.json", stage_sha))
    mark = json.loads(step.pinned(folder / "fixtures-stage-receipt.json", stage["stageReceiptsSha256"]["fixtures"]))
    fixture = json.loads(mark["value"])
    step.need(stage["diskUniqueId"] == lane.disk_id and stage["lease"] == lane.lease and stage["loaderVmId"] == lane.loaderVmId
              and stage["bundleSha256"] == lane.bundle and stage["executableSha256"] == w.inputs["executableSha256"]
              and mark["commandId"] == lane.loader + "/runCommands/p2-postgres-source-fixtures"
              and w.start <= step.at(mark["observedAtUtc"]) <= step.at(stage["observedAtUtc"]) < ready_at
              and re.fullmatch(r"[a-f0-9]{40}", fixture["candidateCommit"])
              and all(re.fullmatch(r"[a-f0-9]{64}", fixture[k]) for k in ("receiptSha256", "portableDeltaExecutableSha256")),
              "Original fixture and staged Go build do not match the admitted PostgreSQL source")
    return {
        "bundleStageSha256": stage_sha, "bundleSha256": lane.bundle, "executableSha256": stage["executableSha256"],
        "candidateCommit": fixture["candidateCommit"], "fixtureReceiptSha256": fixture["receiptSha256"],
        "portableDeltaExecutableSha256": fixture["portableDeltaExecutableSha256"],
    }


def verify(step, approval, approval_sha, probe, markers, *, observe):
    w, lane = step.writers, step.binding
    cutoff = w.deadline - RESERVE
    step.need(approval["major"] == step.major and approval["waveId"] == w.wave and approval["subscriptionId"] == w.sub,
              "SQL approval differs from the original writer lane")
    name = step.file("sql-ready")
    step.need(not (w.out / name).exists(), "Writer SQL receipt is already recorded")
    digest = approval["writerControlplaneSha256"]
    control = json.loads(step.pinned(w.out / step.file("controlplane-ready"), digest))
    control_time = step.at(control["writerReadyAtUtc"])
    step.need(control == {**step.original, "setupApprovalSha256": step.approval_sha, "writersArmSha256": step.arm_sha,
                         "writerReadyAtUtc": control["writerReadyAtUtc"], "sqlReady": False}
              and w.start <= control_time < step.cutoff and control_time <= w.now() < cutoff,
              "SQL probe requires the original terminal control-plane receipt")
    build = staged_build(step, approval["bundleStageSha256"], control_time)
    w.verify_nat(cutoff)
    step.need(w.actual_writer(lane, configured=True, cutoff=cutoff) == step.original,
              "Original writer changed before the read-only SQL check")
    retain = None
    if not observe:
        runway = RESERVE + timedelta(seconds=COMMAND_SECONDS)
        retain = w.gate(SimpleNamespace(loader=lane.loader, lease_id=lane.lease, guard_sha=w.gate.digest,
                                        start=w.start, deadline=w.deadline), runway)
        step.need(w.now() < w.deadline - runway, "Insufficient time to obtain SQL proof and admit the clean suite")
    transport = markers(lane.loader, w.out, w.start, w.deadline, now=w.now)
    line, observed, record = transport.marker(
        "p2-postgres-writer-sql", guest(step, control, probe, approval["probeSourceSha256"], build["candidateCommit"]),
        MARKER, cutoff, COMMAND_SECONDS, period=3, observe_only=observe,
    )
    proof = json.loads(line)
    validate(step, control, proof)
    step.need(control_time <= observed <= w.now() < cutoff and w.seconds(3, cutoff) == 3,
              "Writer SQL proof missed the clean-admission window")
    return step.readback["save"](w.out, name, {
        **proof, **step.original, **build, "writerControlplaneSha256": digest, "sqlApprovalSha256": approval_sha,
        "writerReadyAtUtc": observed.isoformat(), "commandId": record["id"], "scheduledGuard": retain, "sqlReady": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval", "writer-activation", "writer-setup"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        raw = args.approval.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.approval_sha256:
            raise ValueError("Writer SQL approval differs from review")
        approval = json.loads(raw)
        if approval["format"] != "agefreighter-postgresql-p2-writer-sql-v1" or approval["probeExactWriter"] is not True or (
            approval["stateDir"] != str(args.state_dir)
        ):
            raise ValueError("Require separate pinned read-only SQL verification")
        if hashlib.sha256((HERE / SETUP).read_bytes()).hexdigest() != approval["setupExecutorSha256"]:
            raise ValueError("Writer setup executor differs from review")
        mod = runpy.run_path(str(HERE / SETUP))
        step = mod["load_approved"](args.state_dir, args.writer_setup, approval["writerSetupSha256"], args.writer_activation)
        step.pinned(Path(__file__), approval["executorSha256"])
        probe = step.pinned(PROBE, approval["probeSourceSha256"])
        markers = step.readback["automation"]["_transport"]["RecoveryMarkers"]
        digest = verify(step, approval, args.approval_sha256, probe, markers, observe=args.observe)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Writer SQL readiness not verified: {err}\n")
    print(f"Writer SQL readiness verified: sha256={digest}. The clean migration has not started.")


if __name__ == "__main__":
    main()
