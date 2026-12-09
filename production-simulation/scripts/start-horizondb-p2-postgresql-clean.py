#!/usr/bin/env python3
"""Start one clean suite with the original writer, fixture, and source admission."""

import argparse
import base64
from datetime import timedelta
import gzip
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
WRITER_SQL = "verify-horizondb-p2-postgresql-writer.py"
LAUNCHER = "run-horizondb-p2-postgresql-clean.sh"
TOOLS = "/usr/local/lib/agefreighter-p2-postgresql"
EVIDENCE = "/var/lib/agefreighter-p2"
ARTIFACTS = {LAUNCHER, "run-horizondb-p2-postgresql-recovery.py", "horizondb-p2-postgresql-restart-evidence.py"}
MINIMUM_AFTER = timedelta(hours=12, minutes=16)
TIMEOUT = 40


def guest(lane, permit, artifacts):
    admit = EVIDENCE + "/postgresql-clean-admission.json"
    values = json.loads(permit)
    checks = {
        f"{EVIDENCE}/fixture-receipt.json": values["fixtureReceiptSha256"],
        f"{EVIDENCE}/postgresql-source-before/receipt.json": values["sourceBeforeSha256"],
        f"{EVIDENCE}/postgresql-staging/bundle-receipt.json": values["bundleSha256"],
        f"{TOOLS}/qualification.test": values["executableSha256"],
        f"{TOOLS}/portablefixture-delta": values["portableDeltaExecutableSha256"],
    }
    if not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in checks.values()) or set(artifacts) != ARTIFACTS:
        raise ValueError("Invalid clean binary, fixture, source or staged recovery artifact pins")
    commands = [
        "#!/bin/bash\nset -eEuo pipefail\numask 077\nexport LC_ALL=C",
        f'[[ "$(id -u)" == 0 && "$(hostname -s)" == {shlex.quote(lane.name)} ]]',
        """[[ ",$(findmnt -rn -o OPTIONS --mountpoint /mnt/agefreighter-p2)," == *,ro,* ]]""",
        """[[ "$(systemctl show apt-daily-upgrade.service -p ActiveState --value)" == inactive ]]""",
        "systemctl is-active --quiet agefreighter-p2-postgresql-client.service",
        f"test ! -e {EVIDENCE}/postgresql-results && test ! -e {EVIDENCE}/postgresql-clean.log",
        "set -o noclobber",
    ]
    for path in (admit, *(f"{TOOLS}/{name}" for name in sorted(ARTIFACTS))):
        commands.append(f"[[ ! -e {path} && ! -L {path} ]]")
    sums = "".join(f"{digest}  {path}\n" for path, digest in checks.items())
    commands.append(f"printf '%s' {shlex.quote(sums)} | sha256sum --strict --check --status")
    for name in sorted(artifacts):
        path, raw = f"{TOOLS}/{name}", artifacts[name]
        encoded = shlex.quote(base64.b64encode(gzip.compress(raw, mtime=0)).decode())
        digest = hashlib.sha256(raw).hexdigest()
        commands.append(f"printf '%s' {encoded} | base64 -d | gzip -d >{path}")
        commands.append(f"printf '%s  %s\\n' {digest} {path} | sha256sum --strict --check --status")
    encoded = shlex.quote(base64.b64encode(permit).decode())
    commands.extend((
        f"printf '%s' {encoded} | base64 -d >{admit}",
        f"sync -f {admit}",
        f"exec /bin/bash {TOOLS}/{LAUNCHER} start",
    ))
    return "\n".join(commands) + "\n"


def launch(step, sql_tool, approval, approval_sha, artifacts, markers, *, observe):
    w, lane = step.writers, step.binding
    step.need((approval["major"], approval["waveId"], approval["subscriptionId"]) == (step.major, w.wave, w.sub),
              "Clean launch approval differs from the original lane")
    cutoff = w.deadline - MINIMUM_AFTER
    ready_sha = approval["writerSqlSha256"]
    ready = json.loads(step.pinned(w.out / step.file("sql-ready"), ready_sha))
    ready_at = step.at(ready["writerReadyAtUtc"])
    step.need(ready["sqlReady"] is True and all(ready[k] == value for k, value in step.original.items())
              and ready["commandId"] == lane.loader + "/runCommands/p2-postgres-writer-sql"
              and w.start <= ready_at < w.deadline - sql_tool["RESERVE"] and ready_at <= w.now() < cutoff,
              "Require terminal same-lease SQL readiness")
    build = sql_tool["staged_build"](step, ready["bundleStageSha256"], ready_at)
    step.need(all(ready[k] == value for k, value in build.items()), "Writer SQL proof differs from the original staged build")
    sql_tool["validate"](step, step.original, {
        key: ready[key] for key in ("host", "version", "age", "tlsVersion", "tokenExpiresAtUtc", "writerTlsVerified",
                                    "identityClientId", "identityPrincipalId", "tenantId")
    })
    permit = {
        "postgresqlMajor": step.major, "waveId": w.wave, "deadlineUtc": w.deadline.isoformat(), "subscriptionId": w.sub,
        "leaseId": lane.lease, "identityClientId": ready["identityClientId"], "writerHost": ready["writerHost"],
        "writerReadyAtUtc": ready["writerReadyAtUtc"], "guardConfigSha256": w.gate.digest,
        **{key: ready[key] for key in ("bundleSha256", "sourceBeforeSha256", "fixtureReceiptSha256",
                                      "portableDeltaExecutableSha256", "executableSha256")},
    }
    raw = (json.dumps(permit, separators=(",", ":"), allow_nan=False) + "\n").encode()
    receipt = w.out / f"clean-started-pg{step.major}.json"
    admission = w.out / f"clean-admission-pg{step.major}.json"
    step.need(not receipt.exists(), "Clean start receipt is already recorded")
    digest = hashlib.sha256(raw).hexdigest()
    script = guest(lane, raw, artifacts)
    scheduled = None
    if observe:
        step.pinned(admission, digest)
    else:
        step.need(not admission.exists(), "Clean admission already exists; observe only")
        runway = MINIMUM_AFTER + timedelta(seconds=TIMEOUT)
        scheduled = w.gate(SimpleNamespace(loader=lane.loader, lease_id=lane.lease, guard_sha=w.gate.digest,
                                           start=w.start, deadline=w.deadline), runway)
        step.need(w.now() < w.deadline - runway, "Clean start has insufficient runway")
        w.scope_check(lane, w.deadline - runway)
        step.readback["prepare"]["write_new"](admission, raw)
        directory = os.open(w.out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    transport = markers(lane.loader, w.out, w.start, w.deadline, now=w.now)
    value, observed, record = transport.marker("p2-postgres-clean-start", script, "P2_POSTGRESQL_CLEAN_STARTED",
                                                cutoff, TIMEOUT, period=2, observe_only=observe)
    step.need(value == "active" and ready_at <= observed <= w.now() < cutoff, "Clean unit was not active within the original lease")
    return step.readback["save"](w.out, receipt.name, {
        "approvalSha256": approval_sha, "writerSqlSha256": ready_sha, "admissionSha256": digest,
        "commandId": record["id"], "observedAtUtc": observed.isoformat(), "scheduledGuard": scheduled,
        "unit": "agefreighter-p2-postgresql-clean.service", "migrationVerified": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("state-dir", "approval", "writer-activation", "writer-setup"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        raw = args.approval.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.approval_sha256:
            raise ValueError("Clean launch approval differs from review")
        approval = json.loads(raw)
        if approval["format"] != "agefreighter-postgresql-p2-clean-start-v1" or approval["startExactClean"] is not True or (
            approval["stateDir"] != str(args.state_dir) or set(approval["artifactsSha256"]) != ARTIFACTS
        ):
            raise ValueError("Require one separately approved clean suite with pinned artifacts")
        for path, key in ((SETUP, "setupExecutorSha256"), (WRITER_SQL, "sqlExecutorSha256"), (Path(__file__).name, "executorSha256")):
            if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != approval[key]:
                raise ValueError(f"{path}: clean launch dependency differs from review")
        mod = runpy.run_path(str(HERE / SETUP))
        step = mod["load_approved"](args.state_dir, args.writer_setup, approval["writerSetupSha256"], args.writer_activation)
        artifacts = {name: step.pinned(HERE / name, digest) for name, digest in approval["artifactsSha256"].items()}
        sql_tool = runpy.run_path(str(HERE / WRITER_SQL))
        markers = step.readback["automation"]["_transport"]["RecoveryMarkers"]
        digest = launch(step, sql_tool, approval, args.approval_sha256, artifacts, markers, observe=args.observe)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, StopIteration, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as err:
        parser.exit(1, f"Clean launch not verified: {err}\n")
    print(f"Original PostgreSQL clean suite became active: sha256={digest}. Terminal migration and recovery are not verified.")


if __name__ == "__main__":
    main()
