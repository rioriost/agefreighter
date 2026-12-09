"""Operator-side Managed Run Command transport for a separately admitted P2 lane."""

import ast
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import time
import uuid


_evidence = runpy.run_path(str(Path(__file__).with_name("horizondb-p2-postgresql-restart-evidence.py")))
RUN_COMMAND = "?api-version=2024-07-01"
MARKERS = {
    "source-fixtures": "P2_POSTGRESQL_FIXTURE ",
    "source-overlay": "P2_POSTGRESQL_SOURCE_OVERLAY ",
    "source-bundle": "P2_POSTGRESQL_BUNDLE ",
    "source-detach-ready": "P2_POSTGRESQL_DETACH_READY ",
    "source-parity": "P2_POSTGRESQL_SOURCE_VERIFIED ",
    "writer-sql": "P2_POSTGRESQL_WRITER_SQL ",
    "clean-start": "P2_POSTGRESQL_CLEAN_STARTED ",
    "clean-proof": "P2_POSTGRESQL_CLEAN_PROOF ",
    rf"rehearse-{_evidence['UUID']}": "P2_POSTGRESQL_REHEARSAL ",
    rf"arm-{_evidence['UUID']}": _evidence["HANDOFF"],
    "recovery-initial": "P2_POSTGRESQL_ORIGINAL_JOB ",
    "recovery-resume": "P2_POSTGRESQL_RECOVERY_STARTED ",
    "recovery-terminal": "P2_POSTGRESQL_RECOVERY_TERMINAL ",
}
RESUME_ERRORS = {
    "restart evidence differs from the collected digest": "restart-evidence",
    "required loader boot or original source exit was not ready before cutoff": "boot-or-client-not-ready",
    "PostgreSQL recovery launch: the initial phase must have been claimed and must no longer be active": "initial-phase",
    "PostgreSQL recovery launch: the executable or migration admission differs from the clean suite": "clean-admission",
    "PostgreSQL recovery launch: require the original phase's linked exit-zero process receipt": "process-receipt",
    "PostgreSQL recovery launch: the loader boot does not match the admitted interruption": "loader-boot",
    "PostgreSQL recovery launch: require the read-only fixture mount and restored TPM-sealed source client": "fixture-or-client",
    "PostgreSQL recovery launch: require the restored TPM-sealed source client": "fixture-or-client",
    "PostgreSQL recovery launch: require the read-only fixture mount": "fixture-or-client",
    "PostgreSQL recovery launch: the PG18 fixture receipt differs from the clean admission": "fixture-receipt",
    "PostgreSQL recovery launch: the PG18 fixture receipt does not identify an ext4 filesystem": "fixture-receipt",
    "PostgreSQL recovery launch: the PG18 fixture differs from the original LUN 0 filesystem": "fixture-device",
    "PostgreSQL recovery launch: the PG18 fixture mountpoint is not the original empty directory": "fixture-mount",
    "PostgreSQL recovery launch: the PG18 fixture mount unit differs from the original read-only configuration": "fixture-mount",
    "PostgreSQL recovery launch: the exact PG18 fixture mount unit did not start": "fixture-mount",
    "PostgreSQL recovery launch: the original PG18 fixture is not mounted read-only": "fixture-mount",
    "PostgreSQL recovery launch: resume launch is outside the original restart or attempt window": "resume-window",
    "PostgreSQL recovery launch: refusing to replay an existing recovery phase": "prior-claim",
    "PostgreSQL recovery launch: the admitted recovery unit's needrestart exclusion is missing": "needrestart-exclusion",
    "PostgreSQL recovery launch: recovery service did not become active; preserve and inspect its private log": "service-not-active",
}
PROVISIONING_IN_PROGRESS_OR_SUCCEEDED = ("Accepted", "Creating", "Updating", "Succeeded")
EXECUTION_IN_PROGRESS = ("Unknown", "Pending", "Running")
EXECUTION_FAILED = ("Failed", "Canceled", "TimedOut")


def utc():
    return datetime.now(timezone.utc)


def read_arm_token(subscription, timeout, *, sleep=time.sleep):
    command = ["az", "account", "get-access-token", "--subscription", subscription,
               "--resource-type", "arm", "--only-show-errors", "-o", "json"]
    for delay in (1, 2, None):
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            if delay is None:
                raise
            sleep(delay)
    if result.returncode:
        raise ValueError("could not obtain an ARM token for the approved subscription")
    try:
        record = json.loads(result.stdout)
        token = record["accessToken"]
        token_subscription = record["subscription"].lower()
        token_type = record["tokenType"]
        # Use the POSIX time, not the CLI's deprecated local-time expiresOn value.
        expires = datetime.fromtimestamp(int(record["expires_on"]), timezone.utc)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        raise ValueError("Azure CLI did not return usable ARM token metadata") from None
    if token_subscription != subscription.lower() or token_type != "Bearer":
        raise ValueError("ARM token does not match the approved subscription")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
        raise ValueError("ARM credential is malformed")
    return token, expires


def boot_log(vm, subscription, timeout, *, run=subprocess.run):
    result = run(["az", "vm", "boot-diagnostics", "get-boot-log", "--ids", vm, "--subscription",
                  subscription, "--only-show-errors", "-o", "tsv"], capture_output=True, timeout=timeout)
    if result.returncode:
        if any(token in result.stderr for token in (b"BlobNotFound", b"Boot diagnostics data is not available", b"not be retrieved")):
            return None
        raise RuntimeError(f"Boot diagnostics GET failed with Azure CLI exit {result.returncode}")
    # TSV preserves bytes that the Azure CLI JSON formatter cannot decode.
    literal = result.stdout.strip()
    if len(literal) > 8 * 1024 * 1024 or not literal.startswith((b"b'", b'b"')):
        raise ValueError("Exact source boot log was not returned as bounded bytes")
    try:
        document = ast.literal_eval(literal.decode("ascii"))
    except (SyntaxError, ValueError) as err:
        raise ValueError("Malformed source boot log byte representation") from err
    if not isinstance(document, bytes):
        raise ValueError("Exact source boot log was not returned as bytes")
    return document.decode("utf-8", errors="replace").replace("\r", "")


class MarkerReadUnavailable(ValueError):
    def __init__(self, status, retry_after):
        super().__init__(f"Azure Run Command point read returned HTTP {status}")
        self.delay = int(retry_after) if retry_after and re.fullmatch(r"[0-9]{1,6}", retry_after) else 0


def record_resume_failure(failure, claim, observed, provisioning, view, reason):
    if failure.exists():
        return
    raw_intent = claim.read_bytes()
    intent = json.loads(raw_intent)
    categories = sorted({
        RESUME_ERRORS[line.strip()]
        for field in ("error", "executionMessage") if isinstance(view.get(field), str)
        for line in view[field].splitlines() if line.strip() in RESUME_ERRORS
    })
    execution, exit_code = view.get("executionState", "Unknown"), view.get("exitCode")
    _evidence["write_private_once"](failure, {
        "commandId": intent["commandId"], "scriptSha256": intent["scriptSha256"],
        "intentSha256": hashlib.sha256(raw_intent).hexdigest(),
        "observedAtUtc": observed.isoformat(), "reason": reason,
        "provisioningState": provisioning if provisioning in (
            *PROVISIONING_IN_PROGRESS_OR_SUCCEEDED, "Failed", "Canceled"
        ) else None,
        "executionState": execution if execution in (*EXECUTION_IN_PROGRESS, *EXECUTION_FAILED, "Succeeded") else None,
        "exitCode": exit_code if type(exit_code) is int and -(2**31) <= exit_code < 2**31 else None,
        "categories": categories,
    })


def command_request(token, method, path, timeout, request_id=None, cutoff=None, *, body=None):
    headers = {"Authorization": "Bearer " + token}
    with closing(http.client.HTTPSConnection(_evidence["ARM_HOST"], timeout=timeout)) as connection:
        if method == "PUT" and request_id and cutoff is not None and body is not None:
            headers.update({"x-ms-client-request-id": request_id, "Content-Type": "application/json"})
            connection.connect()
            if utc() >= cutoff:
                raise ValueError("cutoff passed opening the Azure connection; no Run Command request was sent")
        elif method != "GET" or body is not None:
            raise ValueError("Run Command transport accepts only GET or a claimed PUT")
        connection.request(method, path, body=body, headers=headers)
        with connection.getresponse() as response:
            if method == "PUT":
                return response.status
            if response.status == 404:
                return None
            if response.status in (408, 429, 500, 502, 503, 504):
                raise MarkerReadUnavailable(response.status, response.getheader("Retry-After"))
            if response.status != 200:
                raise ValueError(f"Azure Run Command point read returned HTTP {response.status}")
            return json.load(response)


def point_read(request, token, path, cutoff, *, now=utc, sleep=time.sleep):
    started = now()
    brief = min(cutoff, started + timedelta(minutes=1))
    resource, _, query = path.partition("?")
    polling_command = "/runCommands/" in resource and "$expand=instanceView" in query.split("&")
    dns_cutoff = min(cutoff, started + timedelta(minutes=8)) if polling_command else brief
    attempt_cutoff = brief
    backoff = 1
    while True:
        remaining = (attempt_cutoff - now()).total_seconds()
        if remaining <= 0:
            raise TimeoutError("Azure point read exceeded its approved window")
        try:
            result = request(token, "GET", path, min(8, remaining))
        except (MarkerReadUnavailable, TimeoutError, ConnectionError, socket.gaierror) as error:
            attempt_cutoff = brief
            if isinstance(error, socket.gaierror):
                if error.errno not in (socket.EAI_AGAIN, socket.EAI_NONAME):
                    raise
                attempt_cutoff = dns_cutoff
            delay = max(backoff, error.delay if isinstance(error, MarkerReadUnavailable) else 0)
            if delay >= (attempt_cutoff - now()).total_seconds():
                raise
            sleep(delay)
            backoff = min(8, backoff * 2)
        else:
            if now() >= attempt_cutoff:
                raise TimeoutError("Azure point read exceeded its approved window")
            return result


def managed_marker(loader, name, script, seconds, cutoff, state, request, now=utc, sleep=time.sleep, *, period=2,
                   observe_only=False):
    scope = _evidence["RESOURCE"].fullmatch(loader)
    prefixes = [prefix for pattern, prefix in MARKERS.items() if re.fullmatch("p2-postgres-" + pattern, name)]
    if scope is None or scope["source"] or len(prefixes) != 1:
        raise ValueError("require an exact PostgreSQL loader and recovery command name")
    if type(period) is not int or not 1 <= period <= (5 if name.startswith("p2-postgres-arm-") else 20):
        raise ValueError("polling interval is outside the recovery command window")
    prefix, = prefixes
    raw = script.encode()
    if not raw or len(raw) > 48_000 or b"\0" in raw or type(seconds) is not int or not 0 < seconds <= 16 * 3600:
        raise ValueError("Run Command exceeds the approved guest payload or timeout")
    if not state.is_absolute() or state != state.resolve(strict=True) or not state.is_dir():
        raise ValueError("require the approved canonical Run Command state directory")
    stat = state.stat()
    if stat.st_uid != os.getuid() or stat.st_mode & 0o777 != 0o700:
        raise ValueError("Run Command state directory must be private and operator-owned")
    path = loader + "/runCommands/" + name
    # A new nonce must not circumvent an ambiguous prior submission for this phase.
    key = hashlib.sha256(f"{loader.lower()}/{prefix}".encode()).hexdigest()[:24]
    claim = state / f"{key}-run-command-intent.json"
    failure = state / f"{key}-run-command-failure.json" if name == "p2-postgres-recovery-resume" else None
    digest = hashlib.sha256(raw).hexdigest()

    def timeout():
        remaining = (cutoff - now()).total_seconds()
        if remaining <= 0:
            raise ValueError(f"{name}: observation window expired")
        return min(8, remaining)

    if observe_only:
        original = json.loads(claim.read_bytes())
        if original["commandId"] != path or original["scriptSha256"] != digest or not (
            _evidence["timestamp"](original["claimedAtUtc"]) <= now() < _evidence["timestamp"](original["cutoffUtc"])
        ):
            raise ValueError(f"{name}: observer differs from the original command, script, or window")
        cutoff = min(cutoff, _evidence["timestamp"](original["cutoffUtc"]))
    else:
        if claim.exists():
            raise ValueError(f"{name}: Run Command intent already exists; do not resubmit")
        checked = subprocess.run(["bash", "-n"], input=raw, capture_output=True, timeout=timeout())
        if checked.returncode:
            raise ValueError(f"{name}: invalid guest shell")
        if request("GET", path + RUN_COMMAND, timeout()) is not None:
            raise ValueError(f"{name}: Run Command already exists; do not overwrite")
        request_id = str(uuid.uuid4())
        _evidence["write_private_once"](claim, {"commandId": path, "clientRequestId": request_id,
                                               "scriptSha256": digest, "claimedAtUtc": now().isoformat(),
                                               "cutoffUtc": cutoff.isoformat()})
        body = json.dumps({"location": "japaneast", "properties": {
            "source": {"script": script}, "asyncExecution": True, "timeoutInSeconds": seconds,
        }}).encode()
        try:
            status = request("PUT", path + RUN_COMMAND, timeout(), request_id, cutoff, body=body)
        except (OSError, http.client.HTTPException) as err:
            raise ValueError(f"{name}: submission outcome is unknown; preserve {claim.name} and do not resubmit") from err
        if status not in (200, 201):
            raise ValueError(f"{name}: submission returned HTTP {status}; do not resubmit")

    # The PUT response is not a guest result. Do not follow the provisioning operation.
    last_error = None
    while now() < cutoff:
        if failure is not None and failure.exists():
            raise ValueError(f"{name}: prior terminal failure; diagnostics: {failure.name}")
        try:
            record = request("GET", path + RUN_COMMAND + "&$expand=instanceView", timeout())
        except (MarkerReadUnavailable, TimeoutError, ConnectionError) as err:
            last_error = err
            delay = err.delay if isinstance(err, MarkerReadUnavailable) else 0
            sleep(min(max(delay, period), max(0, (cutoff - now()).total_seconds())))
            continue
        last_error = None
        observed = now()
        if observed >= cutoff:
            break
        if record is not None:
            if record["id"].lower() != path.lower():
                raise ValueError(f"{name}: response is not from the exact submitted command")
            properties = record["properties"]
            provisioning = properties.get("provisioningState")
            view = properties.get("instanceView") or {}
            execution = view.get("executionState", "Unknown")
            if provisioning not in PROVISIONING_IN_PROGRESS_OR_SUCCEEDED:
                reason, message = "provisioning", "Run Command provisioning did not succeed"
            elif execution == "Succeeded":
                output = view.get("output")
                lines = output.splitlines() if isinstance(output, str) else []
                if type(view.get("exitCode")) is not int or view["exitCode"] != 0 or len(lines) != 1 or (
                    not lines[0].startswith(prefix) or not lines[0][len(prefix):].strip()
                ):
                    reason, message = "success-marker", "no exact terminal success marker"
                elif provisioning == "Succeeded":
                    if failure is not None and failure.exists():
                        raise ValueError(f"{name}: prior terminal failure; diagnostics: {failure.name}")
                    return lines[0][len(prefix):], observed, record
                else:
                    reason = None
            elif execution not in EXECUTION_IN_PROGRESS:
                reason, message = "execution", "guest command did not succeed"
            else:
                reason = None
            if reason:
                if failure is not None:
                    record_resume_failure(failure, claim, observed, provisioning, view, reason)
                    message += f"; diagnostics: {failure.name}"
                raise ValueError(f"{name}: {message}")
        sleep(min(period, max(0, (cutoff - now()).total_seconds())))
    raise ValueError(f"{name}: no terminal marker before cutoff") from last_error


class RecoveryMarkers:
    """Lease-scoped marker calls; restart approval and dispatch remain in the controller."""

    def __init__(self, loader, state, start, deadline, *, read_token=read_arm_token, send=command_request,
                 now=utc, sleep=time.sleep):
        scope = _evidence["RESOURCE"].fullmatch(loader)
        if scope is None or scope["source"] or start.utcoffset() != timedelta(0) or deadline.utcoffset() != timedelta(0) or (
            not timedelta(0) < deadline - start <= timedelta(hours=24)
        ):
            raise ValueError("require an exact PostgreSQL loader and a lease no longer than 24 hours")
        self.loader, self.state, self.start, self.deadline = loader, state, start, deadline
        self.subscription = scope["subscription"]
        self.read_token, self.send, self.now, self.sleep = read_token, send, now, sleep
        self.token, self.expires = None, start

    def marker(self, name, script, prefix, cutoff, seconds, period=2, *, observe_only=False):
        sent_at = self.now()
        if not self.start <= sent_at < cutoff <= self.deadline:
            raise ValueError(f"{name}: command is outside the original lease")
        if not any(re.fullmatch("p2-postgres-" + pattern, name) and prefix + " " == expected
                   for pattern, expected in MARKERS.items()):
            raise ValueError(f"{name}: marker prefix is not approved for this command")

        def request(method, path, timeout, request_id=None, dispatch_by=None, *, body=None):
            request_deadline = min(cutoff, self.now() + timedelta(seconds=timeout))

            def budget():
                remaining = (request_deadline - self.now()).total_seconds()
                if remaining <= 0:
                    raise ValueError(f"{name}: no remaining ARM request time")
                return remaining

            # A single arm/terminal watcher can outlive an ARM token.
            if self.token is None or self.expires <= self.now() + timedelta(minutes=2):
                self.token, self.expires = self.read_token(self.subscription, budget())
            request_budget = budget()
            if self.expires <= self.now() + timedelta(seconds=request_budget):
                raise ValueError(f"{name}: ARM token does not cover the request deadline")
            return self.send(self.token, method, path, request_budget, request_id,
                             request_deadline if method == "PUT" else dispatch_by, body=body)

        return managed_marker(self.loader, name, script, seconds, cutoff, self.state,
                              request, self.now, self.sleep, period=period, observe_only=observe_only)

    def rehearse(self, name, script, cutoff, seconds):
        nonce = name.removeprefix("p2-postgres-rehearse-")
        started = self.now()
        raw, observed, _ = self.marker(name, script, "P2_POSTGRESQL_REHEARSAL", cutoff, seconds)
        record = json.loads(raw)
        if not isinstance(record, dict) or set(record) != {"nonce", "publishedAtUtc", "bootId"} or (
            record["nonce"] != nonce or not re.fullmatch(_evidence["UUID"], record["bootId"])
        ):
            raise ValueError("rehearsal marker does not bind the exact nonce and loader boot")
        published = _evidence["timestamp"](record["publishedAtUtc"])
        latency = (observed - published).total_seconds()
        if published < started or not 0 <= latency <= 30:
            raise ValueError(f"harmless marker exceeded the 30-second gate or has an invalid timestamp ({latency:.2f}s)")
        return {**record, "receiptAtUtc": observed.isoformat(), "latencySeconds": latency}

    def arm(self, name, script, cutoff, seconds, resource, job, started_at):
        scope = _evidence["target_scope"](resource)
        if _evidence["loader_id"](resource, scope).lower() != self.loader.lower():
            raise ValueError("recovery arm is outside the original loader lane")
        started = _evidence["timestamp"](started_at)
        if not re.fullmatch(_evidence["UUID"], job) or not self.start <= started <= self.now():
            raise ValueError("recovery arm does not name a job started within the original lease")
        _, observed, record = self.marker(name, script, _evidence["HANDOFF"].rstrip(), cutoff, seconds, period=4)
        proof, _, armed_at, _ = _evidence["check_observer"](record, name, resource, job, observed, True)
        latency = (observed - armed_at).total_seconds()
        if proof["startedAtUtc"] != started_at or not 0 <= latency <= 30:
            raise ValueError(f"recovery arm exceeded the 30-second gate or differs from the original job ({latency:.2f}s)")
        return {**proof, "observedTerminalAtUtc": observed.isoformat(), "name": name}
