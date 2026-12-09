#!/usr/bin/env python3
"""Observe, dispatch, or verify one scoped PostgreSQL recovery restart."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import uuid


UUID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
SHA = re.compile(r"[a-f0-9]{64}")
RESOURCE = re.compile(
    rf"/subscriptions/(?P<subscription>{UUID})"
    r"/resourceGroups/rg-agefreighter-horizon-p2-(?P<wave>[0-9]{8}-w(?:0[1-9]|[1-9][0-9]))"
    r"-postgresql-pg(?P<major>17|18)/providers/Microsoft.Compute/virtualMachines/"
    r"afhp2-(?P=wave)-postgresql-pg(?P=major)(?P<source>-source)?",
    re.IGNORECASE | re.ASCII,
)
ARM_PATH = Path("/var/lib/agefreighter-p2/postgresql-results/recovery-arm.json")
HANDOFF = "P2_POSTGRESQL_ARM_HANDOFF "
HANDOFF_KEYS = {"jobId", "restartResourceId", "committedRowsAtArm", "dispatchByUtc",
                "recoveryArmSha256", "startedAtUtc", "observedAtUtc"}
ACTION = "microsoft.compute/virtualmachines/restart/action"
ARM_HOST = "management.azure.com"
COMPUTE = "?api-version=2026-04-01"
INSTANCE = COMPUTE + "&$expand=instanceView"
DISPATCH_KEYS = {"action", "resourceId", "vmId", "jobId", "leaseId", "observerName",
                 "leaseStartUtc", "leaseDeadlineUtc", "stateDir"}
EVENT_LIMIT = 5000
PROJECTION = (
    "[].{eventDataId:eventDataId,resourceId:resourceId,correlationId:correlationId,"
    "category:category.value,operationName:operationName.value,status:status.value,"
    "eventTimestamp:eventTimestamp,submissionTimestamp:submissionTimestamp}"
)


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("restart evidence timestamps must be strings")
    at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if at.utcoffset() != timedelta(0):
        raise ValueError("restart evidence timestamps must be UTC")
    return at


def target_scope(target):
    scope = RESOURCE.fullmatch(target)
    if scope is None or bool(scope["source"]) != (scope["major"] == "17"):
        raise ValueError("arm must name the exact PG17 source or PG18 loader VM")
    return scope


def arm_window(arm, now):
    started = timestamp(arm["startedAtUtc"])
    armed_at = timestamp(arm["observedAtUtc"])
    cutoff = min(started + timedelta(hours=3), armed_at + timedelta(minutes=17))
    if not started <= armed_at <= now < cutoff:
        raise ValueError("restart evidence collection is outside the original attempt window")
    return armed_at, cutoff


def read_arm(arm_path, digest, now):
    raw = arm_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("require the independently observed arm digest")
    arm = json.loads(raw)
    scope = target_scope(arm["restartResourceId"])
    armed_at, cutoff = arm_window(arm, now)
    return arm, scope, armed_at, cutoff


def validate_job_target(arm, resource_id, job_id):
    if arm["restartResourceId"].lower() != resource_id.lower() or arm["jobId"] != job_id:
        raise ValueError("the arm differs from the independently approved VM or original job")


def in_fault_window(scope, rows):
    lower, upper = (22_400_000, 25_200_000) if scope["major"] == "17" else (42_000_000, 44_800_000)
    return type(rows) is int and lower <= rows < upper


def verify_dispatch_arm(arm, scope, resource_id, job_id, armed_at, cutoff, now):
    validate_job_target(arm, resource_id, job_id)
    dispatch_by = min(cutoff, armed_at + timedelta(minutes=2))
    if not armed_at <= now < dispatch_by:
        raise ValueError("the arm is too old for dispatch")
    checkpoint = arm["checkpoint"]
    rows = checkpoint["CommittedRows"]
    counters = ("GraphGenerationID", "NextBatchID", "RejectedRows", "SourceRejectedRows")
    if any(type(checkpoint[key]) is not int for key in counters) or (
        checkpoint["ID"] != job_id or checkpoint["Status"] != "running" or not in_fault_window(scope, rows)
    ) or (
        checkpoint["GraphGenerationID"] <= 0 or checkpoint["NextBatchID"] <= 1
        or not isinstance(checkpoint["ResumeToken"], str) or not checkpoint["ResumeToken"]
        or not SHA.fullmatch(checkpoint["ConfigFingerprint"])
        or checkpoint["RejectedRows"] != 0 or checkpoint["SourceRejectedRows"] != 0
    ):
        raise ValueError("the original job is not at an eligible durable checkpoint")
    return {"jobId": job_id, "restartResourceId": resource_id, "committedRowsAtArm": rows,
            "dispatchByUtc": dispatch_by.isoformat()}


def arm_handoff(raw, digest, identity, boot_id, resource_id, job_id, now):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("the ready marker does not bind the durable arm")
    arm = json.loads(raw)
    scope = target_scope(resource_id)
    armed_at, cutoff = arm_window(arm, now)
    if any(arm[key] != identity[key] for key in ("jobId", "jobConfigSha256", "admissionSha256", "startedAtUtc")):
        raise ValueError("arm does not match the durable attempt identity")
    if not re.fullmatch(UUID, boot_id) or arm["before"]["loaderBootId"] != boot_id:
        raise ValueError("arm was not produced in the current loader boot")
    return {
        **verify_dispatch_arm(arm, scope, resource_id, job_id, armed_at, cutoff, now),
        "startedAtUtc": arm["startedAtUtc"], "observedAtUtc": arm["observedAtUtc"],
        "recoveryArmSha256": digest,
    }


def loader_id(resource_id, scope):
    return resource_id[:-len("-source")] if scope["source"] else resource_id


def observe_arm(resource_id, job_id, deadline):
    scope = target_scope(resource_id)
    loader = loader_id(resource_id, scope).rsplit("/", 1)[-1]
    if socket.gethostname().lower() != loader.lower():
        raise ValueError("observer must run on the exact approved lane's loader")
    now = datetime.now(timezone.utc)
    if not now < deadline <= now + timedelta(hours=3):
        raise ValueError("observer requires a live cutoff no more than three hours away")
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    while now < deadline:
        try:
            ready = json.loads(ARM_PATH.with_name("recovery-arm-ready.json").read_bytes())
        except FileNotFoundError:
            time.sleep(min(0.5, (deadline - now).total_seconds()))
            now = datetime.now(timezone.utc)
            continue
        raw = ARM_PATH.read_bytes()
        identity = json.loads(ARM_PATH.with_name("recovery-identity.json").read_bytes())
        now = datetime.now(timezone.utc)
        if now >= deadline:
            break
        return arm_handoff(raw, ready["recoveryArmSha256"], identity, boot_id, resource_id, job_id, now)
    raise ValueError("the loader did not publish an eligible arm before the observer cutoff")


def check_observer(record, name, resource_id, job_id, now, dispatch):
    scope = target_scope(resource_id)
    if record["id"].lower() != observer_id(resource_id, scope, name).lower():
        raise ValueError("observer response is not from the exact approved lane's command")
    properties = record["properties"]
    view = properties["instanceView"]
    if properties["provisioningState"] != "Succeeded" or view["executionState"] != "Succeeded" or (
        type(view["exitCode"]) is not int or view["exitCode"] != 0
    ):
        raise ValueError("observer command has not completed successfully")
    output = view["output"].splitlines()
    if len(output) != 1 or not output[0].startswith(HANDOFF):
        raise ValueError("require precisely one observer handoff marker")
    proof = json.loads(output[0].removeprefix(HANDOFF))
    if not isinstance(proof, dict) or set(proof) != HANDOFF_KEYS or not SHA.fullmatch(proof["recoveryArmSha256"]):
        raise ValueError("observer marker differs from the arm handoff contract")
    validate_job_target(proof, resource_id, job_id)
    armed_at, cutoff = arm_window(proof, now)
    dispatch_by = min(cutoff, armed_at + timedelta(minutes=2))
    if timestamp(proof["dispatchByUtc"]) != dispatch_by or not in_fault_window(scope, proof["committedRowsAtArm"]):
        raise ValueError("observer marker has an invalid dispatch window or checkpoint")
    if dispatch and now >= dispatch_by:
        raise ValueError("the arm is too old for dispatch")
    return proof, scope, armed_at, cutoff


def observer_id(resource_id, scope, name):
    if not re.fullmatch(rf"p2-postgres-arm-{UUID}", name):
        raise ValueError("require the independently assigned observer command name")
    return f"{loader_id(resource_id, scope)}/runCommands/{name}"


def read_dispatch_permit(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("require the independently approved dispatch permit digest")
    permit = json.loads(raw)
    if set(permit) != DISPATCH_KEYS or permit["action"].lower() != ACTION or any(
        not re.fullmatch(UUID, permit[key]) for key in ("vmId", "jobId", "leaseId")
    ):
        raise ValueError("dispatch permit must authorize an exact VM, lease and original job")
    return permit


def write_private_once(path, record):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as err:
        raise ValueError(f"{path.name} already exists; do not reissue the restart") from err
    with os.fdopen(fd, "w") as stream:
        json.dump(record, stream, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def arm_request(token, method, path, timeout, request_id=None, dispatch_by=None):
    headers = {"Authorization": "Bearer " + token}
    if request_id:
        headers["x-ms-client-request-id"] = request_id
    with closing(http.client.HTTPSConnection(ARM_HOST, timeout=timeout)) as connection:
        if method == "POST":
            if not request_id or dispatch_by is None:
                raise ValueError("restart transport requires a claimed request and cutoff")
            connection.connect()
            if datetime.now(timezone.utc) >= dispatch_by:
                raise ValueError("arm expired opening the Azure connection; no restart request was sent")
        connection.request(method, path, headers=headers)
        with connection.getresponse() as response:
            if method == "POST":
                return response.status, response.getheader("x-ms-correlation-request-id")
            if response.status != 200:
                raise ValueError(f"Azure pre-dispatch read returned HTTP {response.status}")
            return json.load(response)


def dispatch_paths(state, resource):
    key = hashlib.sha256(resource.lower().encode()).hexdigest()[:24]
    return state / f"{key}-restart-intent.json", state / f"{key}-restart-response.json"


def dispatch_restart(permit, permit_sha, request, now):
    resource = permit["resourceId"]
    scope = target_scope(resource)
    observer = observer_id(resource, scope, permit["observerName"])
    starts = timestamp(permit["leaseStartUtc"])
    lease_deadline = timestamp(permit["leaseDeadlineUtc"])
    if not starts <= now() < lease_deadline <= starts + timedelta(hours=24):
        raise ValueError("restart approval is outside its original lease")
    state = Path(permit["stateDir"])
    if not state.is_absolute() or state != state.resolve(strict=True) or not state.is_dir():
        raise ValueError("require the approved canonical dispatch state directory")
    stat = state.stat()
    if stat.st_uid != os.getuid() or stat.st_mode & 0o777 != 0o700:
        raise ValueError("dispatch state directory must be private and operator-owned")
    claim, reply = dispatch_paths(state, resource)
    if claim.exists() or reply.exists():
        raise ValueError("the restart intent or response already exists; do not reissue the restart")
    vm = request("GET", resource + INSTANCE, 8)
    properties = vm["properties"]
    if vm["id"].lower() != resource.lower() or properties["vmId"].lower() != permit["vmId"] or (
        vm["tags"]["qualificationLease"] != permit["leaseId"] or properties["provisioningState"] != "Succeeded"
        or "PowerState/running" not in {status["code"] for status in properties["instanceView"]["statuses"]}
    ):
        raise ValueError("the approved VM incarnation and lease are not running")
    record = request("GET", observer + INSTANCE, 8)
    observed_at = now()
    proof, _, _, _ = check_observer(record, permit["observerName"], resource, permit["jobId"], observed_at, True)
    started = timestamp(proof["startedAtUtc"])
    if not starts <= started or started + timedelta(hours=5, minutes=1) > lease_deadline:
        raise ValueError("the original attempt cannot fit the approved lease and recovery reserves")
    request_id = str(uuid.uuid4())
    intent = {"permitSha256": permit_sha, "resourceId": resource, "clientRequestId": request_id,
              "jobId": permit["jobId"], "observerName": permit["observerName"],
              "observedAtUtc": observed_at.isoformat(), "observerResult": {
                  "id": record["id"], "properties": {"provisioningState": "Succeeded", "instanceView": {
                      "executionState": "Succeeded", "exitCode": 0, "output": HANDOFF + json.dumps(proof)
                  }}
              }}
    write_private_once(claim, intent)
    dispatch_by = timestamp(proof["dispatchByUtc"])
    remaining = (dispatch_by - now()).total_seconds()
    if remaining <= 0:
        raise ValueError("arm expired after recording intent; no restart request was sent")
    # Never retry this POST, including on an HTTP error or a lost response.
    try:
        status, correlation = request("POST", resource + "/restart" + COMPUTE,
                                      min(8, remaining), request_id, dispatch_by)
    except (OSError, http.client.HTTPException) as err:
        raise ValueError(f"restart response unknown; preserve {claim.name} and do not reissue") from err
    if status not in (200, 202) or not re.fullmatch(UUID, (correlation or "").lower()):
        raise ValueError(f"restart returned HTTP {status} without usable acceptance proof; do not reissue")
    receipt = {"permitSha256": permit_sha, "resourceId": resource, "jobId": permit["jobId"],
               "recoveryArmSha256": proof["recoveryArmSha256"], "clientRequestId": request_id,
               "activityCorrelationId": correlation.lower(), "httpStatus": status,
               "respondedAtUtc": now().isoformat()}
    write_private_once(reply, receipt)
    return receipt


def read_dispatched_arm(path, now):
    reply = json.loads(path.read_bytes())
    target = reply["resourceId"]
    scope = target_scope(target)
    intent_path, response_path = dispatch_paths(path.parent, target)
    if path != response_path:
        raise ValueError("require the original named dispatch response")
    intent = json.loads(intent_path.read_bytes())
    if any(intent[key] != reply[key] for key in ("permitSha256", "clientRequestId", "resourceId", "jobId")) or (
        not SHA.fullmatch(reply["permitSha256"]) or not re.fullmatch(UUID, reply["clientRequestId"])
        or not re.fullmatch(UUID, reply["activityCorrelationId"]) or reply["httpStatus"] not in (200, 202)
    ):
        raise ValueError("restart response is not bound to the original dispatch intent")
    observed = timestamp(intent["observedAtUtc"])
    proof, _, armed_at, cutoff = check_observer(
        intent["observerResult"], intent["observerName"], target, intent["jobId"], now, False,
    )
    if reply["recoveryArmSha256"] != proof["recoveryArmSha256"] or not (
        armed_at <= observed < timestamp(proof["dispatchByUtc"]) and observed <= timestamp(reply["respondedAtUtc"]) <= now
    ):
        raise ValueError("restart response does not match the observed arm digest and dispatch times")
    return scope, target, reply["recoveryArmSha256"], reply["activityCorrelationId"], armed_at, cutoff


def bundle_events(events, target, digest, correlation, armed_at, cutoff, now):
    if not isinstance(events, list) or len(events) >= EVENT_LIMIT:
        raise ValueError("restart activity query is incomplete")
    pair, matched = {}, []
    for event in events:
        if (event["correlationId"] or "").lower() != correlation or (event["operationName"] or "").lower() != ACTION:
            continue
        if (event["resourceId"] or "").lower() != target.lower() or event["category"] != "Administrative":
            raise ValueError("the correlation also names a restart outside the armed VM")
        status = event["status"]
        if status in ("Started", "Succeeded"):
            if status in pair:
                raise ValueError("ambiguous restart activity")
            pair[status] = event
        elif status not in ("Accepted", "In Progress"):
            raise ValueError(f"unexpected restart status: {status!r}")
        matched.append(event)

    start = pair.get("Started")
    if start:
        requested = timestamp(start["eventTimestamp"])
        if not armed_at <= requested <= armed_at + timedelta(minutes=2):
            raise ValueError("restart did not start in the armed request window")
        cutoff = min(cutoff, requested + timedelta(minutes=15))
    if now >= cutoff:
        raise ValueError("restart evidence arrived too late to resume")
    finish = pair.get("Succeeded")
    if not start or not finish:
        return None
    done = timestamp(finish["eventTimestamp"])
    if not requested < done <= now or start["eventDataId"] == finish["eventDataId"]:
        raise ValueError("restart requires distinct, ordered start and success events")
    for event in matched:
        if not re.fullmatch(UUID, event["eventDataId"]) or not (
            timestamp(event["eventTimestamp"]) <= timestamp(event["submissionTimestamp"]) <= now
        ):
            raise ValueError("restart activity event is malformed or not yet visible")
    return {"recoveryArmSha256": digest, "activityCorrelationId": correlation, "events": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--correlation-id", type=str.lower)
    mode.add_argument("--verify-only", action="store_true", help="check the arm against an independently supplied VM and job")
    mode.add_argument("--observe-arm", action="store_true", help="emit only the durable arm's safe metadata from the loader")
    mode.add_argument("--dispatch-permit", type=Path, help="perform one actual restart using a reviewed lane permit")
    mode.add_argument("--dispatch-receipt", type=Path, help="collect evidence from the original persisted dispatch response")
    artifact = parser.add_mutually_exclusive_group()
    artifact.add_argument("--arm", type=Path)
    artifact.add_argument("--observer-result", type=Path)
    parser.add_argument("--arm-sha256")
    parser.add_argument("--permit-sha256")
    parser.add_argument("--observer-name")
    parser.add_argument("--until", help="UTC cutoff for the loader observer")
    parser.add_argument("--resource-id")
    parser.add_argument("--job-id")
    args = parser.parse_args()
    extra_inputs = (args.arm, args.arm_sha256, args.observer_result, args.observer_name,
                    args.resource_id, args.job_id, args.until)
    if args.dispatch_permit:
        if not SHA.fullmatch(args.permit_sha256 or "") or any(extra_inputs):
            parser.error("--dispatch-permit requires only the independently approved --permit-sha256")
        try:
            permit = read_dispatch_permit(args.dispatch_permit, args.permit_sha256)
            subscription = target_scope(permit["resourceId"])["subscription"]
            token = subprocess.check_output(
                ["az", "account", "get-access-token", "--subscription", subscription,
                 "--resource", f"https://{ARM_HOST}/", "--query", "accessToken", "--only-show-errors", "-o", "tsv"],
                timeout=8, text=True,
            ).strip()
            if not token or any(char.isspace() for char in token):
                raise ValueError("Azure CLI did not return one ARM access token")
            receipt = dispatch_restart(
                permit, args.permit_sha256, partial(arm_request, token), lambda: datetime.now(timezone.utc)
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError, http.client.HTTPException,
                subprocess.SubprocessError) as err:
            parser.exit(1, f"Could not prove restart dispatch: {err}\n")
        print(json.dumps(receipt, separators=(",", ":")))
        return
    if args.permit_sha256:
        parser.error("--permit-sha256 applies only to --dispatch-permit")
    if args.dispatch_receipt and any(extra_inputs):
        parser.error("--dispatch-receipt does not accept a replacement arm, observer or job")
    if args.verify_only or args.observe_arm or args.observer_result:
        if not args.resource_id or not re.fullmatch(UUID, args.job_id or ""):
            parser.error("this mode requires an independently supplied --resource-id and --job-id")
    elif args.resource_id or args.job_id:
        parser.error("--resource-id and --job-id are not used when collecting from an arm file")
    if args.correlation_id is not None and not re.fullmatch(UUID, args.correlation_id):
        parser.error("--correlation-id must be a UUID")
    if args.observe_arm != bool(args.until):
        parser.error("--until is required only for --observe-arm")
    if not args.dispatch_receipt and args.observe_arm == bool(args.arm or args.observer_result):
        parser.error("use --arm or --observer-result only outside --observe-arm")
    if bool(args.arm) != bool(args.arm_sha256) or bool(args.observer_result) != bool(args.observer_name):
        parser.error("pair --arm with --arm-sha256 or --observer-result with --observer-name")
    try:
        if args.observe_arm:
            proof = observe_arm(args.resource_id, args.job_id, timestamp(args.until))
            print(HANDOFF + json.dumps(proof, separators=(",", ":")))
            return
        now = datetime.now(timezone.utc)
        correlation = args.correlation_id
        if args.dispatch_receipt:
            scope, target, digest, correlation, armed_at, cutoff = read_dispatched_arm(args.dispatch_receipt, now)
        elif args.observer_result:
            proof, scope, armed_at, cutoff = check_observer(
                json.loads(args.observer_result.read_bytes()), args.observer_name, args.resource_id,
                args.job_id, now, args.verify_only,
            )
            target, digest = proof["restartResourceId"], proof["recoveryArmSha256"]
        else:
            arm, scope, armed_at, cutoff = read_arm(args.arm, args.arm_sha256, now)
            target, digest = arm["restartResourceId"], args.arm_sha256
            if args.verify_only:
                proof = verify_dispatch_arm(arm, scope, args.resource_id, args.job_id, armed_at, cutoff, now)
        if args.verify_only:
            print(json.dumps({"armVerified": True, **proof}, separators=(",", ":")))
            return
        sub = scope["subscription"]
        events = json.loads(subprocess.check_output(
            ["az", "monitor", "activity-log", "list", "--subscription", sub,
             "--correlation-id", correlation, "--start-time", armed_at.isoformat(),
             "--end-time", now.isoformat(), "--max-events", str(EVENT_LIMIT),
             "--query", PROJECTION, "--only-show-errors", "-o", "json"],
            timeout=min(20, (cutoff - now).total_seconds()),
        ))
        evidence = bundle_events(events, target, digest, correlation, armed_at, cutoff, datetime.now(timezone.utc))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Could not collect restart evidence: {err}\n")
    if evidence is None:
        parser.exit(2, "Correlated restart start and success are not both queryable yet.\n")
    print(json.dumps(evidence, separators=(",", ":")))


if __name__ == "__main__":
    main()
