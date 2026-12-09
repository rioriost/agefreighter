#!/usr/bin/env python3
"""Apply the approved empty Neo4j clean enrollment once; reconcile with GETs only."""

import argparse
from contextlib import closing
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
import time
import uuid


HERE = Path(__file__).resolve().parent
preflight = runpy.run_path(str(HERE / "check-horizondb-p2-neo4j44-enrollment.py"))
verify = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-enrollment.py"))
prep, guard, validation, transport = (preflight[key] for key in ("prep", "guard", "validation", "transport"))
require, pinned, sha, at = (preflight[key] for key in ("require", "pinned", "sha", "at"))
save = preflight["readback"]["save"]
utc = validation["utc"]
AUTH = preflight["AUTH_API"]
RESOURCES = guard["RESOURCE_API"]
RUNTIME = "qualification-python310"
INTENT = "enrollment-apply-intent.json"
INTENT_FORMAT = "agefreighter-neo4j44-p2-empty-enrollment-intent-v1"
APPROVAL = "agefreighter-neo4j44-p2-empty-enrollment-approval-v1"


def wire_bytes(body):
    if body is None:
        return b""
    return body if isinstance(body, bytes) else prep["json_bytes"](body)


def arm(token, method, uri, seconds, *, body=None, request_id=None, cutoff=None):
    headers = {"Authorization": "Bearer " + token}
    if method != "GET":
        age_patch = method == "PATCH" and uri.endswith("/pools/writer?api-version=" + guard["HORIZON_API"])
        subnet_delete = method == "DELETE" and body is None and any(uri.endswith(
            "/resourceGroups/rg-agefreighter-horizon-tiny-20261118/providers/Microsoft.Network/"
            f"virtualNetworks/afht-20261118-vnet/subnets/p2-neo4j44-pg{major}?api-version=2024-07-01"
        ) for major in (17, 18))
        require((method in ("PUT", "POST") or age_patch or subnet_delete) and request_id and cutoff,
                "require an original claimed Azure write")
        headers["x-ms-client-request-id"] = request_id
    if isinstance(body, bytes):
        headers["Content-Type"] = "text/plain; charset=utf-8"
    elif body is not None:
        headers["Content-Type"] = "application/json"
    with closing(http.client.HTTPSConnection("management.azure.com", timeout=seconds)) as connection:
        if method != "GET":
            connection.connect()
            require(utc() < cutoff, "approval cutoff passed before the request was sent")
        connection.request(method, uri, headers=headers, body=wire_bytes(body) if body is not None else None)
        with connection.getresponse() as response:
            return response.status, response.read()


def deployment_body(template, params, *, subscription):
    return {**({"location": "japaneast"} if subscription else {}), "properties": {
        "mode": "Incremental", "template": json.loads(template), "parameters": json.loads(params)["parameters"],
    }}


def deployment_completed(record, body, claimed, observed):
    props = record["properties"]
    return (props["mode"] == "Incremental" and props["provisioningState"] == "Succeeded" and not props.get("error")
            and {key: value["value"] for key, value in props["parameters"].items()}
            == {key: value["value"] for key, value in body["properties"]["parameters"].items()}
            and claimed <= at(props["timestamp"]) <= observed)


class ArmWindow:
    def __init__(self, sub, now, read_token, request, sleep):
        self.sub, self.now, self.read_token, self.request, self.sleep = sub, now, read_token, request, sleep

    def connect(self, cutoff):
        self.cutoff = cutoff
        self.token, self.token_expires = self.read_token(self.sub, self.seconds())
        require(self.token_expires > cutoff, "ARM token cannot cover the approved operation window")

    def seconds(self, maximum=8):
        seconds = min(maximum, (self.cutoff - self.now()).total_seconds())
        require(seconds > 0, "operation cutoff passed; preserve any intent and reconcile without replay")
        return seconds

    def get_bytes(self, path, query, *, missing=False):
        status, raw = self.request(self.token, "GET", path + query, self.seconds())
        self.seconds()
        if missing and status == 404:
            return None
        require(status == 200, f"GET returned HTTP {status} for {path}")
        return raw

    def get(self, path, api, *, missing=False):
        raw = self.get_bytes(path, "?api-version=" + api, missing=missing)
        if raw is None:
            return None
        result = json.loads(raw)
        require(result["id"].lower() == path.lower(), "GET returned a different resource")
        return result

    def wait(self, read, terminal):
        while True:
            value = read()
            if terminal(value):
                return
            self.sleep(self.seconds(3))

    def submit_once(self, path, method, api, body, request_id, statuses):
        seconds = self.seconds()
        try:
            status, _ = self.request(self.token, method, path + "?api-version=" + api, seconds,
                                     body=body, request_id=request_id, cutoff=self.cutoff)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ValueError(f"{path}: submission unconfirmed; preserve the intent and use GET-only observation") from error
        require(status in statuses, f"{path}: submission returned HTTP {status}; preserve the intent and do not replay")
        return status


class Enrollment(ArmWindow):
    def __init__(self, state, prepared_sha, now, read_token, request, sleep):
        plan, lanes, _, started, deadline = validation["load"](state, prepared_sha, "enroll", None)
        self.state, self.prepared_sha, self.plan, self.lanes, self.start = state, prepared_sha, plan, lanes, started
        self.deadline = deadline
        _, _, self.lower, _, self.scopes, _, bindings, _, _ = validation["stage_inputs"](state, prepared_sha, "enroll", None, None)
        review, template, params = bindings["enroll"]
        pinned(HERE / prep["ENROLL_APPLY_TOOL"], plan["enrollmentApplyToolSha256"])
        pinned(HERE / Path(verify["__file__"]).name, plan["verifierSha256"])
        self.deployment, self.account, self.runbook, self.source, self.absent = preflight["enrollment_targets"](
            state, plan, review, lanes, started, deadline)
        self.wave = plan["settings"]["waveId"]
        super().__init__(plan["settings"]["subscriptionId"], now, read_token, request, sleep)
        self.operations = {
            self.deployment: ("PUT", RESOURCES, deployment_body(template, params, subscription=True), (200, 201)),
            self.runbook: ("PUT", AUTH, {"location": "japaneast", "tags": {
                "application": "agefreighter", "phase": "p2", "waveId": self.wave, "source": "neo4j44",
            }, "properties": {"runbookType": "Python", "runtimeEnvironment": RUNTIME, "draft": {},
                              "logProgress": False, "logVerbose": False}}, (200, 201)),
            self.runbook + "/draft/content": ("PUT", AUTH, self.source, (202,)),
            self.runbook + "/publish": ("POST", AUTH, None, (202,)),
        }
        for entry in plan["schedules"]:
            self.operations[entry["schedule"]] = ("PUT", AUTH, entry["scheduleBody"], (200, 201))
            self.operations[entry["link"]] = ("PUT", AUTH, entry["linkBody"], (201,))

    def deployment_ready(self, row):
        if row is None:
            return False
        properties = row["properties"]
        state = properties["provisioningState"]
        require(row["location"] == "japaneast" and properties["mode"] == "Incremental" and not properties.get("error")
                and state in ("Accepted", "Running", "Succeeded"), "empty-lane deployment failed or differs from review")
        return state == "Succeeded"

    def published(self, row):
        properties = row["properties"]
        require(row["location"] == "japaneast" and properties["state"] in ("New", "Edit", "Published")
                and properties["runbookType"] == "Python" and properties["runtimeEnvironment"] == RUNTIME
                and all(row["tags"].get(key) == value for key, value in self.operations[self.runbook][2]["tags"].items()),
                "runbook state, runtime, or scope differs from the original review")
        return properties["state"] == "Published"

    def original_account(self):
        account = self.get(self.account, AUTH)
        require(account["location"] == "japaneast" and "SystemAssigned" in account["identity"]["type"].split(", ")
                and account["identity"]["principalId"].lower() == self.plan["automationPrincipal"],
                "retained Automation account or principal differs from review")

    def check_schedule(self, entry):
        schedule = self.get(entry["schedule"], AUTH)["properties"]
        require(schedule["isEnabled"] is True and schedule["frequency"] == "Hour" and schedule["interval"] == 1
                and schedule["timeZone"] in verify["automation"]["UTC_SCHEDULE_ZONES"]
                and at(schedule["startTime"]) == at(entry["startUtc"]) and at(schedule["expiryTime"]) == at(self.plan["expiresUtc"]),
                "schedule differs from the original guard")

    def configured(self):
        self.original_account()
        require(self.deployment_ready(self.get(self.deployment, RESOURCES)), "empty-lane deployment is not terminal")
        roles = verify["empty_groups"](self.lanes, self.account, self.sub, self.plan["automationPrincipal"],
                                        lambda path, query: json.loads(self.get_bytes(path, query)))
        for path in self.plan["sourceSubnets"].values():
            require(self.get(path, preflight["NETWORK_API"], missing=True) is None, "source subnet appeared before live enrollment")
        require(self.published(self.get(self.runbook, AUTH)), "guard has not been published")
        published = self.get_bytes(self.runbook + "/content", "?api-version=" + AUTH)
        require(published in (self.source, self.source.removesuffix(b"\n")), "published guard content differs from original bytes")
        for entry in self.plan["schedules"]:
            self.check_schedule(entry)
            link = self.get(entry["link"], AUTH)["properties"]
            require(link["schedule"]["name"] == entry["schedule"].rsplit("/", 1)[-1]
                    and link["runbook"]["name"] == self.plan["guard"]["runbook"]
                    and not link.get("parameters") and not link.get("runOn"), "schedule link differs from the original guard")
        return {"format": "agefreighter-neo4j44-p2-enrollment-configured-v1", "preparedSha256": self.prepared_sha,
                "deploymentId": self.deployment, "runbookId": self.runbook, "publishedSourceSha256": sha(published),
                "scopedRoleAssignmentIds": roles, "checkedAtUtc": self.now().isoformat(), "scheduledRetainVerified": False}

    def operation_bindings(self):
        return {path: {"method": method, "apiVersion": api, "bodySha256": sha(wire_bytes(body))}
                for path, (method, api, body, _) in self.operations.items()}

    def observe(self, intent_sha):
        intent = json.loads(pinned(self.state / INTENT, intent_sha))
        claimed, cutoff = (at(intent[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        operations = intent["operations"]
        require(intent["format"] == INTENT_FORMAT and intent["preparedSha256"] == self.prepared_sha and intent["waveId"] == self.wave
                and intent["subscriptionId"] == self.sub
                and self.lower <= claimed < cutoff <= self.start - timedelta(minutes=5) and claimed <= self.now()
                and operations.keys() == self.operations.keys()
                and all({key: value for key, value in operations[path].items() if key != "clientRequestId"} == expected
                        and str(uuid.UUID(operations[path]["clientRequestId"])) == operations[path]["clientRequestId"]
                        for path, expected in self.operation_bindings().items()), "only the original enrollment intent may be observed")
        self.connect(min(self.now() + timedelta(minutes=2), self.deadline - prep["CLEAN_RUNWAY"]))
        return {**self.configured(), "intentSha256": intent_sha}

    def apply(self, approval_path, approval_sha, proof_path, validation_path, commitments, run):
        require(not os.path.lexists(self.state / INTENT), "enrollment already attempted; observe the original intent without replay")
        approval = json.loads(pinned(approval_path, approval_sha))
        bound = {"format": APPROVAL, "applyEmptyEnrollment": True, "stateDir": str(self.state), "waveId": self.wave,
                 "subscriptionId": self.sub, "preparedSha256": self.prepared_sha, "deploymentId": self.deployment}
        require(set(approval) == {*bound, "preflightSha256", "validationSha256", "commitmentsSha256", "approvedAtUtc", "expiresAtUtc"}
                and approval["applyEmptyEnrollment"] is True and all(approval[key] == value for key, value in bound.items()),
                "require separate approval for the original empty enrollment")
        approved, expires = (at(approval[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        proof = json.loads(pinned(proof_path, approval["preflightSha256"]))
        checked = at(proof["checkedAtUtc"])
        require(self.lower <= checked <= approved <= self.now() < min(expires, self.start - timedelta(minutes=10))
                and approved < expires <= min(approved + timedelta(minutes=10), self.start - timedelta(minutes=5))
                and timedelta(0) <= self.now() - checked <= timedelta(minutes=5), "original enrollment approval or preflight expired")
        expected = {"format": preflight["PREFLIGHT"], "deploymentAuthorized": False, "waveId": self.wave,
                    "subscriptionId": self.sub, "preparedSha256": self.prepared_sha, "deploymentId": self.deployment,
                    "automationAccount": self.account, "automationPrincipal": self.plan["automationPrincipal"],
                    "guardSourceSha256": sha(self.source), "absentResourceIds": list(self.absent),
                    **{key: approval[key] for key in ("validationSha256", "commitmentsSha256")}}
        require(proof["deploymentAuthorized"] is False and all(proof[key] == value for key, value in expected.items()),
                "preflight does not bind this empty enrollment and original approval")
        pinned(proof_path.parent / "posted-cost-response.json", proof["costResponseSha256"])
        self.connect(expires)

        def preflight_get(token, method, uri, timeout):
            require(method == "GET", "enrollment preflight may only point-read ARM")
            status, raw = self.request(token, method, uri, timeout)
            require(status in (200, 404), f"preflight returned HTTP {status}")
            return json.loads(raw) if status == 200 else None

        def bounded(argv, *, timeout):
            return run(argv, timeout=self.seconds(timeout))

        fresh = self.state / f"enrollment-recheck-{uuid.uuid4().hex}"
        fresh_sha = preflight["preflight"](self.state, self.prepared_sha, validation_path, approval["validationSha256"],
                                           commitments, approval["commitmentsSha256"], fresh, now=self.now, run=bounded,
                                           request=preflight_get, read_token=lambda *_: (self.token, self.token_expires))
        validated = json.loads(pinned(validation_path, approval["validationSha256"]))
        policy = json.loads(pinned(validation_path.parent / "policy-readback.json", validated["evidenceSha256"]["policy-readback.json"]))
        common = validation["common"]
        require(policy["scopes"] == {scope: common["policy_at"](scope, self.sub, bounded) for scope in self.scopes},
                "effective Azure Policy changed after enrollment validation")
        self.original_account()
        for path, api in self.absent.items():
            require(self.get(path, api, missing=True) is None, f"enrollment target appeared after preflight: {path}")
        self.seconds()
        operations = {path: {**binding, "clientRequestId": str(uuid.uuid4())} for path, binding in self.operation_bindings().items()}
        intent_sha = save(self.state, INTENT, {
            "format": INTENT_FORMAT,
            **{key: approval[key] for key in ("preparedSha256", "subscriptionId", "waveId", "validationSha256", "preflightSha256", "commitmentsSha256")},
            "approvalSha256": approval_sha, "freshPreflight": fresh.name, "freshPreflightSha256": fresh_sha,
            "claimedAtUtc": self.now().isoformat(), "submitBeforeUtc": expires.isoformat(), "operations": operations,
        })

        def send(path):
            method, api, body, statuses = self.operations[path]
            if path in self.absent:
                require(self.get(path, api, missing=True) is None, f"enrollment target appeared after intent: {path}; do not overwrite")
            self.submit_once(path, method, api, body, operations[path]["clientRequestId"], statuses)

        for _, scope in self.lanes:
            require(self.get(scope, RESOURCES, missing=True) is None, "lane group appeared after intent; do not overwrite")
        send(self.deployment)
        self.wait(lambda: self.get(self.deployment, RESOURCES, missing=True), self.deployment_ready)
        verify["empty_groups"](self.lanes, self.account, self.sub, self.plan["automationPrincipal"],
                               lambda path, query: json.loads(self.get_bytes(path, query)))
        send(self.runbook)
        require(not self.published(self.get(self.runbook, AUTH)), "new guard was already published; do not overwrite")
        send(self.runbook + "/draft/content")
        self.wait(lambda: self.get_bytes(self.runbook + "/draft/content", "?api-version=" + AUTH, missing=True),
                  lambda raw: raw in (self.source, self.source.removesuffix(b"\n")))
        require(not self.published(self.get(self.runbook, AUTH)), "guard was published outside the original intent")
        send(self.runbook + "/publish")
        self.wait(lambda: self.get(self.runbook, AUTH), self.published)
        require(self.get_bytes(self.runbook + "/content", "?api-version=" + AUTH) in (self.source, self.source.removesuffix(b"\n")),
                "published guard bytes differ; no schedule was linked")
        for entry in self.plan["schedules"]:
            send(entry["schedule"])
            self.check_schedule(entry)
            send(entry["link"])
        return {**self.configured(), "intentSha256": intent_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--prepared-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approval", type=Path, help="perform the separately approved empty enrollment")
    mode.add_argument("--observe-intent-sha256", help="reconcile the original enrollment using only GETs")
    parser.add_argument("--approval-sha256")
    for name in ("preflight", "validation", "commitments"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    files = (args.approval_sha256, args.preflight, args.validation, args.commitments)
    if (args.approval and not all(files)) or (args.observe_intent_sha256 and any(files)):
        parser.error("--approval requires --approval-sha256, --preflight, --validation and --commitments, for submit only")
    os.umask(0o077)
    try:
        enrollment = Enrollment(args.state, args.prepared_sha256, utc, transport["read_arm_token"], arm, time.sleep)
        if args.approval:
            result = enrollment.apply(args.approval, args.approval_sha256, args.preflight, args.validation,
                                      args.commitments, subprocess.check_output)
        else:
            result = enrollment.observe(args.observe_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, ArithmeticError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 empty enrollment: {error}\n")


if __name__ == "__main__":
    main()
