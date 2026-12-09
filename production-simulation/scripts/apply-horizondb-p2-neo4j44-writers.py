#!/usr/bin/env python3
"""Apply the approved private Neo4j writers or one writer endpoint; verify without replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
import uuid


HERE = Path(__file__).resolve().parent
source = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-source.py"))
enroll, dispatch, validation, Handoff, prep, at, require, pinned, sha, RESOURCE, APPROVAL_WINDOW = (
    source[key] for key in ("enroll", "dispatch", "validation", "Handoff", "prep", "at", "require", "pinned", "sha",
                            "RESOURCE", "APPROVAL_WINDOW")
)
writer = dispatch["clean"]["writer"]
APPROVAL = "agefreighter-horizondb-p2-neo4j44-writers-apply-approval-v1"
LINK_APPROVAL = "agefreighter-horizondb-p2-neo4j44-writer-link-apply-approval-v1"


class Writers:
    def __init__(self, check, state, review_sha, *, major=None, request=enroll["arm"], run=subprocess.check_output,
                 guard_readback=dispatch["clean"]["scheduled_retain"]):
        require(check.major == (17 if major is None else major), "writer stage is not anchored to the original loader")
        self.check, self.state, self.run, self.request, self.guard_readback = check, state, run, request, guard_readback
        self.major = major
        self.stage = "writers" if major is None else "writer-link"
        self.inputs = validation["stage_inputs"](state, check.prepared_sha, self.stage, major, review_sha)
        sub, wave, self.lower, prelaunch, self.scopes, _, inputs, _, _ = self.inputs
        self.review, template, params = inputs[self.stage]
        require(sub == check.subscription and wave == prep["WAVE"] and self.review["enrollmentSha256"] == check.enrollment_sha,
                "writer review is for a different enrollment")
        kind, _, name, _ = prep["preview"]["deployment_args"](self.review)
        paired = major is None
        require(kind == ("sub" if paired else "group"), "writer deployment escapes the original scope")
        scope = f"/subscriptions/{sub}" if paired else check.scope
        self.deployment = f"{scope}/providers/Microsoft.Resources/deployments/{name}"
        self.body = enroll["deployment_body"](template, params, subscription=paired)
        self.bound = {"subscriptionId": sub, "waveId": wave, "preparedSha256": check.prepared_sha,
                      "enrollmentSha256": check.enrollment_sha, "reviewSha256": review_sha,
                      "deploymentId": self.deployment,
                      "bodySha256": sha(enroll["wire_bytes"](self.body))}
        if paired:
            _, self.lanes = prep["guard"]["validate_p2_wave"](check.plan["settings"])
            self.bound["workersVerifiedSha256"] = self.review["workersVerifiedSha256"]
            self.intent_format, self.receipt_format = prep["WRITERS_INTENT"], prep["WRITERS_VERIFIED"]
            self.approval_format, self.authorize = APPROVAL, "applyPrivateWriters"
            self.intent_key, self.verified_key = "writersApplyIntentSha256", "writersVerified"
            stem, verified, lead, ready = "writers", "writers-live", 90, 65
        else:
            writers_sha = self.review["writersVerifiedSha256"]
            writers = prep["writer_receipt"](state, writers_sha, check.prepared_sha, check.enrollment_sha,
                                             check.observed_enrollment, self.lower)
            self.original = writers["lanes"][major - 17]
            self.bound.update(major=major, leaseId=check.lease, writersVerifiedSha256=writers_sha,
                              loaderVmId=self.original["loaderVmId"], writerId=self.original["writerId"])
            self.intent_format, self.receipt_format = prep["LINK_INTENT"], prep["LINK_VERIFIED"]
            self.approval_format, self.authorize = LINK_APPROVAL, "applyPrivateWriterLink"
            self.intent_key, self.verified_key = "writerLinkApplyIntentSha256", "writerLinkVerified"
            stem = verified = f"writer-link-pg{major}"
            lead, ready = 55, 45
        self.dispatch_by, self.ready_by = prelaunch - timedelta(minutes=lead), prelaunch - timedelta(minutes=ready)
        self.claim_path = state / f"{stem}-apply-intent.json"
        self.output = state / f"{verified}-verified.json"

    def read(self, path, api, *, missing=False):
        check = self.check
        if path.endswith(("/resources", "/pools", "/firewallRules", "/microsoftEntraAdministrators", "/endpoints")):
            row = check.request(check.token, "GET", path + "?api-version=" + api, check.seconds())
            check.seconds()
            require(not missing and row is not None, "missing original writer collection: " + path)
            return row
        return check.resource(path, api, missing=missing)

    def approval(self, value, *, submit):
        bound = {**self.bound, "format": self.approval_format, self.authorize: True, "stateDir": str(self.state)}
        require(set(value) == {*bound, "validationSha256", "approvedAtUtc", "expiresAtUtc"} and value[self.authorize] is True
                and all(value[key] == expected for key, expected in bound.items()),
                "require separate approval for the original private writer stage and review")
        approved, expires = (at(value[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(self.lower <= approved <= self.check.now() and approved < expires <= min(approved + APPROVAL_WINDOW, self.dispatch_by)
                and (not submit or self.check.now() < expires), "writer approval is expired or outside the original provisioning runway")
        return approved, expires

    def before_placement(self):
        require(self.read(self.deployment, RESOURCE, missing=True) is None,
                "writer deployment already exists; preserve any intent and do not replay")
        if self.major is not None:
            check = self.check
            ignored = writer["writer_link"](check.retained, check.lane, check.scope, self.read, preparing=True)
            require(ignored == self.review["ignoredResourceIds"]
                    and writer["initial_writer"](check.lane, check.scope, self.read) == self.original,
                    "original writer, loader or lane inventory changed since endpoint review")
            return
        current = writer["paired_writers"](self.state, self.check.plan, self.lanes, self.read, self.check.now)
        expected = {key: value for key, value in self.review.items() if key not in (
            "latestScheduledRetain", "preparedSha256", "enrollmentSha256", "observedAtUtc", "workersVerifiedSha256",
        )}
        require({**current, "loaderIdentities": list(current["loaderIdentities"])} == expected,
                "original worker identities or lane inventories changed since writer review")

    def submit(self, approval, approval_sha, validation_path):
        check = self.check
        approved, expires = self.approval(approval, submit=True)
        require(not any(os.path.lexists(path) for path in (self.claim_path, self.output)),
                "writer deployment already attempted; observe the original intent without replay")
        saved = validation["approved_policy"](self.inputs, self.stage, validation_path, approval["validationSha256"],
                                              self.dispatch_by, check.now())
        cutoff = min(check.cutoff, expires)

        def seconds(maximum):
            remaining = min(maximum, (cutoff - check.now()).total_seconds())
            require(remaining > 0, "writer deployment cutoff elapsed; do not replay")
            return remaining

        def az(argv, *, timeout):
            return self.run(argv, timeout=seconds(timeout))

        with ThreadPoolExecutor(max_workers=2) as pool:
            checks = {scope: pool.submit(validation["common"]["policy_at"], scope, check.subscription, az) for scope in self.scopes}
            require(all(result.result() == saved[scope] for scope, result in checks.items()),
                    "effective Policy changed after writer validation")
        self.before_placement()
        grant = self.guard_readback(check, self.state, cutoff)
        checked = at(grant["checkedAtUtc"])
        cutoff = min(cutoff, checked + APPROVAL_WINDOW)
        claimed = check.now()
        require(check.observed_enrollment <= checked <= claimed and approved <= claimed < cutoff,
                "private writer deployment requires a fresh paired scheduled retain")
        nonce = str(uuid.uuid4())
        digest = enroll["save"](self.state, self.claim_path.name, {
            **self.bound, "format": self.intent_format, "approvalSha256": approval_sha, "validationSha256": approval["validationSha256"],
            "clientRequestId": nonce, "claimedAtUtc": claimed.isoformat(), "submitBeforeUtc": cutoff.isoformat(),
            "latestScheduledRetain": grant,
        })
        self.before_placement()
        try:
            status, _ = self.request(check.token, "PUT", self.deployment + "?api-version=" + RESOURCE, seconds(8),
                                     body=self.body, request_id=nonce, cutoff=cutoff)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ValueError(f"writer deployment unconfirmed; preserve {self.claim_path.name} and observe without replay") from error
        require(status in (200, 201), f"writer deployment returned HTTP {status}; preserve the intent and do not replay")
        return {self.intent_key: digest, "httpStatus": status, self.verified_key: False, "sqlReady": False}

    def observe(self, approval, approval_sha, intent_sha):
        check = self.check
        approved, expires = self.approval(approval, submit=False)
        require(not os.path.lexists(self.output), "preserve the existing original writer stage receipt")
        claim = json.loads(pinned(self.claim_path, intent_sha))
        bound = {**self.bound, "format": self.intent_format, "approvalSha256": approval_sha,
                 "validationSha256": approval["validationSha256"]}
        claimed, cutoff = (at(claim[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        checked = at(claim["latestScheduledRetain"]["checkedAtUtc"])
        require(set(claim) == {*bound, "clientRequestId", "claimedAtUtc", "submitBeforeUtc", "latestScheduledRetain"}
                and all(claim[key] == value for key, value in bound.items())
                and str(uuid.UUID(claim["clientRequestId"])) == claim["clientRequestId"]
                and approved <= claimed < cutoff <= expires and claimed <= check.now() < self.ready_by
                and check.observed_enrollment <= checked <= claimed < checked + APPROVAL_WINDOW,
                "writer observation requires the exact original durable deployment intent")
        record = self.read(self.deployment, RESOURCE, missing=True)
        require(record is not None, "original writer deployment is not visible; do not replay")
        require((self.major is not None or record["location"] == "japaneast")
                and enroll["deployment_completed"](record, self.body, claimed, check.now()),
                "writer deployment is not terminal or does not match the reviewed parameters and intent")
        if self.major is None:
            with ThreadPoolExecutor(max_workers=2) as pool:
                original = list(pool.map(lambda lane: writer["initial_writer"](*lane, self.read), self.lanes))
            require(all(all(actual[key] == value for key, value in identity.items())
                        for actual, identity in zip(original, self.review["loaderIdentities"], strict=True)),
                    "writer identity changed since the original paired worker verification")
            proof = {"lanes": original}
        else:
            proof = writer["writer_link"](check.retained, check.lane, check.scope, self.read)
            require(writer["initial_writer"](check.lane, check.scope, self.read, endpoint_absent=False) == self.original
                    and proof["writerHost"] == self.original["writerHost"],
                    "original writer or loader changed during private endpoint placement")
        require(check.now() < self.ready_by, "writer stage missed the original setup runway")
        digest = enroll["save"](self.state, self.output.name, {
            **self.bound, **proof, "format": self.receipt_format, self.intent_key: intent_sha, self.verified_key: True,
            "observedAtUtc": check.now().isoformat(), "sqlReady": False,
        })
        return {self.intent_key: intent_sha, self.verified_key + "Sha256": digest, self.verified_key: True, "sqlReady": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), help="place this lane's endpoint instead of the paired writers")
    for arg in ("prepared-sha256", "enrollment-sha256", "review-sha256", "approval-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation", type=Path, help="submit once using the separately approved Provider/What-if receipt")
    mode.add_argument("--observe-intent-sha256", help="verify the original private pair using only GETs")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "writer deployment requires the original private state directory")
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major or 17)
        for name, digest in {**check.plan["validationToolsSha256"],
                             prep["ENROLL_APPLY_TOOL"]: check.plan["enrollmentApplyToolSha256"],
                             prep["WRITERS_APPLY_TOOL"]: check.plan["writersApplyToolSha256"]}.items():
            pinned(HERE / name, digest)
        dispatch["original_tools"](check.plan)
        operator = Writers(check, state, args.review_sha256, major=args.major)
        values = (approval, args.approval_sha256)
        result = operator.submit(*values, args.validation) if args.validation else operator.observe(*values, args.observe_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 private writer placement: {error}\n")


if __name__ == "__main__":
    main()
