#!/usr/bin/env python3
"""Apply the exact reviewed isolated source once, or verify its original frozen boot."""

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
detach = runpy.run_path(str(HERE / "detach-horizondb-p2-neo4j44-source.py"))
enroll, dispatch = detach["enroll"], detach["dispatch"]
Handoff, prep, at, require, pinned, sha = (dispatch[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
source = dispatch["source"]["handoff"]["source"]
validation = enroll["validation"]
preview = prep["preview"]
RESOURCE = prep["guard"]["RESOURCE_API"]
APPROVAL = "agefreighter-horizondb-p2-neo4j44-source-apply-approval-v1"
APPROVAL_WINDOW = timedelta(minutes=5)
DISPATCH_RESERVE = timedelta(minutes=50)
BOOT_RESERVE = timedelta(minutes=35)


class Source:
    def __init__(self, check, state, review_sha, *, request=enroll["arm"], run=subprocess.check_output,
                 guard_readback=dispatch["clean"]["scheduled_retain"]):
        self.check, self.state, self.run, self.request, self.guard_readback = check, state, run, request, guard_readback
        self.inputs = validation["stage_inputs"](state, check.prepared_sha, "source", check.major, review_sha)
        sub, wave, self.lower, prelaunch, self.scopes, _, inputs, _, _ = self.inputs
        review, self.template, self.params = inputs["source"]
        require(sub == check.subscription and wave == prep["WAVE"] and review["enrollmentSha256"] == check.enrollment_sha,
                "source review does not bind this enrolled lane")
        kind, _, name, _ = preview["deployment_args"](review)
        require(kind == "group", "source must be an incremental deployment in the exact lane group")
        self.deployment = f"{check.scope}/providers/Microsoft.Resources/deployments/{name}"
        self.detached_sha = review["handoffSha256"]
        self.detached = source["detached_receipt"](state, check.plan, check.major, self.detached_sha)
        self.body = enroll["deployment_body"](self.template, self.params, subscription=False)
        self.bound = {"major": check.major, "subscriptionId": sub, "waveId": wave, "leaseId": check.lease,
                      "preparedSha256": check.prepared_sha, "enrollmentSha256": check.enrollment_sha, "reviewSha256": review_sha,
                      "detachedSha256": self.detached_sha, "loaderVmId": self.detached["loaderVmId"],
                      "dataDiskUniqueId": self.detached["dataDiskUniqueId"], "deploymentId": self.deployment,
                      "bodySha256": sha(enroll["wire_bytes"](self.body))}
        self.dispatch_by, self.boot_by = prelaunch - DISPATCH_RESERVE, prelaunch - BOOT_RESERVE
        self.claim_path = state / f"source-apply-pg{check.major}-intent.json"
        self.output = state / f"source-handoff-pg{check.major}-booted.json"

    def approval(self, value, *, submit):
        bound = {**self.bound, "format": APPROVAL, "applyOriginalSource": True, "stateDir": str(self.state)}
        require(set(value) == {*bound, "validationSha256", "approvedAtUtc", "expiresAtUtc"} and value["applyOriginalSource"] is True
                and type(value["major"]) is int and all(value[key] == expected for key, expected in bound.items()),
                "separate source approval must bind the exact deployment, lane, detached disk and review")
        approved, expires = (at(value[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(self.lower <= approved <= self.check.now() and approved < expires <= min(approved + APPROVAL_WINDOW, self.dispatch_by)
                and (not submit or self.check.now() < expires), "source approval is expired or outside the original source runway")
        return approved, expires

    def evidence(self, path, digest):
        return validation["approved_policy"](self.inputs, "source", path, digest, self.dispatch_by, self.check.now())

    def original_detached(self):
        check = self.check
        fresh = check.detached(
            json.loads(pinned(self.state / f"source-handoff-pg{check.major}-attached.json", self.detached["previousSha256"])),
            self.detached["previousSha256"])
        original = {key: value for key, value in self.detached.items() if key != "detachIntentSha256"}
        require(fresh == {**original, "observedAtUtc": fresh["observedAtUtc"]},
                "source disk, loader or original lane inventory changed since detached readback")
        require(check.resource(self.deployment, RESOURCE, missing=True) is None,
                "source deployment already exists; preserve the intent and do not replay")

    def submit(self, approval, approval_sha, validation_path):
        check = self.check
        approved, expires = self.approval(approval, submit=True)
        require(not any(os.path.lexists(path) for path in (self.claim_path, self.output)),
                "source placement already attempted; observe the original intent without replay")
        saved = self.evidence(validation_path, approval["validationSha256"])
        cutoff = min(check.cutoff, expires)

        def seconds(maximum):
            remaining = min(maximum, (cutoff - check.now()).total_seconds())
            require(remaining > 0, "source placement cutoff elapsed; do not replay")
            return remaining

        def az(argv, *, timeout):
            return self.run(argv, timeout=seconds(timeout))

        with ThreadPoolExecutor(max_workers=4) as pool:
            quota = pool.submit(enroll["preflight"]["readback"]["capacity"], check.subscription, seconds(30),
                                run=az, requested={"cores": 8, "standardEBDSv5Family": 8})
            policies = {scope: pool.submit(validation["common"]["policy_at"], scope, check.subscription, az) for scope in self.scopes}
            require(all(result.result() == saved[scope] for scope, result in policies.items()),
                    "effective Policy changed after source validation")
            capacity = quota.result()
        self.original_detached()
        grant = self.guard_readback(check, self.state, cutoff)
        checked = at(grant["checkedAtUtc"])
        cutoff = min(cutoff, checked + APPROVAL_WINDOW)
        claimed = check.now()
        require(check.observed_enrollment <= checked <= claimed and approved <= claimed < cutoff,
                "source placement requires a fresh paired scheduled retain")
        nonce = str(uuid.uuid4())
        digest = enroll["save"](self.state, self.claim_path.name, {
            **self.bound, "format": prep["SOURCE_INTENT"], "approvalSha256": approval_sha,
            "validationSha256": approval["validationSha256"], "clientRequestId": nonce, "claimedAtUtc": claimed.isoformat(),
            "submitBeforeUtc": cutoff.isoformat(), "latestScheduledRetain": grant, "regionalQuota": capacity,
        })
        self.original_detached()
        try:
            status, _ = self.request(check.token, "PUT", self.deployment + "?api-version=" + RESOURCE, seconds(8),
                                     body=self.body, request_id=nonce, cutoff=cutoff)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ValueError(f"source deployment unconfirmed; preserve {self.claim_path.name} and observe without replay") from error
        require(status in (200, 201), f"source deployment returned HTTP {status}; preserve the intent and do not replay")
        return {"sourceApplyIntentSha256": digest, "httpStatus": status, "frozenBootVerified": False}

    def observe(self, approval, approval_sha, intent_sha):
        check = self.check
        approved, expires = self.approval(approval, submit=False)
        require(not os.path.lexists(self.output), "preserve the existing original source boot receipt")
        claim = json.loads(pinned(self.claim_path, intent_sha))
        bound = {**self.bound, "format": prep["SOURCE_INTENT"], "approvalSha256": approval_sha,
                 "validationSha256": approval["validationSha256"]}
        claimed, cutoff = (at(claim[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        checked = at(claim["latestScheduledRetain"]["checkedAtUtc"])
        require(set(claim) == {*bound, "clientRequestId", "claimedAtUtc", "submitBeforeUtc", "latestScheduledRetain", "regionalQuota"}
                and all(claim[key] == value for key, value in bound.items())
                and str(uuid.UUID(claim["clientRequestId"])) == claim["clientRequestId"]
                and approved <= claimed < cutoff <= expires and claimed <= check.now() < self.boot_by
                and check.observed_enrollment <= checked <= claimed < checked + APPROVAL_WINDOW,
                "source observation requires the original durable apply intent and remaining boot runway")
        record = check.resource(self.deployment, RESOURCE, missing=True)
        require(record is not None, "original source deployment is not visible; do not replay")
        require(enroll["deployment_completed"](record, self.body, claimed, check.now()),
                "original source deployment is not terminal or does not match the reviewed parameters and intent")
        proof = check.booted(self.detached, self.detached_sha)
        require(check.now() < self.boot_by, "boot readback did not finish in the original source runway")
        digest = enroll["save"](self.state, self.output.name, {
            **proof, "sourceApplyIntentSha256": intent_sha, "sourceDeploymentId": self.deployment,
        })
        return {"sourceApplyIntentSha256": intent_sha, "bootedSha256": digest, "frozenBootVerified": True,
                "sourceParityVerified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    for arg in ("prepared-sha256", "enrollment-sha256", "review-sha256", "approval-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation", type=Path, help="submit once using the separately approved Provider/What-if receipt")
    mode.add_argument("--observe-intent-sha256", help="verify the original frozen boot using only GETs")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "source deployment requires the original private state directory")
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        for name, digest in {**check.plan["validationToolsSha256"], **check.plan["preflightToolsSha256"],
                             prep["SOURCE_APPLY_TOOL"]: check.plan["sourceApplyToolSha256"],
                             prep["DETACH_TOOL"]: check.plan["detachToolSha256"],
                             prep["ENROLL_APPLY_TOOL"]: check.plan["enrollmentApplyToolSha256"],
                             "horizondb-p2-postgresql-network.py": check.plan["networkVerifierSha256"]}.items():
            pinned(HERE / name, digest)
        dispatch["original_tools"](check.plan)
        operator = Source(check, state, args.review_sha256)
        values = (approval, args.approval_sha256)
        result = operator.submit(*values, args.validation) if args.validation else operator.observe(*values, args.observe_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 source deployment: {error}\n")


if __name__ == "__main__":
    main()
