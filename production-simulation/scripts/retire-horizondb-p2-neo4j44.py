#!/usr/bin/env python3
"""After snapshot-first guard retirement, remove only the separately approved empty source subnets."""

import argparse
from datetime import timedelta
import http.client
import json
import os
from pathlib import Path
import runpy
import subprocess
import uuid


HERE = Path(__file__).resolve().parent
retire = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-retirement.py"))
enroll = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-enrollment.py"))
prep, network, at, require, pinned = (retire[key] for key in ("prep", "network", "at", "require", "pinned"))
NETWORK = network["NETWORK"]
APPROVAL = "agefreighter-horizondb-p2-neo4j44-retirement-approval-v1"
INTENT = "agefreighter-horizondb-p2-neo4j44-subnet-delete-intent-v1"
VERIFIED = "agefreighter-horizondb-p2-neo4j44-retirement-verified-v1"


class Cleanup:
    def __init__(self, state, evidence, approval, approval_sha, frozen_sha, *, request=enroll["arm"]):
        self.state, self.evidence, self.now = state, evidence, evidence.now
        self.approval_sha, self.frozen_sha, self.request = approval_sha, frozen_sha, request
        self.bound = {"preparedSha256": evidence.prepared_sha, "enrollmentSha256": evidence.enrollment_sha,
                      "subscriptionId": evidence.subscription, "waveId": prep["WAVE"], "frozenSha256": frozen_sha}
        expected = {**self.bound, "format": APPROVAL, "stateDir": str(state), "removeExactEmptySourceSubnets": True,
                    "subnetIds": list(evidence.subnets.values())}
        require(set(approval) == {*expected, "approvedAtUtc", "expiresAtUtc"} and approval["removeExactEmptySourceSubnets"] is True
                and all(approval[key] == value for key, value in expected.items()),
                "retirement approval must bind the original freeze and exactly two source subnet IDs")
        self.approved, self.expires = (at(approval[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(evidence.started <= self.approved <= self.now() and self.approved < self.expires <= evidence.expiry
                and evidence.deadline < self.expires and evidence.deadline <= self.now() < evidence.expiry,
                "subnet cleanup is outside the original deadline and guard-expiry window")
        self.output = state / "retirement-independently-verified.json"

    def window(self, boundary):
        w = enroll["ArmWindow"](self.evidence.subscription, self.now, self.evidence.read_token, self.request, None)
        w.connect(min(self.now() + timedelta(minutes=2), boundary))

        def get(path, api=NETWORK, *, missing=False):
            return w.get(path, api, missing=missing)

        return w, get

    def claim_path(self, major):
        return self.state / f"retirement-subnet-pg{major}-intent.json"

    def binding(self, major):
        return {**self.bound, "format": INTENT, "approvalSha256": self.approval_sha, "major": major,
                "subnetId": self.evidence.subnets[major], "method": "DELETE", "apiVersion": NETWORK}

    def intent(self, major, digest):
        binding = self.binding(major)
        value = json.loads(pinned(self.claim_path(major), digest))
        claimed, cutoff = (at(value[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        require(set(value) == {*binding, "claimedAtUtc", "submitBeforeUtc", "subnetEtag", "clientRequestId", "previousIntentSha256"}
                and all(value[key] == expected for key, expected in binding.items())
                and max(self.approved, self.evidence.deadline) <= claimed < cutoff <= self.expires
                and claimed <= self.now() and str(uuid.UUID(value["clientRequestId"])) == value["clientRequestId"]
                and isinstance(value["subnetEtag"], str) and value["subnetEtag"],
                "subnet deletion evidence differs from the original durable intent")
        return value

    def remove(self, major, previous_sha):
        require(major in (17, 18) and (major == 18) == (previous_sha is not None), "require PG17 before deleting PG18")
        path = self.claim_path(major)
        require(not os.path.lexists(path) and not os.path.lexists(self.output),
                "subnet deletion already attempted; observe without replay")
        if major == 18:
            require(self.intent(17, previous_sha)["previousIntentSha256"] is None, "PG17 intent must be the first submission")
        w, get = self.window(self.expires)
        proof = self.evidence.observe(self.state, self.frozen_sha, get=get)
        expected_absent = [] if major == 17 else [self.evidence.subnets[17]]
        require(proof["sourceSubnetsAbsent"] == expected_absent, "verify prior subnet removal; do not adopt an unclaimed deletion")
        binding = self.binding(major)
        target = binding["subnetId"]
        etag = proof["emptySourceSubnets"][target]
        require(isinstance(etag, str) and etag, "empty subnet readback lacks its ETag")
        w.seconds()
        nonce = str(uuid.uuid4())
        digest = enroll["save"](self.state, path.name, {
            **binding, "subnetEtag": etag, "previousIntentSha256": previous_sha, "clientRequestId": nonce,
            "claimedAtUtc": self.now().isoformat(), "submitBeforeUtc": w.cutoff.isoformat(),
        })
        fresh = network["check_subnet"](get, self.evidence.vnet, major, empty=True, source="neo4j44")
        require(fresh["etag"] == etag, "approved empty subnet changed after intent; do not replay")
        status = w.submit_once(target, "DELETE", NETWORK, None, nonce, (200, 202, 204))
        return {"subnetDeleteIntentSha256": digest, "httpStatus": status, "retirementVerified": False}

    def observe(self, pg17_sha, pg18_sha):
        require(not os.path.lexists(self.output), "preserve the existing independent retirement receipt")
        first, last = self.intent(17, pg17_sha), self.intent(18, pg18_sha)
        require(first["previousIntentSha256"] is None and last["previousIntentSha256"] == pg17_sha
                and at(first["claimedAtUtc"]) <= at(last["claimedAtUtc"]), "require both original ordered deletion intents")
        w, get = self.window(self.evidence.expiry)
        result = self.evidence.observe(self.state, self.frozen_sha, get=get)
        require(result["sourceSubnetsAbsent"] == list(self.evidence.subnets.values()) and not result["emptySourceSubnets"],
                "one or both exact source subnet deletions have not reached 404")
        w.seconds()
        digest = enroll["save"](self.state, self.output.name, {
            **result, **self.bound, "format": VERIFIED, "approvalSha256": self.approval_sha,
            "subnetDeleteIntentsSha256": {"17": pg17_sha, "18": pg18_sha}, "retirementVerified": True,
        })
        return {"retirementVerifiedSha256": digest, "retirementVerified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    for arg in ("prepared-sha256", "enrollment-sha256", "frozen-sha256", "approval-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--pg17-intent-sha256")
    parser.add_argument("--pg18-intent-sha256")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--remove-subnet", type=int, choices=(17, 18))
    mode.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    if bool(args.pg17_intent_sha256) != (args.observe or args.remove_subnet == 18) or bool(args.pg18_intent_sha256) != args.observe:
        parser.error("provide the exact prior PG17 intent for PG18, and both intents for final observation")
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "retirement requires original private state")
        proof = retire["Retirement"](state, args.prepared_sha256, args.enrollment_sha256)
        for name, digest in ((prep["RETIRE_TOOL"], proof.plan["retirementToolSha256"]),
                             (prep["ENROLL_APPLY_TOOL"], proof.plan["enrollmentApplyToolSha256"])):
            pinned(HERE / name, digest)
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        cleanup = Cleanup(state, proof, approval, args.approval_sha256, args.frozen_sha256)
        result = cleanup.observe(args.pg17_intent_sha256, args.pg18_intent_sha256) if args.observe else cleanup.remove(
            args.remove_subnet, args.pg17_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 snapshot-first retirement: {error}\n")


if __name__ == "__main__":
    main()
