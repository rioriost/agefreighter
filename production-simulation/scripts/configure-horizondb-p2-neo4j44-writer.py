#!/usr/bin/env python3
"""Associate AGE or the sole loader administrator once on one verified private writer."""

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
dispatch = runpy.run_path(str(HERE / "dispatch-horizondb-p2-neo4j44-command.py"))
enroll = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-enrollment.py"))
Handoff, prep, at, require, pinned = (dispatch[key] for key in ("Handoff", "prep", "at", "require", "pinned"))
writer = dispatch["clean"]["writer"]
save, APPROVAL_WINDOW = enroll["save"], dispatch["APPROVAL_WINDOW"]
HORIZON = prep["guard"]["HORIZON_API"]
APPROVAL = "agefreighter-horizondb-p2-neo4j44-writer-setup-approval-v1"


class Configure:
    def __init__(self, check, state, step, link_sha, previous_sha, *, request=enroll["arm"],
                 guard_readback=dispatch["clean"]["scheduled_retain"]):
        require(step in ("age", "admin"), "invalid private writer setup step")
        self.check, self.state, self.step, self.request, self.guard_readback = check, state, step, request, guard_readback
        self.link, self.original = prep["writer_link_receipt"](state, check, link_sha, check.now())
        self.lower = at(self.link["observedAtUtc"])
        if step == "admin":
            earlier, _, _ = prep["writer_setup_receipt"](state, check, "age", previous_sha, check.now())
            require(earlier["writerLinkVerifiedSha256"] == link_sha, "admin requires verified AGE on the same endpoint")
            self.lower = at(earlier["observedAtUtc"])
        self.bound, self.body = prep["writer_setup_binding"](check, link_sha, self.original, step, previous_sha)
        self.target, self.method = self.bound["resourceId"], self.bound["method"]
        prelaunch = check.deadline - prep["CLEAN_RUNWAY"]
        lead, ready = (40, 25) if step == "age" else (20, 10)
        self.dispatch_by, self.ready_by = prelaunch - timedelta(minutes=lead), prelaunch - timedelta(minutes=ready)
        stem = f"writer-{step}-pg{check.major}"
        self.claim_path, self.output = (state / f"{stem}-{suffix}.json" for suffix in ("intent", "verified"))

    def approval(self, value, *, submit):
        bound = {**self.bound, "format": APPROVAL, "configureOnce": True, "stateDir": str(self.state)}
        require(set(value) == {*bound, "approvedAtUtc", "expiresAtUtc"} and value["configureOnce"] is True
                and all(value[key] == expected for key, expected in bound.items()),
                "separate setup approval must bind the original lane, operation, endpoint and request body")
        approved, expires = (at(value[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(self.lower <= approved <= self.check.now() and approved < expires <= min(approved + APPROVAL_WINDOW, self.dispatch_by)
                and (not submit or self.check.now() < expires), "writer setup approval is expired or outside its runway")
        return approved, expires

    def verified_state(self, phase, *, cutoff=None):
        check = self.check
        read = writer["handoff_reader"](check, cutoff=cutoff)
        actual = writer["writer_link"](check.retained, check.lane, check.scope, read)
        require(all(self.link[key] == value for key, value in actual.items())
                and writer["writer_state"](check.lane, check.scope, read, phase) == self.original,
                "original private writer, endpoint or loader changed during setup")
        if self.step == "admin":
            admin = read(self.target, HORIZON, missing=True)
            if phase == "admin":
                expected = {**self.body["properties"], "objectId": self.original["identityPrincipalId"], "provisioningState": "Succeeded"}
                require(admin is not None and admin["id"].lower() == self.target.lower()
                        and all(admin["properties"].get(key) == value for key, value in expected.items()),
                        "loader administrator point read differs from the original setup")
            else:
                require(admin is None, "refusing to overwrite an existing writer administrator")

    def submit(self, approval, approval_sha):
        check = self.check
        approved, expires = self.approval(approval, submit=True)
        require(not any(os.path.lexists(path) for path in (self.claim_path, self.output)),
                "writer setup already attempted; observe the original intent without replay")
        before = "default" if self.step == "age" else "age"
        cutoff = min(check.cutoff, expires)
        self.verified_state(before, cutoff=cutoff)
        retain = self.guard_readback(check, self.state, cutoff)
        checked = at(retain["checkedAtUtc"])
        cutoff = min(cutoff, checked + APPROVAL_WINDOW)
        claimed = check.now()
        require(check.observed_enrollment <= checked <= claimed and approved <= claimed < cutoff,
                "writer setup requires a fresh paired scheduled retain")
        nonce = str(uuid.uuid4())
        digest = save(self.state, self.claim_path.name, {
            **self.bound, "format": prep["SETUP_INTENT"], "approvalSha256": approval_sha, "clientRequestId": nonce,
            "claimedAtUtc": claimed.isoformat(), "submitBeforeUtc": cutoff.isoformat(), "latestScheduledRetain": retain,
        })
        self.verified_state(before, cutoff=cutoff)
        seconds = min(8, (cutoff - check.now()).total_seconds())
        require(seconds > 0, "writer setup cutoff expired after claiming the operation; do not replay")
        try:
            status, _ = self.request(check.token, self.method, self.target + "?api-version=" + HORIZON, seconds,
                                     body=self.body, request_id=nonce, cutoff=cutoff)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ValueError(f"{self.step} setup unconfirmed; preserve {self.claim_path.name} and observe without replay") from error
        require(status in (200, 201, 202, 204), f"{self.step} setup returned HTTP {status}; preserve the intent and do not replay")
        return {"intentSha256": digest, "httpStatus": status, "verified": False, "sqlReady": False}

    def observe(self, approval, approval_sha, intent_sha):
        check = self.check
        approved, expires = self.approval(approval, submit=False)
        require(not os.path.lexists(self.output), "preserve the existing writer setup receipt")
        claim = json.loads(pinned(self.claim_path, intent_sha))
        bound = {**self.bound, "format": prep["SETUP_INTENT"], "approvalSha256": approval_sha}
        claimed, cutoff = (at(claim[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        checked = at(claim["latestScheduledRetain"]["checkedAtUtc"])
        require(set(claim) == {*bound, "clientRequestId", "claimedAtUtc", "submitBeforeUtc", "latestScheduledRetain"}
                and all(claim[key] == value for key, value in bound.items())
                and str(uuid.UUID(claim["clientRequestId"])) == claim["clientRequestId"]
                and approved <= claimed < cutoff <= expires and claimed <= check.now() < self.ready_by
                and check.observed_enrollment <= checked <= claimed < checked + APPROVAL_WINDOW,
                "writer setup observation requires the original durable intent and remaining runway")
        self.verified_state(self.step, cutoff=self.ready_by)
        require(check.now() < self.ready_by, "writer setup readback exceeded its original runway")
        digest = save(self.state, self.output.name, {
            **self.bound, "format": prep["SETUP_VERIFIED"], "intentSha256": intent_sha, "verified": True, "sqlReady": False,
            "observedAtUtc": check.now().isoformat(),
        })
        return {"intentSha256": intent_sha, "verifiedSha256": digest, "verified": True, "sqlReady": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    parser.add_argument("--step", choices=("age", "admin"), required=True)
    for arg in ("prepared-sha256", "enrollment-sha256", "writer-link-verified-sha256", "approval-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--age-verified-sha256")
    parser.add_argument("--approval", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--observe-intent-sha256", help="verify the original setup using only GETs")
    args = parser.parse_args()
    if (args.step == "admin") != (args.age_verified_sha256 is not None):
        parser.error("--age-verified-sha256 is required only for the admin step")
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "writer setup requires the original private state directory")
        approval = json.loads(pinned(args.approval, args.approval_sha256))
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        for name, digest in ((prep["WRITER_SETUP_TOOL"], check.plan["writerSetupToolSha256"]),
                             (prep["ENROLL_APPLY_TOOL"], check.plan["enrollmentApplyToolSha256"])):
            pinned(HERE / name, digest)
        dispatch["original_tools"](check.plan)
        operator = Configure(check, state, args.step, args.writer_link_verified_sha256, args.age_verified_sha256)
        values = (approval, args.approval_sha256)
        result = operator.submit(*values) if args.submit else operator.observe(*values, args.observe_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 private writer setup: {error}\n")


if __name__ == "__main__":
    main()
