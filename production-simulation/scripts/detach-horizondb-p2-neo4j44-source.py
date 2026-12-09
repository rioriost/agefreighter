#!/usr/bin/env python3
"""Detach only the verified original Neo4j store disk, or reconcile it without replay."""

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
Handoff, prep, at, require, pinned, sha = (dispatch[key] for key in ("Handoff", "prep", "at", "require", "pinned", "sha"))
APPROVAL = "agefreighter-horizondb-p2-neo4j44-detach-approval-v1"
MAX_APPROVAL = timedelta(minutes=5)


class Detach:
    def __init__(self, check, state, attached_sha, *, request=enroll["arm"], guard_readback=dispatch["clean"]["scheduled_retain"]):
        self.check, self.state, self.request, self.guard_readback = check, state, request, guard_readback
        self.attached_sha = attached_sha
        self.prefix = f"source-handoff-pg{check.major}"
        self.claim_path = state / f"source-detach-pg{check.major}-intent.json"
        self.output = state / f"{self.prefix}-detached.json"
        self.attached = json.loads(pinned(state / f"{self.prefix}-attached.json", attached_sha))
        require(self.attached["format"] == dispatch["source"]["handoff"]["FORMAT"] and self.attached["phase"] == "attached"
                and (self.attached["major"], self.attached["leaseId"], self.attached["loaderId"], self.attached["dataDiskId"])
                == (check.major, check.lease, check.loader, check.disk)
                and (self.attached["preparedSha256"], self.attached["enrollmentSha256"]) == (check.prepared_sha, check.enrollment_sha)
                and check.observed_enrollment <= at(self.attached["observedAtUtc"]) <= check.now(),
                "require the exact verified original loader and attached source disk")
        self.bound = prep["detach_binding"](self.attached, attached_sha)
        self.last = check.deadline - prep["DETACH_RUNWAY"]

    def approval(self, value, *, submit):
        check = self.check
        bound = {**self.bound, "format": APPROVAL, "detachOriginalSourceDisk": True, "stateDir": str(self.state),
                 "subscriptionId": check.subscription, "waveId": prep["WAVE"]}
        require(set(value) == {*bound, "approvedAtUtc", "expiresAtUtc"} and value["detachOriginalSourceDisk"] is True
                and type(value["major"]) is int and all(value[key] == expected for key, expected in bound.items()),
                "separate detach approval must bind the exact loader, source disk, attached receipt and request")
        approved, expires = (at(value[key]) for key in ("approvedAtUtc", "expiresAtUtc"))
        require(at(self.attached["observedAtUtc"]) <= approved <= check.now()
                and approved < expires <= min(approved + MAX_APPROVAL, self.last)
                and (not submit or check.now() < expires), "source detach approval is expired or outside the original window")
        return approved, expires

    def original_attached(self):
        check = self.check
        fresh = check.attached(self.state, self.attached["seedVerifiedSha256"])
        require(fresh.keys() == self.attached.keys()
                and all(fresh[key] == value for key, value in self.attached.items() if key != "observedAtUtc"),
                "verified seed, loader or physical source disk changed; do not detach")

    def submit(self, approval, approval_sha):
        approved, expires = self.approval(approval, submit=True)
        check = self.check
        require(not any(os.path.lexists(path) for path in (self.claim_path, self.output)),
                "source detach was already attempted; observe the original intent without replay")
        self.original_attached()
        retain = self.guard_readback(check, self.state, min(check.cutoff, expires))
        checked = at(retain["checkedAtUtc"])
        cutoff = min(expires, check.cutoff, checked + MAX_APPROVAL)
        claimed = check.now()
        require(check.observed_enrollment <= checked <= claimed and approved <= claimed < cutoff,
                "paired scheduled retain is not fresh enough to detach the original disk")
        nonce = str(uuid.uuid4())
        digest = enroll["save"](self.state, self.claim_path.name, {
            **self.bound, "format": prep["DETACH_INTENT"], "approvalSha256": approval_sha,
            "clientRequestId": nonce, "claimedAtUtc": claimed.isoformat(), "submitBeforeUtc": cutoff.isoformat(),
            "latestScheduledRetain": retain,
        })
        # A lifecycle change after the intent is not permission to detach a replacement.
        self.original_attached()
        seconds = min(8, (cutoff - check.now()).total_seconds())
        require(seconds > 0, "source detach cutoff elapsed after intent; do not replay")
        action = self.bound["actionId"] + "?api-version=" + prep["DETACH_API"]
        try:
            status, _ = self.request(check.token, "POST", action, seconds, body=prep["detach_body"](check.disk),
                                     request_id=nonce, cutoff=cutoff)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise ValueError(f"source detach unconfirmed; preserve {self.claim_path.name} and observe without replay") from error
        require(status in (200, 202), f"source detach returned HTTP {status}; preserve the intent and do not replay")
        return {"detachIntentSha256": digest, "httpStatus": status, "detachVerified": False}

    def observe(self, approval, approval_sha, intent_sha):
        approved, expires = self.approval(approval, submit=False)
        check = self.check
        require(not os.path.lexists(self.output), "preserve the existing detached handoff receipt")
        intent = json.loads(pinned(self.claim_path, intent_sha))
        expected = {**self.bound, "format": prep["DETACH_INTENT"], "approvalSha256": approval_sha}
        claimed, cutoff = (at(intent[key]) for key in ("claimedAtUtc", "submitBeforeUtc"))
        checked = at(intent["latestScheduledRetain"]["checkedAtUtc"])
        require(set(intent) == {*expected, "clientRequestId", "claimedAtUtc", "submitBeforeUtc", "latestScheduledRetain"}
                and all(intent[key] == value for key, value in expected.items())
                and str(uuid.UUID(intent["clientRequestId"])) == intent["clientRequestId"]
                and approved <= claimed < cutoff <= expires and claimed <= check.now() < self.last
                and check.observed_enrollment <= checked <= claimed < checked + MAX_APPROVAL,
                "GET-only observation must use the exact original detach intent within its lease")
        result = check.detached(self.attached, self.attached_sha)
        raw = prep["json_bytes"]({**result, "detachIntentSha256": intent_sha})
        prep["write_new"](self.output, raw)
        return {"detachVerified": True, "detachedSha256": sha(raw), "detachIntentSha256": intent_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--major", type=int, choices=(17, 18), required=True)
    for arg in ("prepared-sha256", "enrollment-sha256", "attached-sha256", "approval-sha256"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--observe-intent-sha256")
    args = parser.parse_args()
    try:
        state = args.state
        require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                "disk detach requires the original private state directory")
        file = pinned(args.approval, args.approval_sha256)
        check = Handoff(state, args.prepared_sha256, args.enrollment_sha256, args.major)
        for name, digest in {prep["DETACH_TOOL"]: check.plan["detachToolSha256"],
                             prep["ENROLL_APPLY_TOOL"]: check.plan["enrollmentApplyToolSha256"],
                             "horizondb-p2-postgresql-network.py": check.plan["networkVerifierSha256"]}.items():
            pinned(HERE / name, digest)
        dispatch["original_tools"](check.plan)
        operator = Detach(check, state, args.attached_sha256)
        values = (json.loads(file), args.approval_sha256)
        result = operator.submit(*values) if args.submit else operator.observe(*values, args.observe_intent_sha256)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 disk detach: {error}\n")


if __name__ == "__main__":
    main()
