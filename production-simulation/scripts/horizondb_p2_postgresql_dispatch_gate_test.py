import base64
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import runpy
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).parent
gate = runpy.run_path(str(HERE / "horizondb-p2-postgresql-dispatch-gate.py"))
evidence = runpy.run_path(str(HERE / "horizondb-p2-postgresql-restart-evidence.py"))
clean = runpy.run_path(str(HERE / "horizondb-p2-postgresql-clean-evidence.py"))
SUB = "00000000-0000-0000-0000-000000000001"
LEASE = "00000000-0000-0000-0000-000000000002"
VM = "00000000-0000-0000-0000-000000000003"
JOB = "00000000-0000-0000-0000-000000000004"
BOOT = "00000000-0000-0000-0000-000000000005"
CORRELATION = "00000000-0000-0000-0000-000000000006"
WAVE = "20261129-w01"


def encode(value):
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class PostgresDispatchGateTest(unittest.TestCase):
    def setUp(self):
        self.configure(17)

    def configure(self, major):
        self.start = datetime(2026, 11, 29, tzinfo=timezone.utc)
        self.now = self.start + timedelta(hours=9)
        self.end = self.start + timedelta(hours=16)
        group = f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-p2-{WAVE}-postgresql-pg{major}"
        loader = f"{group}/providers/Microsoft.Compute/virtualMachines/afhp2-{WAVE}-postgresql-pg{major}"
        resource = loader + ("-source" if major == 17 else "")
        self.rows = 22_400_000 if major == 17 else 42_000_000
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.admission = {
            "waveId": WAVE, "postgresqlMajor": major, "subscriptionId": SUB, "leaseId": LEASE,
            "deadlineUtc": self.end.isoformat(), "guardConfigSha256": "a" * 64, "executableSha256": "b" * 64,
            "sourceBeforeSha256": "c" * 64, "writerReadyAtUtc": (self.start + timedelta(hours=1)).isoformat(),
        }
        self.update_proof()
        self.lane = gate["ApprovedLane"](
            loader, resource, LEASE, self.start, self.end, "a" * 64, "b" * 64, sha(self.proof.admission),
            sha((HERE / gate["COLLECTOR"]).read_bytes()), sha((HERE / gate["LAUNCHER"]).read_bytes()),
        )
        self.phases, self.compute, self.guards = [], [], []
        self.records, self.scripts = {}, {}
        self.rehearsal_delay = self.arm_delay = 30
        self.changed_arm = self.changed_vm = self.lost_response = self.bad_identity = self.guard_denied = False
        self.expire_arm = False
        self.oracle = encode({"digests": [{
            "mode": mode, "layout": "ordinary", "recordCount": size, "leaves": leaves,
            "fixtureRootSha256": str(i) * 64, "rootSha256": str(i + 3) * 64,
        } for i, (mode, size, leaves) in enumerate((
            ("base", 56_000_000, 561), ("append", 56_560_000, 577), ("upsert", 56_560_000, 577)
        ), 1)]})
        self.late_activity = self.wrong_restart = False
        self.terminal_change = {}

    def update_proof(self, *, change_cases=None, change_suite=None, change_process=None):
        cases = {
            "activeGeneration": 7, "modes": ["create", "replace", "append", "upsert"],
            "sourceBeforeSha256": self.admission["sourceBeforeSha256"],
            "finishedAtUtc": (self.start + timedelta(hours=8)).isoformat(),
        }
        cases = encode({**cases, **(change_cases or {})})
        suite = {
            "targetCleanSha256": sha(cases), "sourceAfterSha256": self.admission["sourceBeforeSha256"],
            "finishedAtUtc": (self.start + timedelta(hours=8, minutes=40)).isoformat(),
        }
        suite = encode({**suite, **(change_suite or {})})
        process = {
            "suiteSha256": sha(suite), "exitCode": 0,
            "recordedAtUtc": (self.start + timedelta(hours=8, minutes=41)).isoformat(),
        }
        self.proof = gate["CleanProof"](encode(self.admission), cases, suite, encode({**process, **(change_process or {})}),
                                       self.admission["sourceBeforeSha256"])

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)

    def clean_summary(self, *, wait=False):
        root = self.state / "guest"
        out = root / "postgresql-results"
        out.mkdir(parents=True)
        source = root / "postgresql-source-after"
        source.mkdir()
        receipt = encode({"postgresqlSourceRows": 57_120_000})
        (source / "receipt.json").write_bytes(receipt)
        self.admission["sourceBeforeSha256"] = sha(receipt)
        self.update_proof()
        self.lane = replace(self.lane, admission_sha=sha(self.proof.admission))
        (root / "postgresql-clean-admission.json").write_bytes(self.proof.admission)
        for name, raw in (("clean-cases", self.proof.cases), ("clean-suite", self.proof.suite),
                          ("process-completed", self.proof.process)):
            (out / (name + ".json")).write_bytes(raw)
        oracles = {d["mode"]: d for d in json.loads(self.oracle)["digests"]}

        def compared(layout):
            d = oracles[layout]
            return {"status": "pass", "fixtureRootSha256": d["fixtureRootSha256"],
                    "expectedRootSha256": d["rootSha256"], "actualRootSha256": d["rootSha256"],
                    "expectedRows": d["recordCount"], "actualRows": d["recordCount"], "leaves": d["leaves"]}

        cases = {"create": "base", "replace": "base", "append": "append", "upsert": "upsert"}
        major = self.admission["postgresqlMajor"]
        create = SUB
        for i, (mode, layout) in enumerate(cases.items(), 1):
            (out / (mode + "-verification.json")).write_bytes(encode({
                "jobId": SUB[:-1] + str(i), "mode": mode, "postgresql": f"PostgreSQL {major}.12 on x86_64-pc-linux-gnu",
                "age": "1.8.0", "generation": 5 if i == 1 else 7,
                "committedRows": 56_000_000 if layout == "base" else 560_000, "comparison": compared(layout),
            }))
        columns = ("status", "committedRows", "liveGraphOid", "backupGraphOid", "activeGeneration",
                   "replacementGeneration", "oldGenerationRetired")
        (out / "replace-visibility.json").write_bytes(encode({
            "before": dict(zip(columns, ("", 0, 100, 0, 5, 0, False), strict=True)),
            "during": dict(zip(columns, ("running", 28_000_000, 100, 0, 5, 7, False), strict=True)),
            "after": dict(zip(columns, ("committed", 56_000_000, 200, 100, 7, 7, True), strict=True)),
            "backupGraph": "graph_backup",
        }))
        (out / "replace-backup.json").write_bytes(encode({
            "backup": {"jobId": create, "graph": "graph_backup"}, "comparison": compared("base"),
        }))
        with patch.dict(clean["_gate"], {"_ROOT": root}):
            if wait:
                (root / "postgresql-clean-claimed").mkdir()
                script = clean["_guest"](datetime.now(timezone.utc) + timedelta(minutes=1), self.lane.admission_sha)
            else:
                script = clean["_guest"]()
        body = script.split("<<'PY'\n", 1)[1].removesuffix("PY\n")
        states = ("active\n", "deactivating\n", "inactive\n") if wait else ("inactive\n",)
        with redirect_stdout(io.StringIO()) as stdout, patch("subprocess.check_output", side_effect=states), patch("time.sleep") as sleeps:
            exec(compile(body, "<clean-proof-guest>", "exec"), {})
            self.assertEqual(sleeps.call_count, len(states) - 1)
        self.assertLess(len(stdout.getvalue().encode()), 3800)
        prefix, payload = stdout.getvalue().strip().split(" ", 1)
        self.assertEqual(prefix, "P2_POSTGRESQL_CLEAN_PROOF")
        return json.loads(payload)

    def token(self, subscription, timeout):
        self.assertEqual(subscription, SUB)
        self.assertTrue(0 < timeout <= 8)
        return "mock-token", self.end + timedelta(hours=1)

    def check_guard(self, lane, remaining):
        self.assertEqual(lane, self.lane)
        self.assertEqual(remaining, timedelta(hours=5, minutes=1))
        self.guards.append(lane.lease_id)
        if self.guard_denied and len(self.guards) == 2:
            raise ValueError("scheduled guard no longer admits recovery")

    def send_marker(self, token, method, url, timeout, request_id, dispatch_by, *, body):
        path, query = url.split("?", 1)
        self.assertTrue(path.startswith(self.lane.loader + "/runCommands/p2-postgres-"))
        name = path.rsplit("/", 1)[-1]
        if method == "PUT":
            phase = name.removeprefix("p2-postgres-")
            if phase.startswith(("arm-", "rehearse-")):
                phase = phase.split("-", 1)[0]
            self.phases.append(phase)
            script = json.loads(body)["properties"]["source"]["script"]
            self.scripts[phase] = script
            for block in re.findall(r"<<'PY'\n(.*?)\nPY\n", script, re.DOTALL):
                compile(block, name, "exec")
            return 201
        if "$expand=instanceView" not in query:
            return None

        if name == "p2-postgres-clean-proof":
            marker = "P2_POSTGRESQL_CLEAN_PROOF "
            proof = self.clean_output
        elif name.startswith("p2-postgres-rehearse-"):
            marker = "P2_POSTGRESQL_REHEARSAL "
            proof = {"nonce": name.removeprefix("p2-postgres-rehearse-"), "publishedAtUtc": self.now.isoformat(),
                     "bootId": BOOT}
            self.advance(self.rehearsal_delay)
        elif name == "p2-postgres-recovery-initial":
            marker = "P2_POSTGRESQL_ORIGINAL_JOB "
            self.job_start = self.now
            proof = {"jobId": JOB, "jobConfigSha256": "d" * 64, "startedAtUtc": self.now.isoformat(),
                     "admissionSha256": "0" * 64 if self.bad_identity else self.lane.admission_sha}
        elif name == "p2-postgres-recovery-resume":
            marker = "P2_POSTGRESQL_RECOVERY_STARTED "
            self.resumed = self.now + timedelta(seconds=1)
            proof = "resume active"
        elif name == "p2-postgres-recovery-terminal":
            marker = "P2_POSTGRESQL_RECOVERY_TERMINAL "
            proof = self.terminal()
        else:
            marker = evidence["HANDOFF"]
            self.arm_name = name
            proof = {"jobId": JOB, "restartResourceId": self.lane.resource, "committedRowsAtArm": self.rows,
                     "dispatchByUtc": (self.now + timedelta(minutes=2)).isoformat(), "recoveryArmSha256": "e" * 64,
                     "startedAtUtc": self.job_start.isoformat(), "observedAtUtc": self.now.isoformat()}
            self.advance(self.arm_delay)
        record = {"id": path, "properties": {"provisioningState": "Succeeded", "instanceView": {
            "executionState": "Succeeded", "exitCode": 0, "output": marker + (proof if isinstance(proof, str) else json.dumps(proof)),
        }}}
        self.records[name] = record
        return record

    def activity(self, path, timeout):
        response = json.loads(path.read_bytes())
        self.assertEqual(response["activityCorrelationId"], CORRELATION)
        self.assertLessEqual(timeout, 22)
        self.restart_started = self.now + timedelta(seconds=1)
        self.restart_done = self.now + timedelta(seconds=20)
        self.advance(872 if self.late_activity else 90)
        return {
            "activityCorrelationId": CORRELATION, "recoveryArmSha256": response["recoveryArmSha256"],
            "events": [{
                "status": status, "category": "Administrative", "eventDataId": event_id,
                "operationName": evidence["ACTION"], "correlationId": CORRELATION,
                "resourceId": self.lane.resource + ("-other" if self.wrong_restart else ""),
                "eventTimestamp": at.isoformat(), "submissionTimestamp": (self.now - timedelta(seconds=1)).isoformat(),
            } for status, event_id, at in (("Started", VM, self.restart_started), ("Succeeded", BOOT, self.restart_done))],
        }

    def terminal(self):
        self.advance(7200)
        base, = (d for d in json.loads(self.oracle)["digests"] if d["mode"] == "base")
        major = self.admission["postgresqlMajor"]
        before = {
            "ID": JOB, "Status": "failed", "GraphGenerationID": 8, "ConfigFingerprint": "3" * 64,
            "NextBatchID": 25, "CommittedRows": self.rows + 20_000, "RejectedRows": 0, "SourceRejectedRows": 0,
        }
        sha_suite, sha_resume, sha_target = "4" * 64, "5" * 64, "6" * 64
        record = {
            "process": {"exitCode": 0, "recordedAtUtc": self.now.isoformat(), "proofSha256": sha_suite},
            "suite": {"jobId": JOB, "cleanSuiteSha256": sha(self.proof.suite), "resumeStartedSha256": sha_resume,
                      "targetVerificationSha256": sha_target, "sourceAfterSha256": self.proof.source_after_sha,
                      "finishedAtUtc": (self.now - timedelta(seconds=1)).isoformat()},
            "resume": {"jobId": JOB, "authorizationSha256": "7" * 64, "resumedAtUtc": self.resumed.isoformat()},
            "verificationJobId": JOB,
            "before": before,
            "after": {**before, "Status": "committed", "NextBatchID": 120, "CommittedRows": base["recordCount"]},
            "comparison": {"status": "pass", "expectedRows": base["recordCount"], "actualRows": base["recordCount"],
                           "fixtureRootSha256": base["fixtureRootSha256"], "expectedRootSha256": base["rootSha256"],
                           "leaves": base["leaves"], "actualRootSha256": base["rootSha256"]},
            "suiteSha256": sha_suite, "resumeSha256": sha_resume, "targetSha256": sha_target,
            "sourceAfterSha256": self.proof.source_after_sha,
            "loaderBootId": BOOT if major == 17 else VM,
            "sourceExit": {
                "jobId": JOB, "armSha256": "e" * 64, "sourceProbeFailure": "connection-refused",
                "observedAtUtc": self.restart_started.isoformat(),
            } if major == 17 else None,
        }
        for field, update in self.terminal_change.items():
            record[field] = {**record[field], **update} if isinstance(update, dict) else update
        return record

    def send_restart(self, token, method, path, timeout, request_id, cutoff):
        self.compute.append((method, path))
        if method == "POST":
            self.assertEqual(path, self.lane.resource + "/restart" + evidence["COMPUTE"])
            self.assertGreater(cutoff, self.now)
            self.assertLessEqual(cutoff, self.now + timedelta(seconds=8))
            if self.lost_response:
                raise TimeoutError("simulated lost response")
            return 202, CORRELATION
        if path == self.lane.resource + evidence["INSTANCE"]:
            incarnation = JOB if self.changed_vm and self.phases else VM
            if self.expire_arm and self.phases:
                self.advance(90)
            return {"id": self.lane.resource, "tags": {"qualificationLease": LEASE}, "properties": {
                "vmId": incarnation, "provisioningState": "Succeeded",
                "instanceView": {"statuses": [{"code": "PowerState/running"}]},
            }}
        self.assertEqual(path, f"{self.lane.loader}/runCommands/{self.arm_name}?api-version=2024-07-01&$expand=instanceView")
        record = self.records[self.arm_name]
        if self.changed_arm:
            record["properties"]["instanceView"]["output"] = record["properties"]["instanceView"]["output"].replace(
                "e" * 64, "f" * 64)
        return record

    def dispatch(self, proof=None):
        return gate["dispatch"](self.lane, proof if proof is not None else self.proof, self.state,
                                self.check_guard, now=lambda: self.now,
                                sleep=self.advance, read_token=self.token, send_marker=self.send_marker,
                                send_restart=self.send_restart)

    def finish(self, oracle_sha=None, proof=None):
        return gate["finish"](self.lane, proof if proof is not None else self.proof,
                              self.state, self.oracle, oracle_sha or sha(self.oracle),
                              now=lambda: self.now, sleep=self.advance, read_token=self.token,
                              send_marker=self.send_marker, read_activity=self.activity)

    def collect_clean(self):
        return clean["collect_clean"](self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle),
                                      now=lambda: self.now, sleep=self.advance, read_token=self.token, send=self.send_marker)

    def assert_no_post(self):
        self.assertNotIn("POST", [method for method, _ in self.compute])
        self.assertFalse(list(self.state.glob("*-restart-response.json")))

    def test_guest_clean_proof_carries_original_bytes_into_the_live_gates(self):
        self.clean_output = self.clean_summary()
        with patch.dict(clean["recover_approved_lane"].__globals__, {"collect_clean": lambda *_: self.collect_clean()}), \
             patch.dict(clean["_gate"], {"dispatch": lambda lane, proof, *_: self.dispatch(proof),
                                         "finish": lambda lane, proof, *_: self.finish(proof=proof)}):
            terminal = clean["recover_approved_lane"](
                self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle), self.check_guard)
        self.assertEqual(self.phases, ["clean-proof", "rehearse", "recovery-initial", "arm", "recovery-resume",
                                       "recovery-terminal"])
        self.assertEqual(terminal["suite"]["cleanSuiteSha256"], sha(self.proof.suite))
        record = json.loads((self.state / "pg17-recovery-verified-clean.json").read_bytes())
        self.assertEqual(record["exitZeroReceiptSha256"], sha(self.proof.process))

    def test_clean_readback_rejects_source_case_and_atomic_backup_mismatches_before_recovery(self):
        for failure, error in (
            ("source", "unchanged source"), ("root", "graph proof does not match"), ("switch", "atomically"),
            ("backup", "retained backup"), ("reencoded", "linked exit-zero"),
        ):
            with self.subTest(failure=failure):
                self.configure(17)
                self.clean_output = self.clean_summary()
                if failure == "source":
                    self.clean_output["sourceAfterSha256"] = "0" * 64
                elif failure == "root":
                    self.clean_output["cases"]["append"][-1][3] = "0" * 64
                elif failure == "switch":
                    self.clean_output["switch"][1][2] = 200
                elif failure == "backup":
                    self.clean_output["backup"][0] = BOOT
                else:
                    self.clean_output["terminal"]["clean-suite"] = base64.b64encode(self.proof.suite + b"\n").decode()
                with patch.dict(clean["recover_approved_lane"].__globals__, {"collect_clean": lambda *_: self.collect_clean()}), \
                     patch.dict(clean["_gate"], {"dispatch": lambda *args: self.fail("unverified clean entered dispatch")}):
                    with self.assertRaisesRegex(ValueError, error):
                        clean["recover_approved_lane"](
                            self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle), self.check_guard)
                self.assertEqual(self.phases, ["clean-proof"])
                self.assertFalse(list(self.state.glob("*-recovery-verified-clean.json")))

    def test_waiting_clean_observer_recovers_lost_response_without_replaying(self):
        self.clean_output = self.clean_summary(wait=True)
        self.now = self.start + timedelta(hours=4)
        requests = []

        def send(token, method, url, timeout, request_id, dispatch_by, *, body):
            requests.append(method)
            if method == "PUT":
                properties = json.loads(body)["properties"]
                self.assertGreater(properties["timeoutInSeconds"], 6 * 3600)
                self.assertIn(self.lane.admission_sha, properties["source"]["script"])
                self.send_marker(token, method, url, timeout, request_id, dispatch_by, body=body)
                raise TimeoutError("response lost")
            return self.send_marker(token, method, url, timeout, request_id, dispatch_by, body=body)

        def collect(*, observe):
            return clean["collect_clean"](self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle),
                                          now=lambda: self.now, sleep=self.advance, read_token=self.token, send=send,
                                          wait=True, observe=observe)

        with self.assertRaisesRegex(ValueError, "submission outcome is unknown"):
            collect(observe=False)
        self.now = self.start + timedelta(hours=9)
        self.assertEqual(vars(collect(observe=True)), vars(self.proof))
        raw = (self.state / "pg17-recovery-verified-clean.json").read_bytes()
        self.assertEqual(vars(clean["saved_clean"](self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle),
                                                   sha(raw), now=lambda: self.now)), vars(self.proof))
        with self.assertRaisesRegex(ValueError, "original pinned readback"):
            clean["saved_clean"](self.lane, self.proof.admission, self.state, self.oracle, sha(self.oracle), "b" * 64,
                                 now=lambda: self.now)
        self.assertEqual(requests, ["GET", "PUT", "GET"])
        self.assert_no_post()

    def test_exact_lanes_dispatch_after_both_boundary_handoffs(self):
        for major in (17, 18):
            with self.subTest(major=major):
                self.configure(major)
                response = self.dispatch()
                self.assertEqual(self.phases, ["rehearse", "recovery-initial", "arm"])
                self.assertEqual((response["resourceId"], response["jobId"], response["activityCorrelationId"]),
                                 (self.lane.resource, JOB, CORRELATION))
                self.assertEqual([method for method, _ in self.compute], ["GET", "GET", "GET", "POST"])
                permit = self.state / f"pg{major}-restart-permit.json"
                _, receipt = evidence["dispatch_paths"](self.state, self.lane.resource)
                self.assertEqual(sha(permit.read_bytes()), response["permitSha256"])
                self.assertEqual(json.loads(receipt.read_bytes()), response)
                self.assertIn(self.lane.admission_sha, self.scripts["recovery-initial"])
                self.assertIn(f"--resource-id {self.lane.resource} --job-id {JOB}", self.scripts["arm"])

    def test_late_rehearsal_and_actual_arm_never_write_permit_or_post(self):
        for phase in ("rehearsal", "arm"):
            with self.subTest(phase=phase):
                self.configure(17)
                setattr(self, phase + "_delay", 30.001)
                with self.assertRaisesRegex(ValueError, "30-second gate"):
                    self.dispatch()
                self.assertEqual(self.phases, ["rehearse"] if phase == "rehearsal" else [
                    "rehearse", "recovery-initial", "arm"])
                self.assertFalse(list(self.state.glob("*-restart-permit.json")))
                self.assert_no_post()

    def test_requires_linked_exit_zero_and_source_after_before_any_remote_call(self):
        for change in (
            {"change_cases": {"modes": ["create", "replace", "append"]}},
            {"change_suite": {"sourceAfterSha256": "f" * 64}},
            {"change_process": {"exitCode": False}},
            {"change_process": {"suiteSha256": "f" * 64}},
        ):
            with self.subTest(change=change):
                self.update_proof(**change)
                with self.assertRaisesRegex(ValueError, "all four clean cases"):
                    self.dispatch()
                self.assertEqual((self.compute, self.phases, self.guards), ([], [], []))

    def test_rejects_replayed_admission_wrong_target_or_expiring_lease(self):
        self.admission["leaseId"] = JOB
        self.update_proof()
        self.lane = replace(self.lane, admission_sha=sha(self.proof.admission))
        with self.assertRaisesRegex(ValueError, "exact approved wave, lane, and lease"):
            self.dispatch()
        self.configure(17)
        self.lane = replace(self.lane, resource=self.lane.loader)
        with self.assertRaisesRegex(ValueError, "exact PG17 source"):
            self.dispatch()
        self.configure(18)
        self.lane = replace(self.lane, deadline=self.end + timedelta(hours=1))
        with self.assertRaisesRegex(ValueError, "exact approved wave, lane, and lease"):
            self.dispatch()
        self.configure(18)
        self.now = self.end - timedelta(minutes=301)
        with self.assertRaisesRegex(ValueError, "insufficient time"):
            self.dispatch()
        self.assertEqual((self.compute, self.phases, self.guards), ([], [], []))

    def test_lost_guard_or_different_initial_admission_never_arms(self):
        for failure, phases in (("guard_denied", ["rehearse"]), ("bad_identity", ["rehearse", "recovery-initial"])):
            with self.subTest(failure=failure):
                self.configure(17)
                setattr(self, failure, True)
                with self.assertRaisesRegex(ValueError, "guard no longer admits|original job is not bound"):
                    self.dispatch()
                self.assertEqual(self.phases, phases)
                self.assert_no_post()

    def test_changed_observer_vm_or_expired_arm_never_posts(self):
        for failure, error in (("changed_arm", "durable arm changed"), ("changed_vm", "VM incarnation and lease"),
                               ("expire_arm", "no remaining time")):
            with self.subTest(failure=failure):
                self.configure(17)
                setattr(self, failure, True)
                with self.assertRaisesRegex(ValueError, error):
                    self.dispatch()
                self.assertFalse(list(self.state.glob("*-restart-intent.json")))
                self.assert_no_post()

    def test_ambiguous_restart_retains_only_original_claim_and_never_retries(self):
        self.lost_response = True
        with self.assertRaisesRegex(ValueError, "restart response unknown"):
            self.dispatch()
        intent, response = evidence["dispatch_paths"](self.state, self.lane.resource)
        original = intent.read_bytes()
        requests = self.compute.copy()
        with self.assertRaisesRegex(ValueError, "do not reissue"):
            self.dispatch()
        self.assertEqual(self.compute, requests)
        self.assertEqual([method for method, _ in self.compute].count("POST"), 1)
        self.assertEqual(self.phases, ["rehearse", "recovery-initial", "arm"])
        self.assertEqual(intent.read_bytes(), original)
        self.assertFalse(response.exists())
        with self.assertRaises(FileNotFoundError):
            self.finish()
        self.assertNotIn("recovery-resume", self.phases)

    def test_exact_restart_evidence_resumes_original_job_and_verifies_both_terminal_lanes(self):
        for major in (17, 18):
            with self.subTest(major=major):
                self.configure(major)
                self.dispatch()
                terminal = self.finish()
                self.assertEqual(self.phases, ["rehearse", "recovery-initial", "arm", "recovery-resume", "recovery-terminal"])
                self.assertEqual(terminal["suite"]["jobId"], JOB)
                record = self.state / f"pg{major}-recovery-completed.json"
                self.assertEqual(json.loads(record.read_bytes()), terminal)
                restart_record = self.state / f"pg{major}-restart-evidence.json"
                self.assertIn(restart_record.read_bytes().hex(), self.scripts["recovery-resume"])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    self.finish()
                self.assertEqual(self.phases.count("recovery-resume"), 1)

    def test_late_or_wrong_restart_evidence_and_unpinned_oracle_cannot_resume(self):
        for failure, error in (("late_activity", "too late"), ("wrong_restart", "outside the armed VM"),
                               ("wrong_oracle", "independently pinned")):
            with self.subTest(failure=failure):
                self.configure(17)
                self.dispatch()
                setattr(self, failure, True)
                with self.assertRaisesRegex(ValueError, error):
                    self.finish("0" * 64 if failure == "wrong_oracle" else None)
                self.assertNotIn("recovery-resume", self.phases)
                self.assertFalse(list(self.state.glob("*-restart-evidence.json")))

    def test_target_source_and_incarnation_changes_never_mark_recovery_complete(self):
        for invalid in (
            {"after": {"GraphGenerationID": 9}},
            {"comparison": {"actualRootSha256": "0" * 64}},
            {"loaderBootId": VM},
            {"sourceAfterSha256": "0" * 64},
            {"sourceExit": None},
        ):
            with self.subTest(invalid=invalid):
                self.configure(17)
                self.dispatch()
                self.terminal_change = invalid
                with self.assertRaisesRegex(ValueError, "terminal proof differs|no original source-only"):
                    self.finish()
                self.assertFalse(list(self.state.glob("*-recovery-completed.json")))
