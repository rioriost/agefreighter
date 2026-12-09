import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundle = load("bundle", "horizondb-p2-postgresql-bundle.py")
seed = load("seed", "horizondb-p2-postgresql-seed.py")
source = load("source", "horizondb-p2-render-postgresql-source.py")
trust = load("trust", "horizondb-p2-postgresql-trust.py")
restart = load("restart", "horizondb-p2-postgresql-restart-evidence.py")
transport = load("transport", "horizondb-p2-postgresql-marker-transport.py")
launcher = load("launcher", "run-horizondb-p2-postgresql-recovery.py")

DISK = "00000000-0000-0000-0000-000000000001"


class PostgresRestartEvidenceTest(unittest.TestCase):
    def setUp(self):
        wave = "20261128-w04"
        self.target = (f"/subscriptions/{DISK}/resourceGroups/rg-agefreighter-horizon-p2-{wave}-postgresql-pg17"
                       f"/providers/Microsoft.Compute/virtualMachines/afhp2-{wave}-postgresql-pg17-source")
        self.arm = restart.timestamp("2026-11-28T00:00:00Z")
        self.cutoff = restart.timestamp("2026-11-28T00:17:00Z")
        self.now = restart.timestamp("2026-11-28T00:04:00Z")
        self.digest = "a" * 64
        self.start = self.event("2", "Started", "00:00:30", "00:03:00")
        self.finish = self.event("3", "Succeeded", "00:01:30", "00:03:30")
        self.identity = {"jobId": DISK, "jobConfigSha256": "c" * 64,
                         "admissionSha256": "d" * 64, "startedAtUtc": "2026-11-27T23:30:00Z"}

    def event(self, suffix, status, event_time, visible_time):
        return {
            "eventDataId": DISK[:-1] + suffix, "resourceId": self.target.lower(),
            "correlationId": DISK, "category": "Administrative",
            "operationName": "Microsoft.Compute/virtualMachines/restart/action", "status": status,
            "eventTimestamp": f"2026-11-28T{event_time}Z", "submissionTimestamp": f"2026-11-28T{visible_time}Z",
        }

    def assemble(self, events):
        return restart.bundle_events(events, self.target, self.digest, DISK, self.arm, self.cutoff, self.now)

    def test_requires_exact_successful_restart_pair(self):
        other_write = dict(self.finish, resourceId=self.target + "-other", operationName="Microsoft.Compute/virtualMachines/write")
        events = [self.finish, other_write, self.start]
        self.assertEqual(self.assemble(events), {
            "recoveryArmSha256": self.digest, "activityCorrelationId": DISK, "events": [self.finish, self.start],
        })
        self.assertIsNone(self.assemble([self.start, other_write]))
        for invalid in (
            dict(self.finish, status="Failed"),
            dict(self.finish, resourceId=self.target + "-other"),
            self.finish,
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.assemble([*events, invalid])

    def test_rejects_late_evidence_before_handoff(self):
        self.now = restart.timestamp("2026-11-28T00:15:30Z")
        with self.assertRaisesRegex(ValueError, "too late"):
            self.assemble([self.start, self.finish])

    def test_requires_independent_digest_and_exact_lane_target(self):
        filename = Path(self.enterContext(tempfile.TemporaryDirectory())) / "arm.json"
        arm = {"restartResourceId": self.target, "startedAtUtc": "2026-11-27T23:30:00Z", "observedAtUtc": "2026-11-28T00:00:00Z"}
        filename.write_text(json.dumps(arm))
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        observed, scope, _, _ = restart.read_arm(filename, digest, self.now)
        self.assertEqual((scope["subscription"], observed["restartResourceId"]), (DISK, self.target))
        arm["restartResourceId"] = self.target.removesuffix("-source")
        filename.write_text(json.dumps(arm))
        with self.assertRaisesRegex(ValueError, "independently observed"):
            restart.read_arm(filename, digest, self.now)
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "PG17 source or PG18 loader"):
            restart.read_arm(filename, digest, self.now)

    def armed_job(self):
        return {
            **self.identity, "restartResourceId": self.target, "observedAtUtc": self.arm.isoformat(),
            "before": {"loaderBootId": self.start["eventDataId"]},
            "checkpoint": {
                "ID": DISK, "Status": "running", "CommittedRows": 22_400_000, "GraphGenerationID": 3,
                "NextBatchID": 10, "ResumeToken": "opaque", "ConfigFingerprint": "b" * 64,
                "RejectedRows": 0, "SourceRejectedRows": 0,
            },
        }

    def test_pre_dispatch_check_binds_job_window_and_narrow_row_range(self):
        arm = self.armed_job()
        now = self.arm + restart.timedelta(seconds=45)
        scope = restart.RESOURCE.fullmatch(self.target)
        check = restart.verify_dispatch_arm
        proof = check(arm, scope, self.target, DISK, self.arm, self.cutoff, now)
        self.assertEqual(proof["committedRowsAtArm"], 22_400_000)
        self.assertNotIn("ResumeToken", proof)
        with self.assertRaisesRegex(ValueError, "approved VM or original job"):
            check(arm, scope, self.target, self.start["eventDataId"], self.arm, self.cutoff, now)
        with self.assertRaisesRegex(ValueError, "approved VM or original job"):
            check(arm, scope, self.target.removesuffix("-source"), DISK, self.arm, self.cutoff, now)
        with self.assertRaisesRegex(ValueError, "too old"):
            check(arm, scope, self.target, DISK, self.arm, now, now)
        with self.assertRaisesRegex(ValueError, "too old"):
            check(arm, scope, self.target, DISK, self.arm, self.cutoff, self.arm + restart.timedelta(minutes=2))
        arm["checkpoint"]["CommittedRows"] = 25_200_000
        with self.assertRaisesRegex(ValueError, "eligible durable checkpoint"):
            check(arm, scope, self.target, DISK, self.arm, self.cutoff, now)
        target18 = self.target.replace("pg17", "pg18").removesuffix("-source")
        arm["restartResourceId"] = target18
        scope18 = restart.RESOURCE.fullmatch(target18)
        with self.assertRaisesRegex(ValueError, "eligible durable checkpoint"):
            check(arm, scope18, target18, DISK, self.arm, self.cutoff, now)
        arm["checkpoint"]["CommittedRows"] = 42_000_000
        self.assertEqual(check(arm, scope18, target18, DISK, self.arm, self.cutoff, now)["committedRowsAtArm"], 42_000_000)
        arm["checkpoint"]["CommittedRows"] = 44_800_000
        with self.assertRaisesRegex(ValueError, "eligible durable checkpoint"):
            check(arm, scope18, target18, DISK, self.arm, self.cutoff, now)

    def test_guest_handoff_requires_original_attempt_and_current_boot(self):
        arm = self.armed_job()
        raw = json.dumps(arm).encode()
        digest = hashlib.sha256(raw).hexdigest()
        boot = arm["before"]["loaderBootId"]
        now = self.arm + restart.timedelta(seconds=45)
        proof = restart.arm_handoff(raw, digest, self.identity, boot, self.target, DISK, now)
        self.assertEqual(proof["recoveryArmSha256"], digest)
        self.assertNotIn("opaque", json.dumps(proof))
        with self.assertRaisesRegex(ValueError, "ready marker"):
            restart.arm_handoff(raw, self.digest, self.identity, boot, self.target, DISK, now)
        with self.assertRaisesRegex(ValueError, "durable attempt identity"):
            restart.arm_handoff(raw, digest, dict(self.identity, admissionSha256="e" * 64), boot, self.target, DISK, now)
        with self.assertRaisesRegex(ValueError, "current loader boot"):
            restart.arm_handoff(raw, digest, self.identity, DISK, self.target, DISK, now)

    def test_guest_observer_does_not_accept_arm_before_ready_marker(self):
        arm_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "recovery-arm.json"
        arm_path.write_text(json.dumps(self.armed_job()))
        arm_path.with_name("recovery-identity.json").write_text(json.dumps(self.identity))
        deadline = self.arm + restart.timedelta(seconds=1)
        hostname = self.target.rsplit("/", 1)[-1].removesuffix("-source")
        with patch.object(restart, "ARM_PATH", arm_path), \
             patch.object(restart.socket, "gethostname", return_value=hostname), \
             patch.object(Path, "read_text", return_value=self.start["eventDataId"]), \
             patch.object(restart, "datetime", wraps=restart.datetime) as clock, \
             patch.object(restart.time, "sleep"):
            clock.now.side_effect = [self.arm, deadline]
            with self.assertRaisesRegex(ValueError, "did not publish an eligible arm"):
                restart.observe_arm(self.target, DISK, deadline)

    def observed_arm(self, observed):
        raw = json.dumps(self.armed_job()).encode()
        proof = restart.arm_handoff(raw, hashlib.sha256(raw).hexdigest(), self.identity,
                                    self.start["eventDataId"], self.target, DISK, observed)
        name = f"p2-postgres-arm-{DISK}"
        view = {"executionState": "Succeeded", "exitCode": 0, "output": restart.HANDOFF + json.dumps(proof) + "\n"}
        command = {"id": self.target.removesuffix("-source") + f"/runCommands/{name}",
                   "properties": {"provisioningState": "Succeeded", "instanceView": view}}
        return command, name, proof

    def test_azure_handoff_requires_single_terminal_exact_unexpired_observer(self):
        observed = self.arm + restart.timedelta(seconds=45)
        command, name, proof = self.observed_arm(observed)
        check = restart.check_observer
        self.assertEqual(check(command, name, self.target, DISK, observed, True)[0], proof)
        with self.assertRaisesRegex(ValueError, "too old"):
            check(command, name, self.target, DISK, self.now, True)
        self.assertEqual(check(command, name, self.target, DISK, self.now, False)[0], proof)
        with self.assertRaisesRegex(ValueError, "exact approved lane"):
            check(dict(command, id=command["id"] + "-other"), name, self.target, DISK, observed, True)
        view = command["properties"]["instanceView"]
        view["executionState"] = "Running"
        with self.assertRaisesRegex(ValueError, "not completed successfully"):
            check(command, name, self.target, DISK, observed, True)
        view["executionState"] = "Succeeded"
        view["output"] *= 2
        with self.assertRaisesRegex(ValueError, "precisely one"):
            check(command, name, self.target, DISK, observed, True)

    def dispatch_fixture(self):
        observed = self.arm + restart.timedelta(seconds=45)
        command, name, proof = self.observed_arm(observed)
        state = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        permit = {"resourceId": self.target, "observerName": name, "jobId": DISK, "vmId": DISK,
                  "leaseId": DISK, "leaseStartUtc": "2026-11-27T18:00:00Z",
                  "leaseDeadlineUtc": "2026-11-28T10:00:00Z", "stateDir": str(state), "action": restart.ACTION}
        vm = {"id": self.target, "tags": {"qualificationLease": DISK}, "properties": {
            "vmId": DISK, "provisioningState": "Succeeded",
            "instanceView": {"statuses": [{"code": "PowerState/running"}]},
        }}
        return state, permit, vm, command, proof, observed

    def test_dispatch_persists_intent_before_post_and_cannot_replay(self):
        state, permit, vm, command, proof, observed = self.dispatch_fixture()
        permit_path = state / "permit.json"
        permit_path.write_text(json.dumps(permit))
        permit_sha = hashlib.sha256(permit_path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "independently approved"):
            restart.read_dispatch_permit(permit_path, self.digest)
        permit = restart.read_dispatch_permit(permit_path, permit_sha)
        calls = []

        def request(method, path, timeout, request_id=None, dispatch_by=None):
            calls.append((method, path))
            if method == "POST":
                claim, = state.glob("*-restart-intent.json")
                intent = json.loads(claim.read_text())
                self.assertEqual(claim.stat().st_mode & 0o777, 0o600)
                self.assertEqual(intent["clientRequestId"], request_id)
                self.assertEqual(dispatch_by, self.arm + restart.timedelta(minutes=2))
                self.assertEqual(restart.check_observer(
                    intent["observerResult"], permit["observerName"], self.target, DISK, observed, True
                )[0], proof)
                return 202, self.start["correlationId"]
            return vm if path == self.target + restart.INSTANCE else command

        result = restart.dispatch_restart(permit, permit_sha, request, lambda: observed)
        self.assertEqual(result["activityCorrelationId"], self.start["correlationId"])
        self.assertEqual(result["recoveryArmSha256"], proof["recoveryArmSha256"])
        _, response = restart.dispatch_paths(state, self.target)
        _, target, digest, correlation, armed_at, cutoff = restart.read_dispatched_arm(response, self.now)
        self.assertEqual((target, digest, correlation, armed_at, cutoff),
                         (self.target, proof["recoveryArmSha256"], self.start["correlationId"], self.arm, self.cutoff))
        response.write_text(json.dumps(dict(result, clientRequestId=self.finish["eventDataId"])))
        with self.assertRaisesRegex(ValueError, "not bound to the original dispatch intent"):
            restart.read_dispatched_arm(response, self.now)
        response.write_text(json.dumps(dict(result, recoveryArmSha256=self.digest)))
        with self.assertRaisesRegex(ValueError, "does not match the observed arm digest"):
            restart.read_dispatched_arm(response, self.now)
        with self.assertRaisesRegex(ValueError, "do not reissue"):
            restart.dispatch_restart(permit, permit_sha, request, lambda: observed)
        self.assertEqual(calls, [
            ("GET", self.target + restart.INSTANCE), ("GET", command["id"] + restart.INSTANCE),
            ("POST", self.target + "/restart" + restart.COMPUTE),
        ])

    def test_dispatch_never_retries_timeout_or_unbound_response(self):
        for reply, error in ((TimeoutError(), "response unknown"), ((202, None), "without usable acceptance")):
            with self.subTest(reply=reply):
                state, permit, vm, command, _, observed = self.dispatch_fixture()
                calls = []

                def request(method, path, timeout, request_id=None, dispatch_by=None):
                    if method == "POST":
                        calls.append(path)
                        if isinstance(reply, TimeoutError):
                            raise reply
                        return reply
                    return vm if path == self.target + restart.INSTANCE else command

                with self.assertRaisesRegex(ValueError, error):
                    restart.dispatch_restart(permit, self.digest, request, lambda: observed)
                with self.assertRaisesRegex(ValueError, "do not reissue"):
                    restart.dispatch_restart(permit, self.digest, request, lambda: observed)
                self.assertEqual(len(calls), 1)
                self.assertFalse(list(state.glob("*-restart-response.json")))

    def test_dispatch_rejects_recreated_vm_and_does_not_send_after_cutoff(self):
        state, permit, vm, command, _, observed = self.dispatch_fixture()

        def request(method, path, timeout, request_id=None, dispatch_by=None):
            self.assertEqual(method, "GET")
            return vm if path == self.target + restart.INSTANCE else command

        vm["properties"]["vmId"] = self.start["eventDataId"]
        with self.assertRaisesRegex(ValueError, "approved VM incarnation"):
            restart.dispatch_restart(permit, self.digest, request, lambda: observed)
        self.assertFalse(list(state.glob("*-restart-intent.json")))
        vm["properties"]["vmId"] = DISK
        times = iter((observed, observed, self.arm + restart.timedelta(minutes=2)))
        with self.assertRaisesRegex(ValueError, "arm expired after recording intent"):
            restart.dispatch_restart(permit, self.digest, request, lambda: next(times))
        self.assertEqual(len(list(state.glob("*-restart-intent.json"))), 1)

    def test_arm_transport_rechecks_cutoff_after_tls_before_sending(self):
        with patch.object(restart.http.client, "HTTPSConnection") as factory, \
             patch.object(restart, "datetime", wraps=restart.datetime) as clock:
            clock.now.return_value = self.cutoff
            with self.assertRaisesRegex(ValueError, "no restart request was sent"):
                restart.arm_request("unused-test-token", "POST", self.target + "/restart" + restart.COMPUTE,
                                    1, DISK, self.cutoff)
        factory.return_value.connect.assert_called_once()
        factory.return_value.request.assert_not_called()
        factory.return_value.close.assert_called_once()

    def marker_fixture(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        loader = self.target.removesuffix("-source")
        name = f"p2-postgres-rehearse-{DISK}"
        path = f"{loader}/runCommands/{name}"
        record = {"id": path, "properties": {"provisioningState": "Succeeded", "instanceView": {
            "executionState": "Succeeded", "exitCode": 0, "output": "P2_POSTGRESQL_REHEARSAL harmless\n",
        }}}
        return state, loader, name, record

    def test_managed_marker_reads_guest_state_without_polling_the_put(self):
        state, loader, name, terminal = self.marker_fixture()
        cutoff = self.arm + restart.timedelta(seconds=8)
        now = self.arm
        path = terminal["id"] + transport.RUN_COMMAND
        calls = []
        replies = iter((None, {"id": terminal["id"], "properties": {"provisioningState": "Creating"}}, {
            "id": terminal["id"], "properties": {"provisioningState": "Succeeded", "instanceView": {
                **terminal["properties"]["instanceView"], "executionState": "Running",
            }},
        }, terminal))

        def request(method, url, timeout, request_id=None, dispatch_by=None, *, body=None):
            calls.append((method, url, timeout))
            if method == "PUT":
                claim, = state.glob("*-run-command-intent.json")
                intent = json.loads(claim.read_text())
                self.assertEqual((claim.stat().st_mode & 0o777, intent["commandId"], intent["clientRequestId"]),
                                 (0o600, terminal["id"], request_id))
                self.assertEqual(dispatch_by, cutoff)
                self.assertEqual(json.loads(body), {"location": "japaneast", "properties": {
                    "source": {"script": "true"}, "asyncExecution": True, "timeoutInSeconds": 60,
                }})
                return 201
            return None if url == path else next(replies)

        def sleep(seconds):
            nonlocal now
            now += restart.timedelta(seconds=seconds)

        self.assertEqual(transport.managed_marker(loader, name, "true", 60, cutoff, state, request, lambda: now, sleep),
                         ("harmless", self.arm + restart.timedelta(seconds=6), terminal))
        self.assertEqual(calls, [
            ("GET", path, 8), ("PUT", path, 8),
            *(("GET", path + "&$expand=instanceView", budget) for budget in (8, 6, 4, 2)),
        ])

    def test_managed_marker_does_not_repeat_an_ambiguous_submission(self):
        for reply, error in ((TimeoutError(), "outcome is unknown"), (429, "HTTP 429")):
            with self.subTest(reply=reply):
                state, loader, name, terminal = self.marker_fixture()
                calls = []

                def request(method, path, *args, **kwargs):
                    calls.append((method, path))
                    if method == "PUT":
                        if isinstance(reply, TimeoutError):
                            raise reply
                        return reply
                    return None

                def submit(command_name=name):
                    return transport.managed_marker(loader, command_name, "true", 60, self.cutoff, state,
                                                    request, lambda: self.arm)

                with self.assertRaisesRegex(ValueError, error):
                    submit()
                with self.assertRaisesRegex(ValueError, "do not resubmit"):
                    submit()
                with self.assertRaisesRegex(ValueError, "do not resubmit"):
                    submit(name.replace(DISK, self.start["eventDataId"]))
                path = terminal["id"] + transport.RUN_COMMAND
                self.assertEqual(calls, [("GET", path), ("PUT", path)])

    def test_managed_marker_observer_reads_only_the_claimed_script_after_timeout(self):
        state, loader, name, terminal = self.marker_fixture()
        calls = []

        def request(method, path, *args, **kwargs):
            calls.append((method, path))
            if method == "PUT":
                raise TimeoutError
            return terminal if path.endswith("&$expand=instanceView") else None

        def marker(script, *, observe):
            return transport.managed_marker(loader, name, script, 60, self.cutoff, state, request,
                                            lambda: self.arm, observe_only=observe)

        with self.assertRaisesRegex(ValueError, "outcome is unknown"):
            marker("true", observe=False)
        with self.assertRaisesRegex(ValueError, "observer differs"):
            marker("false", observe=True)
        self.assertEqual(marker("true", observe=True), ("harmless", self.arm, terminal))
        uri = terminal["id"] + transport.RUN_COMMAND
        self.assertEqual(calls, [("GET", uri), ("PUT", uri), ("GET", uri + "&$expand=instanceView")])

    def test_failed_resume_preserves_only_allowlisted_terminal_evidence_without_replay(self):
        state, loader, _, terminal = self.marker_fixture()
        name = "p2-postgres-recovery-resume"
        terminal["id"] = loader + "/runCommands/" + name
        terminal["properties"]["instanceView"].update({
            "executionState": "Failed",
            "exitCode": 1,
            "error": (
                "PostgreSQL recovery launch: the initial phase must have been claimed and must no longer be active\n"
                "unexpected private stderr marker"
            ),
            "output": "unexpected private stdout marker",
            "executionMessage": "restart evidence differs from the collected digest: unexpected private message",
        })
        calls = []

        def request(method, uri, *args, **kwargs):
            calls.append(method)
            if method == "PUT":
                return 201
            return terminal if uri.endswith("&$expand=instanceView") else None

        def submit(*, observe_only=False):
            return transport.managed_marker(loader, name, "true", 60, self.cutoff, state, request, lambda: self.arm,
                                            observe_only=observe_only)

        with self.assertRaisesRegex(ValueError, "guest command did not succeed; diagnostics:"):
            submit()
        path, = state.glob("*-run-command-failure.json")
        intent, = state.glob("*-run-command-intent.json")
        raw = path.read_text()
        self.assertNotIn("unexpected private", raw)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        record = json.loads(raw)
        self.assertEqual(record["reason"], "execution")
        self.assertEqual((record["provisioningState"], record["executionState"], record["exitCode"], record["categories"]),
                         ("Succeeded", "Failed", 1, ["initial-phase"]))
        self.assertEqual(record["observedAtUtc"], self.arm.isoformat())
        self.assertEqual(record["commandId"], terminal["id"])
        self.assertEqual(record["scriptSha256"], json.loads(intent.read_text())["scriptSha256"])
        self.assertEqual(record["intentSha256"], hashlib.sha256(intent.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "do not resubmit"):
            submit()
        terminal["properties"]["instanceView"].update(
            executionState="Succeeded", exitCode=0, output="P2_POSTGRESQL_RECOVERY_STARTED resume active",
        )
        with self.assertRaisesRegex(ValueError, "prior terminal failure; diagnostics:"):
            submit(observe_only=True)
        self.assertEqual(path.read_text(), raw)
        self.assertEqual(calls, ["GET", "PUT", "GET"])

    def test_resume_rejects_provisioning_failure_and_missing_success_marker(self):
        for provisioning, expected, message in (
            ("Failed", "provisioning", "provisioning did not succeed"),
            ("Succeeded", "success-marker", "no exact terminal success marker"),
        ):
            with self.subTest(provisioning=provisioning):
                state, loader, _, terminal = self.marker_fixture()
                name = "p2-postgres-recovery-resume"
                terminal["id"] = loader + "/runCommands/" + name
                terminal["properties"].update(provisioningState=provisioning, instanceView={
                    "executionState": "Succeeded", "exitCode": 0, "output": "non-marker private output",
                })

                def request(method, uri, *args, **kwargs):
                    if method == "PUT":
                        return 201
                    return terminal if uri.endswith("&$expand=instanceView") else None

                with self.assertRaisesRegex(ValueError, f"{message}; diagnostics:"):
                    transport.managed_marker(loader, name, "true", 60, self.cutoff, state, request, lambda: self.arm)
                path, = state.glob("*-run-command-failure.json")
                record = json.loads(path.read_text())
                self.assertEqual((record["reason"], record["provisioningState"], record["categories"]),
                                 (expected, provisioning, []))
                self.assertNotIn("non-marker private output", path.read_text())

    def test_managed_marker_rejects_existing_command_wrong_loader_and_late_receipt(self):
        state, loader, name, terminal = self.marker_fixture()
        with self.assertRaisesRegex(ValueError, "exact PostgreSQL loader"):
            transport.managed_marker(self.target, name, "true", 60, self.cutoff, state, None, lambda: self.arm)
        with self.assertRaisesRegex(ValueError, "do not overwrite"):
            transport.managed_marker(loader, name, "true", 60, self.cutoff, state,
                                     lambda *args, **kwargs: terminal, lambda: self.arm)
        self.assertFalse(list(state.iterdir()))
        now = self.arm

        def request(method, path, *args, **kwargs):
            nonlocal now
            if method == "PUT":
                return 200
            if path.endswith("&$expand=instanceView"):
                now = self.cutoff
                return terminal
            return None

        with self.assertRaisesRegex(ValueError, "no terminal marker before cutoff"):
            transport.managed_marker(loader, name, "true", 60, self.cutoff, state, request, lambda: now)

    def test_managed_marker_rejects_wrong_command_and_invalid_terminal_output(self):
        for replacement, output, error in (
            (True, "P2_POSTGRESQL_REHEARSAL harmless", "exact submitted command"),
            (False, "P2_POSTGRESQL_REHEARSAL harmless\nP2_POSTGRESQL_REHEARSAL replay", "exact terminal success marker"),
        ):
            with self.subTest(replacement=replacement):
                state, loader, name, terminal = self.marker_fixture()
                terminal["properties"]["instanceView"]["output"] = output
                if replacement:
                    terminal["id"] += "-other"

                def request(method, path, *args, **kwargs):
                    if method == "PUT":
                        return 201
                    return terminal if path.endswith("&$expand=instanceView") else None

                with self.assertRaisesRegex(ValueError, error):
                    transport.managed_marker(loader, name, "true", 60, self.cutoff, state, request, lambda: self.arm)

    def test_command_transport_rechecks_cutoff_after_tls_before_sending(self):
        _, _, _, terminal = self.marker_fixture()
        with patch.object(transport.http.client, "HTTPSConnection") as factory, \
             patch.object(transport, "utc", return_value=self.cutoff):
            with self.assertRaisesRegex(ValueError, "no Run Command request was sent"):
                transport.command_request("unused-test-token", "PUT", terminal["id"] + transport.RUN_COMMAND,
                                          1, DISK, self.cutoff, body=b"{}")
        factory.return_value.connect.assert_called_once()
        factory.return_value.request.assert_not_called()
        factory.return_value.close.assert_called_once()

    def test_controller_renews_arm_token_during_a_single_poll_without_another_put(self):
        state, loader, name, terminal = self.marker_fixture()
        now = self.arm
        deadline = now + restart.timedelta(minutes=5)
        requests, tokens = [], []

        def read_token(subscription, timeout):
            self.assertEqual(subscription, DISK)
            tokens.append(f"token-{len(tokens) + 1}")
            return tokens[-1], now + restart.timedelta(seconds=121)

        def send(token, method, path, timeout, request_id, dispatch_by, *, body):
            requests.append((method, token, path))
            if method == "PUT":
                self.assertLessEqual(dispatch_by, deadline)
                return 201
            if not path.endswith("&$expand=instanceView") or token == tokens[0]:
                return None
            return terminal

        def sleep(seconds):
            nonlocal now
            now += restart.timedelta(seconds=seconds)

        controller = transport.RecoveryMarkers(loader, state, now, deadline, read_token=read_token, send=send,
                                               now=lambda: now, sleep=sleep)
        payload, _, _ = controller.marker(name, "true", "P2_POSTGRESQL_REHEARSAL", deadline, 200)
        self.assertEqual(payload, "harmless")
        self.assertEqual([(method, token) for method, token, _ in requests], [
            ("GET", "token-1"), ("PUT", "token-1"), ("GET", "token-1"), ("GET", "token-2"),
        ])

    def test_controller_rejects_bad_scope_prefix_and_cutoff_before_an_arm_call(self):
        state, loader, name, _ = self.marker_fixture()
        deadline = self.arm + restart.timedelta(minutes=3)

        def no_request(*args, **kwargs):
            self.fail("unadmitted marker requested an ARM credential")

        controller = transport.RecoveryMarkers(loader, state, self.arm, deadline, read_token=no_request,
                                               now=lambda: self.arm)
        with self.assertRaisesRegex(ValueError, "outside the original lease"):
            controller.rehearse(name, "true", deadline + restart.timedelta(seconds=1), 60)
        with self.assertRaisesRegex(ValueError, "prefix is not approved"):
            controller.marker(name, "true", "P2_POSTGRESQL_RECOVERY_STARTED", deadline, 60)
        wrong_resource = self.target.replace("-pg17", "-pg18").removesuffix("-source")
        with self.assertRaisesRegex(ValueError, "outside the original loader lane"):
            controller.arm("p2-postgres-arm-" + DISK, "true", deadline, 60, wrong_resource, DISK,
                           self.identity["startedAtUtc"])
        self.assertFalse(list(state.iterdir()))

    def test_controller_applies_30_second_gate_to_rehearsal_and_actual_arm(self):
        for marker in ("rehearsal", "arm"):
            for delay in (30, 30.001):
                with self.subTest(marker=marker, delay=delay):
                    state, loader, name, record = self.marker_fixture()
                    now = self.arm
                    observed = now + restart.timedelta(seconds=delay)
                    lease_end = now + restart.timedelta(hours=6)
                    cutoff = now + restart.timedelta(minutes=3)
                    if marker == "arm":
                        record, name, _ = self.observed_arm(observed)
                    else:
                        output = {"nonce": DISK, "publishedAtUtc": now.isoformat(), "bootId": self.start["eventDataId"]}
                        record["properties"]["instanceView"]["output"] = "P2_POSTGRESQL_REHEARSAL " + json.dumps(output)
                    calls = []

                    def send(token, method, path, *args, **kwargs):
                        nonlocal now
                        calls.append(method)
                        if method == "PUT":
                            return 201
                        if path.endswith("&$expand=instanceView"):
                            now = observed
                            return record
                        return None

                    controller = transport.RecoveryMarkers(
                        loader, state, self.arm - restart.timedelta(hours=1), lease_end,
                        read_token=lambda *_: ("test-token", lease_end), send=send, now=lambda: now,
                    )

                    def run():
                        if marker == "arm":
                            return controller.arm(name, "true", cutoff, 120, self.target, DISK, self.identity["startedAtUtc"])
                        return controller.rehearse(name, "true", cutoff, 120)

                    if delay <= 30:
                        proof = run()
                        self.assertEqual(proof.get("observedTerminalAtUtc", proof.get("receiptAtUtc")), observed.isoformat())
                    else:
                        with self.assertRaisesRegex(ValueError, "30-second gate"):
                            run()
                    self.assertEqual(calls, ["GET", "PUT", "GET"])

    def test_token_readback_uses_bound_subscription_and_utc_expiry(self):
        credential = {"subscription": DISK, "tokenType": "Bearer", "accessToken": "test-token",
                      "expires_on": int(self.cutoff.timestamp()), "expiresOn": "ignored-local-time"}
        with patch.object(transport.subprocess, "run") as az:
            az.return_value = subprocess.CompletedProcess([], 0, json.dumps(credential).encode())
            self.assertEqual(transport.read_arm_token(DISK, 5), ("test-token", self.cutoff))
            command = az.call_args.args[0]
            self.assertEqual(command[command.index("--subscription") + 1], DISK)
            self.assertEqual(command[command.index("--resource-type") + 1], "arm")
            sleeps = []
            az.side_effect = [
                subprocess.TimeoutExpired(command, 5),
                subprocess.TimeoutExpired(command, 5),
                subprocess.CompletedProcess([], 0, json.dumps(credential).encode()),
            ]
            self.assertEqual(transport.read_arm_token(DISK, 5, sleep=sleeps.append), ("test-token", self.cutoff))
            self.assertEqual(sleeps, [1, 2])
            az.side_effect = [subprocess.TimeoutExpired(command, 5)] * 3
            with self.assertRaises(subprocess.TimeoutExpired):
                transport.read_arm_token(DISK, 5, sleep=sleeps.append)
            az.side_effect = None
            credential["subscription"] = self.start["eventDataId"]
            az.return_value = subprocess.CompletedProcess([], 0, json.dumps(credential).encode())
            with self.assertRaisesRegex(ValueError, "does not match the approved subscription"):
                transport.read_arm_token(DISK, 5)

    def test_only_transient_terminal_reads_are_retried_within_the_cutoff(self):
        for error, delay in ((transport.MarkerReadUnavailable(429, "6"), 6),
                             (transport.MarkerReadUnavailable(429, "60"), 12),
                             (ValueError("HTTP 403"), 0)):
            with self.subTest(error=error, delay=delay):
                state, loader, name, terminal = self.marker_fixture()
                now = self.arm
                cutoff = now + restart.timedelta(seconds=12)
                calls, sleeps = [], []

                def request(method, path, *args, **kwargs):
                    calls.append(method)
                    if method == "PUT":
                        return 201
                    if not path.endswith("&$expand=instanceView"):
                        return None
                    if not sleeps:
                        raise error
                    return terminal

                def sleep(seconds):
                    nonlocal now
                    sleeps.append(seconds)
                    now += restart.timedelta(seconds=seconds)

                def run():
                    return transport.managed_marker(loader, name, "true", 60, cutoff, state, request, lambda: now, sleep)

                if 0 < delay < 12:
                    self.assertEqual(run()[1], self.arm + restart.timedelta(seconds=delay))
                    self.assertEqual(calls, ["GET", "PUT", "GET", "GET"])
                else:
                    with self.assertRaisesRegex(ValueError, "before cutoff" if delay else "HTTP 403"):
                        run()
                    self.assertEqual(calls, ["GET", "PUT", "GET"])
                self.assertEqual(sleeps, [delay] if delay else [])

    def test_point_read_retries_only_temporary_failures_within_its_budget(self):
        transient = transport.MarkerReadUnavailable(503, "6")
        denied = ValueError("HTTP 403")
        no_answer = socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided, or not known")
        dns_again = socket.gaierror(socket.EAI_AGAIN, "temporary resolution failure")
        invalid_family = socket.gaierror(socket.EAI_FAMILY, "unsupported address family")
        for replies, elapsed, error in (
            ([transient, TimeoutError("read timed out"), {"id": "/exact"}], [0, 6, 8], None),
            ([transient, transient], [0, 6], transient),
            ([ConnectionResetError(), ConnectionResetError(), {"id": "/exact"}], [0, 1, 3], None),
            ([no_answer, dns_again, {"id": "/exact"}], [0, 1, 3], None),
            ([no_answer] * 4, [0, 1, 3, 7], no_answer),
            ([invalid_family], [0], invalid_family),
            ([denied], [0], denied),
            ([None], [0], None),
        ):
            with self.subTest(replies=replies):
                now = self.arm
                cutoff = now + restart.timedelta(seconds=12)

                def sleep(seconds):
                    nonlocal now
                    now += restart.timedelta(seconds=seconds)

                request = MagicMock(side_effect=replies)
                kwargs = {"now": lambda: now, "sleep": sleep}
                if error is None:
                    self.assertEqual(transport.point_read(request, "token", "/exact", cutoff, **kwargs), replies[-1])
                else:
                    with self.assertRaises(type(error)) as raised:
                        transport.point_read(request, "token", "/exact", cutoff, **kwargs)
                    self.assertIs(raised.exception, error)
                self.assertEqual(request.call_args_list, [
                    call("token", "GET", "/exact", min(8, 12 - offset)) for offset in elapsed
                ])
                self.assertEqual((now - self.arm).total_seconds(), elapsed[-1])

    def test_point_read_does_not_accept_a_result_returned_at_cutoff(self):
        cutoff = self.arm + restart.timedelta(seconds=1)
        with self.assertRaisesRegex(TimeoutError, "approved window"):
            transport.point_read(MagicMock(return_value={"id": "/exact"}), "token", "/exact", cutoff,
                                 now=MagicMock(side_effect=[self.arm, self.arm, cutoff]))

    def test_command_poll_survives_dns_outage_without_extending_other_reads_or_the_cutoff(self):
        command = "/providers/Microsoft.Compute/virtualMachines/loader/runCommands/stage-source"
        poll = command + "?api-version=2024-07-01&$expand=instanceView"
        dns_error = socket.gaierror(socket.EAI_NONAME, "no DNS answer")
        http_error = transport.MarkerReadUnavailable(503, None)
        for path, budget, recovery, after_recovery, expected in (
            (poll, 600, 360, None, None),
            (poll, 350, 360, None, dns_error),
            (poll, 3600, 500, None, dns_error),
            (poll, 600, 360, http_error, http_error),
            (command, 600, 360, None, dns_error),
        ):
            with self.subTest(path=path, budget=budget, recovery=recovery, after_recovery=after_recovery):
                now = self.arm
                cutoff = now + restart.timedelta(seconds=budget)
                calls = []

                def request(token, method, uri, timeout):
                    self.assertEqual((method, uri), ("GET", path))
                    self.assertLessEqual(timeout, (cutoff - now).total_seconds())
                    elapsed = (now - self.arm).total_seconds()
                    calls.append(elapsed)
                    if elapsed < recovery:
                        raise dns_error
                    if after_recovery:
                        raise after_recovery
                    return {"id": command}

                def sleep(seconds):
                    nonlocal now
                    now += restart.timedelta(seconds=seconds)

                if expected is None:
                    self.assertEqual(transport.point_read(request, "token", path, cutoff, now=lambda: now, sleep=sleep),
                                     {"id": command})
                    self.assertGreaterEqual(calls[-1], 360)
                else:
                    with self.assertRaises(type(expected)) as raised:
                        transport.point_read(request, "token", path, cutoff, now=lambda: now, sleep=sleep)
                    self.assertIs(raised.exception, expected)
                    self.assertLess(calls[-1], min(budget, 480 if path == poll else 60))
                    if after_recovery:
                        self.assertEqual(sum(call >= recovery for call in calls), 1)

    def test_point_read_can_survive_a_brief_outage_but_not_poll_the_entire_lease(self):
        for recovers in (True, False):
            with self.subTest(recovers=recovers):
                now = self.arm
                cutoff = now + restart.timedelta(hours=3)
                unavailable = transport.MarkerReadUnavailable(503, None)

                def request(token, method, path, seconds):
                    if recovers and (now - self.arm).total_seconds() >= 48:
                        return {"id": "/exact"}
                    raise unavailable

                def sleep(seconds):
                    nonlocal now
                    now += restart.timedelta(seconds=seconds)

                def read():
                    return transport.point_read(request, "token", "/exact", cutoff, now=lambda: now, sleep=sleep)

                if recovers:
                    self.assertEqual(read(), {"id": "/exact"})
                else:
                    with self.assertRaisesRegex(transport.MarkerReadUnavailable, "HTTP 503"):
                        read()
                self.assertEqual((now - self.arm).total_seconds(), 55)


class PostgresRecoveryLauncherTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.now = launcher.utc("2026-11-28T00:00:00Z")
        self.admission = {"postgresqlMajor": 18, "deadlineUtc": "2026-11-28T05:01:00+00:00",
                          "writerReadyAtUtc": "2026-11-27T18:00:00+00:00"}

    def test_initial_requires_full_reserve_and_equivalent_admission_timestamps(self):
        check = launcher.recovery_window
        self.assertEqual(check(self.admission, "initial", self.root, None, None, None, self.now), 17_160)
        with self.assertRaisesRegex(ValueError, "cannot accommodate"):
            check(self.admission, "initial", self.root, None, None, None, self.now + restart.timedelta(seconds=1))
        clean = dict(self.admission, deadlineUtc="2026-11-28T05:01:00Z", writerReadyAtUtc="2026-11-27T18:00:00Z")
        self.assertEqual(launcher.normalized_admission(clean), launcher.normalized_admission(self.admission))

    def test_resume_requires_linked_arm_boot_and_original_fault_window(self):
        armed = self.root / "recovery-arm.json"
        armed.write_text(json.dumps({"startedAtUtc": "2026-11-27T23:00:00Z", "restartResourceId": "target",
                                     "before": {"loaderBootId": "old-boot"}}))
        receipt = self.root / "restart.json"
        receipt.write_text(json.dumps({"recoveryArmSha256": launcher.digest(armed), "activityCorrelationId": DISK,
                                       "events": [{"operationName": launcher.ACTION, "status": "Started",
                                                   "resourceId": "target", "correlationId": DISK,
                                                   "eventTimestamp": "2026-11-27T23:55:00Z"}]}))
        sha = launcher.digest(receipt)
        check = launcher.recovery_window
        self.assertGreater(check(self.admission, "resume", self.root, receipt, sha, "new-boot", self.now), 0)
        with self.assertRaisesRegex(ValueError, "loader boot"):
            check(self.admission, "resume", self.root, receipt, sha, "old-boot", self.now)
        with self.assertRaisesRegex(ValueError, "outside the original"):
            check(self.admission, "resume", self.root, receipt, sha, "new-boot", self.now + restart.timedelta(minutes=10))
        pg17 = dict(self.admission, postgresqlMajor=17)
        prior = self.root / "recovery-initial"
        prior.mkdir()
        interrupted = prior / "interrupted.json"
        interrupted.write_text("{}")
        terminal = prior / "process-completed.json"
        terminal.write_text(json.dumps({"proofSha256": launcher.digest(interrupted), "exitCode": 1}))
        with self.assertRaisesRegex(ValueError, "linked exit-zero"):
            check(pg17, "resume", self.root, receipt, sha, "old-boot", self.now)
        terminal.write_text(json.dumps({"proofSha256": launcher.digest(interrupted), "exitCode": 0}))
        self.assertGreater(check(pg17, "resume", self.root, receipt, sha, "old-boot", self.now), 0)
        armed.write_text("{}")
        with self.assertRaisesRegex(ValueError, "does not bind"):
            check(pg17, "resume", self.root, receipt, sha, "old-boot", self.now)

    def prepare_fixture(self):
        fixture = self.root / "fixture"
        fixture.mkdir()
        receipt = self.root / "fixture-receipt.json"
        receipt.write_text(json.dumps({"fixtureDiskUUID": DISK}))
        self.admission["fixtureReceiptSha256"] = launcher.digest(receipt)
        device = MagicMock(spec=Path)
        device.__str__.return_value = "/dev/sdc"
        device.stat.return_value = SimpleNamespace(st_mode=stat.S_IFBLK, st_rdev=os.makedev(8, 32))
        lun = MagicMock(spec=Path)
        lun.resolve.return_value = device
        self.enterContext(patch.multiple(launcher, ROOT=self.root, FIXTURE=fixture, FIXTURE_LUN=lun))
        properties = {"What": f"/dev/disk/by-uuid/{DISK}", "Where": str(fixture), "Type": "ext4",
                      "Options": "ro,noload,nosuid,nodev"}
        self.fixture_state = self.enterContext(patch.object(launcher, "state", side_effect=lambda _, key: properties[key]))
        self.blkid = self.enterContext(patch.object(launcher.subprocess, "check_output", return_value=DISK + "\n"))
        self.commands = self.enterContext(patch.object(launcher.subprocess, "run"))
        self.probe = ["findmnt", "-rn", "-o", "MAJ:MIN,FSTYPE,OPTIONS", "--mountpoint", str(fixture)]

    def test_pg18_resume_starts_only_the_original_missing_mount_and_verifies_it(self):
        self.prepare_fixture()
        missing = subprocess.CompletedProcess(self.probe, 1, "", "")
        mounted = subprocess.CompletedProcess(self.probe, 0, "8:32 ext4 ro,nosuid,nodev,relatime\n", "")
        self.commands.side_effect = [missing, missing, None, mounted, mounted]
        with self.assertRaisesRegex(ValueError, "not mounted read-only"):
            launcher.pg18_fixture(self.admission, restore=False)
        launcher.pg18_fixture(self.admission, restore=True)
        launcher.pg18_fixture(self.admission, restore=True)
        check = call(self.probe, capture_output=True, text=True, timeout=5)
        self.assertEqual(self.commands.call_args_list, [
            check, check, call(["systemctl", "start", launcher.FIXTURE_UNIT], check=True, timeout=30), check, check,
        ])

    def test_pg18_resume_rejects_foreign_or_writable_fixture_without_starting_a_mount(self):
        self.prepare_fixture()
        self.blkid.return_value = DISK[:-1] + "2\n"
        with self.assertRaisesRegex(ValueError, "original LUN 0"):
            launcher.pg18_fixture(self.admission, restore=True)
        self.commands.assert_not_called()
        self.blkid.return_value = DISK + "\n"
        for mount in ("8:48 ext4 ro,nosuid,nodev\n", "8:32 ext4 rw,nosuid,nodev\n"):
            with self.subTest(mount=mount):
                self.commands.reset_mock()
                self.commands.return_value = subprocess.CompletedProcess(self.probe, 0, mount, "")
                with self.assertRaisesRegex(ValueError, "not mounted read-only"):
                    launcher.pg18_fixture(self.admission, restore=True)
                self.commands.assert_called_once_with(self.probe, capture_output=True, text=True, timeout=5)
        self.fixture_state.assert_not_called()

    def test_pg18_resume_does_not_start_a_changed_mount_unit(self):
        self.prepare_fixture()
        self.commands.return_value = subprocess.CompletedProcess(self.probe, 1, "", "")
        self.fixture_state.side_effect = None
        self.fixture_state.return_value = "/dev/sdd"
        with self.assertRaisesRegex(ValueError, "mount unit differs"):
            launcher.pg18_fixture(self.admission, restore=True)
        self.commands.assert_called_once_with(self.probe, capture_output=True, text=True, timeout=5)

    def test_process_claim_prevents_replay_after_failure(self):
        claim = self.root / "resume-claimed"
        exit_error = subprocess.CalledProcessError(1, ["qualification.test"])

        def process(*args, **kwargs):
            self.assertEqual(claim.read_text(), "test-invocation\n")
            self.assertEqual(claim.stat().st_mode & 0o777, 0o600)
            self.assertEqual(kwargs["env"]["AGEFREIGHTER_HORIZON_P2_POSTGRES_RECOVERY_PHASE"], "resume")
            raise exit_error

        with patch.dict(launcher.os.environ, {"INVOCATION_ID": "test-invocation"}), \
             patch.object(launcher, "state", return_value="test-invocation"), \
             patch.object(launcher.subprocess, "run", side_effect=process) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                launcher.run("resume", "a" * 64, "unit", claim, 1000)
            with self.assertRaises(FileExistsError):
                launcher.run("resume", "a" * 64, "unit", claim, 1000)
        run.assert_called_once()
        with patch.object(launcher, "preflight") as preflight:
            with self.assertRaisesRegex(ValueError, "refusing to replay"):
                launcher.start("resume", "a" * 64, "unit", claim, self.root / "resume.log")
        preflight.assert_not_called()

    def test_exit_zero_alone_cannot_mark_recovery_passed(self):
        run_dir = self.root / "recovery-resume"
        run_dir.mkdir()
        receipt = run_dir / "process-completed.json"
        proof = run_dir / "recovery-suite.json"
        with patch.dict(launcher.os.environ, {"INVOCATION_ID": "test-invocation"}), \
             patch.object(launcher, "state", return_value="test-invocation"), \
             patch.object(launcher, "RESULTS", self.root), patch.object(launcher.subprocess, "run"):
            with self.assertRaises(FileNotFoundError):
                launcher.run("resume", "a" * 64, "unit", self.root / "missing-proof-claim", 1000)
            self.assertFalse(receipt.exists())
            proof.write_text('{"jobId":"original-job","sourceAfterSha256":"test"}')
            launcher.run("resume", "a" * 64, "unit", self.root / "valid-proof-claim", 1000)
        launcher.verify_process(receipt, proof, "proofSha256")


class PostgresBundleTest(unittest.TestCase):
    def setUp(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = work / "incoming"
        self.source.mkdir()
        self.out = work / "bundle"
        packages = self.out / "runtime" / "docker-packages"
        packages.mkdir(parents=True)
        (packages / "docker.io_28.2.2_amd64.deb").write_bytes(b"synthetic package")
        (packages.parent / "postgres.tar").write_bytes(b"synthetic archive")
        for dataset, (root, vertices, edges) in bundle.FIXTURES.items():
            path = self.source / f"csv-{dataset}"
            path.mkdir()
            tables = []
            for name, kind, rows in (("Products", "node", vertices), ("Supplies", "edge", edges)):
                data = f"{dataset}-{name}\n".encode()
                filename = f"{name}.csv"
                (path / filename).write_bytes(data)
                tables.append({
                    "name": name, "kind": kind, "rows": rows, "csv": filename,
                    "csvSha256": hashlib.sha256(data).hexdigest(),
                    "columns": ["source_key", "properties"], "types": {"source_key": "int64", "properties": "string[]"},
                })
            (path / "portable-manifest.json").write_text(json.dumps({
                "version": 1, "fixtureRoot": root, "plan": {"phase": "p2"}, "tables": tables,
            }))
            expected = {
                "source": "fixture", "fixtureRootSha256": root, "recordCount": vertices + edges,
                "rootSha256": bundle.BASE_DIGEST if dataset == "base" else "9" * 64, "leaves": [{}],
            }
            (path / "canonical-verification.json").write_text(json.dumps({
                "outcome": "pass", "expected": expected, "actual": {**expected, "source": "csv"},
            }))

    def test_handoff_binds_disk_lane_and_runtime(self):
        bundle.copy_fixtures(self.source, self.out)
        sha = bundle.seal(self.out, "17", DISK)
        bundle.verify(self.out, "17", DISK, sha)
        for major, disk in (("18", DISK), ("17", DISK[:-1] + "2")):
            with self.assertRaisesRegex(ValueError, "payload or lane"):
                bundle.verify(self.out, major, disk, sha)
        (self.out / "runtime/postgres.tar").write_bytes(b"changed archive")
        with self.assertRaisesRegex(ValueError, "payload or lane"):
            bundle.verify(self.out, "17", DISK, sha)
        (self.out / bundle.RECEIPT).write_text("{}")
        with self.assertRaisesRegex(ValueError, "independently supplied"):
            bundle.verify(self.out, "17", DISK, sha)

    def test_refuses_changed_fixture_even_before_receipt_is_sealed(self):
        bundle.copy_fixtures(self.source, self.out)
        (self.out / "fixtures/upsert/Products.csv").write_bytes(b"changed delta")
        with self.assertRaisesRegex(ValueError, "portable fixture file changed"):
            bundle.seal(self.out, "18", DISK)
        self.assertFalse((self.out / bundle.RECEIPT).exists())

    def test_retry_cannot_verify_a_bundle_from_another_wave(self):
        bundle.copy_fixtures(self.source, self.out)
        wave = "20261201-w02"
        sha = bundle.seal(self.out, "18", DISK, wave=wave)
        bundle.verify(self.out, "18", DISK, sha, wave=wave)
        with self.assertRaisesRegex(ValueError, "payload or lane"):
            bundle.verify(self.out, "18", DISK, sha)

    def test_pins_local_image_for_both_docker_storage_backends(self):
        for image in (bundle.MANIFEST, bundle.IMAGE):
            self.assertEqual(bundle.pinned_image_id(f"{image} linux/amd64\n"), image)
        for image in (
            f"{bundle.INDEX} linux/amd64", f"{bundle.MANIFEST} linux/arm64",
            f"{bundle.IMAGE} linux/amd64 extra", "",
        ):
            with self.assertRaisesRegex(ValueError, "differs from the pinned"):
                bundle.pinned_image_id(image)

    def test_rejects_artifacts_outside_the_admitted_layout(self):
        path = self.source / "csv-append/Products.csv"
        path.unlink()
        path.symlink_to(self.source / "csv-base/Products.csv")
        with self.assertRaisesRegex(ValueError, "regular bundle file"):
            bundle.copy_fixtures(self.source, self.out)

    def test_seed_does_not_publish_after_partial_copy(self):
        bundle.copy_fixtures(self.source, self.out)
        bundle.seal(self.out, "18", DISK)
        evidence = self.out.parent / "seed.json"
        responses = ["170006", "", "", "", "COPY 15999999"]
        with patch.object(seed, "sql", side_effect=responses) as sql:
            with self.assertRaisesRegex(ValueError, "COPY or source row count differs"):
                seed.seed(self.out, evidence)
        self.assertIn('"source_key" bigint PRIMARY KEY,"properties" jsonb', sql.call_args_list[3].args[0])
        self.assertIn("HEADER MATCH", sql.call_args_list[4].args[0])
        self.assertFalse(evidence.exists())

    def test_cloud_config_requires_a_public_ca_and_binds_the_exact_loader(self):
        key, ca, output = (self.out.parent / file for file in ("ca.key", "ca.crt", "cloud-init"))
        subprocess.run(
            ["openssl", "req", "-x509", "-nodes", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
             "-subj", "/CN=P2 local test CA", "-days", "1", "-keyout", str(key), "-out", str(ca),
             "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        with self.assertRaisesRegex(ValueError, "public CA certificate"):
            source.render("18", "10.86.1.4", DISK, "a" * 64, key, output)
        with self.assertRaisesRegex(ValueError, "tiny subnet"):
            source.render("18", "10.86.2.4", DISK, "a" * 64, ca, output)
        source.render("18", "10.86.1.4", DISK, "a" * 64, ca, output)
        header, body = output.read_text().split("\n", 1)
        config = json.loads(body)
        self.assertEqual(header, "#cloud-config")
        self.assertEqual(config["runcmd"][0][2:], ["18", "10.86.1.4", DISK, "a" * 64])
        self.assertEqual(config["write_files"][-1]["content"], ca.read_text())
        self.assertNotIn(key.read_text(), body)
        retry_output = output.with_name("retry-cloud-init")
        with self.assertRaisesRegex(ValueError, "reviewed PostgreSQL wave"):
            source.render("18", "10.86.1.4", DISK, "a" * 64, ca, retry_output, wave="20261201-w00")
        source.render("18", "10.86.1.4", DISK, "a" * 64, ca, retry_output, wave="20261201-w02")
        retry = json.loads(retry_output.read_text().split("\n", 1)[1])
        self.assertEqual(retry["runcmd"][0], [*config["runcmd"][0], "20261201-w02"])

    def test_pins_only_the_certificate_from_the_matching_source_boot(self):
        body = b"synthetic DER"
        sha = "a" * 64
        cert = hashlib.sha256(body).hexdigest()
        line = f"P2_POSTGRESQL_SOURCE_READY pg18 {sha} {cert}\n"
        output = self.out.parent / "source.crt"
        with patch.object(trust, "fetch_certificate", return_value=body) as fetch:
            for log, major in (
                (line, "17"),
                (line + line.replace(cert, "b" * 64), "18"),
                (line + f"P2_POSTGRESQL_SOURCE_FAILED pg18 {sha} line=5\n", "18"),
            ):
                with self.assertRaises(ValueError):
                    trust.pin(log, major, sha, output)
            fetch.assert_not_called()
            self.assertEqual(trust.pin(line + line, "18", sha, output), cert)
            fetch.assert_called_once_with("10.86.2.20")
        self.assertIn("BEGIN CERTIFICATE", output.read_text())
        with patch.object(trust, "fetch_certificate", return_value=b"different DER"):
            with self.assertRaisesRegex(ValueError, "did not match boot diagnostics"):
                trust.pin(line, "18", sha, self.out.parent / "rejected.crt")
        self.assertFalse((self.out.parent / "rejected.crt").exists())


if __name__ == "__main__":
    unittest.main()
