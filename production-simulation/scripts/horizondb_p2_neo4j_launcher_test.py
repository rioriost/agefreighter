import base64
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import ssl
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("neo4j_clean", Path(__file__).with_name("run-horizondb-p2-neo4j-clean.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

reboot_spec = importlib.util.spec_from_file_location("neo4j_reboot", Path(__file__).with_name("run-horizondb-p2-neo4j-reboot.py"))
reboot = importlib.util.module_from_spec(reboot_spec)
reboot_spec.loader.exec_module(reboot)

trust_spec = importlib.util.spec_from_file_location("neo4j_trust", Path(__file__).with_name("horizondb-p2-neo4j44-trust.py"))
trust = importlib.util.module_from_spec(trust_spec)
trust_spec.loader.exec_module(trust)

writer_spec = importlib.util.spec_from_file_location("neo4j_writer", Path(__file__).with_name("horizondb-p2-neo4j44-writer-guest.py"))
guest_writer = importlib.util.module_from_spec(writer_spec)
writer_spec.loader.exec_module(guest_writer)

before_spec = importlib.util.spec_from_file_location("neo4j_before", Path(__file__).with_name("horizondb-p2-neo4j44-source-before.py"))
guest_before = importlib.util.module_from_spec(before_spec)
before_spec.loader.exec_module(guest_before)

evidence_spec = importlib.util.spec_from_file_location("neo4j_evidence", Path(__file__).with_name("horizondb-p2-neo4j44-clean-evidence.py"))
guest_evidence = importlib.util.module_from_spec(evidence_spec)
evidence_spec.loader.exec_module(guest_evidence)

SOURCE_SHA, WRITER_SHA, BEFORE_SHA = "a" * 64, "b" * 64, "c" * 64
RECOVERY_SHA = "d" * 64
INVOCATION = "f" * 32


class Neo4jSourceTrustTest(unittest.TestCase):
    def test_boot_certificate_is_bound_to_lane_lease_and_original_digest(self):
        lease = "00000000-0000-0000-0000-000000000001"
        der = b"example DER bytes"
        digest = hashlib.sha256(der).hexdigest()
        encoded = base64.b64encode(der).decode()
        prefix = f"P2_NEO4J44_SOURCE_TLS pg17 {lease} {SOURCE_SHA}"
        marker = f"{prefix} {digest} {encoded}\n"
        self.assertEqual(trust.certificate(marker * 2, "17", lease, SOURCE_SHA), (der, digest))
        for log, major, handoff, message in (
            (marker, "18", SOURCE_SHA, "unambiguous"),
            (marker, "17", WRITER_SHA, "unambiguous"),
            (marker + f"{prefix} {WRITER_SHA} {encoded}\n", "17", SOURCE_SHA, "unambiguous"),
            (f"{prefix} {WRITER_SHA} {encoded}\n", "17", SOURCE_SHA, "fingerprint"),
        ):
            with self.subTest(log=log, major=major, handoff=handoff), self.assertRaisesRegex(ValueError, message):
                trust.certificate(log, major, lease, handoff)

    def test_scoped_trust_rejects_replaced_or_extended_root(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "source.pem"
        der = b"example DER bytes"
        pem = ssl.DER_cert_to_PEM_cert(der)
        original = hashlib.sha256(der).hexdigest()
        with patch("horizondb_p2_launcher.require_private_file"):
            root.write_text(pem)
            self.assertEqual(launcher.source_tls_env(root, original)["SSL_CERT_FILE"], str(root))
            for value in (ssl.DER_cert_to_PEM_cert(b"other cert"), pem * 2):
                root.write_text(value)
                with self.assertRaises((ValueError, ssl.SSLError)):
                    launcher.source_tls_env(root, original)


class Neo4jSourceBeforeTest(unittest.TestCase):
    def test_guest_runs_only_full_source_proof_with_original_fixture_and_ca(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        staging, tools = root / "staging", root / "tools"
        staging.mkdir()
        tools.mkdir()
        source, fixture, boot, ca = root / "admission.json", root / "fixture.json", root / "boot.json", staging / "ca.pem"
        fixture_disk = root / "fixture-disk"
        fixture_disk.touch()
        output, log = root / "before", root / "before.log"
        start = datetime(2026, 12, 1, 23, 30, tzinfo=timezone.utc)
        now = start + timedelta(hours=2)
        loader = f"afhp2-{guest_before.WAVE}-neo4j44-pg18"
        identity = {"name": loader, "resourceId": "/test/" + loader, "vmId": "loader-physical-uuid"}
        portable = {name: SOURCE_SHA for name in guest_before.DATASETS}
        prepared = (start + timedelta(minutes=5)).isoformat()
        pinned_fixture = staging / "source-fixture.json"
        pinned_fixture.write_bytes(guest_before.json_bytes({"preparedAtUtc": prepared, "portableManifestSha256": portable}))
        fixture.write_bytes(guest_before.json_bytes({"preparedAtUtc": prepared, "datasets": {
            mode: {"raw": values[2], "portableSha256": portable[mode]} for mode, values in guest_before.DATASETS.items()
        }}))
        binary, trust_tool = tools / "qualification.test", tools / "horizondb-p2-neo4j44-trust.py"
        binary.write_bytes(b"pinned Linux executable")
        trust_tool.write_bytes(b"pinned certificate verifier")
        der = b"example DER bytes"
        fingerprint = hashlib.sha256(der).hexdigest()
        bindings = {"format": guest_before.HANDOFF, "phase": "booted", "sourceParityVerified": False, "major": 18,
                    "leaseId": "00000000-0000-0000-0000-000000000018", "sourceIPv4": "10.86.2.52", "loaderId": identity["resourceId"],
                    "loaderVmId": identity["vmId"], "startedAtUtc": start.isoformat(), "observedAtUtc": (now - timedelta(minutes=1)).isoformat(),
                    "deadlineUtc": (start + timedelta(hours=16)).isoformat(), "sourceStoreSha256": WRITER_SHA, "sourceTlsMarker": "public",
                    "sourceCertificateSha256": fingerprint, "qualificationSha256": guest_before.sha(binary),
                    "sourceTrustSha256": guest_before.sha(trust_tool), "guardConfigSha256": SOURCE_SHA,
                    "fixtureReceiptSha256": guest_before.sha(fixture), "sourceFixtureSha256": guest_before.sha(pinned_fixture)}
        boot.write_bytes(guest_before.json_bytes(bindings))
        for path in (boot, fixture, pinned_fixture, trust_tool):
            path.chmod(0o600)
        binary.chmod(0o700)

        lstat = Path.lstat

        def root_owned(path):
            return SimpleNamespace(st_mode=lstat(path).st_mode, st_uid=0)

        def trust_pin(marker, major, lease, disk_sha, destination):
            self.assertEqual((marker, major, lease, disk_sha, destination),
                             ("public", "18", bindings["leaseId"], WRITER_SHA, ca))
            ca.write_text(ssl.DER_cert_to_PEM_cert(der))
            ca.chmod(0o600)
            return fingerprint

        def qualify(args, *, cwd, env, **_kwargs):
            self.assertEqual((cwd, args[0]), (root, str(binary)))
            self.assertIn("-test.run=^TestHorizonDBP2Neo4jSource$", args)
            self.assertEqual(env["AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_PHASE"], "before")
            self.assertEqual(env["SSL_CERT_FILE"], str(ca))
            self.assertEqual(source.read_bytes(), guest_before.admission(bindings))
            output.mkdir()
            manifests = {mode: {"version": 1, "source": "neo4j", "rangeRows": 100_000,
                                "canonicalVersion": "agefreighter-production-simulation-v1",
                                "fixtureRootSha256": raw, "rootSha256": digest, "recordCount": rows, "leaves": [{}] * ranges}
                         for mode, (rows, ranges, raw, digest) in guest_before.DATASETS.items()}
            (output / "receipt.json").write_bytes(guest_before.json_bytes({
                "version": "4.4.48", "admissionSha256": guest_before.sha(source), "certificateSha256": fingerprint,
                "startedAtUtc": (now - timedelta(seconds=2)).isoformat(), "finishedAtUtc": (now - timedelta(seconds=1)).isoformat(),
                "datasets": manifests,
            }))
            (output / "receipt.json").chmod(0o600)

        with patch.multiple(guest_before, ROOT=root, TOOLS=tools, BOOT=boot, FIXTURE=fixture, FIXTURE_DISK=fixture_disk, STAGING=staging,
                            SOURCE=source, CA=ca, OUTPUT=output, LOG=log), \
             patch.object(guest_before.socket, "gethostname", return_value=loader), \
             patch.object(Path, "lstat", root_owned), \
             patch.object(guest_before.runpy, "run_path", return_value={"pin": trust_pin}), \
             patch.object(guest_before.subprocess, "check_output", return_value=f"{fixture_disk.resolve()} ro,nosuid\n") as mount, \
             patch.object(guest_before.subprocess, "run", side_effect=qualify) as scan:
            def verify():
                return guest_before.guest(guest_before.sha(boot), now=lambda: now, inspect=lambda: identity)

            fixture_raw = fixture.read_bytes()
            fixture.write_bytes(fixture_raw + b" ")
            with self.assertRaisesRegex(ValueError, "independent readback"):
                verify()
            fixture.write_bytes(fixture_raw)
            trust_tool.chmod(0o644)
            with self.assertRaisesRegex(ValueError, r"trust\.py must be a root-owned regular file with mode 0600"):
                verify()
            trust_tool.chmod(0o600)
            mount.return_value = "/dev/not-the-original ro,nosuid\n"
            with self.assertRaisesRegex(ValueError, "original LUN 0"):
                verify()
            scan.assert_not_called()
            mount.return_value = f"{fixture_disk.resolve()} ro,nosuid\n"
            result = verify()
            self.assertEqual(result["sourceBeforeSha256"], guest_before.sha(output / "receipt.json"))
            self.assertEqual(result["datasets"]["append"]["rows"], 560_000)
            self.assertEqual(result["datasets"]["base"]["ranges"], 561)
            with self.assertRaisesRegex(ValueError, "do not replay"):
                verify()
            scan.assert_called_once()


class Neo4jPrivateWriterTest(unittest.TestCase):
    def test_guest_requires_tls_sql_and_exclusive_resolution_before_recording_readiness(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hosts, proof_path, probe = (root / name for name in ("hosts", "proof.json", "probe"))
        original = b"127.0.0.1 localhost\n\n# keep original trailing newline\n"
        hosts.write_bytes(original)
        hosts.chmod(0o644)
        probe.write_bytes(b"test probe")
        loader = "afhp2-20261202-w01-neo4j44-pg18"
        host, address = loader + ".rw.scope.japaneast.horizondb.azure.com", "10.86.1.12"
        sub = "00000000-0000-0000-0000-000000000001"
        scope = f"/subscriptions/{sub}/resourceGroups/rg-agefreighter-horizon-p2-20261202-w01-neo4j44-pg18/providers/"
        source_id = {"vmId": sub, "name": loader, "subscriptionId": sub,
                     "resourceId": scope + "Microsoft.Compute/virtualMachines/" + loader}
        now = launcher.utc("2026-12-01T22:30:00Z")
        ids = dict.fromkeys(guest_writer.IDENTITY, sub)
        control = {
            **ids, "probeSha256": hashlib.sha256(probe.read_bytes()).hexdigest(), "loaderId": source_id["resourceId"],
            "loaderVmId": sub, "writerId": scope + "Microsoft.HorizonDb/clusters/" + loader, "format": guest_writer.READY,
            "waveId": guest_writer.WAVE, "major": 18, "leaseId": sub, "preparedSha256": SOURCE_SHA, "enrollmentSha256": WRITER_SHA,
            "writerSetupSha256": "f" * 64,
            "sqlReady": False, "writerHost": host, "writerPrivateIPv4": address, "observedAtUtc": now.isoformat(),
            "startedAtUtc": (now - timedelta(hours=5)).isoformat(), "deadlineUtc": (now + timedelta(hours=11)).isoformat(),
        }
        sql = {**ids, "writerPrivateIPv4": address, "host": host, "version": "18.6", "age": "1.8.0",
               "tlsVersion": 772, "writerTlsVerified": True, "tokenExpiresAtUtc": (now + timedelta(hours=12)).isoformat()}
        self.enterContext(patch.multiple(guest_writer, HOSTS=hosts, SQL=proof_path, PROBE=probe))
        self.enterContext(patch.object(guest_writer, "require_private_file"))
        self.enterContext(patch.object(guest_writer, "checked_json", return_value=control))
        self.enterContext(patch.object(guest_writer.socket, "gethostname", return_value=loader))

        def admitted(addresses):
            def execute(args, **_):
                self.assertEqual(args[2], host)
                self.assertEqual(args[-1], address)
                self.assertEqual(hosts.read_bytes(), original)
                return guest_writer.MARKER + json.dumps(sql) + "\n"

            return guest_writer.guest(WRITER_SHA, now=lambda: now, inspect=lambda: source_id, run=execute,
                                      lookup=lambda _host: addresses)

        sql["age"] = "1.7.0"
        with self.assertRaisesRegex(ValueError, "endpoint, identity, PostgreSQL, AGE or TLS"):
            admitted({address})
        sql["age"] = "1.8.0"
        with self.assertRaisesRegex(ValueError, "does not resolve exclusively"):
            admitted({address, "198.51.100.35"})
        self.assertEqual(hosts.read_bytes(), original)
        self.assertFalse(proof_path.exists())
        digest = admitted({address})
        self.assertEqual(digest, hashlib.sha256(proof_path.read_bytes()).hexdigest())
        self.assertEqual(hosts.read_bytes(), original + f"{address} {host} # agefreighter-p2-neo4j44\n".encode())
        with self.assertRaisesRegex(ValueError, "do not replay"):
            admitted({address})

    def test_hosts_refuses_an_existing_writer_alias(self):
        host = "afhp2-20261202-w01-neo4j44-pg17.rw.scope.japaneast.horizondb.azure.com"
        existing = f"10.86.1.22 spare {host.upper()}. # was manually pinned\n".encode()
        with self.assertRaisesRegex(ValueError, "already occurs"):
            guest_writer.appended_hosts(existing, host, "10.86.1.23")


class Neo4jCleanLauncherTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            launcher, ROOT=root, LAUNCH=root / "intent.json", RUN=root / "claimed.json",
            LOG=root / "clean.log", RESULTS=root / "results", AFTER=root / "after" / "receipt.json",
            BEFORE=root / "before.json", SOURCE=root / "source.json", SOURCE_CA=root / "source.pem",
            RECOVERY=root / "recovery-admission.json", RECOVERY_RESULTS=root / "recovery-results",
            RECOVERY_AFTER=root / "recovery-after" / "receipt.json",
            TARGET_RECOVERY=root / "target-admission.json", TARGET_RESULTS=root / "target-results",
            TARGET_AFTER=root / "target-after" / "receipt.json",
            SOURCE_RECOVERY=root / "source-recovery-admission.json", SOURCE_RESULTS=root / "source-recovery-results",
            SOURCE_AFTER=root / "source-recovery-after" / "receipt.json",
            DROPIN=root / "needrestart.conf", BINARY=root / "qualification.test",
        ))
        self.now = launcher.utc("2026-12-01T04:00:00Z")
        self.enterContext(patch.object(launcher, "now", return_value=self.now))
        self.host = "afhp2-20261201-w01-neo4j44-pg17"
        self.enterContext(patch.object(launcher.socket, "gethostname", return_value=self.host))
        self.lease = {
            "waveId": "20261201-w01", "source": "neo4j44", "postgresqlMajor": 17,
            "startedAtUtc": "2026-12-01T00:00:00Z", "deadlineUtc": "2026-12-02T00:00:00Z",
        }

    def test_exact_loader_and_30_second_systemd_handoff(self):
        deadline = launcher.utc(self.lease["deadlineUtc"])
        systemd_start = deadline - launcher.SUITE_WINDOW - timedelta(seconds=30)
        self.assertEqual(launcher.lease_window(self.lease, self.host, systemd_start, True), deadline)
        with self.assertRaisesRegex(ValueError, "cannot accommodate"):
            launcher.lease_window(self.lease, self.host, systemd_start + timedelta(microseconds=1), True)
        self.assertEqual(launcher.lease_window(self.lease, self.host, deadline - launcher.SUITE_WINDOW, False), deadline)
        with self.assertRaisesRegex(ValueError, "exact admitted Neo4j loader"):
            launcher.lease_window(self.lease, self.host + "-source", systemd_start, True)

    def test_short_clean_window_admits_only_the_exact_16_hour_pair(self):
        source = {**self.lease, "waveId": "20261202-w01", "sourceIPv4": "10.86.2.36",
                  "startedAtUtc": "2026-12-02T00:00:00Z", "deadlineUtc": "2026-12-02T16:00:00Z"}
        writer = {"cleanProfile": launcher.SHORT_CLEAN_PROFILE}
        deadline = launcher.utc(source["deadlineUtc"])
        start = deadline - launcher.SHORT_SUITE_WINDOW - timedelta(seconds=30)
        host = "afhp2-20261202-w01-neo4j44-pg17"
        window = launcher.clean_window(source, writer, False)
        self.assertEqual(launcher.lease_window(source, host, start, True, window=window), deadline)
        with self.assertRaisesRegex(ValueError, "cannot accommodate"):
            launcher.lease_window(source, host, start + timedelta(microseconds=1), True, window=window)
        for recovery in (False, True):
            with self.assertRaisesRegex(ValueError, "restricted"):
                launcher.clean_window(source, {}, recovery)
        for invalid, recovery in (
            (source, True),
            ({**source, "sourceIPv4": "10.86.2.52"}, False),
            ({**source, "deadlineUtc": "2026-12-02T16:00:01Z"}, False),
            ({**source, "source": "neo4j526"}, False),
        ):
            with self.subTest(invalid=invalid, recovery=recovery), self.assertRaisesRegex(ValueError, "restricted"):
                launcher.clean_window(invalid, writer, recovery)

    def test_exact_clean_writer_requires_only_the_admitted_private_resolution(self):
        loader = "afhp2-20261202-w01-neo4j44-pg17"
        host = loader + ".rw.testid.japaneast.horizondb.azure.com"
        writer = {"writerHost": host, "writerPrivateIPv4": "10.86.1.12"}
        with patch.object(launcher.subprocess, "check_output", return_value="10.86.1.12 STREAM\n10.86.1.12 DGRAM\n") as lookup:
            launcher.require_private_writer(writer, loader)
            lookup.assert_called_once_with(["getent", "ahosts", host], text=True, timeout=5)
        with patch.object(launcher.subprocess, "check_output", return_value="10.86.1.12 STREAM\n10.86.1.13 STREAM\n"):
            with self.assertRaisesRegex(ValueError, "only to its admitted private endpoint"):
                launcher.require_private_writer(writer, loader)
        with self.assertRaisesRegex(ValueError, "exact loader"):
            launcher.require_private_writer({**writer, "writerHost": host.replace("pg17", "pg18")}, loader)

    def test_private_writer_admission_requires_its_terminal_sql_receipt(self):
        source = {**self.lease, "leaseId": "00000000-0000-0000-0000-000000000017"}
        writer = {"writerHost": "host", "writerPrivateIPv4": "10.86.1.12",
                  "identityClientId": "00000000-0000-0000-0000-000000000001", "writerReadyAtUtc": self.now.isoformat()}
        with self.assertRaisesRegex(ValueError, "independently observed"):
            launcher.require_private_sql(source, writer, self.now)
        writer["writerSqlSha256"] = WRITER_SHA
        proof = {**writer, "host": writer["writerHost"], "leaseId": source["leaseId"], "writerTlsVerified": True,
                 "tokenExpiresAtUtc": "2026-12-02T00:05:00Z", "loaderVmId": "00000000-0000-0000-0000-000000000042"}
        writer["loaderVmId"] = proof["loaderVmId"]
        with patch.object(launcher, "checked_json", return_value=proof) as read:
            launcher.require_private_sql(source, writer, self.now)
            read.assert_called_once_with(launcher.PRIVATE_SQL, WRITER_SHA)
            proof["writerPrivateIPv4"] = "10.86.1.13"
            with self.assertRaisesRegex(ValueError, "original lane or lease"):
                launcher.require_private_sql(source, writer, self.now)

    def test_exact_clean_loader_rejects_replaced_vm_at_same_address(self):
        loader = "afhp2-20261202-w01-neo4j44-pg17"
        sub, vm = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000042"
        writer = {"subscriptionId": sub, "loaderVmId": vm}
        metadata = {"vmId": vm, "name": loader, "resourceId": (
            f"/subscriptions/{sub}/resourceGroups/rg-agefreighter-horizon-p2-20261202-w01-neo4j44-pg17"
            f"/providers/Microsoft.Compute/virtualMachines/{loader}"
        )}
        with patch.object(launcher, "instance_metadata", return_value=metadata):
            launcher.require_original_loader(writer, loader)
            metadata["vmId"] = sub
            with self.assertRaisesRegex(ValueError, "original loader"):
                launcher.require_original_loader(writer, loader)

    def test_start_durably_claims_the_attempt_before_systemd_and_does_not_replay(self):
        def start(command, **kwargs):
            self.assertEqual(launcher.read(launcher.LAUNCH)["migrationAdmissionSha256"], WRITER_SHA)
            self.assertEqual(launcher.DROPIN.read_text(), launcher.RULE)
            self.assertIn(f"--unit={launcher.UNIT}", command)
            self.assertIn("--property=Restart=no", command)
            self.assertEqual(command[-3:], ["run", SOURCE_SHA, WRITER_SHA])
            launcher.write_receipt(launcher.RUN, {"invocationId": INVOCATION})

        with patch.object(launcher, "state", side_effect=["inactive", "inactive", "active"]), \
             patch.object(launcher.subprocess, "run", side_effect=start) as systemd:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                launcher.launch(SOURCE_SHA, WRITER_SHA, 50_000)
            self.assertEqual(output.getvalue(), "P2_NEO4J_CLEAN_STARTED active\n")
            with self.assertRaisesRegex(ValueError, "cannot be replayed"):
                launcher.launch(SOURCE_SHA, WRITER_SHA, 50_000)
            systemd.assert_called_once()

    def test_in_progress_upgrade_blocks_start_before_any_claim(self):
        with patch.object(launcher, "state", return_value="activating"), \
             patch.object(launcher.subprocess, "run") as systemd:
            with self.assertRaisesRegex(ValueError, "unattended upgrade"):
                launcher.launch(SOURCE_SHA, WRITER_SHA, 50_000)
            systemd.assert_not_called()
        self.assertFalse(launcher.LAUNCH.exists())
        self.assertFalse(launcher.DROPIN.exists())

    def test_short_clean_start_preserves_exact_systemd_exit_and_public_claim_hash(self):
        boot = launcher.ROOT / "boot-id"
        boot.write_text("00000000-0000-0000-0000-000000000022\n")

        def claim(command, **_kwargs):
            self.assertIn("--property=RemainAfterExit=yes", command)
            self.assertIn("--property=Restart=no", command)
            launcher.write_receipt(launcher.RUN, {**launcher.read(launcher.LAUNCH), "invocationId": INVOCATION})

        output = io.StringIO()
        with patch.object(launcher, "BOOT_ID", boot), \
             patch.object(launcher, "require_private_file"), \
             patch.object(launcher, "state", side_effect=["inactive", "inactive", "active", INVOCATION]), \
             patch.object(launcher.subprocess, "run", side_effect=claim), contextlib.redirect_stdout(output):
            launcher.launch(SOURCE_SHA, WRITER_SHA, 50_000, retain_exit=True)
        proof = json.loads(output.getvalue().removeprefix(launcher.STARTED_MARKER))
        self.assertEqual(proof["claim"]["invocationId"], INVOCATION)
        self.assertEqual(proof["claimSha256"], launcher.sha(launcher.RUN))
        self.assertEqual(proof["bootId"], boot.read_text().strip())

    def test_recovery_launch_pins_third_admission_and_excludes_a_clean_replay(self):
        self.check_recovery_launch("process")

    def test_target_launch_pins_fault_kind_and_excludes_a_process_replay(self):
        self.check_recovery_launch("target")

    def test_source_launch_pins_fault_kind_and_excludes_a_clean_replay(self):
        self.check_recovery_launch("source")

    def check_recovery_launch(self, kind):
        deadline = launcher.utc(self.lease["deadlineUtc"])
        start = deadline - launcher.RECOVERY_WINDOW - timedelta(seconds=30)
        self.assertEqual(launcher.lease_window(self.lease, self.host, start, True, recovery=True), deadline)
        with self.assertRaisesRegex(ValueError, "cannot accommodate"):
            launcher.lease_window(self.lease, self.host, start + timedelta(seconds=1), True, recovery=True)

        def claim(command, **kwargs):
            self.assertEqual(command[-5:], ["run", SOURCE_SHA, WRITER_SHA, f"--{kind}-recovery-sha256", RECOVERY_SHA])
            intent = launcher.read(launcher.LAUNCH)
            self.assertEqual(intent["recoveryAdmissionSha256"], RECOVERY_SHA)
            self.assertEqual(intent.get("recoveryKind"), kind if kind != "process" else None)
            launcher.write_receipt(launcher.RUN, {"invocationId": INVOCATION})

        with patch.object(launcher, "state", side_effect=["inactive", "inactive", "active"]), \
             patch.object(launcher.subprocess, "run", side_effect=claim) as systemd:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                launcher.launch(SOURCE_SHA, WRITER_SHA, 25_000, RECOVERY_SHA, kind=kind)
            self.assertEqual(output.getvalue(), f"P2_NEO4J_{kind.upper()}_RECOVERY_STARTED active\n")
            with self.assertRaisesRegex(ValueError, "cannot be replayed"):
                launcher.launch(SOURCE_SHA, WRITER_SHA, 25_000)
            systemd.assert_called_once()

    def test_preflight_rejects_recovery_for_other_version_or_writer(self):
        source = {**self.lease, "leaseId": "00000000-0000-0000-0000-000000000001"}
        recovery = {"format": "agefreighter-horizondb-p2-neo4j-process-recovery-v1",
                    "leaseId": source["leaseId"], "writerAdmissionSha256": WRITER_SHA}
        for version, writer in (("neo4j526", WRITER_SHA), ("neo4j44", SOURCE_SHA)):
            with self.subTest(version=version, writer=writer), patch.object(
                launcher.socket, "gethostname", return_value=self.host.replace("neo4j44", version)
            ), patch.object(
                launcher, "checked_json",
                side_effect=[{**source, "source": version}, {}, {**recovery, "writerAdmissionSha256": writer}],
            ), patch.object(launcher.subprocess, "check_output") as command:
                with self.assertRaisesRegex(ValueError, "independently approved"):
                    launcher.preflight(SOURCE_SHA, WRITER_SHA, True, RECOVERY_SHA)
                command.assert_not_called()
                self.assertFalse(launcher.LAUNCH.exists())

    def test_526_target_admission_pins_fault_source_lease_and_writer(self):
        launcher.BINARY.write_bytes(b"fixture")
        source = {**self.lease, "source": "neo4j526", "postgresqlMajor": 18,
                  "leaseId": "00000000-0000-0000-0000-000000000001", "executableSha256": launcher.sha(launcher.BINARY)}
        writer = {"sourceAdmissionSha256": SOURCE_SHA, "sourceBeforeSha256": BEFORE_SHA}
        recovery = {"format": "agefreighter-horizondb-p2-neo4j-target-recovery-v1", "source": "neo4j526",
                    "leaseId": source["leaseId"], "writerAdmissionSha256": WRITER_SHA}
        with patch.object(launcher.socket, "gethostname", return_value="afhp2-20261201-w01-neo4j526-pg18"), \
             patch.object(launcher, "require_private_file") as guest_owner, \
             patch.object(launcher.subprocess, "check_output", return_value="ro,nosuid,nodev\n") as mount:
            for label, saved, valid in (
                ("exact approval", recovery, True),
                ("missing source", {k: v for k, v in recovery.items() if k != "source"}, False),
                ("wrong fault", {**recovery, "format": "agefreighter-horizondb-p2-neo4j-process-recovery-v1"}, False),
                ("foreign source", {**recovery, "source": "neo4j44"}, False),
                ("foreign lease", {**recovery, "leaseId": "00000000-0000-0000-0000-000000000002"}, False),
                ("foreign writer", {**recovery, "writerAdmissionSha256": SOURCE_SHA}, False),
            ):
                with self.subTest(label=label), patch.object(
                    launcher, "checked_json", side_effect=[source, writer, saved, {"admissionSha256": SOURCE_SHA}],
                ):
                    if valid:
                        before, deadline, _ = launcher.preflight(SOURCE_SHA, WRITER_SHA, True, RECOVERY_SHA, kind="target")
                        self.assertEqual((before, deadline), (BEFORE_SHA, launcher.utc(source["deadlineUtc"])))
                    else:
                        with self.assertRaisesRegex(ValueError, "independently approved"):
                            launcher.preflight(SOURCE_SHA, WRITER_SHA, True, RECOVERY_SHA, kind="target")
                    self.assertFalse(launcher.LAUNCH.exists())
            guest_owner.assert_called_once_with(launcher.BINARY, 0o700)
            mount.assert_called_once()

    def test_source_preflight_requires_original_container_from_the_44_lease(self):
        launcher.BINARY.write_bytes(b"fixture")
        source = {**self.lease, "leaseId": "00000000-0000-0000-0000-000000000001",
                  "executableSha256": launcher.sha(launcher.BINARY)}
        writer = {"sourceAdmissionSha256": SOURCE_SHA, "sourceBeforeSha256": BEFORE_SHA}
        recovery = {"format": "agefreighter-horizondb-p2-neo4j-source-recovery-v1", "source": "neo4j44",
                    "leaseId": source["leaseId"], "writerAdmissionSha256": WRITER_SHA,
                    "containerId": "e" * 64, "containerStartedAtUtc": "2026-12-01T01:00:00Z"}
        cases = [
            ({}, True),
            ({"containerId": "neo4j"}, False),
            ({"containerStartedAtUtc": "2026-11-30T23:59:59Z"}, False),
            ({"source": "neo4j526"}, False),
        ]
        with patch.object(launcher, "require_private_file"), \
             patch.object(launcher.subprocess, "check_output", return_value="ro,nosuid,nodev\n"):
            for change, valid in cases:
                with self.subTest(change=change), patch.object(
                    launcher, "checked_json",
                    side_effect=[source, writer, {**recovery, **change}, {"admissionSha256": SOURCE_SHA}],
                ):
                    if valid:
                        self.assertEqual(launcher.preflight(SOURCE_SHA, WRITER_SHA, True, RECOVERY_SHA, kind="source")[0],
                                         BEFORE_SHA)
                    else:
                        with self.assertRaises(ValueError):
                            launcher.preflight(SOURCE_SHA, WRITER_SHA, True, RECOVERY_SHA, kind="source")

    def prepare_run(self, bad_source_hash):
        launcher.write_receipt(launcher.LAUNCH, {"sourceAdmissionSha256": SOURCE_SHA, "migrationAdmissionSha256": WRITER_SHA})
        launcher.publish(launcher.DROPIN, launcher.RULE)
        launcher.RESULTS.mkdir()
        launcher.AFTER.parent.mkdir()

        def earlier(seconds):
            return (self.now - timedelta(seconds=seconds)).isoformat()

        target = launcher.RESULTS / "clean-cases.json"
        launcher.write_receipt(target, {
            "modes": ["create", "replace", "append", "upsert"], "activeGeneration": 2,
            "admissionSha256": WRITER_SHA, "sourceBeforeSha256": BEFORE_SHA, "finishedAtUtc": earlier(4),
        })
        launcher.write_receipt(launcher.AFTER, {
            "admissionSha256": SOURCE_SHA, "startedAtUtc": earlier(3), "finishedAtUtc": earlier(2),
        })
        suite = launcher.RESULTS / "clean-suite.json"
        launcher.write_receipt(suite, {
            "admissionSha256": WRITER_SHA, "targetCleanSha256": launcher.sha(target),
            "sourceAfterSha256": "0" * 64 if bad_source_hash else launcher.sha(launcher.AFTER), "finishedAtUtc": earlier(1),
        })
        return suite

    def test_terminal_receipt_requires_loader_exit_zero_and_linked_source_after(self):
        for scenario in ("pass", "loader-failed", "wrong-source-after"):
            with self.subTest(scenario=scenario):
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    with patch.multiple(launcher, LAUNCH=root / "intent", RUN=root / "claimed",
                                        DROPIN=root / "needrestart.conf", AFTER=root / "after" / "receipt.json",
                                        RESULTS=root / "results"):
                        suite = self.prepare_run(scenario == "wrong-source-after")
                        deadline = self.now + timedelta(hours=1)
                        failure = subprocess.CalledProcessError(1, ["qualification.test"])
                        der = b"example DER bytes"
                        launcher.SOURCE_CA.write_text(ssl.DER_cert_to_PEM_cert(der))
                        source = {"waveId": launcher.SHORT_CLEAN_WAVE, "sourceCertificateSha256": hashlib.sha256(der).hexdigest()}
                        with patch.dict(launcher.os.environ, {
                            "INVOCATION_ID": INVOCATION, "AGEFREIGHTER_HORIZON_P2_NEO4J_WORKER": "create",
                            "AGEFREIGHTER_HORIZON_P2_NEO4J_PROCESS_RECOVERY_ADMISSION": "other.json",
                            "AGEFREIGHTER_HORIZON_P2_RESUME": "true", "AGEFREIGHTER_HORIZON_P2_JOB_ID": "other-job",
                        }), patch.object(launcher, "state", return_value=INVOCATION), patch.object(
                            launcher.subprocess, "run", side_effect=failure if scenario == "loader-failed" else None,
                        ) as binary, patch.object(launcher, "checked_json", return_value=source), \
                             patch("horizondb_p2_launcher.require_private_file"):
                            receipt = suite.with_name("process-completed.json")
                            if scenario == "pass":
                                launcher.run(SOURCE_SHA, WRITER_SHA, BEFORE_SHA, deadline, 3600)
                                self.assertEqual(launcher.read(receipt)["suiteSha256"], launcher.sha(suite))
                                with self.assertRaises(FileExistsError):
                                    launcher.run(SOURCE_SHA, WRITER_SHA, BEFORE_SHA, deadline, 3600)
                            else:
                                error = subprocess.CalledProcessError if scenario == "loader-failed" else ValueError
                                with self.assertRaises(error):
                                    launcher.run(SOURCE_SHA, WRITER_SHA, BEFORE_SHA, deadline, 3600)
                                self.assertFalse(receipt.exists())
                            binary.assert_called_once()
                            for key in ("NEO4J_WORKER", "NEO4J_PROCESS_RECOVERY_ADMISSION", "RESUME", "JOB_ID"):
                                self.assertNotIn(f"AGEFREIGHTER_HORIZON_P2_{key}", binary.call_args.kwargs["env"])
                            self.assertEqual(binary.call_args.kwargs["env"]["SSL_CERT_FILE"], str(launcher.SOURCE_CA))
                            self.assertTrue(binary.call_args.kwargs["check"])

    def test_recovery_terminal_receipt_needs_same_checkpoint_and_process_exit_zero(self):
        self.check_terminal_recovery("process")

    def test_target_recovery_records_the_scoped_fault_and_exact_restoration(self):
        self.check_terminal_recovery("target")

    def test_source_terminal_recovery_requires_correlated_restart_of_the_original_container(self):
        with patch("horizondb_p2_launcher.require_private_file"):
            self.check_terminal_recovery("source")

    def check_terminal_recovery(self, kind):
        recovery_input, out, after_path, _ = launcher.recovery_paths(kind)
        out.mkdir()
        after_path.parent.mkdir()

        def earlier(seconds):
            return (self.now - timedelta(seconds=seconds)).isoformat()

        job = "00000000-0000-0000-0000-000000000001"
        recovery_sha = RECOVERY_SHA
        if kind == "source":
            launcher.write_receipt(recovery_input, {"containerId": "e" * 64, "containerStartedAtUtc": earlier(15)})
            recovery_sha = launcher.sha(recovery_input)
        launcher.write_receipt(launcher.LAUNCH, {"sourceAdmissionSha256": SOURCE_SHA, "migrationAdmissionSha256": WRITER_SHA,
                                                 "recoveryAdmissionSha256": recovery_sha,
                                                 **({"recoveryKind": kind} if kind != "process" else {})})
        launcher.publish(launcher.DROPIN, launcher.RULE)

        fault, resume, target = (out / name for name in ("resume-fault.json", "resume-restart.json", "resume-verification.json"))
        base_root = "1" * 64
        source = {"admissionSha256": SOURCE_SHA, "certificateSha256": "2" * 64, "version": "5.26.30" if kind == "target" else "4.4.48",
                  "datasets": {"base": {"rootSha256": base_root}}}
        launcher.write_receipt(launcher.BEFORE, {**source, "finishedAtUtc": earlier(10)})
        before_sha = launcher.sha(launcher.BEFORE)
        resume_record = {"generation": 2, "jobId": job, "checkpoint": "original",
                         "restoredAtUtc": earlier(7), "resumedAtUtc": earlier(6)}
        if kind == "target":
            fault_evidence = {"fault": "lane-local target connectivity", "closedConnections": 1, "rejectedConnections": 3,
                              "restoredAtUtc": earlier(7), "committedBeforeInterruption": 33_600_000, "durableCommittedRows": 33_620_000}
        elif kind == "source":
            arm, exit_path, restart = (out / f"resume-source-{name}.json" for name in ("arm", "exit", "restart"))
            host, container, config = self.host + "-source", "e" * 64, "f" * 64
            launcher.write_receipt(arm, {"jobId": job, "recoveryAdmissionSha256": recovery_sha,
                                         "sourceHost": host, "containerId": container, "containerStartedAtUtc": earlier(15),
                                         "armedAtUtc": earlier(8.5), "committedRows": 22_400_000, "jobConfigSha256": config,
                                         "generation": 2})
            arm_sha = launcher.sha(arm)
            launcher.write_receipt(exit_path, {"jobId": job, "armSha256": arm_sha,
                                               "observedAtUtc": earlier(7.5), "sourceProbeFailure": "connection-refused"})
            launcher.write_receipt(restart, {"armSha256": arm_sha, "sourceHost": host, "stoppedContainerId": container,
                                             "startedContainerId": container, "originalContainerStartedAtUtc": earlier(15),
                                             "stopSubmittedAtUtc": earlier(8), "stoppedAtUtc": earlier(7.8),
                                             "startSubmittedAtUtc": earlier(7.2), "containerStartedAtUtc": earlier(7),
                                             "verifiedAtUtc": earlier(6.5)})
            fault_evidence = {"fault": "Neo4j source container stop/start", "restoredAtUtc": earlier(7),
                              "committedBeforeInterruption": 22_400_000, "durableCommittedRows": 22_420_000,
                              "jobConfigSha256": config, "sourceArmSha256": arm_sha,
                              "sourceExitSha256": launcher.sha(exit_path), "sourceRestartSha256": launcher.sha(restart)}
        else:
            fault_evidence = {"signal": "SIGKILL", "committedBeforeKill": 14_000_000, "durableCommittedRows": 14_020_000}
        launcher.write_receipt(fault, {"generation": 2, "jobId": job, "durableCheckpoint": "original",
                                       "injectedAtUtc": earlier(8), **fault_evidence})
        launcher.write_receipt(resume, resume_record)
        target_record = {"generation": 2, "jobId": job, "mode": "resume", "committedRows": 56_000_000,
                         "startedAtUtc": earlier(9), "verifiedAtUtc": earlier(5),
                         "comparison": {"status": "pass", "expectedRows": 56_000_000, "actualRows": 56_000_000,
                                        "expectedRootSha256": base_root, "actualRootSha256": base_root}}
        launcher.write_receipt(target, target_record)
        after = {**source, "startedAtUtc": earlier(4), "finishedAtUtc": earlier(3)}
        launcher.write_receipt(after_path, after)
        suite = out / f"{kind}-recovery-suite.json"
        proof = {"jobId": job, "activeGeneration": 2, "recoveryAdmissionSha256": recovery_sha, "sourceBeforeSha256": before_sha,
                 "faultSha256": launcher.sha(fault), "resumeSha256": launcher.sha(resume),
                 "targetVerificationSha256": launcher.sha(target), "sourceAfterSha256": launcher.sha(after_path),
                 "finishedAtUtc": earlier(2)}
        launcher.write_receipt(suite, proof)
        mismatches = [
            (resume, "resumeSha256", {"checkpoint": "unrelated"}, "same Neo4j recovery job"),
            (target, "targetVerificationSha256", {"comparison": {**target_record["comparison"], "status": "fail"}},
             "complete Neo4j target comparison"),
            (after_path, "sourceAfterSha256", {"datasets": {"base": {"rootSha256": "0" * 64}}},
             "source identity or canonical ranges changed"),
        ]
        if kind == "target":
            mismatches.extend([
                (fault, "faultSha256", {"closedConnections": 0}, "same Neo4j recovery job"),
                (fault, "faultSha256", {"restoredAtUtc": earlier(6)}, "same Neo4j recovery job"),
                (fault, "faultSha256", {"committedBeforeInterruption": 33_599_999}, "same Neo4j recovery job"),
            ])
        if kind == "source":
            mismatches.extend([
                (fault, "faultSha256", {"sourceRestartSha256": "0" * 64}, "independent readback"),
                (fault, "faultSha256", {"restoredAtUtc": earlier(6)}, "same Neo4j recovery job"),
                (fault, "faultSha256", {"committedBeforeInterruption": 22_399_999}, "same Neo4j recovery job"),
            ])
        for path, key, change, error in mismatches:
            with self.subTest(path=path):
                original = launcher.read(path)
                path.unlink()
                launcher.write_receipt(path, {**original, **change})
                suite.unlink()
                launcher.write_receipt(suite, {**proof, key: launcher.sha(path)})
                with self.assertRaisesRegex(ValueError, error):
                    launcher.recovery_completion(SOURCE_SHA, before_sha, recovery_sha, self.now, self.now, kind=kind)
                path.unlink()
                launcher.write_receipt(path, original)
                suite.unlink()
                launcher.write_receipt(suite, proof)
        with self.assertRaisesRegex(ValueError, "within the lease"):
            launcher.recovery_completion(SOURCE_SHA, before_sha, recovery_sha, self.now - timedelta(seconds=1), self.now, kind=kind)
        deadline = self.now + timedelta(hours=1)
        receipt = out / "process-completed.json"
        checked_json = launcher.checked_json
        with patch.dict(launcher.os.environ, {"INVOCATION_ID": INVOCATION}), \
             patch.object(launcher, "state", return_value=INVOCATION), patch.object(launcher.subprocess, "run") as binary, \
             patch.object(launcher, "checked_json", side_effect=lambda path, digest: (
                 self.lease if path == launcher.SOURCE else checked_json(path, digest)
             )):
            binary.side_effect = subprocess.CalledProcessError(1, ["qualification.test"])
            with patch.object(launcher, "RUN", launcher.RUN.with_name("failed-claim.json")):
                with self.assertRaises(subprocess.CalledProcessError):
                    launcher.run(SOURCE_SHA, WRITER_SHA, before_sha, deadline, 3600, recovery_sha, kind=kind)
                self.assertFalse(receipt.exists())
                with self.assertRaises(FileExistsError):
                    launcher.run(SOURCE_SHA, WRITER_SHA, before_sha, deadline, 3600, recovery_sha, kind=kind)
                binary.assert_called_once()
            binary.side_effect = None
            launcher.run(SOURCE_SHA, WRITER_SHA, before_sha, deadline, 3600, recovery_sha, kind=kind)
            self.assertEqual(launcher.read(receipt)["suiteSha256"], launcher.sha(suite))
            self.assertIn(f"-test.run=^TestHorizonDBP2Neo4jMigrate{kind.title()}Recovery$", binary.call_args.args[0])
            self.assertEqual(binary.call_args.kwargs["env"][f"AGEFREIGHTER_HORIZON_P2_NEO4J_{kind.upper()}_RECOVERY_ADMISSION"],
                             str(recovery_input))


class Neo4jTerminalObserverTest(unittest.TestCase):
    def test_exit_must_be_original_restart_free_systemd_invocation_on_same_boot(self):
        boot = Path(self.enterContext(tempfile.TemporaryDirectory())) / "boot-id"
        boot.write_text("original\n")
        launcher_inputs = {"BOOT_ID": boot, "UNIT": "agefreighter-p2-neo4j-clean.service"}
        exited = {**guest_evidence.UNIT_EXIT, "InvocationID": INVOCATION}
        running = {**exited, "SubState": "running", "MainPID": "42", "ExecMainCode": "0"}
        at = datetime(2026, 12, 2, 1, tzinfo=timezone.utc)

        def observe(rows, *, now=lambda: at):
            return guest_evidence.await_exit(INVOCATION, "original", at + timedelta(minutes=1), launcher_inputs,
                                             status=lambda _unit: next(rows), now=now, sleep=lambda _delay: None)

        self.assertEqual(observe(iter([running, exited])), exited)
        for props in ({"InvocationID": "0" * 32}, {"NRestarts": "1"}, {"ExecMainStatus": "1"}):
            with self.subTest(props=props), self.assertRaisesRegex(ValueError, "failed, disappeared, or was restarted"):
                observe(iter([{**exited, **props}]))
        boot.write_text("another\n")
        with self.assertRaisesRegex(ValueError, "rebooted"):
            observe(iter([exited]))

    def test_source_after_requires_exact_ranges_not_just_top_level_counts(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        before_path, after_path = root / "before.json", root / "after.json"
        source = {"sourceCertificateSha256": WRITER_SHA}
        before = {"admissionSha256": SOURCE_SHA, "certificateSha256": WRITER_SHA, "version": "4.4.48",
                  "datasets": {"base": {"recordCount": 56_000_000, "rootSha256": BEFORE_SHA, "leaves": [{"rows": 100_000}]}}}
        after = {**before, "datasets": {"base": {**before["datasets"]["base"], "leaves": [{"rows": 99_999}]}}}
        before_path.write_text(json.dumps(before))
        after_path.write_text(json.dumps(after))
        with patch.object(guest_evidence, "require_private_file"), patch("horizondb_p2_launcher.require_private_file"):
            with self.assertRaisesRegex(ValueError, "source changed"):
                guest_evidence.load_report({"sourceAdmissionSha256": SOURCE_SHA},
                                           {"RESULTS": root, "BEFORE": before_path, "AFTER": after_path},
                                           source, {"sourceBeforeSha256": launcher.sha(before_path)}, {})


class Neo4jRebootLauncherTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.multiple(reboot, ROOT=self.root, LAUNCH=self.root / "shared-claim.json",
                                       RESULTS=self.root / "recovery", BEFORE=self.root / "before.json",
                                       AFTER=self.root / "after.json", EVENTS=self.root / "events.json",
                                       BOOT=self.root / "boot-id", FIXTURE=self.root / "mnt",
                                       FIXTURE_LUN=self.root / "lun0", FIXTURE_RECEIPT=self.root / "fixture.json",
                                       DROPIN=self.root / "needrestart.conf"))
        self.enterContext(patch("horizondb_p2_launcher.require_private_file"))
        self.at = reboot.utc("2026-12-01T04:00:00Z")
        self.job = "00000000-0000-0000-0000-000000000001"
        self.old = "00000000-0000-0000-0000-000000000002"
        self.boot = "00000000-0000-0000-0000-000000000003"
        self.resource = (f"/subscriptions/{self.job}/resourceGroups/rg-agefreighter-horizon-p2-20261201-w01-neo4j526-pg18"
                         "/providers/Microsoft.Compute/virtualMachines/afhp2-20261201-w01-neo4j526-pg18")
        reboot.BOOT.write_text(self.boot + "\n")

    def event_pair(self, arm_sha):
        common = {"resourceId": self.resource, "correlationId": self.job, "category": "Administrative",
                  "operationName": "Microsoft.Compute/virtualMachines/restart/action"}
        start, finish = (self.at + timedelta(seconds=s) for s in (30, 90))
        return {"recoveryArmSha256": arm_sha, "activityCorrelationId": self.job, "events": [
            {**common, "status": "Started", "eventDataId": self.old, "eventTimestamp": start.isoformat(),
             "submissionTimestamp": start.isoformat()},
            {**common, "status": "Succeeded", "eventDataId": self.boot, "eventTimestamp": finish.isoformat(),
             "submissionTimestamp": finish.isoformat()},
        ]}

    def test_restart_requires_a_new_boot_and_exact_unambiguous_activity(self):
        arm = {"loaderBootId": self.old, "restartResourceId": self.resource,
               "startedAtUtc": (self.at - timedelta(hours=1)).isoformat(), "observedAtUtc": self.at.isoformat()}
        events = self.event_pair(RECOVERY_SHA)
        current = self.at + timedelta(minutes=3)
        self.assertEqual(reboot.matching_restart(events, arm, RECOVERY_SHA, self.boot, current),
                         self.at + timedelta(seconds=30))
        with self.assertRaisesRegex(ValueError, "new loader boot"):
            reboot.matching_restart(events, arm, RECOVERY_SHA, self.old, current)
        with self.assertRaisesRegex(ValueError, "outside"):
            reboot.matching_restart(events, arm, RECOVERY_SHA, self.boot, self.at + timedelta(minutes=16))
        events["events"][1]["resourceId"] += "-source"
        with self.assertRaisesRegex(ValueError, "exact loader restart"):
            reboot.matching_restart(events, arm, RECOVERY_SHA, self.boot, current)

    def test_only_resume_can_restore_the_exact_read_only_original_mount(self):
        reboot.FIXTURE.mkdir()
        reboot.FIXTURE_LUN.touch()
        reboot.write_receipt(reboot.FIXTURE_RECEIPT, {"fixtureDiskUUID": self.job})
        device = reboot.FIXTURE_LUN.stat().st_rdev
        mounted = subprocess.CompletedProcess("findmnt", 0,
            f"{os.major(device)}:{os.minor(device)} ext4 ro,nosuid,nodev,norecovery\n", "")
        absent = subprocess.CompletedProcess("findmnt", 1, "", "")
        unit = {"What": f"/dev/disk/by-uuid/{self.job}", "Where": str(reboot.FIXTURE), "Type": "ext4",
                "Options": "ro,noload,nosuid,nodev"}
        with patch.object(reboot.stat, "S_ISBLK", return_value=True), \
             patch.object(reboot, "state", side_effect=lambda _, key: unit[key]), \
             patch.object(reboot.subprocess, "check_output", return_value=self.job), \
             patch.object(reboot.subprocess, "run", side_effect=[absent, absent, None, mounted]) as command:
            digest = reboot.sha(reboot.FIXTURE_RECEIPT)
            with self.assertRaisesRegex(ValueError, "not mounted read-only"):
                reboot.fixture(digest, restore=False)
            command.assert_called_once()
            reboot.fixture(digest, restore=True)
            self.assertEqual(command.call_args_list[2].args[0], ["systemctl", "start", reboot.FIXTURE_UNIT])
        unit["Options"] = "ro,nosuid,nodev"
        with patch.object(reboot.stat, "S_ISBLK", return_value=True), \
             patch.object(reboot, "state", side_effect=lambda _, key: unit[key]), \
             patch.object(reboot.subprocess, "check_output", return_value=self.job), \
             patch.object(reboot.subprocess, "run") as command:
            with self.assertRaisesRegex(ValueError, "original read-only configuration"):
                reboot.fixture(digest, restore=True)
            command.assert_not_called()

    def test_completion_requires_original_checkpoint_all_561_ranges_and_unchanged_source(self):
        def instant(minutes):
            return (self.at + timedelta(minutes=minutes)).isoformat()

        def write(path, value):
            path.unlink(missing_ok=True)
            reboot.write_receipt(path, value)
            return reboot.sha(path)

        out = reboot.RESULTS / "resume"
        out.mkdir(parents=True)
        checkpoint = {"ID": self.job, "Status": "running", "ConfigFingerprint": WRITER_SHA, "GraphGenerationID": 3,
                      "CommittedRows": 42_000_000, "CommittedBytes": 900, "NextBatchID": 2101,
                      "ResumeToken": "original", "RejectedRows": 0, "SourceRejectedRows": 0}
        continued = {**checkpoint, "CommittedRows": 42_020_000, "CommittedBytes": 910,
                     "NextBatchID": 2102, "ResumeToken": "continued"}
        committed = {**continued, "CommittedRows": 56_000_000, "CommittedBytes": 1200, "Status": "committed",
                     "NextBatchID": 2801, "ResumeToken": "committed"}
        arm_sha = write(reboot.RESULTS / "recovery-arm.json", {
            "jobId": self.job, "admissionSha256": RECOVERY_SHA, "loaderBootId": self.old, "checkpoint": checkpoint,
            "restartResourceId": self.resource, "startedAtUtc": instant(-60), "observedAtUtc": instant(0)})
        event_sha = write(reboot.EVENTS, self.event_pair(arm_sha))
        resume_sha = write(out / "resume-started.json", {
            "jobId": self.job, "armSha256": arm_sha, "restartEvidenceSha256": event_sha,
            "loaderBootId": self.boot, "checkpoint": continued, "resumedAtUtc": instant(3)})
        base_root = "1" * 64
        source = {"admissionSha256": SOURCE_SHA, "certificateSha256": "2" * 64,
                  "version": "5.26.30", "datasets": {"base": {"rootSha256": base_root}}}
        before_sha = write(reboot.BEFORE, {**source, "finishedAtUtc": instant(-61)})
        after = {**source, "startedAtUtc": instant(65), "finishedAtUtc": instant(120)}
        report = {"status": "pass", "leaves": 561, "expectedRows": 56_000_000, "actualRows": 56_000_000,
                  "expectedRootSha256": base_root, "actualRootSha256": base_root}
        target = {"jobId": self.job, "before": continued, "after": committed,
                  "comparison": report, "verifiedAtUtc": instant(64)}
        target_path = out / "verification.json"
        suite = {"jobId": self.job, "rebootAdmissionSha256": RECOVERY_SHA, "armSha256": arm_sha,
                 "loaderBootId": self.boot, "sourceBeforeSha256": before_sha, "resumeStartedSha256": resume_sha,
                 "restart": {"startedAtUtc": instant(0.5)}, "finishedAtUtc": instant(121)}
        record = reboot.launch_record("resume", SOURCE_SHA, WRITER_SHA, RECOVERY_SHA, event_sha)
        current, deadline = self.at + timedelta(minutes=122), self.at + timedelta(hours=5)

        for label, saved_target, saved_after, valid in (
            ("exact proof", target, after, True),
            ("foreign generation", {**target, "after": {**committed, "GraphGenerationID": 4}}, after, False),
            ("missing range", {**target, "comparison": {**report, "leaves": 560}}, after, False),
            ("changed source", target, {**after, "datasets": {}}, False),
        ):
            with self.subTest(label=label):
                digest = write(out / "recovery-suite.json", {
                    **suite, "targetVerificationSha256": write(target_path, saved_target),
                    "sourceAfterSha256": write(reboot.AFTER, saved_after)})
                if valid:
                    self.assertEqual(reboot.completion(record, before_sha, deadline, current)["suiteSha256"], digest)
                else:
                    with self.assertRaisesRegex(ValueError, "does not prove"):
                        reboot.completion(record, before_sha, deadline, current)
