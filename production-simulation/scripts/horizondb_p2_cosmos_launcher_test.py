import contextlib
from datetime import timedelta
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import horizondb_p2_launcher as files


spec = importlib.util.spec_from_file_location("cosmos_clean", Path(__file__).with_name("run-horizondb-p2-cosmos-clean.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

INVOCATION = "a" * 32


class CosmosCleanLauncherTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            launcher, ROOT=root, SOURCE=root / "source.json", WRITER=root / "writer.json", STAGING=root / "staging",
            BEFORE=root / "before" / "receipt.json", AFTER=root / "after" / "receipt.json", RESULTS=root / "results",
            LAUNCH=root / "launch.json", RUN=root / "claim.json", LOG=root / "clean.log",
            DROPIN=root / "needrestart.conf", BINARY=root / "qualification.test",
        ))
        self.begin = launcher.utc("2026-12-01T00:00:00Z")
        self.end = self.begin + timedelta(hours=12)
        self.now = self.begin + timedelta(hours=8)
        self.enterContext(patch.object(launcher, "now", side_effect=lambda: self.now))
        self.enterContext(patch.object(launcher.socket, "gethostname", return_value="afhp2-20261201-w01-gremlin-pg18"))
        with launcher.BINARY.open("xb") as file:
            file.write(b"offline executable")
        self.enterContext(patch.object(launcher, "require_private_file"))
        self.enterContext(patch.object(files, "require_private_file"))
        self.source = {
            "waveId": "20261201-w01", "source": "gremlin", "postgresqlMajor": 18,
            "leaseId": "00000000-0000-0000-0000-000000000001",
            "startedAtUtc": self.begin.isoformat(), "deadlineUtc": self.end.isoformat(),
            "executableSha256": launcher.sha(launcher.BINARY), "seedReadbackSha256": "b" * 64,
            "maxScanSeconds": 1800, "maxScanRequestUnits": 100,
        }
        launcher.write_receipt(launcher.SOURCE, self.source)
        self.source_sha = launcher.sha(launcher.SOURCE)
        snapshots = {}
        for name, count, ranges in (("base", 56_000_000, 561), ("append", 560_000, 18), ("upsert", 560_000, 18)):
            snapshots[name] = {"container": name, "requestCharge": 20, "identity": {
                "source": "cosmos-gremlin-etag", "recordCount": count, "rangeRows": 100_000,
                "rootSha256": "c" * 64, "leaves": [{"sha256": "d" * 64} for _ in range(ranges)],
            }}
        self.before = {
            "phase": "before", "admissionSha256": self.source_sha, "seedReadbackSha256": "b" * 64,
            "startedAtUtc": self.at(minutes=10), "finishedAtUtc": self.at(minutes=30), "requestCharge": 62,
            "datasets": snapshots,
        }
        launcher.BEFORE.parent.mkdir()
        launcher.write_receipt(launcher.BEFORE, self.before)
        self.before_sha = launcher.sha(launcher.BEFORE)
        launcher.STAGING.mkdir()

    def at(self, **delta):
        return (self.begin + timedelta(**delta)).isoformat()

    def stage_writer(self, group):
        modes = ["create", "replace"] if group == "create-replace" else ["create", "append", "upsert"]
        pins, self.oracles = {}, {}
        for dataset in ({"base"} if "replace" in modes else {"base", "append", "upsert"}):
            manifest = launcher.STAGING / f"{dataset}-portable.json"
            launcher.write_receipt(manifest, {"name": dataset})
            path = launcher.STAGING / f"{dataset}-target-oracle.json"
            record = {"recordCount": 56_000_000 if dataset == "base" else 56_560_000,
                      "rootSha256": ("e" if dataset == "base" else "f") * 64,
                      "fixtureRootSha256": "1" * 64, "leaves": [{"sha256": "2" * 64}]}
            launcher.write_receipt(path, record)
            self.oracles[dataset] = record
            pins[dataset] = (launcher.sha(manifest), launcher.sha(path))
        self.writer = {
            "writerHost": "afhp2-20261201-w01-gremlin-pg18.rw.sample.japaneast.horizondb.azure.com",
            "writerReadyAtUtc": self.at(hours=1), "sourceAdmissionSha256": self.source_sha, "sourceBeforeSha256": self.before_sha,
            "cleanGroup": group, "caseSeconds": dict.fromkeys(modes, 3600),
            "portableManifestSha256": {name: pin[0] for name, pin in pins.items()},
            "targetOracleSha256": {name: pin[1] for name, pin in pins.items()},
        }
        launcher.write_receipt(launcher.WRITER, self.writer)
        self.writer_sha = launcher.sha(launcher.WRITER)

    def preflight(self, starting=False):
        with patch.object(launcher.subprocess, "check_output", return_value="ro,nodev\n"):
            return launcher.preflight(self.source_sha, self.writer_sha, starting)

    def test_exact_split_budget_keeps_full_after_scan_and_handoff(self):
        self.stage_writer("create-append-upsert")
        target_cutoff = self.end - timedelta(hours=1, minutes=1)
        setup_cutoff = target_cutoff - timedelta(hours=3, minutes=15)
        self.now = setup_cutoff - timedelta(seconds=30)
        _, _, original, _, target = self.preflight(starting=True)
        self.assertEqual(target, target_cutoff)
        self.assertEqual(original["cleanGroup"], "create-append-upsert")
        self.now += timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError, "full source-after"):
            self.preflight(starting=True)
        self.now = setup_cutoff
        self.preflight()
        self.now += timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError, "full source-after"):
            self.preflight()

    def test_rejects_foreign_writer_or_clean_case_selection_before_launch(self):
        self.stage_writer("create-replace")
        for edits, error in (
            ({"writerHost": self.writer["writerHost"].replace("pg18.", "pg17.")}, "exact source-before proof and lane"),
            ({"caseSeconds": {"create": 3600, "upsert": 3600}}, "exact time bound"),
        ):
            with self.subTest(edits=edits):
                launcher.WRITER.unlink()
                launcher.write_receipt(launcher.WRITER, {**self.writer, **edits})
                self.writer_sha = launcher.sha(launcher.WRITER)
                with self.assertRaisesRegex(ValueError, error):
                    self.preflight()
                self.assertFalse(launcher.LAUNCH.exists())

    def test_durable_systemd_claim_cannot_be_replayed(self):
        self.stage_writer("create-replace")
        _, _, original, seconds, _ = self.preflight(starting=True)

        def claim(command, **kwargs):
            intent = launcher.read(launcher.LAUNCH)
            self.assertEqual(intent["cleanGroup"], "create-replace")
            self.assertEqual(launcher.DROPIN.read_text(), launcher.RULE)
            self.assertIn(f"--unit={launcher.UNIT}", command)
            self.assertIn("--property=Restart=no", command)
            self.assertEqual(command[-3:], ["run", self.source_sha, self.writer_sha])
            launcher.write_receipt(launcher.RUN, {**intent, "invocationId": INVOCATION})

        with patch.object(launcher, "state", side_effect=["inactive", "inactive", "active", INVOCATION]), \
             patch.object(launcher.subprocess, "run", side_effect=claim) as systemd:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                launcher.launch(original, seconds)
            self.assertEqual(output.getvalue(), "P2_COSMOS_CLEAN_STARTED active\n")
            self.assertFalse((launcher.RESULTS / "process-completed.json").exists())
            with self.assertRaisesRegex(ValueError, "cannot be replayed"):
                launcher.launch(original, seconds)
            systemd.assert_called_once()

    def stage_terminal(self, original):
        launcher.RESULTS.mkdir()
        launcher.AFTER.parent.mkdir()
        after = {**self.before, "phase": "after", "beforeReceiptSha256": self.before_sha, "requestCharge": 65,
                 "startedAtUtc": self.at(hours=9, minutes=1), "finishedAtUtc": self.at(hours=9, minutes=24)}
        launcher.write_receipt(launcher.AFTER, after)
        modes = list(self.writer["caseSeconds"])
        for i, mode in enumerate(modes):
            dataset = "base" if mode in ("create", "replace") else mode
            oracle = self.oracles[dataset]
            comparison = {
                "status": "pass", "expectedRows": oracle["recordCount"], "actualRows": oracle["recordCount"],
                "expectedRootSha256": oracle["rootSha256"], "actualRootSha256": oracle["rootSha256"],
                "fixtureRootSha256": oracle["fixtureRootSha256"], "leaves": len(oracle["leaves"]),
            }
            launcher.write_receipt(launcher.RESULTS / f"{mode}-verification.json", {
                "mode": mode, "jobId": f"00000000-0000-0000-0000-{i + 1:012}",
                "startedAtUtc": self.at(hours=8, minutes=i*10), "verifiedAtUtc": self.at(hours=8, minutes=i*10 + 5),
                "generation": 2 if mode == "replace" else 1, "comparison": comparison,
            })
            if mode == "replace":
                launcher.write_receipt(launcher.RESULTS / "replace-backup.json", {
                    "backup": {"graph": "old"}, "comparison": comparison,
                })
                launcher.write_receipt(launcher.RESULTS / "replace-visibility.json", {"backupGraph": "old"})
        target = launcher.RESULTS / "clean-cases.json"
        launcher.write_receipt(target, {
            "admissionSha256": self.writer_sha, "sourceBeforeSha256": self.before_sha,
            "modes": modes, "cleanGroup": original["cleanGroup"], "activeGeneration": 2 if "replace" in modes else 1,
            "finishedAtUtc": self.at(hours=9),
        })
        suite = launcher.RESULTS / "clean-suite.json"
        launcher.write_receipt(suite, {
            "admissionSha256": self.writer_sha, "sourceAdmissionSha256": self.source_sha, "cleanGroup": original["cleanGroup"],
            "targetCleanSha256": launcher.sha(target), "sourceAfterSha256": launcher.sha(launcher.AFTER),
            "finishedAtUtc": self.at(hours=9, minutes=25),
        })
        self.now = self.begin + timedelta(hours=9, minutes=26)
        return suite

    def test_exit_zero_and_retained_copy_are_required_for_replace_group(self):
        self.stage_writer("create-replace")
        source, writer, original, seconds, target_cutoff = self.preflight()
        suite = self.stage_terminal(original)
        backup = launcher.RESULTS / "replace-backup.json"
        retained = launcher.read(backup)
        backup.unlink()
        launcher.write_receipt(backup, {**retained, "backup": {"graph": "unrelated"}})
        with self.assertRaisesRegex(ValueError, "verified retained backup"):
            launcher.completion(source, writer, original, target_cutoff)
        backup.unlink()
        launcher.write_receipt(backup, retained)
        launcher.write_receipt(launcher.LAUNCH, original)
        launcher.publish(launcher.DROPIN, launcher.RULE)
        receipt = launcher.RESULTS / "process-completed.json"
        with patch.dict(launcher.os.environ, {
            "INVOCATION_ID": INVOCATION, "AZURE_CLIENT_ID": "foreign", "HTTPS_PROXY": "foreign",
            "AGEFREIGHTER_HORIZON_P2_COSMOS_WORKER": "replace", "SSL_CERT_FILE": "/other/trust",
        }), patch.object(launcher, "state", return_value=INVOCATION), patch.object(launcher.subprocess, "run") as worker:
            worker.side_effect = subprocess.CalledProcessError(1, ["qualification.test"])
            with patch.object(launcher, "RUN", launcher.RUN.with_name("failed-claim.json")):
                with self.assertRaises(subprocess.CalledProcessError):
                    launcher.run(source, writer, original, seconds, target_cutoff)
                self.assertFalse(receipt.exists())
                with self.assertRaises(FileExistsError):
                    launcher.run(source, writer, original, seconds, target_cutoff)
                worker.assert_called_once()
            worker.side_effect = None
            launcher.run(source, writer, original, seconds, target_cutoff)
            proof = launcher.read(receipt)
            self.assertEqual(proof["suiteSha256"], launcher.sha(suite))
            self.assertEqual(proof["targetProofsSha256"][backup.name], launcher.sha(backup))
            self.assertEqual(proof["invocationId"], INVOCATION)
            self.assertIn("-test.run=^TestHorizonDBP2CosmosMigrateClean$", worker.call_args.args[0])
            env = worker.call_args.kwargs["env"]
            self.assertEqual(env["AZURE_TOKEN_CREDENTIALS"], "ManagedIdentityCredential")
            for key in ("AZURE_CLIENT_ID", "HTTPS_PROXY", "AGEFREIGHTER_HORIZON_P2_COSMOS_WORKER", "SSL_CERT_FILE"):
                self.assertNotIn(key, env)

    def test_rejects_partial_or_changed_after_even_with_linked_hashes(self):
        self.stage_writer("create-append-upsert")
        self.now -= timedelta(minutes=20)
        source, writer, original, _, target_cutoff = self.preflight()
        suite = self.stage_terminal(original)
        target = launcher.RESULTS / "clean-cases.json"
        target_record, suite_record = launcher.read(target), launcher.read(suite)
        proof = launcher.completion(source, writer, original, target_cutoff)
        self.assertEqual(set(proof["targetProofsSha256"]), {"create-verification.json", "append-verification.json", "upsert-verification.json"})
        with patch.object(launcher, "now", return_value=self.end - timedelta(minutes=30)):
            with self.assertRaisesRegex(ValueError, "exceeded the admitted window"):
                launcher.completion(source, writer, original, target_cutoff)
        target.unlink()
        launcher.write_receipt(target, {**target_record, "modes": ["create", "append"]})
        suite.unlink()
        launcher.write_receipt(suite, {**suite_record, "targetCleanSha256": launcher.sha(target)})
        with self.assertRaisesRegex(ValueError, "every selected case"):
            launcher.completion(source, writer, original, target_cutoff)
        target.unlink()
        launcher.write_receipt(target, target_record)
        after = launcher.read(launcher.AFTER)
        after["datasets"]["append"]["identity"]["leaves"][0]["sha256"] = "0" * 64
        launcher.AFTER.unlink()
        launcher.write_receipt(launcher.AFTER, after)
        suite.unlink()
        launcher.write_receipt(suite, {**suite_record, "sourceAfterSha256": launcher.sha(launcher.AFTER)})
        with self.assertRaisesRegex(ValueError, "identity or ETag ranges changed"):
            launcher.completion(source, writer, original, target_cutoff)
