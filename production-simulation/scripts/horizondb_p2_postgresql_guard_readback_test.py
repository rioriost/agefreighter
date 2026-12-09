import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid


HERE = Path(__file__).parent
mod = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
operator = runpy.run_path(str(HERE / "run-horizondb-p2-postgresql-operator.py"))
neo4j_prepare = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
neo4j_verify = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-enrollment.py"))
neo4j_writer = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-writer-link.py"))
neo4j_source = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-source.py"))
neo4j_handoff = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-handoff.py"))
neo4j_before = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-source-before.py"))
neo4j_guest = runpy.run_path(str(HERE / "horizondb-p2-neo4j44-source-before.py"))
neo4j_clean = runpy.run_path(str(HERE / "review-horizondb-p2-neo4j44-clean.py"))
neo4j_sql_guest = runpy.run_path(str(HERE / "horizondb-p2-neo4j44-writer-guest.py"))
neo4j_terminal = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-clean.py"))
neo4j_terminal_guest = runpy.run_path(str(HERE / "horizondb-p2-neo4j44-clean-evidence.py"))
neo4j_dispatch = runpy.run_path(str(HERE / "dispatch-horizondb-p2-neo4j44-command.py"))
neo4j_staging = neo4j_dispatch["staging"]
neo4j_detach = runpy.run_path(str(HERE / "detach-horizondb-p2-neo4j44-source.py"))
neo4j_source_apply = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-source.py"))
neo4j_writers_apply = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-writers.py"))
neo4j_writer_setup = runpy.run_path(str(HERE / "configure-horizondb-p2-neo4j44-writer.py"))
neo4j_retire = runpy.run_path(str(HERE / "verify-horizondb-p2-neo4j44-retirement.py"))
neo4j_cleanup = runpy.run_path(str(HERE / "retire-horizondb-p2-neo4j44.py"))
neo4j_validate = runpy.run_path(str(HERE / "validate-horizondb-p2-neo4j44-stage.py"))
neo4j_preflight = runpy.run_path(str(HERE / "check-horizondb-p2-neo4j44-enrollment.py"))
neo4j_apply = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-enrollment.py"))
neo4j_workers = runpy.run_path(str(HERE / "apply-horizondb-p2-neo4j44-workers.py"))
SUB = "00000000-0000-0000-0000-000000000001"
WAVE = "20261201-w01"


class PostgresGuardReadbackTest(unittest.TestCase):
    def setUp(self):
        self.configure()

    def configure(self, estimate=False, *, source="postgresql"):
        neo4j = source == "neo4j44"
        wave = mod["_guard"]["P2_NEO4J44_CLEAN_WAVE"] if neo4j else WAVE
        self.started = datetime(2026, 12, 1, 23 if neo4j else 0, 30 if neo4j else 0, tzinfo=timezone.utc)
        self.end = self.started + timedelta(hours=16)
        self.now = self.started + timedelta(hours=2 if neo4j else 8, minutes=5)
        preserved = f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-tiny-20261118"
        self.scopes = [f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-p2-{wave}-{source}-pg{major}"
                       for major in (17, 18)]
        leases = [f"00000000-0000-0000-0000-0000000000{major}" for major in (17, 18)]
        cfg = {
            "subscriptionId": SUB, "date": "20261118", "waveId": wave, "startedAtUtc": self.started.isoformat(),
            "preservedEvidenceDiskId": preserved + "/providers/Microsoft.Compute/disks/os",
            "baselineCostUSD": 1000, "lagReserveUSD": 150,
            "lanes": [{"source": source, "targetMajor": major, "leaseId": lease,
                       "deadlineUtc": self.end.isoformat(), "maxHourlyUSD": 10, "deletionReserveUSD": 30,
                       "deleteTargets": [scope]} for major, lease, scope in zip((17, 18), leases, self.scopes, strict=True)],
        }
        if estimate:
            cfg.update(monthlyLimitUSD=5250, costPostingPolicy=mod["_guard"]["P2_ESTIMATE_POLICY"])
        elif neo4j:
            cfg["monthlyLimitUSD"] = 5250
        digest = mod["_guard"]["settings_sha256"](cfg)
        self.account = preserved + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
        runbook = f"EnforceP2-{wave}-{digest[:16]}"
        rb = self.account + "/runbooks/" + runbook
        self.content = rb + "/content"
        expires = (self.end + timedelta(hours=4)).isoformat()
        published = b"def approved_fixture_only(): pass\n"
        self.responses = {rb: self.resource(rb, {"state": "Published"}), self.content: published}
        schedules = []
        for i in range(4):
            name = f"p2-{wave}-{source}-q{i}"
            path = self.account + "/schedules/" + name
            start = (self.started + timedelta(minutes=15 * i)).isoformat()
            link = self.account + "/jobSchedules/" + str(uuid.uuid5(uuid.NAMESPACE_URL, path + "/" + runbook))
            schedules.append({"schedule": path, "link": link, "startUtc": start})
            self.responses[path] = self.resource(path, {"isEnabled": True, "frequency": "Hour", "interval": 1,
                                                        "startTime": start, "expiryTime": expires, "timeZone": "Etc/UTC"})
            self.responses[link] = self.resource(link, {"runbook": {"name": runbook}, "schedule": {"name": name}})
        self.enrollment = {
            "settings": cfg,
            "guard": {"runbook": runbook, "guardConfigSha256": digest, "enrolledDeletionScopes": self.scopes,
                      "publishedSourceSha256": hashlib.sha256(published).hexdigest()},
            "schedules": schedules, "firstScheduledUtc": self.started.isoformat(), "expiresUtc": expires,
        }
        loader = self.scopes[0] + f"/providers/Microsoft.Compute/virtualMachines/afhp2-{wave}-{source}-pg17"
        self.lane = SimpleNamespace(loader=loader, lease_id=leases[0], guard_sha=digest,
                                    start=self.started, deadline=self.end)
        listing = self.account + "/jobs"
        scheduled = listing + "/SCH_2"
        job = self.resource(scheduled, {
            "runbook": {"name": runbook}, "status": "Completed",
            "creationTime": (self.now - timedelta(minutes=5)).isoformat(),
            "endTime": (self.now - timedelta(minutes=4)).isoformat(),
        })
        self.jobs = self.responses[listing] = {"value": [{**job, "name": "SCH_2"}]}
        self.output = [
            {"guardConfigSha256": digest, "waveId": wave, "enrolledDeletionScopes": self.scopes},
            {"reportedMtdUSD": 950, "conservativeMtdUSD": 1380, **({"monthlyLimitUSD": 5250} if neo4j else {})},
            *({"scope": scope, "leaseId": lease, "decision": "retain"} for scope, lease in zip(self.scopes, leases, strict=True)),
        ]
        self.responses[scheduled + "/output"] = self.output
        self.read_paths = []

    def resource(self, path, properties):
        return {"id": path, "properties": properties}

    def get(self, token, uri, seconds):
        self.assertEqual(token, "mock")
        self.assertTrue(0 < seconds <= 8)
        path, query = uri.split("?", 1)
        self.assertTrue(query.startswith("api-version=2024-10-23"))
        self.assertTrue(path.startswith(self.account + "/"))
        self.read_paths.append(path)
        value = self.responses[path]
        if isinstance(value, bytes):
            return value
        if isinstance(value, list):
            return b"".join(json.dumps(line).encode() + b"\n" for line in value)
        return json.dumps(value).encode()

    def check(self, projection=1540, *, source="postgresql"):
        raw = json.dumps(self.enrollment).encode()
        guard = mod["GuardReadback"](
            raw, hashlib.sha256(raw).hexdigest(), projection, source=source, now=lambda: self.now,
            read_token=lambda subscription, seconds: ("mock", self.now + timedelta(hours=1)), get=self.get,
        )
        return guard(self.lane, timedelta(minutes=301))

    def test_requires_exact_schedules_and_fresh_projected_retain(self):
        result = self.check()
        self.assertEqual(result["jobId"], self.account + "/jobs/SCH_2")
        self.assertEqual(result["projectionUSD"], "1540")
        for entry in self.enrollment["schedules"]:
            self.assertIn(entry["link"], self.read_paths)
            self.assertIn(entry["schedule"], self.read_paths)

    def test_neo4j_guard_binds_the_exact_loader_and_requires_posted_cost(self):
        self.configure(source="neo4j44")
        with self.assertRaisesRegex(ValueError, "guard enrollment differs"):
            self.check()
        original = self.lane.loader
        self.lane.loader = original + "-source"
        with self.assertRaisesRegex(ValueError, "not enrolled"):
            self.check(source="neo4j44")
        self.assertFalse(self.read_paths)
        self.lane.loader = original
        self.assertEqual(self.check(source="neo4j44")["reportedMtdUSD"], "950")
        self.output[1].update(reportedMtdUSD=None, costBasis="estimate-no-posted-rows")
        with self.assertRaisesRegex(ValueError, "unexpected basis"):
            self.check(source="neo4j44")

    def test_neo4j_guard_cannot_admit_another_source_or_longer_lease(self):
        self.configure(source="neo4j44")
        cfg = self.enrollment["settings"]
        guard = mod["_guard"]["validate_p2_wave"]
        guard(cfg)
        cfg["lanes"][0]["deadlineUtc"] = (self.end + timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "approved 16-hour Neo4j"):
            guard(cfg)
        cfg["lanes"][0]["deadlineUtc"] = self.end.isoformat()
        cfg["lanes"][1]["source"] = "neo4j526"
        with self.assertRaisesRegex(ValueError, "approved 16-hour Neo4j"):
            guard(cfg)

    def test_exact_neo4j_lease_cannot_cross_the_observed_stop_or_roll_to_another_day(self):
        self.configure(source="neo4j44")
        cfg = self.enrollment["settings"]
        guard = mod["_guard"]["validate_p2_wave"]
        boundary = self.started + timedelta(minutes=15)
        for start, admissible in (
            (boundary, True), (boundary + timedelta(minutes=1), False),
            (boundary + timedelta(days=1), False), (boundary - timedelta(hours=8), False),
        ):
            with self.subTest(start=start):
                settings = {**cfg, "startedAtUtc": start.isoformat(), "lanes": [
                    {**lane, "deadlineUtc": (start + timedelta(hours=16)).isoformat()} for lane in cfg["lanes"]
                ]}
                if admissible:
                    guard(settings)
                else:
                    with self.assertRaisesRegex(ValueError, "observed AutoStop"):
                        guard(settings)

    def neo4j_plan(self):
        self.configure(source="neo4j44")
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        candidate, output = root / "candidate", root / "plan"
        candidate.mkdir()
        assets = {}
        for name in ("horizondb-scale-guard.py", "horizondb-p2-render-guard.py",
                     "horizondb-p2-postgresql-guard-readback.py", "prepare-horizondb-p2-neo4j44-enrollment.py",
                     "horizondb-p2-postgresql-marker-transport.py", "horizondb-p2-postgresql-restart-evidence.py",
                     "horizondb-p2-postgresql-network.py", *neo4j_prepare["VALIDATION_TOOLS"], *neo4j_prepare["PREFLIGHT_TOOLS"],
                     "verify-horizondb-p2-neo4j44-enrollment.py", neo4j_prepare["ENROLL_APPLY_TOOL"], neo4j_prepare["WORKERS_APPLY_TOOL"],
                     "verify-horizondb-p2-neo4j44-writer-link.py",
                     "horizondb-p2-neo4j44-writer-guest.py",
                     "verify-horizondb-p2-neo4j44-source-handoff.py",
                     "verify-horizondb-p2-neo4j44-retirement.py", "prepare-horizondb-p2-neo4j44-source.py",
                     neo4j_prepare["DETACH_TOOL"], neo4j_prepare["SOURCE_APPLY_TOOL"], neo4j_prepare["WRITERS_APPLY_TOOL"],
                     neo4j_prepare["WRITER_SETUP_TOOL"], neo4j_prepare["RETIRE_TOOL"],
                     "horizondb-p2-neo4j44-trust.py", *neo4j_prepare["SOURCE_BEFORE_TOOLS"],
                     neo4j_prepare["CLEAN_REVIEW_TOOL"], *neo4j_prepare["CLEAN_EVIDENCE_TOOLS"], neo4j_prepare["COMMAND_TOOL"],
                     *neo4j_prepare["COMMAND_DEPENDENCIES"], *neo4j_prepare["loader_assets"]["GUEST_FILES"],
                     neo4j_prepare["loader_assets"]["BUILD"]):
            assets[name] = (HERE / name).read_bytes()
        for name in neo4j_prepare["TEMPLATES"].values():
            assets[name] = (HERE / name).read_bytes() if name.endswith(".sh") else b'{"fixtureOnly":true}\n'
        assets["horizon-writer-probe"] = b"sealed probe fixture"
        assets["qualification.test"] = b"sealed qualification fixture"
        assets["portablefixture-delta"] = b"sealed exporter fixture"
        assets["BASE_COMMIT"] = (neo4j_prepare["loader_assets"]["BASE"] + "\n").encode()
        packing = neo4j_prepare["loader_assets"]
        wave = self.enrollment["settings"]["waveId"]
        go_ips = neo4j_prepare["preview"]["NEO4J44_SOURCES"]
        assets[packing["ADMISSION_SOURCE"]] = (
            'package simulation_test\n\nconst (\n'
            f'\tp2Neo4j44CleanWave = "{wave}"\n'
            f'\tp2Neo4j44CleanPG17 = "{go_ips[17][1]}"\n'
            f'\tp2Neo4j44CleanPG18 = "{go_ips[18][1]}"\n'
            ')\n'
        ).encode()
        assets[packing["CLEAN_SOURCE"]] = b'const p2Neo4j44CleanProfile = p2Neo4j44CleanWave + "-neo4j44-clean-6h"\n'
        assets[packing["PROBE_SOURCE"]] = f'package main\n\nconst neo4j44Wave = "{wave}"\n'.encode()
        for name in packing["PORTABLE_OVERLAY"]:
            assets[f"portable-overlay/{name}"] = b"package fixture\n"
        for mode in neo4j_prepare["TARGET_ORACLES"]:
            assets[f"{mode}-target-oracle.json"] = f"sealed {mode} target oracle fixture".encode()
        manifest = b""
        for name, content in assets.items():
            path = candidate / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
            manifest += f"{hashlib.sha256(content).hexdigest()}  ./{name}\n".encode()
        (candidate / "SHA256SUMS").write_bytes(manifest)
        candidate_sha = hashlib.sha256(manifest).hexdigest()
        key = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + bytes(range(32))
        proposal = {"guardSettings": self.enrollment["settings"], "sshPublicKey": "ssh-ed25519 " + base64.b64encode(key).decode(),
                    "approvedProjectedMtdUSD": 1540, "allowApprovedNatFallback": False, "automationPrincipal": str(uuid.UUID(int=42))}
        digest = neo4j_prepare["prepare"](proposal, candidate, candidate_sha, output)
        return candidate, candidate_sha, proposal, output, digest

    def test_neo4j_preparation_pins_cleanup_and_does_not_apply_autostop_exception(self):
        candidate, candidate_sha, proposal, output, digest = self.neo4j_plan()
        body = (output / "prepared.json").read_bytes()
        self.assertEqual(hashlib.sha256(body).hexdigest(), digest)
        prepared = json.loads(body)
        self.assertFalse(prepared["live"])
        self.assertEqual(prepared["guard"]["enrolledDeletionScopes"], self.scopes)
        self.assertEqual(prepared["schedules"][2]["schedule"], self.enrollment["schedules"][2]["schedule"])
        self.assertEqual(prepared["lastPrelaunchUtc"], (self.started + timedelta(hours=6, minutes=13, seconds=30)).isoformat())
        for name in ("enroll", "workers", "writers"):
            values = json.loads((output / f"{name}.parameters.json").read_bytes())["parameters"]
            self.assertEqual(values["source"], {"value": "neo4j44"})
            self.assertEqual(values["postgresqlAutoStopException"], {"value": False})
            self.assertEqual(values["allowApprovedNatFallback"], {"value": False})
        for lane in proposal["guardSettings"]["lanes"]:
            major = str(lane["targetMajor"])
            values = json.loads((output / f"writer-link-pg{major}.parameters.json").read_bytes())["parameters"]
            self.assertEqual(values, {"major": {"value": major}, "leaseId": {"value": lane["leaseId"]}})
        with self.assertRaisesRegex(ValueError, "without a NAT fallback"):
            neo4j_prepare["prepare"]({**proposal, "allowApprovedNatFallback": True}, candidate, candidate_sha,
                                     output.parent / "public-plan")
        (candidate / neo4j_prepare["TEMPLATES"]["wave.arm.json"]).write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "reviewed SHA-256"):
            neo4j_prepare["prepare"](proposal, candidate, candidate_sha, output.parent / "other")
        self.assertFalse((output.parent / "other").exists())

    def test_neo4j_preparation_rejects_resealed_foreign_go_lane(self):
        candidate, _, proposal, output, _ = self.neo4j_plan()
        packing = neo4j_prepare["loader_assets"]
        manifest_path = candidate / "SHA256SUMS"
        manifest = manifest_path.read_bytes()
        digest = neo4j_prepare["sha"]
        stale = [
            ("ADMISSION_SOURCE", "p2Neo4j44CleanWave", neo4j_prepare["WAVE"], "20261203-w99"),
            *(("ADMISSION_SOURCE", f"p2Neo4j44CleanPG{major}", ip, "10.86.2.244")
              for major, (_, ip) in neo4j_prepare["preview"]["NEO4J44_SOURCES"].items()),
            ("PROBE_SOURCE", "neo4j44Wave", neo4j_prepare["WAVE"], "20261203-w99"),
            ("CLEAN_SOURCE", "p2Neo4j44CleanProfile", 'p2Neo4j44CleanWave + "-neo4j44-clean-6h"', '"20261203-w99-neo4j44-clean-6h"'),
        ]
        rejected = output.parent / "stale"
        for asset, name, approved, foreign in stale:
            with self.subTest(name=name):
                source = candidate / packing[asset]
                original = source.read_bytes()
                edited = original.replace(approved.encode(), foreign.encode())
                source.write_bytes(edited)
                updated = manifest.replace(digest(original).encode(), digest(edited).encode())
                manifest_path.write_bytes(updated)
                with self.assertRaisesRegex(ValueError, name):
                    neo4j_prepare["prepare"](proposal, candidate, digest(updated), rejected)
                self.assertFalse(rejected.exists())
                source.write_bytes(original)

    def test_neo4j_enrollment_preflight_requires_absence_posted_cost_and_exact_quota(self):
        _, _, _, state, plan_sha = self.neo4j_plan()
        plan = json.loads((state / "prepared.json").read_bytes())
        settings = plan["settings"]
        wave = settings["waveId"]
        sub = f"/subscriptions/{SUB}"
        now = self.started - timedelta(minutes=20)
        validation_dir = state.parent / "validated"
        policy_dir = state.parent / "policy"
        out = state.parent / "preflight"
        deployment = f"{sub}/providers/Microsoft.Resources/deployments/p2-{wave}-neo4j44-enroll"
        preview = neo4j_prepare["preview"]
        changes = []
        for lane, scope in zip(settings["lanes"], self.scopes, strict=True):
            tags = {"qualificationLease": lane["leaseId"], "application": "agefreighter", "campaign": "afhs-20261118",
                    "phase": "p2", "source": "neo4j44", "targetMajor": str(lane["targetMajor"]), "waveId": wave}
            role, shape = preview["role"](scope, self.account, "horizon-p2-lease-guard", sub, preview["GUARD_ROLE"])
            changes.extend(({"resourceId": scope, "changeType": "Create",
                             "after": {"id": scope, "location": "japaneast", "tags": tags}},
                            {"resourceId": role, "changeType": "Create", "after": self.resource(role, {
                                **shape["properties"], "principalId": plan["automationPrincipal"], "principalType": "ServicePrincipal",
                            })}))

        def verify_stage(argv, *, timeout):
            self.assertGreater(timeout, 0)
            if argv[1] == "rest":
                self.assertEqual(argv[:4], ["az", "rest", "--method", "get"])
                return b'{"value":[]}'
            self.assertEqual(argv[:3], ["az", "deployment", "sub"])
            if argv[3] == "validate":
                return json.dumps(self.resource(deployment, {"provisioningState": "Succeeded"})).encode()
            self.assertEqual(argv[3], "what-if")
            return json.dumps({"status": "Succeeded", "changes": changes}).encode()

        sha = neo4j_prepare["sha"]
        policy_sha = neo4j_validate["inspect_policy"](state, plan_sha, "enroll", None, policy_dir, now=lambda: now, run=verify_stage)
        validation_sha = neo4j_validate["validate"](state, plan_sha, "enroll", None, None, policy_dir / "policy-candidate.json",
                                                     policy_sha, validation_dir, now=lambda: now, run=verify_stage)
        raw = neo4j_prepare["json_bytes"]({
            "format": neo4j_preflight["COMMITMENTS"], "preparedSha256": plan_sha, "subscriptionId": SUB, "waveId": wave,
            "reviewedAtUtc": now.isoformat(), "billingMonthUtc": now.strftime("%Y-%m"),
            "additionalCommitments": [{"reference": "fixture-pending", "basis": "Independent fixture review", "amountUSD": "50"}],
        })
        commitments = state.parent / "commitments.json"
        commitments.write_bytes(raw)
        disk = settings["preservedEvidenceDiskId"]
        docs = {
            self.account: {"id": self.account, "location": "japaneast",
                           "identity": {"type": "SystemAssigned", "principalId": plan["automationPrincipal"]}},
            disk: {**self.resource(disk, {"provisioningState": "Succeeded"}), "location": "japaneast"},
        }
        absent = {deployment, *self.scopes, *plan["sourceSubnets"].values(), self.content.removesuffix("/content"),
                  *(entry[key] for entry in plan["schedules"] for key in ("schedule", "link"))}
        seen = set()
        rows = [[int(now.strftime("%Y%m%d")), 950, "USD"]]
        limit = {"cores": 40, "standardDDSv5Family": 50, "standardEBDSv5Family": 50}
        used = {"cores": 8, "standardDDSv5Family": 34, "standardEBDSv5Family": 34}

        def request(token, method, uri, seconds):
            self.assertEqual((token, method), ("mock", "GET"))
            self.assertTrue(0 < seconds <= 8)
            path = uri.split("?", 1)[0]
            self.assertIn(path, {*docs, *absent})
            seen.add(path)
            return docs.get(path)

        def az(argv, *, timeout):
            self.assertGreater(timeout, 0)
            if argv[1] == "rest":
                self.assertEqual(argv[:4], ["az", "rest", "--method", "post"])
                self.assertIn(f"{sub}/providers/Microsoft.CostManagement/query?", argv[argv.index("--url") + 1])
                query = json.loads(argv[argv.index("--body") + 1])
                self.assertEqual(query["type"], "ActualCost")
                return json.dumps(self.resource(sub + "/providers/Microsoft.CostManagement/query/fixture", {
                    "columns": [{"name": name} for name in ("UsageDate", "PreTaxCost", "Currency")], "rows": rows,
                })).encode()
            self.assertEqual(argv[:2], ["az", "quota"])
            self.assertEqual(argv[argv.index("--scope") + 1], sub + "/providers/Microsoft.Compute/locations/japaneast")
            prop, values = ("limit", limit) if argv[2] == "list" else ("usages", used)
            return json.dumps([{"name": name, "properties": {prop: {"value": value}}} for name, value in values.items()]).encode()

        def check(current=now):
            return neo4j_preflight["preflight"](state, plan_sha, validation_dir / "validation.json", validation_sha,
                                                commitments, sha(raw), out, now=lambda: current, run=az, request=request,
                                                read_token=lambda *_: ("mock", now + timedelta(hours=1)))

        with self.assertRaisesRegex(ValueError, "original enrollment window"):
            check(self.started - timedelta(minutes=10))
        self.assertFalse(seen)
        intent = state / "enrollment-apply-intent.json"
        intent.write_text("{}")
        with self.assertRaisesRegex(ValueError, "already been attempted"):
            check()
        self.assertFalse(seen)
        intent.unlink()
        reused = plan["schedules"][3]["link"]
        docs[reused] = {"id": reused}
        with self.assertRaisesRegex(ValueError, "already exists"):
            check()
        del docs[reused]
        rows[0][1] = 951
        with self.assertRaisesRegex(ValueError, "exceeds the approved baseline"):
            check()
        previous = rows.pop()
        with self.assertRaisesRegex(ValueError, "nonempty daily USD"):
            check()
        previous[1] = 950
        rows.append(previous)
        used["standardEBDSv5Family"] += 1
        with self.assertRaisesRegex(ValueError, "Insufficient Japan East quota"):
            check()
        self.assertFalse(out.exists())
        used["standardEBDSv5Family"] -= 1
        seen.clear()
        digest = check()
        proof = json.loads(neo4j_prepare["pinned"](out / "preflight.json", digest))
        self.assertEqual(set(proof["absentResourceIds"]), absent)
        self.assertEqual(seen, absent | {disk, self.account})
        self.assertEqual(proof["regionalQuota"]["requested"], {"cores": 32, "standardDDSv5Family": 16, "standardEBDSv5Family": 16})
        self.assertEqual(proof["postedMtdUSD"], "950")
        self.assertFalse(proof["deploymentAuthorized"])
        neo4j_prepare["pinned"](out / "posted-cost-response.json", proof["costResponseSha256"])
        self.exercise_neo4j_enrollment_apply(state, plan, plan_sha, out / "preflight.json", digest, validation_dir / "validation.json",
                                             validation_sha, commitments, sha(raw), docs, changes, deployment, az, now)

    def exercise_neo4j_enrollment_apply(self, state, plan, plan_sha, proof, digest, validation_path, validation_sha,
                                       commitments, commitments_sha, docs, changes, deployment, az, now):
        approval_path = state.parent / "enrollment-approval.json"
        expiry = now + timedelta(minutes=10)
        wave = plan["settings"]["waveId"]
        approval_path.write_bytes(neo4j_prepare["json_bytes"]({
            "format": neo4j_apply["APPROVAL"], "applyEmptyEnrollment": True, "stateDir": str(state), "waveId": wave,
            "subscriptionId": SUB, "deploymentId": deployment, "preparedSha256": plan_sha, "preflightSha256": digest,
            "validationSha256": validation_sha, "commitmentsSha256": commitments_sha,
            "approvedAtUtc": now.isoformat(), "expiresAtUtc": expiry.isoformat(),
        }))
        approval_sha = neo4j_prepare["sha"](approval_path.read_bytes())
        claim = state / "enrollment-apply-intent.json"
        writes = []
        runbook = self.content.removesuffix("/content")
        draft = runbook + "/draft/content"
        last_link = plan["schedules"][-1]["link"]

        def arm(token, method, uri, seconds, *, body=None, request_id=None, cutoff=None):
            self.assertEqual(token, "mock")
            self.assertTrue(0 < seconds <= 8)
            path = uri.split("?", 1)[0]
            row = docs.get(path)
            if method == "GET":
                return (404, b"") if row is None else (200, row if isinstance(row, bytes) else json.dumps(row).encode())
            self.assertEqual(claim.stat().st_mode & 0o777, 0o600)
            self.assertEqual(cutoff, expiry)
            saved = json.loads(claim.read_bytes())["operations"][path]
            self.assertEqual(saved["clientRequestId"], request_id)
            self.assertEqual(saved["method"], method)
            wire = b"" if body is None else body if isinstance(body, bytes) else neo4j_prepare["json_bytes"](body)
            self.assertEqual(saved["bodySha256"], neo4j_prepare["sha"](wire))
            self.assertIsNone(row)
            writes.append(path)
            if path == deployment:
                self.assertEqual(body["properties"]["parameters"]["stage"], {"value": "enroll"})
                self.assertEqual(body["properties"]["template"], json.loads((state / "wave.arm.json").read_bytes()))
                docs[path] = {**self.resource(path, {"provisioningState": "Succeeded", "mode": "Incremental"}),
                              "location": "japaneast"}
                for change in changes:
                    resource = change["after"]
                    rid = change["resourceId"]
                    if rid in self.scopes:
                        docs[rid] = {**resource, "properties": {"provisioningState": "Succeeded"}}
                        docs[rid + "/resources"] = {"value": []}
                    else:
                        role_list, _ = rid.rsplit("/", 1)
                        scope = rid.split("/providers/")[0]
                        docs[role_list] = {"value": [{**resource, "properties": {**resource["properties"], "scope": scope}}]}
                return 201, b""
            if path == draft:
                docs[path] = body
                return 202, b""
            if path == runbook + "/publish":
                self.assertEqual(docs[draft], (state / "guard.py").read_bytes())
                docs[self.content] = docs[draft]
                docs[runbook]["properties"]["state"] = "Published"
                return 202, b""
            if path == runbook:
                body = {**body, "properties": {**body["properties"], "state": "New"}}
            else:
                self.assertIn(self.content, docs)
            docs[path] = {"id": path, **body}
            if path == last_link:
                raise TimeoutError("link was accepted but response was lost")
            return 201, b""

        def run(argv, *, timeout):
            if argv[:4] == ["az", "rest", "--method", "get"]:
                return json.dumps({"value": policy}).encode()
            return az(argv, timeout=timeout)

        def operator(when=now):
            return neo4j_apply["Enrollment"](state, plan_sha, lambda: when, lambda *_: ("mock", now + timedelta(hours=1)),
                                            arm, lambda _: self.fail("unexpected enrollment poll"))

        def submit(when=now):
            return operator(when).apply(approval_path, approval_sha, proof, validation_path, commitments, run)

        with self.assertRaisesRegex(ValueError, "approval or preflight expired"):
            submit(self.started - timedelta(minutes=10))
        policy = [{"id": f"/subscriptions/{SUB}/providers/Microsoft.Authorization/policyAssignments/drift",
                   "properties": {"policyDefinitionId": "/providers/Microsoft.Authorization/policyDefinitions/test"}}]
        with self.assertRaisesRegex(ValueError, "Policy changed"):
            submit()
        self.assertFalse(claim.exists())
        self.assertEqual(writes, [])
        policy = []
        with self.assertRaisesRegex(ValueError, "submission unconfirmed"):
            submit()
        self.assertEqual(writes, list(operator().operations))
        with self.assertRaisesRegex(ValueError, "already attempted"):
            submit()
        intent_sha = neo4j_prepare["sha"](claim.read_bytes())
        reconciliation = operator(self.started).observe(intent_sha)
        self.assertFalse(reconciliation["scheduledRetainVerified"])
        self.assertEqual(reconciliation["intentSha256"], intent_sha)
        self.assertEqual(len(reconciliation["scopedRoleAssignmentIds"]), 2)
        self.assertFalse((state / "live-enrollment.json").exists())
        docs[last_link]["properties"]["runOn"] = "different-worker"
        with self.assertRaisesRegex(ValueError, "schedule link differs"):
            operator(self.started).observe(intent_sha)
        self.assertEqual(len(writes), 12)

    def test_neo4j_enrollment_transport_never_sends_after_connection_crosses_cutoff(self):
        send = neo4j_apply["arm"]
        cutoff = self.now + timedelta(seconds=1)
        with patch("http.client.HTTPSConnection") as https:
            connection = https.return_value
            with patch.dict(send.__globals__, utc=lambda: cutoff):
                with self.assertRaisesRegex(ValueError, "cutoff passed"):
                    send("mock", "PUT", "/test", 1, body={}, request_id=str(uuid.uuid4()), cutoff=cutoff)
            connection.connect.assert_called_once()
            connection.request.assert_not_called()
            connection.close.assert_called_once()

    def test_neo4j_guard_readback_requires_empty_groups_roles_and_scheduled_retain(self):
        _, _, _, output, digest = self.neo4j_plan()
        state = self.enrollment["settings"]
        principal = str(uuid.UUID(int=42))
        account = {"id": self.account, "location": "japaneast",
                   "identity": {"principalId": principal, "type": "SystemAssigned"}}
        readonly = {self.account: account}
        self.responses[self.content] = (output / "guard.py").read_bytes().removesuffix(b"\n")
        for lane, scope in zip(state["lanes"], self.scopes, strict=True):
            tags = {"qualificationLease": lane["leaseId"], "application": "agefreighter", "campaign": "afhs-20261118",
                    "phase": "p2", "source": "neo4j44", "targetMajor": str(lane["targetMajor"]), "waveId": state["waveId"]}
            readonly[scope] = {"id": scope, "location": "japaneast", "tags": tags, "properties": {"provisioningState": "Succeeded"}}
            readonly[scope + "/resources"] = {"value": []}
            role_path = scope + "/providers/Microsoft.Authorization/roleAssignments"
            role_id, shape = neo4j_prepare["preview"]["role"](
                scope, self.account, "horizon-p2-lease-guard", f"/subscriptions/{SUB}", neo4j_verify["CONTRIBUTOR"],
            )
            readonly[role_path] = {"value": [{"id": role_id, "properties": {
                **shape["properties"], "scope": scope, "principalId": principal, "principalType": "ServicePrincipal",
            }}]}

        def get(token, uri, seconds):
            path = uri.split("?", 1)[0]
            return json.dumps(readonly[path]).encode() if path in readonly else self.get(token, uri, seconds)

        def verify(enrollment_sha=None):
            return neo4j_verify["verify"](output, digest, enrollment_sha=enrollment_sha, get=get, now=lambda: self.now,
                                           read_token=lambda _sub, _seconds: ("mock", self.now + timedelta(hours=1)))

        proof = verify()
        self.assertEqual(proof["latestScheduledRetain"]["jobId"], self.account + "/jobs/SCH_2")
        self.assertEqual(len(proof["scopedRoleAssignmentIds"]), 2)
        live = neo4j_prepare["json_bytes"](proof)
        (output / "live-enrollment.json").write_bytes(live)
        live_sha = hashlib.sha256(live).hexdigest()
        retained = self.account.split("/providers/")[0]
        vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
        subnets = [{"id": vnet + "/subnets/tiny"}]
        readonly[retained + "/resources"] = {"value": [{"id": vnet}, {"id": self.account}]}
        readonly[vnet] = self.resource(vnet, {"provisioningState": "Succeeded", "subnets": subnets})
        receipt, reviews = verify(live_sha)
        self.assertEqual(receipt["enrollmentSha256"], live_sha)
        self.assertEqual(reviews["subnets.review.json"]["ignoredResourceIds"], sorted([vnet, self.account], key=str.lower))
        self.assertEqual(reviews["workers.review.json"]["ignoredResourceIds"], self.scopes)
        for name, spec in reviews.items():
            self.assertEqual(receipt["reviewsSha256"][name], hashlib.sha256(neo4j_prepare["json_bytes"](spec)).hexdigest())
        worker_reviews = output / "worker-reviews"
        worker_reviews.mkdir(mode=0o700)
        for name, spec in reviews.items():
            (worker_reviews / name).write_bytes(neo4j_prepare["json_bytes"](spec))
        receipt_raw = neo4j_prepare["json_bytes"](receipt)
        (worker_reviews / "review-inputs.json").write_bytes(receipt_raw)
        worker_inputs = neo4j_validate["stage_inputs"](output, digest, "workers", None, neo4j_prepare["sha"](receipt_raw))
        self.assertEqual(set(worker_inputs[6]), {"subnets", "workers"})
        self.assertEqual(worker_inputs[4], [retained, *self.scopes])
        subnets.append({"id": vnet + "/subnets/p2-neo4j44-pg18"})
        with self.assertRaisesRegex(ValueError, "source subnet already exists"):
            verify(live_sha)
        subnets.pop()
        readonly[retained + "/resources"]["nextLink"] = "page-2"
        with self.assertRaisesRegex(ValueError, "inventory is incomplete"):
            verify(live_sha)
        del readonly[retained + "/resources"]["nextLink"]
        resources = readonly[self.scopes[0] + "/resources"]["value"]
        resources.append({"type": "Microsoft.Compute/virtualMachines"})
        with self.assertRaisesRegex(ValueError, "before|precede"):
            verify()
        resources.clear()
        role = readonly[self.scopes[1] + "/providers/Microsoft.Authorization/roleAssignments"]["value"][0]["properties"]
        original = role["principalId"]
        role["principalId"] = str(uuid.UUID(int=43))
        with self.assertRaisesRegex(ValueError, "retirement role"):
            verify()
        role["principalId"] = original
        self.output[-1]["decision"] = "deadline"
        with self.assertRaisesRegex(ValueError, "retain"):
            verify()
        self.output[-1]["decision"] = "retain"
        self.exercise_neo4j_worker_placement(output, digest, live_sha, receipt_raw, readonly, vnet)

    def exercise_neo4j_worker_placement(self, state, prepared, enrollment, review_raw, rows, vnet):
        sha = neo4j_prepare["sha"]
        encode = neo4j_prepare["json_bytes"]
        input_sha = sha(review_raw)
        wave = neo4j_prepare["WAVE"]
        net = vnet.rsplit("/virtualNetworks/", 1)[0]
        nat, nsg = net + "/natGateways/afht-20261118-nat", net + "/networkSecurityGroups/afht-20261118-nsg"
        tiny = vnet + "/subnets/tiny"
        rows[vnet]["location"] = "japaneast"
        rows[vnet]["properties"]["subnets"] = [self.resource(tiny, {"natGateway": {"id": nat}, "networkSecurityGroup": {"id": nsg}})]
        for rid in (nat, nsg):
            rows[rid] = self.resource(rid, {"provisioningState": "Succeeded"})
        planned = {"subnets": [], "workers": []}
        live_workers = {}
        preview = neo4j_prepare["preview"]

        def create(stage, rid, body):
            planned[stage].append({"resourceId": rid, "changeType": "Create", "after": {"id": rid, **body}})

        for lane, scope in zip(self.enrollment["settings"]["lanes"], self.scopes, strict=True):
            major = lane["targetMajor"]
            subnet = vnet + f"/subnets/p2-neo4j44-pg{major}"
            create("subnets", subnet, {"properties": {
                "addressPrefix": f"10.86.2.{32 if major == 17 else 48}/28", "defaultOutboundAccess": False,
                "privateEndpointNetworkPolicies": "Enabled",
            }})
            name = f"afhp2-{wave}-neo4j44-pg{major}"
            provider = scope + "/providers/"
            comp = provider + "Microsoft.Compute/"
            vm, nic = comp + "virtualMachines/" + name, provider + "Microsoft.Network/networkInterfaces/" + name + "-nic"
            uami = provider + "Microsoft.ManagedIdentity/userAssignedIdentities/" + name
            tags = rows[scope]["tags"]
            specifications = preview["vm_resources"](scope, name, tags, tiny, self.end.strftime("%H%M"), identity=uami)
            storage = specifications[vm]["properties"]["storageProfile"]
            storage.update(diskControllerType="SCSI", dataDisks=[])
            os_disk = comp + "disks/" + name + "-os"
            storage["osDisk"]["managedDisk"] = {"id": os_disk}
            live_workers[os_disk] = {"id": os_disk, "location": "japaneast", "managedBy": vm,
                                     "properties": {"provisioningState": "Succeeded", "diskSizeGB": 128, "uniqueId": str(uuid.UUID(int=major))}}
            specifications[uami] = {"location": "japaneast", "tags": tags, "properties": {}}
            for lun, suffix, size, sku, delete in ((0, "-fixture", 256, "Premium_LRS", "Delete"),
                                                    (1, "-source-data", 1024, "PremiumV2_LRS", "Detach")):
                rid = comp + "disks/" + name + suffix
                storage["dataDisks"].append({**preview["attached"](name + suffix, lun, delete), "managedDisk": {"id": rid}})
                specs = {"diskSizeGB": size, "creationData": {"createOption": "Empty"},
                         "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
                         "encryption": {"type": "EncryptionAtRestWithPlatformKey"}}
                if lun:
                    specs.update(diskIOPSReadWrite=10000, diskMBpsReadWrite=750)
                specifications[rid] = {"tags": tags, "location": "japaneast", "zones": ["1"], "sku": {"name": sku}, "properties": specs}
                live_workers[rid] = {**specifications[rid], "id": rid, "managedBy": vm, "properties": {
                    **specs, "diskState": "Attached", "provisioningState": "Succeeded", "uniqueId": str(uuid.UUID(int=major * 100 + lun)),
                }}
            for rid, body in specifications.items():
                create("workers", rid, body)
                live_workers.setdefault(rid, {"id": rid, **json.loads(encode(body))})
            live_workers[vm]["properties"].update(vmId=str(uuid.UUID(int=major * 10)), provisioningState="Succeeded")
            live_workers[vm + "/instanceView"] = {"statuses": [{"code": value} for value in ("PowerState/running", "ProvisioningState/succeeded")]}
            live_workers[nic]["properties"].update(provisioningState="Succeeded", virtualMachine={"id": vm})
            live_workers[nic]["properties"]["ipConfigurations"][0]["properties"]["privateIPAddress"] = f"10.86.1.{major}"
            live_workers[uami]["properties"] = {"tenantId": str(uuid.UUID(int=50)), "clientId": str(uuid.UUID(int=major * 20)),
                                                  "principalId": str(uuid.UUID(int=major * 30))}
            live_workers[scope + "/resources"] = {"value": [{"id": rid} for rid in (*specifications, os_disk)]}

        approved = self.now
        expires = approved + timedelta(minutes=5)
        policy_passes = []
        seen_writes = []
        operator = None

        def az(argv, *, timeout):
            self.assertGreater(timeout, 0)
            if argv[1] == "rest":
                policy_passes.append(argv[argv.index("--url") + 1])
                return b'{"value":[]}'
            if argv[1] == "quota":
                field, value = ("limit", 96) if argv[2] == "list" else ("usages", 10)
                return encode([{"name": name, "properties": {field: {"value": value}}} for name in
                               ("cores", "standardDDSv5Family", "standardEBDSv5Family")])
            stage = "workers" if argv[2] == "sub" else "subnets"
            self.assertEqual(argv[argv.index("--subscription") + 1], SUB)
            if argv[3] == "validate":
                return encode(self.resource(operator.deployments[stage], {"provisioningState": "Succeeded"}))
            self.assertEqual(argv[3], "what-if")
            return encode({"status": "Succeeded", "changes": planned[stage]})

        def arm(token, method, uri, seconds, *, body=None, request_id=None, cutoff=None):
            rid = uri.split("?", 1)[0]
            if method == "GET":
                if rid in rows:
                    return 200, encode(rows[rid])
                return (200, self.get(token, uri, seconds)) if rid in self.responses else (404, b"")
            self.assertEqual(method, "PUT")
            stage, = (stage for stage, path in operator.deployments.items() if path == rid)
            intent = json.loads((state / f"{stage}-apply-intent.json").read_bytes())
            self.assertEqual((request_id, cutoff, intent["bodySha256"]), (intent["clientRequestId"], expires, sha(encode(body))))
            self.assertEqual(body["properties"]["parameters"]["source"], {"value": "neo4j44"})
            seen_writes.append(stage)
            rows[rid] = {**self.resource(rid, {"provisioningState": "Succeeded", "mode": "Incremental", "timestamp": self.now.isoformat()}),
                         "location": "japaneast"}
            if stage == "subnets":
                for change in planned["subnets"]:
                    row = change["after"]
                    rows[row["id"]] = {**row, "properties": {**row["properties"], "provisioningState": "Succeeded"}}
                return 201, b""
            self.assertEqual(intent["regionalQuota"]["requested"], {"cores": 32, "standardDDSv5Family": 16, "standardEBDSv5Family": 16})
            self.assertEqual(intent["scheduledRetain"]["jobId"], self.account + "/jobs/SCH_2")
            rows.update(live_workers)
            raise TimeoutError("worker accepted with lost reply")

        operator = neo4j_workers["Workers"](state, prepared, input_sha, now=lambda: self.now, request=arm, run=az,
                                           read_token=lambda *_: ("mock", self.now + timedelta(hours=1)))
        policy, validated = state.parent / "worker-policy", state.parent / "worker-validation"
        policy_sha = neo4j_validate["inspect_policy"](state, prepared, "workers", None, policy, now=lambda: self.now, run=az)
        validation_sha = neo4j_validate["validate"](state, prepared, "workers", None, input_sha, policy / "policy-candidate.json",
                                                   policy_sha, validated, now=lambda: self.now, run=az)
        permit = state.parent / "approve-workers.json"
        permit.write_bytes(encode({"format": neo4j_workers["APPROVAL"], **operator.bound, "applyPrivateWorkers": True,
                                   "stateDir": str(state), "deployments": operator.deployments, "validationSha256": validation_sha,
                                   "approvedAtUtc": approved.isoformat(), "expiresAtUtc": expires.isoformat()}))
        permit_sha = sha(permit.read_bytes())

        def submit():
            return operator.apply(permit, permit_sha, validated / "validation.json")

        shadow = rows[vnet]["properties"]["subnets"]
        shadow.append(self.resource(vnet + "/subnets/p2-neo4j44-pg17", {}))
        with self.assertRaisesRegex(ValueError, "subnet already exists"):
            submit()
        self.assertEqual(seen_writes, [])
        shadow.pop()
        policy_passes.clear()
        with self.assertRaisesRegex(ValueError, "submission unconfirmed"):
            submit()
        self.assertCountEqual(seen_writes, ["subnets", "workers"])
        self.assertEqual(len(policy_passes), 6)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            submit()
        self.now += timedelta(minutes=6)
        intents = [sha((state / f"{stage}-apply-intent.json").read_bytes()) for stage in ("subnets", "workers")]
        receipt = operator.observe(*intents)
        self.assertTrue(receipt["workersVerified"])
        self.assertEqual([row["loaderIPv4"] for row in receipt["lanes"]], ["10.86.1.17", "10.86.1.18"])
        source_disk = receipt["lanes"][1]["diskIds"]["source"]
        rows[source_disk]["properties"]["uniqueId"] = receipt["lanes"][0]["diskUniqueIds"]["source"]
        with self.assertRaisesRegex(ValueError, "physical disks are not independent"):
            operator.observe(*intents)
        self.assertEqual(seen_writes, ["subnets", "workers"])

    def test_neo4j_writer_readback_rejects_another_endpoint_and_public_access(self):
        _, _, _, output, digest = self.neo4j_plan()
        state = self.enrollment["settings"]
        scope, lane = self.scopes[1], state["lanes"][1]
        name = "afhp2-20261202-w01-neo4j44-pg18"
        cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + name
        pool = cluster + "/pools/writer"
        subnet = self.account.split("/providers/")[0] + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"
        endpoint = scope + "/providers/Microsoft.Network/privateEndpoints/" + name + "-pe"
        nic = scope + "/providers/Microsoft.Network/networkInterfaces/" + name + "-pe-nic"
        host = name + ".rw.testid.japaneast.horizondb.azure.com"
        tag = {"qualificationLease": lane["leaseId"]}
        link = {"privateLinkServiceId": cluster, "groupIds": [name], "privateLinkServiceConnectionState": {"status": "Approved"}}
        config = {"subnet": {"id": subnet}, "privateIPAddress": "10.86.1.12"}
        bodies = {
            cluster: {**self.resource(cluster, {"provisioningState": "Succeeded", "postgreSqlVersion": "18",
                                               "network": {"publicAccess": "Disabled"}}), "tags": tag},
            pool: self.resource(pool, {"state": "Ready"}),
            cluster + "/endpoints": {"value": [{"properties": {"scope": "Cluster", "role": "ReadWrite",
                                                                "fullyQualifiedDomainName": host}}]},
            endpoint: {**self.resource(endpoint, {"provisioningState": "Succeeded", "subnet": {"id": subnet},
                                                 "networkInterfaces": [{"id": nic}],
                                                 "privateLinkServiceConnections": [{"properties": link}]}), "tags": tag},
            nic: self.resource(nic, {"provisioningState": "Succeeded", "privateEndpoint": {"id": endpoint},
                                     "ipConfigurations": [{"properties": config}]}),
        }

        def verify():
            return neo4j_writer["verify"](output, digest, 18, now=lambda: self.now,
                                           request=lambda _token, _method, uri, _seconds: bodies[uri.split("?")[0]],
                                           read_token=lambda _sub, _seconds: ("mock", self.now + timedelta(hours=1)))

        proof = verify()
        self.assertEqual((proof["writerHost"], proof["writerPrivateIPv4"]), (host, "10.86.1.12"))
        link["groupIds"] = [name.removesuffix("18") + "17"]
        with self.assertRaisesRegex(ValueError, "read-write subresource"):
            verify()
        link["groupIds"] = [name]
        config["privateIPAddress"] = "10.86.2.50"
        with self.assertRaisesRegex(ValueError, "exact subnet"):
            verify()
        bodies[cluster]["properties"]["network"]["publicAccess"] = "Enabled"
        with self.assertRaisesRegex(ValueError, "public access disabled"):
            verify()

    def check_neo4j_writer_link(self, state, digest, live_sha, writers_sha, docs, absent, request, cloud):
        lane = self.enrollment["settings"]["lanes"][0]
        scope, name = self.scopes[0], "afhp2-20261202-w01-neo4j44-pg17"
        cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + name
        pool = cluster + "/pools/writer"
        endpoint = scope + "/providers/Microsoft.Network/privateEndpoints/" + name + "-pe"
        nic = scope + "/providers/Microsoft.Network/networkInterfaces/" + name + "-pe-nic"
        subnet = self.account.split("/providers/")[0] + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"
        resources = scope + "/resources"
        tags = {"qualificationLease": lane["leaseId"], "application": "agefreighter", "campaign": "afhs-20261118",
                "phase": "p2", "source": "neo4j44", "targetMajor": "17", "waveId": self.enrollment["settings"]["waveId"]}
        docs[subnet] = self.resource(subnet, {"addressPrefix": "10.86.1.0/24", "provisioningState": "Succeeded",
                                              "privateEndpointNetworkPolicies": "Disabled"})
        docs[resources]["value"].append({"id": cluster})

        def prepare(enrollment_sha=live_sha, placement_sha=writers_sha):
            return neo4j_writer["verify"](state, digest, 17, enrollment_sha=enrollment_sha, writers_sha=placement_sha, preparing=True,
                                          now=lambda: self.now, request=request,
                                          read_token=lambda *_: ("mock", self.now + timedelta(hours=1)))

        with self.assertRaisesRegex(ValueError, "pinned paired private writer placement"):
            prepare(placement_sha=None)
        review = prepare()
        self.assertIn(cluster, review["ignoredResourceIds"])
        self.assertEqual(review["enrollmentSha256"], live_sha)
        params = (state / "writer-link-pg17.parameters.json").read_bytes()
        self.assertEqual(review["parametersSha256"], hashlib.sha256(params).hexdigest())
        create = {"resourceId": endpoint, "changeType": "Create", "after": {
            "id": endpoint, "tags": tags, "location": "japaneast", "properties": {
                "customNetworkInterfaceName": name + "-pe-nic", "subnet": {"id": subnet},
                "privateLinkServiceConnections": [{"name": "writer", "properties": {
                    "privateLinkServiceId": cluster, "groupIds": [name],
                }}],
            },
        }}
        payload = {"status": "Succeeded", "changes": [{"resourceId": cluster, "changeType": "Ignore"}, create]}
        check = neo4j_prepare["preview"]["verify_bytes"]
        review_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](review))
        self.assertEqual(check(review, review_sha, json.dumps(payload).encode(), params)["createResourceIds"], (endpoint,))
        (state / "writer-link-pg17.review.json").write_bytes(neo4j_prepare["json_bytes"](review))
        baseline = state.parent / "reviewable-policy"
        output = state.parent / "validated"
        retained = subnet.split("/providers/", 1)[0]
        policies = [{"id": f"/subscriptions/{SUB}/providers/Microsoft.Authorization/policyAssignments/test",
                     "properties": {"policyDefinitionId": "/providers/Microsoft.Authorization/policyDefinitions/test",
                                    "parameters": {"requiredRegion": {"value": "japaneast"}}}}]
        deployment = f"{scope}/providers/Microsoft.Resources/deployments/p2-{tags['waveId']}-neo4j44-writer-link-pg17"

        def az(argv, *, timeout):
            self.assertTrue(0 < timeout <= 180)
            self.assertEqual(argv[argv.index("--subscription") + 1], SUB)
            if argv[1] == "rest":
                self.assertEqual(argv[:4], ["az", "rest", "--method", "get"])
                actual = argv[argv.index("--url") + 1].removeprefix("https://management.azure.com").split(
                    "/providers/Microsoft.Authorization/policyAssignments?"
                )[0]
                self.assertIn(actual, (scope, retained))
                return json.dumps({"value": policies}).encode()
            self.assertEqual(argv[:3], ["az", "deployment", "group"])
            self.assertEqual(argv[argv.index("--validation-level") + 1], "Provider")
            self.assertEqual(argv[argv.index("--resource-group") + 1], scope.rsplit("/", 1)[1])
            self.assertEqual(Path(argv[argv.index("--parameters") + 1][1:]).read_bytes(), params)
            if argv[3] == "validate":
                return json.dumps(self.resource(deployment, {"provisioningState": "Succeeded"})).encode()
            self.assertEqual(argv[3], "what-if")
            self.assertIn("FullResourcePayloads", argv)
            return json.dumps(payload).encode()

        policy_sha = neo4j_validate["inspect_policy"](state, digest, "writer-link", 17, baseline, now=lambda: self.now, run=az)
        self.assertFalse((baseline / "validation.json").exists())

        def validate(now):
            digest_ = neo4j_validate["validate"](state, digest, "writer-link", 17, review_sha, baseline / "policy-candidate.json",
                                                policy_sha, output, now=lambda: now, run=az)
            return digest_, json.loads(neo4j_prepare["pinned"](output / "validation.json", digest_))

        policies[0]["properties"]["parameters"]["requiredRegion"]["value"] = "westus"
        with self.assertRaisesRegex(ValueError, "Effective Azure Policy"):
            validate(self.now)
        self.assertFalse(output.exists())
        policies[0]["properties"]["parameters"]["requiredRegion"]["value"] = "japaneast"
        with self.assertRaisesRegex(ValueError, "original validation window"):
            validate(self.end)
        self.assertFalse(output.exists())
        validation_sha, validated = validate(self.now)
        self.assertEqual(validated["reviewsSha256"], {"writer-link": review_sha})
        self.assertEqual(validated["enrollmentSha256"], live_sha)
        self.assertEqual(set(validated["evidenceSha256"]), {"writer-link-provider.json", "writer-link-what-if.json", "policy-readback.json"})
        for file, evidence_sha in validated["evidenceSha256"].items():
            neo4j_prepare["pinned"](output / file, evidence_sha)
        payload["changes"][0]["changeType"] = "Modify"
        with self.assertRaisesRegex(ValueError, "Unapproved Modify"):
            check(review, review_sha, json.dumps(payload).encode(), params)
        payload["changes"][0]["changeType"] = "Ignore"
        with self.assertRaisesRegex(ValueError, "original live enrollment"):
            prepare(None)
        docs[pool]["properties"]["state"] = "Creating"
        with self.assertRaisesRegex(ValueError, "pool is not ready"):
            prepare()
        docs[pool]["properties"]["state"] = "Ready"
        docs[nic] = {"id": nic}
        with self.assertRaisesRegex(ValueError, "NIC already exists"):
            prepare()
        del docs[nic]
        docs[resources]["value"].append({"id": cluster.upper()})
        with self.assertRaisesRegex(ValueError, "duplicate, invalid, or foreign"):
            prepare()
        docs[resources]["value"].pop()
        absent.add(deployment)
        sent = []

        def place(token, method, uri, seconds, *, body, request_id, cutoff):
            self.assertEqual((token, method, uri), ("mock", "PUT", deployment + "?api-version=" + neo4j_writers_apply["RESOURCE"]))
            self.assertNotIn("location", body)
            self.assertEqual(body["properties"]["parameters"], json.loads(params)["parameters"])
            self.assertEqual(json.loads(operator.claim_path.read_bytes())["clientRequestId"], request_id)
            self.assertTrue(0 < seconds <= 8 and self.now < cutoff)
            sent.append(uri)
            raise TimeoutError("lost endpoint deployment response")

        operator = neo4j_writers_apply["Writers"](cloud, state, review_sha, major=17, request=place, run=az,
                                                   guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()})
        permit = {**operator.bound, "format": neo4j_writers_apply["LINK_APPROVAL"], "applyPrivateWriterLink": True,
                  "stateDir": str(state), "validationSha256": validation_sha,
                  "approvedAtUtc": self.now.isoformat(), "expiresAtUtc": (self.now + timedelta(minutes=5)).isoformat()}
        permit_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](permit))
        policies[0]["properties"]["parameters"]["requiredRegion"]["value"] = "westus"
        with self.assertRaisesRegex(ValueError, "effective Policy changed"):
            operator.submit(permit, permit_sha, output / "validation.json")
        self.assertFalse(operator.claim_path.exists())
        policies[0]["properties"]["parameters"]["requiredRegion"]["value"] = "japaneast"
        with self.assertRaisesRegex(ValueError, "unconfirmed.*observe without replay"):
            operator.submit(permit, permit_sha, output / "validation.json")
        with self.assertRaisesRegex(ValueError, "already attempted"):
            operator.submit(permit, permit_sha, output / "validation.json")
        intent_sha = neo4j_prepare["sha"](operator.claim_path.read_bytes())
        deploy_props = {"mode": "Incremental", "provisioningState": "Running", "parameters": json.loads(params)["parameters"],
                        "timestamp": self.now.isoformat()}
        docs[deployment] = self.resource(deployment, deploy_props)
        with self.assertRaisesRegex(ValueError, "not terminal"):
            operator.observe(permit, permit_sha, intent_sha)
        deploy_props["provisioningState"] = "Succeeded"
        connection = create["after"]["properties"]["privateLinkServiceConnections"][0]["properties"]
        connection["privateLinkServiceConnectionState"] = {"status": "Pending"}
        docs[endpoint] = {**create["after"], "properties": {
            **create["after"]["properties"], "provisioningState": "Succeeded", "networkInterfaces": [{"id": nic}],
        }}
        docs[nic] = self.resource(nic, {"provisioningState": "Succeeded", "privateEndpoint": {"id": endpoint},
                                       "ipConfigurations": [{"properties": {"subnet": {"id": subnet}, "privateIPAddress": "10.86.1.12"}}]})
        with self.assertRaisesRegex(ValueError, "not approved"):
            operator.observe(permit, permit_sha, intent_sha)
        connection["privateLinkServiceConnectionState"]["status"] = "Approved"
        observed = operator.observe(permit, permit_sha, intent_sha)
        self.assertFalse(observed["sqlReady"])
        self.assertEqual(len(sent), 1)
        proof = json.loads(neo4j_prepare["pinned"](operator.output, observed["writerLinkVerifiedSha256"]))
        self.assertEqual((proof["writerPrivateIPv4"], proof["writersVerifiedSha256"]), ("10.86.1.12", writers_sha))
        self.check_neo4j_writer_setup(state, cloud, observed["writerLinkVerifiedSha256"], docs, absent)

    def check_neo4j_writer_setup(self, state, cloud, link_sha, docs, absent):
        setup = neo4j_writer_setup["Configure"]
        approval_format = neo4j_writer_setup["APPROVAL"]
        horizon = neo4j_writer_setup["HORIZON"]
        digest = neo4j_prepare["sha"]
        writes = []

        def place(token, method, uri, seconds, *, body, request_id, cutoff):
            self.assertEqual((token, method, uri, body), ("mock", operator.method, operator.target + "?api-version=" + horizon, operator.body))
            self.assertEqual(json.loads(operator.claim_path.read_bytes())["clientRequestId"], request_id)
            self.assertTrue(0 < seconds <= 8 and self.now < cutoff)
            writes.append(method)
            raise TimeoutError("lost setup response")

        def approval_for(step):
            permit = {**step.bound, "format": approval_format, "configureOnce": True, "stateDir": str(step.state),
                      "approvedAtUtc": self.now.isoformat(), "expiresAtUtc": (self.now + timedelta(minutes=3)).isoformat()}
            return permit, digest(neo4j_prepare["json_bytes"](permit))

        def retain(*_):
            return {"checkedAtUtc": self.now.isoformat()}

        operator = setup(cloud, state, "age", link_sha, None, request=place, guard_readback=retain)
        permit, permit_sha = approval_for(operator)
        props = docs[operator.target]["properties"]
        original_group = props["parameterGroup"]
        self.assertEqual(operator.body, {"properties": {"parameterGroup": {
            "parameterGroupResourceId": operator.original["ageParameterGroupId"], "applyMethod": "Immediate",
        }}})
        with self.assertRaisesRegex(ValueError, "setup approval must bind"):
            operator.submit({**permit, "major": 18}, permit_sha)
        self.assertFalse(operator.claim_path.exists())
        with self.assertRaisesRegex(ValueError, "age setup unconfirmed"):
            operator.submit(permit, permit_sha)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            operator.submit(permit, permit_sha)
        intent_sha = digest(operator.claim_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "expected parameter group"):
            operator.observe(permit, permit_sha, intent_sha)
        self.assertFalse(operator.output.exists())
        props["parameterGroup"] = operator.body["properties"]["parameterGroup"]
        age_sha = operator.observe(permit, permit_sha, intent_sha)["verifiedSha256"]

        operator = setup(cloud, state, "admin", link_sha, age_sha, request=place, guard_readback=retain)
        permit, permit_sha = approval_for(operator)
        absent.add(operator.target)
        props["parameterGroup"] = original_group
        with self.assertRaisesRegex(ValueError, "expected parameter group"):
            operator.submit(permit, permit_sha)
        self.assertFalse(operator.claim_path.exists())
        props["parameterGroup"]["parameterGroupResourceId"] = operator.original["ageParameterGroupId"]
        original_read = cloud.request
        transient = neo4j_handoff["transport"]["MarkerReadUnavailable"]
        uri = operator.target + "?api-version=" + horizon

        def admin_read(step, retry_after):
            failed = False

            def read(token, method, path, seconds):
                nonlocal failed
                if path == uri and step.claim_path.exists() and not failed:
                    self.assertEqual(method, "GET")
                    failed = True
                    raise transient(503, retry_after)
                return original_read(token, method, path, seconds)

            return read

        with tempfile.TemporaryDirectory(dir=state.parent) as separate:
            exhausted_state = Path(separate) / "state"
            shutil.copytree(state, exhausted_state)
            exhausted = setup(cloud, exhausted_state, "admin", link_sha, age_sha, request=place, guard_readback=retain)
            with patch.object(cloud, "request", side_effect=admin_read(exhausted, "120")):
                with self.assertRaisesRegex(transient, "HTTP 503"):
                    exhausted.submit(*approval_for(exhausted))
            self.assertTrue(exhausted.claim_path.exists())
            self.assertFalse(exhausted.output.exists())
            self.assertEqual(writes, ["PATCH"])

        with patch.object(cloud, "request", side_effect=admin_read(operator, "1")) as reads:
            with self.assertRaisesRegex(ValueError, "admin setup unconfirmed"):
                operator.submit(permit, permit_sha)
            self.assertEqual([call.args[1] for call in reads.call_args_list if call.args[2] == uri], ["GET"] * 3)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            operator.submit(permit, permit_sha)
        intent_sha = digest(operator.claim_path.read_bytes())
        admin = self.resource(operator.target, {**operator.body["properties"], "objectId": operator.original["identityPrincipalId"],
                                                "provisioningState": "Succeeded"})
        docs[operator.target] = admin
        admins = docs[operator.target.rsplit("/", 1)[0]]["value"]
        with self.assertRaisesRegex(ValueError, "sole original loader"):
            operator.observe(permit, permit_sha, intent_sha)
        admins.append(admin)
        with patch.object(cloud, "request", side_effect=admin_read(operator, "1")) as reads:
            result = operator.observe(permit, permit_sha, intent_sha)
            self.assertEqual([call.args[1] for call in reads.call_args_list if call.args[2] == uri], ["GET"] * 2)
        self.assertFalse(result["sqlReady"])
        self.assertEqual(writes, ["PATCH", "PUT"])
        with patch.object(cloud, "loader_proof", return_value={"loaderVmId": operator.original["loaderVmId"]}):
            with self.assertRaisesRegex(ValueError, "does not match the reviewed SHA-256"):
                neo4j_clean["original_control"](cloud, state, "0" * 64)
            control = neo4j_clean["original_control"](cloud, state, result["verifiedSha256"])
            self.assertFalse(control["sqlReady"])
            self.assertEqual(control["writerSetupSha256"], result["verifiedSha256"])
            self.assertEqual(control["writerPrivateIPv4"], "10.86.1.12")

    def test_neo4j_paired_writer_review_binds_the_original_loaders_and_guard(self):
        _, _, _, state, digest = self.neo4j_plan()
        settings = self.enrollment["settings"]
        wave = settings["waveId"]
        root = f"/subscriptions/{SUB}"
        deployment = f"{root}/providers/Microsoft.Resources/deployments/p2-{wave}-neo4j44-workers"
        docs = {deployment: self.resource(deployment, {"provisioningState": "Succeeded",
                                                      "timestamp": self.started.isoformat()})}
        live = neo4j_prepare["json_bytes"]({**self.enrollment, "format": "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1",
                                           "live": True, "preparedSha256": digest, "checkedAtUtc": self.started.isoformat()})
        (state / "live-enrollment.json").write_bytes(live)
        live_sha = hashlib.sha256(live).hexdigest()
        what_if = neo4j_prepare["preview"]
        absent, changes, bindings, roles, verified_workers = set(), [], [], [], []

        def create(rid, properties, **kwargs):
            changes.append({"resourceId": rid, "changeType": "Create", "after": {**self.resource(rid, properties), **kwargs}})

        for lane, scope in zip(settings["lanes"], self.scopes, strict=True):
            major, lease = lane["targetMajor"], lane["leaseId"]
            worker = f"afhp2-{wave}-neo4j44-pg{major}"
            vm = scope + "/providers/Microsoft.Compute/virtualMachines/" + worker
            uami = scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + worker
            cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + worker
            group = scope + "/providers/Microsoft.HorizonDb/parameterGroups/" + worker + "-age"
            pool = cluster + "/pools/writer"
            tags = {"qualificationLease": lease, "application": "agefreighter", "campaign": "afhs-20261118",
                    "phase": "p2", "source": "neo4j44", "targetMajor": str(major), "waveId": wave}
            location = {"location": "japaneast", "tags": tags}
            identity = {key: str(uuid.UUID(int=n)) for key, n in zip(
                ("clientId", "principalId", "tenantId"), (major, major + 50, 42), strict=True)}
            docs[scope] = {**self.resource(scope, {"provisioningState": "Succeeded"}), **location}
            docs[vm] = {**self.resource(vm, {"vmId": str(uuid.UUID(int=major + 100)), "provisioningState": "Succeeded"}),
                        **location, "identity": {"type": "UserAssigned", "userAssignedIdentities": {uami: {}}}}
            docs[uami] = {**self.resource(uami, identity), **location}
            docs[scope + "/resources"] = {"value": [{"id": uami}, {"id": vm}]}
            verified_workers.append({"major": major, "leaseId": lease, "loaderId": vm, "loaderVmId": docs[vm]["properties"]["vmId"],
                                     "identityId": uami, "identityClientId": identity["clientId"],
                                     "identityPrincipalId": identity["principalId"], "tenantId": identity["tenantId"]})
            absent.update((cluster, group, scope + "/providers/Microsoft.Network/privateEndpoints/" + worker + "-pe",
                           scope + "/providers/Microsoft.Network/networkInterfaces/" + worker + "-pe-nic"))
            bindings.append({"major": major, "lease_id": lease, "loader_principal": identity["principalId"]})
            role, shape = what_if["role"](cluster, uami, "horizon-p2-monitoring-reader", root, what_if["METRICS_ROLE"])
            create(role, {**shape["properties"], "principalId": identity["principalId"], "principalType": "ServicePrincipal"})
            roles.append(changes[-1]["after"]["properties"])
            create(cluster, {"postgreSqlVersion": str(major), "network": {"publicAccess": "Disabled"},
                             "backup": {"geoRedundancy": "Disabled", "retentionDays": 7}}, **location)
            create(group, {"postgreSqlVersion": str(major), "parameters": [
                {"name": name, "value": "age"} for name in ("azure.extensions", "shared_preload_libraries")
            ]}, **location)
            create(pool, {"nodeCount": 1, "highAvailability": {"mode": "Disabled"}, "computeModel": {
                "type": "Provisioned", "computeProcessor": "Intel", "computeGeneration": 1, "vCores": 8,
            }, "parameterGroup": {"parameterGroupResourceId": f"{root}/providers/Microsoft.HorizonDb/locations/japaneast/parameterGroups/default_pg{major}",
                                  "applyMethod": "Immediate"}})
            create(cluster + "/authentications/microsoftEntra", {"state": "Enabled"})
            create(cluster + "/authentications/passwordMethod", {"state": "Disabled"})
            changes.append({"resourceId": vm, "changeType": "Ignore"})

        worker_raw = neo4j_prepare["json_bytes"]({"format": neo4j_prepare["WORKERS_VERIFIED"], "workersVerified": True,
                                                "preparedSha256": digest, "enrollmentSha256": live_sha, "waveId": wave,
                                                "workersDeploymentId": deployment, "observedAtUtc": self.started.isoformat(),
                                                "lanes": verified_workers})
        (state / "workers-live-verified.json").write_bytes(worker_raw)
        worker_sha = neo4j_prepare["sha"](worker_raw)

        def request(token, method, uri, seconds):
            self.assertEqual((token, method), ("mock", "GET"))
            self.assertTrue(0 < seconds <= 8)
            path = uri.split("?", 1)[0]
            return docs.get(path) if path in absent else docs[path]

        def prepare():
            return neo4j_writer["verify"](state, digest, None, enrollment_sha=live_sha, workers_sha=worker_sha, preparing=True,
                                          now=lambda: self.now, request=request, guard_get=self.get,
                                          read_token=lambda *_: ("mock", self.now + timedelta(hours=1)))

        proof = prepare()
        self.assertEqual(proof["lanes"], bindings)
        self.assertEqual(proof["workerDeploymentId"], deployment)
        self.assertEqual(proof["workersVerifiedSha256"], worker_sha)
        self.assertEqual(proof["latestScheduledRetain"]["jobId"], self.account + "/jobs/SCH_2")
        params = (state / "writers.parameters.json").read_bytes()
        sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](proof))
        (state / "writers.review.json").write_bytes(neo4j_prepare["json_bytes"](proof))
        writer_inputs = neo4j_validate["stage_inputs"](state, digest, "writers", None, sha)
        self.assertEqual(writer_inputs[6]["writers"][0]["lanes"], bindings)
        self.assertEqual(writer_inputs[4], self.scopes)

        def validate_preview():
            return what_if["verify_bytes"](proof, sha, json.dumps({"status": "Succeeded", "changes": changes}).encode(), params)

        self.assertEqual(set(validate_preview()["createResourceIds"]),
                         {row["resourceId"] for row in changes if row["changeType"] == "Create"})
        roles[1]["principalId"] = bindings[0]["loader_principal"]
        with self.assertRaisesRegex(ValueError, "Role assignment scope is ambiguous"):
            validate_preview()
        old = next(path for path in sorted(absent) if "/clusters/" in path)
        docs[old] = {"id": old}
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare()
        del docs[old]
        original_vm = docs[verified_workers[1]["loaderId"]]["properties"]
        original_vm["vmId"] = str(uuid.UUID(int=300))
        with self.assertRaisesRegex(ValueError, "original verified workers"):
            prepare()
        original_vm["vmId"] = verified_workers[1]["loaderVmId"]
        self.output[-1]["decision"] = "deadline"
        with self.assertRaisesRegex(ValueError, "did not retain"):
            prepare()
        self.output[-1]["decision"] = "retain"
        roles[1]["principalId"] = bindings[1]["loader_principal"]
        placed = []
        applies = f"{root}/providers/Microsoft.Resources/deployments/p2-{wave}-neo4j44-writers"
        absent.add(applies)

        def place(token, method, uri, seconds, *, body, request_id, cutoff):
            self.assertEqual((token, method, uri), ("mock", "PUT", applies + "?api-version=" + neo4j_writers_apply["RESOURCE"]))
            self.assertEqual(body["location"], "japaneast")
            self.assertEqual(body["properties"]["parameters"], json.loads(params)["parameters"])
            intent = json.loads(operator.claim_path.read_bytes())
            self.assertEqual((intent["clientRequestId"], intent["bodySha256"]),
                             (request_id, neo4j_prepare["sha"](neo4j_prepare["json_bytes"](body))))
            self.assertLess(self.now, cutoff)
            self.assertTrue(0 < seconds <= 8)
            placed.append(uri)
            raise TimeoutError("lost writer response")

        def az(argv, *, timeout):
            self.assertGreater(timeout, 0)
            if argv[1] == "rest":
                return b'{"value":[]}'
            self.assertEqual(argv[:3], ["az", "deployment", "sub"])
            if argv[3] == "validate":
                return json.dumps(self.resource(applies, {"provisioningState": "Succeeded"})).encode()
            return json.dumps({"status": "Succeeded", "changes": changes}).encode()

        cloud = neo4j_handoff["Handoff"](state, digest, live_sha, 17, now=lambda: self.now, request=request,
                                         read_token=lambda *_: ("mock", self.now + timedelta(hours=1)))
        operator = neo4j_writers_apply["Writers"](cloud, state, sha, request=place, run=az,
                                                   guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()})
        policy = state.parent / "writer-policy"
        proof_dir = state.parent / "writer-validation"
        policy_sha = neo4j_validate["inspect_policy"](state, digest, "writers", None, policy, now=lambda: self.now, run=az)
        validation_sha = neo4j_validate["validate"](state, digest, "writers", None, sha, policy / "policy-candidate.json",
                                                    policy_sha, proof_dir, now=lambda: self.now, run=az)
        permit = {**operator.bound, "format": neo4j_writers_apply["APPROVAL"], "applyPrivateWriters": True,
                  "stateDir": str(state), "validationSha256": validation_sha,
                  "approvedAtUtc": self.now.isoformat(), "expiresAtUtc": (self.now + timedelta(minutes=5)).isoformat()}
        permit_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](permit))
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            operator.submit({**permit, "validationSha256": "0" * 64}, permit_sha, proof_dir / "validation.json")
        self.assertFalse(operator.claim_path.exists())
        with self.assertRaisesRegex(ValueError, "unconfirmed.*observe without replay"):
            operator.submit(permit, permit_sha, proof_dir / "validation.json")
        with self.assertRaisesRegex(ValueError, "already attempted"):
            operator.submit(permit, permit_sha, proof_dir / "validation.json")
        intent_sha = neo4j_prepare["sha"](operator.claim_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "is not visible"):
            operator.observe(permit, permit_sha, intent_sha)
        docs[applies] = {**self.resource(applies, {"mode": "Incremental", "provisioningState": "Succeeded",
                                                   "parameters": json.loads(params)["parameters"],
                                                   "timestamp": self.now.isoformat()}), "location": "japaneast"}
        for item in changes:
            if item["changeType"] != "Create":
                continue
            rid = item["resourceId"]
            props = {**item["after"]["properties"], "provisioningState": "Succeeded"}
            docs[rid] = {**item["after"], "properties": props}
            if "/roleAssignments/" in rid:
                props["scope"] = rid.split("/providers/Microsoft.Authorization/", 1)[0]
            elif "/pools/" in rid:
                cluster = rid.split("/pools/", 1)[0]
                props["state"] = "Ready"
                docs[cluster + "/pools"] = {"value": [{"id": rid}]}
                docs[rid + "/firewallRules"] = {"value": []}
                docs[cluster + "/microsoftEntraAdministrators"] = {"value": []}
                docs[cluster + "/endpoints"] = {"value": [{"properties": {
                    "scope": "Cluster", "role": "ReadWrite",
                    "fullyQualifiedDomainName": cluster.rsplit("/", 1)[1] + ".rw.hash.japaneast.horizondb.azure.com",
                }}]}
        first_cluster = next(rid for rid in docs if rid.endswith("/clusters/afhp2-20261202-w01-neo4j44-pg17"))
        network = docs[first_cluster]["properties"]["network"]
        docs[first_cluster]["properties"]["network"] = {"publicAccess": "Enabled"}
        with self.assertRaisesRegex(ValueError, "original private Japan East"):
            operator.observe(permit, permit_sha, intent_sha)
        self.assertFalse(operator.output.exists())
        docs[first_cluster]["properties"]["network"] = network
        readback = operator.observe(permit, permit_sha, intent_sha)
        self.assertFalse(readback["sqlReady"])
        self.assertEqual(len(placed), 1)
        actual = json.loads(neo4j_prepare["pinned"](operator.output, readback["writersVerifiedSha256"]))
        self.assertEqual([row["loaderVmId"] for row in actual["lanes"]], [row["loaderVmId"] for row in verified_workers])
        self.check_neo4j_writer_link(state, digest, live_sha, readback["writersVerifiedSha256"], docs, absent, request, cloud)

    def test_neo4j_writer_control_requires_exact_loader_admin_and_no_public_firewall(self):
        self.configure(source="neo4j44")
        lane = self.enrollment["settings"]["lanes"][0]
        scope, name = self.scopes[0], "afhp2-20261202-w01-neo4j44-pg17"
        base = scope + "/providers/"
        vm = base + "Microsoft.Compute/virtualMachines/" + name
        identity = base + "Microsoft.ManagedIdentity/userAssignedIdentities/" + name
        cluster = base + "Microsoft.HorizonDb/clusters/" + name
        age = base + "Microsoft.HorizonDb/parameterGroups/" + name + "-age"
        pool = cluster + "/pools/writer"
        admins = cluster + "/microsoftEntraAdministrators"
        attributes = {key: str(uuid.UUID(int=i)) for i, key in enumerate(("clientId", "principalId", "tenantId"), 1)}
        owner = {"objectId": attributes["principalId"], "tenantId": attributes["tenantId"], "principalName": name,
                 "principalType": "ServicePrincipal", "provisioningState": "Succeeded"}
        location = {"location": "japaneast", "tags": {"qualificationLease": lane["leaseId"]}}
        bodies = {
            vm: {**self.resource(vm, {"vmId": str(uuid.UUID(int=4)), "provisioningState": "Succeeded"}), **location,
                 "identity": {"type": "UserAssigned", "userAssignedIdentities": {identity: {}}}},
            identity: {**self.resource(identity, attributes), **location},
            age: {**self.resource(age, {"provisioningState": "Succeeded", "postgreSqlVersion": "17", "parameters": [
                {"name": key, "value": "age"} for key in ("azure.extensions", "shared_preload_libraries")
            ]}), **location},
            cluster + "/pools": {"value": [{"id": pool}]},
            pool: self.resource(pool, {"state": "Ready", "nodeCount": 1, "highAvailability": {"mode": "Disabled"},
                                       "parameterGroup": {"parameterGroupResourceId": age, "applyMethod": "Immediate"}}),
            pool + "/firewallRules": {"value": []},
            cluster + "/authentications/microsoftEntra": {"id": cluster + "/authentications/microsoftEntra",
                                                         "properties": {"state": "Enabled", "provisioningState": "Succeeded"}},
            cluster + "/authentications/passwordMethod": {"id": cluster + "/authentications/passwordMethod",
                                                          "properties": {"state": "Disabled"}},
            admins: {"value": [self.resource(admins + "/" + attributes["principalId"], owner)]},
        }

        def verify():
            return neo4j_writer["configured_writer"](lane, scope, {"writerId": cluster}, lambda path, _api: bodies[path])

        self.assertEqual(verify()["identityClientId"], attributes["clientId"])
        owner["principalName"] = name.replace("pg17", "pg18")
        with self.assertRaisesRegex(ValueError, "sole original loader"):
            verify()
        owner["principalName"] = name
        bodies[pool + "/firewallRules"]["value"].append({"name": "unexpected"})
        with self.assertRaisesRegex(ValueError, "public firewall rule"):
            verify()

    def test_neo4j_source_cloud_init_binds_original_disk_handoff_and_loader(self):
        _, _, _, output, digest = self.neo4j_plan()
        lease = self.enrollment["settings"]["lanes"][0]["leaseId"]
        disk_uuid = str(uuid.UUID(int=42))
        disk_sha = "d" * 64
        path = output / "source-handoff-pg17-detached.json"
        compute = self.scopes[0] + "/providers/Microsoft.Compute/"
        name = "afhp2-20261202-w01-neo4j44-pg17"
        marker = f"P2_NEO4J44_HANDOFF pg17 {lease} {disk_uuid} {disk_sha} {'f' * 64} {'a' * 64}"
        live = {**self.enrollment, "format": "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1",
                "live": True, "preparedSha256": digest, "checkedAtUtc": self.started.isoformat()}
        live_raw = json.dumps(live).encode()
        (output / "live-enrollment.json").write_bytes(live_raw)
        handoff = {
            "format": neo4j_handoff["FORMAT"], "phase": "detached", "preparedSha256": digest, "major": 17,
            "loaderIPv4": "10.86.1.12", "leaseId": lease, "loaderId": compute + "virtualMachines/" + name,
            "loaderVmId": str(uuid.UUID(int=41)), "dataDiskUniqueId": str(uuid.UUID(int=43)),
            "dataDiskId": compute + "disks/" + name + "-source-data", "handoffMarker": marker,
            "enrollmentSha256": hashlib.sha256(live_raw).hexdigest(), "observedAtUtc": self.now.isoformat(),
            "fixtureDiskUniqueId": str(uuid.UUID(int=44)),
        }
        sha = neo4j_prepare["sha"]
        attached = {**handoff, "observedAtUtc": self.started.isoformat(), "phase": "attached"}
        raw = neo4j_prepare["json_bytes"](attached)
        (output / "source-handoff-pg17-attached.json").write_bytes(raw)
        previous = sha(raw)
        intent = {**neo4j_prepare["detach_binding"](attached, previous), "format": neo4j_prepare["DETACH_INTENT"],
                  "claimedAtUtc": self.started.isoformat(), "submitBeforeUtc": (self.started + timedelta(minutes=5)).isoformat()}
        intent_raw = neo4j_prepare["json_bytes"](intent)
        intent_path = output / "source-detach-pg17-intent.json"
        intent_path.write_bytes(intent_raw)
        handoff.update(previousSha256=previous, detachIntentSha256=sha(intent_raw))

        def render(expected_digest=None):
            raw = json.dumps(handoff).encode()
            path.write_bytes(raw)
            handoff_sha = hashlib.sha256(raw).hexdigest()
            return neo4j_source["render"](output, digest, 17, expected_digest or handoff_sha)["parameters"]

        values = render()
        self.assertEqual(values["loaderIpv4"]["value"], "10.86.1.12")
        config = json.loads(values["bootstrapCloudInit"]["value"].removeprefix("#cloud-config\n"))
        self.assertEqual(config["runcmd"], [["/bin/bash", neo4j_source["SCRIPT"], "boot", lease,
                                            "2026-12-01T23:30:00Z", "2026-12-02T15:30:00Z", disk_uuid, disk_sha]])
        self.assertEqual(config["write_files"][0]["content"], (output / "source-bootstrap.sh").read_text())
        handoff["phase"] = "attached"
        with self.assertRaisesRegex(ValueError, "original detached disk"):
            render()
        handoff["phase"] = "detached"
        intent_path.write_bytes(b"substituted intent")
        with self.assertRaisesRegex(ValueError, "reviewed SHA-256"):
            render()
        intent_path.write_bytes(intent_raw)
        observed = handoff["observedAtUtc"]
        handoff["observedAtUtc"] = self.end.isoformat()
        with self.assertRaisesRegex(ValueError, "detach intent in the enrolled window"):
            render()
        handoff["observedAtUtc"] = observed
        handoff["loaderIPv4"] = "10.86.1.3"
        with self.assertRaisesRegex(ValueError, "original attached disk and detach intent"):
            render()
        with self.assertRaisesRegex(ValueError, "reviewed SHA-256"):
            render("0" * 64)

    def test_exact_neo4j_handoff_reconciles_one_physical_disk_through_frozen_boot(self):
        _, _, _, state, digest = self.neo4j_plan()
        self.now = self.started + timedelta(minutes=15)
        live = {**self.enrollment, "format": "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1",
                "live": True, "preparedSha256": digest, "checkedAtUtc": self.started.isoformat()}
        live_raw = json.dumps(live).encode()
        (state / "live-enrollment.json").write_bytes(live_raw)
        scope, lane = self.scopes[0], live["settings"]["lanes"][0]
        lease = lane["leaseId"]
        tags = {"qualificationLease": lease, "application": "agefreighter", "campaign": "afhs-20261118",
                "phase": "p2", "source": "neo4j44", "targetMajor": "17", "waveId": live["settings"]["waveId"]}
        rows = {scope: {"id": scope, "location": "japaneast", "tags": tags, "properties": {"provisioningState": "Succeeded"}}}
        disk_sha = "d" * 64
        cert = b"example source TLS certificate DER"
        fingerprint = hashlib.sha256(cert).hexdigest()
        boot = f"P2_NEO4J44_SOURCE_TLS pg17 {lease} {disk_sha} {fingerprint} {base64.b64encode(cert).decode()}\n"

        def request(token, method, uri, seconds):
            self.assertEqual((token, method), ("mock", "GET"))
            self.assertTrue(0 < seconds <= 8)
            return rows.get(uri.split("?")[0])

        def get_boot(vm, subscription, timeout):
            self.assertEqual((vm, subscription), (check.vm, SUB))
            self.assertTrue(0 < timeout <= 60)
            return boot

        def new_check(*, terminal=False, command_read_by=None):
            return neo4j_handoff["Handoff"](state, digest, hashlib.sha256(live_raw).hexdigest(), 17, now=lambda: self.now,
                                            request=request, boot_log=get_boot, terminal=terminal, command_read_by=command_read_by,
                                            read_token=lambda _sub, _t: ("mock", self.now + timedelta(hours=1)))

        check = new_check()
        command_read_by = self.now + timedelta(minutes=4, seconds=45)
        self.assertEqual(new_check(command_read_by=command_read_by).cutoff, command_read_by)
        with self.assertRaisesRegex(ValueError, "original approval window"):
            new_check(command_read_by=self.now + timedelta(minutes=5, seconds=1))

        def tagged(id_, properties):
            return {**self.resource(id_, {"provisioningState": "Succeeded", **properties}),
                    "location": "japaneast", "zones": ["1"], "tags": tags}

        def lun(n, disk, delete):
            return {"lun": n, "managedDisk": {"id": disk}, "deleteOption": delete, "caching": "None"}

        loader_luns = [lun(0, check.fixture, "Delete"), lun(1, check.disk, "Detach")]
        loader_uuid, disk_uuid, fs_uuid, source_uuid, os_uuid = (str(uuid.UUID(int=n)) for n in range(31, 36))
        rows[check.loader] = tagged(check.loader, {
            "vmId": loader_uuid, "networkProfile": {"networkInterfaces": [{"id": check.nic}]},
            "storageProfile": {"diskControllerType": "SCSI", "dataDisks": loader_luns},
        })
        loader_ip = "10.86.1.12"
        rows[check.nic] = tagged(check.nic, {
            "virtualMachine": {"id": check.loader}, "ipConfigurations": [{"properties": {
                "privateIPAddress": loader_ip, "subnet": {"id": check.vnet + "/subnets/tiny"},
            }}],
        })
        disk = rows[check.disk] = {**tagged(check.disk, {
            "diskSizeGB": 1024, "uniqueId": disk_uuid, "diskState": "Attached",
            "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
        }), "managedBy": check.loader, "sku": {"name": "PremiumV2_LRS"}}
        fixture_uuid = str(uuid.UUID(int=42))
        rows[check.fixture] = {**tagged(check.fixture, {
            "diskSizeGB": 256, "uniqueId": fixture_uuid, "diskState": "Attached",
            "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
        }), "managedBy": check.loader, "sku": {"name": "Premium_LRS"}}
        sha = neo4j_prepare["sha"]

        def save(name, value):
            data = neo4j_prepare["json_bytes"](value)
            (state / name).write_bytes(data)
            return sha(data)

        workers = save("workers-live-verified.json", {
            "format": neo4j_prepare["WORKERS_VERIFIED"], "workersVerified": True, "waveId": neo4j_prepare["WAVE"],
            "preparedSha256": digest, "enrollmentSha256": check.enrollment_sha, "observedAtUtc": self.now.isoformat(),
            "lanes": [{"major": 17, "leaseId": lease, "loaderId": check.loader, "loaderVmId": loader_uuid, "loaderIPv4": loader_ip,
                       "diskIds": {"source": check.disk, "fixture": check.fixture},
                       "diskUniqueIds": {"source": disk_uuid, "fixture": fixture_uuid}}],
        })

        def original_command(stage, inputs, output, *, same_second=False):
            review, marker, launch, finish = neo4j_staging["binding"](new_check(), state, stage, workers, inputs, self.now)
            approved = self.now
            review_sha = save(f"{stage}-pg17-review.json", review)
            body, command = review["body"], review["commandId"]
            subprocess.run(["bash", "-n"], input=body["properties"]["source"]["script"], text=True, check=True)
            self.assertLess(len(body["properties"]["source"]["script"].encode()), 48_001)
            approval = {"format": neo4j_dispatch["APPROVAL"], "allowOneShot": True, "stateDir": str(state), "stage": stage,
                        "commandId": command, "loaderVmId": loader_uuid, "subscriptionId": check.subscription,
                        "waveId": neo4j_prepare["WAVE"], "major": 17, "leaseId": lease, "preparedSha256": digest,
                        "enrollmentSha256": check.enrollment_sha, "reviewSha256": review_sha,
                        "approvedAtUtc": approved.isoformat(), "expiresAtUtc": (approved + timedelta(minutes=5)).isoformat()}
            approval_sha = sha(neo4j_prepare["json_bytes"](approval))
            intent = {**neo4j_dispatch["intent_binding"](command, loader_uuid, review, review_sha, approval_sha,
                                                        neo4j_prepare["json_bytes"](body)),
                      "claimedAtUtc": approved.isoformat(), "launchBeforeUtc": launch.isoformat(),
                      "submitBeforeUtc": (approved + timedelta(seconds=30)).isoformat(),
                      "clientRequestId": str(uuid.UUID(int=43)), "latestScheduledRetain": {"checkedAtUtc": approved.isoformat()}}
            intent_sha = save(f"{stage}-pg17-command-intent.json", intent)
            ended = approved if same_second else approved + timedelta(seconds=15)
            terminal = {"executionState": "Succeeded", "exitCode": 0, "startTime": approved.isoformat(),
                        "endTime": ended.isoformat(), "output": (output or marker) + "\n"}
            self.now += timedelta(minutes=1)
            self.assertLess(self.now, min(launch, finish))
            rows[command] = tagged(command, {**body["properties"], "instanceView": terminal})

            if stage == "loader-part-1":
                def verify():
                    return neo4j_staging["verify"](new_check(), state, stage, review, review_sha, intent, intent_sha)

                before_claim = (approved - timedelta(seconds=1)).isoformat()
                fractional = approved.isoformat().replace("+00:00", ".0000001+00:00")
                for start, end in ((approved.isoformat(), before_claim), (before_claim, before_claim),
                                   (fractional, fractional),
                                   (fractional, approved.isoformat())):
                    with self.subTest(start=start, end=end):
                        terminal.update(startTime=start, endTime=end)
                        with self.assertRaisesRegex(ValueError, "command ran outside its admitted window"):
                            verify()
                observed_at = self.now
                self.now = launch + timedelta(seconds=1)
                terminal.update(startTime=launch.isoformat(), endTime=launch.isoformat())
                with self.assertRaisesRegex(ValueError, "command ran outside its admitted window"):
                    verify()
                self.now = observed_at
                terminal.update(startTime=approved.isoformat(), endTime=ended.isoformat(), output=marker + " extra\n")
                with self.assertRaisesRegex(ValueError, "inline asset marker differs"):
                    verify()
                terminal["output"] = marker + "\n"

            observed = neo4j_dispatch["observe"](new_check(), state, stage, review, review_sha, approval,
                                                approval_sha, intent_sha, verify_stage=True)
            self.assertEqual(observed["commandIntentSha256"], intent_sha)
            return observed["verifiedSha256"], terminal

        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            neo4j_staging["binding"](check, state, "fixtures", workers, {}, self.now)
        parts = {}
        for file in check.plan["loaderParts"]:
            stage = Path(file).stem
            parts[stage], _ = original_command(stage, {}, None, same_second=True)
        fixture_sha, source_fixture_sha = "f" * 64, "a" * 64
        fixture, _ = original_command("fixtures", parts, "P2_NEO4J44_FIXTURE " + json.dumps({
            "candidateCommit": neo4j_prepare["loader_assets"]["BASE"], "receiptSha256": fixture_sha,
            "portableDeltaExecutableSha256": check.plan["portableDeltaSha256"], "preparedAtUtc": self.now.isoformat(),
            "datasets": {name: {"oracleSha256": value} for name, value in check.plan["targetOracleSha256"].items()},
        }))
        check = new_check()
        rows[check.fixture]["properties"]["uniqueId"] = fs_uuid
        with self.assertRaisesRegex(ValueError, "physical fixture/source disk"):
            neo4j_staging["binding"](check, state, "seed", workers, {"fixtures": fixture}, self.now)
        rows[check.fixture]["properties"]["uniqueId"] = fixture_uuid
        marker = f"P2_NEO4J44_HANDOFF pg17 {lease} {fs_uuid} {disk_sha} {fixture_sha} {source_fixture_sha}"
        seed, terminal = original_command("seed", {"fixtures": fixture}, marker)
        check = new_check()
        end = terminal["endTime"]
        terminal["endTime"] = terminal["startTime"]
        with self.assertRaisesRegex(ValueError, "command ran outside its admitted window"):
            check.attached(state, seed)
        terminal["endTime"] = end
        terminal["exitCode"] = 1
        with self.assertRaisesRegex(ValueError, "terminal exit zero"):
            check.attached(state, seed)
        terminal["exitCode"] = 0
        terminal["output"] = marker.replace(fixture_sha, "b" * 64)
        with self.assertRaisesRegex(ValueError, "original fixture receipt"):
            check.attached(state, seed)
        terminal["output"] = marker
        attached = check.attached(state, seed)
        self.assertEqual(attached["seedVerifiedSha256"], seed)
        attached_sha = save("source-handoff-pg17-attached.json", attached)
        sent = []

        def detach_request(token, method, uri, seconds, *, body, request_id, cutoff):
            self.assertEqual((token, method, uri), ("mock", "POST", check.loader + "/attachDetachDataDisks?api-version=2025-11-01"))
            self.assertEqual(body, {"dataDisksToDetach": [{"diskId": check.disk}]})
            saved = json.loads((state / "source-detach-pg17-intent.json").read_bytes())
            self.assertEqual(saved["bodySha256"], sha(neo4j_prepare["json_bytes"](body)))
            self.assertEqual(saved["clientRequestId"], request_id)
            self.assertLess(self.now, cutoff)
            self.assertTrue(0 < seconds <= 8)
            sent.append(uri)
            raise TimeoutError("lost detach response")

        operator = neo4j_detach["Detach"](check, state, attached_sha, request=detach_request,
                                         guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()})
        permit = {**operator.bound, "format": neo4j_detach["APPROVAL"], "detachOriginalSourceDisk": True, "stateDir": str(state),
                  "subscriptionId": check.subscription, "waveId": neo4j_prepare["WAVE"], "approvedAtUtc": self.now.isoformat(),
                  "expiresAtUtc": (self.now + timedelta(minutes=5)).isoformat()}
        permit_sha = sha(neo4j_prepare["json_bytes"](permit))
        with self.assertRaisesRegex(ValueError, "exact loader, source disk"):
            operator.submit({**permit, "dataDiskUniqueId": fixture_uuid}, permit_sha)
        with self.assertRaisesRegex(ValueError, "unconfirmed.*observe without replay"):
            operator.submit(permit, permit_sha)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            operator.submit(permit, permit_sha)
        intent_sha = sha(operator.claim_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "LUNs differ"):
            operator.observe(permit, permit_sha, intent_sha)
        self.assertFalse(operator.output.exists())
        self.assertEqual(len(sent), 1)
        loader_luns.pop()
        disk["managedBy"] = None
        disk["properties"]["diskState"] = "Unattached"
        subnet = rows[check.subnet] = tagged(check.subnet, {
            "addressPrefix": "10.86.2.32/28", "defaultOutboundAccess": False, "privateEndpointNetworkPolicies": "Enabled",
        })
        disk["properties"]["uniqueId"] = fs_uuid
        with self.assertRaisesRegex(ValueError, "physical source data disk changed"):
            check.detached(attached, "a" * 64)
        disk["properties"]["uniqueId"] = disk_uuid
        existing = [check.loader, check.nic, check.fixture, check.disk]
        inventory = rows[scope + "/resources"] = {"value": [{"id": rid} for rid in existing]}
        inventory["value"].append({"id": check.source_nsg})
        with self.assertRaisesRegex(ValueError, "source resources already exist"):
            check.detached(attached, "a" * 64)
        inventory["value"].pop()
        inventory["value"].append({"id": check.loader.replace("pg17", "pg18")})
        with self.assertRaisesRegex(ValueError, "duplicate, invalid, or foreign"):
            check.detached(attached, "a" * 64)
        inventory["value"].pop()
        rows[check.fixture]["properties"]["uniqueId"] = fs_uuid
        with self.assertRaisesRegex(ValueError, "physical fixture disk changed"):
            operator.observe(permit, permit_sha, intent_sha)
        rows[check.fixture]["properties"]["uniqueId"] = fixture_uuid
        observed = operator.observe(permit, permit_sha, intent_sha)
        self.assertEqual(len(sent), 1)
        detached_sha = observed["detachedSha256"]
        detached = json.loads(neo4j_prepare["pinned"](operator.output, detached_sha))
        self.assertEqual(detached["detachIntentSha256"], intent_sha)
        params_raw, review = neo4j_source["review_inputs"](state, digest, 17, detached_sha)
        self.assertEqual(review["ignoredResourceIds"], [scope, *sorted(existing, key=str.lower)])
        self.assertEqual(review["handoffSha256"], detached_sha)
        self.assertEqual(review["parametersSha256"], hashlib.sha256(params_raw).hexdigest())
        cloud_init = json.loads(params_raw)["parameters"]["bootstrapCloudInit"]["value"]
        self.assertEqual(review["lanes"], [{"major": 17, "lease_id": lease, "loader_ipv4": loader_ip,
                                          "cloud_init_sha256": hashlib.sha256(cloud_init.encode()).hexdigest()}])
        params_path = state / "source-pg17.parameters.json"
        params_path.write_bytes(params_raw)
        review_bytes = neo4j_prepare["json_bytes"](review)
        review_path = params_path.with_suffix(".review.json")
        review_path.write_bytes(review_bytes)
        source_inputs = neo4j_validate["stage_inputs"](state, digest, "source", 17, neo4j_prepare["sha"](review_bytes))
        self.assertEqual(source_inputs[6]["source"][2], params_raw)
        changed = json.loads(params_raw)
        changed["parameters"]["loaderIpv4"]["value"] = "10.86.1.13"
        changed_raw = neo4j_prepare["json_bytes"](changed)
        params_path.write_bytes(changed_raw)
        changed_review = neo4j_prepare["json_bytes"]({**review, "parametersSha256": neo4j_prepare["sha"](changed_raw)})
        review_path.write_bytes(changed_review)
        with self.assertRaisesRegex(ValueError, "original detached disk"):
            neo4j_validate["stage_inputs"](state, digest, "source", 17, neo4j_prepare["sha"](changed_review))
        params_path.write_bytes(params_raw)
        review_path.write_bytes(review_bytes)
        placements = []

        def place(token, method, uri, seconds, *, body, request_id, cutoff):
            self.assertEqual((token, method, uri), ("mock", "PUT",
                             source_operator.deployment + "?api-version=" + neo4j_source_apply["RESOURCE"]))
            self.assertEqual(body["properties"]["parameters"], json.loads(params_raw)["parameters"])
            intent = json.loads(source_operator.claim_path.read_bytes())
            self.assertEqual(intent["clientRequestId"], request_id)
            self.assertEqual(intent["bodySha256"], sha(neo4j_prepare["json_bytes"](body)))
            self.assertLess(self.now, cutoff)
            self.assertTrue(0 < seconds <= 8)
            placements.append(uri)
            raise TimeoutError("lost source deployment response")

        policy = []

        def cloud_read(argv, *, timeout):
            self.assertGreater(timeout, 0)
            if argv[1] == "rest":
                return json.dumps({"value": policy}).encode()
            self.assertEqual(argv[1], "quota")
            return json.dumps([{"name": name, "properties": {
                ("limit" if argv[2] == "list" else "usages"): {"value": (32 if argv[2] == "list" else 0)},
            }} for name in ("cores", "standardEBDSv5Family")]).encode()

        source_operator = neo4j_source_apply["Source"](
            check, state, sha(review_bytes), request=place, run=cloud_read,
            guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()})
        source_permit = {**source_operator.bound, "format": neo4j_source_apply["APPROVAL"], "applyOriginalSource": True,
                         "stateDir": str(state), "validationSha256": "c" * 64, "approvedAtUtc": self.now.isoformat(),
                         "expiresAtUtc": (self.now + timedelta(minutes=5)).isoformat()}
        source_permit_sha = sha(neo4j_prepare["json_bytes"](source_permit))
        with patch.object(source_operator, "evidence", return_value={s: [] for s in source_operator.scopes}):
            policy.append({"id": f"/subscriptions/{SUB}/providers/Microsoft.Authorization/policyAssignments/drift",
                           "properties": {"policyDefinitionId": "/providers/Microsoft.Authorization/policyDefinitions/test"}})
            with self.assertRaisesRegex(ValueError, "effective Policy changed"):
                source_operator.submit(source_permit, source_permit_sha, None)
            self.assertFalse(source_operator.claim_path.exists())
            policy.clear()
            with self.assertRaisesRegex(ValueError, "unconfirmed.*observe without replay"):
                source_operator.submit(source_permit, source_permit_sha, None)
            with self.assertRaisesRegex(ValueError, "already attempted"):
                source_operator.submit(source_permit, source_permit_sha, None)
        source_intent = sha(source_operator.claim_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "is not visible"):
            source_operator.observe(source_permit, source_permit_sha, source_intent)
        self.assertEqual(len(placements), 1)
        source_nic = check.nic.removesuffix("-nic") + "-source-nic"
        nsg = source_nic.removesuffix("-nic").replace("/networkInterfaces/", "/networkSecurityGroups/") + "-nsg"
        os_disk = check.vm.replace("/virtualMachines/", "/disks/") + "-os"
        config_id = source_nic + "/ipConfigurations/private"
        subnet["properties"]["ipConfigurations"] = [{"id": config_id}]
        disk["managedBy"] = check.vm
        disk["properties"]["diskState"] = "Attached"
        rows[check.vm] = tagged(check.vm, {
            "vmId": source_uuid, "hardwareProfile": {"vmSize": "Standard_E8bds_v5"},
            "osProfile": {"allowExtensionOperations": False}, "diagnosticsProfile": {"bootDiagnostics": {"enabled": True}},
            "networkProfile": {"networkInterfaces": [{"id": source_nic}]},
            "storageProfile": {"diskControllerType": "SCSI", "dataDisks": [lun(0, check.disk, "Detach")],
                               "osDisk": {"managedDisk": {"id": os_disk}}},
        })
        rows[os_disk] = {**tagged(os_disk, {"diskSizeGB": 128, "uniqueId": os_uuid}), "managedBy": check.vm}
        rows[check.vm + "/instanceView"] = {"statuses": [
            {"code": "ProvisioningState/succeeded"}, {"code": "PowerState/running"}]}
        rows[check.source_schedule] = tagged(check.source_schedule, {
            "status": "Enabled", "taskType": "ComputeVmShutdownTask", "timeZoneId": "UTC",
            "dailyRecurrence": {"time": self.end.strftime("%H%M")}, "targetResourceId": check.vm,
        })
        rows[source_nic] = tagged(source_nic, {
            "virtualMachine": {"id": check.vm}, "networkSecurityGroup": {"id": nsg}, "enableIPForwarding": False,
            "ipConfigurations": [self.resource(config_id, {
                "subnet": {"id": check.subnet}, "privateIPAddress": check.ip, "privateIPAllocationMethod": "Static",
            })],
        })
        keys = ("priority", "direction", "access", "protocol", "sourceAddressPrefix",
                "sourcePortRange", "destinationAddressPrefix", "destinationPortRange")
        rules = [{"properties": dict(zip(keys, row, strict=True))} for row in (
            (100, "Inbound", "Allow", "Tcp", loader_ip + "/32", "*", check.ip + "/32", "7687"),
            (110, "Inbound", "Deny", "*", "*", "*", "*", "*"),
            (100, "Outbound", "Deny", "*", "*", "*", "Internet", "*"),
        )]
        rows[nsg] = tagged(nsg, {"securityRules": rules})
        rules[0]["properties"]["sourceAddressPrefix"] = "10.86.1.13/32"
        with self.assertRaisesRegex(ValueError, "only the original loader"):
            check.booted(detached, "b" * 64)
        rules[0]["properties"]["sourceAddressPrefix"] = loader_ip + "/32"
        boot = boot.replace(disk_sha, "0" * 64)
        with self.assertRaisesRegex(ValueError, "unambiguous certificate"):
            check.booted(detached, "b" * 64)
        boot = boot.replace("0" * 64, disk_sha)
        proof = check.booted(detached, detached_sha)
        self.assertEqual(proof["dataDiskUniqueId"], disk_uuid)
        self.assertEqual(proof["sourceVmId"], source_uuid)
        self.assertEqual(proof["sourceCertificateSha256"], fingerprint)
        self.assertEqual((proof["fixtureReceiptSha256"], proof["sourceFixtureSha256"]), (fixture_sha, source_fixture_sha))
        self.assertFalse(proof["sourceParityVerified"])

        deployment = rows[source_operator.deployment] = self.resource(source_operator.deployment, {
            "mode": "Incremental", "provisioningState": "Running", "timestamp": self.now.isoformat(),
            "parameters": source_operator.body["properties"]["parameters"],
        })
        with self.assertRaisesRegex(ValueError, "not terminal"):
            source_operator.observe(source_permit, source_permit_sha, source_intent)
        deployment["properties"]["provisioningState"] = "Succeeded"
        observed_source = source_operator.observe(source_permit, source_permit_sha, source_intent)
        self.assertEqual(len(placements), 1)
        self.assertFalse(observed_source["sourceParityVerified"])
        boot_sha = observed_source["bootedSha256"]
        boot += "Cloud-init finished after initial TLS readback\n"
        raw, booted = neo4j_before["input_bytes"](check, state, boot_sha)
        body = neo4j_before["command_body"](check, raw, boot_sha, neo4j_guest)
        review = neo4j_before["prepare"](check, booted, boot_sha, body, neo4j_guest)
        review_raw = neo4j_prepare["json_bytes"](review)
        (state / "source-before-pg17-review.json").write_bytes(review_raw)
        review_sha = neo4j_prepare["sha"](review_raw)
        rebound, reviewed_at, launch_by, _, original_loader = neo4j_dispatch["operator_binding"](
            check, state, "source-before", review, guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()},
        )
        self.assertEqual(rebound, review["body"])
        self.assertEqual(reviewed_at, self.now)
        self.assertEqual(launch_by, self.end - neo4j_prepare["CLEAN_RUNWAY"] - neo4j_guest["MINIMUM_SCAN"])
        self.assertEqual(original_loader, loader_uuid)
        self.assertFalse(review["deploymentAuthorized"])
        self.assertEqual(review["sourceAdmissionSha256"], hashlib.sha256(neo4j_guest["admission"](booted)).hexdigest())
        self.assertEqual(json.loads(neo4j_guest["admission"](booted))["sourceFixtureReceiptSha256"], source_fixture_sha)
        command = review["commandId"]
        second = timedelta(seconds=1)
        reviewed = self.now
        self.now += timedelta(minutes=15)
        check = new_check()
        neo4j_before["input_bytes"](check, state, boot_sha)
        expected = {"bootedSha256": boot_sha, "fixtureReceiptSha256": fixture_sha, "sourceFixtureSha256": source_fixture_sha,
                    "admissionSha256": review["sourceAdmissionSha256"], "sourceBeforeSha256": "c" * 64, "version": "4.4.48",
                    "certificateSha256": fingerprint, "datasets": neo4j_guest["expected_datasets"](),
                    "startedAtUtc": (reviewed + second * 3).isoformat(),
                    "finishedAtUtc": (self.now - second + timedelta(microseconds=123456)).isoformat()}
        cmd_view = {"executionState": "Succeeded", "exitCode": 0, "startTime": (reviewed + second).isoformat(),
                    "endTime": (self.now - second).isoformat(), "error": ""}
        cmd = rows[command] = tagged(command, {**body["properties"], "instanceView": cmd_view})

        def verify(summary):
            cmd_view["output"] = neo4j_guest["MARKER"] + json.dumps(summary) + "\n"
            return neo4j_before["verify"](check, booted, boot_sha, body, neo4j_guest, review, review_sha)

        with self.assertRaisesRegex(ValueError, "do not overwrite"):
            neo4j_before["prepare"](check, booted, boot_sha, body, neo4j_guest)
        cmd_view["exitCode"] = 1
        with self.assertRaisesRegex(ValueError, "terminal exit zero"):
            verify(expected)
        cmd_view["exitCode"] = 0
        cmd["properties"]["source"] = {"script": "different"}
        with self.assertRaisesRegex(ValueError, "terminal exit zero"):
            verify(expected)
        cmd["properties"]["source"] = body["properties"]["source"]
        cmd["properties"]["outputBlobUri"] = "https://example.test/unreviewed"
        with self.assertRaisesRegex(ValueError, "terminal exit zero"):
            verify(expected)
        del cmd["properties"]["outputBlobUri"]
        for mutation in ({"sourceFixtureSha256": "0" * 64}, {"startedAtUtc": reviewed.isoformat()},
                         {"finishedAtUtc": self.now.isoformat()},
                         {"datasets": {**expected["datasets"], "append": expected["datasets"]["base"]}}):
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "differ from the original source"):
                verify({**expected, **mutation})
        parity = verify(expected)
        self.assertTrue(parity["sourceParityVerified"])
        self.assertEqual((parity["sourceAdmissionSha256"], parity["sourceBeforeSha256"]),
                         (review["sourceAdmissionSha256"], expected["sourceBeforeSha256"]))

        def persist(name, value):
            data = neo4j_prepare["json_bytes"](value)
            neo4j_prepare["write_new"](state / name, data)
            return neo4j_prepare["sha"](data)

        parity_sha = persist("source-before-pg17-verified.json", parity)
        control = {**{key: booted[key] for key in ("major", "leaseId", "loaderId", "loaderVmId", "startedAtUtc", "deadlineUtc",
                                                   "preparedSha256", "enrollmentSha256")},
                   "observedAtUtc": self.now.isoformat(), "probeSha256": check.plan["writerProbeSha256"],
                   "writerSetupSha256": "9" * 64,
                   "writerHost": check.name + ".rw.scope.japaneast.horizondb.azure.com", "writerPrivateIPv4": "10.86.1.30",
                   **{key: str(uuid.UUID(int=i + 60)) for i, key in enumerate(neo4j_sql_guest["IDENTITY"])}}
        writer_review = neo4j_clean["review_writer"](check, control, neo4j_sql_guest)
        writer_review_sha = persist("writer-sql-pg17-review.json", writer_review)
        writer_at = self.now
        with patch.dict(neo4j_dispatch["clean"], original_control=lambda *_: control):
            writer_body, _, launch_by, _, original_loader = neo4j_dispatch["operator_binding"](
                check, state, "writer-sql", writer_review, guard_readback=lambda *_: {"checkedAtUtc": self.now.isoformat()},
            )
        self.assertEqual((writer_body, original_loader), (writer_review["body"], loader_uuid))
        self.assertEqual(launch_by, writer_at + timedelta(minutes=5))
        self.now += second * 20
        later = {**control, "observedAtUtc": self.now.isoformat()}
        sql = {**{key: control[key] for key in (*neo4j_sql_guest["IDENTITY"], "writerPrivateIPv4", "leaseId", "loaderVmId")},
               "host": control["writerHost"], "version": "17.11", "age": "1.8.0", "tlsVersion": 772,
               "tokenExpiresAtUtc": (check.deadline + timedelta(hours=1)).isoformat(), "writerTlsVerified": True,
               "writerReadyAtUtc": (writer_at + second * 10 + timedelta(microseconds=999999)).isoformat(),
               "writerControlSha256": writer_review["writerControlSha256"]}
        sql_text = json.dumps(sql, separators=(",", ":"))
        row = rows[writer_review["commandId"]] = tagged(writer_review["commandId"], {
            **writer_review["body"]["properties"], "instanceView": {
                "executionState": "Succeeded", "exitCode": 0, "startTime": (writer_at + second).isoformat(),
                "endTime": (writer_at + second * 10).isoformat(),
                "output": neo4j_sql_guest["READY_MARKER"] + "0" * 64 + " " + sql_text + "\n",
            },
        })

        def writer_verified(data=later):
            return neo4j_clean["verify_writer"](check, data, neo4j_sql_guest, writer_review, writer_review_sha)

        with self.assertRaisesRegex(ValueError, "receipt bytes"):
            writer_verified()
        sql_sha = neo4j_prepare["sha"]((sql_text + "\n").encode())
        writer_view = row["properties"]["instanceView"]
        end_time = writer_view["endTime"]
        writer_view["output"] = f"{neo4j_sql_guest['READY_MARKER']}{sql_sha} {sql_text}\n"
        for earlier_end in (end_time.replace("+00:00", ".000000+00:00"),
                            (writer_at + second * 9).isoformat()):
            with self.subTest(end=earlier_end), self.assertRaisesRegex(ValueError, "does not identify"):
                writer_view["endTime"] = earlier_end
                writer_verified()
        writer_view["endTime"] = end_time
        with patch.object(check, "now", return_value=writer_at + second * 10 + timedelta(microseconds=500000)):
            with self.assertRaisesRegex(ValueError, "does not identify"):
                writer_verified()
        with self.assertRaisesRegex(ValueError, "writer control"):
            writer_verified({**later, "writerPrivateIPv4": "10.86.1.31"})
        sql_observed_sha = persist("writer-sql-pg17-verified.json", writer_verified())
        guard_result = {"jobId": "scheduled-paired-retain", "checkedAtUtc": self.now.isoformat()}

        def require_guard(current, directory, cutoff):
            self.assertIs(current, check)
            self.assertEqual(directory, state)
            self.assertTrue(self.now < cutoff <= check.cutoff)
            return guard_result

        def review_clean(guard=require_guard):
            return neo4j_clean["review_clean"](check, state, later, neo4j_sql_guest, sql_observed_sha, parity_sha, guard_readback=guard)

        def no_retain(*_args):
            raise ValueError("no fresh paired retain")

        with self.assertRaisesRegex(ValueError, "no fresh paired retain"):
            review_clean(no_retain)
        launch = review_clean()
        self.assertFalse(launch["deploymentAuthorized"])
        self.assertFalse(launch["migrationVerified"])
        self.assertEqual(launch["latestScheduledRetain"], guard_result)
        self.assertEqual(launch["migrationAdmission"]["writerSqlSha256"], sql_sha)
        self.assertEqual(launch["migrationAdmission"]["sourceBeforeSha256"], expected["sourceBeforeSha256"])
        self.assertEqual(launch["migrationAdmission"]["targetOracleSha256"], check.plan["targetOracleSha256"])
        with patch.dict(neo4j_dispatch["clean"], original_control=lambda *_: later):
            launch_body, _, _, _, original_loader = neo4j_dispatch["operator_binding"](
                check, state, "clean-start", launch, guard_readback=require_guard,
            )
        self.assertEqual((launch_body, original_loader), (launch["body"], loader_uuid))
        rows[launch["commandId"]] = tagged(launch["commandId"], {})
        with self.assertRaisesRegex(ValueError, "do not overwrite"):
            review_clean()
        rows[check.loader]["properties"]["vmId"] = fs_uuid
        with self.assertRaisesRegex(ValueError, "changed"):
            verify(expected)
        rows[check.loader]["properties"]["vmId"] = loader_uuid

        launch_sha = persist("clean-start-pg17-review.json", launch)
        launcher = runpy.run_path(str(HERE / neo4j_clean["LAUNCHER"]))
        claim = {"sourceAdmissionSha256": parity["sourceAdmissionSha256"], "migrationAdmissionSha256": launch["migrationAdmissionSha256"],
                 "invocationId": "a" * 32,
                 "claimedAtUtc": (self.now + second * 10 + timedelta(microseconds=250000)).isoformat()}
        encoded = (json.dumps(claim, separators=(",", ":")) + "\n").encode()
        start_summary = {"claim": claim, "claimSha256": neo4j_prepare["sha"](encoded), "bootId": str(uuid.UUID(int=22))}
        start_command = rows[launch["commandId"]] = tagged(launch["commandId"], {
            **launch["body"]["properties"], "instanceView": {
                "executionState": "Succeeded", "exitCode": 0, "startTime": (self.now + second).isoformat(),
                "endTime": (self.now + second * 10).isoformat(),
                "output": launcher["STARTED_MARKER"] + json.dumps(start_summary, separators=(",", ":")) + "\n",
            },
        })
        self.now += second * 20
        begin = self.now
        check = new_check(terminal=True)
        request_, before, booted = neo4j_terminal["load_inputs"](check, state, launch_sha, launcher, neo4j_terminal_guest)
        terminal_review = neo4j_terminal["prepare"](check, request_, launch_sha, launcher, neo4j_terminal_guest)
        self.assertFalse(terminal_review["deploymentAuthorized"])
        self.now += second
        observer_body, _, launch_by, _, original_loader = neo4j_dispatch["operator_binding"](
            check, state, "clean-evidence", terminal_review, guard_readback=require_guard,
        )
        self.assertEqual((observer_body, original_loader), (terminal_review["body"], loader_uuid))
        self.assertEqual(launch_by, begin + timedelta(minutes=5))

        self.now = self.end - neo4j_prepare["CLEAN_RUNWAY"] + second
        with self.assertRaisesRegex(ValueError, "remaining readback runway"):
            new_check()
        check = new_check(terminal=True)
        self.assertEqual(neo4j_terminal["load_inputs"](check, state, launch_sha, launcher, neo4j_terminal_guest)[0], request_)
        terminal_review_sha = persist("clean-evidence-pg17-review.json", terminal_review)
        tgt = {"activeGeneration": 7, "modes": ["create", "replace", "append", "upsert"], "admissionSha256": claim["migrationAdmissionSha256"],
               "sourceBeforeSha256": parity["sourceBeforeSha256"], "finishedAtUtc": (self.now - second * 50).isoformat()}
        src_after = "d" * 64
        tgt_raw = json.dumps(tgt).encode()
        terminal_suite = {"targetCleanSha256": neo4j_prepare["sha"](tgt_raw), "sourceAfterSha256": src_after,
                          "admissionSha256": claim["migrationAdmissionSha256"], "finishedAtUtc": (self.now - second * 20).isoformat()}
        suite_raw = json.dumps(terminal_suite).encode()
        proc = {"suiteSha256": neo4j_prepare["sha"](suite_raw), "exitCode": 0,
                "recordedAtUtc": (self.now - second + timedelta(microseconds=250000)).isoformat()}
        original = {"clean-cases": tgt_raw, "clean-suite": suite_raw, "process-completed": json.dumps(proc).encode()}
        comparisons = neo4j_terminal_guest["target_comparisons"](before["datasets"])
        cases = {mode: [str(uuid.UUID(int=i + 42)), mode, "17.11", "1.8.0", 3 if mode == "create" else 7,
                        56_000_000 if dataset == "base" else 560_000, comparisons[dataset]]
                 for i, (mode, dataset) in enumerate(neo4j_terminal_guest["MODES"].items())}
        report = {"claimSha256": request_["claimSha256"], "bootId": request_["bootId"],
                  "migrationAdmissionSha256": request_["migrationAdmissionSha256"],
                  "unit": {**neo4j_terminal_guest["UNIT_EXIT"], "InvocationID": claim["invocationId"]},
                  "cases": cases, "terminal": {name: base64.b64encode(raw).decode() for name, raw in original.items()},
                  "sourceAfter": [src_after, (self.now - second * 48).isoformat(), (self.now - second * 21).isoformat()],
                  "switch": [["", 0, 11, 0, 3, 0, False], ["running", 5_000_000, 11, 0, 3, 7, False],
                             ["committed", 56_000_000, 22, 11, 7, 7, True]], "backup": [cases["create"][0], True, comparisons["base"]]}
        view = {"executionState": "Succeeded", "exitCode": 0, "startTime": (begin + second).isoformat(),
                "endTime": (self.now - second).isoformat()}
        rows[terminal_review["commandId"]] = tagged(terminal_review["commandId"], {
            **terminal_review["body"]["properties"], "instanceView": view,
        })

        def finish(value):
            view["output"] = neo4j_terminal_guest["MARKER"] + json.dumps(value, separators=(",", ":")) + "\n"
            self.assertLessEqual(len(view["output"].encode()), 3800)
            return neo4j_terminal["verify"](check, request_, before, booted, launch_sha, terminal_review, terminal_review_sha,
                                            launcher, neo4j_terminal_guest)

        for data, error in (
            ({"unit": {**report["unit"], "NRestarts": "1"}}, "restart-free clean invocation"),
            ({"cases": {mode: receipt for mode, receipt in cases.items() if mode != "upsert"}}, "all four clean case"),
            ({"sourceAfter": ["0" * 64, *report["sourceAfter"][1:]]}, "unchanged source"),
            ({"backup": [cases["create"][0], False, comparisons["base"]]}, "retained backup"),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, error):
                finish({**report, **data})
        view["executionState"] = "Running"
        with self.assertRaisesRegex(ValueError, "terminal exit zero"):
            finish(report)
        view["executionState"] = "Succeeded"
        done = finish(report)
        self.assertTrue(done["migrationVerified"])
        self.assertEqual(done["casesVerified"], list(neo4j_terminal_guest["MODES"]))
        self.assertEqual(done["sourceAfterSha256"], src_after)
        start_command["properties"]["instanceView"]["output"] = "P2_NEO4J_CLEAN_STARTED active\n"
        with self.assertRaises(ValueError):
            neo4j_terminal["load_inputs"](check, state, launch_sha, launcher, neo4j_terminal_guest)

    def test_neo4j_run_command_claim_is_durable_and_an_ambiguous_put_can_only_be_observed(self):
        _, _, _, state, digest = self.neo4j_plan()
        stage, major = "source-before", 17
        enrollment = "a" * 64
        lease = self.enrollment["settings"]["lanes"][0]["leaseId"]
        loader = self.scopes[0] + "/providers/Microsoft.Compute/virtualMachines/afhp2-20261202-w01-neo4j44-pg17"
        loader_id = str(uuid.UUID(int=42))
        command = loader + "/runCommands/" + neo4j_dispatch["COMMANDS"][stage]
        race_state = state / "raced-external-command"
        race_state.mkdir(mode=0o700)
        claim = state / "source-before-pg17-command-intent.json"
        race_claim = race_state / claim.name
        original = self.now
        script = "#!/bin/bash\ntrue\n"
        body = {"location": "japaneast", "properties": {"source": {"script": script}, "asyncExecution": True, "timeoutInSeconds": 90}}
        review = {"commandId": command, "deploymentAuthorized": False, "preparedSha256": digest, "enrollmentSha256": enrollment,
                  "body": body, "scriptSha256": neo4j_prepare["sha"](script.encode())}
        review_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](review))
        approval = {"format": neo4j_dispatch["APPROVAL"], "allowOneShot": True, "stateDir": str(state), "stage": stage,
                    "commandId": command, "loaderVmId": loader_id, "subscriptionId": SUB, "waveId": neo4j_prepare["WAVE"], "major": major,
                    "leaseId": lease, "preparedSha256": digest, "enrollmentSha256": enrollment, "reviewSha256": review_sha,
                    "approvedAtUtc": original.isoformat(), "expiresAtUtc": (original + timedelta(minutes=5)).isoformat()}
        approval_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](approval))
        sent = []
        rows = {}
        racing = False

        def read(path, api, *, query="", missing=False):
            self.assertEqual((path, api, missing), (command, "2024-07-01", True))
            if racing and race_claim.is_file():
                return {"id": command}
            return rows.get(path)

        def write(token, method, uri, seconds, nonce, _cutoff, *, body):
            self.assertEqual((token, method, uri), ("stub", "PUT", command + "?api-version=2024-07-01"))
            self.assertTrue(0 < seconds <= 8)
            self.assertTrue(claim.is_file())
            self.assertEqual(claim.stat().st_mode & 0o777, 0o600)
            saved = json.loads(claim.read_bytes())
            self.assertEqual(saved["bodySha256"], neo4j_prepare["sha"](body))
            self.assertEqual(saved["clientRequestId"], nonce)
            sent.append(uri)
            raise TimeoutError("simulated lost response")

        check = SimpleNamespace(major=major, prepared_sha=digest, enrollment_sha=enrollment, lease=lease, loader=loader,
                                subscription=SUB, observed_enrollment=self.started, deadline=self.end, cutoff=self.end,
                                now=lambda: self.now, seconds=lambda: 5, request=write, token="stub", resource=read,
                                compute=lambda _: {"properties": {"vmId": loader_id}})

        def bindings(*_):
            return body, original, original + timedelta(minutes=3), {"checkedAtUtc": self.now.isoformat(), "jobId": "scheduled"}, loader_id

        def submit(permit=approval, binding=bindings, directory=state):
            return neo4j_dispatch["dispatch"](check, directory, stage, review, review_sha, permit, approval_sha, binding=binding)

        with self.assertRaisesRegex(ValueError, "exact Run Command"):
            submit({**approval, "major": 18})

        def bad_guard(*args):
            command_body, observed, launch, guard, vm_id = bindings(*args)
            return command_body, observed, launch, {**guard, "checkedAtUtc": (original - timedelta(minutes=6)).isoformat()}, vm_id

        with self.assertRaisesRegex(ValueError, "no fresh paired scheduled retain"):
            submit(binding=bad_guard)

        def guard_after_expiry(*args):
            self.now = original + timedelta(minutes=5)
            command_body, observed, _, guard, vm_id = bindings(*args)
            return command_body, observed, original + timedelta(minutes=10), guard, vm_id

        with self.assertRaisesRegex(ValueError, "approved dispatch window"):
            submit(binding=guard_after_expiry)
        self.now = original
        with self.assertRaisesRegex(ValueError, "approved dispatch window"):
            submit(binding=lambda *_: (body, original, self.now, *bindings()[3:]))
        with self.assertRaisesRegex(ValueError, "live reconstructed command and loader"):
            submit({**approval, "loaderVmId": str(uuid.UUID(int=43))})
        with self.assertRaisesRegex(ValueError, "live reconstructed command and loader"):
            submit(binding=lambda *_: ({**body, "location": "eastus"}, *bindings()[1:]))
        rows[command] = {"id": command}
        with self.assertRaisesRegex(ValueError, "do not overwrite"):
            submit()
        del rows[command]
        self.assertFalse(claim.exists())
        self.assertEqual(sent, [])
        racing = True
        with self.assertRaisesRegex(ValueError, "appeared after intent"):
            submit({**approval, "stateDir": str(race_state)}, directory=race_state)
        self.assertTrue(race_claim.is_file())
        self.assertEqual(sent, [])
        racing = False
        with self.assertRaisesRegex(ValueError, "submission not confirmed.*observe without replay"):
            submit()
        self.assertEqual(len(sent), 1)
        with self.assertRaisesRegex(ValueError, "intent already exists"):
            submit()
        self.assertEqual(len(sent), 1)
        intent_sha = neo4j_prepare["sha"](claim.read_bytes())
        self.now += timedelta(minutes=6)

        def observe():
            return neo4j_dispatch["observe"](check, state, stage, review, review_sha, approval, approval_sha, intent_sha)

        with self.assertRaisesRegex(ValueError, "not visible"):
            observe()
        row = rows[command] = {"id": command, "location": "japaneast", "properties": {**body["properties"],
                "provisioningState": "Succeeded", "instanceView": {"startTime": original.isoformat(), "executionState": "Running"}}}
        observed = observe()
        self.assertEqual(observed["executionState"], "Running")
        self.assertFalse(observed["executionVerified"])
        row["properties"]["instanceView"]["startTime"] = (original + timedelta(minutes=4)).isoformat()
        with self.assertRaisesRegex(ValueError, "outside the original intent window"):
            observe()
        row["properties"]["source"] = {"script": "#!/bin/bash\nfalse\n"}
        with self.assertRaisesRegex(ValueError, "differs from the original claimed body"):
            observe()
        self.assertEqual(len(sent), 1)

    def test_neo4j_retirement_requires_all_original_private_disks_and_empty_subnets(self):
        _, _, _, state, digest = self.neo4j_plan()
        cfg = self.enrollment["settings"]
        body = {**self.enrollment, "format": "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1",
                "live": True, "preparedSha256": digest, "checkedAtUtc": self.started.isoformat()}
        live = json.dumps(body).encode()
        (state / "live-enrollment.json").write_bytes(live)
        live_sha = hashlib.sha256(live).hexdigest()
        rows = {}

        def read(token, path, seconds):
            self.assertEqual(token, "mock")
            self.assertTrue(0 < seconds <= 8)
            row = rows.get(path.split("?")[0])
            return (404, b"") if row is None else (200, json.dumps(row).encode())

        retirement = neo4j_retire["Retirement"](
            state, digest, live_sha,
            now=lambda: self.now, read=read, read_token=lambda _sub, _t: ("mock", self.now + timedelta(hours=1)),
        )
        tiny = {"natGateway": {"id": retirement.nat}, "networkSecurityGroup": {"id": retirement.nsg},
                "privateEndpoints": [{"id": retirement.absent[2][0]}]}
        retained = {
            retirement.vnet: {**self.resource(retirement.vnet, {
                "provisioningState": "Succeeded", "subnets": [self.resource(retirement.vnet + "/subnets/tiny", tiny)],
            }), "location": "japaneast"},
            retirement.nat: self.resource(retirement.nat, {"provisioningState": "Succeeded"}),
            retirement.nsg: self.resource(retirement.nsg, {"provisioningState": "Succeeded"}),
        }
        rows.update(retained)
        for lane, scope in zip(cfg["lanes"], self.scopes, strict=True):
            rows[scope] = {"id": scope, "tags": {
                "application": "agefreighter", "campaign": "afhs-20261118", "phase": "p2", "source": "neo4j44",
                "targetMajor": str(lane["targetMajor"]), "waveId": cfg["waveId"], "qualificationLease": lane["leaseId"],
            }}
            rows[scope + "/resources"] = {"value": []}
        for i, (lane, vm, disk, _) in enumerate(retirement.disks, 1):
            rows[lane["deleteTargets"][0] + "/resources"]["value"].append(
                {"id": vm, "type": "Microsoft.Compute/virtualMachines"},
            )
            rows[vm] = {**self.resource(vm, {"vmId": str(uuid.UUID(int=i)),
                        "storageProfile": {"osDisk": {"managedDisk": {"id": disk}}}}), "location": "japaneast",
                        "tags": {"qualificationLease": lane["leaseId"]}}
            rows[disk] = {**self.resource(disk, {"diskSizeGB": 128, "uniqueId": str(uuid.UUID(int=i + 10)),
                          "provisioningState": "Succeeded"}), "location": "japaneast", "managedBy": vm}

        def save(name, value):
            raw = neo4j_prepare["json_bytes"](value)
            (state / name).write_bytes(raw)
            return neo4j_prepare["sha"](raw)

        booted, workers = {}, []
        for i, (lane, scope) in enumerate(retirement.lanes):
            major = lane["targetMajor"]
            _, loader_vm, loader_disk, _ = retirement.disks[2 * i]
            _, source_vm, source_disk, _ = retirement.disks[2 * i + 1]
            common = {"major": major, "leaseId": lane["leaseId"], "loaderVmId": rows[loader_vm]["properties"]["vmId"]}
            workers.append({**common, "loaderId": loader_vm, "diskUniqueIds": {"os": rows[loader_disk]["properties"]["uniqueId"]}})
            deploy = scope + f"/providers/Microsoft.Resources/deployments/p2-{cfg['waveId']}-neo4j44-source-pg{major}"
            claim = save(f"source-apply-pg{major}-intent.json", {**common, "format": neo4j_prepare["SOURCE_INTENT"],
                         "preparedSha256": digest, "enrollmentSha256": live_sha, "deploymentId": deploy,
                         "claimedAtUtc": self.started.isoformat()})
            booted[major] = save(f"source-handoff-pg{major}-booted.json", {**common, "phase": "booted",
                                "preparedSha256": digest, "enrollmentSha256": live_sha, "sourceApplyIntentSha256": claim,
                                "sourceDeploymentId": deploy, "loaderId": loader_vm, "sourceId": source_vm,
                                "sourceVmId": rows[source_vm]["properties"]["vmId"],
                                "sourceOsDiskUniqueId": rows[source_disk]["properties"]["uniqueId"], "observedAtUtc": self.now.isoformat()})
        workers_sha = save("workers-live-verified.json", {"format": neo4j_prepare["WORKERS_VERIFIED"], "workersVerified": True,
                           "waveId": cfg["waveId"], "preparedSha256": digest, "enrollmentSha256": live_sha,
                           "observedAtUtc": self.started.isoformat(), "lanes": workers})
        foreign = retirement.disks[0]
        rows[foreign[2]]["managedBy"] = retirement.disks[2][1]
        with self.assertRaisesRegex(RuntimeError, "exact original Neo4j"):
            retirement.freeze(state, workers_sha, booted)
        rows[foreign[2]]["managedBy"] = foreign[1]
        original_uuid = rows[foreign[2]]["properties"]["uniqueId"]
        rows[foreign[2]]["properties"]["uniqueId"] = str(uuid.UUID(int=101))
        with self.assertRaisesRegex(ValueError, "changed since placement"):
            retirement.freeze(state, workers_sha, booted)
        rows[foreign[2]]["properties"]["uniqueId"] = original_uuid
        frozen = retirement.freeze(state, workers_sha, booted)
        raw = json.dumps(frozen).encode()
        (state / "retirement-frozen.json").write_bytes(raw)
        frozen_sha = hashlib.sha256(raw).hexdigest()
        rows.clear()
        tiny["privateEndpoints"].clear()
        rows.update(retained)
        self.now = self.end + timedelta(hours=1)
        for item in frozen["osDisks"]:
            snap = item["snapshot"]
            rows[snap] = {**self.resource(snap, {
                "provisioningState": "Succeeded", "incremental": True, "publicNetworkAccess": "Disabled",
                "networkAccessPolicy": "DenyAll", "timeCreated": self.end.isoformat(),
                "creationData": {"createOption": "Copy", "sourceResourceId": item["disk"], "sourceUniqueId": item["diskUniqueId"]},
            }), "location": "japaneast", "sku": {"name": "Standard_LRS"}}
        subnet = retirement.subnets[18]
        rows[subnet] = {**self.resource(subnet, {
            "provisioningState": "Succeeded", "addressPrefix": "10.86.2.48/28",
            "defaultOutboundAccess": False, "privateEndpointNetworkPolicies": "Enabled",
        }), "etag": "test-subnet"}
        proof = retirement.observe(state, frozen_sha)
        self.assertEqual(len(proof["privateSnapshots"]), 4)
        self.assertEqual(proof["emptySourceSubnets"], {subnet: "test-subnet"})
        self.assertEqual(proof["sourceSubnetsAbsent"], [retirement.subnets[17]])
        rows[subnet]["properties"]["ipConfigurations"] = [{"id": "still-attached"}]
        with self.assertRaisesRegex(ValueError, "unexpected consumers"):
            retirement.observe(state, frozen_sha)
        rows[subnet]["properties"]["ipConfigurations"] = []
        tiny["privateEndpoints"].append({"id": "foreign-endpoint"})
        with self.assertRaisesRegex(ValueError, "retained VNet"):
            retirement.observe(state, frozen_sha)
        tiny["privateEndpoints"].clear()
        rows[frozen["osDisks"][0]["snapshot"]]["properties"]["creationData"]["sourceUniqueId"] = str(uuid.UUID(int=99))
        with self.assertRaisesRegex(ValueError, "original private OS disk"):
            retirement.observe(state, frozen_sha)
        rows[frozen["osDisks"][0]["snapshot"]]["properties"]["creationData"]["sourceUniqueId"] = frozen["osDisks"][0]["diskUniqueId"]
        first = retirement.subnets[17]
        rows[first] = {"id": first, "etag": "pg17-etag",
                       "properties": {**rows[subnet]["properties"], "addressPrefix": "10.86.2.32/28"}}
        writes = []

        def send(token, method, uri, seconds, *, body=None, request_id=None, cutoff=None):
            if method == "GET":
                return read(token, uri, seconds)
            major = int(uri.split("?", 1)[0][-2:])
            self.assertEqual((method, uri, body), ("DELETE", retirement.subnets[major] + "?api-version=2024-07-01", None))
            self.assertEqual(json.loads(cleanup.claim_path(major).read_bytes())["clientRequestId"], request_id)
            self.assertTrue(self.now < cutoff)
            writes.append(major)
            if major == 17:
                raise TimeoutError("lost subnet deletion result")
            return 202, b""

        approval = {"format": neo4j_cleanup["APPROVAL"], "stateDir": str(state), "removeExactEmptySourceSubnets": True,
                    "subnetIds": list(retirement.subnets.values()), "preparedSha256": digest, "enrollmentSha256": live_sha,
                    "subscriptionId": SUB, "waveId": cfg["waveId"], "frozenSha256": frozen_sha,
                    "approvedAtUtc": self.now.isoformat(), "expiresAtUtc": (self.now + timedelta(minutes=5)).isoformat()}
        permit_sha = neo4j_prepare["sha"](neo4j_prepare["json_bytes"](approval))
        cleanup = neo4j_cleanup["Cleanup"](state, retirement, approval, permit_sha, frozen_sha, request=send)
        scope, api = retirement.absent[0]
        rows[scope] = self.resource(scope, {"provisioningState": "Deleting"})
        with self.assertRaisesRegex(ValueError, "original resource is still present"):
            cleanup.remove(17, None)
        self.assertFalse(cleanup.claim_path(17).exists())
        del rows[scope]
        with self.assertRaisesRegex(ValueError, "submission unconfirmed"):
            cleanup.remove(17, None)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            cleanup.remove(17, None)
        claim_sha = neo4j_prepare["sha"](cleanup.claim_path(17).read_bytes())
        with self.assertRaisesRegex(ValueError, "verify prior subnet removal"):
            cleanup.remove(18, claim_sha)
        self.assertFalse(cleanup.claim_path(18).exists())
        del rows[first]
        last = cleanup.remove(18, claim_sha)["subnetDeleteIntentSha256"]
        with self.assertRaisesRegex(ValueError, "have not reached 404"):
            cleanup.observe(claim_sha, last)
        del rows[subnet]
        summary = cleanup.observe(claim_sha, last)
        self.assertEqual(writes, [17, 18])
        terminal = json.loads(neo4j_prepare["pinned"](cleanup.output, summary["retirementVerifiedSha256"]))
        self.assertEqual(terminal["sourceSubnetsAbsent"], [first, subnet])
        self.assertEqual(len(terminal["privateSnapshots"]), 4)

    def test_latest_failed_job_is_not_replaced_by_an_older_success(self):
        old, = self.jobs["value"]
        newest = self.account + "/jobs/SCH_3"
        self.jobs["value"].append({"id": newest, "name": "SCH_3", "properties": {
            **old["properties"], "status": "Failed", "creationTime": self.now.isoformat(),
        }})
        with self.assertRaisesRegex(ValueError, "latest scheduled guard job"):
            self.check()
        self.assertNotIn(old["id"] + "/output", self.read_paths)

    def test_neo4j_command_waits_for_the_latest_guard_only_within_approval(self):
        self.configure(source="neo4j44")
        began = self.now
        finished = began + timedelta(minutes=2, seconds=11)
        old, = self.jobs["value"]
        newest = self.account + "/jobs/SCH_3"
        props = {**old["properties"], "status": "Queued", "creationTime": began.isoformat()}
        self.jobs["value"].append({"id": newest, "name": "SCH_3", "properties": props})
        self.responses[newest + "/output"] = self.output

        def sleep(seconds):
            self.now += timedelta(seconds=seconds)
            if self.now >= finished:
                props.update(status="Completed", endTime=finished.isoformat())

        raw = json.dumps(self.enrollment).encode()
        guard = mod["GuardReadback"](
            raw, hashlib.sha256(raw).hexdigest(), 1540, source="neo4j44", now=lambda: self.now,
            sleep=sleep, read_token=lambda _sub, _seconds: ("mock", self.end), get=self.get,
        )
        with self.assertRaisesRegex(ValueError, "guard readback cutoff expired"):
            guard(self.lane, self.end - (began + timedelta(minutes=4)))
        self.assertEqual(self.now, began + timedelta(minutes=2))

        self.now = began
        expires = began + timedelta(minutes=2, seconds=10)
        max_wait = mod["NEO4J_COMMAND_READBACK_WINDOW"]
        with self.assertRaisesRegex(ValueError, "guard readback cutoff expired"):
            guard(self.lane, self.end - expires, max_wait=max_wait)
        self.assertEqual(self.now, expires)
        self.assertNotIn(newest + "/output", self.read_paths)

        self.now = began
        expires = began + timedelta(minutes=4, seconds=45)
        result = guard(self.lane, self.end - expires, max_wait=max_wait)
        self.assertEqual(result["jobId"], newest)
        self.assertLessEqual(finished, datetime.fromisoformat(result["checkedAtUtc"]))
        self.assertLess(datetime.fromisoformat(result["checkedAtUtc"]), expires)
        self.assertNotIn(old["id"] + "/output", self.read_paths)

    def test_new_postings_or_retirement_cannot_authorize_recovery(self):
        self.output[1]["reportedMtdUSD"] = 1001
        with self.assertRaisesRegex(ValueError, "approved projection"):
            self.check()
        self.output[1]["reportedMtdUSD"] = 950
        self.output[1]["conservativeMtdUSD"] = 1541
        with self.assertRaisesRegex(ValueError, "approved projection"):
            self.check()
        self.output[1]["conservativeMtdUSD"] = 1380
        self.output[2]["decision"] = "budget"
        with self.assertRaisesRegex(ValueError, "did not retain the exact approved wave"):
            self.check()

    def test_only_exact_estimate_guard_can_attest_unknown_posted_cost(self):
        estimated = {"reportedMtdUSD": None, "costBasis": "estimate-no-posted-rows",
                     "conservativeMtdUSD": 1380}
        self.output[1] = estimated
        with self.assertRaisesRegex(ValueError, "unexpected basis"):
            self.check()
        self.configure(estimate=True)
        self.output[1] = {**estimated, "monthlyLimitUSD": 5250}
        self.assertIsNone(self.check()["reportedMtdUSD"])
        self.output[1]["conservativeMtdUSD"] = 999
        with self.assertRaisesRegex(ValueError, "approved projection"):
            self.check()

    def test_wrong_lease_and_changed_schedule_fail_before_job_lookup(self):
        original = self.lane.lease_id
        self.lane.lease_id = SUB
        with self.assertRaisesRegex(ValueError, "not enrolled"):
            self.check()
        self.assertFalse(self.read_paths)
        self.lane.lease_id = original
        self.responses[self.enrollment["schedules"][1]["schedule"]]["properties"]["isEnabled"] = False
        with self.assertRaisesRegex(ValueError, "enabled schedule or job link"):
            self.check()
        self.assertNotIn(self.account + "/jobs", self.read_paths)

    def test_schedule_cannot_change_timezone_or_execution_host(self):
        entry = self.enrollment["schedules"][0]
        self.responses[entry["schedule"]]["properties"]["timeZone"] = "Asia/Tokyo"
        with self.assertRaisesRegex(ValueError, "schedule or job link"):
            self.check()
        self.responses[entry["schedule"]]["properties"]["timeZone"] = "UTC"
        self.responses[entry["link"]]["properties"]["runOn"] = "unexpected-hybrid-worker"
        with self.assertRaisesRegex(ValueError, "schedule or job link"):
            self.check()
        self.assertNotIn(self.account + "/jobs", self.read_paths)

    def test_operator_selects_only_the_separately_pinned_lane_and_state(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        candidate = state / "candidate"
        candidate.mkdir()
        for name in operator["ARTIFACTS"] - {"qualification.test"}:
            shutil.copyfile(HERE / name, candidate / name)
        (candidate / "qualification.test").write_bytes(b"fixture for local scope verification only")
        artifacts = {name: operator["sha"](candidate / name) for name in operator["ARTIFACTS"]}

        def artifact(name, record):
            path = state / (name + ".json")
            path.write_bytes(json.dumps(record).encode())
            return path

        enrollment = artifact("enrollment", self.enrollment)
        admission = artifact("admission", {
            "waveId": WAVE, "postgresqlMajor": 17, "subscriptionId": SUB, "leaseId": self.lane.lease_id,
            "deadlineUtc": self.end.isoformat(), "guardConfigSha256": self.lane.guard_sha,
            "executableSha256": artifacts["qualification.test"],
        })
        oracle = artifact("oracle", {"digests": [{
            "layout": "ordinary", "mode": mode, "recordCount": count, "leaves": leaves,
            "fixtureRootSha256": "a" * 64, "rootSha256": "b" * 64,
        } for mode, count, leaves in (("base", 56_000_000, 561), ("append", 56_560_000, 577), ("upsert", 56_560_000, 577))]})
        approval = artifact("approval", {
            "format": "agefreighter-postgresql-p2-recovery-v1", "restartFaults": True, "region": "japaneast",
            "stateDir": str(state), "waveId": WAVE, "subscriptionId": SUB,
            "guardConfigSha256": self.lane.guard_sha, "enrollmentSha256": operator["sha"](enrollment),
            "projectedMtdUSD": 1540, "oracleSha256": operator["sha"](oracle), "artifactsSha256": artifacts,
            "leaseStartUtc": self.started.isoformat(), "leaseDeadlineUtc": self.end.isoformat(), "lanes": [{
                "postgresqlMajor": 17, "leaseId": self.lane.lease_id, "admissionSha256": operator["sha"](admission),
                "loaderId": self.lane.loader, "restartResourceId": self.lane.loader + "-source",
            }],
        })
        approval_sha = operator["sha"](approval)

        def prepare(directory=state, major=17, *, allow_clean_only=False):
            return operator["prepare"](approval, approval_sha, enrollment, admission, oracle, directory, major,
                                       allow_clean_only=allow_clean_only, here=candidate)

        lane, guard, payload, *_ = prepare()
        self.assertEqual(lane.resource, self.lane.loader + "-source")
        self.assertEqual((guard.wave, payload), (WAVE, admission.read_bytes()))
        with self.assertRaisesRegex(ValueError, "does not select exactly one lane"):
            prepare(major=18)
        with self.assertRaisesRegex(ValueError, "independently approved successor"):
            prepare(directory=state / "replacement-state")
        approval.write_bytes(approval.read_bytes().replace(b'"restartFaults": true', b'"restartFaults": false'))
        approval_sha = operator["sha"](approval)
        with self.assertRaisesRegex(ValueError, "selected operation"):
            prepare()
        self.assertEqual(vars(prepare(allow_clean_only=True)[0]), vars(lane))
        (candidate / "qualification.test").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact differs"):
            prepare(allow_clean_only=True)
