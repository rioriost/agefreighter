import base64
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID


HERE = Path(__file__).resolve().parent
mod = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-enrollment.py"))
cost = runpy.run_path(str(HERE / "horizondb-p2-postgresql-cost.py"))
readback = runpy.run_path(str(HERE / "reconcile-horizondb-p2-postgresql-enrollment.py"))
executor = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-enrollment.py"))
workers = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-workers.py"))
source = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-source.py"))
source_apply = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-source.py"))
source_parity = runpy.run_path(str(HERE / "verify-horizondb-p2-postgresql-source.py"))
source_detach = runpy.run_path(str(HERE / "detach-horizondb-p2-postgresql-source.py"))
loader_stage = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-loader.py"))
writer_inputs = runpy.run_path(str(HERE / "prepare-horizondb-p2-postgresql-writers.py"))
writer_apply = runpy.run_path(str(HERE / "apply-horizondb-p2-postgresql-writers.py"))
writer_setup = runpy.run_path(str(HERE / "configure-horizondb-p2-postgresql-writer.py"))
writer_sql = runpy.run_path(str(HERE / "verify-horizondb-p2-postgresql-writer.py"))
clean_start = runpy.run_path(str(HERE / "start-horizondb-p2-postgresql-clean.py"))
retire = runpy.run_path(str(HERE / "retire-horizondb-p2-postgresql.py"))
validation_tool = runpy.run_path(str(HERE / "validate-horizondb-p2-postgresql-stage.py"))
SUB = "00000000-0000-0000-0000-000000000001"
WAVE = "20261201-w01"
RETAINED = f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-tiny-20261118"
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def write(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def cost_response(*rows, subscription=SUB):
    return {
        "id": f"/subscriptions/{subscription}/providers/Microsoft.CostManagement/query/test",
        "properties": {"columns": [{"name": name} for name in ("Currency", "UsageDate", "PreTaxCost")],
                       "rows": list(rows), "nextLink": None},
    }


def mock_validation(path, receipt, now, stages, scans=()):
    path.parent.mkdir(exist_ok=True)
    names = [f"{stage}-{kind}.json" for stage in stages for kind in ("provider", "what-if")]
    names += [f"{stage}-checkov.json" for stage in scans] + ["policy-readback.json"]
    hashes = {name: write(path.parent / name, {"mock": name}) for name in names}
    return write(path, {**receipt, "completedAtUtc": now.isoformat(), "evidenceSha256": hashes})


class PostgresEnrollmentTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.retirement = self.root / "prior-retirement.json"
        self.physical = self.root / "prior-physical-snapshots.json"
        self.posted = self.root / "posted.json"
        self.commitments = self.root / "commitments.json"
        self.request = self.root / "proposal.json"
        self.out = self.root / "state"
        self.start = NOW + timedelta(minutes=25)
        self.end = self.start + timedelta(hours=16)
        groups, subnets, snapshots = mod["predecessor_inventory"](SUB, RETAINED, WAVE)
        self.frozen = {
            "approvalSha256": "a" * 64, "observedAtUtc": "2026-11-30T02:00:18+00:00", "sourceNeverSubmitted": False,
            "osDisks": [{"snapshot": sid, "diskUniqueId": str(UUID(int=i)), "disk": ids["diskId"], "vm": ids["vmId"]}
                        for i, (sid, ids) in enumerate(snapshots.items(), 1)],
        }
        frozen_sha = write(self.physical, self.frozen)
        self.prior = {"waveId": "20261130-w01", "groupsAndWritersAbsent": groups, "sourceSubnetsAbsent": subnets,
                      "privateSnapshots": sorted(snapshots), "retainedNetworkUnchanged": True,
                      "verifiedAtUtc": "2026-11-30T18:39:18+00:00", "sourceNeverSubmitted": False,
                      "approvalSha256": self.frozen["approvalSha256"], "frozenSha256": frozen_sha}
        retired_sha = write(self.retirement, self.prior)
        arm = {name: write(self.root / name, {"resources": [], "fixture": name}) for name in mod["TEMPLATES"]}
        artifacts = mod["TOOLS"]
        self.proposal = {
            "format": "agefreighter-postgresql-p2-enrollment-v2", "region": "japaneast",
            "stageSourceSubnets": True, "allowApprovedNatFallback": True, "postgresqlAutoStopException": True,
            "stateDir": str(self.out), "predecessorRetirementSha256": retired_sha,
            "predecessorPhysicalSnapshotsSha256": frozen_sha,
            "artifactsSha256": arm | {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in artifacts},
            "automationPrincipal": "00000000-0000-0000-0000-000000000002",
            "sshPublicKey": "ssh-ed25519 " + base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00 " + bytes(32)).decode(),
            "cost": {"approvedProjectedMtdUSD": "1440.37"},
            "settings": {
                "subscriptionId": SUB, "date": "20261118", "waveId": WAVE, "startedAtUtc": self.start.isoformat(),
                "preservedEvidenceDiskId": RETAINED + "/providers/Microsoft.Compute/disks/os",
                "baselineCostUSD": 900.37, "lagReserveUSD": 150,
                "lanes": [
                    {"source": "postgresql", "targetMajor": major, "leaseId": f"00000000-0000-0000-0000-0000000000{major}",
                     "deadlineUtc": self.end.isoformat(), "maxHourlyUSD": 10, "deletionReserveUSD": 30,
                     "deleteTargets": [f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-p2-{WAVE}-postgresql-pg{major}"]}
                    for major in (17, 18)
                ],
            },
        }
        self.stage_cost(10, "890.37")

    def stage_cost(self, posted, additional, now=NOW):
        wave = self.proposal["settings"]["waveId"]
        path, api, body = cost["query_inputs"](SUB, wave, now)
        posted_sha = write(self.posted, {
            "format": cost["POSTED_FORMAT"], "subscriptionId": SUB, "waveId": wave,
            "requestedAtUtc": now.isoformat(), "checkedAtUtc": now.isoformat(), "query": {"path": path + api, "body": body},
            "response": cost_response(["USD", int(now.strftime("%Y%m%d")), posted]),
        })
        commitments_sha = write(self.commitments, {
            "format": cost["COMMITMENTS_FORMAT"], "subscriptionId": SUB, "waveId": wave,
            "billingMonthUtc": now.strftime("%Y-%m"), "reviewedAtUtc": now.isoformat(), "postedCostSha256": posted_sha,
            "additionalCommitments": [{"reference": "retained", "basis": "mock readback and current tariff", "amountUSD": additional}],
        })
        self.proposal["cost"].update(
            evidenceSha256={"posted-cost.json": posted_sha, "cost-commitments.json": commitments_sha},
            checkedAtUtc=now.isoformat(), postedMtdUSD=str(posted), committedMtdUSD=str(Decimal(str(posted)) + Decimal(additional)),
        )

    def prepare(self, proposal=None, *, now=NOW):
        sha = write(self.request, self.proposal if proposal is None else proposal)
        return mod["prepare"](self.request, sha, self.retirement, self.physical, self.root, self.out,
                              posted_cost_path=self.posted, commitments_path=self.commitments, now=now)

    def test_prepared_plan_pins_parameters_guard_and_four_unsuffixed_schedules(self):
        plan = self.prepare()
        self.assertEqual(json.loads((self.out / "prepared.json").read_bytes()), plan)
        self.assertFalse(plan["live"])
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(plan["forecastMtdUSD"], "1440.37")
        for saved, original in (("predecessor-retirement.json", self.retirement),
                                ("predecessor-physical-snapshots.json", self.physical),
                                ("posted-cost.json", self.posted), ("cost-commitments.json", self.commitments)):
            self.assertEqual((self.out / saved).read_bytes(), original.read_bytes())
            self.assertEqual((self.out / saved).stat().st_mode & 0o777, 0o600)
        for slot, entry in enumerate(plan["schedules"]):
            body = entry["scheduleBody"]["properties"]
            self.assertEqual(body["startTime"], (self.start + timedelta(minutes=slot * 15)).isoformat())
            self.assertEqual(body["expiryTime"], (self.end + timedelta(hours=4)).isoformat())
            self.assertTrue(body["isEnabled"])
            name = f"p2-{WAVE}-postgresql-q{slot}"
            self.assertTrue(entry["schedule"].endswith("/" + name))
            self.assertEqual(entry["linkBody"]["properties"]["schedule"]["name"], name)
        source = (self.out / "guard.py").read_bytes()
        self.assertEqual(plan["guard"]["sourceSha256"], hashlib.sha256(source).hexdigest())
        self.assertEqual(len(plan["guard"]["enrolledDeletionScopes"]), 2)
        for stage in ("enroll", "workers", "writers"):
            raw = (self.out / f"{stage}.parameters.json").read_bytes()
            self.assertEqual(plan["parametersSha256"][f"{stage}.parameters.json"], hashlib.sha256(raw).hexdigest())
            values = json.loads(raw)["parameters"]
            self.assertEqual(values["fallbackShutdownTime"]["value"], self.end.strftime("%H%M"))
            self.assertEqual(values["allowApprovedNatFallback"]["value"], stage == "writers")
        with self.assertRaisesRegex(ValueError, "new canonical"):
            self.prepare()

    def test_pins_cannot_be_substituted_and_exact_retirement_is_required(self):
        proposals = []
        wrong_hash = deepcopy(self.proposal)
        wrong_hash["artifactsSha256"]["wave.arm.json"] = "0" * 64
        proposals.append((wrong_hash, "does not match"))
        wrong_bytes = deepcopy(self.proposal)
        wrong_bytes["predecessorRetirementSha256"] = "1" * 64
        proposals.append((wrong_bytes, "does not match"))
        insufficient = deepcopy(self.proposal)
        insufficient["predecessorRetirementSha256"] = write(
            self.retirement, {**self.prior, "privateSnapshots": self.prior["privateSnapshots"][:3]},
        )
        proposals.append((insufficient, "lacks exact groups"))
        for proposal, message in proposals:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.prepare(proposal)
            self.assertFalse(self.out.exists())

    def test_requires_physical_snapshot_proof_linked_to_the_exact_retirement(self):
        rows = self.frozen["osDisks"]
        for fields, reason in (
            ({"approvalSha256": "b" * 64}, "does not bind"),
            ({"observedAtUtc": "2026-11-30T16:55:00+00:00"}, "does not bind"),
            ({"sourceNeverSubmitted": True}, "does not bind"),
            ({"osDisks": rows[:-1]}, "four distinct"),
            ({"osDisks": [{**rows[0], "disk": rows[1]["disk"]}, *rows[1:]]}, "unexpected disk"),
            ({"osDisks": [{**rows[0], "diskUniqueId": rows[1]["diskUniqueId"]}, *rows[1:]]}, "four distinct"),
        ):
            frozen_sha = write(self.physical, {**self.frozen, **fields})
            proposal = {**self.proposal, "predecessorPhysicalSnapshotsSha256": frozen_sha,
                        "predecessorRetirementSha256": write(self.retirement, {**self.prior, "frozenSha256": frozen_sha})}
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, reason):
                self.prepare(proposal)
            self.assertFalse(self.out.exists())
        proposal = {**self.proposal, "predecessorPhysicalSnapshotsSha256": write(self.physical, self.frozen),
                    "predecessorRetirementSha256": write(self.retirement, {**self.prior, "frozenSha256": "b" * 64})}
        with self.assertRaisesRegex(ValueError, "does not bind"):
            self.prepare(proposal)

    def test_guard_retirement_with_present_subnets_is_not_full_retirement(self):
        guard_only = {key: value for key, value in self.prior.items()
                      if key not in {"sourceSubnetsAbsent", "retainedNetworkUnchanged"}}
        guard_only["sourceSubnetReadback"] = {"17": "present", "18": "present"}
        proposal = {**self.proposal, "predecessorRetirementSha256": write(self.retirement, guard_only)}
        with self.assertRaisesRegex(ValueError, "20261130-w01.*source subnets"):
            self.prepare(proposal)
        self.assertFalse(self.out.exists())

    def test_previous_full_retirement_cannot_authorize_a_new_wave(self):
        wave = "20261130-w01"
        groups, subnets, inventory = mod["predecessor_inventory"](SUB, RETAINED, wave)
        frozen = {**self.frozen, "observedAtUtc": "2026-11-29T06:14:48+00:00", "osDisks": [
            {"snapshot": snapshot, "diskUniqueId": str(UUID(int=index)), "disk": ids["diskId"], "vm": ids["vmId"]}
            for index, (snapshot, ids) in enumerate(inventory.items(), 1)
        ]}
        prior = {**self.prior, "waveId": "20261129-w01", "verifiedAtUtc": "2026-11-29T22:49:18+00:00",
                 "groupsAndWritersAbsent": groups, "sourceSubnetsAbsent": subnets, "privateSnapshots": sorted(inventory),
                 "frozenSha256": write(self.physical, frozen)}
        raw = json.dumps(prior).encode()
        at = datetime.fromisoformat
        self.assertEqual(mod["predecessor_evidence"](raw, self.physical.read_bytes(), SUB, RETAINED,
                                                     at, NOW, wave=wave)[0], groups)
        with self.assertRaisesRegex(ValueError, "20261130-w01 retirement lacks"):
            mod["predecessor_evidence"](raw, self.physical.read_bytes(), SUB, RETAINED, at, NOW, wave=WAVE)

    def test_blocks_stale_cross_month_costs_and_insufficient_reserves(self):
        for fields, settings in (
            ({"checkedAtUtc": (NOW - timedelta(seconds=1)).isoformat()}, {}),
            ({"committedMtdUSD": "1000"}, {}),
            ({"approvedProjectedMtdUSD": "1440.36"}, {}),
            ({"approvedProjectedMtdUSD": "3750"}, {}),
            ({}, {"lagReserveUSD": 149}),
        ):
            proposal = deepcopy(self.proposal)
            proposal["cost"].update(fields)
            proposal["settings"].update(settings)
            with self.subTest(fields=fields, settings=settings), self.assertRaisesRegex(ValueError, "cost envelope"):
                self.prepare(proposal)
            self.assertFalse(self.out.exists())

    def test_december_enrollment_and_readback_use_the_explicit_5250_envelope(self):
        self.proposal["settings"].update(monthlyLimitUSD=5250, baselineCostUSD=4700)
        self.stage_cost(4300, "400")
        cost = self.proposal["cost"]
        for value in ("5239.99", "5250"):
            cost["approvedProjectedMtdUSD"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "cost envelope"):
                self.prepare()
            self.assertFalse(self.out.exists())
        cost["approvedProjectedMtdUSD"] = "5240"
        plan, replies, _, _ = self.deployed()
        self.assertEqual(plan["forecastMtdUSD"], "5240.0")
        digest = self.reconcile(replies)
        receipt = (self.out / "live-enrollment.json").read_bytes()
        gate = readback["automation"]["GuardReadback"](receipt, digest, plan["approvedProjectedMtdUSD"])
        self.assertEqual(gate.cap, 5250)

    def test_retired_predecessor_allows_a_bounded_november_successor(self):
        now = datetime(2026, 11, 28, 1, tzinfo=timezone.utc)
        wave = "20261128-w01"
        start = now + timedelta(minutes=25)
        settings = self.proposal["settings"]
        settings.update(waveId=wave, startedAtUtc=start.isoformat(), monthlyLimitUSD=5250, baselineCostUSD=4700)
        for lane in settings["lanes"]:
            lane.update(deadlineUtc=(start + timedelta(hours=16)).isoformat(),
                        deleteTargets=[lane["deleteTargets"][0].replace(WAVE, wave)])
        self.stage_cost(1060, "3640", now)
        self.proposal["cost"]["approvedProjectedMtdUSD"] = "5240"
        groups, subnets, snapshots = mod["predecessor_inventory"](SUB, RETAINED, wave)
        w04_sha = write(self.retirement, {
            "groupsAndWritersAbsent": groups, "sourceSubnetsAbsent": subnets, "privateSnapshots": sorted(snapshots),
            "retainedNetworkUnchanged": True, "verifiedAtUtc": "2026-11-27T18:45:00+00:00",
        })
        w04 = {
            "format": "w04-physical-snapshot-provenance-v1", "verifiedAtUtc": "2026-11-27T18:46:00+00:00",
            "independentRetirementSha256": w04_sha, "preCutoffDiskProvenanceSha256": "a" * 64,
            "snapshots": [{"snapshotId": sid, "diskUniqueId": str(UUID(int=i)), **ids}
                          for i, (sid, ids) in enumerate(snapshots.items(), 1)],
        }
        self.proposal["predecessorRetirementSha256"] = w04_sha
        self.proposal["predecessorPhysicalSnapshotsSha256"] = write(self.physical, w04)
        with self.assertRaisesRegex(ValueError, "20261130-w01 retirement lacks"):
            mod["predecessor_evidence"](self.retirement.read_bytes(), self.physical.read_bytes(), SUB, RETAINED,
                                        datetime.fromisoformat, NOW, wave=WAVE)
        self.proposal["predecessorPhysicalSnapshotsSha256"] = write(
            self.physical, {**w04, "verifiedAtUtc": (now + timedelta(seconds=1)).isoformat()},
        )
        with self.assertRaisesRegex(ValueError, "does not bind the independent retirement"):
            self.prepare(now=now)
        self.proposal["predecessorPhysicalSnapshotsSha256"] = write(self.physical, w04)
        plan = self.prepare(now=now)
        self.assertEqual(plan["forecastMtdUSD"], "5240.0")
        self.assertEqual(plan["firstScheduledUtc"], start.isoformat())
        self.assertLess(datetime.fromisoformat(plan["expiresUtc"]), NOW)

    def test_enrollment_rejects_relabelled_cost_rows_and_unbound_commitments(self):
        proposal = deepcopy(self.proposal)
        posted = json.loads(self.posted.read_bytes())
        posted["response"]["properties"]["rows"][0][1] = 20261130
        proposal["cost"]["evidenceSha256"]["posted-cost.json"] = write(self.posted, posted)
        with self.assertRaisesRegex(ValueError, "outside the requested month"):
            self.prepare(proposal)
        self.assertFalse(self.out.exists())
        self.stage_cost(10, "890.37")
        review = json.loads(self.commitments.read_bytes())
        for fields, reason in (
            ({"postedCostSha256": "0" * 64}, "must bind"),
            ({"billingMonthUtc": "2026-11"}, "must bind"),
            ({"additionalCommitments": []}, "commitment inventory"),
        ):
            proposal = deepcopy(self.proposal)
            proposal["cost"]["evidenceSha256"]["cost-commitments.json"] = write(self.commitments, {**review, **fields})
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, reason):
                self.prepare(proposal)
            self.assertFalse(self.out.exists())

    def test_cost_capture_is_read_only_same_month_and_requires_complete_usd_rows(self):
        out = self.root / "additional-posted.json"
        cli = Mock(return_value=b"")
        with self.assertRaisesRegex(ValueError, "successor's UTC billing month"):
            cost["capture"](SUB, WAVE, out, now=lambda: NOW - timedelta(seconds=1), run=cli)
        cli.assert_not_called()
        with self.assertRaisesRegex(ValueError, "has not returned"):
            cost["capture"](SUB, WAVE, out, now=lambda: NOW, run=cli)
        self.assertFalse(out.exists())
        for response, reason in (
            (cost_response(), "no data"),
            (cost_response(["JPY", 20261201, 1]), "USD scope"),
            (cost_response(["USD", 20261201, 1], subscription=str(UUID(int=999))), "exact subscription"),
        ):
            cli.return_value = json.dumps(response).encode()
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                cost["capture"](SUB, WAVE, out, now=lambda: NOW, run=cli)
            self.assertFalse(out.exists())
        document = cost_response(["USD", 20261201, 0])
        document["id"] = document["id"].removeprefix("/")
        cli.return_value = json.dumps(document).encode()
        posted, digest = cost["capture"](SUB, WAVE, out, now=lambda: NOW, run=cli)
        self.assertEqual(posted, 0)
        self.assertEqual(digest, hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        args = cli.call_args.args[0]
        self.assertEqual(args[:4], ["az", "rest", "--method", "post"])
        self.assertEqual(json.loads(args[args.index("--body") + 1])["timePeriod"]["from"], NOW.isoformat())
        with self.assertRaisesRegex(ValueError, "new canonical"):
            cost["capture"](SUB, WAVE, out, now=lambda: NOW, run=cli)
        next_day = NOW + timedelta(days=1)
        daily = cost_response(["USD", 20261201, 0.1], ["USD", 20261202, 0.2])
        self.assertEqual(cost["posted_total"](daily, SUB, next_day), Decimal("0.3"))
        daily["properties"]["nextLink"] = "mock-page"
        with self.assertRaisesRegex(ValueError, "complete nonempty"):
            cost["posted_total"](daily, SUB, next_day)

    def stage_unposted_cost(self):
        auth = runpy.run_path(str(HERE / mod["GUARD"]))
        posted = json.loads(self.posted.read_bytes())
        posted["response"] = cost_response()
        posted_sha = write(self.posted, posted)
        review = json.loads(self.commitments.read_bytes())
        review["postedCostSha256"] = posted_sha
        self.proposal["cost"].update(
            evidenceSha256={"posted-cost.json": posted_sha, "cost-commitments.json": write(self.commitments, review)},
            postedMtdUSD=None, committedMtdUSD="890.37",
        )
        self.proposal["settings"]["monthlyLimitUSD"] = 5250
        self.proposal["settings"]["costPostingPolicy"] = auth["P2_ESTIMATE_POLICY"]
        return posted

    def test_exact_early_december_wave_can_use_verified_empty_cost_not_zero(self):
        posted = self.stage_unposted_cost()
        forged_zero = deepcopy(self.proposal)
        forged_zero["cost"]["postedMtdUSD"] = 0
        with self.assertRaisesRegex(ValueError, "cost envelope"):
            self.prepare(forged_zero)
        self.assertFalse(self.out.exists())
        plan = self.prepare()
        self.assertEqual(plan["additionalCommitmentsUSD"], "890.37")
        self.assertEqual(plan["forecastMtdUSD"], "1440.37")
        self.assertIsNone(cost["posted_total"](posted["response"], SUB, NOW, allow_empty=True))
        posted["response"]["properties"]["@odata.nextLink"] = "mock-page"
        with self.assertRaisesRegex(ValueError, "complete nonempty"):
            cost["posted_total"](posted["response"], SUB, NOW, allow_empty=True)
        with self.assertRaisesRegex(ValueError, "not authorized"):
            cost["capture"](SUB, "20261201-w02", self.root / "other-wave.json", allow_empty=True, now=lambda: NOW,
                            run=Mock(return_value=json.dumps(cost_response()).encode()))

    def test_cannot_replay_november_or_enroll_without_schedule_lead_time(self):
        november = deepcopy(self.proposal)
        november["settings"]["startedAtUtc"] = "2026-11-30T16:00:00+00:00"
        for lane in november["settings"]["lanes"]:
            lane["deadlineUtc"] = "2026-12-01T08:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "schedule or enrollment lead time"):
            self.prepare(november, now=NOW - timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "schedule or enrollment lead time"):
            self.prepare(now=NOW + timedelta(minutes=10))
        self.assertFalse(self.out.exists())

    def deployed(self):
        plan = self.prepare()
        account = plan["accountId"]
        principal = plan["principal"]
        runbook = account + "/runbooks/" + plan["guard"]["runbook"]
        pairs = {}

        def resource(rid, properties, **kwargs):
            pairs[rid] = {"id": rid, "properties": properties, **kwargs}

        resource(account, {}, location="japaneast", identity={"principalId": principal})
        resource(runbook, {"state": "Published"})
        pairs[runbook + "/content"] = (self.out / "guard.py").read_bytes().removesuffix(b"\n")
        for entry in plan["schedules"]:
            resource(entry["schedule"], entry["scheduleBody"]["properties"])
            resource(entry["link"], entry["linkBody"]["properties"])
        role_ids = []
        for lane in plan["settings"]["lanes"]:
            scope, = lane["deleteTargets"]
            resource(scope, {"provisioningState": "Succeeded"}, location="japaneast", tags={
                "application": "agefreighter", "campaign": "afhs-20261118", "phase": "p2", "source": "postgresql",
                "targetMajor": str(lane["targetMajor"]), "waveId": WAVE, "qualificationLease": lane["leaseId"],
                "CostControl": "Ignore",
            })
            id_, expected = readback["preview"]["role"](
                scope, account, "horizon-p2-lease-guard", f"/subscriptions/{SUB}", readback["preview"]["GUARD_ROLE"],
            )
            resource(id_, {**expected["properties"], "scope": scope, "principalId": principal})
            role_ids.append(id_)
            pairs[scope + "/resources"] = {"value": []}
        return plan, pairs, role_ids, runbook

    def reconcile(self, responses, *, now=NOW, plan_sha=None):
        if plan_sha is None:
            plan_sha = hashlib.sha256((self.out / "prepared.json").read_bytes()).hexdigest()

        def token(subscription, seconds):
            self.assertEqual(subscription, SUB)
            self.assertGreater(seconds, 0)
            return "mock", now + timedelta(hours=1)

        def get(credential, path, seconds):
            self.assertEqual(credential, "mock")
            self.assertGreater(seconds, 0)
            value = responses[path.split("?", 1)[0]]
            return value if isinstance(value, bytes) else json.dumps(value).encode()

        return readback["reconcile"](self.out, plan_sha, now=lambda: now, read_token=token, get=get)

    def test_exact_published_enrollment_yields_a_receipt_usable_by_r5(self):
        plan, replies, _, runbook = self.deployed()
        digest = self.reconcile(replies)
        path = self.out / "live-enrollment.json"
        data = path.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        enrollment = json.loads(data)
        self.assertEqual(enrollment["guard"]["publishedSourceSha256"], hashlib.sha256(replies[runbook + "/content"]).hexdigest())
        runtime = readback["automation"]["GuardReadback"](data, digest, plan["approvedProjectedMtdUSD"])
        self.assertEqual(set(runtime.scopes), set(plan["guard"]["enrolledDeletionScopes"]))
        with self.assertRaisesRegex(ValueError, "already recorded"):
            self.reconcile(replies)

    def test_reader_only_review_reconciles_azure_utc_alias_without_replaying(self):
        plan, replies, _, _ = self.deployed()
        original = deepcopy(plan)
        replacements = {}
        for name in readback["READERS"]:
            replacements[name] = {"original": "a" * 64, "corrected": plan["toolSha256"][name]}
            original["toolSha256"][name] = replacements[name]["original"]
        original_path = self.out / "prepared.json"
        original_sha = write(original_path, original)
        intent = self.out / "enrollment-apply-intent.json"
        intent_sha = write(intent, {"preparedSha256": original_sha})
        path = self.out / "enrollment-reader-review.json"
        review = {"format": "agefreighter-postgresql-p2-enrollment-reader-review-v1", "preparedSha256": original_sha,
                  "originalApplyIntentSha256": intent_sha, "waveId": WAVE, "stateDir": str(self.out),
                  "readersSha256": replacements}
        foreign = {**replacements, "apply-horizondb-p2-postgresql-enrollment.py": {}}
        with self.assertRaisesRegex(ValueError, "changes more"):
            readback["load_plan"](self.out, write(path, {**review, "readersSha256": foreign}))
        for entry in plan["schedules"]:
            replies[entry["schedule"]]["properties"] = {**entry["scheduleBody"]["properties"], "timeZone": "Etc/UTC"}
        digest = self.reconcile(replies, plan_sha=write(path, review))
        enrollment = json.loads((self.out / "live-enrollment.json").read_bytes())
        self.assertEqual(enrollment["preparedSha256"], mod["sha"](path.read_bytes()))
        self.assertEqual(mod["sha"](original_path.read_bytes()), original_sha)
        self.assertEqual(mod["sha"](intent.read_bytes()), intent_sha)
        self.assertEqual(digest, mod["sha"]((self.out / "live-enrollment.json").read_bytes()))

    def test_worker_reviews_require_a_complete_independent_retained_inventory(self):
        plan, replies, _, runbook = self.deployed()
        enrollment_sha = self.reconcile(replies)
        plan_sha = mod["sha"]((self.out / "prepared.json").read_bytes())
        vnet = plan["sourceSubnetIds"][0].split("/subnets/", 1)[0]
        rows = [{"id": runbook}, {"id": vnet}]
        out = self.out / "worker-reviews"

        def capture(payload):
            def get(token, path, seconds):
                self.assertEqual((token, path.split("?", 1)[0]), ("mock", RETAINED + "/resources"))
                self.assertGreater(seconds, 0)
                return json.dumps(payload).encode()

            return readback["worker_reviews"](self.out, plan_sha, enrollment_sha, now=lambda: NOW,
                                             read_token=lambda *_: ("mock", self.end), get=get)

        for invalid in ({"value": rows, "nextLink": "later"}, {"value": [*rows, {"id": vnet.upper()}]},
                        {"value": [*rows, {"id": f"/subscriptions/{SUB}/resourceGroups/foreign/providers/Microsoft.Network/v"}]},
                        {"value": [*rows, {"id": plan["sourceSubnetIds"][0]}]}, {"value": rows[1:]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                capture(invalid)
            self.assertFalse(out.exists())
        digest = capture({"value": rows})
        receipt = json.loads(mod["pinned"](out / "review-inputs.json", digest))
        for stage, ignored in (("subnets", [runbook, vnet]), ("workers", plan["guard"]["enrolledDeletionScopes"])):
            spec = json.loads(mod["pinned"](out / f"{stage}-review.json", receipt["reviewsSha256"][stage]))
            self.assertEqual(spec["ignoredResourceIds"], ignored)
        bindings = validation_tool["stage_inputs"](self.out, plan_sha, "workers", digest, None)
        self.assertEqual(set(bindings[6]), {"subnets", "workers"})

    def test_stage_validation_never_issues_receipts_for_failed_or_late_probes(self):
        plan, expected, roles, _ = self.deployed()
        plan_sha = mod["sha"]((self.out / "prepared.json").read_bytes())
        sub = f"/subscriptions/{SUB}"
        resources = plan["guard"]["enrolledDeletionScopes"]
        rows = [{"changeType": "Create", "resourceId": rid, "after": (
            expected[rid] if rid in resources else {"id": rid, "properties": {
                key: value for key, value in expected[rid]["properties"].items() if key != "scope"
            }}
        )} for rid in [*resources, *roles]]
        policies = [{"id": sub + "/providers/Microsoft.Authorization/policyAssignments/test",
                     "properties": {"policyDefinitionId": "/providers/Microsoft.Authorization/policyDefinitions/test"}}]
        baseline = self.root / "reviewable-policy"

        def inspect(argv, *, timeout):
            self.assertEqual(argv[:4], ["az", "rest", "--method", "get"])
            return json.dumps({"value": policies}).encode()

        policy_sha = validation_tool["inspect_policy"](self.out, plan_sha, "enroll", None, baseline, run=inspect)
        policy = baseline / "policy-candidate.json"
        self.assertFalse((baseline / "validation.json").exists())
        out = self.root / "validated"
        stop = NOW

        def issue(fault=None):
            def az(argv, *, timeout):
                self.assertGreater(timeout, 0)
                self.assertLessEqual(timeout, 180)
                self.assertIn(SUB, argv)
                if argv[1] == "rest":
                    self.assertEqual(argv[2:4], ["--method", "get"])
                    self.assertIn(sub + "/providers/Microsoft.Authorization/policyAssignments?", argv[argv.index("--url") + 1])
                    data = policies
                    if fault == "policy":
                        data = []
                    elif fault == "foreign-policy":
                        data = [{**policies[0], "id": policies[0]["id"].replace(SUB, "00000000-0000-0000-0000-000000000003")}]
                    return json.dumps({"value": data}).encode()
                self.assertEqual(argv[:3], ["az", "deployment", "sub"])
                self.assertEqual(argv[argv.index("--validation-level") + 1], "Provider")
                self.assertEqual(Path(argv[argv.index("--template-file") + 1]).read_bytes(), (self.out / "wave.arm.json").read_bytes())
                self.assertEqual(Path(argv[argv.index("--parameters") + 1][1:]).read_bytes(),
                                 (self.out / "enroll.parameters.json").read_bytes())
                if argv[3] == "validate":
                    diagnostics = [{"code": "NestedDeploymentShortCircuited"}] if fault == "provider" else []
                    return json.dumps({"id": sub + "/providers/Microsoft.Resources/deployments/" + argv[argv.index("--name") + 1],
                                       "properties": {"provisioningState": "Succeeded", "diagnostics": diagnostics}}).encode()
                self.assertEqual(argv[3], "what-if")
                self.assertIn("FullResourcePayloads", argv)
                if fault == "late":
                    nonlocal stop
                    stop = NOW + timedelta(minutes=3)
                return json.dumps({"status": "Succeeded", "changes": rows if fault != "preview" else rows[:-1]}).encode()

            return validation_tool["validate"](self.out, plan_sha, "enroll", None, None, policy, policy_sha, out,
                                               now=lambda: stop, run=az)

        for fault, reason in (("policy", "Effective Azure Policy"), ("foreign-policy", "foreign, or duplicate policy"),
                              ("provider", "Provider validation failed"),
                              ("preview", "omitted required"), ("late", "deadline expired")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                issue(fault)
            self.assertFalse(out.exists())
        stop = NOW
        sha = issue()
        receipt = out / "validation.json"
        body = {"format": "agefreighter-postgresql-p2-enrollment-validation-v1", "passed": True, "preparedSha256": plan_sha,
                "enrollReviewSha256": plan["enrollReviewSha256"], "stage": "enroll"}
        check = readback["preview"]["check_validation"]
        check(receipt, sha, body, ("enroll",), NOW, "Stale validation")
        with self.assertRaisesRegex(ValueError, "Stale validation"):
            check(receipt, sha, body, ("enroll",), NOW + timedelta(minutes=10, seconds=1), "Stale validation")
        write(out / "enroll-provider.json", {"changed": True})
        with self.assertRaisesRegex(ValueError, "evidence differs"):
            check(receipt, sha, body, ("enroll",), NOW, "Stale validation")

    def test_scoped_checkov_requires_coverage_except_for_active_horizondb(self):
        workload = b'{"resources":[]}'
        empty = dict(passed=0, failed=0, parsing_errors=0, skipped=0, resource_count=0)

        def run(argv, *, timeout, cwd, env):
            self.assertIn("--skip-results-upload", argv)
            self.assertEqual(Path(argv[argv.index("-f") + 1]).read_bytes(), workload)
            return json.dumps(empty).encode()

        with self.assertRaisesRegex(ValueError, "lacked expected coverage"):
            validation_tool["checkov"]((workload, ()), run, "source")
        validation_tool["checkov"]((workload, ()), run, "writers")

    def test_rejects_live_drift_without_emitting_a_receipt(self):
        plan, responses, roles, runbook = self.deployed()
        schedule = plan["schedules"][2]["schedule"]
        listing = plan["guard"]["enrolledDeletionScopes"][0] + "/resources"
        for path, replacement, message in (
            (runbook + "/content", b"unreviewed content\n", "content differs"),
            (schedule, {**responses[schedule], "properties": {**responses[schedule]["properties"], "isEnabled": False}}, "schedule or runbook"),
            (roles[0], {**responses[roles[0]], "properties": {**responses[roles[0]]["properties"], "scope": RETAINED}}, "role differs"),
            (listing, {"value": [], "nextLink": "opaque"}, "not verifiably empty"),
        ):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                self.reconcile(responses | {path: replacement})
            self.assertFalse((self.out / "live-enrollment.json").exists())
        with self.assertRaisesRegex(ValueError, "Outside the original"):
            self.reconcile(responses, now=self.start + timedelta(minutes=8))

    def test_worker_admission_requires_fresh_paired_retain_and_capacity(self):
        plan, replies, _, _ = self.deployed()
        enrollment_sha = self.reconcile(replies)
        plan_sha = hashlib.sha256((self.out / "prepared.json").read_bytes()).hexdigest()
        time_ = self.start + timedelta(minutes=4)
        account = plan["accountId"]
        job = account + "/jobs/SCH_1"
        replies[account + "/jobs"] = {
            "value": [{"id": job, "name": "SCH_1", "properties": {
                "status": "Completed", "runbook": {"name": plan["guard"]["runbook"]},
                "creationTime": self.start.isoformat(), "endTime": (time_ - timedelta(minutes=2)).isoformat(),
            }}],
        }
        scopes = plan["guard"]["enrolledDeletionScopes"]
        lines = [
            {"waveId": WAVE, "guardConfigSha256": plan["guard"]["guardConfigSha256"], "enrolledDeletionScopes": scopes},
            {"reportedMtdUSD": 100, "conservativeMtdUSD": 1399, "monthlyLimitUSD": 3750},
            *({"scope": scope, "leaseId": lane["leaseId"], "decision": "retain"}
              for scope, lane in zip(scopes, plan["settings"]["lanes"], strict=True)),
        ]

        def verify(raw, expected, projection, *, now):
            def read(token, path, seconds):
                value = replies[path.split("?", 1)[0]]
                return value if isinstance(value, bytes) else json.dumps(value).encode()

            return readback["automation"]["GuardReadback"](
                raw, expected, projection, now=now, get=read,
                read_token=lambda sub, seconds: ("mock", time_ + timedelta(hours=1)),
            )

        output = self.out / "workers-read-admission.json"
        needed = {"cores": 48, "standardDDSv5Family": 16, "standardEBDSv5Family": 32}

        def admit(regional_used, log):
            replies[job + "/output"] = b"\n".join(json.dumps(line).encode() for line in log)

            def quota(sub, timeout):
                def az(argv, *, timeout):
                    usage = argv[2] == "usage"
                    prop = "usages" if usage else "limit"
                    self.assertIn(f"/subscriptions/{SUB}/providers/Microsoft.Compute/locations/japaneast", argv)
                    counters = dict.fromkeys(needed, 100)
                    if usage:
                        counters = dict.fromkeys(needed, 0) | {"cores": regional_used}
                    return json.dumps([{"name": name, "properties": {prop: {"value": value}}}
                                       for name, value in counters.items()]).encode()

                return readback["capacity"](sub, timeout, run=az)

            return readback["admit_workers"](self.out, plan_sha, enrollment_sha, now=lambda: time_,
                                             check_capacity=quota, guard_readback=verify)

        with self.assertRaisesRegex(ValueError, "Insufficient Japan East quota"):
            admit(53, lines)
        with self.assertRaisesRegex(ValueError, "did not retain the exact approved wave"):
            admit(52, [*lines[:-1], {**lines[-1], "decision": "deadline"}])
        self.assertFalse(output.exists())
        sha = admit(52, lines)
        data = output.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
        receipt = json.loads(data)
        self.assertEqual(receipt["regionalQuota"]["requested"], needed)
        self.assertEqual(receipt["scheduledGuard"]["jobId"], job)
        self.assertEqual(receipt["expiresUtc"], (time_ + timedelta(minutes=2)).isoformat())
        self.assertFalse(receipt["deployed"])

    def exercise_apply(self, *, timeout_publish, unposted=False):
        if unposted:
            self.stage_unposted_cost()
        plan, expected, role_ids, runbook = self.deployed()
        plan_sha = hashlib.sha256((self.out / "prepared.json").read_bytes()).hexdigest()
        review, approval = self.out / "enroll-review.json", self.root / "activation.json"
        validation = self.root / "validated-enroll" / "validation.json"
        review_sha = plan["enrollReviewSha256"]
        validated = {"format": "agefreighter-postgresql-p2-enrollment-validation-v1", "passed": True,
                     "preparedSha256": plan_sha, "enrollReviewSha256": review_sha, "stage": "enroll"}

        def authorize(validation_sha):
            return write(approval, {
                "format": "agefreighter-postgresql-p2-enrollment-activation-v1", "applyEmptyEnrollment": True,
                "stateDir": str(self.out), "preparedSha256": plan_sha, "waveId": WAVE, "subscriptionId": SUB,
                "validationSha256": validation_sha, "enrollReviewSha256": review_sha,
            })

        scopes = plan["guard"]["enrolledDeletionScopes"]
        disk = plan["settings"]["preservedEvidenceDiskId"]
        deployment = f"/subscriptions/{SUB}/providers/Microsoft.Resources/deployments/p2-{WAVE}-postgresql-enroll"
        account = plan["accountId"]
        live = {account: expected[account], disk: {"id": disk, "properties": {"provisioningState": "Succeeded"}}}
        for source in self.frozen["osDisks"]:
            sid = source["snapshot"]
            live[sid] = {"id": sid, "location": "japaneast", "sku": {"name": "Standard_LRS"}, "properties": {
                "provisioningState": "Succeeded", "diskSizeGB": 128, "incremental": True,
                "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
                "creationData": {"createOption": "Copy", "sourceResourceId": source["disk"],
                                 "sourceUniqueId": source["diskUniqueId"]},
            }}
        calls = []
        latest_cost = 10

        def arm(token, method, uri, body, timeout):
            self.assertEqual(token, "mock")
            self.assertGreater(timeout, 0)
            path = uri.split("?", 1)[0]
            calls.append((method, path))
            if method == "GET":
                if path not in live:
                    return 404, b""
                raw = live[path]
                return 200, raw if isinstance(raw, bytes) else json.dumps(raw).encode()
            if method == "POST" and path.endswith("/query"):
                self.assertEqual(body["timeframe"], "Custom")
                self.assertEqual(body["timePeriod"]["from"], NOW.isoformat())
                rows = [] if latest_cost is None else [["USD", 20261201, latest_cost]]
                return 200, json.dumps(cost_response(*rows)).encode()
            if method == "PUT" and path == runbook:
                live[path] = {"id": path, "properties": {"state": "Edit"}}
                return 201, b""
            if method == "PUT" and path == runbook + "/draft/content":
                live[path] = body
                return 202, b""
            if method == "POST" and path == runbook + "/publish":
                if timeout_publish:
                    raise TimeoutError("mock lost publish response")
                live[runbook] = expected[runbook]
                live[runbook + "/content"] = live[runbook + "/draft/content"]
                return 202, b""
            for entry in plan["schedules"]:
                for id_key, body_key in (("schedule", "scheduleBody"), ("link", "linkBody")):
                    if method == "PUT" and path == entry[id_key]:
                        self.assertEqual(body, entry[body_key])
                        live[path] = expected[path]
                        return 201, b""
            self.fail(f"unexpected call: {method} {uri}")

        def az(argv, *, timeout):
            self.assertEqual(argv[:3], ["az", "deployment", "sub"])
            calls.append((argv[3], deployment))
            self.assertIn(f"p2-{WAVE}-postgresql-enroll", argv)
            self.assertEqual(Path(argv[argv.index("--template-file") + 1]).read_bytes(), (self.out / "wave.arm.json").read_bytes())
            self.assertEqual(Path(argv[argv.index("--parameters") + 1][1:]).read_bytes(), (self.out / "enroll.parameters.json").read_bytes())
            if argv[3] == "what-if":
                return json.dumps({"status": "Succeeded", "changes": [
                    {"changeType": "Create", "resourceId": rid, "after": (
                        expected[rid] if rid in scopes else
                        {"id": rid, "properties": {k: v for k, v in expected[rid]["properties"].items() if k != "scope"}}
                    )} for rid in [*scopes, *role_ids]
                ]}).encode()
            self.assertEqual(argv[3], "create")
            self.assertTrue((self.out / "enrollment-apply-intent.json").exists())
            for rid in [*role_ids, *scopes, *(scope + "/resources" for scope in scopes)]:
                live[rid] = expected[rid]
            return json.dumps({"id": deployment, "properties": {"provisioningState": "Succeeded"}}).encode()

        def apply(sha):
            return executor["apply"](
                self.out, approval, sha, validation, review, now=lambda: NOW, request=arm, run=az,
                read_token=lambda sub, seconds: ("mock", NOW + timedelta(hours=1)),
                quota=lambda sub, seconds: {"limit": {"cores": 101}},
            )

        bad = authorize(mock_validation(validation, {**validated, "preparedSha256": "0" * 64}, NOW, ("enroll",)))
        with self.assertRaisesRegex(ValueError, "Missing successor Provider"):
            apply(bad)
        self.assertEqual(calls, [])
        approved = authorize(mock_validation(validation, validated, NOW, ("enroll",)))
        if not timeout_publish:
            committed = self.out / "cost-commitments.json"
            original_commitments = committed.read_bytes()
            committed.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                apply(approved)
            self.assertEqual(calls, [])
            committed.write_bytes(original_commitments)
            old_writer = self.prior["groupsAndWritersAbsent"][0] + (
                f"/providers/Microsoft.HorizonDb/clusters/afhp2-{self.prior['waveId']}-postgresql-pg17"
            )
            live[old_writer] = {"id": old_writer}
            with self.assertRaisesRegex(ValueError, "HTTP 200"):
                apply(approved)
            del live[old_writer]
            sid = self.frozen["osDisks"][0]["snapshot"]
            snapshot = live.pop(sid)
            with self.assertRaisesRegex(ValueError, "HTTP 404"):
                apply(approved)
            for change in ({"sourceUniqueId": str(UUID(int=999))}, {"sourceResourceId": "foreign"}):
                replaced = deepcopy(snapshot)
                replaced["properties"]["creationData"].update(change)
                live[sid] = replaced
                with self.assertRaisesRegex(ValueError, "original physical OS disk"):
                    apply(approved)
            live[sid] = {**snapshot, "properties": {**snapshot["properties"], "publicNetworkAccess": "Enabled"}}
            with self.assertRaisesRegex(ValueError, "no longer private"):
                apply(approved)
            live[sid] = snapshot
            subnet = self.prior["sourceSubnetsAbsent"][0]
            live[subnet] = {"id": subnet, "properties": {"ipConfigurations": []}}
            with self.assertRaisesRegex(ValueError, "HTTP 200"):
                apply(approved)
            del live[subnet]
            self.assertFalse((self.out / "enrollment-apply-intent.json").exists())
            self.assertTrue(all(method == "GET" for method, _ in calls))
            calls.clear()
            latest_cost = 10.01
            with self.assertRaisesRegex(ValueError, "posted cost plus reviewed commitments"):
                apply(approved)
            self.assertFalse((self.out / "enrollment-apply-intent.json").exists())
            self.assertTrue(all(method == "GET" or (method == "POST" and path.endswith("/query")) for method, path in calls))
            calls.clear()
            latest_cost = None if unposted else 10
        if timeout_publish:
            with self.assertRaisesRegex(TimeoutError, "lost publish response"):
                apply(approved)
            self.assertFalse((self.out / "live-enrollment.json").exists())
        else:
            digest = apply(approved)
            receipt = (self.out / "live-enrollment.json").read_bytes()
            self.assertEqual(hashlib.sha256(receipt).hexdigest(), digest)
            self.assertEqual(len(json.loads(receipt)["schedules"]), 4)
            self.assertEqual(sum(m == "PUT" for m, _ in calls), 10)
            intent = json.loads((self.out / "enrollment-apply-intent.json").read_bytes())
            self.assertEqual(intent["predecessorSnapshotsRechecked"], self.prior["privateSnapshots"])
            self.assertEqual(intent["predecessorPhysicalSnapshotsSha256"], plan["physicalSnapshotsSha256"])
            self.assertEqual(intent["postedMtdUSD"], None if unposted else "10")
            self.assertEqual(intent["committedMtdUSD"], "890.37" if unposted else "900.37")
            self.assertEqual(intent["costEvidenceSha256"], plan["costEvidenceSha256"])
            self.assertEqual(hashlib.sha256((self.out / intent["liveCostResponse"]).read_bytes()).hexdigest(),
                             intent["liveCostResponseSha256"])
        self.assertEqual(calls.count(("POST", runbook + "/publish")), 1)
        before = list(calls)
        with self.assertRaisesRegex(ValueError, "already attempted"):
            apply(approved)
        self.assertEqual(calls, before)

    def test_apply_requires_successor_validation_and_never_replays_uncertain_publish(self):
        self.exercise_apply(timeout_publish=True)

    def test_apply_can_only_create_empty_groups_and_publish_the_exact_guard(self):
        self.exercise_apply(timeout_publish=False)

    def test_apply_captures_fresh_unknown_cost_and_rejects_new_overrun(self):
        self.exercise_apply(timeout_publish=False, unposted=True)

    def exercise_workers(self, *, reject_second_guard):
        plan, replies, _, _ = self.deployed()
        enrollment_sha = self.reconcile(replies)
        plan_sha = hashlib.sha256((self.out / "prepared.json").read_bytes()).hexdigest()
        reviews = {stage: self.root / (stage + "-review.json") for stage in ("subnets", "workers")}
        review_shas = {}
        lanes = plan["settings"]["lanes"]
        for stage, path in reviews.items():
            template = workers["STAGES"][stage][1]
            review_shas[stage] = write(path, {
                "format": "agefreighter-postgresql-p2-preview-v1", "stage": stage, "subscriptionId": SUB,
                "waveId": WAVE, "fallbackShutdownTime": self.end.strftime("%H%M"), "ignoredResourceIds": [],
                "templateSha256": plan["compiledTemplateSha256"][template],
                "parametersSha256": plan["parametersSha256"][stage + ".parameters.json"],
                "lanes": [{"major": lane["targetMajor"], "lease_id": lane["leaseId"]} for lane in lanes],
            })
        current = self.start + timedelta(minutes=4)
        validation = self.root / "validated-workers" / "validation.json"
        validation_sha = mock_validation(validation, {
            "format": "agefreighter-postgresql-p2-worker-validation-v1", "passed": True, "preparedSha256": plan_sha,
            "enrollmentSha256": enrollment_sha, "reviewsSha256": review_shas,
        }, current, ("subnets", "workers"), ("workers",))
        approval = self.root / "worker-approval.json"
        approval_sha = write(approval, {
            "format": "agefreighter-postgresql-p2-worker-activation-v1", "applyPrivateWorkers": True,
            "stateDir": str(self.out), "preparedSha256": plan_sha, "subscriptionId": SUB, "waveId": WAVE,
            "enrollmentSha256": enrollment_sha, "executorSha256": hashlib.sha256(Path(workers["__file__"]).read_bytes()).hexdigest(),
            "validationSha256": validation_sha, "reviewsSha256": review_shas,
        })
        calls = []

        def arm(token, method, uri, body, timeout):
            self.assertEqual((token, method, body), ("mock", "GET", None))
            receipt = replies.get(uri.split("?", 1)[0])
            return (200, json.dumps(receipt).encode()) if receipt is not None else (404, b"")

        def azure(argv, *, timeout):
            self.assertEqual(argv[3], "create")
            stage = "workers" if argv[2] == "sub" else "subnets"
            self.assertTrue((self.out / "worker-apply-intent.json").exists())
            self.assertIn(SUB, argv)
            parameters = Path(argv[argv.index("--parameters") + 1][1:]).read_bytes()
            self.assertEqual(parameters, (self.out / (stage + ".parameters.json")).read_bytes())
            calls.append(stage)
            rid = operator.deployment(stage)
            replies[rid] = {"id": rid, "properties": {"provisioningState": "Succeeded"}}
            if stage == "subnets":
                self.assertIn("--mode", argv)
                for major, subnet in zip((17, 18), plan["sourceSubnetIds"], strict=True):
                    policy = readback["source_network"]["policy_nsg"](operator.vnet, major)
                    replies[subnet] = {"id": subnet, "properties": {
                        "addressPrefix": workers["preview"]["SOURCES"][major][0], "defaultOutboundAccess": False,
                        "privateEndpointNetworkPolicies": "Enabled", "provisioningState": "Succeeded",
                        "networkSecurityGroup": {"id": policy},
                    }}
                    replies[policy] = {"id": policy, "location": "japaneast", "properties": {
                        "provisioningState": "Succeeded", "securityRules": [], "subnets": [{"id": subnet}],
                    }}
            else:
                self.assertTrue((self.out / "worker-submit-intent.json").exists())
                self.assertIn("--no-wait", argv)
            return json.dumps(replies[rid]).encode()

        operator = workers["Workers"](
            self.out, approval, approval_sha, now=lambda: current, request=arm, az=azure,
            read_token=lambda sub, seconds: ("mock", current + timedelta(hours=1)),
        )
        tiny = operator.vnet + "/subnets/tiny"
        replies[tiny] = {"id": tiny, "properties": {"addressPrefix": "10.86.1.0/24", "defaultOutboundAccess": False,
                         "natGateway": {"id": RETAINED + "/providers/Microsoft.Network/natGateways/afht-20261118-nat"},
                         "provisioningState": "Succeeded"}}
        gates = []

        def guard_(until):
            gates.append(until)
            if reject_second_guard and len(gates) == 2:
                raise ValueError("Scheduled retain withheld")
            return {"retained": True}

        operator.check_guard_and_quota = guard_

        def capture(path, digest, output, template, params, *, run):
            stage = path.name.split("-", 1)[0]
            self.assertEqual(digest, review_shas[stage])
            return {"stage": stage, "status": "Succeeded"}

        with patch.dict(workers["preview"], {"capture_preview": capture}):
            if reject_second_guard:
                with self.assertRaisesRegex(ValueError, "Scheduled retain withheld"):
                    operator.apply(validation, reviews)
                self.assertEqual(calls, ["subnets"])
                self.assertFalse((self.out / "worker-submit-intent.json").exists())
            else:
                operator.apply(validation, reviews)
                self.assertEqual(calls, ["subnets", "workers"])
            with self.assertRaisesRegex(ValueError, "already attempted"):
                operator.apply(validation, reviews)
        self.assertEqual(gates, [self.start + timedelta(minutes=8), self.start + timedelta(minutes=20)])
        if reject_second_guard:
            return

        moved = None
        for lane, scope in operator.lanes:
            major = lane["targetMajor"]
            n = f"afhp2-{WAVE}-postgresql-pg{major}"
            compute = scope + "/providers/Microsoft.Compute/"
            vm = compute + "virtualMachines/" + n
            os_disk, fixture, source = (compute + "disks/" + n + suffix for suffix in ("-os", "-fixture", "-source-data"))
            nic = scope + "/providers/Microsoft.Network/networkInterfaces/" + n + "-nic"
            uami = scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + n
            stop = scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + n
            disk_map = {"osDisk": {"managedDisk": {"id": os_disk}}, "dataDisks": [
                {"lun": 0, "managedDisk": {"id": fixture}, "deleteOption": "Delete"},
                {"lun": 1, "managedDisk": {"id": source}, "deleteOption": "Detach"},
            ]}
            replies[vm] = {"id": vm, "zones": ["1"], "tags": {"qualificationLease": lane["leaseId"]},
                           "identity": {"type": "UserAssigned", "userAssignedIdentities": {uami: {}}},
                           "properties": {"vmId": lane["leaseId"], "hardwareProfile": {"vmSize": "Standard_D8ds_v5"},
                           "securityProfile": {"securityType": "TrustedLaunch", "encryptionAtHost": True,
                                               "uefiSettings": {"secureBootEnabled": True, "vTpmEnabled": True}},
                           "storageProfile": disk_map, "networkProfile": {"networkInterfaces": [{"id": nic}]}}}
            replies[vm + "/instanceView"] = {"statuses": [{"code": "PowerState/running"}, {"code": "ProvisioningState/succeeded"}]}
            replies[nic] = {"id": nic, "properties": {"ipConfigurations": [{"properties": {
                "privateIPAddress": f"10.86.1.{major}", "subnet": {"id": tiny},
            }}]}}
            replies[uami] = {"id": uami, "properties": {"principalId": lane["leaseId"]}}
            replies[stop] = {"id": stop, "properties": {
                "status": "Enabled", "targetResourceId": vm, "timeZoneId": "UTC", "dailyRecurrence": {"time": self.end.strftime("%H%M")},
            }}
            replies[scope + "/resources"]["value"] = [{"id": rid} for rid in (vm, os_disk, fixture, source, nic, uami, stop)]
            for rid, size in ((os_disk, 128), (fixture, 256), (source, 1024)):
                replies[rid] = {"id": rid, "managedBy": vm, "sku": {"name": "PremiumV2_LRS" if rid == source else "Premium_LRS"},
                                "properties": {"provisioningState": "Succeeded", "diskSizeGB": size,
                                               "uniqueId": f"00000000-0000-0000-0000-0000000001{major}",
                                               "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll"}}
            moved = (disk_map["dataDisks"][1]["managedDisk"], source)
        pointer, expected = moved
        pointer["id"] = expected + "-foreign"
        with self.assertRaisesRegex(ValueError, "live worker differs"):
            operator.verify()
        self.assertFalse((self.out / "workers-live-verified.json").exists())
        pointer["id"] = expected
        digest = operator.verify()
        data = (self.out / "workers-live-verified.json").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        self.assertEqual([lane["vmIPv4"] for lane in json.loads(data)["lanes"]], ["10.86.1.17", "10.86.1.18"])
        self.assertEqual([lane["osDiskUniqueId"] for lane in json.loads(data)["lanes"]],
                         ["00000000-0000-0000-0000-000000000117", "00000000-0000-0000-0000-000000000118"])
        self.assertEqual(calls, ["subnets", "workers"])

    def test_worker_stage_rechecks_guard_after_subnets_and_never_resubmits(self):
        self.exercise_workers(reject_second_guard=True)

    def test_worker_stage_verifies_private_loader_bindings_before_handoff(self):
        self.exercise_workers(reject_second_guard=False)

    def staged_source(self):
        source_arm = {
            "variables": {"baseName": "[format('afhp2-{0}-postgresql-pg{1}', parameters('wave'), parameters('major'))]"},
            "resources": [{"type": "Microsoft.Compute/virtualMachines", "properties": {"storageProfile": {"dataDisks": [{
                "lun": 0, "name": "[format('{0}-source-data', variables('baseName'))]", "createOption": "Attach",
                "managedDisk": {"id": "[resourceId('Microsoft.Compute/disks', format('{0}-source-data', variables('baseName')))]"},
                "caching": "None", "deleteOption": "Detach",
            }]}}}],
        }
        self.proposal["artifactsSha256"]["source.arm.json"] = write(self.root / "source.arm.json", source_arm)
        plan, replies, _, _ = self.deployed()
        enrollment_sha = self.reconcile(replies)
        plan_sha = hashlib.sha256((self.out / "prepared.json").read_bytes()).hexdigest()
        deploy_time = self.start + timedelta(minutes=25)
        observe_time = self.start + timedelta(hours=1)
        lanes = {}
        for lane in plan["settings"]["lanes"]:
            major = lane["targetMajor"]
            scope, = lane["deleteTargets"]
            name = f"afhp2-{WAVE}-postgresql-pg{major}"
            lanes[major] = {"major": major, "scope": scope, "lease": lane["leaseId"], "vmIPv4": f"10.86.1.{major}",
                            "vmId": f"00000000-0000-0000-0000-0000000001{major}",
                            "resources": {"vm": scope + f"/providers/Microsoft.Compute/virtualMachines/{name}",
                                          "source": scope + f"/providers/Microsoft.Compute/disks/{name}-source-data",
                                          "fixture": scope + f"/providers/Microsoft.Compute/disks/{name}-fixture",
                                          "nic": scope + f"/providers/Microsoft.Network/networkInterfaces/{name}-nic"}}
        worker_sha = write(self.out / "workers-live-verified.json", {
            "waveId": WAVE, "enrollmentSha256": enrollment_sha, "checkedAtUtc": deploy_time.isoformat(),
            "lanes": list(lanes.values()),
        })
        key, ca = self.root / "ca.key", self.root / "ca.crt"
        subprocess.run(["openssl", "req", "-x509", "-nodes", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-subj", "/CN=P2 source test CA", "-days", "1", "-keyout", str(key), "-out", str(ca),
                        "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        fs = "00000000-0000-0000-0000-000000000004"
        ca_sha = hashlib.sha256(ca.read_bytes()).hexdigest()
        proofs = {}
        for major, lane in lanes.items():
            disk = lane["resources"]["source"]
            handoff = self.root / f"handoff-pg{major}.json"
            handoff_sha = write(handoff, {"disk": disk, "filesystemUUID": fs, "bundleSha256": "a" * 64, "executableSha256": "b" * 64})
            proofs[major] = {"disk": disk, "lease": lane["lease"], "observedAtUtc": observe_time.isoformat(),
                             "diskUniqueId": f"00000000-0000-0000-0000-0000000002{major}",
                             "handoffSha256": handoff_sha, "publicCaSha256": ca_sha}

        def prepare(disk_proof=None, now=observe_time, *, major=17):
            proof = proofs[major]
            handoff, detached, approval = (self.root / f"{name}-pg{major}.json" for name in ("handoff", "detached", "src"))
            review = {
                "format": "agefreighter-postgresql-p2-source-input-v1", "stateDir": str(self.out), "major": major,
                "waveId": WAVE, "subscriptionId": SUB, "preparedSha256": plan_sha, "workersVerifiedSha256": worker_sha,
                "enrollmentSha256": enrollment_sha, "handoffSha256": proof["handoffSha256"], "executableSha256": "b" * 64,
                "clientCaSha256": ca_sha, "ignoredResourceIds": [lanes[major]["resources"]["vm"], proof["disk"]],
                "preparerSha256": hashlib.sha256(Path(source["__file__"]).read_bytes()).hexdigest(),
                "sourceToolsSha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in source["TOOLS"]},
            }
            if disk_proof is None:
                disk_proof = proof
            approval_sha = write(approval, {**review, "detachedSha256": write(detached, disk_proof)})
            return source["prepare_source"](self.out, approval, approval_sha, handoff, detached, ca, now=lambda: now)

        return prepare, proofs[17], ca, key, fs, plan, plan_sha, enrollment_sha, worker_sha, observe_time, replies

    def test_source_prep_binds_the_detached_disk_lane_and_public_ca_to_what_if(self):
        prepare, proof, ca, key, fs, *_ = self.staged_source()
        with self.assertRaisesRegex(ValueError, "do not match the reviewed disk"):
            prepare({**proof, "disk": proof["disk"] + "-foreign"})
        with self.assertRaisesRegex(ValueError, "do not match the reviewed disk"):
            prepare({**proof, "publicCaSha256": "9" * 64})
        with self.assertRaisesRegex(ValueError, "14h submission runway"):
            prepare(proof, now=self.end - timedelta(hours=14))
        out = self.out / "source-pg17"
        self.assertFalse(out.exists())
        sha = prepare(proof)
        prepared = (out / "source-prepared.json").read_bytes()
        self.assertEqual(hashlib.sha256(prepared).hexdigest(), sha)
        self.assertFalse(json.loads(prepared)["live"])
        params = json.loads((out / "source.parameters.json").read_bytes())["parameters"]
        body = params["bootstrapCloudInit"]["value"]
        config = json.loads(body.split("\n", 1)[1])
        self.assertEqual(config["runcmd"][0][2:], ["17", "10.86.1.17", fs, "a" * 64, WAVE])
        self.assertIn(ca.read_text(), [entry["content"] for entry in config["write_files"]])
        self.assertNotIn(key.read_text(), body)
        reviewed = json.loads((out / "source-review.json").read_bytes())
        self.assertEqual(reviewed["lanes"][0]["cloud_init_sha256"], hashlib.sha256(body.encode()).hexdigest())

    def test_detach_ambiguous_submission_reconciles_exact_disk_and_preserves_fixture(self):
        _, proof, ca, _, fs, plan, plan_sha, enrollment_sha, worker_sha, now, replies = self.staged_source()
        lane = plan["settings"]["lanes"][0]
        scope, = lane["deleteTargets"]
        record = json.loads((self.out / "workers-live-verified.json").read_bytes())["lanes"][0]
        vm, disk, fixture, nic = (record["resources"][k] for k in ("vm", "source", "fixture", "nic"))
        out = self.out / "source-staging-pg17"
        out.mkdir(mode=0o700)
        handoff = out / "bundle-stage-verified.json"
        handoff_sha = write(handoff, {
            "disk": disk, "lease": lane["leaseId"], "loaderVmId": record["vmId"], "filesystemUUID": fs,
            "bundleSha256": "a" * 64, "executableSha256": "b" * 64, "observedAtUtc": now.isoformat(),
            "diskUniqueId": proof["diskUniqueId"],
        })
        path = self.root / "detach-approval.json"
        approval_sha = write(path, {
            "format": "agefreighter-postgresql-p2-detach-v1", "stateDir": str(self.out), "detachSealedSourceDisk": True,
            "major": 17, "waveId": WAVE, "subscriptionId": SUB, "preparedSha256": plan_sha,
            "enrollmentSha256": enrollment_sha, "workersVerifiedSha256": worker_sha, "handoffSha256": handoff_sha,
            "executorSha256": hashlib.sha256(Path(source_detach["__file__"]).read_bytes()).hexdigest(),
            "clientToolSha256": "c" * 64, "trustToolSha256": "d" * 64,
        })
        sent = []

        def rest(token, method, uri, body, timeout):
            self.assertEqual((token, method, body), ("mock", "GET", None))
            entry = replies.get(uri.split("?", 1)[0])
            return (200, json.dumps(entry).encode()) if entry is not None else (404, b"")

        def az(argv, *, timeout):
            self.assertEqual(argv[:4], ["az", "vm", "disk", "detach"])
            self.assertEqual(argv[argv.index("--name") + 1], disk.rsplit("/", 1)[1])
            self.assertEqual(argv[argv.index("--vm-name") + 1], vm.rsplit("/", 1)[1])
            self.assertNotIn("--force-detach", argv)
            self.assertTrue((out / "source-detach-intent.json").exists())
            sent.append(argv)
            raise subprocess.TimeoutExpired(argv, timeout)

        test = self

        class FakeMarkers:
            def __init__(self, loader, state, start, deadline, **kwargs):
                test.assertEqual((loader, state, start, deadline), (vm, out, test.start, test.end))

            def marker(self, name, script, prefix, cutoff, seconds):
                test.assertEqual((name, prefix), ("p2-postgres-source-detach-ready", "P2_POSTGRESQL_DETACH_READY"))
                test.assertIn("lsblk -nr -o MOUNTPOINT", script)
                test.assertIn(fs, script)
                subprocess.run(["bash", "-n"], input=script.encode(), check=True)
                encoded = base64.b64encode(ca.read_bytes()).decode()
                return f"{fs} {'a' * 64} {encoded}", now, {"id": vm + "/runCommands/" + name}

        stage = source_detach["Detach"](self.out, path, approval_sha, now=lambda: now, request=rest,
                                       read_token=lambda sub, timeout: ("mock", now + timedelta(hours=1)),
                                       az=az, markers=FakeMarkers)
        stage.gate = type("Retain", (), {"digest": stage.gate.digest, "__call__": lambda *args: {"retain": True}})()
        data_disks = [{"lun": 0, "deleteOption": "Delete", "managedDisk": {"id": fixture}},
                      {"lun": 1, "deleteOption": "Detach", "managedDisk": {"id": disk}}]
        replies[vm] = {"id": vm, "tags": {"qualificationLease": lane["leaseId"]}, "properties": {
            "vmId": record["vmId"], "networkProfile": {"networkInterfaces": [{"id": nic}]},
            "storageProfile": {"diskControllerType": "SCSI", "dataDisks": data_disks},
        }}
        replies[nic] = {"id": nic, "properties": {"ipConfigurations": [{"properties": {
            "privateIPAddress": record["vmIPv4"], "subnet": {"id": RETAINED + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"},
        }}]}}
        replies[disk] = {"id": disk, "zones": ["1"], "tags": {"qualificationLease": lane["leaseId"]}, "managedBy": vm,
                         "sku": {"name": "PremiumV2_LRS"}, "properties": {
                             "provisioningState": "Succeeded", "diskSizeGB": 1024, "networkAccessPolicy": "DenyAll",
                             "publicNetworkAccess": "Disabled", "diskState": "Attached", "uniqueId": proof["diskUniqueId"],
                         }}
        data_disks[1]["deleteOption"] = "Delete"
        with self.assertRaisesRegex(ValueError, "exact attached loader LUN1"):
            stage.apply()
        data_disks[1]["deleteOption"] = "Detach"
        with self.assertRaises(subprocess.TimeoutExpired):
            stage.apply()
        with self.assertRaisesRegex(ValueError, "reconcile only"):
            stage.apply()
        self.assertEqual(len(sent), 1)
        with self.assertRaisesRegex(ValueError, "Detach outcome not verified"):
            stage.reconcile(wait=False)
        data_disks.pop()
        replies[disk].pop("managedBy")
        replies[disk]["properties"]["diskState"] = "Unattached"
        replies[disk]["properties"]["uniqueId"] = "00000000-0000-0000-0000-000000000009"
        with self.assertRaisesRegex(ValueError, "different physical identity"):
            stage.reconcile(wait=False)
        replies[disk]["properties"]["uniqueId"] = proof["diskUniqueId"]
        detached_sha = stage.reconcile(wait=False)
        raw = (out / "source-disk-detached.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), detached_sha)
        self.assertEqual(json.loads(raw), {**proof, "handoffSha256": handoff_sha})
        self.assertEqual((out / "client-public-ca.crt").read_bytes(), ca.read_bytes())

    def test_loader_oracle_distinguishes_raw_deltas_from_composed_scenarios(self):
        roots = {
            "base": "561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780",
            "append": "fba47f5963ae0a3d71e443ce34a8d33e165f2e1f7a1b451c594d21b651b5f42f",
            "upsert": "994dd124bc2f8d6aa2b9da2f4fef996bffbe402b53f17520413d9a5729239c65",
        }
        combined = {"base": roots["base"],
                    "append": "aa7ed509ae66325056036d12e6930e4ac4186f1262ec4a8eee5e3de9f2589b79",
                    "upsert": "00b0d8658d276442e24e1322cd24f2843b08b657aee0b01e6891bbc2696c0595"}
        counts = loader_stage["COUNTS"]
        rows = [{"layout": "ordinary", "mode": mode, "recordCount": counts[mode],
                 "rootSha256": "e" * 64, "fixtureRootSha256": combined[mode]} for mode in counts]
        receipt = {"phase": "p2", "seed": 20260829, "shards": 64, "fixtureRoots": roots, "digests": rows}
        expected = loader_stage["source_oracles"](receipt)
        self.assertEqual(expected["upsert"], {"raw": roots["upsert"], "canonical": "e" * 64, "finalRows": 56_560_000})
        rows[1]["fixtureRootSha256"] = roots["append"]
        with self.assertRaisesRegex(ValueError, "append: fixture oracle differs"):
            loader_stage["source_oracles"](receipt)

    def exercise_loader_staging(self, *, mismatch):
        counts = loader_stage["COUNTS"]
        expected = {mode: {"canonical": "e" * 64, "raw": "d" * 64, "finalRows": counts[mode]} for mode in counts}
        now = self.start + timedelta(minutes=25)
        uuid = "00000000-0000-0000-0000-000000000003"
        request = {"candidateCommit": loader_stage["COMMIT"], "fixtureExecutableSha256": "a" * 64, "executableSha256": "b" * 64}
        request["overlaySha256"] = {
            name: loader_stage["sha"]((HERE.parent / name).read_bytes())
            for name in (*loader_stage["FIXTURE_OVERLAY"], loader_stage["FIXTURE_SCRIPT"],
                         *loader_stage["TEST_SUPPORT"], *loader_stage["TEST_OVERLAY"])
        }
        name = f"afhp2-{WAVE}-postgresql-pg17"
        vm = f"/subscriptions/{SUB}/resourceGroups/rg-agefreighter-horizon-p2-{WAVE}-postgresql-pg17/providers/Microsoft.Compute/virtualMachines/{name}"
        calls = []
        fixture = {"candidateCommit": request["candidateCommit"], "portableDeltaExecutableSha256": "a" * 64,
                   "fixtureDiskUUID": uuid, "receiptSha256": "c" * 64, "preparedAtUtc": now.isoformat(),
                   "datasets": {mode: {**o, "oracleSha256": "f" * 64, "portableSha256": "4" * 64}
                                for mode, o in expected.items()}}
        if mismatch:
            fixture["datasets"]["append"]["canonical"] = "9" * 64

        class FakeMarkers:
            def __init__(self, loader, out, start, deadline, **kwargs):
                pass

            def marker(self, name, script, prefix, cutoff, seconds, *, period, observe_only):
                mode = name.rsplit("-", 1)[1]
                calls.append((mode, observe_only))
                if mode == "bundle" and not observe_only:
                    raise ValueError("submission outcome is unknown")
                if mode == "fixtures" and observe_only:
                    raise AssertionError("a saved fixture receipt should not need ARM readback")
                if mode == "overlay" and observe_only:
                    raise AssertionError("a saved overlay receipt should not need ARM readback")
                return {"fixtures": json.dumps(fixture), "overlay": support, "bundle": f"pg17 {uuid} {'5' * 64}"}[mode], now, {
                    "id": vm + "/runCommands/" + name,
                }

        out = self.out / "source-staging-pg17"
        out.parent.mkdir(mode=0o700)
        lane = SimpleNamespace(approval=request, wave=WAVE, name=name, major=17, approval_sha="7" * 64,
                               start=self.start, deadline=self.end, cutoff=self.end - loader_stage["MINIMUM_AFTER"],
                               worker_checked=now, now=lambda: now, out=out, loader=vm, disk="approved-disk", lease="approved-lease",
                               worker={"vmId": uuid}, attached_disk=lambda: uuid, guard_check=lambda remaining: None,
                               markers=FakeMarkers, read_token=None, sleep=None, require_private_stage=lambda: None)
        scripts, support = loader_stage["payloads"](lane, HERE.parent)
        self.assertIn(request["fixtureExecutableSha256"], scripts["fixtures"])
        self.assertIn(request["executableSha256"], scripts["bundle"])
        self.assertTrue(all(len(script.encode()) <= 48_000 for script in scripts.values()))

        def run(observe_only):
            return loader_stage["run_stage"](lane, scripts, support, expected, source_apply["readback"]["save"],
                                              source_apply["at"], source_apply["preview"]["is_uuid"],
                                              observe_only=observe_only)

        if mismatch:
            with self.assertRaisesRegex(ValueError, "append: fixture parity differs"):
                run(False)
            self.assertEqual(calls, [("fixtures", False)])
            self.assertFalse((out / "bundle-stage-verified.json").exists())
            return
        with self.assertRaisesRegex(ValueError, "submission outcome is unknown"):
            run(False)
        with self.assertRaisesRegex(ValueError, "reconcile only"):
            run(False)
        result = run(True)
        self.assertEqual(calls, [("fixtures", False), ("overlay", False), ("bundle", False), ("bundle", True)])
        raw = (out / "bundle-stage-verified.json").read_bytes()
        self.assertEqual(loader_stage["sha"](raw), result)
        sealed = json.loads(raw)
        self.assertEqual((sealed["diskUniqueId"], sealed["bundleSha256"], sealed["executableSha256"]), (uuid, "5" * 64, "b" * 64))

    def test_loader_staging_reconciles_only_the_original_ambiguous_phase(self):
        self.exercise_loader_staging(mismatch=False)

    def test_loader_staging_stops_before_bundle_when_fixture_parity_differs(self):
        self.exercise_loader_staging(mismatch=True)

    def exercise_source_apply(self, *, reject_boot, scan=False):
        prep, _, _, _, _, _, plan_sha, enrollment_sha, worker_sha, now, replies = self.staged_source()
        submissions, serial, quota_calls = [], [], []
        intent = self.out / source_apply["PAIR_INTENT"]

        def rest(token, method, uri, body, timeout):
            self.assertEqual((token, method, body), ("mock", "GET", None))
            entry = replies.get(uri.split("?", 1)[0])
            return (200, json.dumps(entry).encode()) if entry is not None else (404, b"")

        def make_lane(major):
            source_sha = prep(major=major)
            out = self.out / f"source-pg{major}"
            metadata = json.loads((out / "source-prepared.json").read_bytes())
            validation = self.root / f"validated-source-pg{major}" / "validation.json"
            approval = self.root / f"source-apply-pg{major}.json"
            validation_sha = mock_validation(validation, {
                "format": "agefreighter-postgresql-p2-source-validation-v1", "passed": True,
                "sourcePreparedSha256": source_sha, "sourceReviewSha256": metadata["sourceReviewSha256"],
            }, now, ("source",), ("source",))
            approval_sha = write(approval, {
                "format": "agefreighter-postgresql-p2-source-activation-v1", "applyPrivateSource": True, "stateDir": str(self.out),
                "preparedSha256": plan_sha, "sourcePreparedSha256": source_sha, "enrollmentSha256": enrollment_sha,
                "workersVerifiedSha256": worker_sha, "major": major, "waveId": WAVE, "subscriptionId": SUB,
                "validationSha256": validation_sha,
                "executorSha256": hashlib.sha256(Path(source_apply["__file__"]).read_bytes()).hexdigest(),
                "trustToolSha256": hashlib.sha256((HERE / source_apply["TRUST"]).read_bytes()).hexdigest(),
            })

            def az(argv, *, timeout):
                self.assertEqual(argv[:4], ["az", "deployment", "group", "create"])
                self.assertIn(operator.scope.rsplit("/", 1)[1], argv)
                claim = json.loads(intent.read_bytes())
                self.assertEqual([entry["major"] for entry in claim["lanes"]], [17, 18])
                self.assertEqual(claim["regionalQuota"]["requested"], {"cores": 32, "standardEBDSv5Family": 32})
                copied = Path(argv[argv.index("--parameters") + 1][1:]).read_bytes()
                self.assertEqual(copied, (out / "source.parameters.json").read_bytes())
                submissions.append(operator.deployment)
                if reject_boot and major == 18:
                    raise subprocess.TimeoutExpired(argv, timeout)
                return b""

            operator = source_apply["Source"](
                self.out, approval, approval_sha, now=lambda: now, request=rest, az=az,
                get_boot=lambda vm, sub, timeout: serial[-1],
                read_token=lambda sub, timeout: ("mock", now + timedelta(hours=1)),
            )
            operator.gate = Mock(digest=operator.gate.digest, return_value={"retain": True})
            worker = operator.worker
            replies[operator.loader] = {"id": operator.loader, "tags": {"qualificationLease": operator.lease},
                                        "properties": {"vmId": worker["vmId"], "storageProfile": {"dataDisks": [{
                                            "lun": 0, "managedDisk": {"id": worker["resources"]["fixture"]},
                                        }]}}}
            loader_nic = worker["resources"]["nic"]
            replies[loader_nic] = {"id": loader_nic, "properties": {"ipConfigurations": [{"properties": {
                "privateIPAddress": worker["vmIPv4"], "subnet": {"id": operator.vnet + "/subnets/tiny"},
            }}]}}
            policy = readback["source_network"]["policy_nsg"](operator.vnet, operator.major)
            replies[operator.subnet] = {"id": operator.subnet, "properties": {
                "provisioningState": "Succeeded", "privateEndpointNetworkPolicies": "Enabled",
                "addressPrefix": operator.prefix, "defaultOutboundAccess": False, "networkSecurityGroup": {"id": policy},
            }}
            replies[policy] = {"id": policy, "location": "japaneast", "properties": {
                "provisioningState": "Succeeded", "securityRules": [], "subnets": [{"id": operator.subnet}],
            }}
            disk = {"id": operator.disk, "zones": ["1"], "tags": {"qualificationLease": operator.lease},
                    "sku": {"name": "PremiumV2_LRS"}, "properties": {
                        "provisioningState": "Succeeded", "diskSizeGB": 1024, "networkAccessPolicy": "DenyAll",
                        "publicNetworkAccess": "Disabled", "diskState": "Unattached", "uniqueId": metadata["diskUniqueId"],
                    }}
            replies[operator.disk] = disk
            return operator, validation, metadata, disk, policy

        operator, validation, metadata, disk, policy = make_lane(17)
        peer, peer_validation, _, peer_disk, _ = make_lane(18)
        out = operator.out

        def apply(usage, family_usage=68):
            def quota_read(argv, *, timeout):
                self.assertFalse(submissions)
                self.assertFalse(intent.exists())
                self.assertIn(f"/subscriptions/{SUB}/providers/Microsoft.Compute/locations/japaneast", argv)
                key = "usages" if "usage" in argv else "limit"
                quota_calls.append(key)
                counts = ({"cores": usage, "standardEBDSv5Family": family_usage} if key == "usages"
                          else {"cores": 101, "standardEBDSv5Family": 100})
                return json.dumps([{"name": name, "properties": {key: {"value": value}}} for name, value in counts.items()]).encode()

            def quota(sub, timeout):
                return source_apply["source_quota"](sub, timeout, run=quota_read)

            source_apply["apply_pair"]((peer, operator), (peer_validation, validation), quota=quota)

        with patch.dict(source_apply["preview"], {"capture_preview": lambda *args, **kwargs: {"stage": "source"}}):
            peer_disk.update(managedBy=peer.loader)
            peer_disk["properties"]["diskState"] = "Attached"
            with self.assertRaisesRegex(ValueError, "still attached"):
                apply(69)
            self.assertEqual(submissions, [])
            self.assertEqual(quota_calls, [])
            peer_disk.pop("managedBy")
            peer_disk["properties"]["diskState"] = "Unattached"
            for regional, family in ((70, 68), (69, 69)):
                with self.assertRaisesRegex(ValueError, "no longer cover the paired"):
                    apply(regional, family)
            self.assertFalse(intent.exists())
            self.assertEqual(submissions, [])
            quota_calls.clear()
            if reject_boot:
                with self.assertRaises(subprocess.TimeoutExpired):
                    apply(69)
            else:
                apply(69)
            with self.assertRaisesRegex(ValueError, "already attempted"):
                apply(69)
        self.assertCountEqual(submissions, [operator.deployment, peer.deployment])
        self.assertCountEqual(quota_calls, ["limit", "usages"])
        replies[operator.deployment] = {"id": operator.deployment, "properties": {"provisioningState": "Succeeded"}}
        disk["managedBy"] = operator.vm
        disk["properties"]["diskState"] = "Attached"
        vm_id = "00000000-0000-0000-0000-000000000005"
        replies[operator.vm] = {"id": operator.vm, "zones": ["1"], "tags": {"qualificationLease": operator.lease}, "location": "japaneast",
                                "properties": {"vmId": vm_id, "provisioningState": "Succeeded",
                                    "hardwareProfile": {"vmSize": "Standard_E16bds_v5"},
                                    "securityProfile": {"securityType": "TrustedLaunch", "encryptionAtHost": True,
                                                        "uefiSettings": {"vTpmEnabled": True, "secureBootEnabled": True}},
                                    "osProfile": {"allowExtensionOperations": False, "linuxConfiguration": {
                                        "provisionVMAgent": False, "disablePasswordAuthentication": True}},
                                    "diagnosticsProfile": {"bootDiagnostics": {"enabled": True}},
                                    "networkProfile": {"networkInterfaces": [{"id": operator.nic}]},
                                    "storageProfile": {"diskControllerType": "SCSI", "osDisk": {"diskSizeGB": 128,
                                        "managedDisk": {"id": operator.os_disk, "storageAccountType": "Premium_LRS"}},
                                        "imageReference": {"publisher": "Canonical", "offer": "ubuntu-24_04-lts",
                                                           "sku": "server", "exactVersion": "24.04.202610250"},
                                        "dataDisks": [{"lun": 0, "deleteOption": "Detach", "caching": "None", "managedDisk": {"id": operator.disk}}]}}}
        os_disk_id = "00000000-0000-0000-0000-000000000110"
        replies[operator.os_disk] = {"id": operator.os_disk, "location": "japaneast", "managedBy": operator.vm,
                                     "properties": {"provisioningState": "Succeeded", "diskSizeGB": 128, "uniqueId": os_disk_id}}
        ip = {"privateIPAddress": operator.ip, "subnet": {"id": operator.subnet},
              "privateIPAllocationMethod": "Static", "privateIPAddressVersion": "IPv4"}
        replies[operator.subnet]["properties"]["ipConfigurations"] = [{"id": (operator.nic + "/ipConfigurations/private").upper()}]
        replies[operator.nic] = {"id": operator.nic, "properties": {"ipConfigurations": [{"properties": ip}],
                                    "enableAcceleratedNetworking": True, "enableIPForwarding": False,
                                    "networkSecurityGroup": {"id": operator.nsg}, "virtualMachine": {"id": operator.vm}}}
        replies[operator.nsg] = {"id": operator.nsg, "properties": {"securityRules": [
            {"name": name, "properties": {"direction": direction, "access": access, "priority": priority, "protocol": protocol,
                                           "sourceAddressPrefix": src, "sourcePortRange": "*", "destinationAddressPrefix": dest,
                                           "destinationPortRange": port}}
            for name, direction, access, priority, protocol, src, dest, port in [
                ("lane-loader-postgresql-only", "Inbound", "Allow", 100, "Tcp", operator.worker["vmIPv4"] + "/32", operator.ip + "/32", "5432"),
                ("deny-other-inbound", "Inbound", "Deny", 110, "*", "*", "*", "*"),
                ("deny-internet-outbound", "Outbound", "Deny", 100, "*", "*", "Internet", "*"),
            ]
        ]}}
        replies[operator.shutdown] = {"id": operator.shutdown, "properties": {
            "status": "Enabled", "timeZoneId": "UTC", "targetResourceId": operator.vm, "taskType": "ComputeVmShutdownTask",
            "dailyRecurrence": {"time": self.end.strftime("%H%M")},
        }}
        tag = f"pg17 {metadata['bundleSha256']}"
        serial.append(f"P2_POSTGRESQL_SOURCE_READY {tag} {'c' * 64}\n")
        replies[policy]["properties"]["securityRules"].append({"name": "unreviewed"})
        with self.assertRaisesRegex(ValueError, "custom rules"):
            operator.observe(wait=False)
        replies[policy]["properties"]["securityRules"].clear()
        subnet_ips = replies[operator.subnet]["properties"]["ipConfigurations"]
        subnet_ips.append({"id": operator.nic + "/ipConfigurations/extra"})
        with self.assertRaisesRegex(ValueError, "foreign consumer"):
            operator.observe(wait=False)
        subnet_ips.pop()
        ip["publicIPAddress"] = {"id": "out-of-scope"}
        with self.assertRaisesRegex(ValueError, "Live source wiring differs"):
            operator.observe(wait=False)
        ip.pop("publicIPAddress")
        if reject_boot:
            infrastructure = out / "source-infrastructure-verified.json"
            self.assertFalse(infrastructure.exists())
            serial.append(serial[0] + f"P2_POSTGRESQL_SOURCE_FAILED {tag} line=5\n")
            with self.assertRaisesRegex(ValueError, "source first boot reported failure"):
                operator.observe(wait=False)
            self.assertFalse((out / "source-boot-ready.json").exists())
            serial.clear()
            with self.assertRaisesRegex(ValueError, "Original source boot was rejected"):
                operator.observe(wait=False)
            raw = infrastructure.read_bytes()
            record = json.loads(raw)
            self.assertEqual((record["vmId"], record["osDisk"], record["osDiskUniqueId"]), (vm_id, operator.os_disk, os_disk_id))
            self.assertFalse(record["guestBootVerified"])
            late = self.end - timedelta(minutes=5)
            operator.now = lambda: late
            operator.read_token = lambda sub, timeout: ("mock", self.end + timedelta(hours=1))
            digest, _, _ = operator.observe_infrastructure(wait=False, retirement=True)
            self.assertEqual(digest, mod["sha"](raw))
            replies[operator.vm]["properties"]["vmId"] = "00000000-0000-0000-0000-000000000099"
            with self.assertRaisesRegex(ValueError, "no longer matches the source VM"):
                operator.observe_infrastructure(wait=False, retirement=True)
            self.assertEqual(infrastructure.read_bytes(), raw)
            return
        digest = operator.observe(wait=False)
        data = (out / "source-boot-ready.json").read_bytes()
        record = json.loads(data)
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        self.assertEqual(record["certificateSha256"], "c" * 64)
        self.assertFalse(record["sourceParityVerified"])
        self.assertEqual(record["infrastructureSha256"], mod["sha"]((out / "source-infrastructure-verified.json").read_bytes()))
        if scan:
            self.exercise_source_parity(operator, digest, now)

    def exercise_source_parity(self, operator, boot_sha, now):
        digest = source_apply["sha"]
        counts = source_parity["DATASETS"]
        rows, ranges = counts["base"]
        raw_roots = dict.fromkeys(counts, "d" * 64)
        independent = {"fixtureRoots": raw_roots, "digests": [{
            "mode": "base", "layout": "ordinary", "rootSha256": "e" * 64,
            "fixtureRootSha256": raw_roots["base"], "recordCount": rows, "leaves": ranges,
        }]}
        standalone = {
            mode: {"rootSha256": "f" * 64, "fixtureRootSha256": raw_roots[mode],
                   "recordCount": counts[mode][0], "leaves": [{}] * counts[mode][1]}
            for mode in ("append", "upsert")
        }
        expected = source_parity["oracles"](independent, standalone)
        admission = {"postgresqlMajor": 17, "waveId": WAVE, "deadlineUtc": self.end.isoformat(),
                     "guardConfigSha256": operator.gate.digest, "bundleSha256": "a" * 64}
        admission_bytes = (json.dumps(admission, separators=(",", ":")) + "\n").encode()
        trust = "/etc/agefreighter-p2-postgresql-client"
        dsn = (f"postgresql://p2_reader@10.86.2.4:5432/source?sslmode=verify-full&sslrootcert={trust}/source.crt"
               f"&sslcert={trust}/client.crt&sslkey=/run/agefreighter-p2-postgresql-client/client.key&connect_timeout=10")
        proof = {"bundleSha256": "a" * 64, "certificateSha256": "c" * 64,
                 "admissionSha256": digest(admission_bytes), "readerDsnSha256": digest(dsn.encode()),
                 "receiptSha256": "1" * 64, "datasets": {
                     mode: {**v, "comparisonSha256": "2" * 64} for mode, v in expected.items()
                 }}
        expected_loader = operator.loader
        test = self

        class FakeMarkers:
            def __init__(self, loader, out, start, deadline, *, now):
                test.assertEqual((loader, out, start, deadline), (expected_loader, operator.out, test.start, test.end))

            def marker(self, name, script, prefix, cutoff, seconds, period):
                test.assertEqual((name, prefix), ("p2-postgres-source-parity", "P2_POSTGRESQL_SOURCE_VERIFIED"))
                test.assertEqual(cutoff, test.end - timedelta(hours=12, minutes=56))
                test.assertLess(seconds, (cutoff - now).total_seconds())
                test.assertIn(admission_bytes.decode().strip(), script)
                test.assertIn("-test.run='^TestHorizonDBP2PostgreSQLSource$'", script)
                subprocess.run(["bash", "-n"], input=script.encode(), check=True)
                return json.dumps(proof), now, {"id": expected_loader + "/runCommands/" + name}

        def verify():
            return source_parity["collect"](operator, boot_sha, "3" * 64, expected, markers_factory=FakeMarkers,
                                            save=source_apply["readback"]["save"], pinned=source_apply["pinned"],
                                            sha=digest, at=source_apply["at"])

        operator.now = lambda: self.end - timedelta(hours=13)
        with self.assertRaisesRegex(ValueError, "Insufficient time for COPY parity"):
            verify()
        operator.now = lambda: now
        wrong = {**proof["datasets"]["upsert"], "actualRootSha256": "9" * 64}
        with patch.dict(proof["datasets"], {"upsert": wrong}):
            with self.assertRaisesRegex(ValueError, "upsert: live COPY differs"):
                verify()
        out = operator.out / "source-parity-verified.json"
        self.assertFalse(out.exists())
        result = verify()
        evidence = out.read_bytes()
        self.assertEqual(digest(evidence), result)
        evidence = json.loads(evidence)
        self.assertTrue(evidence["sourceParityVerified"])
        self.assertEqual(sum(v["leaves"] for v in evidence["datasets"].values()), 597)
        self.assertEqual(evidence["sourceBootSha256"], boot_sha)

    def test_source_apply_requires_live_detachment_and_boot_does_not_grant_parity(self):
        self.exercise_source_apply(reject_boot=False)

    def test_source_boot_log_preserves_ascii_markers_after_invalid_utf8(self):
        marker = "P2_POSTGRESQL_SOURCE_READY pg18 " + "a" * 64 + " " + "b" * 64
        serial = b"startup\xe2:\r\n" + marker.encode() + b"\r\n"
        shell = Mock(return_value=SimpleNamespace(
            returncode=0, stdout=repr(serial).encode("ascii") + b"\n", stderr=b"",
        ))
        log = source_apply["boot_log"]("/exact-vm", SUB, 14, run=shell)
        self.assertEqual(log.splitlines(), ["startup\ufffd:", marker])
        self.assertEqual(shell.call_args.args[0][-2:], ["-o", "tsv"])
        self.assertEqual(shell.call_args.kwargs["timeout"], 14)

        shell.return_value.stdout = b"b'not a complete literal\n"
        with self.assertRaisesRegex(ValueError, "Malformed source boot log"):
            source_apply["boot_log"]("/exact-vm", SUB, 14, run=shell)

    def test_source_boot_failure_is_durable_even_after_serial_log_rolls_over(self):
        self.exercise_source_apply(reject_boot=True)

    def test_source_parity_requires_scan_runway_and_independent_copy_oracles(self):
        self.exercise_source_apply(reject_boot=False, scan=True)

    def test_writer_review_requires_both_original_source_proofs_and_no_foreign_resources(self):
        types = ("clusters", "parameterGroups", "clusters/pools", "clusters/pools/firewallRules", "clusters/authentications")
        lane_arm = {"variables": {
            "deployWorker": "[equals(parameters('stage'), 'workers')]",
            "deployWriter": "[equals(parameters('stage'), 'writers')]",
            "deployPool": "[or(variables('deployWriter'), equals(parameters('stage'), 'writerPools'))]",
        }, "resources": [
            {"type": "Microsoft.HorizonDb/" + name, "condition": "[variables('deployWriter')]"}
            for name in (*types, "clusters/authentications")
        ] + [{"type": "Microsoft.Authorization/roleAssignments", "condition": "[variables('deployWriter')]"},
             {"type": "Microsoft.Compute/virtualMachines", "condition": "[variables('deployWorker')]"}]}
        template = {"resources": [
            {"type": "Microsoft.Resources/resourceGroups", "condition": "[equals(parameters('stage'), 'enroll')]"},
            {"type": "Microsoft.Resources/deployments", "properties": {"mode": "Incremental", "template": lane_arm}},
        ]}
        poisoned = deepcopy(template)
        poisoned["resources"][1]["properties"]["template"]["resources"][-1]["condition"] = "[variables('deployWriter')]"
        with self.assertRaisesRegex(ValueError, "Unexpected effective resource"):
            writer_inputs["scan_template"](poisoned)
        self.proposal["artifactsSha256"]["wave.arm.json"] = write(self.root / "wave.arm.json", template)
        plan, replies, _, _ = self.deployed()
        guard_sha = plan["guard"]["guardConfigSha256"]
        enrollment_sha = self.reconcile(replies)
        plan_sha = writer_inputs["sha"]((self.out / "prepared.json").read_bytes())
        boot_at = self.start + timedelta(minutes=80)
        read_at = self.start + timedelta(minutes=125)
        val = {"fixtureRoots": dict.fromkeys(source_parity["DATASETS"], "d" * 64), "digests": [{
            "mode": "base", "layout": "ordinary", "rootSha256": "e" * 64,
            "fixtureRootSha256": "d" * 64, "recordCount": 56_000_000, "leaves": 561,
        }]}
        delta = {mode: {"rootSha256": "f" * 64, "fixtureRootSha256": "d" * 64,
                        "recordCount": 560_000, "leaves": [{}] * 18} for mode in ("append", "upsert")}
        oracle, standalone, req = (self.root / (name + ".json") for name in ("fixture", "standalone", "writer-review"))
        want = source_parity["oracles"](val, delta)
        approval = {"format": "agefreighter-postgresql-p2-writer-input-v1", "stateDir": str(self.out),
                    "waveId": WAVE, "subscriptionId": SUB, "preparedSha256": plan_sha, "enrollmentSha256": enrollment_sha,
                    "executableSha256": "5" * 64, "fixtureOracleSha256": write(oracle, val),
                    "standaloneOracleSha256": write(standalone, delta), "lanes": {},
                    "preparerSha256": writer_inputs["sha"](Path(writer_inputs["__file__"]).read_bytes()),
                    "parityToolSha256": writer_inputs["sha"](Path(source_parity["__file__"]).read_bytes())}
        workers = []
        for lane in plan["settings"]["lanes"]:
            major = lane["targetMajor"]
            lease = lane["leaseId"]
            scope, = lane["deleteTargets"]
            name = f"afhp2-{WAVE}-postgresql-pg{major}"
            compute = scope + "/providers/Microsoft.Compute/"
            vm = compute + "virtualMachines/" + name
            loader_id = f"00000000-0000-0000-0000-0000000001{major}"
            source_id = f"00000000-0000-0000-0000-0000000002{major}"
            source_vm = vm + "-source"
            ip = writer_inputs["preview"]["SOURCES"][major][1]
            resources = {"vm": vm, "os": compute + "disks/" + name + "-os",
                         "fixture": compute + "disks/" + name + "-fixture", "source": compute + "disks/" + name + "-source-data",
                         "nic": scope + "/providers/Microsoft.Network/networkInterfaces/" + name + "-nic",
                         "shutdown": scope + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + name,
                         "uami": scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + name}
            workers.append({"major": major, "scope": scope, "lease": lease, "vmId": loader_id, "resources": resources,
                            "vmIPv4": f"10.86.1.{major}",
                            "loaderPrincipal": f"00000000-0000-0000-0000-0000000003{major}"})
            folder = self.out / f"source-pg{major}"
            folder.mkdir(mode=0o700)
            handoff = write(folder / "source-prepared.json", {"live": False, "waveId": WAVE, "major": major, "loader": vm,
                            "disk": resources["source"], "sourceIp": ip, "bundleSha256": "7" * 64, "executableSha256": "5" * 64,
                            "diskUniqueId": f"00000000-0000-0000-0000-0000000004{major}"})
            anchor = {"leaseId": lease, "sourceVm": source_vm, "vmId": source_id, "bundleSha256": "7" * 64, "certificateSha256": "8" * 64}
            boot = write(folder / "source-boot-ready.json", {**anchor, "sourceParityVerified": False, "observedAtUtc": boot_at.isoformat()})
            admitted = source_parity["admission_text"](major, WAVE, self.end, guard_sha, "7" * 64)
            parity_path = folder / "source-parity-verified.json"
            proof = {**anchor, "observedAtUtc": read_at.isoformat(), "sourceParityVerified": True, "sourceBootSha256": boot,
                     "loader": vm, "loaderVmId": loader_id, "commandId": vm + "/runCommands/p2-postgres-source-parity",
                     "admissionSha256": writer_inputs["sha"]((admitted + "\n").encode()),
                     "readerDsnSha256": writer_inputs["sha"](source_parity["reader_dsn"](ip).encode()), "receiptSha256": "1" * 64,
                     "datasets": {mode: {**v, "comparisonSha256": "0" * 64} for mode, v in want.items()}}
            approval["lanes"][str(major)] = {"sourcePreparedSha256": handoff, "sourceBootSha256": boot,
                                            "sourceParitySha256": write(parity_path, proof)}
        approval["workersVerifiedSha256"] = write(self.out / "workers-live-verified.json", {
            "waveId": WAVE, "enrollmentSha256": enrollment_sha, "lanes": workers, "checkedAtUtc": self.start.isoformat(),
        })

        def verify():
            return writer_inputs["prepare_writers"](self.out, req, write(req, approval), oracle, standalone, now=lambda: read_at)

        proof["datasets"]["append"]["leaves"] -= 1
        approval["lanes"]["18"]["sourceParitySha256"] = write(parity_path, proof)
        with self.assertRaisesRegex(ValueError, "append: live COPY differs"):
            verify()
        self.assertFalse((self.out / "writers").exists())
        proof["datasets"]["append"]["leaves"] += 1
        approval["lanes"]["18"]["sourceParitySha256"] = write(parity_path, proof)
        digest = verify()
        out = self.out / "writers"
        raw = (out / "writers-prepared.json").read_bytes()
        self.assertEqual(writer_inputs["sha"](raw), digest)
        saved = json.loads(raw)
        self.assertFalse(saved["live"])
        self.assertEqual(saved["lanes"][1]["sourceBeforeSha256"], proof["receiptSha256"])
        reviewed = json.loads((out / "writer-review.json").read_bytes())
        self.assertEqual([x["major"] for x in reviewed["lanes"]], [17, 18])
        self.assertEqual(len(reviewed["ignoredResourceIds"]), 36)
        self.exercise_writer_creation(saved, digest, replies, read_at)

    def exercise_writer_creation(self, saved, prepared_sha, replies, now):
        approval_path = self.root / "writer-activation.json"
        validation = self.root / "validated-writers" / "validation.json"
        validation_sha = mock_validation(validation, {
            "format": "agefreighter-postgresql-p2-writer-validation-v1", "passed": True, "writersPreparedSha256": prepared_sha,
            "writerReviewSha256": saved["writerReviewSha256"], "activeWriterScanSha256": saved["activeWriterScanSha256"],
        }, now, ("writers",), ("writers",))
        approval_sha = write(approval_path, {
            "format": "agefreighter-postgresql-p2-writer-activation-v1", "stateDir": str(self.out), "applyPairedWriters": True,
            "waveId": WAVE, "subscriptionId": SUB, "preparedSha256": saved["preparedSha256"], "enrollmentSha256": saved["enrollmentSha256"],
            "writersPreparedSha256": prepared_sha, "validationSha256": validation_sha,
            "executorSha256": writer_apply["sha"](Path(writer_apply["__file__"]).read_bytes()),
        })
        sent = []

        def rest(token, method, uri, body, timeout):
            self.assertEqual((token, method, body), ("mock", "GET", None))
            entry = replies.get(uri.split("?", 1)[0])
            return (200, json.dumps(entry).encode()) if entry is not None else (404, b"")

        def run(argv, *, timeout):
            self.assertEqual(argv[:4], ["az", "deployment", "sub", "create"])
            self.assertTrue((writer.out / "writer-apply-intent.json").exists())
            self.assertEqual(Path(argv[argv.index("--parameters") + 1][1:]).read_bytes(), writer.params)
            self.assertIn("--no-wait", argv)
            sent.append(argv)
            raise subprocess.TimeoutExpired(argv[:4], timeout)

        writer = writer_apply["Writers"](self.out, approval_path, approval_sha, now=lambda: now, request=rest,
                                         read_token=lambda sub, timeout: ("mock", now + timedelta(hours=1)), az=run)
        writer.gate = type("Retain", (), {"digest": writer.gate.digest, "__call__": lambda *args: {"retain": True}})()

        def put(rid, **props):
            replies[rid] = {"id": rid, "properties": props}

        def listing(rid, *ids):
            replies[rid] = {"value": [{"id": name, **details} for name, details in ids]}

        public = RETAINED + "/providers/Microsoft.Network/publicIPAddresses/retained"
        put(writer.tiny, defaultOutboundAccess=False, natGateway={"id": writer.nat})
        put(writer.nat, publicIpAddresses=[{"id": public}])
        put(public, publicIPAllocationMethod="Static", ipAddress=writer_apply["preview"]["NAT_IP"])
        provider = writer.subscription + "/providers/Microsoft.HorizonDb"
        replies[provider] = {"id": provider, "registrationState": "Registered",
                             "resourceTypes": [{"resourceType": "clusters", "locations": ["Japan East"]}]}
        for lane in writer.bindings:
            ids = lane.worker["resources"]
            principal = lane.worker["loaderPrincipal"]
            client = f"00000000-0000-0000-0000-0000000005{lane.major}"
            tenant = "00000000-0000-0000-0000-000000000006"
            put(ids["uami"], principalId=principal, clientId=client, tenantId=tenant)
            put(lane.loader, vmId=lane.loaderVmId, provisioningState="Succeeded",
                storageProfile={"dataDisks": [{"lun": 0, "managedDisk": {"id": ids["fixture"]}}]},
                networkProfile={"networkInterfaces": [{"id": ids["nic"]}]})
            replies[lane.loader].update(tags={"qualificationLease": lane.lease}, identity={
                "type": "UserAssigned", "userAssignedIdentities": {ids["uami"]: {"principalId": principal, "clientId": client}},
            })
            put(lane.sourceVm, vmId=lane.sourceVmId, provisioningState="Succeeded",
                storageProfile={"dataDisks": [{"lun": 0, "managedDisk": {"id": ids["source"]}}]})
            replies[lane.sourceVm]["tags"] = {"qualificationLease": lane.lease}
            put(ids["nic"], virtualMachine={"id": lane.loader}, ipConfigurations=[{"properties": {
                "privateIPAddress": lane.worker["vmIPv4"], "subnet": {"id": writer.tiny},
            }}])
            put(ids["source"], uniqueId=lane.disk_id, diskState="Attached", publicNetworkAccess="Disabled", networkAccessPolicy="DenyAll")
            replies[ids["source"]]["managedBy"] = lane.sourceVm
            put(lane.default, postgreSqlVersion=str(lane.major))
        with patch.dict(writer_apply["preview"], {"capture_preview": lambda *args, **kwargs: {"stage": "writers"}}):
            eligible = writer.gate
            writer.gate = Mock(digest=eligible.digest, side_effect=ValueError("Scheduled guard rejected the wave"))
            with self.assertRaisesRegex(ValueError, "guard rejected"):
                writer.apply(validation)
            self.assertFalse((writer.out / "writer-apply-intent.json").exists())
            writer.gate = eligible
            source = replies[writer.bindings[0].worker["resources"]["source"]]["properties"]
            source["uniqueId"] = "00000000-0000-0000-0000-000000000099"
            with self.assertRaisesRegex(ValueError, "original source disk, loader, or identity changed"):
                writer.apply(validation)
            self.assertEqual(sent, [])
            source["uniqueId"] = writer.bindings[0].disk_id
            with self.assertRaises(subprocess.TimeoutExpired):
                writer.apply(validation)
            with self.assertRaisesRegex(ValueError, "observe only"):
                writer.apply(validation)
        self.assertEqual(len(sent), 1)
        put(writer.deployment, provisioningState="Succeeded")
        for lane in writer.bindings:
            put(lane.cluster, state="Ready", postgreSqlVersion=str(lane.major), network={"publicAccess": "Enabled"},
                backup={"geoRedundancy": "Disabled", "retentionDays": 7})
            put(lane.age, provisioningState="Succeeded", postgreSqlVersion=str(lane.major),
                parameters=[{"name": name, "value": "age"} for name in writer_apply["AGE"]])
            for rid in (lane.cluster, lane.age):
                replies[rid].update(location="japaneast", tags={"qualificationLease": lane.lease})
            listing(lane.cluster + "/pools", (lane.pool, {}))
            put(lane.pool, state="Ready", nodeCount=1, computeModel=writer_apply["MODEL"],
                highAvailability={"mode": "Disabled"}, parameterGroup={"parameterGroupResourceId": lane.default})
            rule = lane.pool + "/firewallRules/approved-runner-nat-only"
            listing(lane.pool + "/firewallRules", (rule, {"properties": {"startIpAddress": "52.253.108.80", "endIpAddress": "52.253.108.80"}}))
            put(lane.cluster + "/authentications/microsoftEntra", state="Enabled", provisioningState="Succeeded")
            put(lane.cluster + "/authentications/passwordMethod", state="Disabled")
            listing(lane.cluster + "/microsoftEntraAdministrators")
            put(lane.role, principalId=lane.worker["loaderPrincipal"], scope=lane.cluster, roleDefinitionId=lane.metrics_role)
            listing(lane.cluster + "/endpoints", (lane.cluster + "/endpoints/rw", {"properties": {
                "scope": "Cluster", "role": "ReadWrite", "fullyQualifiedDomainName": lane.name + ".rw.scope.japaneast.horizondb.azure.com",
            }}))
        firewall = replies[writer.bindings[0].pool + "/firewallRules"]["value"][0]["properties"]
        firewall["endIpAddress"] = "52.253.108.81"
        with self.assertRaisesRegex(ValueError, "sole approved NAT"):
            writer.observe(wait=False)
        path = writer.out / "writers-arm-verified.json"
        self.assertFalse(path.exists())
        firewall["endIpAddress"] = "52.253.108.80"
        pool_listing = replies[writer.bindings[1].cluster + "/pools"]["value"]
        pool_listing.append({"id": writer.bindings[1].cluster + "/pools/reader"})
        with self.assertRaisesRegex(ValueError, "just one pool"):
            writer.observe(wait=False)
        pool_listing.pop()
        digest = writer.observe(wait=False)
        raw = path.read_bytes()
        self.assertEqual(writer_apply["sha"](raw), digest)
        self.assertFalse(json.loads(raw)["sqlReady"])
        self.exercise_writer_configuration(writer, digest, replies)

    def exercise_writer_configuration(self, writer, arm_sha, replies):
        Configure = writer_setup["Configure"]
        lane17, lane18 = writer.bindings
        setup = {
            "major": 17, "waveId": WAVE, "subscriptionId": SUB,
            "writerActivationSha256": writer.approval_sha, "writersArmSha256": arm_sha,
        }
        receipts = writer_apply["readback"]
        pg17 = Configure(writer, setup, "a" * 64, receipts)
        pg18 = Configure(writer, {**setup, "major": 18}, "b" * 64, receipts)
        get = writer.request
        mutations = []
        fail_at = "PATCH"

        def rest(token, method, uri, body, timeout):
            if method == "GET":
                return get(token, method, uri, body, timeout)
            step, lane = (pg17, lane17) if uri.startswith(lane17.cluster + "/") else (pg18, lane18)
            stage, rid = ("age", lane.pool) if method == "PATCH" else ("admin", step.admin)
            self.assertEqual(uri.split("?", 1)[0], rid)
            claim = json.loads((writer.out / step.file(stage + "-intent")).read_bytes())
            self.assertEqual(claim["body"], body)
            mutations.append((step.major, method))
            if method == "PATCH":
                replies[lane.pool]["properties"].update(body["properties"])
            else:
                replies[step.admins]["value"] = [{
                    "id": step.admin,
                    "properties": {**body["properties"], "objectId": step.original["identityPrincipalId"], "provisioningState": "Succeeded"},
                }]
            if method == fail_at:
                raise TimeoutError("response lost")
            return 202, b""

        writer.request = rest
        self.assertEqual(mutations, [])
        with self.assertRaisesRegex(RuntimeError, "age outcome unknown"):
            pg17.apply()
        with self.assertRaisesRegex(ValueError, "admin was not submitted"):
            pg17.observe(wait=False)
        with self.assertRaisesRegex(ValueError, "observe only"):
            pg17.apply()
        self.assertEqual(mutations, [(17, "PATCH")])
        fail_at = "PUT"
        with self.assertRaisesRegex(RuntimeError, "admin outcome unknown"):
            pg18.apply()
        with self.assertRaisesRegex(ValueError, "observe only"):
            pg18.apply()
        administrator = replies[pg18.admins]["value"][0]["properties"]
        administrator["objectId"] = "00000000-0000-0000-0000-000000000099"
        with self.assertRaisesRegex(ValueError, "sole original loader"):
            pg18.observe(wait=False)
        self.assertFalse((writer.out / pg18.file("controlplane-ready")).exists())
        administrator["objectId"] = pg18.original["identityPrincipalId"]
        digest = pg18.observe(wait=False)
        raw = (writer.out / pg18.file("controlplane-ready")).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertFalse(json.loads(raw)["sqlReady"])
        self.assertEqual(mutations, [(17, "PATCH"), (18, "PATCH"), (18, "PUT")])
        self.exercise_writer_sql(pg18, digest)

    def exercise_writer_sql(self, step, controlplane_sha):
        writer, lane = step.writers, step.binding
        folder = writer.out.parent / "source-staging-pg18"
        folder.mkdir(mode=0o700)
        staged = writer.start + timedelta(minutes=10)
        fixture_sha = write(folder / "fixtures-stage-receipt.json", {
            "commandId": lane.loader + "/runCommands/p2-postgres-source-fixtures",
            "observedAtUtc": staged.isoformat(),
            "value": json.dumps({"candidateCommit": loader_stage["COMMIT"], "receiptSha256": "1" * 64,
                                 "portableDeltaExecutableSha256": "2" * 64}),
        })
        stage_sha = write(folder / "bundle-stage-verified.json", {
            "diskUniqueId": lane.disk_id, "lease": lane.lease, "loaderVmId": lane.loaderVmId,
            "bundleSha256": lane.bundle, "executableSha256": writer.inputs["executableSha256"],
            "stageReceiptsSha256": {"fixtures": fixture_sha}, "observedAtUtc": staged.isoformat(),
        })
        probe_file = HERE.parent / "cmd/horizon-writer-probe/main.go"
        probe = probe_file.read_bytes()
        allow = {"waveId": WAVE, "major": 18, "subscriptionId": SUB, "writerControlplaneSha256": controlplane_sha,
                 "bundleStageSha256": stage_sha, "probeSourceSha256": hashlib.sha256(probe).hexdigest()}
        sent = []
        suffix = " (Azure HorizonDB (6fe523d18ab)(release))"
        proof = {"host": step.original["writerHost"], "age": "1.8.0", "version": "17.11" + suffix,
                 "tokenExpiresAtUtc": (writer.deadline + timedelta(minutes=5)).isoformat(),
                 "tlsVersion": 772, "writerTlsVerified": True,
                 **{k: step.original[k] for k in ("identityClientId", "identityPrincipalId", "tenantId")}}

        def marker(name, script, prefix, cutoff, seconds, *, period, observe_only):
            self.assertEqual((name, prefix), ("p2-postgres-writer-sql", "P2_POSTGRESQL_WRITER_SQL"))
            self.assertIn(b"GOAMD64=v1", script.encode())
            self.assertIn(base64.b64encode(probe).decode(), script)
            self.assertLessEqual(len(script.encode()), 48_000)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            self.assertEqual(cutoff, writer.deadline - timedelta(hours=12, minutes=17))
            self.assertEqual(seconds, 75)
            sent.append(observe_only)
            return json.dumps(proof), writer.now(), {"id": lane.loader + "/runCommands/" + name}

        transport = Mock(return_value=SimpleNamespace(marker=marker))
        with self.assertRaisesRegex(ValueError, "SQL proof did not verify"):
            writer_sql["verify"](step, allow, "4" * 64, probe, transport, observe=False)
        out = writer.out / step.file("sql-ready")
        self.assertFalse(out.exists())
        writer_sql["validate"](step, step.original, {**proof, "version": "18.6"})
        with self.assertRaisesRegex(ValueError, "SQL proof did not verify"):
            writer_sql["validate"](step, step.original, {**proof, "version": "18.6" + suffix + " unreviewed"})
        proof["version"] = "18.6" + suffix
        with self.assertRaisesRegex(ValueError, "SQL proof did not verify"):
            proof["tokenExpiresAtUtc"] = writer.deadline.isoformat()
            writer_sql["verify"](step, allow, "4" * 64, probe, transport, observe=True)
        proof["tokenExpiresAtUtc"] = (writer.deadline + timedelta(minutes=5)).isoformat()
        digest = writer_sql["verify"](step, allow, "4" * 64, probe, transport, observe=True)
        raw = out.read_bytes()
        receipt = json.loads(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertTrue(receipt["sqlReady"])
        self.assertEqual(receipt["version"], "18.6" + suffix)
        self.assertEqual(receipt["fixtureReceiptSha256"], "1" * 64)
        self.assertEqual(sent, [False, True, True])
        self.exercise_clean_start(step, digest)

    def exercise_clean_start(self, step, sql_sha):
        w, lane = step.writers, step.binding
        allow = {"major": 18, "waveId": WAVE, "subscriptionId": SUB, "writerSqlSha256": sql_sha}
        artifacts = {name: (HERE / name).read_bytes() for name in clean_start["ARTIFACTS"]}
        admission = w.out / "clean-admission-pg18.json"
        receipt = w.out / "clean-started-pg18.json"
        sent = []

        def marker(name, script, prefix, cutoff, seconds, *, period, observe_only):
            self.assertEqual((name, prefix), ("p2-postgres-clean-start", "P2_POSTGRESQL_CLEAN_STARTED"))
            self.assertEqual(cutoff, w.deadline - timedelta(hours=12, minutes=16))
            self.assertLessEqual(len(script.encode()), 48_000)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            raw = admission.read_bytes()
            self.assertIn(base64.b64encode(raw).decode(), script)
            emitted = json.loads(raw)
            self.assertEqual(emitted["sourceBeforeSha256"], lane.sourceBeforeSha256)
            self.assertEqual(emitted["executableSha256"], w.inputs["executableSha256"])
            self.assertEqual(emitted["guardConfigSha256"], w.gate.digest)
            for name_, content in artifacts.items():
                packed = base64.b64encode(gzip.compress(content, mtime=0)).decode()
                self.assertIn(packed + " | base64 -d | gzip -d", script, name_)
            sent.append(observe_only)
            if not observe_only:
                raise TimeoutError("original submission response lost")
            return "active", w.now(), {"id": lane.loader + "/runCommands/" + name}

        transport = Mock(return_value=SimpleNamespace(marker=marker))
        with self.assertRaises(FileNotFoundError):
            clean_start["launch"](step, writer_sql, allow, "4" * 64, artifacts, transport, observe=True)
        with self.assertRaises(TimeoutError):
            clean_start["launch"](step, writer_sql, allow, "4" * 64, artifacts, transport, observe=False)
        with self.assertRaisesRegex(ValueError, "admission already exists"):
            clean_start["launch"](step, writer_sql, allow, "4" * 64, artifacts, transport, observe=False)
        self.assertFalse(receipt.exists())
        digest = clean_start["launch"](step, writer_sql, allow, "4" * 64, artifacts, transport, observe=True)
        raw = receipt.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertEqual(json.loads(raw)["admissionSha256"], hashlib.sha256(admission.read_bytes()).hexdigest())
        self.assertFalse(json.loads(raw)["migrationVerified"])
        self.assertEqual(sent, [False, True])

    def exercise_retirement(self, *, loaders_only):
        plan, replies, _, _ = self.deployed()
        enrollment_sha = self.reconcile(replies)
        stamp = self.start + timedelta(hours=4)
        plan_sha = retire["sha"]((self.out / "prepared.json").read_bytes())
        workers = []
        infrastructure = {}
        pair = {"format": "agefreighter-postgresql-p2-source-pair-intent-v1",
                "atUtc": (self.start + timedelta(hours=1)).isoformat(), "preparedSha256": plan_sha,
                "enrollmentSha256": enrollment_sha, "lanes": [
                    {"major": lane["targetMajor"], "deploymentId": (
                        f"{scope}/providers/Microsoft.Resources/deployments/p2-{WAVE}-postgresql-source-pg{lane['targetMajor']}"
                    )} for lane in plan["settings"]["lanes"] for scope in lane["deleteTargets"]
                ]}
        pair_intent = self.out / retire["SOURCE_PAIR_INTENT"]
        pair_sha = None if loaders_only else write(pair_intent, pair)
        for lane in plan["settings"]["lanes"]:
            major = lane["targetMajor"]
            scope, = lane["deleteTargets"]
            name = f"afhp2-{WAVE}-postgresql-pg{major}"
            compute = scope + "/providers/Microsoft.Compute"
            loader = compute + "/virtualMachines/" + name
            sources = self.out / f"source-pg{major}"
            sources.mkdir()
            lease = lane["leaseId"]
            for idx, vm_name in enumerate((name,) if loaders_only else (name, name + "-source")):
                vm = compute + "/virtualMachines/" + vm_name
                disk = compute + "/disks/" + vm_name + "-os"
                vm_id = f"00000000-0000-0000-0000-000000000{major}{idx}"
                replies[vm] = {"id": vm, "location": "japaneast", "tags": {"qualificationLease": lease},
                               "properties": {"vmId": vm_id, "storageProfile": {"osDisk": {"managedDisk": {"id": disk}}}}}
                disk_id = f"00000000-0000-0000-0000-000000001{major}{idx}"
                replies[disk] = {"id": disk, "location": "japaneast", "managedBy": vm,
                                 "properties": {"provisioningState": "Succeeded", "diskSizeGB": 128, "uniqueId": disk_id}}
                if vm == loader:
                    workers.append({"major": major, "scope": scope, "lease": lease, "vmId": vm_id,
                                    "osDiskUniqueId": disk_id, "resources": {"vm": vm, "os": disk}})
                    replies[scope + "/resources"]["value"] = [{"id": vm, "type": "Microsoft.Compute/virtualMachines"}]
                else:
                    infrastructure[str(major)] = write(sources / "source-infrastructure-verified.json", {
                        "format": "agefreighter-postgresql-p2-source-infrastructure-v1", "major": major, "waveId": WAVE,
                        "sourceVm": vm, "vmId": vm_id, "leaseId": lease, "guestBootVerified": False,
                        "osDisk": disk, "osDiskUniqueId": disk_id,
                        "deploymentId": pair["lanes"][major - 17]["deploymentId"], "pairedIntentSha256": pair_sha,
                        "observedAtUtc": (stamp - timedelta(minutes=5)).isoformat(),
                    })
        workers_sha = write(self.out / "workers-live-verified.json", {
            "waveId": WAVE, "enrollmentSha256": enrollment_sha, "lanes": workers,
            "checkedAtUtc": (self.start + timedelta(minutes=15)).isoformat(),
        })
        allow = self.root / "retirement-approval.json"
        approval_sha = write(allow, {
            "format": retire["LOADERS_ONLY"] if loaders_only else retire["FULL"],
            "removeExactEmptySourceSubnets": True, "stateDir": str(self.out),
            "executorSha256": retire["sha"](Path(retire["__file__"]).read_bytes()), "waveId": WAVE, "subscriptionId": SUB,
            "preparedSha256": plan_sha, "enrollmentSha256": enrollment_sha, "workersVerifiedSha256": workers_sha,
            **({"sourcePairIntentSha256": pair_sha, "sourceInfrastructureSha256": infrastructure} if not loaders_only else {}),
        })
        changes = []

        def arm(token, method, uri, body, timeout):
            self.assertEqual((token, body), ("mock", None))
            rid = uri.split("?", 1)[0]
            row = replies.get(rid)
            if method == "GET":
                return (200, json.dumps(row).encode()) if row else (404, b"")
            self.assertEqual(method, "DELETE")
            self.assertTrue(op.claim_path(17 if rid == op.subnets[17] else 18).is_file())
            changes.append(rid)
            if rid == op.subnets[17]:
                raise TimeoutError("response lost")
            self.assertEqual(rid, op.subnets[18])
            del replies[rid]
            return 202, b""

        op = retire["Retirement"](self.out, allow, approval_sha, now=lambda: stamp, request=arm,
                                  read_token=lambda sub, timeout: ("mock", stamp + timedelta(hours=1)))
        if loaders_only:
            target = stamp
            stamp = self.end - source_apply["MIN_SOURCE_RUNWAY"] - timedelta(seconds=1)
            with self.assertRaisesRegex(ValueError, "source-submit window"):
                op.freeze()
            stamp = target
            (self.out / "writers").mkdir()
            for intent in (pair_intent, self.out / "writers" / "writer-apply-intent.json"):
                write(intent, {"submission": "unknown"})
                with self.assertRaisesRegex(ValueError, "was attempted"):
                    op.freeze()
                intent.unlink()
            scope, loader, expected_absent = op.unsubmitted[0]
            row = replies[scope + "/resources"]
            row["nextLink"] = "page-2"
            with self.assertRaisesRegex(ValueError, "complete inventory"):
                op.freeze()
            del row["nextLink"]
            row["value"].append({"id": loader + "-foreign", "type": "Microsoft.Compute/virtualMachines"})
            with self.assertRaisesRegex(ValueError, "exactly one original VM"):
                op.freeze()
            row["value"].pop()
            for rid, _ in expected_absent:
                replies[rid] = {"id": rid}
                with self.assertRaisesRegex(ValueError, "exists; loaders-only retirement blocked"):
                    op.freeze()
                del replies[rid]
            self.assertFalse((self.out / "retirement-frozen.json").exists())
        vm = replies[op.inventory[-1]["vm"]]["properties"]
        vm_id = vm["vmId"]
        vm["vmId"] = "00000000-0000-0000-0000-000000000099"
        with self.assertRaisesRegex(ValueError, "does not match the admitted VM"):
            op.freeze()
        self.assertFalse((self.out / "retirement-frozen.json").exists())
        vm["vmId"] = vm_id
        os_disk = replies[op.inventory[-1]["disk"]]["properties"]
        disk_id = os_disk["uniqueId"]
        os_disk["uniqueId"] = "00000000-0000-0000-0000-000000000098"
        with self.assertRaisesRegex(ValueError, "does not match the admitted VM"):
            op.freeze()
        self.assertFalse((self.out / "retirement-frozen.json").exists())
        os_disk["uniqueId"] = disk_id
        digest = op.freeze()
        with self.assertRaisesRegex(ValueError, "original cutoff"):
            op.remove_subnet(17, digest)
        stamp = self.end + timedelta(minutes=5)
        with self.assertRaisesRegex(ValueError, "has not retired"):
            op.remove_subnet(17, digest)
        for scope, _ in op.writers:
            replies.pop(scope)
        for entry in op.inventory:
            disk = replies.pop(entry["disk"])
            replies.pop(entry["vm"])
            rid = entry["snapshot"]
            replies[rid] = {"id": rid, "sku": {"name": "Standard_LRS"}, "location": "japaneast", "properties": {
                "provisioningState": "Succeeded", "incremental": True, "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
                "timeCreated": (stamp - timedelta(minutes=1)).isoformat(), "creationData": {
                    "createOption": "Copy", "sourceResourceId": entry["disk"], "sourceUniqueId": disk["properties"]["uniqueId"],
                },
            }}
        if loaders_only:
            late = self.out / "source-pg18" / "source-apply-intent.json"
            write(late, {"submission": "unknown"})
            with self.assertRaisesRegex(ValueError, "was attempted"):
                op.remove_subnet(17, digest)
            self.assertEqual(changes, [])
            late.unlink()
        c = replies[op.inventory[-1]["snapshot"]]["properties"]["creationData"]
        disk_id = c["sourceUniqueId"]
        c["sourceUniqueId"] = op.inventory[-1]["vmId"]
        with self.assertRaisesRegex(ValueError, "private provenance"):
            op.remove_subnet(17, digest)
        c["sourceUniqueId"] = disk_id.upper()

        public = op.network + "/publicIPAddresses/retained"
        replies[op.nat] = {"id": op.nat, "properties": {"provisioningState": "Succeeded", "publicIpAddresses": [{"id": public}]}}
        replies[public] = {"id": public, "properties": {"ipAddress": retire["preview"]["NAT_IP"], "publicIPAllocationMethod": "Static"}}
        replies[op.tiny_nsg] = {"id": op.tiny_nsg, "location": "japaneast", "properties": {"provisioningState": "Succeeded", "securityRules": []}}
        replies[op.vnet] = {"id": op.vnet, "location": "japaneast", "properties": {"provisioningState": "Succeeded", "subnets": [
            {"id": op.vnet + "/subnets/tiny", "name": "tiny",
             "properties": {"natGateway": {"id": op.nat}, "networkSecurityGroup": {"id": op.tiny_nsg}}},
        ]}}
        for major, rid in op.subnets.items():
            nsg = retire["network"]["policy_nsg"](op.vnet, major)
            replies[nsg] = {"id": nsg, "location": "japaneast", "etag": "original", "properties": {
                "provisioningState": "Succeeded", "securityRules": [], "subnets": [{"id": rid}],
                "defaultSecurityRules": [{"name": "AllowVnetInBound", "etag": "original",
                                           "properties": {"access": "Allow", "priority": 65000}}],
            }}
            replies[rid] = {"id": rid, "etag": "original", "properties": {
                "provisioningState": "Succeeded", "addressPrefix": retire["network"]["PREFIXES"][major],
                "defaultOutboundAccess": False, "privateEndpointNetworkPolicies": "Enabled", "networkSecurityGroup": {"id": nsg},
            }}
        props = replies[op.subnets[17]]["properties"]
        props["ipConfigurations"] = [{"id": "foreign"}]
        with self.assertRaisesRegex(ValueError, "unexpected consumers"):
            op.remove_subnet(17, digest)
        self.assertEqual(changes, [])
        props["ipConfigurations"] = []
        with self.assertRaisesRegex(ValueError, "Remove PG17 first"):
            op.remove_subnet(18, digest)
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            op.remove_subnet(17, digest)
        with self.assertRaisesRegex(ValueError, "observe only"):
            op.remove_subnet(17, digest)
        with self.assertRaisesRegex(ValueError, "has not reached 404"):
            op.remove_subnet(18, digest)
        replies.pop(op.subnets[17])
        pg17_nsg = replies[retire["network"]["policy_nsg"](op.vnet, 17)]
        detached = pg17_nsg["properties"]
        detached["subnets"].clear()
        pg17_nsg["etag"] = "detached-17"
        rule, = detached["defaultSecurityRules"]
        rule["etag"] = "unrelated-revision"
        with self.assertRaisesRegex(ValueError, "ETag does not match"):
            op.remove_subnet(18, digest)
        rule["etag"] = pg17_nsg["etag"]
        rule["properties"]["access"] = "Deny"
        with self.assertRaisesRegex(ValueError, "Retained VNet"):
            op.remove_subnet(18, digest)
        rule["properties"]["access"] = "Allow"
        self.assertEqual(changes, [op.subnets[17]])
        op.remove_subnet(18, digest)
        pg18_nsg = replies[retire["network"]["policy_nsg"](op.vnet, 18)]
        pg18_nsg["properties"]["subnets"].clear()
        pg18_nsg["etag"] = "detached-18"
        pg18_nsg["properties"]["defaultSecurityRules"][0]["etag"] = pg18_nsg["etag"]
        stamp = op.expiry + timedelta(seconds=5)
        children = replies[op.vnet]["properties"]["subnets"]
        children.append({"id": op.subnets[17]})
        with self.assertRaisesRegex(ValueError, "still appears in the retained VNet"):
            op.observe(digest)
        children.pop()
        rules = replies[op.tiny_nsg]["properties"]["securityRules"]
        rules.append({"name": "unexpected"})
        with self.assertRaisesRegex(ValueError, "Retained VNet"):
            op.observe(digest)
        rules.clear()
        receipt = op.observe(digest)
        raw = (self.out / "retirement-independently-verified.json").read_bytes()
        self.assertEqual(retire["sha"](raw), receipt)
        record = json.loads(raw)
        self.assertEqual(len(record["privateSnapshots"]), 2 if loaders_only else 4)
        self.assertIs(record["sourceNeverSubmitted"], loaders_only)
        self.assertEqual(changes, list(op.subnets.values()))

    def test_retirement_requires_physical_snapshots_and_only_deletes_empty_children_once(self):
        self.exercise_retirement(loaders_only=False)

    def test_loaders_only_retirement_refuses_any_source_attempt_and_does_not_claim_source_snapshots(self):
        self.exercise_retirement(loaders_only=True)
