from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest


mod = runpy.run_path(str(Path(__file__).with_name("horizondb-p2-postgresql-what-if.py")))
SUB = "00000000-0000-0000-0000-000000000001"
WAVE = "20261201-w01"
SUB_SCOPE = f"/subscriptions/{SUB}"
RETAINED = SUB_SCOPE + "/resourceGroups/rg-agefreighter-horizon-tiny-20261118"
VNET = RETAINED + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
LANES = [mod["LaneBinding"](major, f"00000000-0000-0000-0000-0000000000{major}") for major in (17, 18)]


def create(rid, properties, **kwargs):
    return {"resourceId": rid, "changeType": "Create", "after": {"id": rid, "properties": properties, **kwargs}}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def preview(*rows):
    return {"status": "Succeeded", "diagnostics": None, "changes": list(rows)}


class PostgresWhatIfTest(unittest.TestCase):
    def setUp(self):
        self.subnets = [
            create(VNET + f"/subnets/p2-postgres-pg{major}", {
                "addressPrefix": prefix, "defaultOutboundAccess": False, "privateEndpointNetworkPolicies": "Enabled",
            }) for major, prefix in ((17, "10.86.2.0/28"), (18, "10.86.2.16/28"))
        ]
        self.check = mod["validate_preview"]

    def test_exact_paired_child_creates_and_only_independently_known_ignores(self):
        resource_ids = tuple(row["resourceId"] for row in self.subnets)
        document = preview({"resourceId": VNET, "changeType": "Ignore"}, *self.subnets)
        self.assertEqual(self.check(document, "subnets", subscription=SUB, wave=WAVE, shutdown="1600",
                                    lanes=LANES, ignored=(VNET,)), resource_ids)
        for bad, allow, message in (
            (document, (), "Unreviewed Ignore"),
            (preview({"resourceId": VNET, "changeType": "Modify"}, *self.subnets), (VNET,), "Unapproved Modify"),
            (preview(self.subnets[0]), (), "omitted required creates"),
            (preview(*self.subnets, self.subnets[0]), (), "Duplicate preview resource"),
            ({**document, "potentialChanges": [VNET]}, (VNET,), "did not resolve"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.check(bad, "subnets", subscription=SUB, wave=WAVE, shutdown="1600", lanes=LANES, ignored=allow)

    def test_rejects_subnet_with_new_egress_or_extra_address_prefix(self):
        for change in (
            {"defaultOutboundAccess": 0}, {"defaultOutboundAccess": True},
            {"natGateway": {"id": RETAINED + "/providers/Microsoft.Network/natGateways/other"}},
            {"addressPrefixes": ["10.0.0.0/8"]},
        ):
            rows = deepcopy(self.subnets)
            rows[0]["after"]["properties"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unexpected"):
                self.check(preview(*rows), "subnets", subscription=SUB, wave=WAVE, shutdown="1600", lanes=LANES)

    def test_exact_neo4j_writer_link_must_point_at_its_own_cluster(self):
        wave = "20261202-w01"
        worker = f"afhp2-{wave}-neo4j44-pg18"
        group = SUB_SCOPE + f"/resourceGroups/rg-agefreighter-horizon-p2-{wave}-neo4j44-pg18"
        link = group + "/providers/Microsoft.Network/privateEndpoints/" + worker + "-pe"
        props = {"customNetworkInterfaceName": worker + "-pe-nic", "subnet": {"id": VNET + "/subnets/tiny"},
                 "privateLinkServiceConnections": [{"name": "writer", "properties": {
                     "privateLinkServiceId": group + "/providers/Microsoft.HorizonDb/clusters/" + worker,
                     "groupIds": [worker],
                 }}]}
        tags = {"application": "agefreighter", "campaign": "afhs-20261118", "phase": "p2", "waveId": wave,
                "targetMajor": "18", "source": "neo4j44", "qualificationLease": LANES[1].lease_id}
        row = create(link, props, tags=tags, location="japaneast")
        args = {"wave": wave, "subscription": SUB, "shutdown": "1600", "lanes": LANES[1:], "source_kind": "neo4j44"}
        self.assertEqual(self.check(preview(row), "writer-link", **args), (link,))
        with self.assertRaisesRegex(ValueError, "isolated P2 wave"):
            self.check(preview(row), "writer-link", **{**args, "wave": WAVE})
        tags["costcontrol"] = "Ignore"
        with self.assertRaisesRegex(ValueError, "AutoStop"):
            self.check(preview(row), "writer-link", **args)
        del tags["costcontrol"]
        connection = props["privateLinkServiceConnections"][0]["properties"]
        connection["privateLinkServiceId"] = connection["privateLinkServiceId"].replace("pg18", "pg17")
        with self.assertRaisesRegex(ValueError, "Unexpected create payload"):
            self.check(preview(row), "writer-link", **args)
        connection["privateLinkServiceId"] = group + "/providers/Microsoft.HorizonDb/clusters/" + worker
        props["subnet"]["id"] = VNET + "/subnets/p2-neo4j44-pg18"
        with self.assertRaisesRegex(ValueError, "Unexpected create payload"):
            self.check(preview(row), "writer-link", **args)
        props["subnet"]["id"] = VNET + "/subnets/tiny"
        props["manualPrivateLinkServiceConnections"] = props["privateLinkServiceConnections"]
        with self.assertRaisesRegex(ValueError, "Unexpected writer private endpoint configuration"):
            self.check(preview(row), "writer-link", **args)

    def review_files(self, path):
        review, template, params = (path / f"{name}.json" for name in ("review", "template", "params"))
        template.write_bytes(b'{"resources":[]}')
        params.write_bytes(b'{"parameters":{}}')
        review.write_text(json.dumps({
            "format": "agefreighter-postgresql-p2-preview-v1", "stage": "subnets", "subscriptionId": SUB,
            "waveId": WAVE, "fallbackShutdownTime": "1600", "ignoredResourceIds": [],
            "lanes": [{"major": lane.major, "lease_id": lane.lease_id} for lane in LANES],
            "templateSha256": digest(template.read_bytes()), "parametersSha256": digest(params.read_bytes()),
        }))
        return review, digest(review.read_bytes()), path / "preview.json", template, params

    def test_staged_bytes_and_review_have_independent_pins(self):
        with tempfile.TemporaryDirectory() as temp:
            files = self.review_files(Path(temp))
            review, _, preview_path, template, params = files
            preview_path.write_text(json.dumps(preview(*self.subnets)))
            receipt = mod["verify_files"](*files)
            self.assertEqual(receipt["createResourceIds"], tuple(row["resourceId"] for row in self.subnets))
            for file, message in ((review, "independently pinned"), (template, "ARM or parameters"), (params, "ARM or parameters")):
                data = file.read_bytes()
                file.write_bytes(data + b"\n")
                with self.subTest(file=file.name), self.assertRaisesRegex(ValueError, message):
                    mod["verify_files"](*files)
                file.write_bytes(data)

    def test_capture_only_runs_provider_what_if_with_private_pinned_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            files = self.review_files(Path(temp))
            _, _, output, template, params = files
            reply = json.dumps(preview(*self.subnets)).encode()
            calls = []

            def az(argv, *, timeout):
                calls.append(argv)
                self.assertEqual(argv[:4], ["az", "deployment", "group", "what-if"])
                for flag, value in (("--mode", "Incremental"), ("--resource-group", RETAINED.rsplit("/", 1)[1]),
                                    ("--subscription", SUB), ("--validation-level", "Provider"),
                                    ("--result-format", "FullResourcePayloads")):
                    self.assertEqual(argv[argv.index(flag) + 1], value)
                for flag, file in (("--template-file", template), ("--parameters", params)):
                    copy = Path(argv[argv.index(flag) + 1].removeprefix("@"))
                    self.assertEqual(copy.read_bytes(), file.read_bytes())
                    self.assertNotEqual(copy, file)
                return reply

            tampered = deepcopy(self.subnets)
            tampered[0]["changeType"] = "Modify"
            with self.assertRaisesRegex(ValueError, "Unapproved Modify"):
                mod["capture_preview"](*files, run=lambda *a, **k: json.dumps(preview(*tampered)).encode())
            self.assertFalse(output.exists())
            receipt = mod["capture_preview"](*files, run=az)
            self.assertEqual(receipt["previewSha256"], digest(reply))
            self.assertEqual(output.read_bytes(), reply)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                mod["capture_preview"](*files, run=az)
            self.assertEqual(len(calls), 1)

    def test_source_bootstrap_is_pinned_before_redacted_preview_can_be_admitted(self):
        payload = "#cloud-config\n"
        lane = mod["LaneBinding"](17, LANES[0].lease_id, "10.86.1.4", cloud_init_sha256=digest(payload.encode()))
        candidates = {"major": "17", "wave": WAVE, "leaseId": lane.lease_id, "loaderIpv4": "10.86.1.4",
                      "fallbackShutdownTime": "1600", "bootstrapCloudInit": payload}
        for change, message in (
            ({}, "omitted required creates"), ({"bootstrapCloudInit": payload + "changed"}, "pinned cloud-init"),
            ({"loaderIpv4": "10.86.1.5"}, "reviewed handoff"), ({"leaseId": LANES[1].lease_id}, "reviewed handoff"),
        ):
            params = {"parameters": {k: {"value": v} for k, v in (candidates | change).items()}}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                self.check(preview(), "source", subscription=SUB, wave=WAVE, shutdown="1600",
                           lanes=[lane], source_parameters=params)
