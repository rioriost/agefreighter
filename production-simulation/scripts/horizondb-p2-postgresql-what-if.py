#!/usr/bin/env python3
"""Verify Provider/FullResourcePayloads previews for the paired PostgreSQL P2 wave."""

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


LOCATION = "japaneast"
NAT_IP = "52.253.108.80"
GUARD_ROLE = "b24988ac-6180-42a0-ab88-20f7382dd24c"
METRICS_ROLE = "43d0d8ad-25c7-4714-9337-8ba259a9fe05"
ARM_GUID_NAMESPACE = uuid.UUID("11fb06fb-712d-4ddd-98c7-e71bbd588830")
SOURCES = {17: ("10.86.2.0/28", "10.86.2.4"), 18: ("10.86.2.16/28", "10.86.2.20")}
NEO4J44_WAVE = "20261202-w01"
NEO4J44_SOURCES = {17: ("10.86.2.32/28", "10.86.2.36"), 18: ("10.86.2.48/28", "10.86.2.52")}
POSTGRES_PREVIEW = "agefreighter-postgresql-p2-preview-v1"
NEO4J44_PREVIEW = "agefreighter-neo4j44-p2-preview-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_uuid(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value)


@dataclass(frozen=True)
class LaneBinding:
    major: int
    lease_id: str
    loader_ipv4: str | None = None
    loader_principal: str | None = None
    cloud_init_sha256: str | None = None


def matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return all(k in actual and matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if expected and all(isinstance(item, dict) and "name" in item for item in expected):
            if not all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in actual):
                return False
            actual = sorted(actual, key=lambda item: item["name"])
            expected = sorted(expected, key=lambda item: item["name"])
        return len(actual) == len(expected) and all(matches(a, e) for a, e in zip(actual, expected, strict=True))
    return actual == expected


def role(scope, identity, salt, sub, definition):
    name = uuid.uuid5(ARM_GUID_NAMESPACE, "-".join((scope, identity, salt)))
    return scope + f"/providers/Microsoft.Authorization/roleAssignments/{name}", {
        "properties": {"roleDefinitionId": sub + "/providers/Microsoft.Authorization/roleDefinitions/" + definition}
    }


def vm_resources(group, name, tags, subnet, shutdown, *, identity=None, source=None, source_sku="Standard_E16bds_v5"):
    vm = group + "/providers/Microsoft.Compute/virtualMachines/" + name
    nic = group + "/providers/Microsoft.Network/networkInterfaces/" + name + "-nic"
    ip = {"privateIPAllocationMethod": "Static" if source else "Dynamic", "subnet": {"id": subnet}}
    if source:
        ip["privateIPAddress"] = source
    instance = {
        "tags": tags, "zones": ["1"], "location": LOCATION,
        "properties": {
            "hardwareProfile": {"vmSize": source_sku if source else "Standard_D8ds_v5"},
            "securityProfile": {"securityType": "TrustedLaunch", "encryptionAtHost": True,
                                "uefiSettings": {"secureBootEnabled": True, "vTpmEnabled": True}},
            "networkProfile": {"networkInterfaces": [{"id": nic}]},
            "storageProfile": {
                "imageReference": {"publisher": "Canonical", "offer": "ubuntu-24_04-lts",
                                   "sku": "server", "version": "24.04.202610250"},
                "osDisk": {"name": name + "-os", "createOption": "FromImage", "diskSizeGB": 128,
                           "deleteOption": "Delete"},
            },
            "osProfile": {"allowExtensionOperations": not source,
                          "linuxConfiguration": {"disablePasswordAuthentication": True, "provisionVMAgent": not source}},
        },
    }
    if identity:
        instance["identity"] = {"type": "UserAssigned", "userAssignedIdentities": {identity: {}}}
    if source:
        instance["properties"]["storageProfile"]["diskControllerType"] = "SCSI"
        instance["properties"]["diagnosticsProfile"] = {"bootDiagnostics": {"enabled": True}}
    return {
        vm: instance,
        nic: {"location": LOCATION, "tags": tags, "properties": {"enableAcceleratedNetworking": True,
              "ipConfigurations": [{"name": "private", "properties": ip}]}},
        group + "/providers/Microsoft.DevTestLab/schedules/shutdown-computevm-" + name: {
            "tags": tags, "properties": {"status": "Enabled", "taskType": "ComputeVmShutdownTask",
                                        "targetResourceId": vm, "timeZoneId": "UTC", "dailyRecurrence": {"time": shutdown}},
        },
    }


def attached(name, lun, delete):
    return {"name": name, "lun": lun, "createOption": "Attach", "caching": "None", "deleteOption": delete}


def validate_preview(document, stage, *, subscription, wave, shutdown, lanes, ignored=(), automation_principal=None,
                     source_parameters=None, source_kind="postgresql"):
    """Return exact Create IDs; Ignore is allowed only for a separately read inventory.

    The caller must independently verify inputs, pin compiled templates and exact
    parameters, and run a fresh Provider/FullResourcePayloads What-if per stage.
    No Azure writes or decisions on budget, capacity, or lease admission occur here.
    """
    require(is_uuid(subscription) and re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave)
            and re.fullmatch(r"(?:[01][0-9]|2[0-3])[0-5][0-9]", shutdown), "Invalid wave preview binding")
    datetime.strptime(wave[:8], "%Y%m%d")
    lanes = tuple(lanes)
    neo4j = source_kind == "neo4j44" and wave == NEO4J44_WAVE
    require(source_kind == "postgresql" or neo4j, "Unknown isolated P2 wave")
    stages = {"enroll", "subnets", "workers", "source", "writers"}
    require(stage in stages or (neo4j and stage == "writer-link"), "Unknown isolated P2 stage")
    sources = NEO4J44_SOURCES if neo4j else SOURCES
    require(all(type(lane.major) is int for lane in lanes)
            and (len(lanes) == 1 and lanes[0].major in sources if stage in ("source", "writer-link")
                 else len(lanes) == 2 and {lane.major for lane in lanes} == sources.keys())
            and len({lane.lease_id for lane in lanes}) == len(lanes)
            and all(is_uuid(lane.lease_id) for lane in lanes), "Wrong lane or lease set for preview stage")
    sub = "/subscriptions/" + subscription
    groups = sub + "/resourceGroups/"
    retained = groups + "rg-agefreighter-horizon-tiny-20261118"
    vnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet"
    compute = "/providers/Microsoft.Compute/"
    storage = compute + "disks/"
    auth = "/authentications/"
    expected = {}
    nic_ids, vm_ids, role_principals = set(), set(), {}
    lane_scopes = tuple(groups + f"rg-agefreighter-horizon-p2-{wave}-{source_kind}-pg{lane.major}" for lane in lanes)
    ignore_scopes = (retained, *lane_scopes) if stage == "subnets" else lane_scopes
    ignore_ids = {rid.lower() for rid in ignored}
    require(all(any(rid == scope.lower() or rid.startswith(scope.lower() + "/providers/") for scope in ignore_scopes)
                for rid in ignore_ids), "Ignore inventory escapes the stage scopes")
    for lane, group in zip(lanes, lane_scopes, strict=True):
        major = str(lane.major)
        name = f"afhp2-{wave}-{source_kind}-pg{major}"
        prefix, source_ip = sources[lane.major]
        source_subnet = vnet + f"/subnets/p2-{'neo4j44' if neo4j else 'postgres'}-pg{major}"
        tags = {"application": "agefreighter", "campaign": "afhs-20261118", "phase": "p2",
                "source": source_kind, "targetMajor": major, "waveId": wave, "qualificationLease": lane.lease_id}
        identity = group + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + name
        if stage == "enroll":
            require(is_uuid(automation_principal), "Enrollment needs the pinned Automation principal")
            expected[group] = {"tags": tags if neo4j else {**tags, "CostControl": "Ignore"}, "location": LOCATION}
            account = retained + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
            role_id, assignment = role(group, account, "horizon-p2-lease-guard", sub, GUARD_ROLE)
            expected[role_id] = assignment
            role_principals[role_id] = (automation_principal, f"[reference('{account}', '2024-10-23', 'full').identity.principalId]")
        elif stage == "subnets":
            expected[source_subnet] = {"properties": {"addressPrefix": prefix, "defaultOutboundAccess": False,
                                                      "privateEndpointNetworkPolicies": "Enabled"}}
        elif stage == "writer-link":
            expected[group + "/providers/Microsoft.Network/privateEndpoints/" + name + "-pe"] = {
                "tags": tags, "location": LOCATION, "properties": {
                    "customNetworkInterfaceName": name + "-pe-nic", "subnet": {"id": vnet + "/subnets/tiny"},
                    "privateLinkServiceConnections": [{"name": "writer", "properties": {
                        "privateLinkServiceId": group + "/providers/Microsoft.HorizonDb/clusters/" + name,
                        "groupIds": [name],
                    }}],
                },
            }
        elif stage in {"workers", "source"}:
            is_source = stage == "source"
            worker = name + "-source" if is_source else name
            vm = group + compute + "virtualMachines/" + worker
            nic = group + "/providers/Microsoft.Network/networkInterfaces/" + worker + "-nic"
            vm_ids.add(vm)
            nic_ids.add(nic)
            expected.update(vm_resources(group, worker, tags, source_subnet if is_source else vnet + "/subnets/tiny",
                                         shutdown, source=source_ip if is_source else None,
                                         identity=None if is_source else identity,
                                         source_sku="Standard_E8bds_v5" if neo4j else "Standard_E16bds_v5"))
            disk = name + "-source-data"
            profile = expected[vm]["properties"]["storageProfile"]
            if neo4j:
                profile["diskControllerType"] = "SCSI"
            if is_source:
                require(ipaddress.IPv4Address(lane.loader_ipv4) in ipaddress.IPv4Network("10.86.1.0/24")
                        and isinstance(lane.cloud_init_sha256, str) and re.fullmatch(r"[a-f0-9]{64}", lane.cloud_init_sha256),
                        "Source preview needs a pinned loader IP and cloud-init SHA-256")
                params = source_parameters.get("parameters", {}) if isinstance(source_parameters, dict) else {}
                require(matches(params, {k: {"value": v} for k, v in {
                    "major": major, "wave": wave, "leaseId": lane.lease_id,
                    "loaderIpv4": lane.loader_ipv4, "fallbackShutdownTime": shutdown,
                }.items()}), "Source parameters do not match the reviewed handoff")
                if neo4j:
                    require(params["source"] == {"value": source_kind} and params["reuseExistingSourceResources"] == {"value": False},
                            "Source parameters escape the exact Neo4j lane")
                cloud_init = params.get("bootstrapCloudInit", {}).get("value")
                require(isinstance(cloud_init, str) and hashlib.sha256(cloud_init.encode()).hexdigest() == lane.cloud_init_sha256,
                        "Source parameters do not contain the pinned cloud-init")
                nsg = group + "/providers/Microsoft.Network/networkSecurityGroups/" + worker + "-nsg"
                expected[nic]["properties"]["networkSecurityGroup"] = {"id": nsg}
                rules = [
                    (f"lane-loader-{source_kind}-only", 100, "Inbound", "Allow", "Tcp", lane.loader_ipv4 + "/32",
                     source_ip + "/32", "7687" if neo4j else "5432"),
                    ("deny-other-inbound", 110, "Inbound", "Deny", "*", "*", "*", "*"),
                    ("deny-internet-outbound", 100, "Outbound", "Deny", "*", "*", "Internet", "*"),
                ]
                expected[nsg] = {"tags": tags, "properties": {"securityRules": [
                    {"name": label, "properties": {
                        "priority": priority, "direction": direction, "access": access, "protocol": protocol,
                        "sourceAddressPrefix": src, "sourcePortRange": "*", "destinationAddressPrefix": dst,
                        "destinationPortRange": port,
                    }} for label, priority, direction, access, protocol, src, dst, port in rules
                ]}}
                profile["dataDisks"] = [attached(disk, 0, "Detach")]
            else:
                expected[identity] = {"tags": tags, "location": LOCATION}
                fixture = name + "-fixture"
                for disk_name, sku, capacity in ((fixture, "Premium_LRS", {"diskSizeGB": 256}),
                                                (disk, "PremiumV2_LRS", {"diskSizeGB": 1024, "diskIOPSReadWrite": 10000,
                                                                        "diskMBpsReadWrite": 750})):
                    expected[group + storage + disk_name] = {
                        "tags": tags, "location": LOCATION, "zones": ["1"], "sku": {"name": sku},
                        "properties": {**capacity, "creationData": {"createOption": "Empty"},
                                       "publicNetworkAccess": "Disabled", "networkAccessPolicy": "DenyAll",
                                       "encryption": {"type": "EncryptionAtRestWithPlatformKey"}},
                    }
                profile["dataDisks"] = [attached(fixture, 0, "Delete"), attached(disk, 1, "Detach")]
        else:
            require(is_uuid(lane.loader_principal), "Writer needs the pinned lane loader principal")
            horizon = "/providers/Microsoft.HorizonDb/"
            cluster = group + horizon + "clusters/" + name
            writer = cluster + "/pools/writer"
            role_id, assignment = role(cluster, identity, "horizon-p2-monitoring-reader", sub, METRICS_ROLE)
            role_principals[role_id] = (lane.loader_principal, f"[reference('{identity}', '2024-11-30').principalId]")
            expected.update({
                cluster: {"tags": tags, "location": LOCATION, "properties": {"postgreSqlVersion": major,
                          "backup": {"geoRedundancy": "Disabled", "retentionDays": 7},
                          "network": {"publicAccess": "Disabled" if neo4j else "Enabled"}}},
                group + horizon + "parameterGroups/" + name + "-age": {
                    "tags": tags, "location": LOCATION, "properties": {"postgreSqlVersion": major,
                        "parameters": [{"name": "azure.extensions", "value": "age"},
                                       {"name": "shared_preload_libraries", "value": "age"}]}},
                writer: {"properties": {"nodeCount": 1, "highAvailability": {"mode": "Disabled"},
                         "computeModel": {"type": "Provisioned", "computeProcessor": "Intel", "computeGeneration": 1, "vCores": 8},
                         "parameterGroup": {"parameterGroupResourceId": sub + horizon + f"locations/{LOCATION}/parameterGroups/default_pg{major}",
                                            "applyMethod": "Immediate"}}},
                cluster + auth + "microsoftEntra": {"properties": {"state": "Enabled"}},
                cluster + auth + "passwordMethod": {"properties": {"state": "Disabled"}},
                role_id: assignment,
            })
            if not neo4j:
                expected[writer + "/firewallRules/approved-runner-nat-only"] = {"properties": {"startIpAddress": NAT_IP, "endIpAddress": NAT_IP}}

    require(document.get("status") == "Succeeded" and not any(document.get(k) for k in ("error", "diagnostics", "potentialChanges"))
            and isinstance(document.get("changes"), list), "Provider preview did not resolve successfully")
    keys = {rid.lower(): rid for rid in expected}
    seen, created = set(), set()
    for row in document["changes"]:
        rid = row["resourceId"].lower()
        require(rid not in seen, "Duplicate preview resource: " + rid)
        seen.add(rid)
        kind = row["changeType"]
        if kind == "Ignore":
            require(rid in ignore_ids and rid not in keys, "Unreviewed Ignore: " + rid)
            continue
        require(kind == "Create" and rid in keys, f"Unapproved {kind}: {rid}")
        exact = keys[rid]
        after = row["after"]
        require(isinstance(after, dict) and isinstance(after.get("id"), str) and after["id"].lower() == rid
                and matches(after, expected[exact]), "Unexpected create payload: " + rid)
        props = after.get("properties", {})
        if neo4j:
            require(not any(k.lower() == "costcontrol" for k in after.get("tags", {})), "Unapproved AutoStop exception: " + rid)
        if stage == "writer-link":
            require(not any(props.get(k) for k in ("manualPrivateLinkServiceConnections", "ipConfigurations")),
                    "Unexpected writer private endpoint configuration: " + rid)
        if exact in role_principals:
            # Provider What-if can leave existing identity lookups as ARM references.
            require(set(props) <= {"roleDefinitionId", "principalId", "principalType"}
                    and props.get("principalId") in role_principals[exact]
                    and props.get("principalType", "ServicePrincipal") == "ServicePrincipal", "Role assignment scope is ambiguous: " + rid)
        if exact in nic_ids:
            ip = props["ipConfigurations"][0]["properties"]
            require(set(ip) <= {"privateIPAllocationMethod", "privateIPAddress", "subnet"}
                    and (stage == "source" or "networkSecurityGroup" not in props), "Non-approved NIC connectivity: " + rid)
        if exact in vm_ids:
            if stage == "workers":
                actual_identity = after["identity"]["userAssignedIdentities"]
                require(actual_identity.keys() == expected[exact]["identity"]["userAssignedIdentities"].keys(),
                        "Unexpected loader identity: " + rid)
            else:
                custom = props["osProfile"].get("customData")
                # Provider What-if can redact customData; the supplied parameters are checked separately.
                require(custom in ("*******", base64.b64encode(cloud_init.encode()).decode()) and not after.get("identity"),
                        "Source boot or identity changed: " + rid)
            for disk in props["storageProfile"]["dataDisks"]:
                # ARM can omit managedDisk on a new attach; the pinned template still requires the exact ID.
                group = exact.split("/providers/", 1)[0]
                if "managedDisk" in disk:
                    require(disk["managedDisk"].get("id", "").lower() == (group + storage + disk["name"]).lower(),
                            "Attached disk escapes its lane: " + rid)
        if stage == "subnets":
            require(set(props) == set(expected[exact]["properties"]), "Unexpected source subnet association: " + rid)
        created.add(rid)
    require(created == keys.keys(), "Provider preview omitted required creates: " + ", ".join(sorted(keys.keys() - created)))
    return tuple(sorted(keys[rid] for rid in created))


def reviewed_inputs(review_path, review_sha, template_path, params_path):
    review_bytes = review_path.read_bytes()
    require(hashlib.sha256(review_bytes).hexdigest() == review_sha, "Review differs from the independently pinned SHA-256")
    review = json.loads(review_bytes)
    require(review["format"] in (POSTGRES_PREVIEW, NEO4J44_PREVIEW), "Unsupported preview review format")
    template = template_path.read_bytes()
    parameters = params_path.read_bytes()
    require(hashlib.sha256(template).hexdigest() == review["templateSha256"]
            and hashlib.sha256(parameters).hexdigest() == review["parametersSha256"], "Reviewed ARM or parameters changed")
    return review, template, parameters


def verify_bytes(review, review_sha, preview, parameters):
    stage = review["stage"]
    created = validate_preview(
        json.loads(preview), stage, subscription=review["subscriptionId"], wave=review["waveId"],
        shutdown=review["fallbackShutdownTime"], lanes=[LaneBinding(**lane) for lane in review["lanes"]],
        ignored=review["ignoredResourceIds"], automation_principal=review.get("automationPrincipal"),
        source_parameters=json.loads(parameters) if stage == "source" else None,
        source_kind="neo4j44" if review["format"] == NEO4J44_PREVIEW else "postgresql",
    )
    return {
        "waveId": review["waveId"], "stage": stage, "reviewSha256": review_sha,
        "previewSha256": hashlib.sha256(preview).hexdigest(), "createResourceIds": created,
    }


def verify_files(review_path, review_sha, preview_path, template_path, params_path):
    review, _, parameters = reviewed_inputs(review_path, review_sha, template_path, params_path)
    return verify_bytes(review, review_sha, preview_path.read_bytes(), parameters)


def deployment_args(review):
    subscription, wave, stage = (review[k] for k in ("subscriptionId", "waveId", "stage"))
    require(is_uuid(subscription) and re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave), "Invalid capture scope")
    source = "neo4j44" if review["format"] == NEO4J44_PREVIEW else "postgresql"
    require(source != "neo4j44" or wave == NEO4J44_WAVE, "Capture scope escapes the approved Neo4j wave")
    name = f"p2-{wave}-{source}-{stage}"
    if stage in {"enroll", "workers", "writers"}:
        scope, args = "sub", ["--location", LOCATION]
    elif stage == "subnets":
        scope, args = "group", ["--mode", "Incremental", "--resource-group", "rg-agefreighter-horizon-tiny-20261118"]
    elif stage == "source" or (source == "neo4j44" and stage == "writer-link"):
        lane, = review["lanes"]
        major = lane["major"]
        require(type(major) is int and major in SOURCES, "Invalid source capture lane")
        name += f"-pg{major}"
        scope, args = "group", ["--mode", "Incremental", "--resource-group",
                                f"rg-agefreighter-horizon-p2-{wave}-{source}-pg{major}"]
    else:
        raise ValueError("Unknown P2 capture stage")
    return scope, args, name, subscription


def deployment_probe(review, template, parameters, operation, *, run=subprocess.check_output):
    scope, args, name, subscription = deployment_args(review)
    require(operation in {"validate", "what-if"}, "Only non-mutating ARM deployment probes are allowed")
    extra = ["--result-format", "FullResourcePayloads", "--no-pretty-print"] if operation == "what-if" else []
    # Invoke Azure only with private copies of the original pinned bytes.
    with tempfile.TemporaryDirectory() as work:
        arm, params = (Path(work) / name for name in ("template.json", "parameters.json"))
        arm.write_bytes(template)
        params.write_bytes(parameters)
        return run([
            "az", "deployment", scope, operation, *args, "--subscription", subscription, "--name", name,
            "--template-file", str(arm), "--parameters", "@" + str(params), "--validation-level", "Provider",
            *extra, "--only-show-errors", "-o", "json",
        ], timeout=180)


def capture_preview(review_path, review_sha, preview_path, template_path, params_path, *, run=subprocess.check_output):
    review, template, parameters = reviewed_inputs(review_path, review_sha, template_path, params_path)
    require(not preview_path.exists(), "Refusing to overwrite an existing preview")
    preview = deployment_probe(review, template, parameters, "what-if", run=run)
    receipt = verify_bytes(review, review_sha, preview, parameters)
    fd = os.open(preview_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(preview)
        file.flush()
        os.fsync(file.fileno())
    return receipt


def check_validation(path, digest, expected, stages, checked, message, *, scans=()):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "Validation receipt differs from the reviewed SHA-256")
    result = json.loads(raw)
    seen = datetime.fromisoformat(result.pop("completedAtUtc", "1970-01-01T00:00:00+00:00"))
    evidence = result.pop("evidenceSha256", {})
    names = {f"{stage}-{kind}.json" for stage in stages for kind in ("provider", "what-if")}
    names.update(f"{stage}-checkov.json" for stage in scans)
    names.add("policy-readback.json")
    require(result == expected and seen.utcoffset() == timedelta(0) and timedelta(0) <= checked - seen <= timedelta(minutes=10)
            and evidence.keys() == names, message)
    for name in sorted(names):
        require(hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == evidence[name],
                "Validation evidence differs from the reviewed SHA-256: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("review", "preview", "template", "parameters"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--capture", action="store_true", help="run only Azure What-if and save the validated preview")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        verify = capture_preview if args.capture else verify_files
        receipt = verify(args.review, args.review_sha256, args.preview, args.template, args.parameters)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"P2 preview rejected: {err}\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
