#!/usr/bin/env python3
"""Prepare or verify the exact private Neo4j writers, without changing Azure or guest state."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare-horizondb-p2-neo4j44-enrollment.py"))
automation = runpy.run_path(str(HERE / "horizondb-p2-postgresql-guard-readback.py"))
guard = prep["guard"]
require, pinned, sha = (prep[name] for name in ("require", "pinned", "sha"))
transport = automation["_transport"]
NETWORK_API = "2024-07-01"
TINY = ipaddress.IPv4Network("10.86.1.0/24")
READY = "agefreighter-horizondb-p2-neo4j44-writer-control-v1"


def resource(read, path, api):
    body = read(path, api)
    require(body["id"].lower() == path.lower(), "ARM returned a different writer resource")
    return body


def original_group(lane, scope, read):
    group = resource(read, scope, guard["RESOURCE_API"])
    guard["verify_p2_group"](group, lane)
    require(group["location"] == "japaneast" and group["tags"]["qualificationLease"] == lane["leaseId"]
            and group["properties"]["provisioningState"] == "Succeeded"
            and not any(k.lower() == "costcontrol" for k in group["tags"]), "writer group lease changed")


def loader_identity(lane, scope, name, read):
    vm = scope + "/providers/Microsoft.Compute/virtualMachines/" + name
    identity = scope + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/" + name
    machine = resource(read, vm, guard["COMPUTE_API"])
    loader = resource(read, identity, "2024-11-30")
    identities = machine["identity"]
    verify_uuid = prep["preview"]["is_uuid"]
    properties = loader["properties"]
    require(machine["location"] == loader["location"] == "japaneast"
            and machine["tags"]["qualificationLease"] == loader["tags"]["qualificationLease"] == lane["leaseId"]
            and machine["properties"]["provisioningState"] == "Succeeded"
            and identities["type"] == "UserAssigned" and {key.lower() for key in identities["userAssignedIdentities"]} == {identity.lower()}
            and verify_uuid(machine["properties"]["vmId"])
            and all(verify_uuid(properties[k]) for k in ("clientId", "principalId", "tenantId")),
            "expected one original lane loader identity")
    return {"loaderId": vm, "loaderVmId": machine["properties"]["vmId"], "identityId": identity,
            "identityClientId": properties["clientId"], "identityPrincipalId": properties["principalId"],
            "tenantId": properties["tenantId"]}


def paired_writers(state, plan, lanes, read, now):
    settings = plan["settings"]
    artifacts = plan["artifactSha256"]
    pinned(state / "wave.arm.json", artifacts["wave.arm.json"])
    params = pinned(state / "writers.parameters.json", artifacts["writers.parameters.json"])
    expected = {
        "source": "neo4j44", "stage": "writers", "wave": prep["WAVE"], "allowApprovedNatFallback": False,
        "postgresqlAutoStopException": False, "fallbackShutdownTime": guard["timestamp"](lanes[0][0]["deadlineUtc"]).strftime("%H%M"),
        **{f"pg{lane['targetMajor']}LeaseId": lane["leaseId"] for lane, _ in lanes},
    }
    values = json.loads(params)["parameters"]
    require(prep["preview"]["matches"](values, {key: {"value": value} for key, value in expected.items()}),
            "writer parameters differ from the original private pair")
    sub = "/subscriptions/" + settings["subscriptionId"]
    workers = f"{sub}/providers/Microsoft.Resources/deployments/p2-{prep['WAVE']}-neo4j44-workers"
    deployed = resource(read, workers, guard["RESOURCE_API"])["properties"]
    require(deployed["provisioningState"] == "Succeeded"
            and guard["timestamp"](settings["startedAtUtc"]) <= guard["timestamp"](deployed["timestamp"]) <= now(),
            "paired worker deployment has not succeeded in the original window")

    def inspect(pair):
        lane, scope = pair
        original_group(lane, scope, read)
        major = lane["targetMajor"]
        name = f"afhp2-{prep['WAVE']}-neo4j44-pg{major}"
        loader = loader_identity(lane, scope, name, read)
        horizon = scope + "/providers/Microsoft.HorizonDb/"
        network = scope + "/providers/Microsoft.Network/"
        absent = {
            horizon + "clusters/" + name: guard["HORIZON_API"],
            horizon + "parameterGroups/" + name + "-age": guard["HORIZON_API"],
            network + "privateEndpoints/" + name + "-pe": NETWORK_API,
            network + "networkInterfaces/" + name + "-pe-nic": NETWORK_API,
        }
        require(all(read(path, api, missing=True) is None for path, api in absent.items()),
                f"PG{major}: a writer or private endpoint already exists; reconcile instead of replaying")
        ids = prep["inventory_ids"](scope, read(scope + "/resources", guard["RESOURCE_API"]))
        current = {rid.lower() for rid in ids}
        require({loader["loaderId"].lower(), loader["identityId"].lower()} <= current
                and not any(rid.startswith(horizon.lower()) for rid in current)
                and current.isdisjoint(path.lower() for path in absent),
                f"PG{major}: writer inventory differs from the original empty writer stage")
        return ({**loader, "major": major, "leaseId": lane["leaseId"]}, [scope, *ids])

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(inspect, lanes))
    identities, inventories = zip(*rows, strict=True)
    require(all(len({loader[key] for loader in identities}) == 2 for key in ("loaderVmId", "identityPrincipalId", "identityClientId"))
            and len({loader["tenantId"] for loader in identities}) == 1, "paired writers require distinct loaders and identities in one tenant")
    bindings = [{"major": p["major"], "lease_id": p["leaseId"], "loader_principal": p["identityPrincipalId"]} for p in identities]
    ignored = [rid for inventory in inventories for rid in inventory]
    return {**prep["preview_review"](plan, "writers", "wave.arm.json", params, bindings, ignored),
            "workerDeploymentId": workers, "loaderIdentities": identities}


def canonical_host(cluster, name, read):
    endpoints = read(cluster + "/endpoints", guard["HORIZON_API"])
    hosts = [row["properties"]["fullyQualifiedDomainName"] for row in endpoints["value"]
             if row["properties"]["scope"] == "Cluster" and row["properties"]["role"] == "ReadWrite"]
    require(not (endpoints.get("nextLink") or endpoints.get("@odata.nextLink")) and len(hosts) == 1
            and re.fullmatch(re.escape(name) + r"\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com", hosts[0]),
            "expected one exact cluster read-write FQDN")
    return hosts[0]


def writer_link(retained, lane, scope, read, *, preparing=False):
    major = lane["targetMajor"]
    name = f"afhp2-{prep['WAVE']}-neo4j44-pg{major}"
    cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + name
    pool = cluster + "/pools/writer"
    network = scope + "/providers/Microsoft.Network"
    endpoint = network + "/privateEndpoints/" + name + "-pe"
    nic = network + "/networkInterfaces/" + name + "-pe-nic"
    subnet = retained + "/providers/Microsoft.Network/virtualNetworks/afht-20261118-vnet/subnets/tiny"

    body = resource(read, cluster, guard["HORIZON_API"])
    properties = body["properties"]
    require(body["tags"]["qualificationLease"] == lane["leaseId"]
            and properties["postgreSqlVersion"] == str(major)
            and properties["network"]["publicAccess"] == "Disabled"
            and properties["provisioningState"] == "Succeeded",
            "expected the original writer with public access disabled")
    require(resource(read, pool, guard["HORIZON_API"])["properties"]["state"] == "Ready",
            "the original writer pool is not ready")
    if preparing:
        original_group(lane, scope, read)
        require(read(endpoint, NETWORK_API, missing=True) is None and read(nic, NETWORK_API, missing=True) is None,
                "writer private endpoint or its NIC already exists")
        tiny = resource(read, subnet, NETWORK_API)["properties"]
        require(tiny["provisioningState"] == "Succeeded" and tiny["addressPrefix"] == str(TINY)
                and tiny["privateEndpointNetworkPolicies"] == "Disabled", "retained writer-link subnet differs")
        ids = prep["inventory_ids"](scope, read(scope + "/resources", guard["RESOURCE_API"]))
        current = {rid.lower() for rid in ids}
        require(cluster.lower() in current and current.isdisjoint((endpoint.lower(), nic.lower())),
                "writer-link inventory lacks the cluster or includes an existing endpoint or NIC")
        return [scope, *ids]

    body = resource(read, endpoint, NETWORK_API)
    pe = body["properties"]
    links = pe["privateLinkServiceConnections"]
    require(body["tags"]["qualificationLease"] == lane["leaseId"] and pe["provisioningState"] == "Succeeded"
            and pe["subnet"]["id"].lower() == subnet.lower() and not pe.get("manualPrivateLinkServiceConnections")
            and [row["id"].lower() for row in pe["networkInterfaces"]] == [nic.lower()] and len(links) == 1,
            "private endpoint differs from the original lane and subnet")
    link = links[0]["properties"]
    require(link["privateLinkServiceId"].lower() == cluster.lower() and link["groupIds"] == [name]
            and link["privateLinkServiceConnectionState"]["status"] == "Approved",
            "private endpoint is not approved for this cluster's read-write subresource")
    interface = resource(read, nic, NETWORK_API)["properties"]
    configs = interface["ipConfigurations"]
    require(interface["provisioningState"] == "Succeeded" and interface["privateEndpoint"]["id"].lower() == endpoint.lower()
            and len(configs) == 1, "private endpoint network interface differs")
    config = configs[0]["properties"]
    address = ipaddress.IPv4Address(config["privateIPAddress"])
    require(config["subnet"]["id"].lower() == subnet.lower() and not config.get("publicIPAddress")
            and TINY.network_address + 4 <= address < TINY.broadcast_address,
            "writer does not have a usable private address in the exact subnet")
    return {"leaseId": lane["leaseId"], "major": major, "writerId": cluster, "writerHost": canonical_host(cluster, name, read),
            "privateEndpointId": endpoint, "privateEndpointNicId": nic, "writerPrivateIPv4": str(address)}


def writer_configuration(lane, scope, cluster, read, phase):
    major = lane["targetMajor"]
    name = cluster.rsplit("/", 1)[1]
    horizon = guard["HORIZON_API"]
    age = scope + "/providers/Microsoft.HorizonDb/parameterGroups/" + name + "-age"

    def items(path):
        body = read(path, horizon)
        require(not (body.get("nextLink") or body.get("@odata.nextLink")), "writer configuration list is incomplete")
        return body["value"]

    loader = loader_identity(lane, scope, name, read)
    pool = cluster + "/pools/writer"
    pg = resource(read, age, horizon)
    requested = {"azure.extensions": "age", "shared_preload_libraries": "age"}
    params = [(param["name"], param["value"]) for param in pg["properties"]["parameters"] if param["name"] in requested]
    require(pg["tags"]["qualificationLease"] == lane["leaseId"] and pg["location"] == "japaneast"
            and pg["properties"]["provisioningState"] == "Succeeded" and pg["properties"]["postgreSqlVersion"] == str(major)
            and len(params) == len(requested) and dict(params) == requested,
            "original writer AGE parameter group differs")
    require([row["id"].lower() for row in items(cluster + "/pools")] == [pool.lower()]
            and items(pool + "/firewallRules") == [], "writer has another pool or a public firewall rule")
    pool_properties = resource(read, pool, horizon)["properties"]
    root = scope.split("/resourceGroups/", 1)[0]
    parameter = (f"{root}/providers/Microsoft.HorizonDb/locations/japaneast/parameterGroups/default_pg{major}"
                 if phase == "default" else age)
    require(pool_properties["state"] == "Ready" and pool_properties["nodeCount"] == 1
            and pool_properties["highAvailability"]["mode"] == "Disabled"
            and pool_properties["parameterGroup"]["parameterGroupResourceId"].lower() == parameter.lower()
            and pool_properties["parameterGroup"]["applyMethod"] == "Immediate",
            "writer pool is not ready with its expected parameter group")
    for auth, state, allowed in (("microsoftEntra", "Enabled", ("Succeeded",)), ("passwordMethod", "Disabled", ("Succeeded", None))):
        p = resource(read, cluster + "/authentications/" + auth, horizon)["properties"]
        require(p["state"] == state and p.get("provisioningState") in allowed, "writer authentication is not Entra-only")
    path = cluster + "/microsoftEntraAdministrators"
    admins = items(path)
    if phase == "admin":
        expected = {"tenantId": loader["tenantId"], "objectId": loader["identityPrincipalId"], "principalName": name,
                    "principalType": "ServicePrincipal", "provisioningState": "Succeeded"}
        require(len(admins) == 1 and admins[0]["id"].lower() == (path + "/" + loader["identityPrincipalId"]).lower()
                and all(admins[0]["properties"].get(key) == value for key, value in expected.items()),
                "writer administrator is not the sole original loader identity")
    else:
        require(admins == [], "private writer already has a Microsoft Entra administrator")
    return loader, pool, age, pool_properties.get("computeModel")


def configured_writer(lane, scope, proof, read):
    loader, *_ = writer_configuration(lane, scope, proof["writerId"], read, "admin")
    return {key: value for key, value in loader.items() if key != "identityId"}


def writer_state(lane, scope, read, phase):
    original_group(lane, scope, read)
    major = lane["targetMajor"]
    name = f"afhp2-{prep['WAVE']}-neo4j44-pg{major}"
    cluster = scope + "/providers/Microsoft.HorizonDb/clusters/" + name
    body = resource(read, cluster, guard["HORIZON_API"])
    p = body["properties"]
    require(body["location"] == "japaneast" and body["tags"]["qualificationLease"] == lane["leaseId"]
            and p["provisioningState"] == "Succeeded" and p["postgreSqlVersion"] == str(major)
            and p["network"]["publicAccess"] == "Disabled"
            and p["backup"]["geoRedundancy"] == "Disabled" and p["backup"]["retentionDays"] == 7,
            "new writer is not the original private Japan East cluster")
    loader, pool, age, model = writer_configuration(lane, scope, cluster, read, phase)
    root = scope.split("/resourceGroups/", 1)[0]
    role_id, expected = prep["preview"]["role"](cluster, loader["identityId"], "horizon-p2-monitoring-reader",
                                                root, prep["preview"]["METRICS_ROLE"])
    role = resource(read, role_id, "2022-04-01")["properties"]
    require(role["scope"].lower() == cluster.lower() and role["principalId"] == loader["identityPrincipalId"]
            and role["roleDefinitionId"].lower() == expected["properties"]["roleDefinitionId"].lower()
            and prep["preview"]["matches"](model, {"type": "Provisioned", "computeProcessor": "Intel",
                                                 "computeGeneration": 1, "vCores": 8}),
            "writer compute or Monitoring Reader does not match the original loader")
    return {**loader, "major": major, "leaseId": lane["leaseId"], "writerId": cluster, "writerPoolId": pool,
            "ageParameterGroupId": age, "writerHost": canonical_host(cluster, name, read), "monitoringRoleId": role_id}


def initial_writer(lane, scope, read, *, endpoint_absent=True):
    initial = writer_state(lane, scope, read, "default")
    if endpoint_absent:
        name = initial["writerId"].rsplit("/", 1)[1]
        network = scope + "/providers/Microsoft.Network/"
        require(read(network + "privateEndpoints/" + name + "-pe", NETWORK_API, missing=True) is None
                and read(network + "networkInterfaces/" + name + "-pe-nic", NETWORK_API, missing=True) is None,
                "private endpoint or its NIC already exists before paired writer verification")
    return initial


def handoff_reader(check, *, cutoff=None):
    def read(path, api, *, missing=False):
        body = check.get(path, api, cutoff=cutoff)
        require(body is not None or missing, "missing original writer resource: " + path)
        return body
    return read


def verify(state, prepared_sha, major, *, enrollment_sha=None, workers_sha=None, writers_sha=None, preparing=False, now=automation["_utc"],
           request=transport["command_request"], read_token=transport["read_arm_token"], guard_get=automation["_get"]):
    plan = json.loads(pinned(state / "prepared.json", prepared_sha))
    require(plan["format"] == "agefreighter-horizondb-p2-neo4j44-prepared-v1" and plan["live"] is False
            and plan["source"] == "neo4j44", "expected the sealed offline enrollment plan")
    pinned(Path(__file__), plan["writerLinkVerifierSha256"])
    settings = plan["settings"]
    paired = major is None and preparing
    require(settings["waveId"] == prep["WAVE"] and (paired or type(major) is int and major in (17, 18)),
            "not the approved Neo4j clean wave or lane")
    retained, lanes = guard["validate_p2_wave"](settings)
    started = guard["timestamp"](settings["startedAtUtc"])
    deadline, = {guard["timestamp"](lane["deadlineUtc"]) for lane, _ in lanes}
    last_prelaunch = deadline - prep["CLEAN_RUNWAY"]
    current = now()
    cutoff = min(current + timedelta(minutes=2), last_prelaunch)
    require(guard["timestamp"](plan["lastPrelaunchUtc"]) == last_prelaunch and started <= current < cutoff,
            "writer readback is outside the approved prelaunch runway")
    require(not preparing or enrollment_sha is not None, "writer review requires original live enrollment")
    require(paired == (workers_sha is not None), "paired writer review requires the pinned worker verification")
    require((preparing and not paired) == (writers_sha is not None),
            "endpoint review requires the pinned paired private writer placement")
    live_raw = pinned(state / "live-enrollment.json", enrollment_sha) if enrollment_sha is not None else None
    if live_raw is not None:
        live = json.loads(live_raw)
        require(live["format"] == "agefreighter-horizondb-p2-neo4j44-live-enrollment-v1" and live["live"] is True
                and live["preparedSha256"] == prepared_sha and live["settings"] == settings
                and live["guard"]["guardConfigSha256"] == guard["settings_sha256"](settings)
                and started <= guard["timestamp"](live["checkedAtUtc"]) <= current,
                "configured writer verification requires original live enrollment")
    token, expires = read_token(settings["subscriptionId"], min(8, (cutoff - current).total_seconds()))
    require(expires > cutoff, "ARM token cannot cover the writer-link readback")

    def read(path, api, *, missing=False):
        body = transport["point_read"](request, token, path + "?api-version=" + api, cutoff, now=now)
        require(body is not None or missing, "missing writer resource: " + path)
        return body

    if paired:
        workers = prep["worker_receipt"](state, workers_sha, prepared_sha, enrollment_sha, settings["waveId"],
                                         guard["timestamp"](live["checkedAtUtc"]), current)
        review = paired_writers(state, plan, lanes, read, now)
        require(workers["workersDeploymentId"] == review["workerDeploymentId"]
                and len(workers["lanes"]) == len(lanes)
                and all(all(saved[key] == value for key, value in live.items())
                        for saved, live in zip(workers["lanes"], review["loaderIdentities"], strict=True)),
                "writer review does not use the original verified workers")
        gate = automation["GuardReadback"](
            live_raw, enrollment_sha, plan["approvedProjectedMtdUSD"], source="neo4j44", now=now,
            read_token=lambda sub, _seconds: (token, expires) if sub == settings["subscriptionId"] else ("", current),
            get=guard_get,
        )
        witness = SimpleNamespace(loader=review["loaderIdentities"][0]["loaderId"], start=started, deadline=deadline,
                                  lease_id=lanes[0][0]["leaseId"], guard_sha=guard["settings_sha256"](settings))
        retain = gate(witness, deadline - cutoff)
        require(now() < cutoff, "writer readback cutoff expired")
        return {**review, "latestScheduledRetain": retain, "preparedSha256": prepared_sha, "workersVerifiedSha256": workers_sha,
                "enrollmentSha256": enrollment_sha, "observedAtUtc": now().isoformat()}
    lane, scope = next((lane, scope) for lane, scope in lanes if lane["targetMajor"] == major)
    if preparing:
        filename = f"writer-link-pg{major}.parameters.json"
        template = "writer-link.arm.json"
        pinned(state / template, plan["artifactSha256"][template])
        params = pinned(state / filename, plan["artifactSha256"][filename])
        require(json.loads(params) == prep["common"]["parameters"]({"major": str(major), "leaseId": lane["leaseId"]}),
                "writer-link parameters differ from the original lane")
        writers = prep["writer_receipt"](state, writers_sha, prepared_sha, enrollment_sha,
                                         guard["timestamp"](live["checkedAtUtc"]), current)
        ignored = writer_link(retained, lane, scope, read, preparing=True)
        require(initial_writer(lane, scope, read) == writers["lanes"][major - 17],
                "writer or loader changed since paired placement")
        bindings = [{"major": major, "lease_id": lane["leaseId"]}]
        return {**prep["preview_review"](plan, "writer-link", template, params, bindings, ignored),
                "preparedSha256": prepared_sha, "enrollmentSha256": enrollment_sha,
                "writersVerifiedSha256": writers_sha, "observedAtUtc": now().isoformat()}
    proof = writer_link(retained, lane, scope, read)
    return {**proof, "format": "agefreighter-horizondb-p2-neo4j44-writer-link-v1",
            "preparedSha256": prepared_sha, "observedAtUtc": now().isoformat(), "sqlReady": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--major", type=int, choices=(17, 18))
    parser.add_argument("--enrollment-sha256", help="pin the original enrollment for review")
    parser.add_argument("--workers-verified-sha256", help="pin independent worker verification for paired writer review")
    parser.add_argument("--writers-verified-sha256", help="pin paired private writer placement for endpoint review")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-review", action="store_true", help="write the exact private endpoint What-if review, without deploying")
    mode.add_argument("--prepare-writers", action="store_true", help="write the paired private writers What-if review, without deploying")
    args = parser.parse_args()
    if (args.major is None) != args.prepare_writers:
        parser.error("--major is required except when preparing the paired writers")
    preparing = args.prepare_review or args.prepare_writers
    if preparing and not args.enrollment_sha256:
        parser.error("review preparation requires --enrollment-sha256")
    if args.prepare_writers != bool(args.workers_verified_sha256):
        parser.error("--workers-verified-sha256 is required only with --prepare-writers")
    if args.prepare_review != bool(args.writers_verified_sha256):
        parser.error("--writers-verified-sha256 is required only with --prepare-review")
    try:
        if preparing:
            state = args.state
            require(state.is_absolute() and state == state.resolve(strict=True) and state.is_dir()
                    and state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o777 == 0o700,
                    "review state must be private and operator-owned")
            path = state / ("writers.review.json" if args.prepare_writers else f"writer-link-pg{args.major}.review.json")
            require(not os.path.lexists(path), "preserve the existing writer review")
        result = verify(args.state, args.prepared_sha256, args.major,
                        enrollment_sha=args.enrollment_sha256, workers_sha=args.workers_verified_sha256,
                        writers_sha=args.writers_verified_sha256, preparing=preparing)
        if preparing:
            raw = prep["json_bytes"](result)
            prep["write_new"](path, raw)
            print(sha(raw))
        else:
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 writer-link verification: {error}\n")


if __name__ == "__main__":
    main()
