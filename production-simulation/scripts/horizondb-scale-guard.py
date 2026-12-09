"""Published with a reviewed, literal main(settings) or main_p2_wave(settings) call.

Runs independently of the loaders in Azure Automation. No Azure SDK/packages,
shell commands, passwords, webhooks or worker-supplied deletion paths are used.
"""

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ARM = "https://management.azure.com"
HORIZON_API = "2026-10-01-preview"
RESOURCE_API = "2025-04-01"
COMPUTE_API = "2026-04-01"
DISK_API = "2026-10-02"
SNAPSHOT_API = "2026-10-02"
UTC = dt.timezone.utc
MONTHLY_LIMIT_USD = 3750
P2_APPROVED_LIMIT_USD = 5250
P2_APPROVED_LIMIT_START = dt.datetime(2026, 11, 1, tzinfo=UTC)
P2_ESTIMATE_WAVE = "20261201-w01"
P2_ESTIMATE_POLICY = "december-postgresql-estimate-if-empty-v1"
P2_NEO4J44_CLEAN_WAVE = "20261202-w01"
P2_SOURCES = {"csv", "postgresql", "neo4j44", "neo4j526", "cosmos", "gremlin"}
OPERATION_ERRORS = (
    RuntimeError, urllib.error.URLError, TimeoutError, ConnectionError,
    http.client.HTTPException, KeyError, ValueError,
)


def timestamp(value):
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() != dt.timedelta(0):
        raise ValueError("UTC timestamps are required")
    return parsed


def cost_value(settings, key, limit=MONTHLY_LIMIT_USD):
    value = settings[key]
    if type(value) not in (int, float) or not 0 <= value < limit:
        raise ValueError("invalid conservative cost input: " + key)
    return value


def validate_evidence_disk(preserved, disk):
    prefix = preserved + "/providers/Microsoft.Compute/disks/"
    if not disk.lower().startswith(prefix.lower()) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", disk[len(prefix):]):
        raise ValueError("evidence must be on the excluded existing managed disk")


def settings_sha256(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate(settings):
    subscription = str(uuid.UUID(settings["subscriptionId"]))
    uuid.UUID(settings["leaseId"])
    date = settings["date"]
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("invalid campaign date")
    dt.datetime.strptime(date, "%Y%m%d")
    base = "/subscriptions/" + subscription + "/resourceGroups/"
    preserved = base + "rg-agefreighter-horizon-tiny-" + date
    disposable = base + "rg-agefreighter-horizon-scale-" + date
    clusters = [
        preserved + "/providers/Microsoft.HorizonDb/clusters/afht-" + date + "-pg" + major
        for major in ("17", "18")
    ]
    approved = {p.lower() for p in [disposable] + clusters}
    targets = settings["deleteTargets"]
    if not targets or len({p.lower() for p in targets}) != len(targets):
        raise ValueError("empty or duplicate deletion scope")
    if any(p.lower() not in approved for p in targets):
        raise ValueError("deletion scope exceeds the approved resource IDs")
    validate_evidence_disk(preserved, settings["preservedEvidenceDiskId"])
    started, deadline = timestamp(settings["startedAtUtc"]), timestamp(settings["deadlineUtc"])
    if not dt.timedelta(0) < deadline - started <= dt.timedelta(hours=24):
        raise ValueError("each enrolled execution lease must be positive and at most 24 hours")
    for key in ("baselineCostUSD", "lagReserveUSD", "deletionReserveUSD", "maxHourlyUSD"):
        cost_value(settings, key)
    if settings["maxHourlyUSD"] <= 0 or settings["lagReserveUSD"] < 100:
        raise ValueError("positive accrual and at least USD100 posting-lag reserve required")
    if settings["deletionReserveUSD"] < settings["maxHourlyUSD"] * 1.5:
        raise ValueError("at least 90 minutes of bounded cleanup cost must be reserved")
    worst = (settings["baselineCostUSD"] + settings["lagReserveUSD"]
             + settings["deletionReserveUSD"]
             + settings["maxHourlyUSD"] * (deadline - started).total_seconds() / 3600)
    if worst > MONTHLY_LIMIT_USD:
        raise ValueError("the complete lease would exceed the monthly USD3750 envelope")
    return preserved, disposable


def p2_monthly_limit(settings):
    limit = settings.get("monthlyLimitUSD", MONTHLY_LIMIT_USD)
    if type(limit) is not int or limit not in (MONTHLY_LIMIT_USD, P2_APPROVED_LIMIT_USD):
        raise ValueError("unapproved P2 monthly limit")
    if limit == P2_APPROVED_LIMIT_USD:
        started = timestamp(settings["startedAtUtc"])
        if started < P2_APPROVED_LIMIT_START or not settings["waveId"].startswith(started.strftime("%Y%m")):
            raise ValueError("the approved P2 limit requires a matching UTC billing month from November 2026")
    return limit


def next_billing_month(started):
    year, month = started.year, started.month
    return dt.datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC)


def p2_estimate_if_empty(settings):
    if "costPostingPolicy" not in settings:
        return False
    started = timestamp(settings["startedAtUtc"])
    lanes = settings["lanes"]
    jst = dt.timezone(dt.timedelta(hours=9))
    if (settings["costPostingPolicy"] != P2_ESTIMATE_POLICY or settings["waveId"] != P2_ESTIMATE_WAVE
            or started.strftime("%Y%m%d") != "20261201" or started.astimezone(jst).strftime("%Y%m%d") != "20261201"
            or settings["date"] != "20261118" or p2_monthly_limit(settings) != P2_APPROVED_LIMIT_USD
            or settings["lagReserveUSD"] < 150
            or [(lane["source"], lane["targetMajor"]) for lane in lanes] != [("postgresql", 17), ("postgresql", 18)]
            or any(timestamp(lane["deadlineUtc"]) - started != dt.timedelta(hours=16)
                   or lane["maxHourlyUSD"] < 10 or lane["deletionReserveUSD"] < 30 for lane in lanes)):
        raise ValueError("estimated cost admission is restricted to the approved December PostgreSQL pair")
    return True


def neo4j44_clean_start(started):
    jst = dt.timezone(dt.timedelta(hours=9))
    local = started.astimezone(jst)
    # Leave the observed midnight AutoStop interval outside both ends of this exact lease.
    return (local.strftime("%Y%m%d") == P2_NEO4J44_CLEAN_WAVE[:8]
            and local.replace(hour=1, minute=15, second=0, microsecond=0) <= local
            <= local.replace(hour=8, minute=45, second=0, microsecond=0))


def validate_p2_wave(settings):
    subscription = str(uuid.UUID(settings["subscriptionId"]))
    date, wave = settings["date"], settings["waveId"]
    if not re.fullmatch(r"[0-9]{8}", date) or not re.fullmatch(r"[0-9]{8}-w(?!00)[0-9]{2}", wave):
        raise ValueError("invalid campaign date or P2 wave ID")
    dt.datetime.strptime(date, "%Y%m%d")
    dt.datetime.strptime(wave[:8], "%Y%m%d")
    base = "/subscriptions/" + subscription + "/resourceGroups/"
    preserved = base + "rg-agefreighter-horizon-tiny-" + date
    disk = settings["preservedEvidenceDiskId"]
    validate_evidence_disk(preserved, disk)
    started = timestamp(settings["startedAtUtc"])
    limit = p2_monthly_limit(settings)
    budget_end = next_billing_month(started) if limit == P2_APPROVED_LIMIT_USD else None
    baseline = cost_value(settings, "baselineCostUSD", limit)
    lag = cost_value(settings, "lagReserveUSD", limit)
    lanes = settings["lanes"]
    p2_estimate_if_empty(settings)
    if not 1 <= len(lanes) <= 4 or lag < 100:
        raise ValueError("P2 requires one to four enrolled lanes and at least USD100 posting-lag reserve")
    if wave == P2_NEO4J44_CLEAN_WAVE and (
        date != "20261118" or limit != P2_APPROVED_LIMIT_USD
        or [(lane["source"], lane["targetMajor"]) for lane in lanes] != [("neo4j44", 17), ("neo4j44", 18)]
        or any(timestamp(lane["deadlineUtc"]) - started != dt.timedelta(hours=16)
               or lane["maxHourlyUSD"] != 10 or lane["deletionReserveUSD"] != 30 for lane in lanes)
    ):
        raise ValueError("guard settings do not match the approved 16-hour Neo4j 4.4 clean pair")
    if wave == P2_NEO4J44_CLEAN_WAVE and not neo4j44_clean_start(started):
        raise ValueError("Neo4j 4.4 lease must start on the approved JST date outside the observed AutoStop window")
    routes, leases = set(), set()
    enrolled = []
    worst = baseline + lag
    for lane in lanes:
        source, major = lane["source"], lane["targetMajor"]
        route = (source, major)
        lease = str(uuid.UUID(lane["leaseId"]))
        if source not in P2_SOURCES or type(major) is not int or major not in (17, 18):
            raise ValueError("unsupported P2 migration route")
        if route in routes or lease in leases:
            raise ValueError("duplicate P2 route or lease")
        routes.add(route)
        leases.add(lease)
        disposable = base + f"rg-agefreighter-horizon-p2-{wave}-{source}-pg{major}"
        if lane["deleteTargets"] != [disposable]:
            raise ValueError("P2 deletion scope must equal the enrolled route group")
        deadline = timestamp(lane["deadlineUtc"])
        duration = (deadline - started).total_seconds() / 3600
        rate = cost_value(lane, "maxHourlyUSD", limit)
        reserve = cost_value(lane, "deletionReserveUSD", limit)
        if not 0 < duration <= 24 or rate <= 0 or reserve < rate * 1.5:
            raise ValueError("P2 requires a bounded lease, positive accrual and 90 minutes of cleanup reserve")
        if budget_end is not None:
            cleanup_hours = (budget_end - deadline).total_seconds() / 3600 - 0.5
            if cleanup_hours * rate <= reserve:
                raise ValueError("lease and reserved cleanup must fit within the UTC billing month")
        worst += rate * (duration + 0.5) + reserve
        enrolled.append(({**lane, "leaseId": lease, "date": date, "waveId": wave,
                          "startedAtUtc": settings["startedAtUtc"],
                          "preservedEvidenceDiskId": disk}, disposable))
    if worst >= limit:
        raise ValueError(f"the combined P2 wave would exhaust the monthly USD{limit} envelope")
    return preserved, enrolled


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("redirect refused for an authenticated request")


def retry_delay(headers, attempt):
    delays = [2 ** attempt]
    for name, value in headers.items():
        name = name.lower()
        if name != "retry-after" and not (
            name.startswith("x-ms-ratelimit-microsoft.costmanagement-") and name.endswith("-retry-after")
        ):
            continue
        try:
            seconds = float(value)
        except ValueError:
            if name != "retry-after":
                raise ValueError("invalid Cost Management retry interval")
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                raise ValueError("Retry-After date must include a time zone")
            seconds = max(0, (retry_at - dt.datetime.now(UTC)).total_seconds())
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid ARM retry interval")
        delays.append(math.ceil(seconds))
    delay = max(delays)
    if delay > 60:
        raise RuntimeError("ARM retry interval exceeds the guard's bounded 60-second retry wait: " + str(delay))
    return delay


class Client:
    def __init__(self):
        self.http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        self.token = None
        self.expires = 0

    def authenticate(self):
        if self.token and time.time() + 120 < self.expires:
            return
        endpoint = os.environ["IDENTITY_ENDPOINT"]
        parsed = urllib.parse.urlsplit(endpoint)
        local = parsed.hostname == "localhost"
        if not local:
            address = ipaddress.ip_address(parsed.hostname)
            local = address.is_loopback or address.is_link_local
        if parsed.scheme != "http" or not local:
            raise RuntimeError("unexpected Automation identity endpoint")
        query = urllib.parse.urlencode({"resource": ARM + "/"})
        request = urllib.request.Request(
            endpoint + ("&" if parsed.query else "?") + query,
            headers={"X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"], "Metadata": "True"},
        )
        with self.http.open(request, timeout=30) as response:
            token = json.load(response)
        self.token = token["access_token"]
        self.expires = float(token["expires_on"])

    def request(self, method, path, body=None, missing_ok=False, *, retry_read_timeout=False):
        url = path if path.startswith("https://") else ARM + path
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "management.azure.com":
            raise RuntimeError("unexpected authenticated request origin")
        self.authenticate()
        retried_timeout = False
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
        if method == "POST" and parsed.path.endswith("/providers/Microsoft.CostManagement/query"):
            headers["ClientType"] = "AgefreighterHorizonQualification"
        for attempt in range(5):
            request = urllib.request.Request(
                url, method=method,
                data=None if body is None else json.dumps(body).encode(),
                headers=headers,
            )
            try:
                with self.http.open(request, timeout=60) as response:
                    raw = response.read()
                    if "X-Qualification-HTTP-Status" in response.headers:
                        del response.headers["X-Qualification-HTTP-Status"]
                    response.headers["X-Qualification-HTTP-Status"] = str(response.status)
                    return (json.loads(raw) if raw else {}), response.headers
            except urllib.error.HTTPError as error:
                if error.code == 404 and missing_ok:
                    return None, {}
                if error.code in (408, 429, 500, 502, 503, 504) and attempt < 4:
                    wait = retry_delay(error.headers, attempt)
                    error.close()
                    print(json.dumps({"retry": attempt + 1, "http": error.code, "waitSeconds": wait}), flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError("ARM HTTP " + str(error.code) + ": " + error.read().decode()) from error
            except (TimeoutError, urllib.error.URLError) as error:
                reason = error.reason if isinstance(error, urllib.error.URLError) else error
                if not retry_read_timeout or retried_timeout or attempt == 4 or not isinstance(reason, TimeoutError):
                    raise
                retried_timeout = True
                print(json.dumps({"retry": attempt + 1, "error": "read-timeout", "waitSeconds": 2}), flush=True)
                time.sleep(2)
        raise RuntimeError("ARM retry budget exhausted")

    def operation(self, method, path, body=None):
        result, headers = self.request(method, path, body, missing_ok=method == "DELETE")
        end = time.monotonic() + (2700 if method == "DELETE" else 1200)
        if method == "DELETE":
            # Verify the owned resource, without subscription-wide operation-read rights.
            while time.monotonic() < end:
                remaining, _ = self.request("GET", path, missing_ok=True)
                if remaining is None:
                    return {}
                properties = remaining.get("properties", {})
                if properties.get("provisioningState") in ("Failed", "Canceled") or properties.get("state") == "Failed":
                    raise RuntimeError("ARM resource deletion failed")
                time.sleep(10)
            raise RuntimeError("ARM deletion was not verified absent within 45 minutes")
        status_operation = headers.get("Azure-AsyncOperation")
        operation = status_operation or headers.get("Location")
        while operation:
            if time.monotonic() >= end:
                raise RuntimeError("ARM lifecycle operation exceeded 20 minutes")
            time.sleep(10)
            result, poll_headers = self.request("GET", operation)
            state = result.get("status", result.get("properties", {}).get("provisioningState"))
            if state == "Succeeded":
                break
            # Location-only polling can complete without a JSON status.
            http_status = poll_headers.get("X-Qualification-HTTP-Status")
            if not status_operation and state is None and http_status in ("200", "201", "204"):
                break
            if not status_operation and state is None and http_status == "202":
                continue
            if state not in ("Accepted", "InProgress", "Running", "Updating", "Deleting", "Creating"):
                raise RuntimeError("ARM lifecycle operation did not succeed: " + json.dumps(result))
        return result


def list_resources(client, group):
    path = group + "/resources?api-version=" + RESOURCE_API
    result = []
    while path:
        page, _ = client.request("GET", path)
        result.extend(page["value"])
        path = page.get("nextLink")
    return result


def neo4j44_os_disk(vm_id, vm, disk_id, disk, lane):
    scope, name = vm_id.rsplit("/providers/Microsoft.Compute/virtualMachines/", 1)
    if vm.get("id", "").lower() != vm_id.lower() or disk.get("id", "").lower() != disk_id.lower():
        raise RuntimeError("Neo4j OS disk readback returned a different resource")
    if (disk_id.lower() != (scope + "/providers/Microsoft.Compute/disks/" + name + "-os").lower()
            or disk.get("managedBy", "").lower() != vm_id.lower()
            or vm["properties"]["storageProfile"]["osDisk"]["managedDisk"]["id"].lower() != disk_id.lower()
            or disk["properties"]["diskSizeGB"] != 128
            or disk["properties"]["provisioningState"] != "Succeeded"
            or vm["location"] != "japaneast" or disk["location"] != "japaneast"
            or vm["tags"]["qualificationLease"] != lane["leaseId"]):
        raise RuntimeError("not the exact original Neo4j 128 GiB OS disk")
    return str(uuid.UUID(vm["properties"]["vmId"])), str(uuid.UUID(disk["properties"]["uniqueId"]))


def preserve_worker_evidence(client, settings, preserved, disposable):
    disk, _ = client.request(
        "GET", settings["preservedEvidenceDiskId"] + "?api-version=" + DISK_API
    )
    if disk["properties"]["provisioningState"] != "Succeeded":
        raise RuntimeError("excluded evidence disk is not durably available")
    if not any(t.lower() == disposable.lower() for t in settings["deleteTargets"]):
        return []
    group, _ = client.request("GET", disposable + "?api-version=" + RESOURCE_API, missing_ok=True)
    if group is None:
        return []
    if group.get("tags", {}).get("campaign") != "afhs-" + settings["date"]:
        raise RuntimeError("disposable group ownership differs")
    if group.get("tags", {}).get("qualificationLease") != settings["leaseId"]:
        raise RuntimeError("disposable group belongs to a different execution lease")
    if "waveId" in settings:
        verify_p2_group(group, settings)
    exact_neo4j = settings.get("waveId") == P2_NEO4J44_CLEAN_WAVE and settings.get("source") == "neo4j44"
    if exact_neo4j:
        vm_prefix = disposable + "/providers/Microsoft.Compute/virtualMachines/"
        loader = f"afhp2-{P2_NEO4J44_CLEAN_WAVE}-neo4j44-pg{settings['targetMajor']}"
        allowed_vms = {(vm_prefix + name).lower(): vm_prefix + name for name in (loader, loader + "-source")}
    workers = []
    for resource in list_resources(client, disposable):
        if resource["type"].lower() != "microsoft.compute/virtualmachines":
            continue
        vm_id = resource["id"]
        if exact_neo4j:
            if vm_id.lower() not in allowed_vms:
                raise RuntimeError("unexpected VM in the approved Neo4j clean lane")
            vm_id = allowed_vms.pop(vm_id.lower())
        vm, _ = client.request("GET", vm_id + "?api-version=" + COMPUTE_API)
        tags = vm.get("tags", {})
        if tags.get("campaign") != "afhs-" + settings["date"] or tags.get("qualificationLease") != settings["leaseId"]:
            raise RuntimeError("worker ownership or execution lease differs")
        os_disk = vm["properties"]["storageProfile"]["osDisk"]
        if os_disk.get("diffDiskSettings", {}).get("option") == "Local":
            raise RuntimeError("worker evidence cannot be on an ephemeral OS disk")
        disk_id = os_disk["managedDisk"]["id"]
        if not disk_id.lower().startswith(disposable.lower() + "/providers/microsoft.compute/disks/"):
            raise RuntimeError("worker OS disk is outside the disposable owned group")
        disk, _ = client.request("GET", disk_id + "?api-version=" + DISK_API)
        if disk["properties"]["diskSizeGB"] > 128:
            raise RuntimeError("worker evidence snapshot exceeds the reviewed 128GiB bound")
        physical_id = neo4j44_os_disk(vm_id, vm, disk_id, disk, settings)[1] if exact_neo4j else None
        workers.append((vm_id, disk_id, physical_id))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda item: deallocate_worker(client, item[0]), workers))
        snapshots = list(pool.map(
            lambda item: preserve_snapshot(client, settings, preserved, item[1], item[2]), workers
        ))
    return snapshots


def deallocate_worker(client, vm_id):
    status_path = vm_id + "/instanceView?api-version=" + COMPUTE_API

    def deallocated():
        instance, _ = client.request("GET", status_path)
        return any(s["code"] == "PowerState/deallocated" for s in instance["statuses"])

    requested = not deallocated()
    if requested:
        # Poll the scoped VM instead of requiring a subscription-level operation read.
        client.request("POST", vm_id + "/deallocate?api-version=" + COMPUTE_API, {})
        end = time.monotonic() + 1200
        while not deallocated():
            if time.monotonic() >= end:
                raise RuntimeError("worker deallocation was not verified within 20 minutes")
            time.sleep(10)
    print(json.dumps({"deallocatedWorker": vm_id, "requestedDeallocation": requested}), flush=True)


def preserve_snapshot(client, settings, preserved, disk_id, physical_id=None):
    suffix = hashlib.sha256((settings["startedAtUtc"] + disk_id.lower()).encode()).hexdigest()[:16]
    snapshot_id = preserved + "/providers/Microsoft.Compute/snapshots/afhs-" + settings["date"] + "-" + suffix
    path = snapshot_id + "?api-version=" + SNAPSHOT_API
    snapshot, _ = client.request("GET", path, missing_ok=True)
    if snapshot is None:
        client.request("PUT", path, {
            "location": "japaneast", "sku": {"name": "Standard_LRS"},
            "tags": {"application": "agefreighter", "campaign": "afhs-" + settings["date"], "retain": "evidence"},
            "properties": {
                "creationData": {"createOption": "Copy", "sourceResourceId": disk_id},
                "incremental": True, "networkAccessPolicy": "DenyAll", "publicNetworkAccess": "Disabled",
            },
        })
    end = time.monotonic() + 1200
    while True:
        snapshot, _ = client.request("GET", path)
        props = snapshot["properties"]
        state = props["provisioningState"]
        if state == "Succeeded":
            break
        if state in ("Failed", "Canceled") or time.monotonic() >= end:
            raise RuntimeError("external evidence snapshot did not succeed")
        time.sleep(10)
    if (props["creationData"]["sourceResourceId"].lower() != disk_id.lower()
            or props["incremental"] is not True or props["networkAccessPolicy"] != "DenyAll"
            or props["publicNetworkAccess"] != "Disabled" or snapshot["sku"]["name"] != "Standard_LRS"):
        raise RuntimeError("external evidence snapshot identity or privacy differs")
    result = {"id": snapshot_id, "sourceDiskId": disk_id, "state": "Succeeded"}
    if physical_id is not None:
        original = props["creationData"].get("sourceUniqueId")
        if not isinstance(original, str) or original.lower() != physical_id:
            raise RuntimeError("snapshot does not preserve the admitted physical Neo4j OS disk")
        result["sourceUniqueId"] = physical_id
    print(json.dumps({"preservedEvidenceSnapshot": result}), flush=True)
    return result


def reported_cost(client, settings):
    result, headers = client.request(
        "POST", "/subscriptions/" + settings["subscriptionId"]
        + "/providers/Microsoft.CostManagement/query?api-version=2025-03-01",
        {"type": "ActualCost", "timeframe": "MonthToDate",
         "dataset": {"granularity": "None", "aggregation": {"cost": {"name": "PreTaxCost", "function": "Sum"}}}},
        retry_read_timeout=True,
    )
    try:
        properties = result["properties"]
        columns = [c["name"] for c in properties["columns"]]
        if settings.get("costPostingPolicy") == P2_ESTIMATE_POLICY:
            prefix = f"subscriptions/{settings['subscriptionId']}/providers/microsoft.costmanagement/query"
            if (headers.get("X-Qualification-HTTP-Status") != "200"
                    or not re.fullmatch(r"/?" + re.escape(prefix) + r"/[^/]+", result["id"].lower())
                    or len(columns) != 2 or set(columns) != {"Currency", "PreTaxCost"}
                    or any(response.get(key) for response in (result, properties)
                           for key in ("error", "nextLink", "@odata.nextLink"))):
                raise ValueError("invalid or incomplete monthly cost response")
            if properties["rows"] == [] and p2_estimate_if_empty(settings):
                return None
        row, = properties["rows"]
        if settings.get("costPostingPolicy") == P2_ESTIMATE_POLICY and (not isinstance(row, list) or len(row) != 2):
            raise ValueError("unexpected monthly cost row shape")
        currency, cost = row[columns.index("Currency")], row[columns.index("PreTaxCost")]
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError("expected one month-to-date cost row with Currency and PreTaxCost") from error
    if currency != "USD" or type(cost) not in (float, int) or not 0 <= cost < math.inf:
        raise ValueError("the reported month-to-date cost must be a finite nonnegative number")
    return cost


def main(settings):
    preserved, disposable = validate(settings)
    digest = settings_sha256(settings)
    print(json.dumps({"guardConfigSha256": digest, "enrolledDeletionScopes": settings["deleteTargets"],
                      "deadlineUtc": settings["deadlineUtc"]}), flush=True)
    client = Client()
    now = dt.datetime.now(UTC)
    accrued = max(0, (now - timestamp(settings["startedAtUtc"])).total_seconds()) / 3600 * settings["maxHourlyUSD"]
    reason = "deadline" if now >= timestamp(settings["deadlineUtc"]) else None
    if reason:
        print(json.dumps({"deadlineUtc": settings["deadlineUtc"], "decision": reason}), flush=True)
    else:
        try:
            reported = reported_cost(client, settings)
            conservative = max(reported, settings["baselineCostUSD"] + accrued) + settings["lagReserveUSD"]
            if conservative + settings["deletionReserveUSD"] + settings["maxHourlyUSD"] / 2 >= MONTHLY_LIMIT_USD:
                reason = "budget"
            print(json.dumps({"reportedMtdUSD": reported, "conservativeMtdUSD": conservative,
                              "deadlineUtc": settings["deadlineUtc"], "decision": reason or "retain"}), flush=True)
        except OPERATION_ERRORS as error:
            print(json.dumps({"costMonitoringError": str(error)}), flush=True)
            reason = "budget-monitor-unavailable"
    if not reason:
        return
    retire_targets(client, settings, preserved, disposable, reason)


def retire_targets(client, settings, preserved, disposable, reason):
    preserve_worker_evidence(client, settings, preserved, disposable)
    failures = []
    for target in settings["deleteTargets"]:
        api = RESOURCE_API if target.lower() == disposable.lower() else HORIZON_API
        try:
            resource, _ = client.request("GET", target + "?api-version=" + api, missing_ok=True)
            if resource is None:
                print(json.dumps({"deleted": target, "verifiedAbsent": True, "alreadyAbsent": True}), flush=True)
                continue
            if resource.get("tags", {}).get("qualificationLease") != settings["leaseId"]:
                raise RuntimeError("resource belongs to a different execution lease")
            if "waveId" in settings:
                verify_p2_group(resource, settings)
            if target.lower() != disposable.lower():
                tags = resource.get("tags", {})
                if tags.get("application") != "agefreighter" or tags.get("run") != "afht-" + settings["date"]:
                    raise RuntimeError("reused HorizonDB cluster ownership differs")
            print(json.dumps({"action": "delete", "reason": reason, "resourceId": target}), flush=True)
            client.operation("DELETE", target + "?api-version=" + api)
            remaining, _ = client.request("GET", target + "?api-version=" + api, missing_ok=True)
            if remaining is not None:
                raise RuntimeError("deletion has not been verified by a final 404")
            print(json.dumps({"deleted": target, "verifiedAbsent": True}), flush=True)
        except OPERATION_ERRORS as error:
            failures.append({"resourceId": target, "error": str(error)})
    if failures:
        raise RuntimeError("incomplete scoped cleanup: " + json.dumps(failures))


def verify_p2_group(resource, lane):
    tags = resource.get("tags", {})
    expected = {"application": "agefreighter", "campaign": "afhs-" + lane["date"], "phase": "p2",
                "source": lane["source"], "targetMajor": str(lane["targetMajor"]), "waveId": lane["waveId"]}
    if any(tags.get(key) != value for key, value in expected.items()):
        raise RuntimeError("resource group does not identify the enrolled P2 route")


def main_p2_wave(settings):
    preserved, enrolled = validate_p2_wave(settings)
    limit = p2_monthly_limit(settings)
    digest = settings_sha256(settings)
    print(json.dumps({"guardConfigSha256": digest,
                      "waveId": settings["waveId"],
                      "enrolledDeletionScopes": [scope for _, scope in enrolled]}), flush=True)
    now = dt.datetime.now(UTC)
    started = timestamp(settings["startedAtUtc"])
    if now < started:
        raise ValueError("P2 wave has not started")
    retire_all = None
    if any(now < timestamp(lane["deadlineUtc"]) for lane, _ in enrolled):
        try:
            reported = reported_cost(Client(), settings)
            hourly = sum(lane["maxHourlyUSD"] for lane, _ in enrolled)
            reserves = settings["lagReserveUSD"] + sum(lane["deletionReserveUSD"] for lane, _ in enrolled)
            accrued = (now - started).total_seconds() / 3600 * hourly
            # Subscription postings may reflect other activity without yet including this wave.
            baseline = settings["baselineCostUSD"]
            conservative = (baseline if reported is None else max(reported, baseline)) + accrued + reserves + hourly / 2
            if conservative >= limit:
                retire_all = "budget"
            costs = {"reportedMtdUSD": reported, "conservativeMtdUSD": conservative}
            if reported is None:
                costs["costBasis"] = "estimate-no-posted-rows"
            if limit != MONTHLY_LIMIT_USD:
                costs["monthlyLimitUSD"] = limit
            print(json.dumps(costs), flush=True)
        except OPERATION_ERRORS as error:
            print(json.dumps({"costMonitoringError": str(error)}), flush=True)
            retire_all = "budget-monitor-unavailable"
        now = dt.datetime.now(UTC)

    def retire_lane(enrollment):
        lane, scope = enrollment
        reason = "deadline" if now >= timestamp(lane["deadlineUtc"]) else retire_all
        print(json.dumps({"scope": scope, "leaseId": lane["leaseId"],
                          "decision": reason or "retain"}), flush=True)
        if reason:
            try:
                retire_targets(Client(), lane, preserved, scope, reason)
            except OPERATION_ERRORS as error:
                return {"resourceId": scope, "error": str(error)}
        return None

    with ThreadPoolExecutor(max_workers=len(enrolled)) as pool:
        failures = [failure for failure in pool.map(retire_lane, enrolled) if failure is not None]
    if failures:
        raise RuntimeError("incomplete P2 retirement: " + json.dumps(failures))
