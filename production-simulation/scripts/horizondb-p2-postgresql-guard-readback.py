"""Verify an approved P2 wave's live Automation guard using only GETs."""

from contextlib import closing
from datetime import timedelta
from decimal import Decimal
import hashlib
import http.client
import json
from pathlib import Path
import runpy
import time
from urllib.parse import urlencode
import uuid


_here = Path(__file__).parent
_guard = runpy.run_path(str(_here / "horizondb-scale-guard.py"))
_transport = runpy.run_path(str(_here / "horizondb-p2-postgresql-marker-transport.py"))
_utc = _transport["utc"]
_at = _guard["timestamp"]
_api = "?api-version=2024-10-23"
_pending = {"New", "Activating", "Queued", "Running", "Resuming", "Starting"}
UTC_SCHEDULE_ZONES = {"UTC", "Etc/UTC"}
READBACK_WINDOW = timedelta(minutes=2)
NEO4J_COMMAND_READBACK_WINDOW = timedelta(minutes=5)


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _get(token, path, seconds):
    with closing(http.client.HTTPSConnection("management.azure.com", timeout=seconds)) as connection:
        connection.request("GET", path, headers={"Authorization": "Bearer " + token})
        with connection.getresponse() as response:
            _need(response.status == 200, f"Automation guard GET returned HTTP {response.status}")
            return response.read()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class GuardReadback:
    """Supply the guard callback for one reviewed and separately approved wave."""

    def __init__(self, raw, expected_sha, approved_projection, *, source="postgresql", now=_utc, sleep=time.sleep,
                 read_token=_transport["read_arm_token"], get=_get):
        _need(_sha(raw) == expected_sha, "enrollment receipt SHA-256 differs from the approved readback")
        enrollment = json.loads(raw)
        settings, guard = enrollment["settings"], enrollment["guard"]
        preserved, lanes = _guard["validate_p2_wave"](settings)
        self.started = _at(settings["startedAtUtc"])
        self.deadline, = {_at(lane["deadlineUtc"]) for lane, _ in lanes}
        self.expires = self.deadline + timedelta(hours=4)
        self.scopes = {scope: lane for lane, scope in lanes}
        self.digest = _guard["settings_sha256"](settings)
        self.wave = settings["waveId"]
        self.source = source
        self.runbook = f"EnforceP2-{self.wave}-{self.digest[:16]}"
        self.account = preserved + "/providers/Microsoft.Automation/automationAccounts/afhs-20261119-guard"
        self.sub = settings["subscriptionId"]
        self.cap = Decimal(_guard["p2_monthly_limit"](settings))
        self.allow_empty = _guard["p2_estimate_if_empty"](settings)
        self.baseline = Decimal(str(settings["baselineCostUSD"]))
        self.reserved = Decimal(str(settings["lagReserveUSD"])) + sum(
            Decimal(str(lane["deletionReserveUSD"])) + Decimal(str(lane["maxHourlyUSD"]))
            * (Decimal(str((self.deadline - self.started).total_seconds())) / Decimal(3600) + Decimal("0.5"))
            for lane, _ in lanes
        )
        self.projected = Decimal(str(approved_projection))
        self.content_sha = guard["publishedSourceSha256"]
        self.schedules = enrollment["schedules"]
        _need((source == "postgresql" or (source, self.wave) == ("neo4j44", _guard["P2_NEO4J44_CLEAN_WAVE"]))
              and all(lane["source"] == source for lane, _ in lanes) and len(lanes) <= 2
              and guard["runbook"] == self.runbook and guard["guardConfigSha256"] == self.digest
              and guard["enrolledDeletionScopes"] == list(self.scopes)
              and _at(enrollment["firstScheduledUtc"]) == self.started and _at(enrollment["expiresUtc"]) == self.expires
              and len(self.content_sha) == 64 and self.baseline + self.reserved <= self.projected < self.cap
              and len(self.schedules) == 4, "guard enrollment differs from the reviewed scope, lease, or projection")
        self.now, self.sleep, self.read_token, self.get = now, sleep, read_token, get

    def verify_lane(self, lane):
        group = lane.loader.split("/providers/", 1)[0]
        approved = self.scopes.get(group)
        _need(approved and (self.source != "neo4j44" or lane.loader == (
            f"{group}/providers/Microsoft.Compute/virtualMachines/afhp2-{self.wave}-{self.source}-pg{approved['targetMajor']}"
        )) and lane.lease_id == approved["leaseId"] and lane.guard_sha == self.digest
              and lane.start == self.started and lane.deadline == self.deadline,
              "selected recovery lane is not enrolled in the approved guard")

    def __call__(self, lane, remaining, *, max_wait=READBACK_WINDOW):
        self.verify_lane(lane)
        _need(timedelta(0) < max_wait <= (
            NEO4J_COMMAND_READBACK_WINDOW if self.source == "neo4j44" else READBACK_WINDOW
        ), "guard wait exceeds the approved readback window")
        start = self.now()
        cutoff = min(start + max_wait, self.deadline - remaining)
        _need(self.started <= start < cutoff, "guard check cannot fit in the original lease")
        token, expires = self.read_token(self.sub, min(8, (cutoff - start).total_seconds()))
        _need(expires > cutoff, "ARM token cannot cover the approved guard check")

        def read(path, query="", raw=False):
            seconds = min(8, (cutoff - self.now()).total_seconds())
            _need(seconds > 0, "guard readback cutoff expired")
            value = self.get(token, path + _api + query, seconds)
            _need(self.now() < cutoff, "guard readback cutoff expired")
            return value if raw else json.loads(value)

        def props(path):
            value = read(path)
            _need(value["id"].lower() == path.lower(), "Automation readback returned a different resource")
            return value["properties"]

        rb = self.account + "/runbooks/" + self.runbook
        _need(props(rb)["state"] == "Published" and _sha(read(rb + "/content", raw=True)) == self.content_sha,
              "published Automation guard differs from the approved source")
        for slot, entry in enumerate(self.schedules):
            label = f"p2-{self.wave}-{self.source}-q{slot}"
            path = self.account + "/schedules/" + label
            link = self.account + "/jobSchedules/" + str(uuid.uuid5(uuid.NAMESPACE_URL, path + "/" + self.runbook))
            tick = self.started + timedelta(minutes=slot * 15)
            _need(entry["schedule"] == path and entry["link"] == link and _at(entry["startUtc"]) == tick,
                  "guard receipt does not name the exact four interleaved schedules")
            schedule, linked = props(path), props(link)
            _need(schedule["isEnabled"] is True and schedule["frequency"] == "Hour" and schedule["interval"] == 1
                  and schedule.get("timeZone") in UTC_SCHEDULE_ZONES
                  and _at(schedule["startTime"]) == tick and _at(schedule["expiryTime"]) == self.expires
                  and linked["runbook"]["name"] == self.runbook and linked["schedule"]["name"] == label
                  and not linked.get("parameters") and not linked.get("runOn"),
                  "enabled schedule or job link differs from the approved guard")

        query = "&" + urlencode({"$filter": "properties/runbook/name eq '" + self.runbook + "'"})
        # Fetch a fresh scheduled result, not a manually run guard or a prior retain.
        while True:
            listing = read(self.account + "/jobs", query)
            _need(not listing.get("nextLink"), "Automation job listing is incomplete")
            jobs = [job for job in listing["value"] if job["name"].startswith("SCH_")
                    and job["properties"]["runbook"]["name"] == self.runbook
                    and _at(job["properties"]["creationTime"]) >= self.started]
            _need(jobs, "no scheduled guard result on this lease")
            job = max(jobs, key=lambda value: _at(value["properties"]["creationTime"]))
            if job["properties"]["status"] not in _pending:
                break
            self.sleep(min(5, max(0, (cutoff - self.now()).total_seconds())))
        _need(job["properties"]["status"] == "Completed" and (
            timedelta(0) <= self.now() - _at(job["properties"]["endTime"]) < timedelta(minutes=16)
        ), "latest scheduled guard job did not complete successfully within 16 minutes")
        job_id = self.account + "/jobs/" + job["name"]
        _need(job["id"].lower() == job_id.lower() and "/" not in job["name"], "scheduled job scope differs")
        lines = [json.loads(line) for line in read(job_id + "/output", raw=True).splitlines() if line.startswith(b"{")]
        headers = [line for line in lines if "guardConfigSha256" in line]
        costs = [line for line in lines if "conservativeMtdUSD" in line]
        decisions = [(line["scope"], line["leaseId"], line["decision"]) for line in lines if "decision" in line]
        expected = {(scope, l["leaseId"], "retain") for scope, l in self.scopes.items()}
        _need(headers == [{"guardConfigSha256": self.digest, "waveId": self.wave, "enrolledDeletionScopes": list(self.scopes)}]
              and len(costs) == 1 and len(decisions) == len(expected) and set(decisions) == expected
              and not any("costMonitoringError" in line for line in lines),
              "latest guard result did not retain the exact approved wave")
        cost, = costs
        raw_reported = cost["reportedMtdUSD"]
        estimated = raw_reported is None
        _need((estimated and self.allow_empty and cost.get("costBasis") == "estimate-no-posted-rows")
              or (not estimated and "costBasis" not in cost), "unexpected basis for scheduled guard cost")
        reported = self.baseline if estimated else Decimal(str(raw_reported))
        conservative = Decimal(str(cost["conservativeMtdUSD"]))
        _need(Decimal(str(cost.get("monthlyLimitUSD", 3750))) == self.cap
              and reported.is_finite() and conservative.is_finite() and 0 <= reported <= conservative <= self.projected
              and max(reported, self.baseline) + self.reserved <= self.projected,
              "latest guard result does not fit the approved projection")
        return {"jobId": job_id, "checkedAtUtc": self.now().isoformat(), "reportedMtdUSD": None if estimated else str(reported),
                **({"costBasis": "estimate-no-posted-rows"} if estimated else {}),
                "conservativeMtdUSD": str(conservative), "projectionUSD": str(self.projected)}
