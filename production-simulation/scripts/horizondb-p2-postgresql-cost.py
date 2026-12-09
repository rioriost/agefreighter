#!/usr/bin/env python3
"""Capture subscription-level posted cost for the successor's UTC month. Never deploy."""

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid


POSTED_FORMAT = "agefreighter-postgresql-p2-posted-cost-v1"
COMMITMENTS_FORMAT = "agefreighter-postgresql-p2-cost-commitments-v1"
MAX_AGE = timedelta(hours=1)
ESTIMATE_WAVE = "20261201-w01"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now_utc():
    return datetime.now(timezone.utc)


def at(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() == timedelta(0), "Cost evidence timestamps must be UTC")
    return parsed


def amount(value):
    require(type(value) in (str, int, float, Decimal), "Invalid cost input")
    result = Decimal(str(value))
    require(result.is_finite() and result >= 0, "Invalid cost input")
    return result


def query_inputs(subscription, wave, checked):
    require(str(uuid.UUID(subscription)) == subscription and re.fullmatch(r"[0-9]{8}-w(?!00)[0-9]{2}", wave),
            "Require the exact subscription and successor wave")
    datetime.strptime(wave[:8], "%Y%m%d")
    require(checked.utcoffset() == timedelta(0) and wave[:6] == checked.strftime("%Y%m"),
            "Cost evidence must be queried in the successor's UTC billing month")
    beginning = checked.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    path = f"/subscriptions/{subscription}/providers/Microsoft.CostManagement/query"
    payload = {
        "type": "ActualCost", "timeframe": "Custom",
        "timePeriod": {"from": beginning.isoformat(timespec="seconds"), "to": checked.isoformat(timespec="seconds")},
        "dataset": {"granularity": "Daily", "aggregation": {"cost": {"name": "PreTaxCost", "function": "Sum"}}},
    }
    return path, "?api-version=2025-03-01", payload


def posted_total(response, subscription, checked, *, allow_empty=False):
    prefix = f"subscriptions/{subscription}/providers/microsoft.costmanagement/query"
    require(re.fullmatch(r"/?" + re.escape(prefix) + r"/[^/]+", response.get("id", "").lower()),
            "Posted cost response is not for the exact subscription")
    properties = response["properties"]
    columns = [item["name"] for item in properties["columns"]]
    rows_raw = properties["rows"]
    require(len(columns) == 3 and set(columns) == {"UsageDate", "Currency", "PreTaxCost"}
            and not any(record.get(key) for record in (response, properties)
                        for key in ("error", "nextLink", "@odata.nextLink"))
            and isinstance(rows_raw, list) and (rows_raw or allow_empty),
            "Require a complete nonempty daily USD cost response; no data is not zero cost")
    if not rows_raw:
        return None
    rows = {}
    first, last = (int(checked.strftime(fmt)) for fmt in ("%Y%m01", "%Y%m%d"))
    for row in rows_raw:
        require(len(row) == len(columns), "Unexpected daily cost row shape")
        record = dict(zip(columns, row, strict=True))
        date, currency, cost = (record[key] for key in ("UsageDate", "Currency", "PreTaxCost"))
        require(type(date) is int and first <= date <= last and date not in rows and currency == "USD"
                and type(cost) in (int, float, Decimal),
                "Posted cost has duplicate dates or rows outside the requested month, date, or USD scope")
        rows[date] = amount(cost)
    return sum(rows.values(), Decimal(0))


def posted_proof(raw, subscription, wave, checked, *, allow_empty=False):
    receipt = json.loads(raw, parse_float=Decimal)
    requested, completed = (at(receipt[key]) for key in ("requestedAtUtc", "checkedAtUtc"))
    path, api, payload = query_inputs(subscription, wave, requested)
    require(receipt["format"] == POSTED_FORMAT and receipt["waveId"] == wave
            and receipt["subscriptionId"] == subscription and receipt["query"] == {"path": path + api, "body": payload}
            and requested <= completed <= checked and checked - requested <= MAX_AGE
            and completed.strftime("%Y%m") == checked.strftime("%Y%m") == wave[:6],
            "Posted cost proof differs from the original query or is stale")
    require(not allow_empty or wave == ESTIMATE_WAVE, "Empty daily cost evidence is not authorized for this wave")
    return posted_total(receipt["response"], subscription, requested, allow_empty=allow_empty), requested, completed


def commitment_total(raw, posted_sha, posted_at, subscription, wave, checked):
    review = json.loads(raw, parse_float=Decimal)
    reviewed = at(review["reviewedAtUtc"])
    require(review["format"] == COMMITMENTS_FORMAT and review["postedCostSha256"] == posted_sha
            and review["subscriptionId"] == subscription and review["waveId"] == wave
            and review["billingMonthUtc"] == wave[:4] + "-" + wave[4:6] == reviewed.strftime("%Y-%m")
            and posted_at <= reviewed <= checked and checked - reviewed <= MAX_AGE,
            "Commitment review must bind the exact fresh posted cost, subscription, and month")
    return additional_commitments(review["additionalCommitments"])


def additional_commitments(items):
    require(isinstance(items, list) and items, "Require a reviewed current-month commitment inventory, not just posted cost")
    total, seen = Decimal(0), set()
    for item in items:
        reference, basis = item["reference"], item["basis"]
        require(isinstance(reference, str) and reference.strip() == reference and reference
                and reference not in seen and isinstance(basis, str) and basis.strip(),
                "Each additional commitment needs a distinct reference and reviewed cost basis")
        total += amount(item["amountUSD"])
        seen.add(reference)
    return total


def capture(subscription, wave, output, *, allow_empty=False, now=now_utc, run=subprocess.check_output):
    require(output.is_absolute() and output == output.resolve() and not os.path.lexists(output),
            "Require a new canonical path for the private posted cost proof")
    require(not allow_empty or wave == ESTIMATE_WAVE, "Empty daily cost evidence is not authorized for this wave")
    requested = now()
    path, api, payload = query_inputs(subscription, wave, requested)
    raw = run(["az", "rest", "--method", "post", "--subscription", subscription,
               "--url", "https://management.azure.com" + path + api, "--body", json.dumps(payload),
               "--headers", "ClientType=AgefreighterHorizonQualification", "--only-show-errors", "-o", "json"], timeout=45)
    require(raw.strip(), "Azure has not returned a usable daily USD cost response")
    checked = now()
    header = {"format": POSTED_FORMAT, "subscriptionId": subscription, "waveId": wave,
              "requestedAtUtc": requested.isoformat(), "checkedAtUtc": checked.isoformat(),
              "query": {"path": path + api, "body": payload}}
    # Keep the original API number representations for Decimal verification.
    record = (json.dumps(header, separators=(",", ":")).encode()[:-1] + b',"response":' + raw.strip() + b"}\n")
    posted, _, _ = posted_proof(record, subscription, wave, checked, allow_empty=allow_empty)
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(record)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return posted, hashlib.sha256(record).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subscription", required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-empty", action="store_true", help="capture a real empty response for the authorized December wave")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        posted, digest = capture(args.subscription, args.wave, args.output, allow_empty=args.allow_empty)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Posted cost not verified: {err}\n")
    basis = "no daily rows; posted amount unknown" if posted is None else f"posted USD {posted}"
    print(f"{args.wave}: {basis}; sha256={digest}. This is not a commitment review or approval.")


if __name__ == "__main__":
    main()
