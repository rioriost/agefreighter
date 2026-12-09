"""Read exact terminal clean receipts and reconcile them before live recovery."""

import base64
from datetime import timedelta
import json
from pathlib import Path
import re
import runpy
import time


_gate = runpy.run_path(str(Path(__file__).with_name("horizondb-p2-postgresql-dispatch-gate.py")))
_transport = _gate["_transport"]
_controls = _gate["_evidence"]
_sha = _gate["_sha"]
_rows = {"base": (56_000_000, 561), "append": (56_560_000, 577), "upsert": (56_560_000, 577)}
_cases = {"create": "base", "replace": "base", "append": "append", "upsert": "upsert"}
_comparison = ("status", "fixtureRootSha256", "expectedRootSha256", "actualRootSha256", "expectedRows", "actualRows", "leaves")
_sample = ("status", "committedRows", "liveGraphOid", "backupGraphOid", "activeGeneration",
           "replacementGeneration", "oldGenerationRetired")
_terminal = {
    "clean-cases": ("activeGeneration", "sourceBeforeSha256", "modes", "finishedAtUtc"),
    "clean-suite": ("targetCleanSha256", "sourceAfterSha256", "finishedAtUtc"),
    "process-completed": ("suiteSha256", "exitCode", "recordedAtUtc"),
}
_marker = "P2_POSTGRESQL_CLEAN_PROOF"


def _guest(wait_until=None, admission_sha=None):
    return f"""python3 - <<'PY'
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

root = Path({str(_gate["_ROOT"])!r})
out = root / 'postgresql-results'
unit = 'agefreighter-p2-postgresql-clean.service'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

wait_until = {wait_until.isoformat() if wait_until is not None else None!r}
cutoff = datetime.fromisoformat(wait_until) if wait_until else None
if cutoff and (digest(root / 'postgresql-clean-admission.json') != {admission_sha!r}
               or not (root / 'postgresql-clean-claimed').is_dir()):
    raise SystemExit('the waiting observer requires the original claimed clean admission')
while True:
    if cutoff and datetime.now(timezone.utc) >= cutoff:
        raise SystemExit('the clean unit did not finish in time for safe recovery')
    state = subprocess.check_output(['systemctl', 'show', '-p', 'ActiveState', '--value', unit],
                                    text=True, timeout=5).strip()
    if state == 'inactive':
        if cutoff and datetime.now(timezone.utc) >= cutoff:
            raise SystemExit('the clean unit exited after the waiting cutoff')
        break
    if not cutoff or state not in ('activating', 'active', 'deactivating'):
        raise SystemExit('the admitted clean unit has not exited successfully')
    time.sleep(min(5, max(0, (cutoff - datetime.now(timezone.utc)).total_seconds())))

def read(name):
    return json.loads((out / (name + '.json')).read_bytes())

def pick(data, names):
    return [data[name] for name in names]

def original(name, keys):
    raw = (out / (name + '.json')).read_bytes()
    if len(raw) > 1024 or set(json.loads(raw)) != set(keys):
        raise SystemExit('unexpected terminal clean receipt shape')
    return base64.b64encode(raw).decode('ascii')

checks = {{}}
for case in {tuple(_cases)!r}:
    record = read(case + '-verification')
    fields = ('jobId', 'mode', 'postgresql', 'age', 'generation', 'committedRows')
    checks[case] = [*pick(record, fields), pick(record['comparison'], {_comparison!r})]
switch = read('replace-visibility')
backup = read('replace-backup')
summary = {{
    'admissionSha256': digest(root / 'postgresql-clean-admission.json'),
    'terminal': {{name: original(name, keys) for name, keys in {_terminal!r}.items()}},
    'sourceAfterSha256': digest(root / 'postgresql-source-after/receipt.json'),
    'cases': checks,
    'switch': [pick(switch[phase], {_sample!r}) for phase in ('before', 'during', 'after')],
    'backup': [backup['backup']['jobId'], bool(switch['backupGraph']) and backup['backup']['graph'] == switch['backupGraph'],
               pick(backup['comparison'], {_comparison!r})],
}}
line = {_marker!r} + ' ' + json.dumps(summary, separators=(',', ':'))
if len(line.encode()) > 3800:
    raise SystemExit('clean summary would not fit in the ARM instance view')
print(line, flush=True)
PY
"""


def _read_oracles(raw, digest):
    if _sha(raw) != digest:
        raise ValueError("require the independently pinned full P2 fixture oracle")
    ordinary = [d for d in json.loads(raw)["digests"] if d["layout"] == "ordinary"]
    oracles = {d["mode"]: d for d in ordinary}
    if len(ordinary) != len(_rows) or set(oracles) != set(_rows) or any(
        (d["recordCount"], d["leaves"]) != _rows[mode] or not all(
            _controls["SHA"].fullmatch(d[key]) for key in ("rootSha256", "fixtureRootSha256")
        ) for mode, d in oracles.items()
    ):
        raise ValueError("require all three ordinary P2 final graph oracles")
    return {mode: ["pass", d["fixtureRootSha256"], d["rootSha256"], d["rootSha256"],
                   d["recordCount"], d["recordCount"], d["leaves"]] for mode, d in oracles.items()}


def _reconcile(lane, admission, scope, raw, oracles, observed):
    summary = json.loads(raw)
    if summary["admissionSha256"] != lane.admission_sha or set(summary["terminal"]) != set(_terminal):
        raise ValueError("clean proof does not bind the original guest admission")
    original = {key: base64.b64decode(value, validate=True) for key, value in summary["terminal"].items()}
    if any(len(value) > 1024 or set(json.loads(value)) != set(_terminal[key]) for key, value in original.items()):
        raise ValueError("unexpected terminal clean receipt shape")
    proof = _gate["CleanProof"](admission, original["clean-cases"], original["clean-suite"],
                                original["process-completed"], summary["sourceAfterSha256"])
    _gate["_clean"](lane, proof, scope, observed)
    cases = summary["cases"]
    if set(cases) != set(_cases):
        raise ValueError("missing PostgreSQL clean case evidence")
    jobs, generations = set(), {}
    for mode, layout in _cases.items():
        job, action, pg, age, gen, rows, comparison = cases[mode]
        if not (
            re.fullmatch(_controls["UUID"], job) and job not in jobs and action == mode
            and pg.startswith(f"PostgreSQL {scope['major']}.") and re.fullmatch(r"1\.8\.[0-9]+", age)
            and type(gen) is int and gen > 0
            and rows == (56_000_000 if layout == "base" else 560_000)
            and comparison == oracles[layout]
        ):
            raise ValueError(f"{mode}: graph proof does not match the admitted PostgreSQL/AGE case and oracle")
        jobs.add(job)
        generations[mode] = gen
    old, new = generations["create"], generations["replace"]
    if old == new or generations["append"] != new or generations["upsert"] != new or (
        json.loads(proof.cases)["activeGeneration"] != new
    ):
        raise ValueError("replace must promote a new generation used by both incremental cases")

    before, during, after = summary["switch"]
    before_live, after_live = before[2], after[2]
    if not (
        type(before_live) is int and type(after_live) is int and min(before_live, after_live) > 0 and before_live != after_live
        and before == ["", 0, before_live, 0, old, 0, False]
        and 0 < during[1] < 56_000_000
        and during == ["running", during[1], before_live, 0, old, new, False]
        and after == ["committed", 56_000_000, after_live, before_live, new, new, True]
    ):
        raise ValueError("replace atomically promoting the new graph was not proven")
    backup_job, same_graph, comparison = summary["backup"]
    if backup_job != cases["create"][0] or same_graph is not True or comparison != oracles["base"]:
        raise ValueError("retained backup does not prove the original graph")
    return proof


def collect_clean(lane, admission, state, oracle, oracle_sha, *, wait=False, observe=False,
                  now=_transport["utc"], sleep=time.sleep,
                  read_token=_transport["read_arm_token"], send=_transport["command_request"]):
    """Fetch and verify only terminal evidence on the exact separately approved loader."""
    scope = _gate["_scope"](lane, state)
    _gate["_admission"](lane, admission, scope)
    oracles = _read_oracles(oracle, oracle_sha)
    started = now()
    cutoff = lane.deadline - _gate["_MINIMUM"]
    wait_until = None
    timeout = 120
    if wait:
        cutoff -= timedelta(minutes=3)
        wait_until = cutoff - timedelta(minutes=1)
        if not observe:
            timeout = int((cutoff - started).total_seconds()) - 10
            if not started < wait_until or timeout < 45:
                raise ValueError("the waiting clean observer cannot fit before the recovery window")
    elif not observe:
        cutoff = min(started + timedelta(minutes=3), cutoff)
    if not lane.start <= started < cutoff:
        raise ValueError("the original lease cannot accommodate PostgreSQL recovery")
    markers = _transport["RecoveryMarkers"](lane.loader, state, lane.start, lane.deadline,
                                            now=now, sleep=sleep, read_token=read_token, send=send)
    if _gate["_receipt_path"](state, scope, "recovery-verified-clean").exists():
        raise ValueError("clean proof already recorded; consume the pinned receipt")
    raw, observed, _ = markers.marker("p2-postgres-clean-proof", _gate["_guest"](lane.loader, _guest(
        wait_until, lane.admission_sha if wait else None)), _marker, cutoff, timeout, period=15 if wait else 2, observe_only=observe)
    proof = _reconcile(lane, admission, scope, raw, oracles, observed)
    _gate["_save"](state, scope, "recovery-verified-clean", {
        "admissionSha256": lane.admission_sha, "targetCleanSha256": _sha(proof.cases),
        "cleanSuiteSha256": _sha(proof.suite), "exitZeroReceiptSha256": _sha(proof.process),
        "sourceAfterSha256": proof.source_after_sha, "oracleReceiptSha256": oracle_sha,
        "observedAtUtc": observed.isoformat(), "summary": json.loads(raw),
    })
    return proof


def saved_clean(lane, admission, state, oracle, oracle_sha, receipt_sha, *, now=_transport["utc"]):
    scope = _gate["_scope"](lane, state)
    _gate["_admission"](lane, admission, scope)
    path = _gate["_receipt_path"](state, scope, "recovery-verified-clean")
    raw = path.read_bytes()
    if _sha(raw) != receipt_sha:
        raise ValueError("clean proof receipt differs from the original pinned readback")
    record = json.loads(raw)
    observed = _gate["_timestamp"](record["observedAtUtc"])
    if not lane.start <= observed <= now() < lane.deadline - _gate["_MINIMUM"] or (
        record["admissionSha256"] != lane.admission_sha or record["oracleReceiptSha256"] != oracle_sha
    ):
        raise ValueError("clean proof is outside the original recovery runway or differs from admission")
    proof = _reconcile(lane, admission, scope, json.dumps(record["summary"]), _read_oracles(oracle, oracle_sha), observed)
    if (record["targetCleanSha256"], record["cleanSuiteSha256"], record["exitZeroReceiptSha256"], record["sourceAfterSha256"]) != (
        _sha(proof.cases), _sha(proof.suite), _sha(proof.process), proof.source_after_sha
    ):
        raise ValueError("saved clean proof differs from the original terminal receipts")
    return proof


def recover_approved_lane(lane, admission, state, oracle, oracle_sha, check_guard, *, wait=False, receipt_sha=None):
    """Run one already-admitted lane from terminal clean readback through recovery."""
    check_guard(lane, _gate["_MINIMUM"])
    if receipt_sha is not None:
        proof = saved_clean(lane, admission, state, oracle, oracle_sha, receipt_sha)
    elif wait:
        proof = collect_clean(lane, admission, state, oracle, oracle_sha, wait=True)
    else:
        proof = collect_clean(lane, admission, state, oracle, oracle_sha)
    _gate["dispatch"](lane, proof, state, check_guard)
    return _gate["finish"](lane, proof, state, oracle, oracle_sha)
