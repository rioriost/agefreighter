"""Run the successor PostgreSQL recovery handoff and reconcile its evidence."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import time
import uuid


_HERE = Path(__file__).parent
COLLECTOR = "horizondb-p2-postgresql-restart-evidence.py"
LAUNCHER = "run-horizondb-p2-postgresql-recovery.py"
_COLLECTOR_SHA = hashlib.sha256((_HERE / COLLECTOR).read_bytes()).hexdigest()
_evidence = runpy.run_path(str(_HERE / COLLECTOR))
_transport = runpy.run_path(str(_HERE / "horizondb-p2-postgresql-marker-transport.py"))
_utc = _transport["utc"]
_timestamp = _evidence["timestamp"]
_MINIMUM = timedelta(minutes=301)
_RESUME_HANDOFF = timedelta(seconds=30)
_ROOT = Path("/var/lib/agefreighter-p2")
_RESULTS = _ROOT / "postgresql-results"
_TOOLS = Path("/usr/local/lib/agefreighter-p2-postgresql")
_ADMISSION = _ROOT / "postgresql-clean-admission.json"
_AFTER = _ROOT / "postgresql-source-after/receipt.json"
_CASES = ("create", "replace", "append", "upsert")


@dataclass(frozen=True)
class ApprovedLane:
    """Exact scope from the separately verified, explicitly approved successor wave."""

    loader: str
    resource: str
    lease_id: str
    start: datetime
    deadline: datetime
    guard_sha: str
    executable_sha: str
    admission_sha: str
    collector_sha: str
    launcher_sha: str


@dataclass(frozen=True)
class CleanProof:
    """Original guest bytes, after independent target and source-after reconciliation."""

    admission: bytes
    cases: bytes
    suite: bytes
    process: bytes
    source_after_sha: str


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _admission(lane, raw, scope):
    admission = json.loads(raw)
    if _sha(raw) != lane.admission_sha or (
        admission["waveId"], admission["postgresqlMajor"], admission["subscriptionId"].lower(),
        admission["leaseId"], _timestamp(admission["deadlineUtc"]), admission["guardConfigSha256"],
        admission["executableSha256"],
    ) != (scope["wave"], int(scope["major"]), scope["subscription"].lower(), lane.lease_id,
          lane.deadline, lane.guard_sha, lane.executable_sha):
        raise ValueError("clean admission does not bind the exact approved wave, lane, and lease")
    return admission


def _clean(lane, proof, scope, now):
    admission = _admission(lane, proof.admission, scope)
    cases, suite, process = map(json.loads, (proof.cases, proof.suite, proof.process))
    before = admission["sourceBeforeSha256"]
    ready = _timestamp(admission["writerReadyAtUtc"])
    target_done = _timestamp(cases["finishedAtUtc"])
    suite_done = _timestamp(suite["finishedAtUtc"])
    recorded = _timestamp(process["recordedAtUtc"])
    if not (
        lane.start <= ready < target_done < suite_done <= recorded <= now
        and target_done <= lane.deadline - timedelta(minutes=121)
        and suite_done <= lane.deadline - timedelta(minutes=30)
        and recorded <= lane.deadline - timedelta(minutes=15)
        and tuple(cases["modes"]) == _CASES
        and type(cases["activeGeneration"]) is int and cases["activeGeneration"] > 0
        and _evidence["SHA"].fullmatch(before)
        and cases["sourceBeforeSha256"] == suite["sourceAfterSha256"] == proof.source_after_sha == before
        and suite["targetCleanSha256"] == _sha(proof.cases)
        and type(process["exitCode"]) is int and process["exitCode"] == 0
        and process["suiteSha256"] == _sha(proof.suite)
    ):
        raise ValueError("require all four clean cases, unchanged source, and linked exit-zero proof on this admission")
    return recorded


def _guest(loader, body):
    hostname = shlex.quote(loader.rsplit("/", 1)[-1].lower())
    return (
        "#!/bin/bash\nset -eEuo pipefail\numask 077\nexport LC_ALL=C\n"
        f'test "$(hostname -s)" = {hostname}\n'
        'test "$(id -u)" -eq 0\ntest "$(wc -l </proc/swaps)" -eq 1\n'
        "grep -qx 'oom_kill 0' /proc/vmstat\n" + body
    )


def _rehearsal(nonce):
    return f"""python3 - <<'PY'
from datetime import datetime, timezone
import json
import os
from pathlib import Path

marker = Path({str(_ROOT / ("recovery-marker-" + nonce))!r})
with marker.open('x') as stream:
    stream.write({nonce!r} + '\\n')
    stream.flush()
    os.fsync(stream.fileno())
directory = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(directory)
finally:
    os.close(directory)
print('P2_POSTGRESQL_REHEARSAL ' + json.dumps({{
    'nonce': marker.read_text().strip(), 'publishedAtUtc': datetime.now(timezone.utc).isoformat(),
    'bootId': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
}}), flush=True)
PY
"""


def _initial(lane, proof, boot, cutoff):
    checks = [
        (_TOOLS / COLLECTOR, lane.collector_sha), (_TOOLS / LAUNCHER, lane.launcher_sha),
        (_ADMISSION, lane.admission_sha), (_RESULTS / "clean-cases.json", _sha(proof.cases)),
        (_RESULTS / "clean-suite.json", _sha(proof.suite)), (_RESULTS / "process-completed.json", _sha(proof.process)),
        (_AFTER, proof.source_after_sha),
    ]
    manifest = "\n".join(f"{digest}  {path}" for path, digest in checks)
    return f"""sha256sum --strict -c >/dev/null <<'CHECKSUMS'
{manifest}
CHECKSUMS
test "$(cat /proc/sys/kernel/random/boot_id)" = {boot}
python3 - <<'PY'
from datetime import datetime, timezone
if datetime.now(timezone.utc) >= datetime.fromisoformat({cutoff.isoformat()!r}):
    raise SystemExit('original job launch cutoff expired')
PY
python3 {_TOOLS / LAUNCHER} start initial >/dev/null
python3 - <<'PY'
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

results = Path({str(_RESULTS)!r})
identity = results / 'recovery-identity.json'
until = datetime.fromisoformat({cutoff.isoformat()!r})
while datetime.now(timezone.utc) < until:
    if identity.is_file():
        break
    time.sleep(0.5)
else:
    raise SystemExit('original identity was not published before cutoff')
raw = identity.read_bytes()
record = json.loads(raw)
with (results / 'resume.json').open('rb') as stream:
    config = hashlib.file_digest(stream, 'sha256').hexdigest()
if record['admissionSha256'] != {lane.admission_sha!r} or record['jobConfigSha256'] != config:
    raise SystemExit('original identity differs from the admitted configuration')
print('P2_POSTGRESQL_ORIGINAL_JOB ' + json.dumps(record), flush=True)
PY
"""


def _scope(lane, state):
    scope = _evidence["target_scope"](lane.resource)
    if _evidence["loader_id"](lane.resource, scope).lower() != lane.loader.lower() or (
        not re.fullmatch(_evidence["UUID"], lane.lease_id)
        or lane.collector_sha != _COLLECTOR_SHA
        or any(not _evidence["SHA"].fullmatch(value) for value in (
            lane.guard_sha, lane.executable_sha, lane.admission_sha, lane.launcher_sha
        ))
    ):
        raise ValueError("restart does not match the independently approved loader and artifacts")
    if not state.is_absolute() or state != state.resolve(strict=True) or not state.is_dir():
        raise ValueError("require the original canonical wave state directory")
    stat = state.stat()
    if stat.st_uid != os.getuid() or stat.st_mode & 0o777 != 0o700:
        raise ValueError("wave state directory must be private and operator-owned")
    return scope


def _receipt_path(state, scope, name):
    return state / f"pg{scope['major']}-{name}.json"


def _save(state, scope, name, value):
    path = _receipt_path(state, scope, name)
    _evidence["write_private_once"](path, value)
    return path


def dispatch(lane, proof, state, check_guard, *, now=_utc, sleep=time.sleep,
             read_token=_transport["read_arm_token"], send_marker=_transport["command_request"],
             send_restart=_evidence["arm_request"]):
    """Attempt dispatch once; return ARM acceptance, not proof of restart or recovery.

    The wave controller supplies the verified approval, canonical clean proof, and a
    callback that raises unless the current schedules, guard decision and costs admit the lane.
    """
    scope = _scope(lane, state)
    if any(path.exists() for path in _evidence["dispatch_paths"](state, lane.resource)):
        raise ValueError("the restart intent or response already exists; do not reissue the restart")
    markers = _transport["RecoveryMarkers"](lane.loader, state, lane.start, lane.deadline, read_token=read_token,
                                            send=send_marker, now=now, sleep=sleep)

    def check_time():
        if not lane.start <= now() < lane.deadline - _MINIMUM:
            raise ValueError("insufficient time in the original lease for recovery")

    def compute(cutoff, method, path, seconds, request_id=None, dispatch_by=None):
        deadline = min(cutoff, now() + timedelta(seconds=seconds))
        remaining = (deadline - now()).total_seconds()
        if remaining <= 0:
            raise ValueError("no remaining time for the approved Compute request")
        token, expires = read_token(scope["subscription"], min(8, remaining))
        remaining = (deadline - now()).total_seconds()
        if remaining <= 0 or expires <= deadline:
            raise ValueError("Compute request deadline has passed or lacks a valid ARM token")
        if method == "POST":
            dispatch_by = min(deadline, dispatch_by)
        return send_restart(token, method, path, remaining, request_id, dispatch_by)

    recorded = _clean(lane, proof, scope, now())
    check_time()
    check_guard(lane, _MINIMUM)
    check_time()
    vm = compute(lane.deadline - _MINIMUM, "GET", lane.resource + _evidence["INSTANCE"], 8)
    props = vm["properties"]
    incarnation = props["vmId"].lower()
    if vm["id"].lower() != lane.resource.lower() or vm["tags"]["qualificationLease"] != lane.lease_id or (
        not re.fullmatch(_evidence["UUID"], incarnation) or props["provisioningState"] != "Succeeded"
        or "PowerState/running" not in {status["code"] for status in props["instanceView"]["statuses"]}
    ):
        raise ValueError("the approved restart VM incarnation and lease are not running")

    nonce = str(uuid.uuid4())
    cutoff = min(now() + timedelta(minutes=3), lane.deadline - _MINIMUM)
    rehearsal = markers.rehearse("p2-postgres-rehearse-" + nonce, _guest(lane.loader, _rehearsal(nonce)), cutoff, 120)
    _save(state, scope, "recovery-rehearsal", rehearsal)
    check_guard(lane, _MINIMUM)
    check_time()
    began = now()
    cutoff = min(began + timedelta(minutes=3), lane.deadline - _MINIMUM)
    raw, observed, _ = markers.marker(
        "p2-postgres-recovery-initial", _guest(lane.loader, _initial(lane, proof, rehearsal["bootId"], cutoff)),
        "P2_POSTGRESQL_ORIGINAL_JOB", cutoff, 120,
    )
    identity = json.loads(raw)
    started, job = _timestamp(identity["startedAtUtc"]), identity["jobId"]
    if not (
        re.fullmatch(_evidence["UUID"], job) and _evidence["SHA"].fullmatch(identity["jobConfigSha256"])
        and identity["admissionSha256"] == lane.admission_sha
        and recorded < started and began <= started <= observed and started + _MINIMUM <= lane.deadline
    ):
        raise ValueError("original job is not bound to the verified clean admission")
    _save(state, scope, "recovery-original-job", identity)

    name = "p2-postgres-arm-" + str(uuid.uuid4())
    cutoff = started + timedelta(hours=3)
    observe = (f"exec python3 {_TOOLS / COLLECTOR} --observe-arm --resource-id {shlex.quote(lane.resource)} "
               f"--job-id {shlex.quote(job)} --until {shlex.quote(cutoff.isoformat())}\n")
    arm = markers.arm(name, _guest(lane.loader, observe), cutoff, int((cutoff - now()).total_seconds()),
                      lane.resource, job, identity["startedAtUtc"])
    _save(state, scope, "recovery-arm-observed", arm)
    dispatch_by = _timestamp(arm["dispatchByUtc"])
    permit = {"action": _evidence["ACTION"], "resourceId": lane.resource, "vmId": incarnation,
              "jobId": job, "leaseId": lane.lease_id, "observerName": name,
              "leaseStartUtc": lane.start.isoformat(), "leaseDeadlineUtc": lane.deadline.isoformat(),
              "stateDir": str(state)}
    observer = _evidence["observer_id"](lane.resource, scope, name)
    expected_arm = {key: arm[key] for key in _evidence["HANDOFF_KEYS"]}

    def request(method, path, seconds, request_id=None, cutoff=None):
        if method == "GET" and path == observer + _evidence["INSTANCE"]:
            read_path = observer + _transport["RUN_COMMAND"] + "&$expand=instanceView"
            record = compute(dispatch_by, method, read_path, seconds)
            readback, _, _, _ = _evidence["check_observer"](record, name, lane.resource, job, now(), True)
            if readback != expected_arm:
                raise ValueError("the observer's durable arm changed after the qualifying handoff")
            return record
        return compute(dispatch_by, method, path, seconds, request_id, cutoff)

    if now() >= dispatch_by:
        raise ValueError("qualifying arm expired before a restart permit could be written")
    path = _save(state, scope, "restart-permit", permit)
    return _evidence["dispatch_restart"](permit, _sha(path.read_bytes()), request, now)


def _resume_guest(lane, content, cutoff, old_boot, major):
    path = _ROOT / "postgresql-restart-evidence.json"
    return f"""printf '%s  %s\\n' {lane.launcher_sha} {_TOOLS / LAUNCHER} | sha256sum --strict -c >/dev/null
python3 - <<'PY'
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import time

until = datetime.fromisoformat({cutoff.isoformat()!r})
path = Path({str(path)!r})
raw = bytes.fromhex({content.hex()!r})
if hashlib.sha256(raw).hexdigest() != {_sha(content)!r}:
    raise SystemExit('restart evidence differs from the collected digest')
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
client = ['systemctl', 'is-active', '--quiet', 'agefreighter-p2-postgresql-client.service']
source_exit = Path({str(_RESULTS / "recovery-initial/process-completed.json")!r})
while datetime.now(timezone.utc) < until:
    ready = boot != {old_boot!r} if {major} == 18 else boot == {old_boot!r} and source_exit.is_file()
    if ready and subprocess.run(client, timeout=5).returncode == 0:
        break
    time.sleep(1)
if datetime.now(timezone.utc) >= until:
    raise SystemExit('required loader boot or original source exit was not ready before cutoff')
with path.open('xb') as stream:
    stream.write(raw)
    stream.flush()
    os.fsync(stream.fileno())
directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(directory)
finally:
    os.close(directory)
PY
exec python3 {_TOOLS / LAUNCHER} start resume {_sha(content)}
"""


def _terminal_guest(cutoff):
    return f"""python3 - <<'PY'
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

out = Path({str(_RESULTS / "recovery-resume")!r})
process = out / 'process-completed.json'
until = datetime.fromisoformat({cutoff.isoformat()!r})
while not process.is_file():
    if datetime.now(timezone.utc) >= until:
        raise SystemExit('recovery did not complete by the evidence cutoff')
    state = subprocess.check_output(['systemctl', 'show', '-p', 'ActiveState', '--value',
                                    'agefreighter-p2-postgresql-recovery-resume.service'],
                                    text=True, timeout=5).strip()
    if state not in ('activating', 'active', 'deactivating') and not process.is_file():
        raise SystemExit('recovery unit stopped without an exit-zero proof')
    time.sleep(5)

def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

suite, suite_sha = read(out / 'recovery-suite.json')
resume, resume_sha = read(out / 'resume-started.json')
target, target_sha = read(out / 'verification.json')
exit_path = out.parent / 'recovery-initial/interrupted.json'
fields = ('ID', 'Status', 'GraphGenerationID', 'ConfigFingerprint', 'NextBatchID',
          'CommittedRows', 'RejectedRows', 'SourceRejectedRows')
record = {{
    'process': read(process)[0], 'suite': suite, 'resume': resume,
    'verificationJobId': target['jobId'], 'comparison': target['comparison'],
    **{{phase: {{field: target[phase][field] for field in fields}} for phase in ('before', 'after')}},
    'suiteSha256': suite_sha, 'targetSha256': target_sha, 'resumeSha256': resume_sha,
    'sourceAfterSha256': read(Path({str(_ROOT / "postgresql-source-recovery-after/receipt.json")!r}))[1],
    'sourceExit': read(exit_path)[0] if exit_path.is_file() else None,
    'loaderBootId': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
}}
line = 'P2_POSTGRESQL_RECOVERY_TERMINAL ' + json.dumps(record, separators=(',', ':'))
if len(line.encode()) > 3800:
    raise SystemExit('terminal summary would not fit in the ARM instance view')
print(line, flush=True)
PY
"""


def _read_activity(path, timeout):
    if _sha((_HERE / COLLECTOR).read_bytes()) != _COLLECTOR_SHA:
        raise ValueError("pinned operator collector changed")
    proc = subprocess.run([sys.executable, str(_HERE / COLLECTOR), "--dispatch-receipt", str(path)],
                          timeout=timeout, capture_output=True)
    if proc.returncode == 2:
        return None
    if proc.returncode != 0:
        raise ValueError(f"restart evidence collector failed: {proc.stderr.decode().strip()}")
    return json.loads(proc.stdout)


def _verify_terminal(record, proof, identity, arm, base, old_boot, major, restarted, restart_finished,
                     cutoff, observed, lease):
    suite, resume, process = (record[key] for key in ("suite", "resume", "process"))
    before, after, comparison = (record[key] for key in ("before", "after", "comparison"))
    job = identity["jobId"]
    resumed, finished, recorded = map(_timestamp, (resume["resumedAtUtc"], suite["finishedAtUtc"], process["recordedAtUtc"]))
    boot = record["loaderBootId"]
    if not (
        job == suite["jobId"] == resume["jobId"] == record["verificationJobId"] == before["ID"] == after["ID"]
        and type(process["exitCode"]) is int and process["exitCode"] == 0
        and process["proofSha256"] == record["suiteSha256"]
        and suite["cleanSuiteSha256"] == _sha(proof.suite)
        and suite["resumeStartedSha256"] == record["resumeSha256"]
        and suite["targetVerificationSha256"] == record["targetSha256"]
        and suite["sourceAfterSha256"] == record["sourceAfterSha256"] == proof.source_after_sha
        and restarted < restart_finished <= resumed < cutoff
        and resumed < finished <= recorded <= observed < lease - timedelta(minutes=15)
        and finished <= lease - timedelta(minutes=30)
        and _evidence["SHA"].fullmatch(resume["authorizationSha256"])
        and all(_evidence["SHA"].fullmatch(record[key]) for key in ("suiteSha256", "targetSha256", "resumeSha256"))
        and before["Status"] in ("running", "failed") and after["Status"] == "committed"
        and _evidence["in_fault_window"]({"major": str(major)}, before["CommittedRows"])
        and arm["committedRowsAtArm"] <= before["CommittedRows"]
        and before["ConfigFingerprint"] == after["ConfigFingerprint"]
        and _evidence["SHA"].fullmatch(before["ConfigFingerprint"])
        and 0 < before["GraphGenerationID"] == after["GraphGenerationID"]
        and 1 < before["NextBatchID"] < after["NextBatchID"]
        and after["GraphGenerationID"] != json.loads(proof.cases)["activeGeneration"]
        and before["RejectedRows"] == after["RejectedRows"] == before["SourceRejectedRows"] == after["SourceRejectedRows"] == 0
        and after["CommittedRows"] == comparison["expectedRows"] == comparison["actualRows"] == base["recordCount"]
        and comparison["expectedRootSha256"] == comparison["actualRootSha256"] == base["rootSha256"]
        and comparison["fixtureRootSha256"] == base["fixtureRootSha256"]
        and comparison["status"] == "pass" and comparison["leaves"] == base["leaves"]
        and re.fullmatch(_evidence["UUID"], boot) and (boot != old_boot) == (major == 18)
    ):
        raise ValueError("recovery terminal proof differs from the original job, restart timing, target or source")
    source_exit = record["sourceExit"]
    if major == 17:
        if not source_exit or source_exit["jobId"] != job or source_exit["armSha256"] != arm["recoveryArmSha256"] or (
            not restarted <= _timestamp(source_exit["observedAtUtc"]) <= min(resumed, restart_finished + timedelta(minutes=1))
            or source_exit["sourceProbeFailure"] not in (
                "connection-refused", "connection-reset", "connection-timeout", "57P01", "57P02", "57P03"
            )
        ):
            raise ValueError("PG17 has no original source-only exit evidence")
    elif source_exit is not None:
        raise ValueError("PG18 must recover from the loader restart only")


def finish(lane, proof, state, oracle, oracle_sha, *, now=_utc, sleep=time.sleep,
           read_token=_transport["read_arm_token"], send_marker=_transport["command_request"], read_activity=_read_activity):
    """Collect event proof, resume the accepted restart in time, verify terminal parity."""
    scope = _scope(lane, state)
    if _receipt_path(state, scope, "restart-evidence").exists():
        raise ValueError("the bound restart evidence already exists; do not reissue resume")
    major = int(scope["major"])
    clean_recorded = _clean(lane, proof, scope, now())
    if _sha(oracle) != oracle_sha:
        raise ValueError("require the independently pinned full P2 fixture oracle")
    bases = [d for d in json.loads(oracle)["digests"] if d["layout"] == "ordinary" and d["mode"] == "base"]
    if len(bases) != 1 or bases[0]["recordCount"] != 56_000_000 or bases[0]["leaves"] != 561:
        raise ValueError("require the 56-million-row ordinary base oracle")
    base, = bases

    def read(name):
        return json.loads(_receipt_path(state, scope, name).read_bytes())

    nonce = read("recovery-rehearsal")
    identity = read("recovery-original-job")
    arm = read("recovery-arm-observed")
    permit_path = _receipt_path(state, scope, "restart-permit")
    _, reply_path = _evidence["dispatch_paths"](state, lane.resource)
    response = json.loads(reply_path.read_bytes())
    permit_sha = _sha(permit_path.read_bytes())
    permit = _evidence["read_dispatch_permit"](permit_path, permit_sha)
    attempt = _timestamp(identity["startedAtUtc"])
    _, resource, arm_sha, correlation, armed, cutoff = _evidence["read_dispatched_arm"](reply_path, now())
    if not (
        resource == permit["resourceId"] == arm["restartResourceId"] == lane.resource
        and permit["leaseId"] == lane.lease_id and Path(permit["stateDir"]) == state
        and _timestamp(permit["leaseStartUtc"]) == lane.start and _timestamp(permit["leaseDeadlineUtc"]) == lane.deadline
        and permit["observerName"] == arm["name"]
        and response["permitSha256"] == permit_sha
        and response["jobId"] == permit["jobId"] == identity["jobId"] == arm["jobId"]
        and identity["admissionSha256"] == lane.admission_sha
        and lane.start <= clean_recorded < attempt <= armed
        and arm["startedAtUtc"] == identity["startedAtUtc"]
        and arm_sha == arm["recoveryArmSha256"]
        and re.fullmatch(_evidence["UUID"], nonce["bootId"])
    ):
        raise ValueError("dispatch receipt does not bind the exact approved restart and original clean job")

    while now() < cutoff - _RESUME_HANDOFF:
        seconds = min(22, (cutoff - _RESUME_HANDOFF - now()).total_seconds())
        activity = read_activity(reply_path, seconds)
        if activity is not None:
            break
        sleep(min(4, max(0, (cutoff - _RESUME_HANDOFF - now()).total_seconds())))
    else:
        raise ValueError("correlated restart events were not visible with enough time left to resume")
    if activity != _evidence["bundle_events"](activity["events"], resource, arm_sha, correlation, armed, cutoff, now()):
        raise ValueError("readback does not contain the bound restart start and success")
    events = {event["status"]: _timestamp(event["eventTimestamp"]) for event in activity["events"]}
    started = events["Started"]
    cutoff = min(cutoff, started + timedelta(minutes=15))
    if now() >= cutoff - _RESUME_HANDOFF:
        raise ValueError("correlated evidence arrived too late to invoke safe resume")
    payload = _save(state, scope, "restart-evidence", activity).read_bytes()

    markers = _transport["RecoveryMarkers"](lane.loader, state, lane.start, lane.deadline, read_token=read_token,
                                            send=send_marker, now=now, sleep=sleep)
    marker, _, _ = markers.marker(
        "p2-postgres-recovery-resume", _guest(lane.loader, _resume_guest(lane, payload, cutoff, nonce["bootId"], major)),
        "P2_POSTGRESQL_RECOVERY_STARTED", cutoff, int((cutoff - now()).total_seconds()),
    )
    if marker != "resume active":
        raise ValueError("the original resume unit did not start")
    terminal_cutoff = lane.deadline - timedelta(minutes=15)
    raw, observed, _ = markers.marker(
        "p2-postgres-recovery-terminal", _guest(lane.loader, _terminal_guest(terminal_cutoff)),
        "P2_POSTGRESQL_RECOVERY_TERMINAL", terminal_cutoff, int((terminal_cutoff - now()).total_seconds()), period=20,
    )
    terminal = json.loads(raw)
    _verify_terminal(terminal, proof, identity, arm, base, nonce["bootId"], major, started, events["Succeeded"],
                     cutoff, observed, lane.deadline)
    _save(state, scope, "recovery-completed", terminal)
    return terminal
