#!/usr/bin/env python3
"""Verify the admitted private writer and pin its FQDN on the original loader."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import tempfile

from horizondb_p2_launcher import checked_json, instance_metadata, require_private_file, sha, write_receipt


ROOT = Path("/var/lib/agefreighter-p2")
PROBE = Path("/usr/local/lib/agefreighter-p2-neo4j/horizon-writer-probe")
CONTROL = ROOT / "neo4j-writer-control.json"
SQL = ROOT / "neo4j-writer-private-sql.json"
HOSTS = Path("/etc/hosts")
WAVE = "20261202-w01"
READY = "agefreighter-horizondb-p2-neo4j44-writer-control-v1"
MARKER = "P2_NEO4J44_WRITER_SQL "
READY_MARKER = "P2_NEO4J44_WRITER_READY "
SHA = re.compile(r"[a-f0-9]{64}")
UUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
IDENTITY = ("identityClientId", "identityPrincipalId", "tenantId")
HOST_SUBNET = ipaddress.IPv4Network("10.86.1.0/24")
MINIMUM = timedelta(hours=9, minutes=48)


def utc(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("private writer evidence must use UTC")
    return stamp


def validate(control, loader, identity, now):
    major = control["major"]
    worker = f"afhp2-{WAVE}-neo4j44-pg{major}"
    host = control["writerHost"]
    address = ipaddress.IPv4Address(control["writerPrivateIPv4"])
    deadline, started, observed = (utc(control[k]) for k in ("deadlineUtc", "startedAtUtc", "observedAtUtc"))
    subscription = identity["subscriptionId"].lower()
    scope = f"/subscriptions/{subscription}/resourceGroups/rg-agefreighter-horizon-p2-{WAVE}-neo4j44-pg{major}/providers/"
    loader_id = scope + "Microsoft.Compute/virtualMachines/" + worker
    cluster = scope + "Microsoft.HorizonDb/clusters/" + worker
    if (control["format"] != READY or control["sqlReady"] is not False or control["waveId"] != WAVE
            or type(major) is not int or major not in (17, 18)
            or identity["name"] != worker or loader != worker or identity["resourceId"].lower() != loader_id.lower()
            or control["loaderId"].lower() != loader_id.lower() or control["loaderVmId"].lower() != identity["vmId"].lower()
            or not UUID.fullmatch(subscription) or control["writerId"].lower() != cluster.lower()
            or not all(UUID.fullmatch(control[k]) for k in (*IDENTITY, "leaseId"))
            or not all(SHA.fullmatch(control[k]) for k in ("probeSha256", "preparedSha256", "enrollmentSha256", "writerSetupSha256"))
            or not re.fullmatch(re.escape(worker) + r"\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com", host)
            or not HOST_SUBNET.network_address + 4 <= address < HOST_SUBNET.broadcast_address
            or deadline - started != timedelta(hours=16)
            or not started <= observed <= now or now - observed > timedelta(minutes=5) or deadline - now < MINIMUM):
        raise ValueError("require the fresh configured private writer on the original loader")
    return deadline


def appended_hosts(current, host, address):
    for line in current.splitlines():
        aliases = line.split(b"#", 1)[0].split()[1:]
        if host.encode() in (name.lower().rstrip(b".") for name in aliases):
            raise ValueError("writer FQDN already occurs in /etc/hosts; do not overwrite or replay")
    separator = b"\n" if current and not current.endswith(b"\n") else b""
    return current + separator + f"{address} {host} # agefreighter-p2-neo4j44\n".encode("ascii")


def replace_hosts(path, old, updated):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o644:
        raise ValueError("require the loader's original regular /etc/hosts")
    fd, filename = tempfile.mkstemp(prefix=".agefreighter-hosts-", dir=path.parent)
    temp = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchown(stream.fileno(), info.st_uid, info.st_gid)
            os.fchmod(stream.fileno(), 0o644)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        current = path.lstat()
        if (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns) != (
            current.st_dev, current.st_ino, current.st_mtime_ns, current.st_ctime_ns
        ) or path.read_bytes() != old:
            raise ValueError("loader /etc/hosts changed during private writer binding")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def check_sql(output, control, deadline):
    if not output.startswith(MARKER) or len(output.splitlines()) != 1:
        raise ValueError("expected one terminal private writer SQL proof")
    proof = json.loads(output.removeprefix(MARKER))
    major = control["major"]
    version = rf"{major}\.[0-9]+(?:\.[0-9]+)?(?: \(Azure HorizonDB \([a-f0-9]{{7,40}}\)\(release\)\))?"
    if (set(proof) != {*IDENTITY, "host", "version", "age", "tlsVersion", "tokenExpiresAtUtc", "writerTlsVerified", "writerPrivateIPv4"}
            or any(control[key] != proof[key] for key in (*IDENTITY, "writerPrivateIPv4"))
            or proof["host"] != control["writerHost"] or proof["writerTlsVerified"] is not True
            or type(proof["tlsVersion"]) is not int or proof["tlsVersion"] not in (771, 772)
            or not re.fullmatch(version, proof["version"]) or not re.fullmatch(r"1\.8\.[0-9]+", proof["age"])
            or utc(proof["tokenExpiresAtUtc"]) < deadline + timedelta(minutes=5)):
        raise ValueError("SQL proof does not match the admitted private endpoint, identity, PostgreSQL, AGE or TLS")
    return proof


def resolve(host):
    rows = subprocess.check_output(["getent", "ahosts", host], text=True, timeout=5).splitlines()
    return {row.split()[0] for row in rows if row.strip()}


def guest(control_sha, *, now=lambda: datetime.now(timezone.utc), inspect=instance_metadata,
          run=subprocess.check_output, lookup=resolve):
    if os.path.lexists(SQL):
        raise ValueError("private writer binding already recorded; do not replay")
    control = checked_json(CONTROL, control_sha)
    deadline = validate(control, socket.gethostname(), inspect(), now())
    require_private_file(PROBE, 0o700)
    if sha(PROBE) != control["probeSha256"]:
        raise ValueError("private writer probe differs from the sealed candidate")
    host, address = (control[k] for k in ("writerHost", "writerPrivateIPv4"))
    old = HOSTS.read_bytes()
    updated = appended_hosts(old, host, address)
    proof = check_sql(run([
        str(PROBE), "--neo4j44-private", host, str(control["major"]), *(control[key] for key in IDENTITY),
        control["deadlineUtc"], address,
    ], text=True, timeout=40, env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "LC_ALL": "C"}), control, deadline)
    if deadline - now() < MINIMUM:
        raise ValueError("private writer proof missed the prelaunch runway")
    replace_hosts(HOSTS, old, updated)
    try:
        if lookup(host) != {address}:
            raise ValueError("the writer FQDN does not resolve exclusively to the verified endpoint")
        ready = {**proof, "leaseId": control["leaseId"], "loaderVmId": control["loaderVmId"],
                 "writerControlSha256": control_sha, "writerReadyAtUtc": now().isoformat()}
        write_receipt(SQL, ready)
    except (OSError, ValueError, subprocess.SubprocessError):
        replace_hosts(HOSTS, updated, old)
        raise
    return sha(SQL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_sha256")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0 or not SHA.fullmatch(args.control_sha256):
        parser.error("require root on the original Linux loader and the exact control-plane digest")
    os.umask(0o077)
    try:
        digest = guest(args.control_sha256)
        require_private_file(SQL, 0o600)
        raw = SQL.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest or not raw.endswith(b"\n") or len(raw.splitlines()) != 1 or len(raw) > 3700:
            raise ValueError("private writer receipt differs from the original bounded readiness proof")
        proof = raw[:-1].decode("ascii")
        print(f"{READY_MARKER}{digest} {proof}", flush=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Neo4j 4.4 writer binding: {error}\n")


if __name__ == "__main__":
    main()
