#!/usr/bin/env python3
"""Verify the frozen Neo4j source TLS identity without sending a Bolt login."""

import argparse
import base64
import hashlib
import re
import socket
import ssl
from pathlib import Path

from horizondb_p2_launcher import publish


SOURCE_IP = {"17": "10.86.2.36", "18": "10.86.2.52"}
SHA = re.compile(r"[a-f0-9]{64}")
LEASE = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")


def certificate(log, major, lease, handoff_sha):
    if major not in SOURCE_IP or not LEASE.fullmatch(lease) or not SHA.fullmatch(handoff_sha):
        raise ValueError("invalid admitted Neo4j lane, lease or source disk hash")
    prefix = f"P2_NEO4J44_SOURCE_TLS pg{major} {lease} {handoff_sha} "
    matches = {line[len(prefix):] for line in log.splitlines() if line.startswith(prefix)}
    if len(matches) != 1:
        raise ValueError("require one unambiguous certificate from the exact source's boot diagnostics")
    match, = matches
    fields = re.fullmatch(r"([a-f0-9]{64}) ([A-Za-z0-9+/=]{1,2048})", match)
    if fields is None:
        raise ValueError("malformed boot certificate marker")
    digest, encoded = fields.groups()
    der = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(der).hexdigest() != digest:
        raise ValueError("boot certificate does not match the recorded fingerprint")
    return der, digest


def pin(log, major, lease, handoff_sha, output):
    der, digest = certificate(log, major, lease, handoff_sha)
    pem = ssl.DER_cert_to_PEM_cert(der)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_verify_locations(cadata=pem)
    host = SOURCE_IP[major]
    with socket.create_connection((host, 7687), timeout=10) as connection:
        with context.wrap_socket(connection, server_hostname=host) as tls:
            if tls.getpeercert(binary_form=True) != der:
                raise ValueError("Bolt listener identity differs from the original source boot certificate")
    publish(output, pem)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("major", choices=SOURCE_IP)
    parser.add_argument("lease")
    parser.add_argument("handoff_sha")
    parser.add_argument("boot_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(pin(args.boot_log.read_text(), args.major, args.lease, args.handoff_sha, args.output))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Neo4j source trust: {error}\n")
