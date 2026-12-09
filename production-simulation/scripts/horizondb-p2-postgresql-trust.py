#!/usr/bin/env python3
import argparse
import hashlib
import hmac
from pathlib import Path
import re
import socket
import ssl
import struct


SOURCE_IP = {"17": "10.86.2.4", "18": "10.86.2.20"}
SHA = re.compile(r"[a-f0-9]{64}")


def fingerprint(log, major, bundle_sha):
    if not SHA.fullmatch(bundle_sha) or major not in SOURCE_IP:
        raise ValueError("invalid admitted lane or bundle hash")
    tag = f"pg{major} {bundle_sha}"
    if f"P2_POSTGRESQL_SOURCE_FAILED {tag} " in log:
        raise ValueError("source first boot reported failure")
    hashes = set(re.findall(rf"^P2_POSTGRESQL_SOURCE_READY {tag} ([a-f0-9]{{64}})$", log, re.MULTILINE))
    if len(hashes) != 1:
        raise ValueError("require one unambiguous certificate fingerprint in the exact source's boot log")
    return hashes.pop()


def fetch_certificate(host):
    # This unauthenticated probe retrieves DER only. It never sends a login or client credential.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    with socket.create_connection((host, 5432), timeout=10) as connection:
        connection.sendall(struct.pack("!II", 8, 80877103))
        if connection.recv(1) != b"S":
            raise ValueError("source did not accept PostgreSQL TLS negotiation")
        with context.wrap_socket(connection, server_hostname=host) as connection_tls:
            return connection_tls.getpeercert(binary_form=True)


def pin(log, major, bundle_sha, output):
    expected = fingerprint(log, major, bundle_sha)
    der = fetch_certificate(SOURCE_IP[major])
    if not hmac.compare_digest(hashlib.sha256(der).hexdigest(), expected):
        raise ValueError("presented source certificate did not match boot diagnostics")
    with output.open("x") as stream:
        stream.write(ssl.DER_cert_to_PEM_cert(der))
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pin the exact source certificate using Azure boot diagnostics.")
    parser.add_argument("major", choices=SOURCE_IP)
    parser.add_argument("bundle_sha")
    parser.add_argument("boot_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(pin(args.boot_log.read_text(), args.major, args.bundle_sha, args.output))
    except (OSError, ValueError) as error:
        parser.exit(1, f"PostgreSQL source trust: {error}\n")
