#!/usr/bin/env python3
import argparse
from datetime import datetime
import ipaddress
import json
from pathlib import Path
import re
import subprocess


GUEST_TOOLS = "/usr/local/lib/agefreighter-p2-postgresql"
FIRST_WAVE = "20261123-w01"
SCRIPTS = (
    "bootstrap-horizondb-p2-postgresql.sh",
    "horizondb-p2-postgresql-bundle.py",
    "horizondb-p2-postgresql-seed.py",
)


def render(major, loader_ip, disk_uuid, bundle_sha, client_ca, output, wave=FIRST_WAVE):
    address = ipaddress.IPv4Address(loader_ip)
    if address not in ipaddress.IPv4Network("10.86.1.0/24") or not 4 <= int(address) % 256 <= 254:
        raise ValueError("loader must be inside the retained tiny subnet")
    if major not in ("17", "18") or not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", disk_uuid):
        raise ValueError("invalid source lane or handoff filesystem UUID")
    if not re.fullmatch(r"[a-f0-9]{64}", bundle_sha):
        raise ValueError("require the independently captured bundle SHA-256")
    if not re.fullmatch(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])", wave):
        raise ValueError("require a reviewed PostgreSQL wave ID")
    datetime.strptime(wave[:8], "%Y%m%d")
    ca = client_ca.read_bytes()
    if not re.fullmatch(rb"-----BEGIN CERTIFICATE-----\n(?:[A-Za-z0-9+/=]{1,76}\n)+-----END CERTIFICATE-----\n?", ca):
        raise ValueError("client trust requires exactly one public CA certificate and no other material")
    details = subprocess.check_output(
        ["openssl", "x509", "-noout", "-ext", "basicConstraints,keyUsage"], input=ca,
    )
    if b"CA:TRUE" not in details or b"Certificate Sign" not in details:
        raise ValueError("client trust requires a certificate-signing CA")
    subprocess.run(
        ["openssl", "verify", "-check_ss_sig", "-CAfile", str(client_ca), str(client_ca)],
        check=True, stdout=subprocess.DEVNULL,
    )

    tools = Path(__file__).resolve().parent
    files = {name: (tools / name).read_text() for name in SCRIPTS}
    files["client-ca.crt"] = ca.decode("ascii")
    command = ["/bin/bash", f"{GUEST_TOOLS}/{SCRIPTS[0]}", major, str(address), disk_uuid, bundle_sha]
    if wave != FIRST_WAVE:
        command.append(wave)
    config = {
        "package_update": False, "package_upgrade": False, "runcmd": [command],
        "write_files": [
            {"path": f"{GUEST_TOOLS}/{name}", "owner": "root:root", "permissions": "0600", "content": contents}
            for name, contents in files.items()
        ],
    }
    body = "#cloud-config\n" + json.dumps(config, separators=(",", ":")) + "\n"
    if len(body.encode()) > 32000:
        raise ValueError("cloud-init exceeds the source template's custom data limit")
    with output.open("x") as stream:
        stream.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render reviewed credential-free source custom data.")
    parser.add_argument("major", choices=("17", "18"))
    parser.add_argument("loader_ip")
    parser.add_argument("disk_uuid")
    parser.add_argument("bundle_sha")
    parser.add_argument("client_ca", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wave-id", default=FIRST_WAVE)
    args = parser.parse_args()
    try:
        render(args.major, args.loader_ip, args.disk_uuid, args.bundle_sha, args.client_ca, args.output, args.wave_id)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"PostgreSQL source custom data: {error}\n")
