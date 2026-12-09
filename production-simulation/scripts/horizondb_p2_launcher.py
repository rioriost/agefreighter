"""Shared guest-side file and transient unit operations for P2 launchers."""

from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import stat
import subprocess
import sys
import tempfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_private_file(path, mode):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != mode:
        raise ValueError(f"{path.name} must be a root-owned regular file with mode {mode:04o}")


def checked_json(path, expected):
    require_private_file(path, 0o600)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from its independent readback")
    return json.loads(data)


def source_tls_env(path, fingerprint):
    require_private_file(path, 0o600)
    pem = path.read_text(encoding="ascii")
    der = ssl.PEM_cert_to_DER_cert(pem)
    if pem != ssl.DER_cert_to_PEM_cert(der) or hashlib.sha256(der).hexdigest() != fingerprint:
        raise ValueError("Neo4j TLS root differs from its admitted boot certificate")
    return {"SSL_CERT_FILE": str(path), "SSL_CERT_DIR": "/etc/ssl/certs"}


def instance_metadata():
    with closing(http.client.HTTPConnection("169.254.169.254", timeout=5)) as connection:
        connection.request("GET", "/metadata/instance/compute?api-version=2021-02-01", headers={"Metadata": "true"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"cannot verify original loader with IMDS (HTTP {response.status})")
            return json.load(response)


def publish(path, text):
    fd, temp = tempfile.mkstemp(prefix=".horizondb-p2-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)


def write_receipt(path, record):
    publish(path, json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def state(unit, key):
    return subprocess.check_output(["systemctl", "show", unit, "-p", key, "--value"],
                                   text=True, timeout=5).strip()


def start_unit(unit, seconds, root, log, script, args, *, retain_exit=False):
    subprocess.run([
        "systemd-run", "--quiet", f"--unit={unit}", "--no-block", f"--property=RuntimeMaxSec={seconds}",
        "--property=Restart=no", "--property=LimitCORE=0", "--property=UMask=0077",
        "--property=MemoryMax=3G", "--property=MemorySwapMax=0",
        *(["--property=RemainAfterExit=yes"] if retain_exit else []),
        f"--property=StandardOutput=append:{log}", "--property=StandardError=inherit",
        f"--working-directory={root}", sys.executable, str(Path(script).resolve()), *args,
    ], check=True, timeout=10)
