#!/usr/bin/env python3
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess


FIXTURES = {
    "base": ("561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780", 16_000_000, 40_000_000),
    "append": ("fba47f5963ae0a3d71e443ce34a8d33e165f2e1f7a1b451c594d21b651b5f42f", 160_000, 400_000),
    "upsert": ("994dd124bc2f8d6aa2b9da2f4fef996bffbe402b53f17520413d9a5729239c65", 160_000, 400_000),
}
BASE_DIGEST = "c546ef41943f957299ede2d8e07d42925ee58ee69ed13a425e18c922ff67ddd3"
INDEX = "sha256:ef257d85f76e48da1c64832459b59fcaba1a4dac97bf5d7450c77753542eee94"
MANIFEST = "sha256:747d5ed1fdeeb124b880fbe3d7c6557d2c4064ae41d6b6297d417882effce4be"
IMAGE = "sha256:d741b376874687de90374fd34f55c6b2760e8f7bd7e4ae5cd47f50757fc08cf8"
RECEIPT = "bundle-receipt.json"
SHA = re.compile(r"[a-f0-9]{64}")
UUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
FIRST_WAVE = "20261123-w01"
WAVE = re.compile(r"[0-9]{8}-w(?:0[1-9]|[1-9][0-9])")
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}")


def directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"expected regular bundle directory: {path}")
    return path


def regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size == 0:
        raise ValueError(f"expected nonempty unlinked regular bundle file: {path}")
    return path


def digest(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned_image_id(metadata):
    fields = metadata.split()
    # Docker's classic store reports the config digest; containerd reports the manifest digest.
    if len(fields) != 2 or fields[0] not in (IMAGE, MANIFEST) or fields[1] != "linux/amd64":
        raise ValueError(f"local PostgreSQL image differs from the pinned linux/amd64 image: {metadata.strip()}")
    return fields[0]


def fixture_files(path, dataset):
    root, vertices, edges = FIXTURES[dataset]
    directory(path)
    manifest_path = regular(path / "portable-manifest.json")
    parity_path = regular(path / "canonical-verification.json")
    manifest = json.loads(manifest_path.read_bytes())
    parity = json.loads(parity_path.read_bytes())
    expected, actual = parity["expected"], parity["actual"]
    if (
        manifest["version"] != 1 or manifest["plan"]["phase"] != "p2"
        or manifest["fixtureRoot"] != root or manifest.get("documentFormat")
        or parity["outcome"] != "pass" or expected["source"] != "fixture" or actual["source"] != "csv"
        or any(expected[k] != actual[k] for k in ("leaves", "recordCount", "rootSha256", "fixtureRootSha256"))
        or expected["fixtureRootSha256"] != root or expected["recordCount"] != vertices + edges
        or not expected["leaves"] or not SHA.fullmatch(expected["rootSha256"])
        or (dataset == "base" and expected["rootSha256"] != BASE_DIGEST)
    ):
        raise ValueError(f"expected verified ordinary P2 fixture: {dataset}")
    counts = {"node": 0, "edge": 0}
    files = {manifest_path.name: None, parity_path.name: None}
    for table in manifest["tables"]:
        name, kind, rows = table["name"], table["kind"], table["rows"]
        csv, sha = table["csv"], table["csvSha256"]
        if (
            not IDENTIFIER.fullmatch(name) or kind not in counts or type(rows) is not int or rows <= 0
            or csv != f"{name}.csv" or csv in files or not SHA.fullmatch(sha)
        ):
            raise ValueError(f"invalid portable table in {dataset}")
        counts[kind] += rows
        files[csv] = sha
    if (counts["node"], counts["edge"]) != (vertices, edges):
        raise ValueError(f"fixture row totals differ: {dataset}")
    return files


def copy_fixtures(source, bundle):
    directory(source)
    directory(bundle)
    fixtures = bundle / "fixtures"
    fixtures.mkdir(mode=0o700)
    for dataset in FIXTURES:
        src, dst = source / f"csv-{dataset}", fixtures / dataset
        files = fixture_files(src, dataset)
        dst.mkdir(mode=0o700)
        for name in files:
            shutil.copyfile(regular(src / name), dst / name)
            (dst / name).chmod(0o600)


def bundle_contents(bundle):
    directory(bundle)
    fixtures, runtime = (directory(bundle / name) for name in ("fixtures", "runtime"))
    packages = directory(runtime / "docker-packages")
    files = {"runtime/postgres.tar": None}
    debs = sorted(packages.iterdir())
    if not debs or len([p for p in debs if p.name.startswith("docker.io_")]) != 1:
        raise ValueError("the offline bundle must contain exactly one docker.io package")
    for path in debs:
        if not re.fullmatch(r"[a-z0-9][A-Za-z0-9+.%~_-]+\.deb", path.name):
            raise ValueError(f"unexpected offline package: {path.name}")
        files[path.relative_to(bundle).as_posix()] = None
    if {p.name for p in fixtures.iterdir()} != FIXTURES.keys():
        raise ValueError("unexpected fixture dataset in bundle")
    for dataset in FIXTURES:
        items = fixture_files(fixtures / dataset, dataset)
        if {p.name for p in (fixtures / dataset).iterdir()} != items.keys():
            raise ValueError(f"unexpected file in {dataset} fixture bundle")
        files.update({f"fixtures/{dataset}/{name}": sha for name, sha in items.items()})
    if {p.name for p in runtime.iterdir()} != {"docker-packages", "postgres.tar"}:
        raise ValueError("unexpected file in runtime bundle")
    if {p.name for p in bundle.iterdir()} - {RECEIPT} != {"fixtures", "runtime"}:
        raise ValueError("unexpected file in bundle root")
    for name, expected in files.items():
        actual = digest(bundle / name)
        if expected is not None and actual != expected:
            raise ValueError(f"portable fixture file changed: {name}")
        files[name] = actual
    return files


def receipt(bundle, major, disk_uuid, wave=FIRST_WAVE):
    if major not in ("17", "18") or not UUID.fullmatch(disk_uuid):
        raise ValueError("expected an admitted major and source disk filesystem UUID")
    if not WAVE.fullmatch(wave):
        raise ValueError("require a reviewed PostgreSQL wave ID")
    datetime.strptime(wave[:8], "%Y%m%d")
    return {
        "version": 1, "wave": wave, "destinationMajor": major, "sourceDiskUuid": disk_uuid,
        "postgres": {"version": "17.6", "platform": "linux/amd64", "index": INDEX, "manifest": MANIFEST, "image": IMAGE},
        "files": bundle_contents(bundle),
    }


def seal(bundle, major, disk_uuid, wave=FIRST_WAVE):
    body = receipt(bundle, major, disk_uuid, wave)
    with (bundle / RECEIPT).open("xb") as stream:
        stream.write((json.dumps(body, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    return digest(bundle / RECEIPT)


def verify(bundle, major, disk_uuid, expected_sha, wave=FIRST_WAVE):
    path = directory(bundle) / RECEIPT
    if digest(path) != expected_sha:
        raise ValueError("offline bundle receipt does not match the independently supplied SHA-256")
    sealed = json.loads(path.read_bytes())
    if sealed != receipt(bundle, major, disk_uuid, wave):
        raise ValueError("offline bundle payload or lane differs from the sealed receipt")


def main():
    parser = argparse.ArgumentParser(description="Prepare and verify the isolated P2 PostgreSQL offline bundle.")
    commands = parser.add_subparsers(dest="step", required=True)
    copy = commands.add_parser("copy-fixtures")
    copy.add_argument("source", type=Path)
    copy.add_argument("bundle", type=Path)
    image = commands.add_parser("image-id")
    image.add_argument("reference")
    for step in ("seal", "verify"):
        command = commands.add_parser(step)
        command.add_argument("bundle", type=Path)
        command.add_argument("major", choices=("17", "18"))
        command.add_argument("disk_uuid")
        command.add_argument("--wave-id", default=FIRST_WAVE)
        if step == "verify":
            command.add_argument("expected_sha")
    options = parser.parse_args()
    try:
        if options.step == "copy-fixtures":
            copy_fixtures(options.source, options.bundle)
        elif options.step == "image-id":
            metadata = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", options.reference],
                text=True, timeout=30,
            )
            print(pinned_image_id(metadata))
        elif options.step == "seal":
            print(seal(options.bundle, options.major, options.disk_uuid, options.wave_id))
        else:
            verify(options.bundle, options.major, options.disk_uuid, options.expected_sha, options.wave_id)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"PostgreSQL offline bundle: {error}\n")


if __name__ == "__main__":
    main()
