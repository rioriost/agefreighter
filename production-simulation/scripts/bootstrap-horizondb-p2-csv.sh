#!/bin/bash
set -euo pipefail
umask 077

source_export=
source_export_sha=
fixture_kind=CSV
wave=${P2_POSTGRESQL_WAVE_ID-20261123-w01}
[[ "$wave" =~ ^[0-9]{8}-w(0[1-9]|[1-9][0-9])$ ]] || { echo "Invalid PostgreSQL wave ID" >&2; exit 1; }
worker=$(hostname -s)
case "$worker:$#" in
    afhp2-20261123-w01-csv-pg17:[01]|afhp2-20261123-w01-csv-pg18:[01]) ;;
    afhp2-"$wave"-postgresql-pg17:2|afhp2-"$wave"-postgresql-pg18:2)
        [[ "$1" == --postgresql-fixtures && "$2" =~ ^[a-f0-9]{64}$ ]]
        source_export=/usr/local/lib/agefreighter-p2-postgresql/portablefixture-delta
        fixture_kind=POSTGRESQL
        ;;
    afhp2-20261202-w01-neo4j44-pg17:2|afhp2-20261202-w01-neo4j44-pg18:2)
        [[ "$1" == --neo4j44-fixtures && "$2" =~ ^[a-f0-9]{64}$ ]]
        source_export=/usr/local/lib/agefreighter-p2-neo4j/portablefixture-delta
        fixture_kind=NEO4J44
        ;;
    *) echo "Refusing to prepare fixtures outside the matching P2 loader and mode" >&2; exit 1 ;;
esac
if [[ -n "$source_export" ]]; then
    source_export_sha=$2
    [[ -f "$source_export" && ! -L "$source_export" && -x "$source_export" ]]
    printf '%s  %s\n' "$source_export_sha" "$source_export" | sha256sum -c >&2
fi
test "$(id -u)" -eq 0
test "$(wc -l </proc/swaps)" -eq 1
grep -qx 'oom_kill 0' /proc/vmstat
commit=fb7210b3dc961df26949db905943e083f8c5e4d0
evidence=/var/lib/agefreighter-p2
staging=/mnt/agefreighter-p2
resume=false
if [[ $# -eq 1 && "$1" == "--resume-delta" ]]; then
    test -f "$evidence/bootstrap.log"
    test -s "$evidence/base-portable.json"
    test ! -e "$evidence/fixture-receipt.json"
    test ! -e "$evidence/bootstrap-delta-resume.log"
    mountpoint -q "$staging"
    logfile=bootstrap-delta-resume.log
    resume=true
elif [[ $# -eq 0 || -n "$source_export" ]]; then
    mkdir -m 0700 "$evidence" "$staging"
    logfile=bootstrap.log
else
    echo "Expected no arguments, --resume-delta, --postgresql-fixtures EXPORT_SHA256, or --neo4j44-fixtures EXPORT_SHA256" >&2
    exit 1
fi
exec 3>&1
exec >>"$evidence/$logfile" 2>&1
trap 'echo "P2 fixture bootstrap failed at line $LINENO; see OS disk evidence" >&3' ERR

for _ in {1..20}; do
    test -b /dev/disk/azure/scsi1/lun0 && break
    sleep 3
done
disk=$(readlink -e /dev/disk/azure/scsi1/lun0)
test -b "$disk"
test "$(blockdev --getsize64 "$disk")" = 274877906944
test "$(lsblk -nr -o TYPE "$disk")" = disk
if [[ "$resume" == false ]]; then
    mounts=$(lsblk -nr -o MOUNTPOINT "$disk")
    signatures=$(wipefs --noheadings "$disk")
    [[ -z "$mounts" && -z "$signatures" ]]
    mkfs.ext4 -q -L af-p2-fixture "$disk"
fi
fs_uuid=$(blkid -s UUID -o value "$disk")
[[ "$fs_uuid" =~ ^[a-f0-9-]{36}$ ]]
if [[ "$resume" == false ]]; then
    if [[ -n "$source_export" ]]; then
        mount -t ext4 -o nosuid,nodev "$disk" "$staging"
    else
        printf 'UUID=%s %s ext4 defaults,nosuid,nodev 0 2\n' "$fs_uuid" "$staging" >>/etc/fstab
        mount "$staging"
    fi
else
    test "$(findmnt -rn -o UUID --mountpoint "$staging")" = "$fs_uuid"
fi
mountpoint -q "$staging"
chmod 0700 "$staging"
cd "$staging"

if [[ "$resume" == false ]]; then
    curl -fsSL --connect-timeout 10 --max-time 150 --retry 2 \
    https://go.dev/dl/go1.27.4.linux-amd64.tar.gz -o go.tar.gz
    printf '%s\n' '7226736c2339719cda28fbf3a54d71aa63bcefe376e98cef00034268dab24840  go.tar.gz' | sha256sum -c
    tar -xzf go.tar.gz
    rm go.tar.gz
    git init -q candidate
    git -C candidate fetch --quiet --depth=1 https://github.com/rioriost/agefreighter.git "$commit"
    test "$(git -C candidate rev-parse FETCH_HEAD)" = "$commit"
    git -C candidate checkout --quiet --detach "$commit"
fi
export PATH="$staging/go/bin:$PATH" GOTOOLCHAIN=local CGO_ENABLED=0
export GOPATH="$staging/gopath" GOCACHE="$staging/go-cache"
test "$(git -C candidate rev-parse HEAD)" = "$commit"
if [[ "$resume" == false ]]; then
    mkdir -m 0700 bin raw
    for tool in fixturegen portablefixture rangedigest; do
        (cd candidate && timeout --kill-after=15s 12m go build -trimpath -buildvcs=false -o "$staging/bin/$tool" "./production-simulation/cmd/$tool")
    done
    bin/fixturegen generate --phase p2 --seed 20260829 --shards 64 --workers 8 --output raw/base
    for delta in append upsert; do
        bin/fixturegen delta --base raw/base/manifest.json --kind "$delta" --output "raw/$delta"
    done
    bin/portablefixture --manifest raw/base/manifest.json --output csv-base >"$evidence/base-portable.json"
    portable=bin/portablefixture
    if [[ -n "$source_export" ]]; then
        portable=$source_export
    fi
else
    test -x bin/portablefixture-delta
    test -d csv-base
    grep -Fxq 'delta digests require their base scenario' "$evidence/bootstrap.log"
    test -d csv-append && test -f "$evidence/append-portable.json"
    test ! -e csv-append.failed && test ! -e "$evidence/append-portable.failed.json"
    test ! -e csv-upsert && test ! -e "$evidence/upsert-portable.json"
    mv -T csv-append csv-append.failed
    mv -T "$evidence/append-portable.json" "$evidence/append-portable.failed.json"
    portable=bin/portablefixture-delta
fi
for dataset in append upsert; do
    "$portable" --base-manifest raw/base/manifest.json --manifest "raw/$dataset/manifest.json" \
        --output "csv-$dataset" >"$evidence/$dataset-portable.json"
done
base=raw/base/manifest.json
append=raw/append/manifest.json
bin/rangedigest fixture --manifest "$base" --output "$evidence/base-digest.json"
bin/rangedigest fixture --manifest "$base" --append-manifest "$append" --output "$evidence/append-digest.json"
bin/rangedigest fixture --manifest "$base" --append-manifest "$append" --upsert-manifest raw/upsert/manifest.json \
    --output "$evidence/upsert-digest.json"
python3 - "$commit" "$fs_uuid" "$evidence" "$source_export_sha" "$fixture_kind" <<'PY' >"$evidence/fixture-status.txt"
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

expected = {
    "base": ("561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780",
             "c546ef41943f957299ede2d8e07d42925ee58ee69ed13a425e18c922ff67ddd3"),
    "append": ("fba47f5963ae0a3d71e443ce34a8d33e165f2e1f7a1b451c594d21b651b5f42f",
               "939dfba9f415ad045c3f21b0b1d291cbc5fe85c599b75128212178f1a34da6ec"),
    "upsert": ("994dd124bc2f8d6aa2b9da2f4fef996bffbe402b53f17520413d9a5729239c65",
               "3dd805cafc0d2dceff87c7dd85fa79edc5898125e16472fd47f15a52a53f6ab1"),
}
commit, fs_uuid, dest, override, kind = sys.argv[1:]
evidence = Path(dest)
receipt = {"candidateCommit": commit, "fixtureDiskUUID": fs_uuid, "datasets": {}}
if override:
    receipt["portableDeltaExecutableSha256"] = override
for dataset, (raw, canonical) in expected.items():
    m = json.loads(Path("raw", dataset, "manifest.json").read_bytes())
    d = json.loads((evidence / f"{dataset}-digest.json").read_bytes())
    parity = json.loads(Path(f"csv-{dataset}", "canonical-verification.json").read_bytes())
    if (m["plan"]["phase"] != "p2" or m["shards"] != 64 or m["seed"] != 20260829
            or m["rootSha256"] != raw or d["rootSha256"] != canonical or d["source"] != "fixture"
            or d["recordCount"] != (56_000_000 if dataset == "base" else 56_560_000)
            or parity.get("outcome") != "pass"):
        raise SystemExit(f"pinned fixture or connector verification differs for {dataset}")
    receipt["datasets"][dataset] = {
        "raw": raw, "canonical": canonical, "finalRows": d["recordCount"],
        "oracleSha256": hashlib.sha256((evidence / f"{dataset}-digest.json").read_bytes()).hexdigest(),
        "portableSha256": hashlib.sha256((evidence / f"{dataset}-portable.json").read_bytes()).hexdigest(),
    }
for path in (".", evidence):
    stat = os.statvfs(path)
    if 5 * (stat.f_blocks - stat.f_bavail) >= 4 * stat.f_blocks:
        raise SystemExit("fixture or evidence storage has reached the 80% stop")
receipt["preparedAtUtc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = evidence / "fixture-receipt.json"
with path.open("x") as out:
    json.dump(receipt, out, sort_keys=True)
    out.write("\n")
    out.flush()
    os.fsync(out.fileno())
print(f"P2_{kind}_FIXTURE " + json.dumps({**receipt, "receiptSha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
PY
if [[ -n "$source_export" ]]; then
    cd /
    sync -f "$staging"
    umount "$staging"
    unit=$(systemd-escape --path --suffix=mount "$staging")
    mount_kind=PostgreSQL
    [[ "$fixture_kind" != NEO4J44 ]] || mount_kind='Neo4j 4.4'
    (
        set -o noclobber
        cat >"/etc/systemd/system/$unit" <<EOF
[Unit]
Description=Mount the original read-only AGEFreighter P2 $mount_kind fixture

[Mount]
What=/dev/disk/by-uuid/$fs_uuid
Where=$staging
Type=ext4
Options=ro,noload,nosuid,nodev

[Install]
WantedBy=local-fs.target
EOF
    )
    chmod 0644 "/etc/systemd/system/$unit"
    systemctl daemon-reload
    systemctl enable --now "$unit"
    sync -f /etc/systemd/system
    [[ "$(findmnt -rn -o UUID --mountpoint "$staging")" == "$fs_uuid" ]]
    [[ ",$(findmnt -rn -o OPTIONS --mountpoint "$staging")," == *,ro,* ]]
fi
sync -f "$evidence"
cat "$evidence/fixture-status.txt" >&3
