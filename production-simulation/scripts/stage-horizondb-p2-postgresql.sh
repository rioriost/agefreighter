#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C DEBIAN_FRONTEND=noninteractive

wave=${P2_POSTGRESQL_WAVE_ID-20261123-w01}
[[ "$wave" =~ ^[0-9]{8}-w(0[1-9]|[1-9][0-9])$ ]] || { echo "Invalid PostgreSQL wave ID" >&2; exit 1; }
case "$(hostname -s)" in
    afhp2-"$wave"-postgresql-pg17) major=17 ;;
    afhp2-"$wave"-postgresql-pg18) major=18 ;;
    *) echo "Refusing to stage outside a P2 PostgreSQL loader" >&2; exit 1 ;;
esac
trap 'echo "PostgreSQL offline staging failed at line $LINENO" >&2' ERR
resume_uuid=
case $# in
    0) ;;
    2)
        [[ "$1" == --resume-image && "$2" =~ ^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$ ]]
        resume_uuid=$2
        ;;
    *) echo "Expected no arguments or --resume-image FILESYSTEM_UUID" >&2; exit 1 ;;
esac
[[ "$(id -u)" == 0 && "$(dpkg --print-architecture)" == amd64 ]]
[[ "$(wc -l </proc/swaps)" == 1 ]]
bundle_tool=$(dirname "$(readlink -e "$0")")/horizondb-p2-postgresql-bundle.py
test -r "$bundle_tool"
fixtures=/mnt/agefreighter-p2
staging=/mnt/agefreighter-p2-postgresql-handoff
evidence=/var/lib/agefreighter-p2/postgresql-staging
test -d /var/lib/agefreighter-p2
if [[ -z "$resume_uuid" ]]; then
    mkdir -m 0700 "$evidence" "$staging"
else
    [[ -d "$evidence" && ! -L "$evidence" && -f "$evidence/stage.log" && ! -L "$evidence/stage.log" ]]
    [[ -d "$staging" && ! -L "$staging" ]]
    [[ ! -e "$evidence/handoff.txt" && ! -e "$evidence/bundle-receipt.json" ]]
fi
exec 3>&1 4>&2
exec >>"$evidence/stage.log" 2>&1
trap 'echo "PostgreSQL offline staging failed at line $LINENO; inspect OS disk evidence" >&4' ERR

fixture_disk=$(readlink -e /dev/disk/azure/scsi1/lun0)
source_disk=$(readlink -e /dev/disk/azure/scsi1/lun1)
[[ "$fixture_disk" != "$source_disk" && -b "$fixture_disk" && -b "$source_disk" ]]
[[ "$(findmnt -rn -o SOURCE --mountpoint "$fixtures")" == "$fixture_disk" ]]
[[ ",$(findmnt -rn -o OPTIONS --mountpoint "$fixtures")," == *,ro,* ]]
[[ "$(blockdev --getsize64 "$fixture_disk")" == 274877906944 ]]
[[ "$(blockdev --getsize64 "$source_disk")" == 1099511627776 ]]
[[ "$(lsblk -nr -o TYPE "$source_disk")" == disk ]]
mounts=$(lsblk -nr -o MOUNTPOINT "$source_disk")
[[ -z "$mounts" ]]
if systemctl is-active --quiet docker.service docker.socket containerd.service; then
    echo "The staging loader must not already run a container runtime" >&2
    exit 1
fi

if [[ -z "$resume_uuid" ]]; then
    signatures=$(wipefs --noheadings "$source_disk")
    [[ -z "$signatures" ]]
    if command -v docker >/dev/null; then
        echo "The staging loader must not already have a container runtime" >&2
        exit 1
    fi
    mkfs.ext4 -q -L af-p2-pg-source "$source_disk"
else
    [[ "$(blkid -s UUID -o value "$source_disk")" == "$resume_uuid" ]]
    [[ "$(blkid -s LABEL -o value "$source_disk")" == af-p2-pg-source ]]
    [[ "$(blkid -s TYPE -o value "$source_disk")" == ext4 ]]
    command -v docker >/dev/null
fi
uuid=$(blkid -s UUID -o value "$source_disk")
mount -o nosuid,nodev,noexec "$source_disk" "$staging"
installing_runtime=false
cleanup() {
    if [[ "$installing_runtime" == true ]] && ! systemctl disable --now docker.socket docker.service containerd.service; then
        echo "Failed to stop the loader's staging runtime; inspect the guest" >&4
    fi
    umount "$staging"
}
trap cleanup EXIT
test "$(findmnt -rn -o UUID --mountpoint "$staging")" = "$uuid"
chmod 0700 "$staging"
bundle=$staging/bundle
if [[ -z "$resume_uuid" ]]; then
    mkdir -m 0700 "$bundle" "$bundle/runtime" "$bundle/runtime/docker-packages"
    python3 "$bundle_tool" copy-fixtures "$fixtures" "$bundle"

    # Capture the same signed Ubuntu package closure for the pinned source image.
    cache=/var/cache/agefreighter-p2-postgresql
    mkdir -m 0755 "$cache"
    apt=(apt-get -o Acquire::Retries=2 -o Acquire::AllowInsecureRepositories=false
        -o APT::Get::AllowUnauthenticated=false -o "Dir::Cache::archives=$cache")
    timeout --kill-after=10s 3m "${apt[@]}" update --error-on=any -qq
    packages=(docker.io tpm2-tools libtss2-tcti-device0t64)
    timeout --kill-after=10s 5m "${apt[@]}" install --download-only --no-install-recommends -y "${packages[@]}"
    cp -- "$cache"/*.deb "$bundle/runtime/docker-packages/"
    installing_runtime=true
    timeout --kill-after=10s 5m "${apt[@]}" install --no-download --no-install-recommends -y "${packages[@]}"
else
    [[ -d "$bundle" && ! -L "$bundle" && -d "$bundle/fixtures" && ! -L "$bundle/fixtures" ]]
    [[ -d "$bundle/runtime" && ! -L "$bundle/runtime" && -d "$bundle/runtime/docker-packages" && ! -L "$bundle/runtime/docker-packages" ]]
    [[ ! -e "$bundle/bundle-receipt.json" && ! -L "$bundle/bundle-receipt.json" ]]
    [[ ! -e "$bundle/runtime/postgres.tar" && ! -L "$bundle/runtime/postgres.tar" ]]
fi
installing_runtime=true
systemctl start docker.service
containers=$(docker ps --all --quiet)
test -z "$containers"
image='docker.io/library/postgres@sha256:747d5ed1fdeeb124b880fbe3d7c6557d2c4064ae41d6b6297d417882effce4be'
archive_tag=agefreighter-p2-postgresql:17.6
if [[ -z "$resume_uuid" ]]; then
    timeout --kill-after=10s 5m docker pull --platform=linux/amd64 "$image"
fi
image_id=$(python3 "$bundle_tool" image-id "$image")
printf 'Verified pinned PostgreSQL local image ID: %s\n' "$image_id"
docker image tag "$image" "$archive_tag"
timeout --kill-after=10s 5m docker image save --output "$bundle/runtime/postgres.tar" "$archive_tag"
systemctl disable --now docker.socket docker.service containerd.service
installing_runtime=false
check_storage() {
    df -P "$@" | awk 'NR > 1 {sub(/%$/, "", $5); if ($5 >= 80) bad = 1} END {exit bad}'
}
check_storage "$staging" "$evidence"

sha=$(python3 "$bundle_tool" seal "$bundle" "$major" "$uuid" --wave-id "$wave")
cp -- "$bundle/bundle-receipt.json" "$evidence/bundle-receipt.json"
sync -f "$bundle"
umount "$staging"
trap - EXIT
mounts=$(lsblk -nr -o MOUNTPOINT "$source_disk")
test -z "$mounts"
printf 'P2_POSTGRESQL_BUNDLE pg%s %s %s\n' "$major" "$uuid" "$sha" >"$evidence/handoff.txt"
sync -f "$evidence"
cat "$evidence/handoff.txt" >&3
