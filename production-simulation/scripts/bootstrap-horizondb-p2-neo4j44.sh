#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C DEBIAN_FRONTEND=noninteractive

[[ $# -ge 4 && "$(id -u)" == 0 && "$(dpkg --print-architecture)" == amd64 ]]
phase=$1 lease=$2 starts=$3 deadline=$4
shift 4
wave=20261202-w01
host=$(hostname -s)
case "$phase:$host:$#" in
    stage:afhp2-20261202-w01-neo4j44-pg17:3|boot:afhp2-20261202-w01-neo4j44-pg17-source:2)
        major=17 source_ip=10.86.2.36 ;;
    stage:afhp2-20261202-w01-neo4j44-pg18:3|boot:afhp2-20261202-w01-neo4j44-pg18-source:2)
        major=18 source_ip=10.86.2.52 ;;
    *) echo "Refusing to run outside the exact approved Neo4j 4.4 lane and role" >&2; exit 1 ;;
esac
sha_pattern='^[a-f0-9]{64}$'
uuid_pattern='^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$'
[[ "$lease" =~ $uuid_pattern ]]
utc_seconds() {
    [[ "$1" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]]
    date --utc -d "$1" +%s
}
start_epoch=$(utc_seconds "$starts")
end_epoch=$(utc_seconds "$deadline")
now=$(date --utc +%s)
[[ "$start_epoch" -le "$now" && "$end_epoch" -gt "$now" && $((end_epoch - start_epoch)) -le 57600 ]]
# Reserve the clean suite's 9h46m30s, including its launch handoff.
prelaunch_cutoff=$((end_epoch - 35190))
if [[ "$now" -ge "$prelaunch_cutoff" ]]; then
    echo "The Neo4j clean suite no longer fits this lease" >&2
    exit 1
fi
if [[ "$phase" == stage ]]; then
    guard_sha=$1 executable_sha=$2 fixture_sha=$3
    [[ "$guard_sha" =~ $sha_pattern && "$executable_sha" =~ $sha_pattern && "$fixture_sha" =~ $sha_pattern ]]
else
    uuid=$1 handoff_sha=$2
    [[ "$uuid" =~ $uuid_pattern && "$handoff_sha" =~ $sha_pattern ]]
fi

fixture=/mnt/agefreighter-p2
evidence=/var/lib/agefreighter-p2
staging=$evidence/neo4j-staging
tools=/usr/local/lib/agefreighter-p2-neo4j
mountpoint=/mnt/agefreighter-p2-neo4j44
run=/run/agefreighter-p2-neo4j44
client=/run/agefreighter-p2-neo4j-client
image='docker.io/library/neo4j@sha256:b59decb5131dabc9892edb0cc27ccdcc050a049f06d9c9cf9573fda038f80d81'
image_manifest=${image##*@}
image_config=sha256:9304c68637d1dee14fa2071efb5b4bdee147ea7b844ef03eb7a04502c2745071
tag=agefreighter-p2-neo4j44:4.4.48
container=afhp2-neo4j44-fixture
unit=agefreighter-p2-neo4j44-source.service
[[ "$(wc -l </proc/swaps)" == 1 && "$(findmnt -rn -o FSTYPE --target /run)" == tmpfs ]]
if [[ "$phase" == stage ]]; then
    test -d "$evidence"
else
    mkdir -m 0700 "$evidence"
    test -c /dev/ttyS0
    test -n "$(ip -o -4 addr show to "$source_ip/32")"
fi
mkdir -m 0700 "$staging" "$mountpoint" "$run"
exec 3>&1 4>&2
exec >>"$staging/$phase.log" 2>&1
trap 'echo "Neo4j 4.4 $phase failed at line $LINENO; inspect private evidence" >&4' ERR

docker_installed=false
container_started=false
service_started=false
mounted=false
cleanup() {
    local status=$?
    if [[ "$status" != 0 && "$service_started" == true ]]; then
        systemctl stop "$unit" || echo "Failed to stop source unit" >&4
    fi
    if [[ "$container_started" == true ]]; then
        docker stop --time 180 "$container" || echo "Failed to stop the seeding container" >&4
    fi
    if [[ "$phase" == stage || "$status" != 0 ]]; then
        if [[ "$mounted" == true ]]; then
            umount "$mountpoint" || echo "Failed to unmount the staged source disk" >&4
        fi
        if [[ "$docker_installed" == true ]]; then
            systemctl disable --now docker.socket docker.service containerd.service ||
                echo "Failed to stop the offline staging runtime" >&4
        fi
        rm -f -- "$run/tls/private.key"
    fi
    if [[ "$status" != 0 && "$phase" == stage && -f "$client/password" ]]; then
        rm -f -- "$client/password"
    fi
    return "$status"
}
trap cleanup EXIT

mark_timing() {
    printf '%s %s\n' "$(date --utc +%Y-%m-%dT%H:%M:%SZ)" "$1"
}

require_image() {
    local metadata
    metadata=$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$1")
    [[ "$metadata" == "$image_config linux/amd64" || "$metadata" == "$image_manifest linux/amd64" ]]
}

make_tls_config() {
    local ip=$1 read_only=$2 heap=16g pages=8g
    if [[ "$read_only" == true ]]; then
        heap=24g pages=28g
    fi
    mkdir -m 0755 "$run/config" "$run/tls"
    openssl req -x509 -nodes -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -sha256 -days 2 \
        -subj "/CN=$host" -addext "subjectAltName=IP:$ip" -addext 'extendedKeyUsage=serverAuth' \
        -addext 'basicConstraints=critical,CA:FALSE' -keyout "$run/tls/private.key" -out "$run/tls/public.crt"
    chown 7474:7474 "$run/tls/private.key"
    chmod 0600 "$run/tls/private.key"
    chmod 0644 "$run/tls/public.crt"
    cat >"$run/config/neo4j.conf" <<EOF
dbms.directories.data=/data
dbms.directories.logs=/data/logs
dbms.default_listen_address=$ip
dbms.connector.bolt.listen_address=$ip:7687
dbms.connector.bolt.advertised_address=$ip:7687
dbms.connector.bolt.tls_level=REQUIRED
dbms.connector.http.enabled=false
dbms.connector.https.enabled=false
dbms.ssl.policy.bolt.enabled=true
dbms.ssl.policy.bolt.base_directory=/tls
dbms.ssl.policy.bolt.private_key=private.key
dbms.ssl.policy.bolt.public_certificate=public.crt
dbms.ssl.policy.bolt.client_auth=NONE
dbms.memory.heap.initial_size=2g
dbms.memory.heap.max_size=$heap
dbms.memory.pagecache.size=$pages
dbms.jvm.additional=-XX:+ExitOnOutOfMemoryError
EOF
    if [[ "$read_only" == true ]]; then
        printf 'dbms.databases.read_only=neo4j\n' >>"$run/config/neo4j.conf"
    fi
    chmod 0644 "$run/config/neo4j.conf"
    mounts=(--mount "type=bind,src=$mountpoint/store,dst=/data"
            --mount "type=bind,src=$run/config,dst=/conf,readonly"
            --mount "type=bind,src=$run/tls,dst=/tls,readonly")
    certificate_sha=$(openssl x509 -in "$run/tls/public.crt" -outform DER | sha256sum | cut -d' ' -f1)
}

assert_listener() {
    local ip=$1 listeners
    listeners=$(ss -H -ltn 'sport = :7687' | awk '{print $4}')
    [[ "$listeners" == "$ip:7687" || "$listeners" == "[::ffff:$ip]:7687" ]]
}

wait_tls() {
    local ip=$1
    for _ in {1..120}; do
        if [[ "$(date --utc +%s)" -ge "$prelaunch_cutoff" ]]; then
            echo "The TLS listener was not ready before the original clean cutoff" >&2
            return 1
        fi
        if assert_listener "$ip" && timeout 4s openssl s_client -connect "$ip:7687" -verify_ip "$ip" \
                -CAfile "$run/tls/public.crt" -verify_return_error -brief </dev/null >/dev/null 2>&1; then
            [[ "$(docker inspect --format '{{.State.Running}} {{.State.OOMKilled}}' "$container")" == 'true false' ]]
            return
        fi
        sleep 2
    done
    echo "Expected only the exact TLS Bolt listener on $ip:7687" >&2
    return 1
}

for _ in {1..20}; do
    test -b /dev/disk/azure/scsi1/lun0 && break
    sleep 3
done
lun=0
[[ "$phase" != stage ]] || lun=1
disk=$(readlink -e "/dev/disk/azure/scsi1/lun$lun")
[[ -b "$disk" && "$(blockdev --getsize64 "$disk")" == 1099511627776 ]]
[[ "$(lsblk -nr -o TYPE "$disk")" == disk && -z "$(lsblk -nr -o MOUNTPOINT "$disk")" ]]
test -z "$(ss -H -ltn 'sport = :7687')"

if [[ "$phase" == stage ]]; then
    mark_timing stage-started
    [[ -z "$(wipefs --noheadings "$disk")" ]]
    fixture_disk=$(readlink -e /dev/disk/azure/scsi1/lun0)
    [[ "$fixture_disk" != "$disk" && "$(findmnt -rn -o SOURCE --mountpoint "$fixture")" == "$fixture_disk" ]]
    [[ ",$(findmnt -rn -o OPTIONS --mountpoint "$fixture")," == *,ro,* ]]
    printf '%s  %s\n' "$executable_sha" "$tools/qualification.test" "$fixture_sha" "$evidence/fixture-receipt.json" |
        sha256sum --strict -c
    if command -v docker >/dev/null || systemctl is-active --quiet docker.service docker.socket containerd.service; then
        echo "The staging loader must not already have a container runtime" >&2
        exit 1
    fi
    mkfs.ext4 -q -L af-p2-neo4j44 "$disk"
    uuid=$(blkid -s UUID -o value "$disk")
    [[ "$uuid" =~ $uuid_pattern ]]
    mount -t ext4 -o nosuid,nodev,noexec "$disk" "$mountpoint"
    mounted=true
    mkdir -m 0700 "$mountpoint/runtime" "$mountpoint/runtime/docker-packages"
    cache=/var/cache/agefreighter-p2-neo4j44
    mkdir -m 0755 "$cache"
    apt=(apt-get -o Acquire::Retries=2 -o Acquire::AllowInsecureRepositories=false
        -o APT::Get::AllowUnauthenticated=false -o "Dir::Cache::archives=$cache")
    timeout --kill-after=10s 3m "${apt[@]}" update --error-on=any -qq
    timeout --kill-after=10s 5m "${apt[@]}" install --download-only --no-install-recommends -y docker.io
    cp -- "$cache"/*.deb "$mountpoint/runtime/docker-packages/"
    docker_installed=true
    timeout --kill-after=10s 5m "${apt[@]}" install --no-download --no-install-recommends -y docker.io
    systemctl start docker.service
    timeout --kill-after=10s 5m docker pull --platform=linux/amd64 "$image"
    require_image "$image"
    docker image tag "$image" "$tag"
    timeout --kill-after=10s 5m docker image save -o "$mountpoint/runtime/neo4j.tar" "$tag"
    install -d -m 0700 -o 7474 -g 7474 "$mountpoint/store"
    make_tls_config 127.0.0.1 false
    mkdir -m 0700 "$client"
    openssl rand -hex 32 | tr -d '\n' >"$client/password"
    # Keep the password out of Docker metadata, cloud-init and persisted logs.
    { cat "$client/password"; printf '\n'; } |
        docker run --rm -i --pull never --network none --user 7474:7474 --ulimit core=0 \
            "${mounts[@]}" --env NEO4J_CONF=/conf --entrypoint /bin/bash "$tag" \
            -c 'IFS= read -r password; exec /var/lib/neo4j/bin/neo4j-admin set-initial-password "$password"'
    docker run --detach --pull never --name "$container" --network host --user 7474:7474 \
        --ulimit core=0 --memory 28g --memory-swap 28g --log-opt max-size=16m --log-opt max-file=2 \
        "${mounts[@]}" --env NEO4J_CONF=/conf --entrypoint /var/lib/neo4j/bin/neo4j "$tag" console
    container_started=true
    wait_tls 127.0.0.1
    mark_timing seed-listener-ready
    python3 - "$fixture" "$staging" "$starts" "$deadline" "$lease" "$major" \
        "$source_ip" "$certificate_sha" "$guard_sha" "$executable_sha" <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

fixture, staging = map(Path, sys.argv[1:3])
starts, deadline, lease, major, ip, cert, guard, executable = sys.argv[3:]

def publish(name, value):
    with (staging / name).open("x") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256((staging / name).read_bytes()).hexdigest()

approved = json.loads((staging.parent / "fixture-receipt.json").read_bytes())
manifests = {}
for dataset in ("base", "append", "upsert"):
    source = fixture / f"csv-{dataset}" / "portable-manifest.json"
    manifests[dataset] = hashlib.sha256(source.read_bytes()).hexdigest()
    if manifests[dataset] != approved["datasets"][dataset]["portableSha256"]:
        raise SystemExit(f"{dataset} portable manifest differs from the admitted fixture")
prepared = datetime.fromisoformat(approved["preparedAtUtc"])
if not datetime.fromisoformat(starts) <= prepared <= datetime.now(timezone.utc):
    raise SystemExit("fixture was not prepared in this lease")
fixture_sha = publish("source-fixture.json", {"preparedAtUtc": prepared.isoformat(), "portableManifestSha256": manifests})
publish("seed-admission.json", {
    "waveId": "20261202-w01", "source": "neo4j44", "postgresqlMajor": int(major),
    "leaseId": lease, "startedAtUtc": starts, "deadlineUtc": deadline, "sourceIPv4": ip,
    "sourceCertificateSha256": cert, "guardConfigSha256": guard, "sourceFixtureReceiptSha256": fixture_sha,
    "executableSha256": executable,
})
PY
    source_fixture_sha=$(sha256sum "$staging/source-fixture.json" | cut -d' ' -f1)
    cd "$evidence"
    seed_seconds=$((prelaunch_cutoff - $(date --utc +%s) - 195))
    if [[ "$seed_seconds" -le 0 ]]; then
        echo "No time remains for seeding and original source shutdown" >&2
        exit 1
    fi
    timeout --kill-after=15s "$seed_seconds" env -i PATH="$PATH" HOME=/root SSL_CERT_FILE="$run/tls/public.crt" \
        AGEFREIGHTER_HORIZON_P2_NEO4J_OFFLINE_SEED_ADMISSION="$staging/seed-admission.json" \
        "$tools/qualification.test" -test.run '^TestHorizonDBP2Neo4jSeed$' -test.v -test.timeout=0
    test -s "$evidence/neo4j-seed/seed-completed.json"
    printf '%s  %s\n' "$fixture_sha" "$evidence/fixture-receipt.json" \
        "$source_fixture_sha" "$staging/source-fixture.json" | sha256sum --strict -c
    mark_timing seed-completed
    docker stop --time 180 "$container"
    container_started=false
    [[ "$(docker inspect --format '{{.State.ExitCode}} {{.State.OOMKilled}}' "$container")" == '0 false' ]]
    docker rm "$container"
    rm -- "$run/tls/private.key"
    cp -- "$evidence/neo4j-seed/seed-completed.json" "$mountpoint/seed-completed.json"
    printf '%s\n' "$wave" "$major" "$lease" "$starts" "$deadline" "$uuid" >"$mountpoint/lane"
    (
        cd "$mountpoint"
        [[ -z "$(find runtime store ! -type f ! -type d -print -quit)" ]]
        find runtime store -type f -print0 | sort -z | xargs -0 sha256sum -- lane seed-completed.json >SHA256SUMS
    )
    handoff_sha=$(sha256sum "$mountpoint/SHA256SUMS" | cut -d' ' -f1)
    sync -f "$mountpoint"
    umount "$mountpoint"
    mounted=false
    systemctl disable --now docker.socket docker.service containerd.service
    docker_installed=false
    [[ "$(date --utc +%s)" -lt "$prelaunch_cutoff" ]]
    mark_timing disk-sealed-unmounted
    printf 'P2_NEO4J44_HANDOFF pg%s %s %s %s %s %s\n' "$major" "$lease" "$uuid" "$handoff_sha" \
        "$fixture_sha" "$source_fixture_sha" |
        tee "$staging/handoff.txt" >&3
    sync -f "$staging"
    exit 0
fi

mark_timing source-boot-started
[[ "$(blkid -s UUID -o value "$disk")" == "$uuid" && "$(blkid -s LABEL -o value "$disk")" == af-p2-neo4j44 ]]
mount -t ext4 -o ro,noload,nosuid,nodev,noexec "$disk" "$mountpoint"
mounted=true
(
    cd "$mountpoint"
    printf '%s  SHA256SUMS\n' "$handoff_sha" | sha256sum --strict -c
    printf '%s\n' "$wave" "$major" "$lease" "$starts" "$deadline" "$uuid" | cmp - lane
    sha256sum --strict -c SHA256SUMS
)
umount "$mountpoint"
mounted=false
mount -t ext4 -o nosuid,nodev,noexec "$disk" "$mountpoint"
mounted=true
mkdir -m 0755 "$staging/apt-sources"
install -m 0644 /dev/null "$staging/apt-sources.list"
docker_installed=true
timeout --kill-after=10s 10m unshare --net -- apt-get -o "Dir::Etc::sourcelist=$staging/apt-sources.list" \
    -o "Dir::Etc::sourceparts=$staging/apt-sources" -o DPkg::Lock::Timeout=60 \
    install --no-remove --no-install-recommends -y "$mountpoint/runtime/docker-packages/"*.deb
systemctl start docker.service
timeout --kill-after=10s 5m docker image load --input "$mountpoint/runtime/neo4j.tar"
require_image "$tag"
make_tls_config "$source_ip" true
remaining=$((end_epoch - $(date --utc +%s)))
[[ "$remaining" -gt 300 ]]
systemd-run --unit="$unit" --no-block --property=Restart=no --property=LimitCORE=0 \
    --property=TimeoutStopSec=195s "--property=RuntimeMaxSec=$((remaining - 195))" \
    "--property=ExecStop=/usr/bin/docker stop --time 180 $container" \
    /usr/bin/docker run --rm --pull never --name "$container" --network host --user 7474:7474 \
        --ulimit core=0 --memory 60g --memory-swap 60g --log-opt max-size=16m --log-opt max-file=2 \
        "${mounts[@]}" --env NEO4J_CONF=/conf --entrypoint /var/lib/neo4j/bin/neo4j "$tag" console
service_started=true
wait_tls "$source_ip"
mark_timing frozen-source-tls-ready
public_der=$(openssl x509 -in "$run/tls/public.crt" -outform DER | base64 -w0)
printf 'P2_NEO4J44_SOURCE_TLS pg%s %s %s %s %s\n' "$major" "$lease" "$handoff_sha" "$certificate_sha" "$public_der" |
    tee "$staging/source-tls.txt" >/dev/ttyS0
sync -f "$staging"
