#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C DEBIAN_FRONTEND=noninteractive

[[ ( $# == 4 || $# == 5 ) && "$(id -u)" == 0 ]]
major=$1 loader_ip=$2 uuid=$3 sha=$4 wave=${5-20261123-w01}
case "$major" in
    17) source_ip=10.86.2.4 ;;
    18) source_ip=10.86.2.20 ;;
    *) echo "Invalid source lane" >&2; exit 1 ;;
esac
[[ "$wave" =~ ^[0-9]{8}-w(0[1-9]|[1-9][0-9])$ ]]
host="afhp2-${wave}-postgresql-pg${major}-source"
[[ "$(hostname -s)" == "$host" && "$(dpkg --print-architecture)" == amd64 ]]
[[ "$loader_ip" =~ ^10\.86\.1\.(0|[1-9][0-9]{0,2})$ && "$sha" =~ ^[a-f0-9]{64}$ ]]
[[ "${loader_ip##*.}" -ge 4 && "${loader_ip##*.}" -le 254 ]]
[[ "$uuid" =~ ^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$ ]]

tools=/usr/local/lib/agefreighter-p2-postgresql
evidence=/var/lib/agefreighter-p2-postgresql-source
staging=/mnt/agefreighter-p2-postgresql-source
config=/etc/agefreighter-p2-postgresql
unit=agefreighter-p2-postgresql-source.service
mkdir -m 0700 "$evidence"
exec >>"$evidence/first-boot.log" 2>&1
unit_started=false
seed_started=false
key_tmp=
cleanup() {
    local status=$?
    if [[ -n "$key_tmp" ]]; then rm -f -- "$key_tmp"; fi
    if [[ "$seed_started" == true ]]; then docker stop --time 60 afhp2-postgres-seed; fi
    if [[ "$status" != 0 && "$unit_started" == true ]]; then systemctl disable --now "$unit"; fi
    return "$status"
}
trap cleanup EXIT
report_failure() {
    printf 'P2_POSTGRESQL_SOURCE_FAILED pg%s %s line=%s\n' "$major" "$sha" "$1" | tee /dev/ttyS0
    sync -f "$evidence"
}
trap 'report_failure "$LINENO"' ERR

[[ "$(wc -l </proc/swaps)" == 1 && "$(findmnt -rn -o FSTYPE --target /run)" == tmpfs ]]
test -c /dev/ttyS0
test -n "$(ip -o -4 addr show to "$source_ip/32")"
for _ in {1..20}; do
    test -b /dev/disk/azure/scsi1/lun0 && break
    sleep 3
done
disk=$(readlink -e /dev/disk/azure/scsi1/lun0)
test -b "$disk"
[[ "$(blockdev --getsize64 "$disk")" == 1099511627776 ]]
[[ "$(blkid -s UUID -o value "$disk")" == "$uuid" ]]
[[ "$(blkid -s LABEL -o value "$disk")" == af-p2-pg-source ]]
mkdir -m 0700 "$staging" "$config"
mount -t ext4 -o ro,noload,nosuid,nodev,noexec "$disk" "$staging"
bundle=$staging/bundle
python3 "$tools/horizondb-p2-postgresql-bundle.py" verify "$bundle" "$major" "$uuid" "$sha" --wave-id "$wave"
umount "$staging"
printf 'UUID=%s %s ext4 defaults,nosuid,nodev,noexec 0 2\n' "$uuid" "$staging" >>/etc/fstab
systemctl daemon-reload
mount "$staging"
test "$(findmnt -rn -o UUID --mountpoint "$staging")" = "$uuid"

# APT still needs its local archive acquisition step for explicit .deb paths.
mkdir -m 0755 "$evidence/apt-sources"
install -m 0644 /dev/null "$evidence/apt-sources.list"
timeout --kill-after=10s 10m unshare --net -- apt-get -o "Dir::Etc::sourcelist=$evidence/apt-sources.list" \
    -o "Dir::Etc::sourceparts=$evidence/apt-sources" -o DPkg::Lock::Timeout=60 \
    install --no-remove --no-install-recommends -y "$bundle/runtime/docker-packages/"*.deb
systemctl enable --now docker.service
timeout --kill-after=10s 5m docker image load --input "$bundle/runtime/postgres.tar"
image=$(python3 "$tools/horizondb-p2-postgresql-bundle.py" image-id agefreighter-p2-postgresql:17.6)
listeners=$(ss -H -ltn 'sport = :5432')
test -z "$listeners"

mkdir -m 0755 "$config/public"
install -m 0644 "$tools/client-ca.crt" "$config/public/client-ca.crt"
key_tmp=$(mktemp /run/agefreighter-p2-postgresql-key.XXXXXXXX)
openssl req -x509 -nodes -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -sha256 -days 3 \
    -subj "/CN=$host" -addext "subjectAltName=IP:$source_ip" \
    -addext 'extendedKeyUsage=serverAuth' -addext 'basicConstraints=critical,CA:FALSE' \
    -keyout "$key_tmp" -out "$config/public/server.crt"
systemd-creds encrypt --with-key=tpm2 --name=server.key "$key_tmp" "$config/server.key.cred"
systemd-creds decrypt --name=server.key "$config/server.key.cred" - | cmp -s "$key_tmp" -
rm -- "$key_tmp"
key_tmp=
chmod 0644 "$config/public/server.crt"
cat >"$config/public/pg_hba.conf" <<EOF
local   all     postgres                           peer
hostssl source  p2_reader  $loader_ip/32             cert
EOF
chmod 0644 "$config/public/pg_hba.conf"

mkdir -m 0700 "$staging/pgdata"
docker run --detach --rm --pull never --name afhp2-postgres-seed --network none --shm-size 1g \
    --env POSTGRES_DB=source --env POSTGRES_HOST_AUTH_METHOD=trust \
    --env 'POSTGRES_INITDB_ARGS=--data-checksums --encoding=UTF8' \
    --mount "type=bind,src=$staging/pgdata,dst=/var/lib/postgresql/data" \
    "$image" -c listen_addresses= -c shared_buffers=4GB -c maintenance_work_mem=512MB -c max_wal_size=16GB
seed_started=true
ready=false
for _ in {1..60}; do
    if [[ "$(docker exec afhp2-postgres-seed cat /proc/1/comm)" == postgres ]] &&
        docker exec --user postgres afhp2-postgres-seed pg_isready -q -U postgres -d source; then
        ready=true
        break
    fi
    sleep 2
done
test "$ready" = true
uid=$(docker exec afhp2-postgres-seed id -u postgres)
gid=$(docker exec afhp2-postgres-seed id -g postgres)
[[ "$uid" =~ ^[1-9][0-9]*$ && "$gid" =~ ^[1-9][0-9]*$ ]]
python3 "$tools/horizondb-p2-postgresql-seed.py" "$bundle" "$evidence/seed.json"
docker stop --time 60 afhp2-postgres-seed
seed_started=false
sync -f "$staging"

# Bind this directory read-only into the container; its parent is root-only on the host.
cat >"/etc/systemd/system/$unit" <<EOF
[Unit]
Description=AGEFreighter P2 isolated PostgreSQL 17.6 source
Requires=docker.service
Wants=network-online.target
After=docker.service network-online.target
RequiresMountsFor=$staging
ConditionPathExists=$evidence/seed.json

[Service]
RuntimeDirectory=agefreighter-p2-postgresql
RuntimeDirectoryMode=0700
LoadCredentialEncrypted=server.key:$config/server.key.cred
ExecStartPre=/usr/bin/install -o $uid -g $gid -m 0600 %d/server.key /run/agefreighter-p2-postgresql/server.key
ExecStart=/usr/bin/docker run --rm --pull never --name afhp2-postgres-source --network host --shm-size 1g --security-opt no-new-privileges:true --mount type=bind,src=$staging/pgdata,dst=/var/lib/postgresql/data --mount type=bind,src=$config/public,dst=/etc/fixture,readonly --mount type=bind,src=/run/agefreighter-p2-postgresql/server.key,dst=/run/fixture-server.key,readonly $image -c listen_addresses=$source_ip -c hba_file=/etc/fixture/pg_hba.conf -c ssl=on -c ssl_min_protocol_version=TLSv1.2 -c ssl_cert_file=/etc/fixture/server.crt -c ssl_key_file=/run/fixture-server.key -c ssl_ca_file=/etc/fixture/client-ca.crt -c default_transaction_read_only=on -c shared_buffers=8GB -c work_mem=32MB -c max_wal_size=16GB
ExecStop=/usr/bin/docker stop --time 60 afhp2-postgres-source
TimeoutStopSec=90
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
chmod 0644 "/etc/systemd/system/$unit"
systemctl daemon-reload
unit_started=true
systemctl start "$unit"
ready=false
for _ in {1..60}; do
    if docker exec --user postgres afhp2-postgres-source pg_isready -q -U postgres -d source &&
        [[ "$(ss -H -ltn 'sport = :5432' | awk '{print $4}')" == "$source_ip:5432" ]]; then
        ready=true
        break
    fi
    sleep 2
done
test "$ready" = true
status=$(docker exec --user postgres afhp2-postgres-source psql -XAtw -U postgres -d source -v ON_ERROR_STOP=1 -c \
    "SELECT current_setting('server_version_num'), current_setting('ssl'), current_setting('default_transaction_read_only'),
        (SELECT count(*) FROM pg_hba_file_rules WHERE error IS NOT NULL)")
test "$status" = '170006|on|on|0'
fingerprint=$(openssl x509 -in "$config/public/server.crt" -outform DER | sha256sum | cut -d' ' -f1)
[[ "$fingerprint" =~ ^[a-f0-9]{64}$ ]]
printf 'P2_POSTGRESQL_SOURCE_READY pg%s %s %s\n' "$major" "$sha" "$fingerprint" >"$evidence/ready.txt"
cp -- "$config/public/server.crt" "$evidence/server.crt"
sync -f "$evidence"
systemctl enable "$unit"
cat "$evidence/ready.txt" >/dev/ttyS0
