#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C

[[ "$(id -u)" == 0 ]]
wave=${P2_POSTGRESQL_WAVE_ID-20261123-w01}
[[ "$wave" =~ ^[0-9]{8}-w(0[1-9]|[1-9][0-9])$ ]] || { echo "Invalid PostgreSQL wave ID" >&2; exit 1; }
case "$(hostname -s)" in
    afhp2-"$wave"-postgresql-pg17) major=17; source_ip=10.86.2.4 ;;
    afhp2-"$wave"-postgresql-pg18) major=18; source_ip=10.86.2.20 ;;
    *) echo "Refusing to configure credentials outside a P2 PostgreSQL loader" >&2; exit 1 ;;
esac
trap 'echo "P2 PostgreSQL client credential setup failed at line $LINENO" >&2' ERR
[[ "$(wc -l </proc/swaps)" == 1 && "$(findmnt -rn -o FSTYPE --target /run)" == tmpfs ]]
persist=/etc/agefreighter-p2-postgresql-client
runtime=/run/agefreighter-p2-postgresql-client
tools=/usr/local/lib/agefreighter-p2-postgresql
unit=agefreighter-p2-postgresql-client.service
work=
cleanup() {
    if [[ -n "$work" ]]; then
        rm -f -- "$work/ca.key" "$work/client.key" "$work/client.csr" "$work/ext" "$work/key.pub" \
            "$work/cert.pub" "$work/source.crt"
        rmdir -- "$work"
    fi
}
trap cleanup EXIT

case "${1:-}" in
    prepare)
        [[ $# == 1 && -r "$tools/horizondb-p2-postgresql-trust.py" ]]
        mkdir -m 0700 "$persist"
        work=$(mktemp -d /run/agefreighter-p2-pg-mtls.XXXXXXXX)
        openssl req -x509 -nodes -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -sha256 -days 3 \
            -subj "/CN=AGEFreighter P2 pg$major loader CA" -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
            -addext 'keyUsage=critical,keyCertSign,cRLSign' -keyout "$work/ca.key" -out "$persist/ca.crt"
        openssl req -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -sha256 \
            -subj /CN=p2_reader -keyout "$work/client.key" -out "$work/client.csr"
        printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' \
            'extendedKeyUsage=clientAuth' >"$work/ext"
        serial=$(openssl rand -hex 16)
        openssl x509 -req -sha256 -days 3 -in "$work/client.csr" -CA "$persist/ca.crt" -CAkey "$work/ca.key" \
            -set_serial "0x$serial" -extfile "$work/ext" -out "$persist/client.crt"
        openssl verify -purpose sslclient -CAfile "$persist/ca.crt" "$persist/client.crt" >/dev/null
        systemd-creds encrypt --with-key=tpm2 --name=client.key "$work/client.key" "$persist/client.key.cred"
        systemd-creds decrypt --name=client.key "$persist/client.key.cred" - | cmp -s "$work/client.key" -
        rm -- "$work/ca.key" "$work/client.key"
        sync -f "$persist"
        cat "$persist/ca.crt"
        ;;
    pin)
        [[ $# == 3 && -s "$persist/client.key.cred" && ! -e "$persist/source.crt" && ! -e "$persist/source-pin.txt" ]]
        [[ "$2" =~ ^[a-f0-9]{64}$ ]]
        read -r marker lane uuid handoff_sha </var/lib/agefreighter-p2/postgresql-staging/handoff.txt
        [[ "$marker" == P2_POSTGRESQL_BUNDLE && "$lane" == "pg$major" && -n "$uuid" && "$handoff_sha" == "$2" ]]
        work=$(mktemp -d /run/agefreighter-p2-pg-trust.XXXXXXXX)
        fingerprint=$(python3 "$tools/horizondb-p2-postgresql-trust.py" "$major" "$2" "$3" "$work/source.crt")
        openssl verify -purpose sslserver -verify_ip "$source_ip" -CAfile "$work/source.crt" "$work/source.crt"
        install -m 0600 "$work/source.crt" "$persist/source.crt"
        printf '%s %s %s\n' "$lane" "$handoff_sha" "$fingerprint" >"$persist/source-pin.txt"
        cat >"/etc/systemd/system/$unit" <<EOF
[Unit]
Description=Restore the TPM-sealed AGEFreighter P2 PostgreSQL reader credential

[Service]
Type=oneshot
RemainAfterExit=yes
RuntimeDirectory=agefreighter-p2-postgresql-client
RuntimeDirectoryMode=0700
LoadCredentialEncrypted=client.key:$persist/client.key.cred
Environment=P2_POSTGRESQL_WAVE_ID=$wave
ExecStart=/bin/bash $tools/horizondb-p2-postgresql-client.sh restore

[Install]
WantedBy=multi-user.target
EOF
        chmod 0644 "/etc/systemd/system/$unit"
        sync -f "$persist"
        systemctl daemon-reload
        systemctl start "$unit"
        systemctl enable "$unit"
        printf 'P2_POSTGRESQL_CLIENT_PINNED %s %s %s\n' "$lane" "$handoff_sha" "$fingerprint"
        ;;
    restore)
        [[ $# == 1 && "${CREDENTIALS_DIRECTORY:-}" == "/run/credentials/$unit" ]]
        test -d "$runtime"
        read -r lane handoff_sha expected <"$persist/source-pin.txt"
        [[ "$lane" == "pg$major" && "$handoff_sha" =~ ^[a-f0-9]{64}$ && "$expected" =~ ^[a-f0-9]{64}$ ]]
        fingerprint=$(openssl x509 -in "$persist/source.crt" -outform DER | sha256sum | cut -d' ' -f1)
        [[ "$fingerprint" == "$expected" ]]
        openssl verify -purpose sslserver -verify_ip "$source_ip" -CAfile "$persist/source.crt" "$persist/source.crt"
        openssl verify -purpose sslclient -CAfile "$persist/ca.crt" "$persist/client.crt"
        work=$(mktemp -d /run/agefreighter-p2-pg-restore.XXXXXXXX)
        openssl pkey -in "$CREDENTIALS_DIRECTORY/client.key" -pubout >"$work/key.pub"
        openssl x509 -in "$persist/client.crt" -pubkey -noout >"$work/cert.pub"
        cmp -s "$work/key.pub" "$work/cert.pub"
        install -m 0600 "$CREDENTIALS_DIRECTORY/client.key" "$runtime/client.key"
        printf 'postgresql://p2_reader@%s:5432/source?sslmode=verify-full&sslrootcert=%s/source.crt&sslcert=%s/client.crt&sslkey=%s/client.key&connect_timeout=10' \
            "$source_ip" "$persist" "$persist" "$runtime" >"$runtime/source.dsn"
        sha256sum "$runtime/source.dsn" | awk '{print "P2_POSTGRESQL_CLIENT_RESTORED " $1}'
        ;;
    *)
        echo "Expected prepare, pin BUNDLE_SHA BOOT_LOG, or systemd-managed restore" >&2
        exit 1
        ;;
esac
