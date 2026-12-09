#!/bin/bash
set -eEuo pipefail
umask 077
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin

[[ $# == 6 && "$(id -u)" == 0 && "$(dpkg --print-architecture)" == amd64 ]]
case "$(hostname -s)" in
    afhp2-20261202-w01-neo4j44-pg17|afhp2-20261202-w01-neo4j44-pg18) ;;
    *) echo "Refusing to build Neo4j fixtures outside the original loader" >&2; exit 1 ;;
esac
for digest; do [[ "$digest" =~ ^[a-f0-9]{64}$ ]]; done
tools=/usr/local/lib/agefreighter-p2-neo4j
parts=/var/lib/agefreighter-p2-neo4j44-delivery
build=$parts/build
evidence=/var/lib/agefreighter-p2
base=fb7210b3dc961df26949db905943e083f8c5e4d0
[[ ! -e "$evidence" && ! -L "$evidence" ]]
mkdir -m 0700 "$build" "$tools"
exec 3>&1 4>&2
exec >"$build/bootstrap.log" 2>&1
trap 'echo "Neo4j fixture preparation failed at line $LINENO; inspect private evidence" >&4' ERR

curl -fsSL --connect-timeout 10 --max-time 150 --retry 2 \
    https://go.dev/dl/go1.27.4.linux-amd64.tar.gz -o "$build/go.tar.gz"
printf '7226736c2339719cda28fbf3a54d71aa63bcefe376e98cef00034268dab24840  %s\n' "$build/go.tar.gz" |
    sha256sum --strict -c
tar -xzf "$build/go.tar.gz" -C "$build"
candidate=$build/candidate
git init -q "$candidate"
git -C "$candidate" fetch --quiet --depth=1 https://github.com/rioriost/agefreighter.git "$base"
[[ "$(git -C "$candidate" rev-parse FETCH_HEAD)" == "$base" ]]
git -C "$candidate" checkout --quiet --detach "$base"

python3 - "$parts/bundle.gz" "$candidate" "$build/portable-overlay" "$tools" <<'PY'
import gzip
import json
from pathlib import Path
import re
import sys

archive, checkout, portable, tools = map(Path, sys.argv[1:])
with gzip.open(archive, "rb") as stream:
    data = stream.read(1_000_001)
if len(data) > 1_000_000:
    raise SystemExit("sealed loader sources exceed their decompression limit")
files = json.loads(data)
guest_files = {
    "bootstrap-horizondb-p2-csv.sh", "bootstrap-horizondb-p2-neo4j44.sh",
    "horizondb-p2-neo4j44-trust.py", "horizondb_p2_launcher.py", "horizondb-p2-neo4j44-source-before.py",
    "horizondb-p2-neo4j44-writer-guest.py", "run-horizondb-p2-neo4j-clean.py", "horizondb-p2-neo4j44-clean-evidence.py",
}
if not guest_files <= files.keys() or "probe-src/main.go" not in files:
    raise SystemExit("sealed loader source is incomplete")
for name, text in files.items():
    if name in guest_files:
        path, mode = tools / name, "xb"
    elif name == "probe-src/main.go":
        path, mode = checkout / "production-simulation/cmd/horizon-writer-probe/main.go", "xb"
    elif re.fullmatch(r"go-overlay/production-simulation/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.go", name):
        path, mode = checkout / name.removeprefix("go-overlay/"), "wb"
    elif re.fullmatch(r"portable-overlay/(?:cmd/portablefixture|internal/rangedigest)/[A-Za-z0-9_]+\.go", name):
        path, mode = portable / name.removeprefix("portable-overlay/"), "xb"
    else:
        raise SystemExit(f"unexpected sealed loader entry: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as stream:
        stream.write(text.encode("utf-8"))
PY

export GOTOOLCHAIN=local GOFLAGS='' GOWORK=off GOENV=off CGO_ENABLED=0 GOOS=linux GOARCH=amd64 GOAMD64=v1
export GOPATH="$build/gopath" GOCACHE="$build/go-cache"
cd "$candidate"
go="$build/go/bin/go"
timeout --kill-after=15s 12m "$go" test -c -trimpath -buildvcs=false -o "$tools/qualification.test" ./production-simulation
timeout --kill-after=15s 12m "$go" build -trimpath -buildvcs=false -o "$tools/horizon-writer-probe" ./production-simulation/cmd/horizon-writer-probe
cp -r "$build/portable-overlay/." production-simulation/
timeout --kill-after=15s 12m "$go" build -trimpath -buildvcs=false -o "$tools/portablefixture-delta" ./production-simulation/cmd/portablefixture
printf '%s  %s\n' "$1" "$tools/qualification.test" "$2" "$tools/horizon-writer-probe" "$3" "$tools/portablefixture-delta" |
    sha256sum --strict -c
chmod 0700 "$tools/qualification.test" "$tools/horizon-writer-probe" "$tools/portablefixture-delta"
bash "$tools/bootstrap-horizondb-p2-csv.sh" --neo4j44-fixtures "$3" >"$build/fixture-status.txt"
printf '%s  %s\n' "$4" "$evidence/base-digest.json" "$5" "$evidence/append-digest.json" "$6" "$evidence/upsert-digest.json" |
    sha256sum --strict -c
sync -f "$tools"
cat "$build/fixture-status.txt" >&3
