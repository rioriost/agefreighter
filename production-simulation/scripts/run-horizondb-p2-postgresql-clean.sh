#!/bin/bash
set -euo pipefail
umask 077

evidence=/var/lib/agefreighter-p2
tool=/usr/local/lib/agefreighter-p2-postgresql/qualification.test
unit=agefreighter-p2-postgresql-clean.service
admission="$evidence/postgresql-clean-admission.json"
log="$evidence/postgresql-clean.log"
dropin=/etc/needrestart/conf.d/99-agefreighter-p2-postgresql-clean.conf
mountpoint=/mnt/agefreighter-p2

fail() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 1 && ( "$1" == start || "$1" == run ) && $(id -u) == 0 ]] ||
    fail "Require root and one phase: start or run"
phase=$1
[[ -f "$admission" && ! -L "$admission" && -x "$tool" && ! -L "$tool" ]] ||
    fail "Require the admitted PostgreSQL clean suite and executable"

deadline=$(python3 - "$admission" <<'PY'
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import socket
import sys

def require(ok, message):
    if not ok:
        raise SystemExit(message)

permit = json.loads(Path(sys.argv[1]).read_bytes())
wave, major = permit["waveId"], permit["postgresqlMajor"]
require(re.fullmatch(r"[0-9]{8}-w(0[1-9]|[1-9][0-9])", wave) and type(major) is int and major in (17, 18)
        and socket.gethostname() == f"afhp2-{wave}-postgresql-pg{major}", "Not the admitted PostgreSQL loader")
with Path("/usr/local/lib/agefreighter-p2-postgresql/qualification.test").open("rb") as binary:
    require(hashlib.file_digest(binary, "sha256").hexdigest() == permit["executableSha256"],
            "The clean suite executable does not match admission")
deadline = datetime.fromisoformat(permit["deadlineUtc"])
require(deadline.utcoffset() is not None, "A zoned lease deadline is required")
print(int(deadline.timestamp()))
PY
)
seconds=$((deadline - $(date -u +%s) - 900))
# Keep the 12h16m clean-suite admission and the separate 15m retirement reserve.
(( seconds >= 43260 && seconds <= 56700 )) || fail "Original lease cannot accommodate the clean suite"

if [[ "$phase" == start ]]; then
    [[ ! -e "$log" && ! -e "$evidence/postgresql-results" && ! -e "$evidence/postgresql-clean-claimed" ]] ||
        fail "Refusing to restart an existing PostgreSQL clean suite"
    findmnt -rn -o OPTIONS --mountpoint "$mountpoint" | grep -Eq '(^|,)ro(,|$)' ||
        fail "PostgreSQL fixtures are not mounted read-only"
    systemctl is-active --quiet agefreighter-p2-postgresql-client.service ||
        fail "The sealed PostgreSQL client is not active"
    [[ -d /etc/needrestart/conf.d && ! -e "$dropin" && ! -L "$dropin" ]] ||
        fail "Require an unused needrestart drop-in on the disposable loader"
    [[ $(systemctl show apt-daily-upgrade.service -p ActiveState --value) == inactive ]] ||
        fail "Wait for the guest's current unattended upgrade to finish"
    (set -o noclobber; cat >"$dropin" <<'NEEDRESTART'
$nrconf{override_rc}{qr(^agefreighter-p2-postgresql-clean\.service$)} = 0;
NEEDRESTART
    )
    [[ $(systemctl show apt-daily-upgrade.service -p ActiveState --value) == inactive ]] ||
        fail "An unattended upgrade started before admission"
    systemd-run --unit="$unit" --no-block --property=RuntimeMaxSec="$seconds" \
        --property=LimitCORE=0 --property=UMask=0077 --property=MemoryMax=3G --property=MemorySwapMax=0 \
        --property=StandardOutput=append:"$log" --property=StandardError=inherit \
        --working-directory=/var/lib/agefreighter-p2-postgresql-build/candidate \
        /bin/bash "$(realpath -- "$0")" run
    for _ in {1..8}; do
        if systemctl is-active --quiet "$unit" && [[ -d "$evidence/postgresql-clean-claimed" ]]; then
            echo 'P2_POSTGRESQL_CLEAN_STARTED active'
            exit 0
        fi
        sleep 2
    done
    fail "Clean suite did not become active; inspect its private service log"
fi

[[ -n ${INVOCATION_ID:-} && $(systemctl show "$unit" -p InvocationID --value) == "$INVOCATION_ID" ]] ||
    fail "The clean suite must run as the admitted systemd service"
mkdir -m 0700 "$evidence/postgresql-clean-claimed" ||
    fail "The clean suite already claimed this attempt; no migration will be replayed"
sync -f "$evidence/postgresql-clean-claimed"
export AGEFREIGHTER_HORIZON_P2_POSTGRES_MIGRATION_ADMISSION=$admission
"$tool" -test.v -test.run='^TestHorizonDBP2PostgreSQLMigrateClean$' -test.timeout="${seconds}s"

python3 - "$evidence/postgresql-results" <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

output = Path(sys.argv[1])
suite = output / "clean-suite.json"
with (output / "process-completed.json").open("x") as receipt:
    proof = {"suiteSha256": hashlib.sha256(suite.read_bytes()).hexdigest(),
             "exitCode": 0, "recordedAtUtc": datetime.now(timezone.utc).isoformat()}
    json.dump(proof, receipt, separators=(",", ":"))
    receipt.write("\n")
    receipt.flush()
    os.fsync(receipt.fileno())
directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(directory)
finally:
    os.close(directory)
PY
