"""Pack sealed source files into bounded inline deliveries, not binary uploads."""

import base64
import gzip
import json
import re


BASE = "fb7210b3dc961df26949db905943e083f8c5e4d0"
CHUNK_SIZE = 43_000
CHUNK_LIMIT = 4
BUILD = "bootstrap-horizondb-p2-neo4j44-fixtures.sh"
TOOLS = "/usr/local/lib/agefreighter-p2-neo4j"
PARTS = "/var/lib/agefreighter-p2-neo4j44-delivery"
ADMISSION_SOURCE = "go-overlay/production-simulation/horizondb_p2_neo4j_test.go"
CLEAN_SOURCE = "go-overlay/production-simulation/horizondb_p2_neo4j_migration_test.go"
PROBE_SOURCE = "probe-src/main.go"
GUEST_FILES = (
    "bootstrap-horizondb-p2-csv.sh", "bootstrap-horizondb-p2-neo4j44.sh",
    "horizondb-p2-neo4j44-trust.py", "horizondb_p2_launcher.py",
    "horizondb-p2-neo4j44-source-before.py", "horizondb-p2-neo4j44-writer-guest.py",
    "run-horizondb-p2-neo4j-clean.py", "horizondb-p2-neo4j44-clean-evidence.py",
)
PORTABLE_OVERLAY = (
    "cmd/portablefixture/main.go",
    *(f"internal/rangedigest/{name}.go" for name in
      ("compare", "csv", "fixture", "gremlin_documents", "gremlin_fixture", "scenario")),
)


def pack(candidate, entries, pinned, require, *, wave, source_ips):
    require(pinned(candidate / "BASE_COMMIT", entries["BASE_COMMIT"]) == (BASE + "\n").encode(),
            "loader assets must derive from the original public build base")
    overlay = sorted(name for name in entries if name.startswith("go-overlay/"))
    require(overlay and all(re.fullmatch(r"go-overlay/production-simulation/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.go", name)
                            for name in overlay), "expected a sealed, scoped qualification overlay")
    paths = (*overlay, *(f"portable-overlay/{name}" for name in PORTABLE_OVERLAY), PROBE_SOURCE, *GUEST_FILES)
    files = {name: pinned(candidate / name, entries[name]).decode("utf-8") for name in paths}
    require({ADMISSION_SOURCE, CLEAN_SOURCE} <= files.keys(), "missing the sealed Go clean lane admission")
    expected = [
        (ADMISSION_SOURCE, "p2Neo4j44CleanWave", f'"{wave}"'),
        *((ADMISSION_SOURCE, f"p2Neo4j44CleanPG{major}", f'"{ip}"') for major, ip in source_ips.items()),
        (CLEAN_SOURCE, "p2Neo4j44CleanProfile", 'p2Neo4j44CleanWave + "-neo4j44-clean-6h"'),
        (PROBE_SOURCE, "neo4j44Wave", f'"{wave}"'),
    ]
    for path, name, value in expected:
        declarations = re.findall(rf"(?m)^[ \t]*(?:const[ \t]+)?{name}[ \t]*=[ \t]*([^\r\n]+)$", files[path])
        require([entry.strip() for entry in declarations] == [value],
                f"sealed Go admission {name} differs from the reviewed scope")
    encoded = json.dumps(files, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    require(len(encoded) <= 1_000_000, "loader source exceeds the decompression limit")
    data = base64.b64encode(gzip.compress(encoded, compresslevel=9, mtime=0))
    require(0 < len(data) <= CHUNK_LIMIT * CHUNK_SIZE, "sealed source exceeds the reviewed inline capacity")
    return {f"loader-part-{i // CHUNK_SIZE + 1}.b64": data[i:i + CHUNK_SIZE]
            for i in range(0, len(data), CHUNK_SIZE)}
