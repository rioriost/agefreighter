#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
TYPES = {
    "string": "text", "int64": "bigint", "float64": "double precision",
    "boolean": "boolean", "string[]": "jsonb", "int64[]": "jsonb",
}
PSQL = [
    "docker", "exec", "-i", "--user", "postgres", "afhp2-postgres-seed",
    "psql", "-XAtw", "-U", "postgres", "-d", "source", "-v", "ON_ERROR_STOP=1",
]


def identifier(name):
    if not IDENTIFIER.fullmatch(name):
        raise ValueError(f"invalid PostgreSQL fixture identifier: {name!r}")
    return f'"{name}"'


def table_sql(schema, table):
    name = identifier(table["name"])
    columns, types = table["columns"], table["types"]
    if (
        not columns or len(set(columns)) != len(columns) or not set(types).issubset(columns)
        or types.get("source_key") != "int64" or table["csv"] != table["name"] + ".csv"
    ):
        raise ValueError(f"invalid portable PostgreSQL table: {name}")
    if not set(types.values()).issubset(TYPES):
        raise ValueError(f"unsupported PostgreSQL fixture type: {name}")
    fields = [identifier(col) for col in columns]
    ddl = [
        f"{field} {TYPES[types.get(col, 'string')]}" + (" PRIMARY KEY" if col == "source_key" else "")
        for field, col in zip(fields, columns)
    ]
    target = f"{identifier(schema)}.{name}"
    return target, ",".join(ddl), ",".join(fields)


def sql(command, stream=None):
    return subprocess.run(
        [*PSQL, "-c", command], stdin=stream, stdout=subprocess.PIPE,
        text=True, timeout=3600, check=True,
    ).stdout.strip()


def seed(bundle, evidence):
    if sql("SHOW server_version_num") != "170006":
        raise ValueError("the isolated source must run PostgreSQL 17.6")
    sql(
        "CREATE ROLE p2_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS; "
        "REVOKE ALL ON DATABASE source FROM PUBLIC; REVOKE ALL ON SCHEMA public FROM PUBLIC; "
        "GRANT CONNECT ON DATABASE source TO p2_reader; ALTER ROLE p2_reader SET default_transaction_read_only = on"
    )
    datasets = {}
    for dataset in ("base", "append", "upsert"):
        schema = f"hs_p2_pg_{dataset}"
        scoped_schema = identifier(schema)
        folder = bundle / "fixtures" / dataset
        manifest = json.loads((folder / "portable-manifest.json").read_bytes())
        sql(f"CREATE SCHEMA {scoped_schema}")
        tables = {}
        for table in manifest["tables"]:
            target, ddl, fields = table_sql(schema, table)
            sql(f"CREATE TABLE {target} ({ddl})")
            with (folder / table["csv"]).open("rb") as stream:
                status = sql(rf"COPY {target} ({fields}) FROM STDIN WITH (FORMAT CSV, HEADER MATCH, NULL '\N')", stream)
            rows = table["rows"]
            if status != f"COPY {rows}" or sql(f"SELECT count(*) FROM {target}") != str(rows):
                raise ValueError(f"PostgreSQL COPY or source row count differs: {target}: {status}")
            sql(f"ANALYZE {target}")
            tables[table["name"]] = rows
            usage = shutil.disk_usage(bundle)
            if 5 * usage.free <= usage.total:
                raise ValueError("source disk usage reached the 80 percent stop")
        sql(f"GRANT USAGE ON SCHEMA {scoped_schema} TO p2_reader; "
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {scoped_schema} TO p2_reader")
        datasets[dataset] = {"schema": schema, "fixtureRootSha256": manifest["fixtureRoot"], "rows": tables}
    sealed = hashlib.sha256((bundle / "bundle-receipt.json").read_bytes()).hexdigest()
    with evidence.open("x") as stream:
        json.dump({"serverVersionNum": 170006, "bundleSha256": sealed, "datasets": datasets}, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Require the verified source bundle and new source seed receipt path")
    seed(Path(sys.argv[1]), Path(sys.argv[2]))
