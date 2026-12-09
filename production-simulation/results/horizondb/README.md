# Azure HorizonDB Qualification Results

This directory records the production-simulation qualification results targeting **Azure HorizonDB** (`Microsoft.HorizonDb/clusters`, PostgreSQL `17.11` and `18.6` with Apache AGE `1.8.0` and Microsoft Entra authentication).

These results are intentionally separated from the earlier **Azure Database for PostgreSQL Flexible Server** (PostgreSQL 18 + Apache AGE 1.7) summaries under [`../summaries/`](../summaries/).

---

## Qualification Overview

| Phase | Scale (Base Graph) | Source Matrix | Target Matrix | Cases / Lanes | Status | Summary Report |
| --- | --- | --- | --- | --- | --- | --- |
| **Tiny** | `160` vertices + `400` edges (`560` records) | CSV, PostgreSQL 17, Neo4j 4.4.48, Neo4j 5.26.30, Cosmos DB NoSQL, Cosmos DB Gremlin backing docs (`6` sources) | HorizonDB PG17 (`17.11`) & PG18 (`18.6`) + AGE `1.8.0` (`2` targets) | `12/12` routes + tiny regression suite | **PASS** | [`tiny-20261118.md`](tiny-20261118.md) |
| **P0** | `100,000` vertices + `358,000` edges (`458,000` base / `462,580` delta records) | All `6` sources (`csv`, `postgres`, `neo4j44`, `neo4j526`, `cosmos`, `gremlin`) | HorizonDB PG17 (`17.11`) & PG18 (`18.6`) + AGE `1.8.0` | `60/60` cases (`12` routes × `5` modes: `create`, `replace`, `append`, `upsert`, `resume`) | **PASS** | [`p0-20261119.md`](p0-20261119.md) |
| **P1** | `1,600,000` vertices + `4,000,000` edges (`5,600,000` base / `5,656,000` delta records) | All `6` sources (`csv`, `postgres`, `neo4j44`, `neo4j526`, `cosmos`, `gremlin`) | HorizonDB PG17 (`17.11`) & PG18 (`18.6`) + AGE `1.8.0` | `60/60` cases (`12` routes × `5` modes) + timed credential renewal gate | **PASS** | [`p1-20261123.md`](p1-20261123.md) |
| **P2** | `16,000,000` vertices + `40,000,000` edges (`56,000,000` base / `56,560,000` delta records) | All `6` sources (`csv`, `postgres`, `neo4j44`, `neo4j526`, `cosmos`, `gremlin`) | HorizonDB PG17 (`17.11`) & PG18 (`18.6`) + AGE `1.8.0` | `62/62` cases (`48/48` clean modes + `14/14` fault-injection recovery cases across all `4` fault types) | **PASS** | [`p2-20261207.md`](p2-20261207.md) |
| **P3** *(Neo4j-only)* | `160,000,000` vertices + `400,000,000` edges (`560,000,000` records, `64` shards) | Neo4j `4.4.48`, Neo4j `5.26.30` (`2` sources) | HorizonDB PG17 (`17.11`) & PG18 (`18.6`) + AGE `1.8.0` | `4/4` lanes (`clean` + `2` chained recovery faults per lane = `8/8` faults) | **PASS** | [`p3-20261209.md`](p3-20261209.md) |

---

## Canonical Ranged Digest Oracles (`seed = 20260829`)

Every qualification phase verifies full-graph canonical equivalence using `rangedigest` over 100,000-record leaf ranges (`agtype` canonicalized, independent of physical `graphid` assignment):

| Phase | Mode / Dataset | Leaf Ranges | Ordinary Source Root (`csv`, `postgres`, `neo4j44`, `neo4j526`, `cosmos`) | Partition-Aware Gremlin Root (`gremlin`) |
| --- | --- | ---: | --- | --- |
| **Tiny** | Base (`560` records) | `1` | `540b4940682daf607a909198048457212302efd1c54f701697c556dd57e77cd1` | `1657c8a13b6add49113b06fc522ee495a3f66fd647e76d86f2cacb2eb34d874e` |
| **P0** | Base (`create` / `replace` / `resume`, `458,000` records) | `9` | `e3ba24bcb05a138e6ab46ff6ddca0cda93872e4e74e40d4541c89dd4c6ab4fb4` | `d5add6d5f85be1738e54d84ccdf0d4400ac59c6fbfcdf3615e738cc0a010f03e` |
| **P0** | `+1%` Append (`462,580` records) | `18` | `8b645c2f59670d8b677fc8acdd22cd77ee52ca3fedbd550130c6a89a68440675` | `f36ce7cc1cedb8fabda6a5b5e8184c962539448afcfc7db3bd1cc24ade86e21a` |
| **P0** | `+1%` Upsert (`462,580` records) | `18` | `7061ff76ae2dbeeb35a188d3f6d366f28486f2d33c230adfc470419b8b53762a` | `b304d7abb738711bf0e61b69b9f337d8adb072bbf9ae7e5cb0db303b63042df9` |
| **P1** | Base (`create` / `replace` / `resume`, `5,600,000` records) | `59` | `f6831001c6760c38768621c39a76e837e84fb1e544d4685360fc4c923d465b25` | Verified via `rangedigest compare --gremlin` (`59` ranges) |
| **P1** | `+1%` Append / Upsert (`5,656,000` records) | `68` | Verified against frozen P1 delta oracles (`68` ranges) | Verified via `rangedigest compare --gremlin` (`68` ranges) |
| **P2** | Base (`create` / `replace` / `resume`, `56,000,000` records) | `561` | `c546ef41943f957299ede2d8e07d42925ee58ee69ed13a425e18c922ff67ddd3` | `9ff77c43afdc25702da9ba676810d5ab287ac1a53e25c86b51bf71c23ebde74f` |
| **P2** | `+1%` Append (`56,560,000` records) | `577` | `4d3be197a035ff889fa392db0dd2e359272b85f4b7e2f4318881ee478be10935` | `94fa17efaa8b73915d7280a5e5a163efdf7888687e4246ce14a064784d79d295` |
| **P2** | `+1%` Upsert (`56,560,000` records) | `577` | `d418c7db850f7f291c63c992605e4f58f43289b9d20389b2b7d484d953a50d26` | `cf7e6dcbfaa82d265127ca31eb294beaeaa0e49e845c2ba383ec88a1de6e52d8` |
| **P3** | Base (`clean` / `recovery`, `560,000,000` records) | `5,600` | `0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba` | N/A (P3 scoped to Neo4j 4.4.48 & 5.26.30) |

---

## Production Bugs Found and Fixed During HorizonDB Qualification

1. **Cosmos DB / Gremlin resume worker route (`2e9d8a8` → `32f944c`, P0)**:
   - Added `SourceCosmos` handling in the checkpoint resume worker so interrupted Cosmos DB NoSQL and Gremlin backing-document migrations resume from durable checkpoints under the original job ID.
2. **Cosmos DB mid-page checkpoint resume byte-accounting bug (`internal/source/cosmos/iterator.go`, Wave W19 P2)**:
   - When `skipCount > 0` skipped already-committed records at the beginning of a resumed Cosmos DB continuation page, `pageBytes` previously included the skipped records' bytes and over-incremented `SourceCursor.BytesRead`. Fixed to measure only the post-skip slice (`rawItems[skipCount:]`), added unit regression test `TestVertexIteratorMidPageResumeBytesRead`, and verified live in Wave W19 (`20261207-w19`).

---

## Resource Lifecycle and Clean Down

All Azure qualification waves (`tiny`, `P0`, `P1`, `P2` W01–W19, and `P3` W20) and the support resource group `rg-agefreighter-horizon-tiny-20261118` have been verified and deleted after preserving sanitized qualification evidence locally.
