# Compatibility matrix

agefreighter 2.x deliberately has a narrow target compatibility boundary.
Unsupported versions fail during the selected Apache AGE or native SQL/PGQ
capability probe before any graph is changed. Version admission is distinct
from the live release qualification recorded below.

| Component | Supported | Release qualification |
|---|---|---|
| Go | 1.27.x | Linux and macOS CI |
| PostgreSQL for Apache AGE | 14.x through 18.x, in the exact pairings below | Pinned-image matrix; separate managed HorizonDB qualification |
| Apache AGE target | 1.6.x through 1.8.x, in the exact pairings below | Pinned-image matrix; separate managed HorizonDB qualification |
| Native PostgreSQL property-graph target | 19 Beta 3, experimental and digest-pinned | Apple Container arm64 and protected Linux amd64 SQL/PGQ suites |
| PostgreSQL source | 17.x | PostgreSQL 17.6 pinned image |
| Neo4j source | 4.4.48 and 5.26.30 | Fourteen-pair migration matrix using pinned official Community images |
| Cosmos DB for NoSQL | Current Azure service API supported by Azure SDK v1.5 | Controlled Azure integration environment |
| Cosmos DB for Apache Gremlin backing documents | Current `_isEdge`, `_vertexId`, `_sink`, and `_value` document layout through the NoSQL API | Controlled Azure integration environment |

As of 2026-08-28, PostgreSQL majors 14 through 18 are supported upstream.
agefreighter admits only the following Apache AGE release pairings, with live
qualification status recorded per target. A supported PostgreSQL major and a
supported AGE series do not form an admitted target unless the exact pair
appears here.

Neo4j support status and migration-source compatibility are deliberately
separate. Neo4j 4.4 is upstream end-of-life, but remains an important migration
source. agefreighter qualifies the final 4.4 patch and the current 5.26 LTS
patch using the following official Community image indexes.

| Neo4j source | Lifecycle | Qualification artifact | Version observed in qualification |
|---|---|---|---|
| 4.4 | Upstream support ended 2025-11-30; migration source only | `neo4j@sha256:5098db94262985f26a71d4ff573116cf893bce636e879bceb8ec9ba02a5a1553` | Neo4j Community 4.4.48 |
| 5.26 LTS | Upstream LTS receives hotfixes through 2028-06-06 | `neo4j@sha256:037cf5756f0135cbfd66b739b6df7c7c4bb100f9ce11602f6f9538e17e02c74d` | Neo4j Community 5.26.30 |

| PostgreSQL target | Apache AGE target | Qualification artifact | Version observed in qualification |
|---|---|---|---|
| 14.x | 1.6.x | `apache/age@sha256:d840e88fdc3ba9f60b6beeccec4576f66b73081c69d1f4d794bbde67c69bcb57` | PostgreSQL 14.20, AGE 1.6.0 |
| 15.x | 1.6.x | `apache/age@sha256:bd653255f4b9449c3f52bac3849524069cf83a6d867a25b1fc6d8535171498b7` | PostgreSQL 15.15, AGE 1.6.0 |
| 16.x | 1.6.x | `apache/age@sha256:16aa423d20a31aed36a3313244bf7aa00731325862f20ed584510e381f2feaed` | PostgreSQL 16.10, AGE 1.6.0 |
| 17.x | 1.6.x | `apache/age@sha256:fe8b33905a61549a067f8512808b88011bdcaa82ab65d8788f39fb07a04aa5be` | PostgreSQL 17.7, AGE 1.6.0 |
| 17.x | 1.7.x | `apache/age@sha256:92a5d223965bc2e436f9eee436e0bd2c0d81f3b59124b3d197ec94706f3450a8` | PostgreSQL 17.11, AGE 1.7.0 |
| 18.x | 1.7.x | `apache/age@sha256:e7de1717e487dac7c1be93a1cd5360a2cf07ff4170342c2af2ac4713c21baf00` | PostgreSQL 18.1, AGE 1.7.0 |
| 18.x | 1.8.x | `apache/age@sha256:c7255d32a10de6b5d84daa12346aa545e062b223fa3e574fe96a5c428f249894` | PostgreSQL 18.6, AGE 1.8.0 |
| 17.x | 1.8.x | Azure HorizonDB managed service; admitted starting in 2.4.2 | PostgreSQL 17.11, AGE 1.8.0; tiny, P0-P2, and Neo4j-scoped P3 qualification below |
| 18.x | 1.8.x | Azure HorizonDB managed service | PostgreSQL 18.6, AGE 1.8.0; tiny, P0-P2, and Neo4j-scoped P3 qualification below |

Azure HorizonDB became generally available in November 2026. Its
[extension matrix](https://learn.microsoft.com/azure/horizondb/extensions/concepts-extensions-by-engine)
lists AGE 1.8.0 for PostgreSQL 17 and PostgreSQL 18. PostgreSQL 18 and AGE
remain marked Preview in that service documentation; service GA does not
change those individual feature statuses. The PostgreSQL 18 pinned-image
result above does not qualify HorizonDB.

The managed-service qualification records the actual server and extension
versions, region, compute configuration, build, and results instead of a
container-image digest. It requires the six source configurations (CSV,
PostgreSQL 17, both Neo4j versions, Cosmos NoSQL, and Gremlin backing documents
through the NoSQL API) against both managed target versions. No native Cosmos
Gremlin protocol support is implied. The PostgreSQL 17 admission change is
covered by unit and diagnostic-probe regressions, but those are not substitutes
for this twelve-path live qualification.

On 2026-11-18, all twelve managed-service routes passed in Japan East with
exactly 160 vertices and 400 edges per route, zero failed batches, built-in
verification and full canonical digest comparisons. Each target used one
2-vCore writer without HA, HorizonDB build `532bbf654b7`, verified TLS and
managed-identity authentication. The 24 selected existing top-level mode,
typed-property and recovery scenarios also passed (66 including subtests),
without skips. Failed preparation attempts and the two corrected test-harness
issues are retained separately; they are not counted as passes. See the
[machine-readable qualification evidence](../../production-simulation/docs/horizondb-tiny-20261118.json)
and the
[HorizonDB qualification plan](../../production-simulation/docs/horizondb-parallel-plan.md).
Subsequent runs recorded in
[`production-simulation/results/horizondb/`](../../production-simulation/results/horizondb/README.md)
completed P0 (`60/60` cases, 458K records), P1 (`60/60` cases, 5.6M records
with timed Entra credential renewal), P2 (`62/62` cases, 56M records including
`14/14` fault-injection recovery cases), and Neo4j-scoped P3 (`4/4` 560M-record
lanes from Neo4j 4.4.48 and 5.26.30 with `8/8` chained recovery faults).
Non-Neo4j P3 sources, HA, and Private Link remain outside this qualification
scope. The live Private Link creation failed with a
provider API-version mismatch; HorizonDB used a dedicated single-NAT-IPv4
firewall during qualification, then public access was disabled again. Cosmos
remained private. Pool stop/restart APIs returned `PowerOperationNotEnabled`;
no automatic HorizonDB compute-cost cap is claimed.

HorizonDB is an explicit CLI LoadJob target. The VS Code guided provisioning
workflow still deploys its existing private PostgreSQL 18 Flexible Server
target, and its pinned 2.4.0 Linux runner is not implicitly upgraded.

Apache AGE 1.4.x and 1.5.x release artifacts for currently supported
PostgreSQL majors were also evaluated. They are not supported migration
targets: their label lifecycle and incremental-write behavior do not satisfy
the current adapter contracts.

The upstream source of truth is the
[PostgreSQL versioning policy](https://www.postgresql.org/support/versioning/)
and the
[Apache AGE release list](https://github.com/apache/age/releases). PostgreSQL
14 reaches upstream end of life on 2026-11-12; this matrix must be revised by
that date rather than silently continuing support.

The weekly and manually runnable `AGE compatibility` workflow executes the full
cross-product of the two Neo4j sources and seven PostgreSQL/AGE targets: fourteen
migration configurations in total. Each configuration exercises Neo4j streaming,
explicit mappings, schema discovery, create, replace, append, upsert, metadata,
and target recovery contracts. Official release images are pinned by
multi-architecture digest.

The experimental native target was qualified on Apple Container 1.0.0 with
`postgres:19beta3@sha256:a48b19841e04b35b72a25e9a94314ac80546d32b5e2e3cd9279390cbd8a99572`
(`linux/arm64` manifest
`sha256:d2803db84af749f279166b231e05a92c7d5ef991540cb292a76fb41af997ebd4`),
PostgreSQL `server_version_num` 190000. The suite covers create, replace,
append (`error` and `ignore-identical`), all three upsert property modes,
concurrent-writer exclusion, interrupted replacement and same-job resume,
relational constraints, directed and undirected `GRAPH_TABLE`, metadata
v14-to-v21 upgrade, and nineteen target-corruption cases. The authenticated
Cosmos qualification additionally covers NoSQL create, replace, append, and
upsert plus Gremlin backing documents, with the existing Cosmos-to-AGE path as
a control. The protected Linux amd64 replay is retained in
[Azure integration run 33826089190](https://github.com/rioriost/agefreighter/actions/runs/33826089190).
It is not a supported
production target while PostgreSQL 19 is pre-release, and PostgreSQL 19 GA
requires a fresh digest-pinned qualification before this status can change.

The 2.2 metadata schema is v21. Read-only lifecycle and report commands accept
compatible v14 through v21 metadata without migration; `load` and `resume`
upgrade it through v21. Version 15 stores one bounded, non-secret connector
telemetry summary per completed job. Version 16 adds bounded diagnostic history,
written only by explicit `doctor --persist`. Version 17 adds migration-snapshot
fingerprints and aggregate per-batch/per-label verification counters.
Version 18 records the target backend and schema, version 19 adds native
property-graph generation and label mappings, version 20 stores ranged digest
baselines, and version 21 adds active, loading, superseded, and retained-backup
lifecycle states with a single-active-generation constraint.
Resolved-mapping snapshot version 2 adds per-label external-identity coverage;
version 1 snapshots remain readable, with edge reverse-coverage checks reported
as unavailable rather than inferred.
Per-label rows record completeness and provenance; migrating a v14-v16 job
does not synthesize missing historical counters.
`doctor history` marks v14/v15 history
unavailable rather than migrating. Newer-than-supported metadata fails closed.
Only `load` and `resume` invoke metadata migration. Diagnostic and lifecycle
read paths inspect v14-v21 without changing it. Once a 2.2 writer upgrades a
target to v21, older binaries whose maximum metadata version is lower reject
that target as newer than supported; upgrade every writer before the first 2.2
`load` or `resume`.

Compatibility does not imply support for arbitrary Neo4j patches or combinations
within other PostgreSQL or AGE major/minor lines. Adding a source requires a
pinned official multi-architecture Neo4j image. Adding a container target
requires a pinned official multi-architecture AGE release image and a complete
cross-product compatibility run. Managed
HorizonDB targets require the separate live qualification described above.
Both require an update to this document before claiming qualification.
