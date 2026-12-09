# Production simulation

This directory owns the review-gated qualification of agefreighter migrations
at production scale. The target workload contains exactly 160,000,000 vertices
and 400,000,000 edges. It is loaded from both Neo4j 4.4.48 and Neo4j 5.26.30
into one approved Azure Database for PostgreSQL Flexible Server configuration:
PostgreSQL 18 with Apache AGE 1.7.

No large run is automatic. The repository assets must be reviewed, the 1% and
10% capacity gates must pass, and a human must approve the Azure deployment and
each migration run. The scripts reject live operations unless
`PRODUCTION_SIMULATION_APPROVAL` has the exact value documented in the
[runbook](docs/runbook.md).

## Directory map

| Path | Purpose |
| --- | --- |
| [`docs/test-plan.md`](docs/test-plan.md) | Scope, phases, topology, and test matrix |
| [`docs/dataset.md`](docs/dataset.md) | Supply-chain schema and generation rules |
| [`docs/fixture-calibration.md`](docs/fixture-calibration.md) | Synthetic representativeness decision and limits |
| [`docs/acceptance.md`](docs/acceptance.md) | Metrics, correctness checks, stop and pass criteria |
| [`docs/runbook.md`](docs/runbook.md) | Review, deployment, execution, recovery, and cleanup procedure |
| `cmd/fixturegen` | Deterministic sharded CSV generator and manifest verifier |
| `cmd/rangedigest` | Independent fixture/AGE canonical range-digest verifier |
| `internal/fixture` | Tested dataset model and streaming generator implementation |
| `configs` | Static jobs and reviewed discovery snapshots for both Neo4j versions |
| `infra` | Review-only Azure deployment contract and parameters |
| `scripts` | Safe entry points for validation, generation, and live runs |
| `results/summaries` | Small reviewed result summaries for Azure Database for PostgreSQL Flexible Server |
| [`results/horizondb`](results/horizondb/README.md) | Small reviewed result summaries for Azure HorizonDB (`tiny`, `P0`, `P1`, `P2`, `P3`) |

Completed live-phase reports (Azure Database for PostgreSQL Flexible Server, PostgreSQL 18 + AGE 1.7):

- [P0 result](results/summaries/p0-20260829.md)
- [P1 result](results/summaries/p1-20260830.md)
- [P2 result](results/summaries/p2-20260830.md)
- [P3 result](results/summaries/p3-20260831.md)
- [P3 chronological record](results/summaries/p3-progress.md)

Completed live-phase reports (Azure HorizonDB, PostgreSQL 17.11 & 18.6 + AGE 1.8.0):

- [HorizonDB qualification index](results/horizondb/README.md)
- [Tiny result (`12/12` routes)](results/horizondb/tiny-20261118.md)
- [P0 result (`60/60` cases across `12/12` routes)](results/horizondb/p0-20261119.md)
- [P1 result (`60/60` cases across `12/12` routes + credential renewal)](results/horizondb/p1-20261123.md)
- [P2 result (`62/62` cases across `12/12` routes)](results/horizondb/p2-20261207.md)
- [P3 result (`4/4` Neo4j 4.4.48 / 5.26.30 × PG17 / PG18 lanes)](results/horizondb/p3-20261209.md)

Generated CSV, secrets, database dumps, and raw telemetry must not be committed.
They belong under `work/` or `results/raw/`, both of which are ignored.

## Local review commands

These commands create only a temporary local fixture and do not contact Azure:

```sh
make -C production-simulation check
make -C production-simulation smoke
```

`check` runs unit tests, validates both load jobs, checks shell scripts, and
builds the Azure template when the required local tools are present. `smoke`
generates and verifies a 160-vertex/400-edge fixture.

## Review gate

Before any Azure resource is deployed, reviewers must approve:

1. the exact region, availability zone, subscription, SKU, storage, and budget;
2. PostgreSQL 18 and Apache AGE 1.7 availability in that selected region;
3. both Neo4j image digests and the version-specific offline import commands;
4. the generated P1 manifest and its exact counts;
5. the monitoring, abort, cleanup, and artifact-retention settings;
6. the absence of production values or credentials in the fixture and results.

P0, P1, and P2 are complete. P3 was separately authorized on 2026-08-31 under
the frozen resource, time, cost, and stop envelope in `docs/p3-run-sheet.md`.
A technical promotion decision never substitutes for the next phase's
resource, budget, and live-operation review.
