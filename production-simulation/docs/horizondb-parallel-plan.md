# HorizonDB qualification and parallel execution plan

Prepared 2026-11-18. **Tiny passed all 12 routes. P0 and P1 each passed
all 60 cases across the same 12 routes. All 62/62 P2 qualification items
across all 6 source configurations (PostgreSQL 16.13 `12/12`, CSV `10/10`,
Neo4j 4.4.48 `10/10`, Neo4j 5.26.30 `10/10`, Cosmos DB NoSQL `10/10`, and
Cosmos DB Gremlin backing documents `10/10`) and the user-scoped 4-combination
P3 wave (`20261208-w20`: Neo4j 4.4.48 / 5.26.30 × PG17 / PG18 at `560,000,000`
records per lane) have completed and been retired.**
After successful tiny qualification and publication of 2.4.2, the user
approved all four larger phases on 2026-11-18. Existing tiny HorizonDB clusters
may be reused, or deleted if replacing them with new clusters is preferable.
The user subsequently approved the exact fixed-NAT fallback and the bounded
cleanup scope below. Neither approval waives correctness, cost or lifecycle
gates.

Read with the existing [test plan](test-plan.md),
[acceptance criteria](acceptance.md) and [dataset contract](dataset.md),
and see the consolidated HorizonDB phase reports under
[`../results/horizondb/`](../results/horizondb/README.md)
([`tiny`](../results/horizondb/tiny-20261118.md),
[`P0`](../results/horizondb/p0-20261119.md),
[`P1`](../results/horizondb/p1-20261123.md),
[`P2`](../results/horizondb/p2-20261207.md),
[`P3`](../results/horizondb/p3-20261209.md)).
Those assertions remain required unless an explicit source-specific exception
is documented here; the historical Flexible Server result is not HorizonDB
evidence.

## Current execution status

### November 23: all P1 cases passed

All six source configurations passed `create`, `replace`, `append`, `upsert`,
and `resume` against both HorizonDB PostgreSQL majors with AGE 1.8.0.
Each route used 1,600,000 vertices and 4,000,000 edges, with 5,656,000
final rows for the delta cases and 5,600,000 for the other cases. The
independent target roots matched for every mode, using the separate
partition-aware oracle for Gremlin backing documents. All 12 recovery cases
resumed the same job and graph generation after actual SIGKILL. Failed
attempts do not count. The passing live candidates were:

| Source | PG17 (5/5) | PG18 (5/5) |
|---|---|---|
| CSV | `6a6f8b3` | `f7cc3da` |
| PostgreSQL 17.6 | `c4395f7` | `08a153c` |
| Neo4j 4.4.48 | `704148a` | `b4e87d2` |
| Neo4j 5.26.30 | `1cfc57c` | `1cfc57c` |
| Cosmos NoSQL | `85fbc9f` | `85fbc9f` |
| Gremlin backing documents | `5441278` | `60eb40d` |

All 12 passing leases retained private evidence and verified scoped
retirement. The last cleanup completed at `2026-11-23T00:14:05Z`.
At `00:14:46Z`, Cost Management reported **USD 450.08** subscription MTD.
The largest successful-lane admission forecast was **USD 2,822.26**
including reserves, below the USD 3,750 ceiling. Neither amount is a
final bill or a P1-only charge.

This closes P1 migration correctness, not timed credential renewal,
four-lane concurrent capacity, or P2/P3 promotion. P2 and P3 were not
started.

### November 19: all P0 cases passed

The [redacted requalification evidence](horizondb-p0-requalification-20261119.json)
records 25 fresh passes on `32f944c` and 35 carried-forward passes with unchanged
production code and dependencies. This covers all six source configurations,
both PostgreSQL 17.11 and 18.6 with AGE 1.8.0, and all five P0 modes.

Both Cosmos layouts passed all five modes on both targets. NoSQL matched the
ordinary-source roots; Gremlin backing documents matched their independent
partition-aware oracle on both majors. All four Cosmos recovery workers were
actually SIGKILLed and resumed from their durable checkpoint with the same job ID.

The Neo4j 5.26 PG17 recovery-only selection first failed on an uninitialized
metadata table in the fresh database. Rerunning the five cases in the original
order passed on the same candidate: the worker was SIGKILLed at 120,000
committed rows and the same job committed the remaining 338,000. The original
300-second resolver bound stayed in place. The earlier resolver timeout did
not recur and its cause remains unproven. The failed isolated attempt and
all three successful suites were archived with private SHA-256 read-back.

The first cleanup job issued the exact scoped DELETE but timed out waiting
for the group to disappear. A scheduled guard job completed the same-lease
cleanup; separate group and both target GETs returned 404 at **07:03:04 UTC /
16:03:04 JST**. The runner was deallocated and private source, evidence
storage and the retained disk were preserved.

This closes the P0 correctness gate, not the P1 readiness gates for isolated
capacity, credential renewal/reconnection, evidence snapshots, or the cost
and RU admission controls.

### November 19: rebuilt Cosmos wave added eight P0 passes

The [redacted evidence](horizondb-p0-cosmos-modes-20261119.json) records eight
passes at candidate `2e9d8a825d18efe804c0f19d7d9d4fbf79688c9d`: create, replace,
append and upsert for NoSQL to PostgreSQL 17.11, and for Gremlin backing
documents to PostgreSQL 18.6. Both targets ran AGE 1.8.0. All cases passed their
independent canonical comparison. NoSQL also matched the corresponding CSV
roots. The Gremlin oracle is partition-aware; cross-major parity is untested.

Both resume children rejected their persisted jobs at zero committed rows:
the worker recognized CSV, PostgreSQL and Neo4j but had no `SourceCosmos`
branch. Neither failure reached SIGKILL or same-job recovery. The suite
stopped at that prerequisite, so NoSQL to PG18 and Gremlin to PG17 are
unexecuted. The worker now accepts only the admitted private Cosmos endpoint
and exact base container for either layout, while keeping the explicit
execution gate. At the close of this earlier wave, the corrected candidate
had not yet been requalified and the Neo4j 5.26 PG17 route remained incomplete.

The paired eight-vCore writers were admitted under a fresh guard lease. The
initial create-only deployment deferred managed-identity enrollment until AGE
association and Enabled Entra authentication were verified. An Automation
link ID returned 404 after publication; the authoritative list still showed all
four enabled links, and a real scheduled job used the current lease. No extra
links were created. Both partial archives were privately read back by SHA-256
before the lease closed. Guard job `b86058ae-0f80-4b99-9581-7b19655619cf`
completed the disposable group deletion. Separate final checks verified 404
for the group and both targets, retained the private source and evidence,
and confirmed the runner was deallocated at **03:54:40 UTC / 12:54:40 JST**.

### November 19: support environment rebuilt

The operator confirmed the old-group deletion was intentional and requested
redeployment. The runner, outbound-only static NAT, private Cosmos source and
private Blob evidence storage were rebuilt, with fresh managed identities.
The first base ARM deployment reported failure on two HorizonDB private
endpoints whose clusters did not exist. Both endpoints were absent; the
support resources were separately verified. The corrected support-only
template preview contains no HorizonDB cluster, endpoint or firewall change.

The pinned PostgreSQL and Neo4j sources are ready on the replacement runner.
The new runner identity queried the empty Cosmos source over Private Link and
verified a private Blob write by reading back its SHA-256. The new evidence
account has an ARM `CanNotDelete` lock; the deleted account name was not
reused. No historical archive or P0 fixture was restored.

The new Automation identity read the actual month-to-date cost and
independently deleted an empty, lease-tagged disposable probe group. Separate
GETs confirmed 404 while the replacement OS disk remained intact. All four
staggered schedules were verified enabled and linked; this probe does not
requalify deletion of a populated HorizonDB group. At admission, posted MTD
cost was USD 151.64 and the conservative bound with the full bootstrap window
and reserves was USD 789.10 against USD 3,750. The replacement runner was
deallocated at **02:08:01 UTC / 11:08:01 JST**.

The old permitted NAT address was deleted. At support rebuild completion, no
HorizonDB targets or public firewall rules were active. The operator then
explicitly approved only the replacement static NAT IPv4 on November 19.
The target template now takes the approved IPv4 as a mandatory single-address
parameter. Initial deployment leaves the Entra administrator absent; enroll
only the new runner identity after the writer is Ready and Entra is Enabled.
Fresh guard leases, shutdown windows and source fixtures remain distinct from
the deleted environment. This approval adds no migration cases.

Both replacement Cosmos layouts passed the source-only preflight at the same
native candidate and binary SHA-256 as the previous attempt. Fresh NoSQL and
Gremlin container scopes each held exactly 458,000 base records and 4,580 in
each delta. The preflights verified the serialized production iterators and
all three isolated SQL contracts. Observed base seed charges were 4.851 million
RU for NoSQL and 6.041 million RU for Gremlin. These are preparation results,
not HorizonDB migration passes or P1–P3 throughput estimates.

### November 19: halted after retained infrastructure deletion

The bounded Cosmos continuation at candidate
`2e9d8a825d18efe804c0f19d7d9d4fbf79688c9d` passed both actual source-only
preflights: 458,000 base records and 4,580 records in each immutable delta,
consumed-file hashes, written-configuration round trips and complete production
iterator counts. All three isolated SQL verification contracts and exact-candidate
CI passed. These checks add **zero HorizonDB migration cases**.

The two eight-vCore targets passed the twelve-Create-only what-if and were
provisioned under a fresh independently verified lease. Initial PG17 managed
identity administrator creation failed with `InvalidGrantOperation`; no
migration was started. During diagnosis, the excluded old resource group
`rg-agefreighter-horizon-tiny-20261118` was independently observed **Deleting**
at **01:34:22 UTC / 10:34:22 JST**. Its VM, protected OS disk, evidence Storage
and Automation account returned 404; Cosmos was also Deleting. Activity Log
recorded a separate Azure Portal-client deletion correlation. This qualification
execution did not request deletion of that old group or those excluded resources.
No administrator reconciliation write followed the missing-guard check.

The original raw-evidence destination is now unavailable; historical upload
and read-back receipts below do not prove current recoverability. Recovery has
not been attempted. The source-only summary and control-plane diagnostics
survive locally, but the removed worker's full preparation artifacts cannot
currently be retrieved.

Fail-closed operator cleanup targeted **only** the previously approved new
group, `rg-agefreighter-horizon-scale-20261118`. Separate final GETs confirmed
that group and both targets returned **404 at 01:37:09 UTC / 10:37:09 JST**.
This was operator cleanup, **not** a successful independent Automation cleanup.
The [halt record](horizondb-p0-cosmos-preparation-20261119.json) preserves that
distinction. The twenty Cosmos migration cases and all P1-P3 cases remain
unexecuted. At the halt, redeployment and resumption were blocked pending
operator coordination and fresh evidence/lifecycle controls. Historical
lease and identity bindings remain invalid.

### Historical execution through November 18

The initial Azure CLI discovery failed with `AADSTS135010`. After the user
reauthenticated on 2026-11-18, the intended subscription was accessible.
Historical test resources and registered GitHub runners were absent.
Japan East advertises PG17/PG18 and two-vCore pools; the tiny D8ds v5 has
unrestricted availability and sufficient regional/family quota.

An isolated tiny-only environment was provisioned using
[`horizondb-tiny.bicep`](../infra/horizondb-tiny.bicep), after successful ARM
validation and a Create-only what-if. It contains two two-vCore single-writer
clusters, one private runner VM and a private-endpoint serverless Cosmos
fixture account with local authentication disabled. HorizonDB Private Link
creation failed because the network provider called the incompatible
`2026-01-20-preview` cluster API for a `2026-10-01-preview` cluster. The explicit
`allowTinyNATFallback=true` alternative permits only the runner NAT's single
static IPv4 in each pool firewall, with verified TLS and Entra authentication.
It never adds an all-Azure or Internet-wide firewall rule. The public IP remains
outbound-only for the VM, which has no public IP or inbound access.
The default template still requests private-only HorizonDB access.
All twelve actual tiny routes and all 24 selected existing top-level
mode/type/recovery scenarios subsequently passed without skips. The
[qualification evidence](horizondb-tiny-20261118.json) records exact counts,
versions and canonical roots; raw failed and successful attempts were retained.
Public HorizonDB access was disabled after qualification. These tiny results
do not validate the larger configurations below, which remain
**conditional cost scenarios, not validated deployment recommendations**.
The subsequent scale preflight below records SKU/quota checks; actual
four-lane allocation and the larger-run forecast remain unverified.
The protected 2.4.2 release gates subsequently passed. After the live Cosmos
gate completed, the one-job Azure runner was removed and its VM was
deallocated, retaining its disks and qualification evidence.

SQL preflight observed PostgreSQL 17.11 and 18.6, AGE 1.8.0 available,
the AGE library already preloaded and `pending_restart=false`. However,
pool restart and the actual post-qualification stop requests returned HTTP 501
`PowerOperationNotEnabled`, explicitly stating that start, stop and restart are
unavailable for these clusters.
The original emergency timer therefore **could not cap HorizonDB charges on
these clusters**. Immediately after tiny qualification, their four total
vCores cost approximately $0.825624/hour plus storage/networking. The subsequent
scale preparation below verified independent deletion and resized both writers
to eight vCores; their combined compute during P0 cost approximately
$3.302496/hour. Both clusters were subsequently deleted after evidence
preservation, as recorded below. Unsupported stop operations and the original
six-hour figure are not enforced upper bounds.

### Approved scale preflight

The authenticated subscription's month-to-date cost query now succeeds; its
actual cost response is retained privately rather than published here.
Japan East advertises the required 8-vCore/64-GiB Intel generation-1
provisioned HorizonDB profile. The D8ds v5, E8bds v5 and E16bds v5 VM SKUs have
no subscription/zone restrictions. Regional VM quota is 101 vCPUs with 8 in
use, and the loader/source family quotas are 100 each. The largest proposed
group plus the retained tiny VM would use 88/101 regional vCPUs, above the 80%
advisory threshold but below the limit. These checks do not prove HorizonDB
allocation capacity, Cosmos throughput capacity or the larger-run forecast.

Private Link remains blocked by the live provider. Both a manual-approval
private endpoint through Azure CLI and an explicit request using the latest
advertised Network API, `2026-07-01`, fail with `ApiVersionMismatch`: the
network provider calls HorizonDB with `2026-01-20-preview`, incompatible with
the current clusters. The original automatic-approval attempt also failed.
The failed probes created no private endpoint resource. At that preflight,
both existing HorizonDB clusters were `Ready` with public access `Disabled`;
no replacement or larger migration had been started. The subsequent admitted
P0 cases used the approved fixed-NAT fallback, as recorded below.

An 8-vCore profile is a candidate for reusing the existing targets. There is
no verified evidence that replacing them would resolve the Private Link
incompatibility. Before proceeding, either restore working Private Link or
use the approved fixed-NAT alternative. On 2026-11-18 the user explicitly
approved extending the sole existing static NAT IPv4, verified-TLS,
managed-identity fallback to all four phases. No additional public IP,
all-Azure rule, public VM IP or public Cosmos endpoint is approved.

The same approval authorizes deletion, after evidence preservation, at
completion, budget limit or deadline of the new dedicated scale resource
group and the two reused tiny HorizonDB clusters. The existing tiny resource
group itself, its Cosmos account, VM, disks and retained evidence are excluded.
An independent guard must be installed and its actual lifecycle path verified
before admitting paid scale workers; unsupported stop operations cannot
enforce those limits.

The retained safety deployment now provides private, keyless Blob evidence
storage and an independent managed-identity Azure Automation guard. Actual
VM-to-Blob uploads and SHA-256 read-backs passed, including the independent SQL
contract log. Manual and scheduled cloud guard jobs completed with actual
month-to-date cost access. Four hourly schedules, staggered by fifteen minutes,
run independently of the loaders. Cleanup checks exact resource IDs and
matching execution-lease tags, rejecting resources owned by another lease.
The old resource group, Cosmos account, VM and evidence disks remain excluded
from deletion. Actual disposable-worker evidence-snapshot preservation is
still a gate before deploying disposable workers.

An isolated, private PG17 capacity probe reached `Ready` with one eight-vCore
Intel generation-1 provisioned writer. This proves one actual allocation, not
four-lane capacity, a PG18 allocation or a migration. The independent
deadline-driven deletion also passed: cloud job
`3eeddfe3-2f85-473a-acc7-8435ea6a4d7a` completed on 2026-11-18 at 06:01 UTC,
with final 404s independently confirmed for both the disposable group and
its HorizonDB cluster. Group cleanup took approximately nineteen minutes;
do not use an operator's shorter polling timeout as evidence of cloud failure.

The preparation exposed HTTP 429 responses from Cost Management. The guard
now honors its service-specific retry headers as well as `Retry-After`, rejects
delays beyond its bounded retry window instead of retrying early, and retries
a cost-query read timeout at most once within that same request budget. A
persistent transport failure still triggers cleanup. Deadline cleanup does not wait
for an unnecessary cost query. A live cloud job exercised the corrected
backoff and recovered actual cost access. Monitoring failure still blocks new
admissions; stale or unavailable cost data is not replaced with zero.

Long-running authentication is another preparation gate. Released 2.4.2
captures its target password when opening the connection pool. A short-lived
Entra token therefore cannot simply be embedded in a DSN for a many-hour
load. The scale branch adds password refresh from an atomically replaced
target connection file before each new pooled connection, retaining the
original connection identity and TLS settings. This is unreleased code, not
an additional claim about the published 2.4.2 artifacts. Record the exact
candidate commit and verify actual reconnection/token renewal before
promotion.

Candidate `8546bf3754884508ab3fa439bb37b86b67b21289` also adds a bounded-client-memory
SQL canonical verifier for P0-P3 base fixtures. Its bounded Gremlin, streaming
Gremlin and streaming ordinary-identity SQL contracts passed against isolated
PostgreSQL databases without changing the original tiny fixtures. SQL-contract
evidence is not a HorizonDB migration result. Subsequent scenario preparation
now adds separately pinned append/upsert fixtures and a streaming full-graph
oracle, without changing the qualified base fixture hashes.

The original opt-in P0 harness covered **only CSV clean-create into PG17 and
PG18**, as recorded below. The subsequent explicitly gated CSV sequence
actually passed create, replace, one-percent append/upsert and
process-kill/resume on both majors. These ten unique cases complete the two
CSV P0 routes, not all twelve routes or any complete phase.
Full-phase execution still requires all-source
bulk seeders, long-running credential-renewal evidence, isolated-lane control and
the remaining faults/telemetry. Do not count preparation or the original two
bounded cases as a complete P0 pass.

The immutable delta generator is limited to the approved P0-P2 incremental
scenarios. It inherits the base seed/sharding, pins the base SHA-256, refuses
existing outputs, and includes its mode/provenance in its digest. Append uses
new key/ID suffixes and all four old/new endpoint combinations. Upsert changes
one percent of existing records without changing their identities or endpoints.
The independent oracle streams raw fixture rows, overlays those updates and
unions appended rows, yielding 101% after append/upsert, never 102%. SQL target
verification uses the corresponding final per-label counts and actual endpoints.
Offline P0 parity against the production CSV connector, Gremlin appended
partition decoding and the unchanged original base hash are checked; none of
these offline checks is an additional HorizonDB migration pass.

Example reproducible preparation, always using new output paths:

```bash
go run ./production-simulation/cmd/fixturegen delta --base BASE/manifest.json --kind append --output APPEND
go run ./production-simulation/cmd/fixturegen delta --base BASE/manifest.json --kind upsert --output UPSERT
go run ./production-simulation/cmd/rangedigest fixture --manifest BASE/manifest.json \
  --append-manifest APPEND/manifest.json --upsert-manifest UPSERT/manifest.json --output expected.json
go run ./production-simulation/cmd/rangedigest target --scale --manifest BASE/manifest.json \
  --append-manifest APPEND/manifest.json --upsert-manifest UPSERT/manifest.json \
  --job-id JOB_UUID --dsn-env TARGET_DSN --output actual.json
```

`horizondb-p0-csv-targets.bicep` supports CSV, PostgreSQL, Neo4j and Cosmos source waves
and contains only the two disposable targets, their AGE parameter groups,
Entra configuration and sole approved NAT firewall rule. It never redeploys
the old VM, disks, VNet or Cosmos account. Create with
default parameter groups first, then associate AGE groups after writer creation.
A fresh exact-group lease and successful independent guard/cost admission are
mandatory before provisioning; this template is not an automatic campaign.

### P0 CSV clean-create results

The [redacted evidence](horizondb-p0-csv-20261118.json) records two successful
native executions of candidate `8546bf3754884508ab3fa439bb37b86b67b21289`.
Each migrated 100,000 vertices and 358,000 edges, with 23 committed batches,
zero failed batches and an independent full canonical comparison including
actual edge endpoints. Both roots were
`e3ba24bcb05a138e6ab46ff6ddca0cda93872e4e74e40d4541c89dd4c6ab4fb4`.

| Target, effective SQL version | AGE | Approximate load seconds | Load plus verification seconds |
|---|---|---:|---:|
| HorizonDB PostgreSQL 17.11 | 1.8.0 | 194.048 | 207.778 |
| HorizonDB PostgreSQL 18.6 | 1.8.0 | 208.998 | 224.385 |

Load duration is estimated from the load-report file timestamp; it is not an
instrumented per-batch timing. Each reused target had one eight-vCore writer,
no reader/HA node, verified TLS, managed-identity authentication and only the
approved single NAT IPv4 firewall rule. Cases ran sequentially on the retained
D8ds v5 runner, not four isolated performance lanes. Across the native test
process, maximum RSS was 180,277,248 bytes (about 172 MiB), with zero swap/OOM
and maximum disk usage of 11%. Metrics were sampled every fifteen seconds.
This does not qualify the missing long-duration and four-lane telemetry.

The explicitly allowlisted raw reports, manifests, configurations and telemetry
were archived to private keyless Blob storage and independently read back with
matching SHA-256:
`1a43179f43f47dcfe49d8e67e557e5d3a167b2ea19985adbd18783af7ed1dd9b`.
The 14,244-byte archive excludes credentials and regenerable bulk CSV data.
Source files also remain on the excluded original evidence disk.

At this initial checkpoint, these were **two of sixty planned P0 scenario
cases**, with zero complete source routes or phases. The remaining CSV modes
were subsequently qualified below. The other larger source configurations and
all P1-P3 cases remain incomplete; no complete campaign is queued automatically.

The execution lease was initially scheduled to end at 08:00 UTC (17:00 JST). After preserving
evidence, this bounded calibration window was ended early at 06:51:33 UTC
because no further cases met the implementation/admission gates. The guard's
initial deletion requests were accepted, but its job failed while polling
HorizonDB's subscription-scoped asynchronous-operation URL: the identity's
exact-cluster permissions did not authorize that unrelated global read.
No subscription-wide permission was added. Deletion verification was changed
to poll the owned resource itself with a twenty-minute bound and require a
final 404. The later retirement below increased only DELETE's observation
budget to forty-five minutes; other asynchronous operations retain their
twenty-minute bound and strict completion-status checks.

The original deletes completed asynchronously. Independent reconciliation job
`4fb88991-d5de-44f7-8f18-87b83f49e5ec` completed and verified both scoped resource
GETs returned 404. Separate operator HTTP requests confirmed both final 404s at
06:57:45 UTC. This original reconciliation exercised the already-absent path;
the later retirement below also exercised live in-progress resource polling.
The disposable probe group was already verified absent at 06:01 UTC.

The old group, private Cosmos account, VM, disks and evidence remained present
and excluded from deletion. At this original retirement, the retained VM's
external shutdown was enabled for 08:15 UTC (17:15 JST); the later bounded
window below explicitly revised it. Unposted charges and retained
storage/network/safety resources can still incur costs; deletion is not a
zero-bill claim. No full P0-P3 campaign was queued. Another paid wave requires a new bounded lease
and fresh safety and remaining-work cost checks; the remaining harness is not
implemented automatically by the guard.

### P0 CSV five-scenario qualification

The approved continuation qualified both complete CSV P0 routes using native
candidate `2d6d1f246de520431cfca3573cf65a50cf35e7e1`, not the released 2.4.2
binary. PG17.11 and PG18.6 both actually reported AGE 1.8.0 and effective AGE
preloading without pending restart. All ten selected cases passed without skips,
rejected rows, failed batches, duplicate records or missing endpoints.
See [the redacted evidence](horizondb-p0-csv-modes-20261118.json).

| Scenario | PG17 load + verification | PG18 load + verification | Final records |
|---|---:|---:|---:|
| Create | 30.810 s | 33.455 s | 458,000 |
| Replace | 208.979 s | 194.366 s | 458,000 |
| Append 1% | 24.610 s | 25.247 s | 462,580 |
| Upsert 1% | 24.004 s | 26.033 s | 462,580 |
| SIGKILL / same-job resume | 209.932 s | 196.384 s | 458,000 |

Each case compared all eighteen canonical leaves against an independent
raw-fixture oracle. Corresponding roots match across PostgreSQL majors;
create/replace/recovery also match the earlier full base root. Append covers
old-old, old-new, new-old and new-new endpoints. Replace created a new
generation; append/upsert preserved it and yielded 101%, not 102%.
Both recovery workers were actually signal-killed after 120,000 committed
records, then resumed their original UUID and committed the remaining 338,000,
without duplication. Checkpoint, termination and durable pre-resume receipts
are retained.

Peak process RSS was 169,684,992 bytes (about 162 MiB), whole-cgroup memory
562,511,872 bytes (about 536 MiB), swap/OOM zero and disk 12%. Fifteen-second
checkpoint/RSS/CPU/IO telemetry, a fourteen-minute progress-stall fence,
per-case fifteen-minute contexts, a ninety-minute suite timeout and a
two-GiB/no-swap systemd limit were active. Tokens had to outlive each bounded
case; **this does not qualify long-running token renewal**.

Only the two new eight-vCore targets and their parameter/authentication/firewall
children were created in the disposable group. The retained VM/network/Cosmos
resources were not redeployed. Administrator individual GET returned a provider
HTTP500; the collection API independently verified the exact object, tenant,
principal type and Succeeded provisioning without weakening the gate.
The sole approved NAT rule, verified TLS and persisted Enabled Entra state were
read back. Current-lease independent guard jobs completed with budget/retain
decisions before execution.

Fresh actual MTD was USD120.6432; the conservative full-window plus
lag/deletion-reserve envelope was USD441.5271, below USD3750. Current compute
was estimated at USD3.886496/hour, excluding storage/network/control-plane
charges. These are admission observations, not the final bill.
The initial target deadline was 10:30 UTC (19:30 JST); the VM's independent
shutdown was explicitly moved to 10:45 UTC (19:45 JST).
All allowlisted nonsecret raw evidence was uploaded privately and independently
hash-read-back verified: 32,552 bytes, SHA-256
`0ec9ff25019c489ead283b7849bf42d314b0f40448aa038215fee4e0b56891aa`.
The lease was closed early at 08:49:17 UTC after evidence preservation.
Initial guard job `fcc74ab5-142e-4e63-9ba3-9d0f6c36c324` issued the group
DELETE at 08:50:02 UTC but failed its twenty-minute final-404 observation budget
at 09:10:12 UTC; Azure deletion continued asynchronously. The failure receipt
is retained and is not reported as a successful cleanup.

DELETE's owned-resource observation budget was increased to forty-five minutes,
without broadening permissions or changing other lifecycle operations'
twenty-minute budget. Independent reconciliation job
`df26453e-e055-456d-b7ac-bf4bdf5c9dd2` actually observed the still-existing
group, issued its idempotent DELETE and polled until the final 404 at 09:28:07 UTC.
This exercised live in-progress polling, not just already-absent reconciliation.
The original group deletion took about thirty-eight minutes.
Separate operator requests confirmed final 404s for the group and both target
clusters at 09:28:09 UTC. The excluded old group, VM, OS disk, Cosmos account and
evidence Storage account were explicitly verified present; the retained VM's
external shutdown remained Enabled at 10:45 UTC. Retained resources and delayed
cost postings mean this is not a zero-bill claim.

At this checkpoint, this was **10/60 unique P0 cases and 2/12 P0 routes**.
The earlier repeated clean-create samples are not two additional unique cases.
The PostgreSQL-source continuation below adds another ten cases. Other P0 routes
and P1-P3 remain incomplete and are not queued. Further admission still requires
the outstanding technical and actual remaining-work cost gates.

### PostgreSQL P0 five-scenario qualification

The shared five-scenario harness also has an explicitly gated PostgreSQL-source
adapter. It streams hash-verified portable CSV through native COPY into new,
run-scoped base/append/upsert schemas, checks effective PostgreSQL 17 and every
table count, and never overwrites the retained tiny schema. Effective connection
targets, including URI overrides and fallbacks, must remain the dedicated local
fixture database. A separate opt-in source-only preflight performs no HorizonDB
migration and does not advance route coverage. Target execution requires a
fresh independent lease and all effective-version and canonical gates above.

The actual source reported PostgreSQL **17.6**. Native candidate
`b26fd80d343bdb4facdfe361109620613c9fef0c` passed all ten target cases on
HorizonDB PG17.11 and PG18.6 / AGE 1.8.0 without skips or rejected/failed batches.
All eighteen leaves per case matched the independent raw-fixture oracle, and
every scenario root matched both PostgreSQL majors **and the earlier CSV
routes**. See [the redacted evidence](horizondb-p0-postgres-modes-20261118.json).

| Scenario | PG17 load + verification | PG18 load + verification | Final records |
|---|---:|---:|---:|
| Create | 37.176 s | 37.565 s | 458,000 |
| Replace | 243.597 s | 231.068 s | 458,000 |
| Append 1% | 26.432 s | 26.492 s | 462,580 |
| Upsert 1% | 26.611 s | 27.127 s | 462,580 |
| SIGKILL / same-job resume | 36.201 s | 36.356 s | 458,000 |

Both workers were actually SIGKILLed at 120,000 committed records and resumed
the same UUID for the remaining 338,000. Replace changed generation; incremental
modes retained it and ended at 101%. Peak process RSS was 156,921,856 bytes
(about 150 MiB), whole-cgroup memory 535,601,152 bytes (about 511 MiB), swap/OOM
zero and disk 13%. Existing fifteen-second telemetry and resource/progress
fences remained active. The large create/replace/recovery timing variation
across these waves is not a P3 forecast or long-running token-renewal proof.

The previous disposable group was absent and old active guard jobs were
quiescent before replacement. The new lease was published before creating
replacement resources, and all four independent schedules were verified enabled.
Fresh actual MTD remained USD120.6432; the conservative full-window plus reserve
envelope was USD471.5271, below USD3750. Completed guard job
`d4f8d94f-741a-4c86-8ddc-7b8a95f8dd16` verified the current configuration and
budget/retain decision. The initial target deadline was 12:00 UTC (21:00 JST);
the retained VM's external stop was explicitly moved to 12:15 UTC (21:15 JST).
No new VM or public ingress was created.

The HorizonDB quota CLI returned `BadRequest`; this is not unlimited quota.
The service's [quota guidance][horizon-quota] describes support-mediated
increases, not a published numeric entitlement. Both actual eight-vCore writer
allocations reached Ready before migration; this proves these two allocations,
not four-lane or larger capacity.

All allowlisted nonsecret raw evidence was privately uploaded and independently
digest-read-back verified: 32,772 bytes, SHA-256
`ab5bf0ff07c784f78d97a88ae62b2290c9e177f0f455ba72cd2c139d779f5c28`.
After preservation the lease closed early at 10:18:39 UTC. Independent
exact-group retirement job `3519f548-edcc-4887-a2c3-5d58082377a2` **completed**:
it issued DELETE at 10:19:22 UTC and actually polled the owned group through
its final 404 at 10:57:29 UTC, within the forty-five-minute observation budget.
Separate operator requests confirmed final 404s for the disposable group and
both target clusters at **10:57:35 UTC (19:57:35 JST)**. The excluded old group,
VM, OS disk, Cosmos account and evidence Storage account were explicitly
verified present. The retained VM's external shutdown remained **Enabled at
12:15 UTC (21:15 JST)**. No new resource group or target remains from this
wave; retained resources and delayed postings can still incur charges.

At the PostgreSQL checkpoint, the campaign had **20/60 unique P0 cases and
4/12 P0 routes**, with zero complete phases. The following Neo4j wave adds
nineteen passing cases and one failed recovery prerequisite. Cosmos bulk
adapters, the four-lane controller, long-running credentials, disposable-worker
snapshots, RU and fault/promotion gates remain outstanding; P1-P3 are not queued.

[horizon-quota]: https://learn.microsoft.com/azure/horizondb/configure-maintain/how-to-request-quota-increase

### Neo4j P0 route preparation

The explicitly gated Neo4j adapter targets only dedicated loopback fixtures:
4.4.48 on port 7689 and 5.26.30 on port 7690, never the retained tiny instances.
It streams hash-verified portable documents in batches of at most 512 into
new run-scoped labels/types, checks every actual creation/table count and scans
each dataset with the production keyset iterator. Scalar projections preserve
the ordinary external IDs, typed properties and actual physical edge endpoints;
bookkeeping labels never enter discovery. Base/append endpoint lookups exclude
the upsert-only copies, preventing duplicate physical endpoint matches.

The source-only preflight requires
`AGEFREIGHTER_REQUIRE_HORIZON_P0_NEO4J_SOURCE=1`; the separately gated five-mode
target suite requires `AGEFREIGHTER_REQUIRE_HORIZON_P0_NEO4J_MODES=1`.
Both select `neo4j44` or `neo4j526` through
`AGEFREIGHTER_HORIZON_NEO4J_SOURCE`. The shared target suite retains the exact
lease, version, canonical, generation, resource and actual process-kill gates.
The paired source suites start on opposite PostgreSQL majors before swapping.
Source-only preparation is not a migration result or larger-phase admission;
the actual target results below are counted separately.

Both source-only preflights passed for candidate
`5f5438f92da28dfaa71cd68fb7a72b7f626e7d46`, but its first actual target
attempts correctly failed the exact-count gate: each first create read and
committed zero records. The in-memory preflight had an internal `InitialQuery`
that is deliberately absent from serialized job configurations; the persisted
keyset query compared its first key with null and returned no rows.
The adapter now puts the first-page null guard in the persisted query itself,
and source preflights reload the written configuration before scanning.
A focused regression checks preservation of both vertex and edge query plans
across serialization for both source versions and all three datasets.
These failed attempts are retained and are not successful P0 cases. The
corrected actual runs below used a fresh candidate/preflight and new run IDs.

### Neo4j P0 modes: nineteen passes, one pre-fault failure

Corrected candidate `5ecbc3b20b26ffa68daea4c4553371606bd069ac`, native SHA-256
`22cc91ac911f36525271d8ba9baf17451b55c8593dcffb80aaefed84640aa076`,
passed both actual serialized source-only preflights and all three isolated SQL
contracts before target execution. It is not the published 2.4.2 binary.
The [actual redacted report](horizondb-p0-neo4j-modes-20261118.json) records:

| Source | PG17.11 + AGE 1.8.0 | PG18.6 + AGE 1.8.0 |
|---|---|---|
| Neo4j 4.4.48 | All five cases passed | All five cases passed |
| Neo4j 5.26.30 | Create, replace, append and upsert passed; resume prerequisite failed | All five cases passed |

Every one of the nineteen passing cases matched all eighteen independent
canonical leaves, including properties and actual physical edge endpoints.
Their roots also match every corresponding CSV and PostgreSQL-source result.
All three successful recovery cases actually SIGKILLed their worker at 120,000
committed records and resumed the same UUID for the remaining 338,000 records.
Append and upsert each consumed exactly 4,580 records; final graphs remained
462,580 records, not 102% of the base.

The Neo4j 5.26 PG17 recovery worker instead exited at **100,000 committed
records, before SIGKILL**. Batch six failed with
`iterate resolved edge endpoints: timeout: context deadline exceeded`, at the
existing 300-second operation bound. The parent reported
`worker exited before the required fault: exit status 1`; no fault receipt or
canonical verification exists for this case. The failing boundary is the SQL
edge-endpoint resolver, not the previously fixed zero-row source adapter.
The underlying planner/statistics/service cause is **not established**. No
timeout increase, forced plan, speculative statistics fix or success-shaped
retry was used to make this case green. A subsequent bounded read-only
diagnostic during retirement could no longer resolve either target endpoint;
no execution plan or statistics were captured and retirement was not delayed.
A separate local PostgreSQL17 temporary-table probe returned all 20,000
endpoint references against 100,000 identities in 839 / 139 / 83 milliseconds
with neither / identity-only / both tables analyzed. It did **not** reproduce
the HorizonDB timeout or establish its cause; persistent source tables were
untouched and this diagnostic adds no qualification cases.

Both source/loader pairs ran concurrently on the retained D8ds v5, each with a
one-core/two-GiB source and three-core/two-GiB loader. This is **not four isolated
performance lanes**. Maximum loader RSS was 161,763,328 / 162,058,240 bytes and
cgroup memory 542,879,744 / 547,942,400 bytes for 4.4 / 5.26 respectively.
Both had zero swap/OOM, no source restarts and maximum disk usage 20%.
Fifteen-second CPU/IO/progress telemetry and the existing fences remained active.

Both success and partial-failure raw archives were uploaded privately and
managed-identity SHA-256-read-back verified before lease closure:

| Evidence | Bytes | SHA-256 |
|---|---:|---|
| Neo4j 4.4, ten passes | 37,208 | `b5510fa20c077e7955d840ed19fd11b0565411f76d3a001570a23d5c3f3443f5` |
| Neo4j 5.26, nine passes plus failed worker | 37,856 | `68540c363ecdb568aaa917c1de752a112d7bb2b9ca50432cef6ac7110c082cef` |
| Original serialization failures, no added passes | 24,936 | `837761a845b51fd9e788e32d96288f09bf0f0a7f40d3a0c2d6b34beb99197376` |

The partial archive includes the failed worker log, immutable job identity,
configuration and durable progress. Its full public-summary packet exceeded
the bounded Run Command response **after** the archive/read-back succeeded.
The same existing summary was recovered read-only in two digest-checked chunks;
neither archive was regenerated and no successful recovery was fabricated.

Fresh actual MTD was USD120.6432; the conservative full-window/reserve envelope
was **USD538.0052**, not a final bill. Independent current-lease retain jobs
passed before execution, honoring Cost Management backoff. Evidence preservation
preceded early lease closure at **13:35:00 UTC**. Exact-new-group-only independent
cleanup job `2ce526f4-4a53-42de-aa75-a35fb46947e2` **Completed**, having issued DELETE at
13:35:44 UTC and polled the owned group until its final 404 at 14:13:55 UTC,
within the forty-five-minute bound. Separate operator requests confirmed final
404s for the disposable group and **both** target clusters at **14:14:02 UTC
/ 23:14:02 JST**. The excluded old group, VM, OS disk, Cosmos account and
evidence Storage account were verified present. The retained VM's separate
shutdown remained Enabled at **15:34 UTC / November 19 00:34 JST**.
The idle retained VM was then **deallocated, not deleted**, independently
verified at **14:16:05 UTC / 23:16:05 JST**, with its protected OS disk still
attached and the external shutdown schedule unchanged.
No new target or disposable group remains from this wave; retained resources
and delayed postings can still incur charges.

At the end of that wave the campaign had **39/60 passing P0 cases, one failed
case and twenty unexecuted cases; 7/12 fully qualified routes, zero complete
phases**. That evidence alone did not qualify Neo4j 5.26 PG17. The two Cosmos
layouts accounted for the twenty then-unexecuted cases.

Keep the intended Azure CLI tenant/subscription session without logging out
other shared sessions. Inspect only the approved subscription and confirm the
current account before writes. Do not copy tokens or passwords into logs,
jobs, plans or Git.

### Cosmos P0 continuation preparation

The explicit `AGEFREIGHTER_REQUIRE_HORIZON_P0_COSMOS_SOURCE=1` gate prepares
only new run-scoped containers in the retained private, managed-identity-only
Cosmos fixture account; tiny containers are never overwritten. The existing
`cosmosfixtureload` streaming tool is reused with mandatory empty-container
checks, sixteen workers, a thirty-minute deadline and a ten-million-observed-RU
ceiling per dataset. Every consumed document-file hash and actual table/total
count must match the immutable manifest. RU is checked on responses, so
bounded in-flight requests and billing lag remain covered by the cost reserve.
The existing tool's default unbounded P1 mode is unchanged.

Written user job configurations are reloaded before the actual production
iterator scans all three datasets. Gremlin retains its serializable discovery
configuration: internal generated mappings with `yaml:"-"` fields cannot be
copied into a job file. Its partition-aware identities are checked with the
existing independent Gremlin scenario oracle, not the ordinary-source hash.
Actual target cases use the separate
`AGEFREIGHTER_REQUIRE_HORIZON_P0_COSMOS_MODES=1` gate and reuse only source
fixtures verified for that exact candidate, without reseeding them.
These adapters and source-only checks are not additional HorizonDB passes;
coverage changes only after actual target verification.

## Coverage and gates

Six source configurations each target both HorizonDB PostgreSQL 17/AGE 1.8
and PostgreSQL 18/AGE 1.8: twelve independent routes.

| Source configuration | Source qualification |
|---|---|
| CSV | Deterministic generated supply-chain fixture |
| PostgreSQL | PostgreSQL 17, typed relational fixture |
| Neo4j 4.4 | Pinned official 4.4.48 image |
| Neo4j 5.26 | Pinned official 5.26.30 image |
| Cosmos NoSQL | Immutable, partitioned documents through the NoSQL API |
| Cosmos Gremlin backing documents | `_isEdge`/`_vertexId`/`_sink`/`_value` layout through the NoSQL API, not the native Gremlin protocol |

HorizonDB is GA, but its documentation still marks PostgreSQL 18 and AGE as
Preview. Record effective SQL versions and extension versions, not just
control-plane versions. See the [extension matrix][extensions].

The existing production harness is Neo4j-to-Flexible-Server-specific and
hardcodes PostgreSQL 18/AGE 1.7 in its preflight. It is not a HorizonDB runner.
Before live execution, adapt the source seeders, identity mappings, independent
verification and managed-service preflight. Preserve the old qualified harness
and its checks; do not bypass its version interlock.

| Phase | Base vertices | Base edges | Required route scenarios |
|---|---:|---:|---|
| tiny, approved | 160 | 400 | Actual generated load on all twelve routes; existing smaller mode, type, paging, identity and committed-batch resume fixtures within the approved cap |
| P0, approved | 100,000 | 358,000 | Clean create, full replace, 1% append, 1% upsert, one interrupted/resumed full load, exact-count harness checks |
| P1, approved | 1,600,000 | 4,000,000 | Same modes and recovery; full canonical ranged digest and capacity/RU calibration |
| P2, approved | 16,000,000 | 40,000,000 | Clean create, full replace, 1% append/upsert; four separate full-load recovery cases where applicable; freeze tuning and P3 forecast |
| P3, approved | 160,000,000 | 400,000,000 | One clean and one combined-fault recovery load per route; full independent digests on both |

Append adds 1% of the base vertices and edges; upsert changes 1% of existing
records. The expected final graph after append is 101% of the base, not 102%.
Prepare immutable, separately selectable delta fixtures before discovery.
Tiny functional subcases must not silently import the 20,200-row countries
fixture or use benchmark defaults. A small fixture pass alone does not count
as the actual 160/400 load.

P3 full replace is not mandatory under the existing test plan: it remains a P2
gate because replacement temporarily retains active, shadow and backup
generations. P4 and P3-scale incremental operations require a separate scope.
Retain every applicable existing assertion; do not silently count unimplemented
Gremlin mode/recovery coverage as passing.

Every route follows its own dependency chain:

```text
tiny -> P0 -> P1 -> P2 -> approved P3
```

Different routes may progress concurrently. No route skips its previous-phase
correctness, capacity or cost gate. A shared implementation defect pauses all
affected routes; an isolated source failure need not discard other evidence.
The four phases are approved, but changes beyond the approved execution
envelope still require review; approval does not waive a failed promotion gate.

## Parallel layout

Use a bounded queue of **four isolated lanes**, not twelve always-on targets.
The following grouping is the cost model; a ready route can fill a free lane
when its prerequisites and the global RU/budget tokens permit.

| Group | Four concurrent routes |
|---|---|
| A | Neo4j 4.4 and 5.26, each to PG17 and PG18 |
| B | CSV and PostgreSQL source, each to PG17 and PG18 |
| C | Cosmos NoSQL and Gremlin backing documents, each to PG17 and PG18 |

Each active lane has one loader VM, one dedicated HorizonDB cluster and fresh
run-scoped databases. Do not measure multiple writers in a shared cluster as
independent performance qualifications. Separate source VMs/disks are required
for fault isolation in A and for the two PostgreSQL routes in B. Cosmos routes
can share immutable source datasets and a governed aggregate RU allocation;
source-outage faults must be scoped to each loader, not the whole account.

Use fixed, individually identified VMs, not autoscaling or automatic VM
replacement: same-VM reboot, exact job resumption and retained state are part
of the evidence. No load balancer is needed for these batch workers.

Cost-scenario resources, based on the earlier P3 engineering baseline:

| Role | Conditional configuration | Quota status |
|---|---|---|
| HorizonDB, each lane | One Intel generation-1 provisioned writer, 8 vCores/64 GiB; no reader/HA node | PG17 probe allocation and both reused writer resizes verified; four-lane capacity unverified |
| Loader, each lane | `Standard_D8ds_v5`, 8 vCPU/32 GiB | SKU/quota checked; isolated lanes not deployed |
| Neo4j 4.4 source, each target route | `Standard_E8bds_v5`, 8 vCPU/64 GiB | SKU/quota checked; source lanes not deployed |
| Neo4j 5.26 source, each target route | `Standard_E16bds_v5`, 16 vCPU/128 GiB | SKU/quota checked; source lanes not deployed |
| PostgreSQL source, each target route | `Standard_E16bds_v5` capacity placeholder, to be calibrated at P0/P1 | SKU/quota checked; source lanes not deployed |
| Stateful source disk | 1,024 GiB Premium SSD v2, 10,000 IOPS/750 MB/s | Advertised SKU limits/restrictions checked; allocation unverified |
| Large Cosmos source | Separate single-region manual-provisioned account, up to 200,000 RU/s aggregate | Account/partition throughput quota unverified |

Single-writer HorizonDB keeps this a migration correctness/recovery qualification,
not an HA/failover qualification. Adding one equal-sized reader per cluster
doubles the HorizonDB compute component; reapprove that scenario. Do not use
Spot or temporary disks for the sole copy of state/evidence.

### P2 first wave: CSV passed, PostgreSQL interrupted

Use one disposable group per route in Japan East. Each contains one new
8-vCore Intel gen-1 HorizonDB writer with AGE 1.8.0, a `Standard_D8ds_v5`
loader with a private NIC, a managed OS disk of at most 128 GiB for sealed
evidence, and a separate managed disk for fixtures and staging. Each PostgreSQL
17.6 route also gets a private `Standard_E16bds_v5` source VM and its own
1-TiB Premium SSD v2 data disk (10,000 IOPS/750 MB/s). The four new writers
are not shared and do not add readers or HA replicas.

| Disposable group | First recovery case |
|---|---|
| `rg-agefreighter-horizon-p2-20261123-w01-csv-pg17` | Terminate the loader process at about 25% committed |
| `rg-agefreighter-horizon-p2-20261123-w01-csv-pg18` | Interrupt only this loader's target connection at about 60% |
| `rg-agefreighter-horizon-p2-20261123-w01-postgresql-pg17` | Interrupt only this lane's source at about 40% |
| `rg-agefreighter-horizon-p2-20261123-w01-postgresql-pg18` | Reboot only this loader at about 75% |

Run `create`, `replace`, 1% `append`, and 1% `upsert` on every route. Compare
the independent roots of 56,000,000 base records and 56,560,000 records after
append and after upsert. The upsert oracle overlays **both** deltas on the
base. Use `rangedigest compare --gremlin` only for partition-aware Gremlin
target manifests in the later Cosmos wave. The first-wave fault assignments
do not waive other applicable recovery cases or the P2 tuning gate. Use
separate Neo4j lanes for the one-variable tuning runs, and measure and
budget Cosmos seeding separately from its migration leases.

Reuse the retained subnet, NAT, DNS, Automation, and private evidence
destination without replacing or enrolling them for deletion. Prefer
working Private Link; if it remains unavailable, require approval to allow
only the existing NAT IPv4 address on the new writers. No public VM address
or shared firewall changes. Use dedicated lane identities, scoped guard
permissions and `verify-full` connections. Do not dispatch past the observed
credential expiry without witnessed renewal; the P1 runs did not prove it.

Allow at most 16 hours per lane, including preparation and verification.
Run both CSV lanes first, then both PostgreSQL lanes in parallel only if
network admission, guard health and budget still permit it. Four lanes
require 64 VM vCPUs (32 in each VM family), plus 32 HorizonDB writer vCores.
VM quota fits the read-only preflight; simultaneous HorizonDB allocation is
unverified. Use separate immutable guard configurations for CSV and
PostgreSQL, with distinct lease IDs and an exact group name bound to each
route; a retry uses a different wave ID. Publish the PostgreSQL guard
without changing CSV or P1, and verify a scheduled job's settings hash,
enrolled groups and healthy cost decision before provisioning chargeable
resources. Do not provision a group after a stop decision or the deadline.
The guard retires expiring groups independently, or all enrolled groups on
aggregate cost or cost-monitor failure. It verifies private snapshots before
deletion and group absence afterward. A preservation or deletion failure
needs operator intervention and can leave charges running.

Reserve USD 780 for execution and retirement (four lanes at USD 10/hour,
16 hours plus 30 minutes of guard polling and USD 30 cleanup reserve each).
Reserve a further USD 130 for up to one month of six retained OS snapshots
and USD 150 for billing lag. With USD 2,426.21 conservatively carried
forward through P1 retirement, this projects USD 3,486.21 against the
USD 3,750 monthly ceiling. This is a safety envelope, not an actual bill.
Refresh actual and conservative cost before admission, and carry the full
unposted commitment forward into the next wave. New reservations or
extensions, retries, and retention beyond the priced window require a
fresh admission check. No P3 resource is included.

The preflight found that the retained `tiny` subnet's priority-100 NSG rule
denies even VNet-to-VM inbound traffic. A NIC-level allow cannot override
that subnet rule. Start with the two CSV lanes only; they need no inbound
source connection. For PostgreSQL, separately review two new source-only
subnets in the existing VNet, each allowing only its own loader's private
address on PostgreSQL/TLS. Do not edit `tiny`, relax its shared NSG, or move
the PostgreSQL sources onto the loaders. The CSV-only reservation is
USD 435 (USD 390 execution and cleanup, USD 45 snapshots); including the
prior-work balance and lag reserve gives USD 3,011.21 projected MTD.

The approved PostgreSQL network stage added only two child subnets on
2026-11-23: `p2-postgres-pg17` (`10.86.2.0/28`) and `p2-postgres-pg18`
(`10.86.2.16/28`). Readback confirmed both are empty, without default outbound
access or NAT; the retained VNet settings, `tiny`, NSG, and NAT are unchanged.
Keep the loaders on `tiny`. Each source NIC's own NSG
allows inbound TCP/5432 only from the associated loader's verified private
`/32`, then denies all other inbound traffic. Match the database's
`pg_hba.conf` and certificate to the same lane. Put those restrictive rules
on the disposable NICs so group retirement has no cross-group NSG dependency.
An 08:30 UTC readback found a default-only NSG now attached to each source
subnet. Both have the default `AllowVnetInBound` rule and no custom rules.
The source NIC restricts that allowance; do not modify or delete either
subnet NSG. The approved removal is limited to the two exact subnet children
after their groups are verified absent and the subnets have no consumers;
never enroll the parent VNet for deletion. This network stage did not create
or authorize deployment of a PostgreSQL VM or writer.

Stage the PostgreSQL source offline. In each disposable group, put the loader,
source and source data disk in the same availability zone. Prepare the source
disk on its own loader: stage the pinned PostgreSQL 17.6 `linux/amd64` image,
offline runtime packages, and verified base/append/upsert fixture. Hand the
unmounted disk to the source VM and bootstrap locally at first boot. Do not
rely on source-side Run Command output or registry/package downloads: the
source subnets have no Internet egress. Do not place secrets in cloud-init
custom data or fixture evidence. Admit the source only after the loader
verifies TLS, version 17.6, the read-only role, and full source counts and
digests. Prove credential restoration across the loader reboot without
changing the job configuration. The loader staging script now seals the
offline package, image and fixture payloads against a receipt bound to the
lane and filesystem UUID and emits that receipt only after unmounting.
The first-boot payload verifies the handoff, seeds three typed, isolated
schemas, and starts a SELECT-only, client-certificate-authenticated
service with a vTPM-sealed server key. Managed boot diagnostics records the
public certificate fingerprint without using source-side Run Command.
The loader compares that fingerprint to the private endpoint certificate and
restores its vTPM-sealed client key to tmpfs at boot without changing the DSN.
The source verifier compares live, ordered COPY ranges to the independent
fixture before and after the migration, including both standalone deltas.
The PostgreSQL runner requires completed authenticated source verification
before `create`, `replace`, `append`, and `upsert`. The retry runner requires
12 hours 16 minutes remaining at admission and automatically starts a bounded
source-after scan only after all target cases and telemetry pass. A terminal
clean-suite receipt binds both evidence files; target parity alone does not
count as a clean-suite pass. The recovery fixture publishes the original
job, configuration, target checkpoint, and exact VM on the loader OS
disk and emits an arm digest after syncing the file. On PG17 the original
worker must also record source loss with a failed read and fresh probe.
Resume derives its receipt from the
matching Azure Activity Log start and success events, not a supplied status.
Both events must be visible before resuming the original job within 15
minutes, with the expected source or loader incarnation change. The external
dispatcher and the time needed for independent Azure restart evidence have
not been proven. Do not start the recovery case until both fit the checkpoint
and resume windows. The worker rechecks the deadline at handoff. Terminal
recovery proof requires both the target digest and a separate, unchanged
source-after scan, not just a successful resume.
Azure Monitor documents [3–20 minutes for Activity Log ingestion][activity-ingestion],
which by itself can exceed the 15-minute restart-to-resume limit. Compute
write and delete records from the approved source VM replacements appeared
61–154 seconds after their event timestamps; those are not restart records or
a latency guarantee. An existing w03 loader write shared one correlation ID
across start, acceptance, and success, but not one operation ID across all
three. Correlate by the dispatch correlation, exact action, and exact VM.
If the exact restart evidence cannot be obtained in time, do not claim a
recovery pass or infer one from a VM agent timeout.

Around the proposed fault windows, consecutive w03 clean-create samples
advanced 15.62 million rows in 11m02s (PG17) and 18.24 million in 10m31s
(PG18). At those average rates each 2.8 million-row window would last
about 119 seconds (PG17) or 97 seconds (PG18). These are estimates, not
lower bounds. The clean-status polling cadence is too slow for fault
dispatch. Preflight arm notification and request latency separately from
the 15-minute restart-evidence and resume limit.

[activity-ingestion]: https://learn.microsoft.com/azure/azure-monitor/logs/data-ingestion-time#azure-metrics-resource-logs-activity-logs

The PostgreSQL `enroll` preview contained only the two new groups and their
group-scoped guard assignments. On 2026-11-23, separate provider-level
previews showed six worker-stage creates and seven writer-stage creates per
lane, with no modifications, deletions, or unresolved changes. The worker
plan contains only the private loader, its two data disks, NIC, identity
and fallback shutdown. The writer plan contains only the scoped cluster,
AGE group, default-group pool, Entra/password settings, approved NAT rule
and metrics assignment. Recheck each stage against live prerequisites:
the source VM preview needs the actual loader IP, detached disk and sealed
handoff, and writer admission still needs live source parity and SQL
readback. Both groups were enrolled empty at 08:30 UTC with distinct lease
IDs. The new PostgreSQL-only guard returned `retain` for both at 08:37 UTC
and runs every 15 minutes. A fresh worker preview showed only the 12
approved creates; the two existing group rows were `Ignore`. By 08:41 UTC
both private zone-1 loaders were running with their 128 GiB OS disks,
256 GiB fixture disks at LUN0, and 1 TiB source disks at LUN1. The original
deadline is 00:29:34 UTC on November 24. At worker-stage handoff, fixture
staging and source VM, writer, and restart-fault execution had not begun.
At 08:49 UTC both loaders were still running, both staging disks were
attached per lane, and both source subnets had zero consumers. Regional
quota usage was 40 of 101 VM vCPUs, leaving room for the planned 32 source
vCPUs without a quota change. The user then approved sealing the source
bundles, detaching the two exact handoff disks, and provisioning and
verifying the isolated source VMs. At 08:56 UTC both dedicated loaders
started fixture staging after verifying the portable delta exporter
against the independently built binary's SHA-256. Both independent fixture
receipts passed by 09:55 UTC. Both first sealing commands stopped at Docker
29's local image identity check after pulling the pinned platform manifest;
the original two initialized disks remained attached and unmounted. The
image-only retry retained the same digest pins without reformatting or
recopying either disk. Both bundles sealed at 10:01 UTC and the exact
source disks detached after the client CA step. The provider preview
omitted the managed-disk ID from the VM payload; the reviewed ARM
reference, exact detached disk readback and previewed LUN0 name agreed.
Fresh previews showed only four source creates per lane. By 10:05 UTC
both private source VMs were deployed with the exact sealed disks at LUN0.
Both Azure VMs remained available and running, but decoded serial boot
logs showed that cloud-init failed after bundle verification during the
offline APT install at about 10:05 UTC. Azure's VM provisioning success is
not source readiness. The serial records were preserved privately, and
exact package-manager errors remain on each source OS disk. Neither
source produced a TLS-ready marker, so no authenticated COPY parity has
run, and writer and restart stages remain unadmitted.
The approved read-only OS-copy diagnosis found the same APT error in
both lanes: `--no-download` left the local `runc` archive pathname
non-absolute. Both full logs were copied privately to their loaders,
and both temporary copies and snapshots were verified absent by 11:44 UTC.
The corrected bootstrap permits acquisition of the sealed local archives
only, using real empty APT sources in the same private network namespace.
The user approved replacing the two failed source VMs under the original
lease. Azure deleted the failed OS disks and linked fallback schedules
with their VMs. The original NICs, NSGs and sealed data disks remained
intact. Restore only each source VM and its exact original fallback
schedule, with the same deadline and no network-rule changes. At 11:51
UTC both replacements were running with new VM and OS identities,
the original sealed disks and NICs, and enabled same-deadline shutdown
schedules. Both replacements produced the bundle-bound TLS certificate
fingerprint by 11:57 UTC, and both loaders started authenticated source
verification. The PG17 lane finished at 12:32 UTC and the PG18 lane at
12:35 UTC. Both verified PostgreSQL 17.6 with mutual TLS and a read-only
role. Ordered COPY matched the independent fixture oracle for the 56,000,000
base rows (561 ranges) and each 560,000-row standalone delta (18 ranges
each). The private receipts matched the original bundle hashes and the
replacement VMs' boot fingerprints. Managed Run Command reported terminal
success in both lanes. Reboot recovery was not exercised.

The post-parity writer preview showed only the 14 scoped creates and 42
unchanged existing resources across the two PostgreSQL groups. The original
lease deadline was 00:29:34 UTC on November 24, so the clean suite had to start
by 14:14:34 UTC on November 23, after writer readiness and credential
verification. The preview did not itself authorize deployment or faults.

The user approved the two writers and the clean cases at 12:39 UTC.
The deployment uses the actual enrolled PostgreSQL lease IDs, not the IDs
in the initial preview inputs. A fresh provider preview matched all 14
reviewed creates with only those ownership tags updated and 42 unchanged
resources. The incremental deployment was submitted at 12:42 UTC. No
restart, recovery case, deadline extension, or shared network change was
approved. After control-plane readback, verify the client-facing `verify-full`
TLS session from each private loader, the actual Entra token lifetime through
the lease plus five minutes, and effective AGE 1.8 on its writer before
launching the clean suites.

Azure reported the writer deployment successful by 13:02 UTC. Both
eight-vCore writers were read back with their own AGE group, sole NAT
firewall rule, Entra-only authentication and scoped loader identity.
By 13:06 UTC, SQL reported PG17.11 and PG18.6, both with AGE 1.8.0 available
and preloaded, no pending preload restart, verified client TLS 1.3, and
Entra token expiration more than 12 hours after the original lease cutoff.
Both clean suites started at 13:06:50 UTC. At 13:08 UTC, `create` had
committed 1,160,000 rows on PG17 and 1,220,000 on PG18. No clean case
had yet finished canonical verification. The independent guard still
returned `retain` for both exact groups; projected MTD was USD 3,486.21.
By 13:56 UTC both `create` jobs had committed all 56,000,000 rows.
PG17 matched all 561 independent target digest ranges by 14:13 UTC;
PG18 matched the same oracle by 14:19 UTC. Both runners had started
`replace`. The persisted receipts show that the new graph matched all 561
ranges at 15:18 UTC on PG17 and 15:20 UTC on PG18. Both lanes also proved
that the old graph remained visible while the new graph loaded and that
promotion kept the old graph as the backup.

At 15:45 UTC on November 23, Azure Activity Log recorded the organization
auto-stop deallocating both loaders and both sources. The next status call
could not reach the stopped loaders. Only the existing loaders were started
normally for readback; no migration or fault was replayed. Both `create`
cases passed. Both `replace` cases are incomplete: the retained backup
digest did not finish. Neither lane started `append` or `upsert`, emitted a
terminal clean-suite receipt, or ran the post-migration source parity
check. This stop is not a restart test or evidence of a migration error.
The latest guard read at 23:10 UTC recorded USD 602.37 posted MTD and a
USD 3,458.84 conservative projection against the USD 3,750 ceiling.
The four private incremental loader and source OS snapshots were verified
before the two exact groups were deleted. Fresh reads verified both groups
and their writers absent by 23:22 UTC. After both group 404s and the
zero-consumer check, only `p2-postgres-pg17` and `p2-postgres-pg18` were
removed. Final reads confirmed their absence and that the retained VNet,
`tiny` subnet, NSGs, and NAT were unchanged.

For a new PostgreSQL attempt, schedule source staging and writer allocation
backward from a verified uninterrupted operating window and budget the old
graph digest and post-run source scan in addition to the four clean modes.
Do not infer a recurring schedule from a single stop timestamp or weaken
the existing admission bounds. If the full suite cannot fit, first define
and approve shorter independently guarded runs with auditable prerequisites
for their dependent modes. Do not bypass the organization auto-stop or
carry forward missing proofs.

**PostgreSQL retry preflight, 2026-11-24 JST.** The same automation caller
deallocated qualification VMs between 00:45 and 00:47 JST on each of
November 22, 23, and 24. That is evidence of the observed stop window,
not authoritative confirmation of the schedule. A candidate 16-hour
window is 07:30–23:30 JST: require source proof by 10:30 and dispatch both
clean suites by 11:10 with SQL-ready writers. The runner rejects admission
after 11:14 and must start its first target case by 11:29. The ten-hour
target budget ends at 21:29, leaving one minute for the handoff and then
90 minutes for the source-after COPY check. Reserve 23:00–23:15 for evidence
and 23:15–23:30 for retirement. Do not allocate writers if they cannot be
ready by the dispatch cutoff. Graph sizes and parity checks are unchanged.

The retry needs a fresh pair of disposable groups, guard and lease IDs.
November's unposted commitments and retention reserves are not released
by deleting the first pair. Keeping the USD 3,486.21 conservative
commitment and adding the same USD 475 for the retry projects
USD 3,961.21. The original USD 3,750 limit blocked this projection.
The user then approved an extra USD 1,500 for November only. The retry is
within the new USD 5,250 limit with USD 1,288.79 headroom. USD 602.37 posted
MTD is not settled spend. The top-up requires explicit opt-in in the fresh
guard settings. It expires at the December UTC boundary; the lease and its
reserved cleanup and polling time must fit before then. Prior guards and
the default USD 3,750 limit are unchanged.

The new proposed wave is `20261125-w02`, November 25 at 07:30–23:30 JST.
Provider what-if showed only two new groups, two group-scoped guard
assignments, and the two previously reviewed source subnet children. All
other retained network and evidence resources were excluded from changes.
The draft guard is local only; the groups and subnet children remain
absent. The organization has not confirmed the uninterrupted window, so
no resources were created or scheduled for that draft.

**PostgreSQL retry, 2026-11-24 JST.** The user confirmed the organization
auto-stop exception and asked to resume immediately. Azure showed
`CostControl=Ignore` on the retained group, not on any disposable group.
Applied the same tag only to the two newly enrolled `20261124-w02`
PostgreSQL groups and verified both readbacks. The independently published
budget guard is scheduled every 15 minutes with the 16-hour lease
09:19 JST on November 24 through 01:19 JST on November 25. VM fallback
shutdowns stay enabled. Fresh MTD postings were USD 615.69; the
conservative projection stayed USD 3,961.21 against USD 5,250.
The first scheduled guard returned `retain` for both scopes at 09:19 JST.
The worker CLI returned `DeploymentNotFound` while the shared VNet processed
the source-only subnet creates, but the deployment subsequently reached
`Succeeded`. Read-only reconciliation verified both private loaders running
with their scoped disks and shutdown schedules at 09:21 JST, without
resubmitting the deployment. Serialize future subnet and worker writes to
the shared VNet. Only the clean routes are in scope; restart faults and P3
remain unapproved.

At 11:19 JST both new sources had passed pinned mutual TLS, PostgreSQL
17.6 read-only privileges, and all 597 ordered COPY ranges against the
frozen oracles. The two writer resources passed the control-plane checks
at 11:41 JST. The initial SQL probe rejected the new wave before connecting
because part of its role and database check still named the old wave.
The corrected probe authenticated to the existing writers without replaying
allocation, parameter changes, or administrator registration. Both passed
SQL admission by 11:43 JST: PG17.11/PG18.6, AGE 1.8.0 preloaded, verified
TLS 1.3 and Entra token coverage through the lease. Both clean suites
started at 11:44 JST.

At 15:33:30 JST (PG17) and 15:44:09 JST (PG18), Ubuntu unattended upgrades
restarted the clean service before the independent graph check completed.
Both systemd journals record a stop followed by a start, and both
unattended-upgrade logs name `agefreighter-p2-postgresql-clean.service`
in `systemctl restart`.
The second invocation refused admission because less than 12 hours
16 minutes remained. The VMs stayed running; this was not Azure auto-stop,
a target outage, or a controlled restart fault.

Both `create` and `replace` passed independent 56M-row checks (561 ranges),
including atomic replacement and retained backup parity. PG18 `append`
also passed (56.56M rows, 577 ranges). PG17 `append` and PG18 `upsert`
each committed 560,000 rows, but their independent target scans were
interrupted; PG17 `upsert` did not start. No clean-suite or source-after
proof was produced by either original invocation. Audit only the exact
committed jobs and sealed sources without replaying writes; keep that
evidence separate from a complete clean run. For future runs, scope the
`needrestart` exclusion to the disposable clean unit and reject duplicate
execution before invoking the test binary.

The standalone PG18 digest was disconnected at 16:04:42 JST with SQLSTATE
`57P01` (administrator shutdown), after the control plane accepted a
cluster write at 16:04:01 JST. The timing does not establish the operation
that terminated the session. PG17 also received `57P01` at 16:16:55 JST;
no corresponding management write was observed at the initial readback.
Recheck each enrolled writer's readiness, then allow at most one retry
of the read against the same committed job, active generation and frozen
oracle. Collect target and source evidence independently so a target
disconnect does not discard source parity. Do not submit a cluster change,
reload the delta or relax the clean-suite gate.

Both read-only retries matched the frozen full-graph oracle: PG18 `upsert`
at 17:02:53 JST and PG17 `append` at 17:14:33 JST, each with 56,560,000 rows
across 577 ranges. Both independent source-after scans matched all 597
ordered COPY ranges per lane, including the base and both standalone deltas.
No migration writes were replayed. That brings PostgreSQL target parity to
**7/8 cases**, but neither original runner finished. PG17 `upsert` was not
run; terminal clean suites and approved restart recovery remain open.

Both disposable groups and their writers were confirmed absent by 17:20:38
JST, after all four OS disks were preserved as private incremental
snapshots. Only the two approved source-subnet children were deleted after
the zero-consumer checks. Their absence and the unchanged retained network
were confirmed by 17:20:52 JST. The original lease was not extended.

Japan East reported 8/101 regional VM vCPUs, 8/100 DDSv5 and 0/100 EBDSv5;
the same two lanes would raise those to 56/101, 24/100, and 32/100.
The pinned Ubuntu image and both VM sizes were still offered in zone 1;
that does not reserve VM or HorizonDB capacity.

For the approved clean-only retry `20261127-w03`, provider validation and
What-If covered only two new PostgreSQL lane groups, two group-scoped guard
assignments, and the two isolated source-subnet children. On November 26
at 17:00 JST, only the groups and their guard roles and schedules were
enrolled. The user then advanced the 16-hour lease to November 26,
17:14 JST through November 27, 09:14 JST, keeping the same groups,
cost reserve and retirement scope. The four replacement guard schedules
were verified before disabling the original schedules.
The November projection is USD 4,436.21, including the USD 475 new
reservation; that leaves USD 813.79 under the November-only cap.
Start billable workers only after the first scheduled `retain` for both
groups. Run both complete clean suites; do not inject restart faults.
The first replacement guard retained both lanes at 17:14 JST; the two
isolated loaders began fixture staging in parallel at 17:16 JST.
On November 26 both PostgreSQL 17.6 sources matched all 597 independent
COPY ranges by 19:06 JST. The writers reported PG17.11 and PG18.6,
both with AGE 1.8.0, TLS 1.3 and Entra token lifetime covering the lease.
Both clean suites started at 19:31 JST. The four OS disk identities were
recorded before expiry.
By 21:42 JST, both `create` cases had independently matched all 56M rows
across 561 ranges. Both `replace` cases had committed 56M rows and verified
atomic promotion. Both replacement graphs and retained backups later
matched the independent 56M-row digest (561 ranges). Both `append` and
`upsert` cases matched 56.56M rows across 577 ranges. The after scans matched
the before receipts across all 597 source ranges in each lane. The PG18
suite finished November 27 at 00:37:29 JST; PG17 finished at 00:47:56 JST.
Both exit-zero process receipts and linked suite receipts were independently
verified by 00:53:10 JST: **8/8 clean target cases, 2/2 terminal suites**.
No deliberate restart ran. The three-hour recovery case alone no longer
fits before the 09:14 JST cutoff at the morning review; do not extend
this lease or use the clean pass as recovery credit.

The guard started at 09:16:19 JST, preserved the four OS disks, and
submitted deletion of both exact groups. Independent readback verified all
four private incremental snapshots. By 09:55:35 JST both exact groups
and writers returned `ResourceNotFound`. By 09:55:59 JST both approved
empty source subnet children were absent and the retained VNet, subnets,
NSGs, and NAT matched the pre-deletion inventory. Final ARM reads
independently reconfirmed group, writer, and subnet absence.

For a future recovery wave, require at least 5 hours 1 minute at recovery
admission: one shared three-hour case deadline across initial and resume,
one minute to hand off, 90 minutes for source-after, and 15 minutes each
for evidence and retirement. In w03 both clean results were verified 7
hours 39 minutes after enrollment. At that observed pace, a fresh 16-hour
lease would leave about 3 hours 20 minutes of slack after the recovery
reserve, but this is not guaranteed. If the clean suite takes longer, skip
the fault rather than extend the lease or reduce the reserves.
The approved same-shape pair, `20261127-w04`, was advanced to November 27
at 10:58 JST through November 28 at 02:58 JST. The four replacement
schedules were verified before disabling the original 13:30 JST schedules.
The first scheduled guard returned `retain` for both lanes at 10:58:40 JST.
Both private loaders were running by 11:00:26 JST. The fixtures passed
against the frozen oracles by 11:58:29 JST; by 12:10:17 JST both private
PostgreSQL source VMs had booted and both independent mTLS COPY scans
had started. Both PostgreSQL 17.6 sources matched all 597 COPY ranges
by 12:49:32 JST (56M base rows across 561 ranges and 560,000 rows across
18 ranges for each standalone delta). The writer Provider preview
admitted only 14 exact creates. Both single 8-vCore writers passed
Entra SQL admission at 13:14:10 JST: PG17.11 and PG18.6 with AGE 1.8.0,
verified TLS 1.3, and credentials covering the lease plus five minutes.
Both clean suites started by 13:14:43 JST. The four exact OS disk
identities were frozen for retirement. Recovery still requires terminal
clean proof on the same admission and at least 5h01m remaining before
02:58 JST, so 21:57 JST is the latest admission boundary.

The PG18 clean suite exited at 13:16:33 JST before any migration case.
`CREATE DATABASE` lost its response at the client-side 90-second probe
timeout. A fresh read-only Entra/TLS catalog query at 13:28:10 JST found the
exact database owned by the admitted role and no matching active create.
That is database-creation evidence, not a clean pass; do not repeat DDL,
reuse the partial clean attempt, or run the PG18 restart. Future builds
give the one-shot database create the existing hard setup deadline,
separate from the 90-second read-only probe. The admitted w04 artifacts
are unchanged. At 13:58:50 JST the independent watcher confirmed PG17
had committed all 56M `create` rows. By 14:30:55 JST its independent
target digest matched the frozen root and all 561 ranges; `replace`
had committed 8,940,000 rows. At 15:14:01 JST the watcher confirmed the
atomic promotion and all 56M replacement rows committed. By 16:18:11 JST
both the new graph and retained backup matched the frozen root and all
561 ranges, qualifying PG17 `replace`. `append` had started.
By 18:05:57 JST `append` and `upsert` each had committed 560,000 rows
and matched their independent 56.56M-row, 577-range roots. The PG17
target cases are 4/4. The source-after COPY receipt matched all 597
source-before ranges, and the linked exit-zero clean receipt was
independently verified at 18:49:34 JST. The controller moved on to the
PG17 harmless-marker rehearsal; PG18 remains ineligible for recovery.

The non-faulting PG17 rehearsal completed in the guest at 18:49:43 JST.
The controller did not begin its exact `instanceView` read until the
Azure CLI submission returned at 18:50:38 JST. End-to-end receipt took
**55.93 seconds**, above the approved 30-second gate. Neither lane
started a recovery job, produced a restart permit, or sent a restart.
On November 28, independent Azure GETs verified both w04 disposable
groups, writers, and source subnet children were absent at 03:38:07 JST,
with the retained network unchanged. At 03:38:27 JST all four private
incremental snapshots matched the original OS disk UUIDs. The nonzero
controller exit records the rehearsal failure, not a retirement failure.
Do not rerun w04. The successor
transport uses one ARM PUT with `asyncExecution: true` and no
long-running-operation polling, then reads the exact expanded
`instanceView`. This avoids the blocking CLI submission and any SDK
resubmission. The successor controller adapter refreshes its ARM credential
during long reads, retries only transient reads within the existing cutoff,
and prevents resubmission per loader phase even if the command nonce changes.
Offline tests cover both handoffs at 30.000 seconds and their rejection at
30.001 seconds. The successor dispatch gate links the terminal same-lease
clean proof, original job and both handoffs to the existing one-shot
collector. It rechecks the exact observer marker and VM incarnation before
dispatch. Mocked tests accept the two exact lanes and prove no dispatch
for rejected gates or changed readbacks and no reissue after a lost
restart response. The continuation consumes only the accepted dispatch
receipt, requires the exact Activity Log pair before the original
resume cutoff, and verifies the recovered checkpoint, unchanged source,
independent graph digest, and linked exit-zero proof. A successor wave
still requires these proofs from real Azure runs. No threshold or
downstream proof requirements change.

This wave adds USD 475 of reserve, for a conservative November projection
of USD 4,911.21 (USD 338.79 headroom).
Posted MTD at the readback was USD 829.79; do not substitute that smaller
number for accrued and committed costs. Both Provider What-If previews
showed only two lane groups, two group-scoped guard assignments, and two
source subnet children. A Linux/amd64 candidate and guard are pinned.
Later-stage previews must verify actual dependencies and capacity.
The old clean-only lease is not reusable. Approval separately covers
new provisioning and evidence-first retirement and the two exact
one-time restarts, subject to all timing and admission gates.

At the November 27 morning preflight, only 45 Japan East VM vCPUs were
free while w03 was active; its replacement pair needs 48. After the w03 VMs
were removed, 93 of 101 regional VM vCPUs were free (DDSv5 8/100 used,
EBDSv5 0/100 used). The quota API again returned `BadRequest` for HorizonDB.
Refresh quota and do not assume writer capacity for a new wave.
A correlation-only Activity Log read returned
an existing Compute write sequence in about one second, including events
for another VM. The read-only collector rejects all non-restart sequences
and refuses a restart for any other VM under the same correlation. This
measured lookup latency, not ingestion or dispatch. Neither existing loader
had managed boot diagnostics enabled; it is not an available arm delivery
path for w03. A new lane still needs an independently timed arm delivery
and dispatch rehearsal before any restart.

The candidate uses one uniquely named managed Run Command per loader
to observe the published arm without opening any inbound path. The
observer waits for a digest marker emitted after durable publication;
only the digest, job, target, row count and time bounds leave the guest.
Rehearse the same transport on both new loaders with a harmless marker
under a separate command name. Require no more than 30 seconds from
guest publication to terminal observation in either lane; if either
misses the bound, do not dispatch that lane's restart. For an approved live fault, the operator
dispatcher re-reads the exact VM ID, lease and terminal observer from ARM.
It syncs an exclusive intent before one restart request. The evidence
collector reads the ARM correlation and arm digest from its bound receipts.
A missing or ambiguous response blocks a retry; it is not evidence that
the VM stayed up. The write path has only been exercised with simulated
ARM responses; no restart permit was issued and no live restart ran.
The loader uses separate transient initial and resume units, each with a
durable one-time claim and the original lease. PG17 requires the initial
unit's linked exit-zero interruption receipt; PG18 requires a distinct
loader boot. The resume unit requires the hash-bound restart evidence,
the restored TPM client and read-only fixtures, and records success only
after the linked target and source-after suite. These launcher gates were
checked offline, not through an Azure reboot.

The eight w03 Compute VM delete success records had event-to-submission
lags of 1m31s to 3m08s. Delete success is not a rehearsal for either
restart action: it does not measure dispatch, the time until a query
returns the whole event pair, or the guest's return to readiness.
[Azure documents a usual Activity Log availability of 3 to 20 minutes](https://learn.microsoft.com/en-us/azure/azure-monitor/essentials/activity-log),
so do not rely on these samples to meet the 15-minute resume gate. Keep
resume blocked if the exact restart pair has not arrived before the
original cutoff.

The tracked launcher limits the package-upgrade restart exclusion to
the clean unit and claims each attempt durably. A target snapshot read
terminated by SQLSTATE `57P01` may retry once within the same case deadline
against the same job and oracle. The retry never repeats migration writes
or extends the lease. Verify both terminal clean receipts and preserve four
private OS snapshots before confirming exact group, writer and subnet
retirement.

At 08:16 UTC on 2026-11-23, Japan East reported 24 of 101 regional VM vCPUs
used, 24 of 100 DDSv5 and 0 of 100 EBDSv5. Both PostgreSQL routes together
would raise usage to 72, 40 and 32, respectively. Prior SKU readback showed
zones 1–3 for both VM SKUs and Premium SSD v2; neither quota nor what-if
reserves capacity. The quota CLI returned `BadRequest` for HorizonDB, so the
writer preview is not independent proof of a managed-service quota or
allocation. Posted MTD was USD 495.04. With the full CSV commitment and
billing lag carried forward, the remaining USD 475 PostgreSQL reservation
keeps projected MTD at USD 3,486.21, leaving USD 263.79 of headroom. Refresh
cost and quota again before deployment. At the 12:35 UTC guard readback,
both groups still had a `retain` decision, posted MTD was USD 510.17 and
the conservative projection was unchanged. VM quota readback showed 56 of
101 regional vCPUs used, 24 of 100 DDSv5 and 32 of 100 EBDSv5.

For the enrolled CSV lanes, generate and verify the source on the dedicated
256 GiB fixture disk before provisioning the writer. Keep the fixture receipt,
migration evidence and telemetry on the 128 GiB OS disk for private
preservation. Use a 512 GiB writer *planning allowance*, not a provisioned
storage setting: three full generations at the earlier P2 sizing coefficient
of approximately 42.4 GB per generation leave room for verification sorts and
WAL. Stop at 80% of that allowance or either worker volume.

The CSV harness runs create, atomic replace, append, upsert, and one recovery
rehearsal per major. It observes the old graph online during replace and
independently digests the retained backup. The PG18 fault uses a TLS-transparent
relay confined to the loader's private mount namespace; the SQL observer
continues to connect directly to the writer. Resume uses the original job ID
and configuration in both lanes. This is the first CSV wave, not the full P2
recovery matrix, the Neo4j tuning study, or a P3 qualification.

On 2026-11-23 the first independently scheduled guard verified both leases
and returned `retain`. Both private workers then started fixture staging in
parallel at 03:14 UTC. Both verified base, append, and upsert fixture parity
before writer admission. HorizonDB rejected custom AGE parameter groups at
pool creation; both pools were created with their major's default group and
then updated in place to the AGE group. The two CSV suites started at
04:43 UTC. By 05:46 UTC, both initial create cases had committed 56,000,000
rows and matched the independent base digest across all 561 ranges.
The targets reported PostgreSQL 17.11 and 18.6, both with AGE 1.8.0. Both
lanes had started replace; atomic promotion and the backup digest were
still pending. At 06:35 UTC, PG17's replacement graph matched the same
56,000,000-row / 561-range oracle and produced the atomic visibility proof.
By 06:48 UTC, PG18 also matched that oracle and produced its atomic visibility
proof. At 07:08 UTC, PG17's retained backup matched all 561 ranges and PG17
started append. At 07:36 UTC, PG18's retained backup also matched all 561
ranges and PG18 had started append. By 08:04 UTC PG17 had verified `append`
at 56,560,000 rows across 577 ranges and started `upsert`. By 08:28 UTC,
PG18 had also verified `append` against that same oracle and begun `upsert`.
By 08:50 UTC PG17 had matched the combined upsert oracle across all 577
ranges and 56,560,000 rows. Its loader was killed with SIGKILL at 14,000,000
committed rows (25%) and resumed the same job from the same durable
checkpoint. PG18 also matched the upsert oracle at 56,560,000 rows in
577 ranges. At 33,600,000 rows (60%), its lane-local relay closed two
writer connections, and the same job resumed from the retained checkpoint.
At 09:58 UTC, PG17 had passed all five cases, including all 561 recovery
ranges and the final source integrity check. PG17's evidence OS disk
was preserved as a private incremental snapshot before deletion; a
fresh GET verified the exact disposable group was absent at 10:09 UTC.
By 10:17 UTC PG18 had passed all five cases, including recovery of
56,000,000 rows matching the same independent root in all 561 ranges
and the final source integrity check. Its evidence OS disk was also
preserved as a private incremental snapshot before deletion. A fresh
GET verified the PG18 disposable group was absent at 10:21 UTC.
The first CSV wave passed 10/10 assigned cases; this does not cover the
remaining P2 recovery and tuning matrix.

### Remaining P2 waves: schedule and cost sensitivity

These are planning bounds, not authorization or measured P2 runtime. Use
fresh approved leases and do not replay w04. Start no P3 route before the
P2 correctness, tuning, and updated cost gates pass.
On November 27 at 22:30 JST the user confirmed that the USD 5,250 monthly
qualification budget continues from the December UTC billing month
(December 1 at 09:00 JST). On November 28 the user prioritized elapsed
time and parallel execution over waiting for the new billing month.
Neither current scale approvals nor the guard's lease, cost and
retirement checks changed.

| Candidate | Parallelism and required work | Planning envelope |
|---|---|---|
| PostgreSQL recovery | Two independent PG17/PG18 lanes, each with four clean cases and same-lease source-after before its approved restart. | `20261129-w01` passed PG17 source-VM recovery. `20261130-w01` passed 8/8 clean cases, but PG18 resume failed after the loader restart. Both waves are retired. |
| Neo4j 4.4.48 and 5.26.30 | Begin with two lanes for the same pinned source version, one per writer major. Use independent source VMs/disks, frozen before/after hashes, and ordered index seeks on initial and resumed pages. Preserve the existing four individually rehearsed fault types; never use a shared source reboot. Run the one-variable tuning candidates separately from qualification. | `20261206-w13` passed 8/8 Neo4j 4.4.48 clean cases (PG17 `17.11` and PG18 `18.6`, AGE `1.8.0`), `20261206-w14` passed 2/2 Neo4j 4.4.48 recovery cases (`process` SIGKILL on PG17 and `source` container restart on PG18), `20261206-w15` passed 8/8 Neo4j 5.26.30 clean cases, `20261206-w16` passed Neo4j 5.26.30 `target` connectivity recovery on PG17 (`4e4289ffae025cd786d6f07d1938936dc2a0e7d8f84b847bdfae23cdeeb2ef94`), and `20261206-w18` passed Neo4j 5.26.30 `loader-reboot` recovery on PG18 (`eb9c8934103453f27eae8758856a0502db2b6c090caf4ac33f9c5d3fa6fb69b1`); all Neo4j P2 waves (`20/20` cases) are completed and retired. |
| Cosmos NoSQL and Gremlin backing documents | Seed and verify the private immutable source before starting writer hours. Admit one load at a time per 60,000 RU/s account until measured aggregate headroom warrants parallel reads. Use the ordinary or partition-aware oracle as appropriate and independently verify source identity/ETags before and after each lease. Fault only the exact loader or lane-local connection, not the source account. | P1 time scaled 10× at 60,000 RU/s gives 224.61 target lane-hours for the four routes with four recovery cases each, or USD 1,714.97 at USD 7.635248/h (writer, loader, and source RU). This excludes seeding, repeated setup loads, source retention, storage, and reserves. |

On November 28, PostgreSQL successor `20261128-w01` passed all four clean
cases on each writer major at 16M vertices and 40M edges, including atomic
replacement with retained backup and unchanged source-after. The harmless
marker passed on both lanes (24.03s PG17 and 22.44s PG18), but both initial
recovery services exited 1 at the clean-admission equality check. The
original `+00:00` timestamps and their `Z` round trips reproduced the
structural rejection locally even though the instants were equal. No
recovery job identity, restart permit or dispatch was recorded. Do not
replay the original commands or count these clean passes as recovery.
Offline candidate r20 normalizes both timestamps to UTC before
comparing the complete admission. On November 29 at 03:24:20 JST,
independent readback verified all four private incremental snapshots
against the original OS disk UUIDs and found both disposable groups and
writers absent. At 03:27:30 JST both source subnet children were still
present and independently verified empty; neither was deleted. After
expiry, the 09:58:32 JST readback found both still empty with unchanged
ETags. Candidate r21 requires w01's full retirement and frozen disk
evidence before a new PostgreSQL enrollment; historical w04 evidence
alone or the guard-only w01 receipt cannot admit it. At 10:28:04 JST,
independent GETs confirmed the separately approved PG17 subnet deletion.
After separate PG18 approval, independent GETs at 13:13:54 JST confirmed
both source subnet children absent, all four private snapshots tied to
the original OS disks, and retained network settings unchanged. The
sealed r21 predecessor check accepted the actual full retirement proof.

The approved `20261129-w01` wave kept the USD 5,250 November cap; its
USD 5,240 projection included the unchanged USD 540 reserve. Both clean
suites passed all four cases, including unchanged source-after. PG17
armed the source VM restart at 22.4M of 56M committed rows. A fresh mTLS
probe failed during the interruption and the original COPY reported a
connection reset without the loader rebooting. The same job and graph
generation resumed within 2m49s of the Azure restart and finished with
all 561 target ranges matching, unchanged source-after and exit zero.
PG18 armed at 42M of 56M and restarted its loader, but the original
resume guest command failed after Azure accepted it. The Activity Log
confirms command creation, not
the guest error cause; no terminal resume or recovery credit was earned.
Do not replay either restart. At 07:49:18 JST on November 30 both groups,
writers and exact subnet children were independently absent, the retained
network settings matched, and four private snapshots were verified
against the original physical disks. Candidate r22 verified this full
retirement and freeze offline for subsequent PostgreSQL enrollment, and
adds sanitized resume failure diagnostics without changing the gates.

For the next PostgreSQL trial, scope the fault to PG18 only: fresh
16M-vertex/40M-edge clean and source-after on the same lease, then one
gated loader restart. Do not repeat the qualified PG17 restart. Current
PostgreSQL enrollment is paired. If reusing it for speed, scope the PG17
lane to clean-only and budget the full paired USD 540 reserve for the
16-hour lease and four-hour retirement tail. A PG18-only deployment
needs separate template and guard-path validation. A December run
requires explicit new wave approval, nonempty USD posted-cost data
after the UTC month boundary, reviewed unposted commitments, and fresh
quota, policy, Provider validation and What-if. The USD 5,250 monthly cap
does not carry forward November approval.

The user instead approved `20261130-w01` in November. The r23 controller
uses clean-only PG17 and one conditional PG18 loader restart, with no
change to test sizes or the USD 540 reserve. Five prior PostgreSQL pairs
were independently confirmed absent and their November commitment estimate
was reconciled against current retail rates and posted meters. The
projection remained USD 5,240 of USD 5,250. Only empty enrollment and
controller readiness were verified at arm. The first scheduled guard
retained both lanes at 09:55 JST on November 30. Both private PostgreSQL
sources then passed boot and mTLS COPY parity. The original paired
writer deployment passed control-plane readback, and SQL probes
confirmed PG17.11 and PG18.6 with AGE 1.8.0 and hostname-verified TLS.
Both clean suites started at 12:11 JST. PG17 passed at 16:35 JST and
PG18 at 17:28 JST, with all eight create/replace/append/upsert cases,
independent graph digests, unchanged sources, and exit zero verified.
PG17 was not restarted. PG18 armed at 42M of 56M, passed both 30-second
marker gates and had one correlated Azure restart at 17:58 JST. The
original guest resume failed at 18:01 JST. The exact Run Command
instance view identified exit 1 from the fixture mountpoint probe,
despite LUN 0 still being attached. This does not prove why the boot
mount was unavailable, or the cause of the earlier wave's failure.
No same-job resume or terminal recovery was credited. The offline fix
installs a persistent native mount unit and verifies the admitted disk
and read-only mount before any future resume. A local Ubuntu 24.04
cold boot and deliberate unmount verified both mount paths. The sealed
r24 candidate keeps the original binaries and requires this wave's full
independent retirement and original four-disk freeze, not older evidence.
It does not repair or replay the Azure wave. At 02:34:49 JST on December 1,
independent readback verified both groups and writers absent, four private
snapshots bound to the original physical disks, both exact source subnet
children absent, and the retained network unchanged. The sealed r24 intake
accepted the full retirement with the original freeze and rejected the
guard-only receipt. This does not authorize or qualify another Azure wave.
The 16-hour lease and four-hour retirement tail fit entirely in November UTC.

For overlap, reserve the full 48 VM vCPUs for both PostgreSQL lanes,
including not-yet-submitted sources. A Neo4j 4.4 pair adds 32 VM vCPUs
(16 loader, 16 source), so the combined wave needs 80 regional vCPUs;
a Neo4j 5.26 pair adds 48 and would need 96. The November 28
pre-worker quota reads had 87–93 regional vCPUs free. That supports the
4.4 pair on paper, not the 5.26 pair. After both PostgreSQL source VMs
were created, a fresh November 28 11:52 JST read showed 45 regional VM
vCPUs still free (56/101 used), with 76 DDSv5 and 68 EBDSv5 free. The
4.4 pair would leave 13 regional vCPUs free; the 5.26 pair would need
three more than currently available. Recheck this at admission, and
check writer capacity and isolated source network separately. While
PostgreSQL runs, finish the 4.4 isolated
source and process-run admission and Cosmos source-only preparation. Do
not start either under the PostgreSQL approval. If the measured seed,
source-before and clean phases cannot fit the 24-hour lease, use a
reviewed split rather than giving credit for incomplete proofs.

On November 29, after the PostgreSQL groups retired, Japan East had
85 regional VM vCPUs free (16/101 used), with 92 DDSv5 and 100 EBDSv5
free. PostgreSQL plus the Neo4j 4.4 pair needs 80 vCPUs and leaves five;
PostgreSQL plus the Neo4j 5.26 pair needs 96 and does not fit. Run the
4.4 pair first for PostgreSQL overlap, subject to fresh quota, separate
writer and network admission, and explicit route approval. November
posted ActualCost was USD 1,271.77, which does not include reviewed
unposted commitments. No budget or quota was changed.

On December 1 at 02:36 JST, after `20261130-w01` retired, Japan East
again had 85 regional vCPUs free, including 92 DDSv5 and 100 EBDSv5 free
in the respective families. The 48-vCPU PostgreSQL pair fits. An
independently approved Neo4j 4.4 pair could overlap for 80 regional vCPUs
total, leaving five, provided fresh quota and separate writer and
network admission pass. The 96-vCPU combination with Neo4j 5.26 does
not fit. These are quota checks, not zonal capacity or deployment
authorization. The r24 PostgreSQL pair retains the USD 540 reserve
and requires current December UTC cost evidence before admission.

The Neo4j P2 source entrypoints now have separate admissions for the
dedicated seeding VM and the read-only verification loader. On
2026-11-27, a tiny loopback Bolt check on both pinned versions rejected
writes, verified initial and resumed node and relationship index seeks,
and matched the same independent root for all 560 rows across 45 ranges.
This proves the connector and digest on tiny inputs. The offline
Neo4j-to-HorizonDB clean runner now binds the same admission to
create, atomic replace with retained-backup verification, append and
upsert, followed by full source-after parity. It requires at least
13h46m of remaining lease when entering the clean phase, not including
source preparation or source-before. The detached launcher adds a
30-second handoff allowance, admits one run per loader, and binds
process exit zero to the target and source-after receipts. Its lifecycle
was verified offline, not on Azure. Cloud P2 source seeding, private TLS
staging, target runtime and recovery still require a reviewed deployment
and an approved lease.

The Neo4j 4.4.48 process-recovery worker now has a separate admission
binding the original lease and writer. It uses a fresh recovery database,
kills only its child loader at 25–<30% committed, and requires the same
durable job, checkpoint and generation before resuming within 15 minutes.
Completion requires the full target digest and unchanged source-after
proof. The detached launcher uses the same one-shot claim as clean and
requires the linked fault, resume, target and source-after receipts plus
process exit zero. For Neo4j 5.26.30, the separate target-connectivity
path follows the existing run sheet: isolate only that loader's writer
connections at 60–<70%, restore them, and attest the same durable
checkpoint, full graph, and unchanged source. It cannot consume the
4.4 process approval. For Neo4j 4.4.48 source interruption, the offline
loader now arms at 40–<45% and requires a separate source approval
pinning the original frozen container. An independently operated
stop/start of that container must match the arm and the worker's
observed Bolt source failure before the loader can resume the same
configuration, generation and checkpoint. The loader never dispatches
the stop or start. Full target, unchanged source-after and process exit
zero are still required. The 5.26.30 loader reboot now has a separate
offline two-phase launcher: arm at 75–<80%, require a single correlated
restart of the exact loader and a new boot ID, restore the pinned
read-only fixture if needed, then resume the same job without DDL.
Completion requires all 561 target ranges and unchanged source-after
evidence. The offline r3 candidate is sealed against `fb7210b`, with the
three frozen oracles unchanged. No Neo4j P2 route is qualified on Azure; the 4.4 source
operator and 5.26 loader reboot still require separately approved live
preparation and qualification.

On December 2, the local Neo4j 4.4.48 source rehearsal matched the full
56-million-row base across 561 canonical ranges and both 560,000-row
standalone deltas across 18 ranges each. Raw fixture generation through
frozen verification took 1h07m03s, including 30m52s to seed and stop and
5m10s to seal and read back the store. This is native source evidence,
not an Azure migration result or a bound on Azure prelaunch time. The
approved `20261202-w01` start window expired without either Azure lane
being deployed; live qualification requires a new execution window.
The offline operator now chains original worker and source placement,
private writer and endpoint, AGE/Entra configuration, SQL and migration
evidence, and snapshot-first retirement. Neither mock readbacks nor a
successful control-plane association qualify the route. A successor
requires a new sealed wave and an uninterrupted window; if SQL reports
pending AGE settings, stop rather than injecting a restart into clean.

On December 5–6, sealed wave `20261206-w13` (`preparedSha256 =
32aa6d4f5a96143e20495088637190053fa2e905b23d754cdd83e119fc9b3ad5`,
`qualification.test` SHA-256
`941d5af29a273d1be12bd643852829d1d0ed9b974f662dc0774e34d504ffa278`)
completed the full private Neo4j 4.4.48 → HorizonDB PG17 (`17.11`) and PG18
(`18.6`) clean pair in Japan East zone 1 using private endpoints (`10.86.1.6`
and `10.86.1.7`), isolated source subnets `10.86.3.64/28` (`10.86.3.68`) and
`10.86.3.80/28` (`10.86.3.84`), and AGE `1.8.0`. Both lanes passed full
56,000,000-row fixture generation, loopback TLS seeding, source disk detach
and private source VM boot, writer SQL verification, and `source-before`
canonical parity (PG17 SHA-256
`0e25fc1172a7ac08475a66efeb0da8474fa1144b97c1aa4e2638484f397fd2aa`, PG18
SHA-256 `ffdd77d996d544f00b712b29f30d7023c637186a850f813bf73c7ca919b8ff8e`).
Both `agefreighter-p2-neo4j-clean.service` units ran with `NRestarts=0` and
passed `create` (56,000,000 rows / 561 ranges), `replace` (56,000,000 rows /
561 ranges with atomic generation switch `1 -> 2` and retained backup digest),
`append` (560,000 delta rows / 56,560,000 final rows across 577 ranges),
`upsert` (560,000 delta rows / 56,560,000 final rows across 577 ranges), and
unchanged `source-after` parity (597 total source ranges per lane), exiting
`0` at 04:38:37 JST on PG17 and 05:02:21 JST on PG18. Terminal clean-evidence
readback succeeded on both lanes (`clean-evidence-pg17-verified.json` SHA-256
`9deda14eb39b7d42695471096cf39bd5412e9388be6f93b64edfecdbcabe658b` /
`cleanSuiteSha256 = 874ea7191165191efa895b7cc1695d7cd2794d0f837771b717b4449d45afc00d`,
`clean-evidence-pg18-verified.json` SHA-256
`aa7c8374107be17c0ab801f8cecb1aad2db36b9679dbb967a73ca8b82cea0895` /
`cleanSuiteSha256 = a63f231445d655ead2c890b894c1edeef315eaa2a7b7edc405a6744720f70881`):
**8/8 Neo4j 4.4.48 clean target cases, 2/2 terminal suites**. Following user
approval for immediate retirement and snapshot cleanup, both W13 resource
groups were retired snapshot-first and verified absent via the unmodified
sealed retirement verifier at 10:37:32 JST (`guard-retirement-readback.json`
SHA-256 `077f3a46574842cf8448db9427471ad31ad1b8eecadc29983854a454e1e4fe43`),
and all 81 snapshots in `rg-agefreighter-horizon-tiny-20261118` were deleted
(`0` remaining; post-retirement December forecast **USD 3,364.33**, posted
**USD 1,066.68**, SHA-256
`a731c63adaf45b6d45d3e3e9924bc587b60921da32032945ca3967a3b4c6d5de`).

On December 6, following user authorization to execute the remaining P2 waves
in parallel up to the cost-guard ceiling, `20261206-w14` (`preparedSha256 =
9f3bcaad0489d829b8d990042a2f70733fa3c400f80eb8b0b857fe4d9d91cf94`,
`candidateManifestSha256 =
e702b699a95b64fafb47efe3a84dd38e01c852606124e25e158c26c91bf39060`) and
`20261206-w15` (`preparedSha256 =
4bc32bf03038148d2d94ff417ebdc83194e4c4bc032dc2e9f9d60dfdc992dd86`,
`candidateManifestSha256 =
449e461ba3c1f35015b5e2d5a42de8c8d8236d0238de39fc6505456dd864a17d`) were
enrolled and launched simultaneously (64 `Standard_EDv5` vCPUs total). W14
completed both Neo4j 4.4.48 recovery qualifications: PG17 `process` recovery
(`SIGKILL` at 14,000,000 rows / 25%, same-job/checkpoint/generation resume to
56,000,000 rows / 561 ranges and unchanged `source-after`,
`clean-evidence-pg17-verified.json` SHA-256
`6d8e07fae0eacc3dfcc6adf65270253267285af302b1519cfdb9881c6549a456`) and PG18
`source` recovery (`afhp2-neo4j44-fixture` stop/start at 22,400,000 rows / 40%
with worker exit `79`, same-job/checkpoint/generation resume to 56,000,000
rows / 561 ranges and unchanged `source-after`,
`clean-evidence-pg18-verified.json` SHA-256
`6d8fa8ceac81885e877999c3f65af34718a0a6004234f79780a082646a6714b1`). W14 was
immediately retired snapshot-first and verified via the unmodified sealed
retirement verifier at 17:44:41 JST (`guard-retirement-readback.json` SHA-256
`2b8c2531c1c67755cc809161794a86e1a0eddcf8d46bead5836f55933c2f4896`), freeing
32 vCPUs for `20261206-w16` (`preparedSha256 =
ff5baa2772ba43364584d440372b8469231d0c52dca940b9180ba368707068f7`,
`candidateManifestSha256 =
c0e064a8526a637fa7b3fc0d40dc90866f6c56fc4c397db1e1d36b6679d2d8e4`: Neo4j
5.26.30 `target` connectivity fault recovery on PG17 and `loader VM reboot`
recovery on PG18). W15 then completed all eight Neo4j 5.26.30 clean migration
cases (`create`, `replace` with atomic generation switch `1 -> 2` and retained
backup, `append`, `upsert`, and unchanged `source-after` on both PG17 and PG18:
`clean-evidence-pg17-verified.json` SHA-256
`b57a1c53ca5b6a3b5ff7392e95cf0da61f61fd3030aa1ab794b898e7c5bd5671`,
`clean-evidence-pg18-verified.json` SHA-256
`a39d001b890ce6bd937ad4451bfde18771854695df0e39e14e3628cfbc79c3f1`) and was
immediately retired snapshot-first and verified at 20:35:30 JST
(`guard-retirement-readback.json` SHA-256
`2a8a20775b0bf5002d08d4a21149359be353c15fe433af3d1365af8677657d6a`, followed
by temporary snapshot, subnet, and schedule cleanup). W16 then completed Neo4j
5.26.30 `target` connectivity fault recovery on PG17 (1,420/2,800 batches /
63.6% committed, local `iptables` TCP/5432 drop/restore with worker exit `78`,
same-job/checkpoint/generation resume to 56,000,000 rows / 561 ranges and
unchanged `source-after`: `clean-evidence-pg17-verified.json` SHA-256
`4e4289ffae025cd786d6f07d1938936dc2a0e7d8f84b847bdfae23cdeeb2ef94`), and W18
(`20261206-w18`, `preparedSha256 =
689d8549e99b67bfdd662615426f57c1a05085521fd206ee47a544f57ac19107`) completed
the final Neo4j 5.26.30 `loader VM reboot` recovery on PG18 (1,600/2,800
batches / 75.0% committed, Azure VM `restart` with boot ID change
`c60d18ca-7e1b-486d-b48c-9477c858fd93` ->
`ec79893d-8df3-49da-b62c-3d6f5281c595`, same-job/checkpoint/generation resume
to 56,000,000 rows / 561 ranges and unchanged `source-after`:
`clean-evidence-pg18-verified.json` SHA-256
`eb9c8934103453f27eae8758856a0502db2b6c090caf4ac33f9c5d3fa6fb69b1`). All P2
resource groups, temporary snapshots, source subnets, NSGs, Automation
schedules, and runbooks have been deleted and verified absent (`0` remaining).

On November 27, standalone P2 Gremlin backing-document exports for
append and upsert independently matched all 18 partition-aware
canonical ranges and 560,000 input rows each in the offline production
decoder. These are source fixture receipts, not final-graph oracles
and not proof of Cosmos ingestion, live source immutability or target
migration. Keep the three proofs separate.

The offline Cosmos identity/ETag verifier checks the pinned fixture membership
without cross-partition ordering. It scans indexed label projections and a
separate all-document count projection, for both NoSQL and Gremlin backing
documents. Offline before/after scans of both standalone P2 deltas per layout
matched all 560,000 rows and 18 ranges per delta despite reversing the query
order. On November 28, simulated pagers streamed the frozen 56-million-row
base for both layouts. Each layout matched all 561 ranges after reversing
rows within pages and changing page sizes (61,600 vs. 83,656 pages, including
the pass for unknown labels). This checks full fixture membership and ETag
comparison at P2 size without contacting Cosmos. Add measured source-before
and source-after scan time and RU to each proposed lease, including the
second pass for unknown labels. Confirm the queries and index policy on
a separately approved private canary; actual Azure costs and runtime are
still unmeasured.
The source-only worker now binds scans to the independently pinned seed/access
readback, lease, VM reader identity, two private endpoints and container resource
IDs. The pinned SDK's regional routing and empty-page continuation were verified
against offline responses; no Azure reader or target was launched.
The tiny source-only canary uses a separately admitted disposable account
and the same two projections against a pinned 560-row fixture for one
layout. It requires live continuation and reports metered page charges
within a four-minute scan window. Its distinct receipt and account cannot
admit a full P2 run. The canary still needs an approved live lease.

For Cosmos, the four clean cases alone project **15.91–22.65h** per route,
before provisioning, independent source checks, and retirement. When all
four cases do not fit in one lease, preserve their dependencies:

1. In one lease, create the base, perform full `replace`, and verify
   atomic visibility plus the new and retained graph roots. The P1-based
   create-plus-replace subtotal is **14.18–19.65h**, before the extra
   backup pass and reserves. Admit only if the measured estimate including
   those stages fits the 24-hour ceiling.
2. In a separate fresh lease, create and verify the base again, then run
   the 1% `append` followed by the 1% `upsert`. The subtotal with repeated
   create is **8.84–12.74h**; both deltas still require full-graph parity.
3. Use a fresh target and one original job per separately leased recovery
   case. Keep each initial/resume pair in the same lease without reducing
   its digest or source-proof requirements. The single-case subtotal is
   **7.43–10.12h**; validate the original checkpoint and fault proof before
   crediting any result.

The offline split clean runner now enforces groups 1 and 2, each starting
from a fresh database. It verifies Gremlin target and retained-backup
identities with the partition-aware comparator. The runner admitted all six
frozen NoSQL/Gremlin final-graph oracles offline, rejecting cross-layout
oracles and standalone delta roots. The one-shot launcher requires process
exit zero and binds all selected target proofs and unchanged source-after
in the same lease. A partial target group or an active unit is not a pass.
The launcher was verified offline; this does not validate group 3 or
establish measured Azure case budgets.

Treat the repeated base and any separately retained or reseeded Cosmos
source as additional billed work and independently approved scope. No
writer or source is left running across leases by default. At the P1
pacing, multiplying the 1.3–1.4h source stage by 10 gives a separate
**13–14h per layout** sensitivity, or USD 140.40–151.20 in 60,000-RU/s
charges for one seed per layout, before loader hours and storage. Seeding
one layout twice or leaving it provisioned between leases raises this
estimate. Require partition telemetry and the existing five-minute
throttle stop; do not assume faster seeding or grant wider source access.

The three illustrative USD 475 reservations plus the Cosmos lane-only
estimate total **USD 3,139.97**. Repeating each Cosmos base once adds
35.01 lane-hours (USD 267.30); even one seed per layout at the lower RU
estimate brings the subtotal to **USD 3,688.07**. That is before source
retention or reseeding, seeder VMs, storage, reserves, Neo4j tuning, and
unrelated spend. Do not book against the cap alone. Recompute commitments,
posted spend and lag reserve after w04 retirement; stagger later waves
across billing months if fresh headroom below USD 5,250 is insufficient.

Keep all data-plane traffic in Japan East with TLS and minimum scoped
identities. Source services and retained evidence use private endpoints/private
DNS; no public VM IP or public Cosmos endpoint is approved. HorizonDB may use
only the explicitly approved single-NAT-IPv4 fallback while its Private Link
provider mismatch persists. HorizonDB uses Private Link, not Flexible Server delegated-subnet
network injection. Its resource provider is `Microsoft.HorizonDb`; the
[current quickstart][quickstart] uses REST API `2026-10-01-preview`, with no
dedicated Azure CLI command. Do not deploy the Flexible Server template under
a HorizonDB name.

The largest VM group needs 80 regional vCPUs: 48 in the source VM family and 32
in the loader family, plus current usage. Four targets need 32 managed-service
vCores separately. Discover actual quota names and SKU/zone restrictions using
the intended subscription; neither a public price nor an earlier successful
deployment proves current capacity. Do not provision until both regional and
family quotas, HorizonDB capacity and Cosmos partition limits are verified.

### First P1 lane: CSV to PostgreSQL 17

P1 fixture preparation started on 2026-11-19 after the 60-case P0 pass.
The frozen base is 1,600,000 vertices and 4,000,000 edges (64 shards, seed
`20260829`); append and upsert are each 16,000 vertices and 40,000 edges.
The independent ordinary and partition-aware oracles produced all six
base/append/upsert roots. The final incremental graph is 5,656,000 records.
This is source evidence only: no P1 HorizonDB case has been executed.

The first live attempt is one `CSV -> PG17/AGE 1.8` lane in Japan East, with
no source database or Cosmos charge. It must not be used to qualify PG18
or another source. Admit the following operations separately:

1. **Lifecycle canary, no database.** Use the exact disposable
   `rg-agefreighter-horizon-scale-20261118` scope, after independently verifying
   that the prior lease is absent. A single `Standard_D8ds_v5` test VM
   `afhs-20261118-p1-canary` with a 128-GiB P10 LRS managed OS disk and a
   two-hour lease must actually be deallocated by the existing independent
   guard. Both the canary and pilot use Trusted Launch, Canonical Ubuntu 24.04
   `server:24.04.202610250`, and the existing `afht-20261118-vnet/tiny`
   subnet, without a public IP or a new inbound rule. Verify the canary's
   retained `Standard_LRS` incremental snapshot, source
   disk ID, network access disabled and `Succeeded` state before the guard
   deletes the disposable group. Independently confirm the final group 404
   and surviving evidence. Empty-group cleanup alone is not this proof.
   The live canary passed on 2026-11-19: Automation requested deallocation,
   verified it and the private snapshot, and deleted only the leased group.
   An independent read confirmed the group 404 at 07:35 UTC.
2. **Real credential renewal.** Use a dedicated proposed user-assigned
   identity `afhs-20261118-p1-csv` in the retained group, not a new password
   or permissions on the existing runner identity. This new identity and
   any temporary runner attachment need explicit scope approval. Prime it
   for the PostgreSQL audience from the retained runner during a bounded
   start, record only the observed expiry, and deallocate while waiting.
   [Azure documents a 24-hour managed identity token cache][mi-token-cache];
   a new VM or repeated SDK request does not prove rotation. Near the
   observed expiry, prove the same client ID gets a distinct later-expiring
   token and creates a fresh `verify-full` PostgreSQL session through the
   production `BeforeConnect` hook. Use the same identity for the pilot.
   If a fresh token already outlives the lease, stop rather than substituting
   a cached token or extending the live lease. Never copy a token into
   evidence, logs, a command line or a managed-disk snapshot.
   The approved identity was primed without assigning Azure resource roles.
   The retained runner is deallocated again, the temporary assignment was
   removed, and its original shutdown schedule was restored. The first
   observed credential expires at `2026-11-20T07:31:12Z`; renewal and
   reconnect have not yet been verified.
3. **One full lane.** Use an isolated `Standard_D8ds_v5` worker
   `afhs-20261118-p1-csv` with the same OS disk shape as the canary and one
   standalone 8-vCore PG17 writer `afhs-20261118-pg17` in the disposable
   group, with the existing approved sole NAT ingress and a fresh run-scoped
   database. The regional VM quota read 8/101 used; HorizonDB does not expose
   a numeric quota through `az quota`. Confirm only the intended allocation,
   never four speculative writers. Verify authoritative ReadWrite hostname,
   effective PG17/AGE 1.8, the exact approved identity, working guard settings,
   fresh cost and independent telemetry/stop controls before loading. Verify
   `sslmode=verify-full` on the client connection to that hostname; backend
   `pg_stat_ssl` does not report the client-facing TLS session. Run
   under an eight-hour maximum lease; require at least 5h45m remaining at
   pilot admission. Seal private evidence with SHA-256 readback, then confirm
   exact scoped retirement. Do not treat retained resources as disposable.

The opt-in source-only check is `TestHorizonDBP1CSVSourcePreflight` with
absolute `AGEFREIGHTER_HORIZON_P1_FIXTURE_DIR` and a new absolute
`AGEFREIGHTER_HORIZON_P1_PREFLIGHT_OUTPUT`. It verifies portable CSV hashes
and replays the full base through AGEFreighter's CSV connector against the
independent fixture oracle; its source role cannot pass a target comparison.
The actual source-only replay matched all 5,600,000 records and 64 ranges at
root `bf6bb2aa48ffb240333f0a9e3e12aa62086e4f99c9f083b5432f42be9e08bf70`.

Stage the isolated worker under the pilot lease before loading its writer.
Build a single Linux test binary from
the clean, pinned candidate. Using that binary, regenerate the raw fixtures
on the worker's durable disk with no live admission or database credentials:

```bash
AGEFREIGHTER_HORIZON_P1_PREPARE_COMMIT="$CANDIDATE_COMMIT" \
AGEFREIGHTER_HORIZON_P1_PREPARE_DIR="$NEW_ABSOLUTE_FIXTURE_DIR" \
  ./horizon-p1.test -test.run '^TestHorizonDBP1PrepareWorkerFixture$' \
  -test.v -test.timeout=35m
```

It refuses an existing directory and requires room for fixture and CSV
staging below the 80% disk stop. Expect 1,600,000 vertices and 4,000,000
edges in the base, and 16,000 vertices and 40,000 edges in each delta.
The source-only receipt `worker-fixture.json` is written only after the
raw file hashes and all three independent canonical roots match. Record
the receipt SHA-256 as `fixturePreparationSha256` in the later admission
JSON; it must identify the same candidate and executable and predate the
current lease's writer readiness. The pilot checks the receipt and
revalidates the inputs before exporting CSV. Partial fixture output has no
receipt and is not admissible. Do not allocate a writer on a failed or
incomplete preparation.

The opt-in `TestHorizonDBP1ManagedIdentityRenewalIntegration` in `internal/app`
uses `AGEFREIGHTER_REQUIRE_HORIZON_P1_REFRESH=1` and
`AGEFREIGHTER_HORIZON_P1_REFRESH_{HOST,USER,CLIENT_ID,DEADLINE_UTC,INITIAL_EXPIRY_UTC}`.
The read-only probe uses the PG17-only renewal template and the retained
runner, not the isolated migration worker. The writer start window is 65 to
45 minutes before the observed expiry; the guard lease ends 20 minutes after
it. Leave the default PG17 parameter group in place and run read-only SQL
against `postgres`. If the first observed expiry is not reproduced or there
is insufficient time for a verified reconnect, stop and retire the
disposable scope rather than extending it. A passing private receipt binds
the initial read, observed expiries, replacement observation, and new
read-only connection to one timeline. Both sessions must verify client-side
TLS, and the new connection and backend must complete the read after the
original expiry and before the replacement expires and the probe deadline.
By default this proves only read-only reconnection. For a separately
authorized write probe on the same disposable writer and lease,
`run-horizondb-p1-renewal.sh --temporary-write` additionally commits and
reads back one row in a session-local PostgreSQL temporary table on the
new authenticated backend. The probe verifies the write before the
replacement expires and the lease cutoff. It does not create persistent
tables or qualify AGE support, CSV migration, or continued progress of an
existing job. Its private receipt is `credential-renewal-temporary-write.json`;
it never replaces the read-only receipt.
The `TestHorizonDBP1CSVPG17Integration` Linux test binary requires
`AGEFREIGHTER_REQUIRE_HORIZON_P1_CSV_PG17=1` and
`AGEFREIGHTER_HORIZON_P1_RECEIPT` pointing to the externally verified admission
JSON (see `p1Admission`). Check the receipt against authoritative ARM, the
independent scheduled guard job, the same-identity renewal log, and the actual
retained snapshot; the receipt is not a substitute for those checks. Run the
whole test, without mode subfilters, with `-test.timeout=8h`. The five cases
use 75-minute full-case and 30-minute incremental bounds, without relaxing
the production 300-second SQL operation bound. They capture committed progress,
worker peak RSS and exact SIGKILL/same-ID recovery, and require independent
SQL canonical parity on every case.
For an initial bounded pilot that cannot cross token expiry, use
`tokenValidThroughLease: true` and leave `renewalEvidenceSha256` empty.
The loader verifies that the actual managed-identity token obtained on its
worker is valid through the admitted end plus five minutes. This permits
the migration but is not evidence that credential renewal works.

After the PG17 pilot, run the same five CSV cases in a separate PG18-only
lease using `TestHorizonDBP1CSVPG18Integration` and
`AGEFREIGHTER_REQUIRE_HORIZON_P1_CSV_PG18=1`, never both major-specific gates.
The receipt, live SQL version and independently scoped metrics must all
identify the same PG18 writer. The writer template takes `postgresMajor=18`;
the read-only PG17 renewal probe still uses the default `17`.

The first live CSV → PG17 lane passed all five cases on 2026-11-19 (PG17,
AGE 1.8.0). Create, replace and resume each verified 5,600,000 target records;
append and upsert each verified 5,656,000. The resume case committed 1,400,000
records before real SIGKILL and resumed the same job and generation to the
same canonical root as the clean load. Mode elapsed times including independent
verification were 329.2s, 330.8s, 270.1s, 275.2s and 334.6s, respectively.
The private evidence archive passed SHA-256 readback
(`e8f0401eeabe36cf17b3940be9cb64d0ee44e49a167a1b1289fae25b08ffac51`).
The separate PG18 lane also passed all five on 2026-11-19 (PG18, AGE 1.8.0).
Its same-ID resume began at 1,400,000 durable records after SIGKILL and reached
the PG17 canonical root; the other four modes also matched their PG17 roots.
Mode elapsed times including independent verification were 344.2s, 346.0s,
286.1s, 288.3s and 346.2s. Its private archive passed SHA-256 readback
(`aa884de689c7e0bc0b8d96a31627eb0b133b636de8203e42c918a2a695206ab1`).
Together the CSV lanes account for 10/60 P1 cases at `6a6f8b3` (PG17) and
`f7cc3da` (PG18), not credential renewal or throughput on any other route.

For the PostgreSQL 17.6 source to PG17 writer lane, run
`TestHorizonDBP1PostgresPG17Integration` with
`AGEFREIGHTER_REQUIRE_HORIZON_P1_POSTGRES_PG17=1` as the sole route gate,
and set `source: postgresql` in the same admission receipt. Bootstrap the
pinned source container on the isolated Linux worker, bound to loopback
only. Seed three run-scoped schemas by typed COPY of the verified exports.
The loader uses a separate SELECT-only login and ordered COPY queries;
retain source COPY counts and ordered binary digests before and after the
five cases along with the independent target range and root comparisons.
For the separate PG18 writer lease, use `TestHorizonDBP1PostgresPG18Integration`
and `AGEFREIGHTER_REQUIRE_HORIZON_P1_POSTGRES_PG18=1` instead, with the same
source profile and the `postgresMajor=18` writer template parameter.
The first PostgreSQL-source PG18 attempt stopped before `create` when the
worker could not complete an Azure Monitor metrics request. It qualified no
cases; the retry requires a fresh worker, writer, and run ID.

PostgreSQL 17.6 → HorizonDB PG17/AGE 1.8.0 passed all five P1 cases at
`c4395f7` on 2026-11-20, bringing the P1 total to 15/60. The source's
ordered binary COPY digests and row counts were unchanged. All five target
roots matched the independent fixture roots, including the same-ID resume
from 1,400,000 durable records after real SIGKILL. Case elapsed times,
including target verification, were 367.1s, 369.3s, 254.4s, 268.9s and
374.1s, respectively. The private Blob upload returned HTTP 403, so the
archive was sealed and SHA-256 verified on the worker disk
(`32b3808c160b051b8f154af7af5f3b183f9929927ab1eeaf36c244349846b11b`)
before the independent guard preserved the disk as a private incremental
snapshot. The two temporary Blob grants were removed.

The fresh PostgreSQL 17.6 → HorizonDB PG18/AGE 1.8.0 run at `08a153c`
passed all five cases on 2026-11-20, bringing P1 to 20/60. The source
digests were unchanged and the target roots matched PG17. After SIGKILL
at 1,400,000 durable records, the same job and generation resumed to
5,600,000 records. Case elapsed times including independent verification
were 357.3s, 356.2s, 244.3s, 260.1s, and 359.5s, respectively. The archive
passed SHA-256 readback on the worker
(`bfd72abbce0d562f9207f18b7bf08ce68d4e50537fa3e89b99f4e30b81bdaf66`).
The guard preserved the private incremental snapshot and verified the
disposable group was absent. Timed credential renewal remains unverified.

The first Neo4j 4.4.48 → PG17 run stopped before committing any rows:
the loader worker looked for `manifest.json` instead of the portable
exporter's `portable-manifest.json`. Its partial evidence was preserved and
the disposable scope retired before the corrected run.

The corrected Neo4j 4.4.48 → PG17/AGE 1.8.0 run
`r20261120p1neo44pg17b` at `704148a` passed all five P1 modes. It used the
pinned Community image on the isolated worker, loopback-only Bolt, and
separate base, append, and upsert labels/types. After seeding, the source
database rejected a write, and both initial and continued keyset queries
used indexed range seeks without sorting with a 20,000-row page limit.
Ordered source property and physical endpoint digests were unchanged.
Independent target results matched the existing fixture roots for
5,600,000 full and 5,656,000 final incremental records. The resume case
used an actual SIGKILL at 1,400,000 durable rows, then continued with the
same job and generation. Case times including independent verification
were 349.4s, 348.4s, 255.0s, 258.1s, and 537.9s in mode order. The
disk-only archive passed SHA-256 readback
(`5e030cd86c900980b9254e6a20179534da78a99d7dfde5241b3f429957911d94`)
without Blob grants. The independent guard retained private incremental
snapshot `afhs-20261118-94a286d86827ee76` and verified the disposable group
was absent at `2026-11-20T09:20:21Z`; the temporary metrics role was
removed.

The first Neo4j 4.4.48 → PG18 attempt stopped before any migration case:
Docker's 30-second stop grace expired while Neo4j was shutting down after
seeding (exit 137, not OOM). The guard preserved the partial evidence
and verified scope retirement. The retry allowed up to 180 seconds for a
clean source shutdown, still requiring exit 0 before restarting read-only.
The corrected `r20261120p1neo44pg18b` run at `b4e87d2` passed all five
modes on PG18/AGE 1.8.0. It verified unchanged source digests and the same
target counts and canonical roots as PG17. An actual SIGKILL at 1,400,000
durable rows resumed to 5,600,000 on the same job and graph generation.
Case times including independent verification were 346.3s, 347.8s, 249.2s,
249.4s, and 355.2s in mode order. The disk-only archive passed SHA-256
readback (`33bcd5dc96b3a904cbcd165b091071c652b7ddb423ddbc0dcbce6ce52dd8b8a9`)
without Blob grants. The independent guard retained private incremental
snapshot `afhs-20261118-1ba6fefe9d39b446` and verified the disposable group
was absent at `2026-11-20T15:33:14Z`; the temporary metrics role was
removed. P1 is at **30/60**; timed credential renewal is still unverified.

The first Neo4j 5.26.30 → PG17 run seeded the fixture but failed its initial
source check before any migration case. Reproducing the full projections on
5.26.30 showed property caching above the limit, and a plain index hint
allowed a filtered relationship index scan for non-null checkpoints. The
5.26 lane now explicitly requires `USING INDEX SEEK`. The plan check admits
property caching but still rejects filters, scans, sorts, and unbounded seeks.

The Neo4j 5.26.30 P1 lanes use the pinned image on loopback port 7690 and
the 5.x `server.databases.read_only` setting. Both target majors require
the same rejected-write probe, ordered node and directed relationship index
plans for initial and resumed pages, and before/after source digests as 4.4.
Each lane needs its own fresh writer and lease-covering token.

The corrected Neo4j 5.26.30 runs at `1cfc57c` passed all five modes
against both PG17 and PG18/AGE 1.8.0, bringing P1 to **40/60**. Both
verified unchanged source digests and all target counts and canonical roots.
Each recovery resumed the same job and graph generation after an actual
SIGKILL at 1,400,000 durable rows.

| Target | Run | Case seconds (create, replace, append, upsert, resume) | Private snapshot |
| --- | --- | --- | --- |
| PG17 | `r20261121p1neo526pg17b` | 401.6, 330.9, 252.4, 245.6, 326.2 | `afhs-20261118-4316fb5e9e7829de` |
| PG18 | `r20261121p1neo526pg18` | 344.5, 345.0, 282.8, 285.4, 347.5 | `afhs-20261118-c9952095604578ad` |

The disk archives passed SHA-256 readback (`3614d3f5317ee08bce9d3710de53dd8775277ac34fc36573de394b0a230dc196`
and `fa61103d2e53c5ca75fd0f9da9c422b27add5770a03608e4f663850ee898d5a1`).
Both disposable scopes were verified absent. The PG18 metrics-role point
read briefly returned the deleted definition, so the next lease waited
for stable absence. Neither run establishes timed credential renewal.

For the P1 Cosmos routes, create one leased NoSQL account with 60,000
shared manual RU/s, private networking, and local authentication disabled.
Seed only the new base, append, and upsert containers before creating the
writer. Replace the worker's temporary data contributor with a reader and
prove that a write is denied. Check each label's item identity and ETag
digest before and after the cases, and require source RU/throttle telemetry
from both the seeder and the live reads. Five consecutive throttled
minutes stop the lane. The Gremlin document layout uses the independent
partition-aware oracle; NoSQL uses the ordinary-source oracle. Keep the
evidence in the private worker snapshot and retire the leased source
account along with the writer and worker.

The first Cosmos NoSQL → PG17 source seed stopped before migration after
all six physical partitions reached 100% normalized RU consumption and
429 responses persisted for five consecutive minutes. The retry starts
with empty containers and caps item write attempts, including SDK retries,
at 1,800/s, without increasing provisioned throughput or changing the
fixtures, RU budgets, or five-minute stop rule.

The paced NoSQL → PG17 retry `r20261121p1cosmospg17b` at `85fbc9f`
seeded all 5,712,000 documents without observed 429s (59,714,991.44 RU
for the base; under 598,000 RU for each delta). It passed all five modes
on PG17/AGE 1.8.0 with unchanged source identity/ETag digests and exact
destination counts and canonical roots. An actual SIGKILL at 1,400,842
durable rows resumed the same job and graph generation. Case times in
mode order were 3,014.4s, 3,183.3s, 471.5s, 560.7s, and 3,115.2s.
The private archive passed SHA-256 readback
(`51ec129d96748dd24953c9411c98392f516e7939c36f2bfa086b8e14f08b805f`).
The independent guard retained snapshot `afhs-20261118-0e99b21ec27bed52`;
the exact group and both temporary metrics roles were verified absent
by `2026-11-21T11:31:00Z`. P1 is at **45/60**.

The NoSQL → PG18 run `r20261121p1cosmospg18` also seeded all 5,712,000
documents without observed 429s. Subscription governance automation
deallocated the worker at `2026-11-21T15:45Z`, before its `19:31Z` lease
deadline. Four cases had completed independent target verification;
the last observation recorded 3,190,087 durable rows on the resumed load.
The run did not prove a complete recovery or final source invariance and
counts as no P1 passes. Without restarting the worker, the independent
guard retained the partial disk as private snapshot
`afhs-20261118-36efd78762c3ff50` and retired the group and both temporary
metrics roles by `2026-11-21T16:32:45Z`. Neither Gremlin lane started.
The operator confirmed the stop is automatic cost control and permits
normal starts. The retry uses a distinct run and fresh lease without
changing shutdown settings or relaxing the guard. Use the interrupted
worker's verified credential expiry only as retry preflight evidence;
the new worker must obtain its own token covering the fresh lease.

The fresh NoSQL → PG18 retry `r20261121p1cosmospg18b` at `85fbc9f`
seeded all 5,712,000 documents without observed 429s and passed all five
modes on PG18/AGE 1.8.0. It verified unchanged source identity/ETag
digests and the same destination counts and canonical roots as PG17.
An actual SIGKILL at 1,400,659 durable rows resumed the same job and
graph generation. Case times in mode order were 2,560.3s, 2,544.6s,
308.3s, 314.1s, and 2,673.2s. The private archive passed SHA-256
readback (`d4eb1989a74dcfe2f03a1609672491f45dce128cfd45b129d586d95a941630cb`).
The independent guard retained private snapshot `afhs-20261118-505a41db9cc070f6`;
the exact group and both temporary metrics roles were verified absent
by `2026-11-22T06:05:04Z`. P1 is at **50/60**. The fresh worker token
covered the lease; timed credential renewal is still unverified.

The first Gremlin → PG17 lane reached target `create` verification, but
P1 dispatched the ordinary comparator for two partition-aware manifests.
The comparator rejected the canonical version before comparing leaves or
roots. No case is counted. P1 now selects the existing Gremlin target
comparator, as P0 does, without changing the expected partition-aware
roots, identity checks, or count requirements.

The corrected Gremlin → PG17 retry `r20261121p1gremlinpg17b` at `5441278`
passed all five modes on PG17/AGE 1.8.0, including exact partition-aware
target roots and unchanged source identity/ETag digests. An actual SIGKILL
at 1,400,401 durable rows resumed the same job and graph generation. Case
times in mode order were 3,446.5s, 3,565.2s, 512.8s, 628.2s, and 3,561.9s.
Seeding used 76,315,350.35 RU for the base and under 764,000 RU for each
delta, with no observed 429s. The guard retained private snapshot
`afhs-20261118-38fdc2f8b3014a15`, and the disposable group and both
metrics roles were verified absent by `2026-11-22T15:33:48Z`. P1 is
at **55/60**.

The first Gremlin → PG18 worker was deallocated by cost automation before
seeding. A normal start under the unchanged lease and shutdown policy
allowed the seed to finish without observed 429s. During `create`, a
HorizonDB metrics HTTP transport error stopped the run; the final progress
sample reported 2,106,787 durable rows. The previous harness did not
preserve the underlying transport cause, and no case counted. The guard
retained private snapshot `afhs-20261118-f4965d14efd804b2` and verified
the group and both metrics roles absent by `2026-11-22T18:30:03Z`. Allow
one bounded retry for recognized transient connection failures or timeouts;
authorization, invalid or stale metrics, and persistent errors still stop
the run. The retry must return fresh metrics from the same writer.

The fresh Gremlin → PG18 retry `r20261121p1gremlinpg18b` at `60eb40d`
passed all five modes on PG18/AGE 1.8.0. The source identity/ETag digests
were unchanged and all target roots matched the corrected PG17 route.
The actual SIGKILL preserved 1,400,259 durable rows; the same job and graph
generation resumed to 5,600,000. Case times in mode order were 3,581.7s,
3,492.1s, 352.0s, 352.2s, and 3,642.8s. The seed contained 5,712,000
documents, used 76,315,350.35 RU for the base and under 764,000 RU per
delta, and recorded no 429s. The five loader cases together recorded
590,451.80 RU and zero 429s. The worker's fresh credential covered
the lease; timed renewal was not demonstrated.

The archive passed private SHA-256 readback
(`35657909fda7ee44e1b4f99a4dbae2617ed40a9daf678db0f8a0cc2588919a2e`).
The guard retained snapshot `afhs-20261118-9e62278b76b85908` with public
access disabled and `DenyAll` network access. Both temporary metrics
roles and the disposable group were verified absent by
`2026-11-23T00:14:05Z`. This brought P1 to **60/60**.

For the CSV pilot, bind `writerReadyAtUtc` in the admission receipt to the
fresh ARM-verified writer. Before starting any case, require live CPU and
storage samples from that allocation. The worker's separate system identity
needs `Microsoft.Insights/metrics/read` scoped to the one leased writer
cluster; do not grant Azure Monitor rights to the PostgreSQL identity.
Poll every 30 seconds; [HorizonDB platform metrics][horizon-metrics] use
one-minute buckets, not 30-second granularity. Capture writer CPU, page and
WAL I/O rates, commit and WAL-flush latency (microseconds), and storage.
Allow null I/O buckets during idle, but require observed I/O and latency
data during the pilot for a pass. A metrics timeout or recognized transient
connection failure may be retried once within the 30-second collection
interval (two attempts of at most 14 seconds each). Missing or
older-than-five-minute CPU or storage data, a
failed collection, active swap, kernel OOM, loss of a fixture/evidence
directory, or storage at 80% cancels the run. The writer
storage threshold is 80% of a 128-GiB **pilot allowance**, not a claim about
HorizonDB's autoscaling capacity. The loader records cumulative guest CPU
and Linux block-device counters, and checkpoint-derived rows/bytes per second
at 15-second intervals; the 15-minute checkpoint stop and independent
Automation deadline/cost guard still apply. The actual Azure metric series
and scoped read permission must be verified before running the pilot.
Read the live cluster metric definitions during the read-only renewal lease
if available without delaying the renewal. Those operator reads do not
prove that the separate pilot VM identity can read telemetry.

At the published Japan East rates, writer plus loader compute is
`$2.235248/hour`, or `$17.88` for eight hours before retirement. Allow about
`$30` for compute, disks, modeled data/backup, and 90 minutes of cleanup
including the canary and bounded retained-runner wakeups. Two retained
128-GiB disk snapshots (canary and pilot), conservatively billed at full
size, cost about `$42` for a month at `$0.152/GB-month`; actual incremental
snapshots can be smaller. Round the first-lane planning allowance up to
`$100`, including headroom, without reducing the independent monthly
cost guard or taking unpriced resource retention as approved. This is not
a quote, actual spend, or an estimate for the remaining eleven P1 routes.

[mi-token-cache]: https://learn.microsoft.com/entra/identity/managed-identities-azure-resources/overview-for-developers#guidelines-if-youre-handling-tokens-directly
[horizon-metrics]: https://learn.microsoft.com/azure/azure-monitor/reference/supported-metrics/microsoft-horizondb-clusters-metrics

## Faults, verification and evidence

Retain the existing checkpoint-relative schedule: process termination near 25%,
source connectivity interruption near 40%, target connectivity interruption near
60%, and loader reboot near 75%. P2 rehearses each independently; P3 combines
them only after the applicable P2 cases pass. Use the same job ID, immutable
source, target generation and configuration fingerprint on resume.

Restart only a lane-owned Neo4j/PostgreSQL source. Cosmos source interruption
means a lane-local connectivity fault, not deletion or restart of the shared
service. CSV has no database restart: record that fault as not applicable and
test applicable process/read/target/reboot interruptions instead.

Require exact total/per-label/type counts; zero rejects, duplicates, failed
committed batches and missing endpoints; monotonic checkpoints; and matching
clean/resumed canonical range digests and roots. Keep P0's documented bounded
integrity exception distinct from P1-P3 full digest requirements.

Capture build/version/hash, actual PG/AGE versions, source image digests, seed,
manifest, route/phase/run IDs, scoped resource IDs, all mode reports, fault
timeline, source before/after invariance, RSS/CPU/IO/latency/throughput and Cosmos
RU/throttle telemetry. A skipped case, counts-only result or unavailable digest
is not a pass. Raw evidence stays outside Git; commit redacted summaries only.
Retain the existing 2-GiB loader RSS bound before P3 and 4-GiB P3 bound, 24-hour
provisional clean-P3 objective, throughput/latency stability criteria and
15-30-second metric sampling. P2 must freeze the actual P3 objective.

## Public price inputs

USD, Japan East, pay-as-you-go, retrieved 2026-11-18 from the
[Azure Retail Prices API][retail]. No free tier, reservation, Spot or private
contract discount is assumed. These are unit prices, not account quotes.

| Meter | Unit price |
|---|---:|
| HorizonDB compute, one vCore | $0.206406/hour |
| HorizonDB data storage | $0.301724/GB-month |
| HorizonDB chargeable backup storage | $0.12/GB-month |
| Linux `Standard_D8ds_v5` VM | $0.584/hour |
| Linux `Standard_E8bds_v5` VM | $0.812/hour |
| Linux `Standard_E16bds_v5` VM | $1.624/hour |
| Premium SSD v2 capacity | $0.000132/GiB-hour |
| Premium SSD v2 IOPS above 3,000 | $0.000008/IOPS-hour |
| Premium SSD v2 throughput above 125 MB/s | $0.000066/MBps-hour |
| P15 LRS managed OS disk | $43.720714/month |
| Cosmos single-write-region manual throughput | $0.009/100 RU/s-hour |
| Cosmos data storage | $0.2825/GB-month |

HorizonDB retail products are under service **Azure Database for PostgreSQL**,
not service name "Azure HorizonDB". Select the HorizonDB product/meter, not a
Flexible Server compute price. Exclude zero-price free-tier meters. VM
`Standard_D8ds_v5` also appears as a Flexible Server SKU: select the **Virtual
Machines** service for the loader.

Example reproducible public API filters:

```text
contains(productName, 'Horizon') and armRegionName eq 'japaneast'
serviceName eq 'Virtual Machines' and armSkuName eq 'Standard_D8ds_v5'
  and armRegionName eq 'japaneast' and priceType eq 'Consumption'
serviceName eq 'Azure Cosmos DB' and productName eq 'Azure Cosmos DB'
  and meterName eq '100 RU/s' and skuName eq 'RUs'
  and armRegionName eq 'japaneast'
```

Also exclude Windows, Spot, low-priority and reservation VM prices. Respect API
pagination. Monthly examples use 730 hours. Preserve meter units: the retail
API reports GB-month for service storage and GiB-hour for SSD v2; convert
measured GiB to GB before applying a GB meter and confirm effective billing.

## Cost model and sensitivity

Four targets and four loaders cost
`4 * (8 * 0.206406 + 0.584) = $8.940992/hour`, before sources and storage.
Group A adds $4.872/hour for four source VMs; group B adds $3.248/hour for the
two PostgreSQL source VMs. The 1-TiB/10k-IOPS/750-MBps source disk costs
`1024*.000132 + 7000*.000008 + 625*.000066 = $0.232418/hour`.

| Conditional concurrency option | Target/loader compute only | Trade-off | Capacity status |
|---|---:|---|---|
| 2 isolated lanes | $4.470496/hour | Lower peak quota; longer queue and retention, not half the total cost | Unverified; blocked |
| 4 isolated lanes, model below | $8.940992/hour | Balance source/version parallelism with bounded peak capacity | Unverified; blocked |
| 12 isolated lanes | $26.822976/hour | Higher quota/idle exposure and shared-RU contention; no phase barriers removed | Unverified; blocked |

The complete mode/recovery scenario count, not just twelve clean copies,
drives the volume estimate. With `N0=458000`, `N1=5600000`, `N2=56000000`,
`N3=560000000` total base records:

```text
source records read per route =
  3.02*N0 + 3.02*N1 + 6.02*N2 + 2*N3 = 1,475,415,160
Cosmos source records across four Cosmos routes = 5,901,660,640
two immutable Cosmos layouts plus deltas seeded across phases =
  2*1.02*(N0+N1+N2+N3) = 1,268,998,320 documents
```

The small fraction after an interrupted uncommitted checkpoint, discovery,
profiles, query/index costs and retries must be included in the measured
effective RU/record, not ignored. The following **unmeasured assumptions**
are inputs to replace at P0/P1:

- 10 RU per seeded document including indexes; 3 RU per source record read in
  the central case, 5 RU in the higher-cost case, including additional reads.
- 200,000 provisioned RU/s at 70% effective utilization; $18/hour while active.
  Partition skew, sequential iterator limits or throttling can reduce that
  utilization and invalidate both the time and cost forecast.
- Non-Cosmos P3: 22 hours per four-route group including preparation, both
  loads and verification. Scale that group cost by
  `1,475,415,160 / 1,120,000,000` for P0-P2 extra scenarios. This is a forecast
  from earlier Neo4j/Flexible Server timings, not a HorizonDB or PG-source
  performance result.
- Cosmos targets are created after bulk seed completion. Keep all four active
  for `source-read RU / (200000*.70*3600) + 8` hours; those eight hours are
  provisional setup/digest allowance, to be replaced by measurements.

The two P0 CSV samples now measured approximately 2,190-2,360 committed
records/second during loading. Simple linear scaling would put a single
560-million-record CSV load at approximately 66-71 hours, before verification,
versus the provisional 24-hour clean-P3 objective. This is a warning, **not a
measured P3 runtime or a forecast for the other sources**. The earlier
22-hour non-Cosmos group assumption and the totals below remain unvalidated;
do not use the central estimate as admission evidence. Complete the missing
P0 routes and calibrate/tune actual routes at P1/P2 before freezing a revised
remaining-work and monthly-budget forecast.
The later five-scenario CSV sequence above measured much faster fresh-target
creates but 194-210-second replace/recovery cases at the same size. This
mode/history variance is further reason not to extrapolate either sample as a
P3 runtime, a target-sizing guarantee or a complete-campaign budget.

| Complete P0-P3 cost component | 3 RU/read central case | 5 RU/read higher-cost case |
|---|---:|---:|
| Eight non-Cosmos routes, target/loader/source VM compute | $753.57 | $753.57 |
| Cosmos seed and read throughput, including all phases | $1,085.53 | $1,507.08 |
| Four Cosmos routes, target and loader compute | $385.62 | $595.01 |
| Storage, backup, disks, private networking, fixture generation/artifacts/logging allowance | $500.00 | $500.00 |
| Subtotal | $2,724.72 | $3,355.66 |
| 25% uncertainty reserve | $681.18 | $838.92 |
| Planning total | **$3,405.90** | **$4,194.58** |

These are not hard upper bounds. The $500 allowance assumes prompt cleanup of
owned live resources after at most 24 hours of post-verification review, at most
four active source data disks, approximately 4 TiB peak HorizonDB data, 1 TiB
Cosmos data, and seven-day artifact retention in Blob rather than keeping live
databases for a month. Backups and additional billed network/logging usage may
exceed it; measure and reprice. If actual sizes or retention exceed these
assumptions, block promotion rather than consuming the reserve silently.

At the central assumptions Cosmos throughput is active for about 60.31 hours,
with its target group active about 43.13 hours. At 5 RU/read those increase to
83.73 and 66.55 hours. With two other groups at roughly 29 hours each including
smaller phases, plan approximately 5-7 active days for the complete queue, plus
approval delays. This is not a promised completion date.

## Monthly budget and stop envelope

The original model used **$3,750/month**, provisionally allocating $3,000 to
test consumption and $750 to monthly reserve. From December 2026 onward,
the approved qualification cap is **$5,250/month**, not free headroom.
Subtract posted and committed costs, including unrelated spend, and
retain the applicable posting-lag and cleanup reserves. Do not treat the
budget or alerts as automatic enforcement.

The central estimate fits only if these assumptions are validated. The higher
case exceeded the original $3,750 cap. If the refreshed projection exceeds
available headroom, split remaining waves across billing months or reduce
measured costs without dropping required cases. P0/P1 RU and storage
measurements inform this before P2/P3.
Reducing concurrency alone does not divide total billed work or Cosmos RU.

Four always-on target/loader lanes alone cost **$6,526.92 per 730-hour month**,
before any source or Cosmos charges. Bounded execution windows and authorized
cleanup are essential; do not leave four clusters running all month. Twelve
simultaneous lanes multiply peak capacity and contention without removing any
dependency or reducing required RU, so they are not the baseline scenario.

Use an external controller with a strict four-lane semaphore, per-route leases
and scoped identities. Account for observed spend, accrued resource-hours,
Cosmos provisioning, retained storage and remaining-work forecasts. Stop
admitting new work before the smaller of the approved phase envelope and
remaining monthly budget would be exceeded. If cost/monitoring is unavailable,
do not promote. Alerts at 50/75/90% complement, not replace, this controller.

Retain the existing immediate stops: any reject/missing endpoint/duplicate,
unexpected source mutation, OOM/swap, storage at 80%, or no committed checkpoint
for 15 minutes. Retain the existing five-minute sustained-throttling stop,
twice-forecast runtime/cost stop, durable-volume loss stop and reviewed-manifest
identity/version/SKU interlock as well. A deadline must actively stop lane-owned
compute; a tag or approval timestamp is not an automatic shutdown. Do not assume
HorizonDB supports Flexible Server's stop/start semantics.

The larger-run approval must explicitly include lifecycle actions and exact
owned resource IDs: retain manifests/reports/digests, review results, then
delete disposable clusters/accounts/disks and archive raw artifacts to the
approved retention store. Do not delete earlier P3 resources, shared source
accounts, or unrelated evidence. Without cleanup authorization, include all
continuing storage and compute in the forecast and do not start an otherwise
unfunded run.

## Tiny and release resumption

Use two isolated 2-vCore, single-writer HorizonDB clusters and a bounded
loader/source environment.
The compute-only six-hour scenario for both clusters plus one D8ds v5 worker
is approximately $8.46; allow roughly $15 including small storage/network
usage, subject to the actual resource quote and lifecycle. This is a cost
forecast for the approved tiny work, not permission to run P0.

Run all twelve actual tiny routes and the applicable smaller regression
fixtures. The strict live suite is
`go test -count=1 -v ./production-simulation -run '^TestHorizonDBTinyIntegration$'`
with `AGEFREIGHTER_REQUIRE_HORIZON_TINY=1`. It refuses missing settings, existing
fixture output, non-HorizonDB targets or a generated dataset outside 160/400.
It seeds isolated PostgreSQL/Neo4j/Cosmos fixtures, verifies all twelve exact
loads and retains full target canonical comparisons. Offline configuration
checks do not count as live results.
The first live attempt passed ten routes; the two explicit Cosmos queries
failed because the Go SDK cannot merge cross-partition `ORDER BY` responses.
Use supported unordered cross-partition queries and bounded, source-key-sorted
canonical verification, not a row-count-only substitute. A deliberate retry
may set `AGEFREIGHTER_HORIZON_TINY_REUSE_FIXTURE` to the earlier output directory:
its verified fixture hash must match, no sources are reseeded or deleted, and
the new output directory and target graph names remain unique.
The immutable-source retry passed all twelve complete canonical comparisons.
The smaller existing source assertions initially attempted superuser-only
`LOAD 'age'`; switching their setup to the existing hosted AGE session
initializer preserved all assertions and allowed all 24 top-level scenarios
(66 including subtests) to pass on both actual targets.

The HorizonDB API requires default parameters during pool creation. Deploy
the template once with its default `configureAGE=false`, then with
`configureAGE=true` and the observed runner `administratorObjectId`. Check SQL
preload settings and `pending_restart`. Restart only if required and supported;
the current resources applied the immediate association without a pending
restart despite the unavailable power-operation API. Do not redeploy the
first-pass settings over initialized pools.
Source bootstrap refuses non-tiny VM metadata and existing credentials.
The live suite also fences sources to the dedicated local PostgreSQL/Neo4j
ports and run-scoped Cosmos account naming. Pool resources must omit tags;
the live resource provider rejects them despite the published generic schema.
Poll the actual authentication operation to completion and verify its persisted
state is `Enabled`; an accepted response or a previous `Succeeded` resource
state is insufficient. A documented `PATCH` enabled Entra authentication on
the current resources when the initial `PUT` had not left it enabled.
If Private Link fails with the API mismatch above, explicitly select the
NAT-only fallback and verify the sole firewall rule matches the owned NAT IP.
Cosmos must remain private and the VM must retain deny-all inbound rules.
Install a guarded pool-stop deadline only after actual stop/start support has
been verified for the intended resource model. The current HTTP 501 means the
installed five-hour timer is not an effective HorizonDB cost control.
The VM has a separate UTC auto-shutdown schedule. Neither timeout nor a failed
stop attempt authorizes deleting resources or evidence.

SQL version observations and full outcomes were retained. The `v2.4.2` tag
was created only after all required tiny routes passed and the qualified
change was merged. The protected
[release workflow](https://github.com/rioriost/agefreighter/actions/runs/44221531718)
then passed signing, notarization, quality, live Cosmos, packaging and
provenance gates and published 2.4.2 on 2026-11-18. The protected Azure runner
was restored for its gate rather than bypassing it. P0-P3 execution was
subsequently approved, including the fixed-NAT and evidence-preserving
budget/deadline teardown scopes described above. Seven P0 routes have since
passed, with the partial failure and remaining coverage recorded above.
Broader scale execution still requires implementing and
verifying the remaining technical gates.

[extensions]: https://learn.microsoft.com/azure/horizondb/extensions/concepts-extensions-by-engine
[quickstart]: https://learn.microsoft.com/azure/horizondb/configure-maintain/quickstart-create-cluster
[retail]: https://learn.microsoft.com/rest/api/cost-management/retail-prices/azure-retail-prices
