# Azure infrastructure review contract

`main.bicep` describes the zonal, private test data plane. It does not install
Neo4j or agefreighter and does not run a migration. Secure parameters are
deliberately absent from the example parameter file.

The initial values are upper-bound candidates, not authorization to spend. In
particular, two 4 TiB source disks and an 8 TiB Flexible Server are expensive.
For P0 and P1, reviewers should supply smaller phase-appropriate sizes. P2
measurements determine the final P3 sizing.

Compile locally:

```sh
az bicep build --file production-simulation/infra/main.bicep --stdout >/dev/null
```

Create the dedicated, explicitly named resource group after review. Then prepare
a parameter file outside the repository and preview without deploying:

```sh
az deployment group what-if \
  --resource-group <reviewed-resource-group> \
  --name <unique-preview-name> \
  --template-file production-simulation/infra/main.bicep \
  --parameters @<outside-repository-parameters.json> \
  --parameters sshPublicKey="$(< /approved/path/id_ed25519.pub)" \
  --parameters postgresAdministratorPassword='<from-approved-secret-source>' \
  --parameters neo4jPassword='<from-approved-secret-source>'
```

The template enables the `AGE` allowlist entry, but Azure controls the hosted
extension build. Deployment success does not prove AGE 1.7. The SQL version
gate in the runbook remains mandatory before any migration.

Each source version uses a separate database on this one server. After the
server is deployed, `scripts/prepare-target-databases.sh` creates the two
phase-specific databases and installs AGE. Reusing one database for both paths
is prohibited because accumulated identity metadata materially biases the
second measurement.

No deployment wrapper is included before review. This intentionally prevents a
repository command from turning the candidate sizing into live resources by
accident. A reviewed deployment entry point can be added after the first
`what-if` output and budget are approved.

## Rebuilding HorizonDB qualification support

Set `deployTinyTargets=false` on `horizondb-tiny.bicep` to provision only the
runner, network, shutdown schedule, and private Cosmos source. This mode does
not create HorizonDB clusters, private endpoints, or firewall rules. A
replacement NAT allocation does not inherit approval of the previous IP for
HorizonDB ingress. Verify the new static address before requesting that rule.

Deploy `horizondb-scale-safety.bicep` with the new runner identity and a fresh
prefix. Use `protectEvidenceAccount=true` to add an ARM deletion lock to the
new evidence account. Do not reuse the name of a deleted evidence account when
its recovery may still be needed. Publish a fresh guard lease bound to the
actual new disk and verify cost access, private evidence read-back, and
exact-scope cleanup before provisioning paid targets.

For `horizondb-p0-csv-targets.bicep`, supply the approved NAT IPv4 without
the `/32` suffix. The rule uses the same address for both endpoints. Leave
`administratorObjectId` empty on initial provisioning; only enroll the new
runner identity after the writer is Ready and Entra authentication is
persisted as Enabled.

The P1 CSV credential renewal probe uses `horizondb-p1-pg17-writer.bicep`,
not the P0 two-writer template. Verify the independent lease and an exact
four-resource Create-only preview (cluster, writer, single approved NAT
firewall rule, Entra authentication). Enroll only the approved identity
against an empty administrator collection after `Ready`. This read-only
probe leaves the default PG17 parameter group in place and does not create
a database, initialize AGE, or load a graph. With separate live approval,
`run-horizondb-p1-renewal.sh --temporary-write` can also prove one
committed and read-back temporary row after expiry on the new verified
backend. It makes no persistent schema change and publishes separate
evidence. See the
[P1 lane plan](../docs/horizondb-parallel-plan.md#first-p1-lane-csv-to-postgresql-17).

## HorizonDB P2 CSV enrollment

`horizondb-p2-csv-wave.bicep` defaults to the two approved CSV group names.
For each explicit source selection, its `enroll` stage contains only those
groups and one guard role assignment per group, not a writer or VM. Preview
with `az deployment sub what-if`; require exactly those four creates and
verify the groups were absent. Keep the same distinct lease IDs in the staged
parameters and guard settings. Do not use an expanded template in place of
the frozen ARM artifact for an already admitted CSV operation.

Render the guard with `python3 scripts/horizondb-p2-render-guard.py
SETTINGS.json NEW_RUNBOOK.py` from `production-simulation`. Publish to the
separate runbook named in its receipt, never over the P1 runbook. Verify
published bytes, scheduled settings hash, exact scopes and a healthy cost
decision before separately previewing or deploying `workers`. Include
snapshot retention in the cost baseline before rendering. Do not deploy a
stage against an absent, unguarded, expired or mismatched lease.

`workers` creates the private loaders and staging storage; `writers` adds
only the targets and metrics roles after fixture preparation. The target
template defaults to no public ingress. Select `allowApprovedNatFallback=true`
only after verifying the existing NAT address and approval; SQL admission
still requires Entra, TLS `verify-full`, the right writer major and AGE 1.8.
HorizonDB accepts only the location-scoped default parameter group when
creating a pool. After it becomes Ready, apply that lane's AGE parameter group
to the existing pool and read back the association. If the clusters, custom
groups, and monitoring roles already exist but their pools do not, use
`writerPools` to reconcile only the reviewed pool, firewall and authentication
children without redeploying the clusters or roles.
This infrastructure does not run a migration or verify credential renewal.

For CSV fixture staging, the portable export of each append/upsert delta
requires `--base-manifest` pointing to its original base. The parity receipt
covers the delta rows alone; `rangedigest fixture` with the corresponding
overlay manifests computes the expected full graph after applying them.

Host encryption requires `Microsoft.Compute/EncryptionAtHost` to be
registered; do not register a subscription feature as a deployment side
effect. Checkov scans the compiled ARM, with `CKV_AZURE_50` (Azure Run
Command requires extension operations for bootstrapping without inbound access)
and `CKV_AZURE_93` (synthetic fixture and source data disks use explicit
platform-key encryption, not a new key vault) as deliberate exceptions on
the wave artifact.

## HorizonDB P2 Neo4j source verification

`TestHorizonDBP2Neo4jSource` verifies a separately admitted, already seeded
and frozen Neo4j 4.4.48 or 5.26.30 source. It does not provision infrastructure,
seed the source, or start a HorizonDB writer. The P0/P1 loopback source
entrypoints do not admit P2. For P2, authorize a dedicated Linux loader
and private source address for each route. Trust the lane CA on the loader;
Bolt uses `bolt+s` on TCP/7687, with the private IP in the certificate SAN.
The loader checks the admitted leaf fingerprint before authenticating.

Set `AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_ADMISSION` to the absolute path
of the private `0600` admission receipt, which binds the wave, route, lease,
start and deadline, source IP and certificate, guard, fixture receipt, and
worker executable. Put the dedicated credential in
`/run/agefreighter-p2-neo4j-client/password` with mode `0600`. The
`/var/lib/agefreighter-p2/neo4j-staging/source-fixture.json` receipt binds
`preparedAtUtc` and `portableManifestSha256` for base, append, and upsert.
Place the approved ordinary portable exports at
`/mnt/agefreighter-p2/csv-{base,append,upsert}` and the independent raw
manifests at `/mnt/agefreighter-p2/raw/{base,append,upsert}/manifest.json`.
Labels and relationship types are scoped as
`hs_p2_<source>_r<yyyymmdd>w<nn>pg<major>_<dataset>_<label-or-type>`.

To seed the source, use `TestHorizonDBP2Neo4jSeed` with that admission in
`AGEFREIGHTER_HORIZON_P2_NEO4J_SEED_ADMISSION`, on the exact `-source` VM
only. This entrypoint requires a fresh dedicated database, loads the
three datasets with bounded batches and run-specific indexes, verifies
input hashes and exact loaded counts, and durably publishes
`neo4j-seed/seed-completed.json`. Do not replay a failed seed. After terminal
seed success, shut down the source cleanly and restart it read-only before
verifying the source from the loader.

For other admitted profiles, run `TestHorizonDBP2Neo4jSource` with
`AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_PHASE=before` first. The `after`
and `recovery-after` phases require the independently observed
`AGEFREIGHTER_HORIZON_P2_NEO4J_BEFORE_SHA256` and the same original admission.
Read `neo4j-source-<phase>/receipt.json` only after terminal success.

The approved `20261202-w01` **Neo4j 4.4 clean pair only** has a separate
offline handoff. For an authorized live window, use
`review-horizondb-p2-neo4j44-staging.py STAGE` with the original state,
major, prepared, enrollment, and `--workers-verified-sha256` hashes.
Review, separately approve, dispatch, and verify each `loader-part-N`
listed in `prepared.json` (`loaderParts`, without `.b64`). These commands
deliver the sealed source overlay and guest scripts in bounded inline
parts; there is no binary upload, storage account, or SAS. The candidate
must seal `BASE_COMMIT`, `go-overlay/`, the seven `portable-overlay/` paths
listed in `horizondb-p2-neo4j44-assets.py`, and `probe-src/main.go`.
Before packing assets, preparation rejects a stale Go seed allowlist
or writer probe wave and requires the clean timing profile to derive
from the admitted wave. Rebuild and reseal both Go executables for the
exact scope; a prior wave's binaries are not admission for a successor.
Only these inline deliveries may report the same whole-second start and
end time. They still require the exact command, payload, lease window,
terminal exit zero, and digest marker.
When ARM omits fractional seconds from the end time, a guest evidence
timestamp may fall later in that same second, but never in the next
second, after observation, or at or after the operation cutoff. An ARM
end time with fractional seconds remains exact; receipts retain the
original ARM command timestamps.

Review `fixtures` with `--prerequisite loader-part-N SHA256` for every
independently verified part. It rebuilds and checks the sealed Linux
qualification binary, writer probe, and portable exporter, then prepares
the ordinary P2 fixture on loader LUN 0 and verifies the three oracle
hashes. Review `seed` with `--prerequisite fixtures SHA256` using the
verified fixture command receipt, not the underlying guest receipt.
The exact loader command `p2-neo4j44-stage-source` seeds over TLS on
loopback using `AGEFREIGHTER_HORIZON_P2_NEO4J_OFFLINE_SEED_ADMISSION`,
stops the source cleanly, seals the store and pinned offline runtime on LUN 1,
and unmounts it. The plaintext password stays in loader tmpfs; only Neo4j's
password verifier is stored with the database. The terminal disk marker
also pins the exact loader fixture receipt and the source fixture receipt
used for seeding.

Use `verify-horizondb-p2-neo4j44-source-handoff.py attached` with the
`seed-pg<major>-verified.json` hash. It rechecks the exact seed intent,
terminal guest exit zero, the sealed and unmounted marker, and the
original physical disk on loader LUN 1. A separately approved
`detach-horizondb-p2-neo4j44-source.py` uses that `attached` receipt
(`--attached-sha256`), the same prepared/enrollment hashes, and exact
lane. It sends one `POST .../attachDetachDataDisks?api-version=2025-11-01`
request for that source disk only, without `ForceDetach`, after refreshing
the terminal seed and paired guard readbacks. Its approval must include
the fields returned by `detach_binding` in the enrollment preparer,
`format: agefreighter-horizondb-p2-neo4j44-detach-approval-v1`,
`detachOriginalSourceDisk: true`, `stateDir`, `subscriptionId`, `waveId`,
and `approvedAtUtc`/`expiresAtUtc` (at most five minutes). Submit with
`--approval FILE --approval-sha256 SHA256 --submit`.

With the same approval, use `--observe-intent-sha256` and the hash of
`source-detach-pg<major>-intent.json`, even after a lost response. This
mode uses GETs only; no replay. It requires the original loader and
fixture disk on LUN 0, the original source disk `Unattached`, an isolated
empty source subnet, and a complete lane inventory without any proposed
source resources. The receipt pins the original detach intent.
`prepare-horizondb-p2-neo4j44-source.py` takes the `detached` receipt
hash and renders the source parameters using only that loader address
and sealed disk marker. It also writes a sibling `.review.json` that
pins the parameters, cloud-init, and independently inventoried `Ignore`
IDs for the source VM What-if. Use `source-pg<major>.parameters.json` as
the output filename in the enrollment state directory so the stage
validator can locate both files. Run the exact source Policy, Provider
validation and FullResourcePayloads What-if checks. With separate
approval, submit using `apply-horizondb-p2-neo4j44-source.py` with the
original state, major, preparation/enrollment/review hashes,
`--approval FILE --approval-sha256 SHA256` and
`--validation PATH/validation.json`. The approval uses
`format: agefreighter-horizondb-p2-neo4j44-source-apply-approval-v1`,
`applyOriginalSource: true`, the operator's `bound` fields, `stateDir`,
`validationSha256`, and a five-minute-or-shorter UTC validity window.
It rechecks unchanged Policy, available regional and VM-family quota,
the exact detached disk and inventory, and fresh paired `retain`.
Submit by 50 minutes before the clean cutoff and keep the original
`source-apply-pg<major>-intent.json`; never replay an ambiguous PUT.

The source template attaches that same disk at LUN 0. Its
credential-free cloud-init runs
`bootstrap-horizondb-p2-neo4j44.sh boot LEASE START_UTC
DEADLINE_UTC FILESYSTEM_UUID HANDOFF_SHA256`. It verifies the store seal,
installs the bundled runtime without network access, and serves the frozen
database over TLS on the admitted private IP. The server TLS key lives only
in source tmpfs. Replace `--validation` with `--observe-intent-sha256`
and the original intent hash to verify terminal deployment and frozen
boot by 35 minutes before the clean cutoff. The GET-only readback checks
the bound deployment, original disk attachment, exact private NSG,
fallback shutdown, running state and public certificate from the source
VM's diagnostics. Its `source-handoff-pg<major>-booted.json` is not a
source-parity result.

For the 4.4 clean pair, use `verify-horizondb-p2-neo4j44-source-before.py`
with the prepared, enrollment, and booted receipt hashes and exact major.
It rereads the original loader, source VM, physical disk and boot TLS
certificate, requires the source-before command to be absent, and saves
`source-before-pg<major>-review.json` with the exact command ID and body.
This only prepares a review; it cannot submit or authorize a command.
The loader uses the pinned guest and launcher helper installed under
`/usr/local/lib/agefreighter-p2-neo4j` plus the original LUN 0 fixture
mounted read-only. The Python TLS helper is root-owned `0600` as
installed and loaded by Python; the qualification executable is
root-owned `0700`. It matches the live private listener against the public boot TLS
certificate before any Bolt login and supplies that trust root only to
the qualification process. The final admission uses that certificate,
not the loopback seed certificate or the seed admission.

After an authorized execution, supply `--review-sha256` to the same verifier.
It requires terminal guest exit zero from the exact reviewed script and one
bounded marker with P2 counts, canonical roots, and the original source
admission and receipt hashes. The scan proves the exact Neo4j version,
write rejection, indexed keysets and full canonical parity: 56,000,000
rows / 561 ranges for base, 560,000 rows / 18 ranges for each standalone
delta. Keep the full receipt and manifests on the loader. Use the resulting
`sourceAdmissionSha256` and `sourceBeforeSha256` from
`source-before-pg<major>-verified.json` in clean admission, not a hash of the
compact ARM marker. Source-after uses the same original admission.

For the four clean HorizonDB cases, use the admitted loader after the
independent source-before readback. Keep the original source admission
at `/var/lib/agefreighter-p2/neo4j-source-admission.json` and stage the
separate `/var/lib/agefreighter-p2/neo4j-migration-admission.json` receipt
with `subscriptionId`,
`identityClientId`, `writerHost`, `writerReadyAtUtc`, `sourceAdmissionSha256`,
`sourceBeforeSha256`, and `targetOracleSha256` (base, append, and upsert),
plus `cleanProfile`, `writerPrivateIPv4`, `writerSqlSha256`, and `loaderVmId`
when running the 6-hour Neo4j 4.4 clean profile.
For `20261202-w01`, prepare the exact pair with
`prepare-horizondb-p2-neo4j44-enrollment.py` and require both empty groups,
their scoped roles, and a fresh scheduled paired `retain` from
`verify-horizondb-p2-neo4j44-enrollment.py` before starting billable
resources. No NAT fallback or AutoStop exception is admitted. After the
live enrollment is saved, use the same verifier with
`--worker-reviews ENROLLMENT_SHA256` before deploying any lane resources.
It rechecks both empty groups and the scheduled guard, requires both
source subnets to be absent, and writes separate hash-pinned subnet and
worker review inputs under `worker-reviews/`. Their `Ignore` allowlists
come from the independent ARM inventory, not from What-if output. This
does not run Provider validation or authorize a deployment.

For an approved window, use `validate-horizondb-p2-neo4j44-stage.py`
with `--stage enroll|workers|source|writers|writer-link`, adding `--major`
for `source` and `writer-link` only. First use `--inspect-policy` to save
the effective assignment bodies for review on the stage's exact scopes.
Then pass the reviewed `--policy-review` and `--policy-review-sha256`
with a new `--output`. For `workers`, pin `review-inputs.json` with
`--input-sha256`; for the other post-enrollment stages, pin the stage
review file. The validator rereads all effective assignments, runs
Provider validation and exact `FullResourcePayloads` What-if against
the same template and parameter bytes, and saves a receipt only if all
three pass before the cutoff. The receipt is not a deployment approval.

Before guard enrollment, run `check-horizondb-p2-neo4j44-enrollment.py`
with that exact enrollment `validation.json` and a separately reviewed
commitment file (`agefreighter-neo4j44-p2-cost-commitments-v1`) pinned by
SHA-256. The commitment file binds `preparedSha256`, `subscriptionId`,
`waveId`, `billingMonthUtc`, `reviewedAtUtc`, and `additionalCommitments`
with a `reference`, `basis`, and `amountUSD` for each entry. The preflight
requires actual posted USD rows, rechecks Japan East quota for 32 vCPUs
(16 Dds v5 and 16 Ebds v5), and verifies the absence of the target
groups, source subnets, deployment, runbook, schedules and links. It
stops on an existing intent or scope and produces no deployment
authorization, even on success.

For a newly approved, validated wave, use
`apply-horizondb-p2-neo4j44-enrollment.py` with `--state`,
`--prepared-sha256`, `--preflight`, `--validation`, `--commitments`,
`--approval`, and `--approval-sha256`. The separate operator approval
must use `format: agefreighter-neo4j44-p2-empty-enrollment-approval-v1`
and `applyEmptyEnrollment: true`. Pin `stateDir`, `subscriptionId`,
`waveId`, the exact `deploymentId` from preflight, and
`preparedSha256`, `preflightSha256`, `validationSha256`, and
`commitmentsSha256`. Use UTC `approvedAtUtc` and `expiresAtUtc` at most
ten minutes apart. Start more than ten minutes before the first
scheduled tick, with a preflight no older than five minutes. All writes
must occur before approval expiry and at least five minutes before the
first tick.

The operator rechecks cost, quota, effective Policy and target absence,
then durably records the intent and request IDs. It creates only the two
empty groups and their scoped roles, publishes the exact guard bytes,
and creates its four schedules and links. If a submission is ambiguous,
do not rerun apply. Use only `--state`, `--prepared-sha256`, and
`--observe-intent-sha256` with the hash of `enrollment-apply-intent.json`
to check the original configuration. A partial enrollment is not
configured, and a configured enrollment is not a scheduled `retain`.
Use `verify-horizondb-p2-neo4j44-enrollment.py` independently after the
first scheduled guard tick before any billable stage.

After independent enrollment verification, prepare and validate the
paired worker reviews. `apply-horizondb-p2-neo4j44-workers.py` requires
`--state`, `--prepared-sha256`, `--input-sha256` (the hash of
`worker-reviews/review-inputs.json`), `--validation`, `--approval`, and
`--approval-sha256`. In the separate approval file, use
`format: agefreighter-neo4j44-p2-private-workers-approval-v1` and
`applyPrivateWorkers: true`. Pin `stateDir`, `subscriptionId`, `waveId`,
`preparedSha256`, `enrollmentSha256`, `inputSha256`, and
`validationSha256`, and set `deployments` to the exact reviewed
`subnets` and `workers` ARM deployment IDs. Use UTC `approvedAtUtc` and
`expiresAtUtc` within ten minutes of each other and before the original
clean-launch cutoff. The operator checks both empty scopes and their
fresh scheduled `retain` before submitting the isolated source subnets.
It then confirms the subnets are empty and the retained network is
unchanged, rechecks Policy, scheduled `retain`, and quota, and only then
submits the two loaders. Submission is not worker readiness.

Do not rerun an attempted placement. For GET-only readback, supply
`--state`, `--prepared-sha256`, `--input-sha256`,
`--observe-subnets-intent-sha256`, and `--observe-workers-intent-sha256`.
The intent filenames are `subnets-apply-intent.json` and
`workers-apply-intent.json`. When both original deployments have succeeded,
the verifier checks the retained network, empty source subnets, running
private loaders, separate managed identities, original physical disks
and LUNs, and shutdown schedules. It then writes
`workers-live-verified.json`. A partial placement does not produce this
receipt and does not permit replay.

After the original paired worker deployment is independently verified, run
`verify-horizondb-p2-neo4j44-writer-link.py --prepare-writers` with the
original enrollment hash and `--workers-verified-sha256` and no `--major`.
It reads both lanes in parallel, rechecks the verified loader identities,
pins the current inventories,
requires a fresh paired scheduled `retain`, and refuses any pre-existing
writer or endpoint. Use `writers.review.json` with the pinned
`wave.arm.json` and `writers.parameters.json` for Provider validation
and exact What-if. Apply only with
`apply-horizondb-p2-neo4j44-writers.py --validation <validation.json>`,
the original `--state`, `--prepared-sha256`, `--enrollment-sha256`,
`--review-sha256`, and a separate `--approval` and `--approval-sha256`.
The approval format is `agefreighter-horizondb-p2-neo4j44-writers-apply-approval-v1`
with `applyPrivateWriters: true`, exact state directory, subscription,
wave, prepared/enrollment/review/validation and worker receipt hashes,
deployment ID, body hash, and UTC approval/expiry at most five minutes
apart. The operator rereads effective Policy, the two inventories and
the fresh scheduled paired `retain` before saving `writers-apply-intent.json`
and sending one incremental PUT. Use `--observe-intent-sha256` instead
of `--validation` after submission, including a lost reply. This GET-only
mode saves `writers-live-verified.json` only if the original deployment
and both private writers match, including default groups, exact custom AGE
groups, Endpoints API FQDNs, Entra-only authentication and scoped monitoring
roles. It is not SQL readiness. Complete the paired writer and endpoint
reviews, deployments, and AGE/Entra readbacks before dispatching loader
Run Commands. Those commands change the lane inventory and can temporarily
set the loader VM's provisioning state to `Updating`, invalidating the
writer checks. Clean migration still requires independent source-before parity.
Writer and handoff point reads retry temporary Azure errors for up to one
minute without exceeding their original cutoff. ARM Run Command point reads
also retry temporary resolver errors or no answer for the fixed ARM hostname.
Instance-view polling of the original Run Command can wait up to eight
minutes for DNS recovery, still bounded by the existing operation cutoff.
Other errors keep the one-minute budget. Never retry a write or replace its intent.

Run `verify-horizondb-p2-neo4j44-writer-link.py --prepare-review` with
the original enrollment hash, `--writers-verified-sha256`, and lane before the separate
`horizondb-p2-neo4j44-writer-link.bicep` stage. This GET-only mode checks
the original private writer and verifies the endpoint and its NIC are
absent. It writes `writer-link-pg<major>.review.json`, pinning the paired
writer receipt, template, parameters and lane inventory. Validate the
exact inputs, then use the same apply script with `--major` and separate
`agefreighter-horizondb-p2-neo4j44-writer-link-apply-approval-v1` approval:
`applyPrivateWriterLink: true`, the paired writer receipt hash instead
of the worker hash, plus exact major, lease, writer ARM ID and loader
VM ID. GET-only observation of `writer-link-pg<major>-apply-intent.json`
checks terminal deployment, the approved read-write connection, exact
lane NIC, IP and FQDN, and saves `writer-link-pg<major>-verified.json`.
No public access, firewall rule or DNS zone is introduced.

On each verified endpoint run `configure-horizondb-p2-neo4j44-writer.py`
with the original state, enrollment and prepared hashes, `--major`,
and `--writer-link-verified-sha256`. Submit `--step age --submit` and
observe it by intent SHA before approving `--step admin --submit`
with `--age-verified-sha256`. Each approval
(`agefreighter-horizondb-p2-neo4j44-writer-setup-approval-v1`,
`configureOnce: true`) binds the state directory, original lease and loader
VM ID, endpoint receipt, AGE receipt (`null` for AGE), method, ARM ID,
request body hash, and a UTC window of at most five minutes. AGE sends a
PATCH of only the exact custom group association. Entra sends a PUT of
only the original loader's service principal, without replacing an
existing administrator. Both reread the paired guard and original private
writer before claiming the write. `--observe-intent-sha256` reads only
and saves `writer-{age,admin}-pg<major>-verified.json`; neither setup
receipt proves effective PostgreSQL settings. Do not retry an uncertain
request or add a restart to the clean scope. The SQL probe fails closed
if AGE is not effective or a restart is pending.

Use `review-horizondb-p2-neo4j44-clean.py writer-review` with the prepared
and enrollment hashes, exact major, and `--writer-setup-sha256` for the
terminal admin receipt. It rereads the whole setup evidence chain, exact
loader, private endpoint, sole Entra administrator and absence of public
firewall rules, then writes
`writer-sql-pg<major>-review.json` for the one-shot private SQL command.
The verified `fixtures` command stages the sealed guest, shared helper
and `horizon-writer-probe` under `/usr/local/lib/agefreighter-p2-neo4j`.
The reviewed SQL command
checks those hashes and creates the private control receipt without
replacing any prior attempt.

The probe connects only to the independently read-back endpoint IP, keeps
the FQDN for `sslmode=verify-full`, and uses read-only SQL to check the
writer major, AGE 1.8 and the original managed identity. Only after
successful SQL does the guest add the one FQDN to the loader's
`/etc/hosts`; it rolls back that change if exclusive resolution fails.
It never changes retained DNS, the VNet or network rules. Use the
same operator tool with `writer-verify --writer-review-sha256` after
authorized execution. It accepts `P2_NEO4J44_WRITER_READY` only from
terminal exit zero of the reviewed command, checks the exact SQL receipt
bytes and rereads the original writer, endpoint and loader. It writes
`writer-sql-pg<major>-verified.json`. A writer provisioning result
alone is not SQL readiness.

The 16-hour approval for the original JST date requires
`cleanProfile: 20261202-w01-neo4j44-clean-6h` and does not admit recovery.
The enrolled start must be on December 2 JST, between 01:15 and 08:45,
to avoid spanning the earliest observed AutoStop. This bound is not an
authoritative schedule. It does not roll forward to another date.
Run only after corroborating the uninterrupted operating window and
confirming the stages fit the lease. The clean launch itself must leave
9h46m30s for the four bounded cases, independent source-after, and the
handoff and retirement reserves.
The verified `seed` command publishes the three independently pinned final-graph oracles as
`neo4j-staging/{base,append,upsert}-target-oracle.json` under
`/var/lib/agefreighter-p2`. The append oracle includes the base plus
append; the upsert oracle includes the base, append, and upsert. Do not
substitute the standalone source-delta digests. With both verified
receipts, use `review-horizondb-p2-neo4j44-clean.py clean-review` with
`--writer-sql-sha256` and `--source-before-sha256` set to the hashes of
the independent `*-verified.json` files, not the underlying guest
receipts. It repeats both terminal readbacks, checks a fresh paired
scheduled `retain`, and writes `clean-start-pg<major>-review.json` for
the exact loader. This review does not authorize or send a command.
The eventual command verifies the launcher, qualification binary,
original source and SQL receipts, and all three sealed target oracles
before creating the migration admission. The admissions must be
root-owned regular files with mode `0600`; install the binary at
`/usr/local/lib/agefreighter-p2-neo4j/qualification.test` as root-owned
`0700`, with the pinned launcher and helper in the same directory.

The launcher reserves another 30 seconds for the systemd handoff. It
claims the attempt on disk before launching, requires the read-only fixture
mount and an inactive unattended-upgrade unit, and excludes only
`agefreighter-p2-neo4j-clean.service` from `needrestart`. It does not disable
automatic updates or restart an interrupted test. This profile also checks
the original loader VM ID and private writer resolution. The start marker
contains the systemd invocation and boot ID, not a migration result.

After an authorized start, run `verify-horizondb-p2-neo4j44-clean.py`
with the prepared, enrollment and `--clean-start-review-sha256` hashes
and exact major. It rereads the reviewed start command and writes
`clean-evidence-pg<major>-review.json` without dispatching it. The sealed
`horizondb-p2-neo4j44-clean-evidence.py` is installed beside the launcher
by the `fixtures` command. The reviewed command can wait on the original invocation
until before the retirement reserve. It never restarts it. The unit
retains its status so that an inactive job, unit loss, reboot or failed
exit cannot be mistaken for success.

After the observer exits, rerun with `--evidence-review-sha256`. Terminal
exit zero from the exact observer is required, together with the original
unit's exit zero, all four independent final-graph comparisons, atomic
promotion and retained backup, and the unchanged full source manifests.
The tool checks the original loader, frozen source VM and physical disk
again, and writes `clean-evidence-pg<major>-verified.json`. Keep full
evidence in the loader's private directory. This readback does not retire
resources; independent snapshot-first retirement is still required.

Once both sources have booted and before the guard deadline, use
`verify-horizondb-p2-neo4j44-retirement.py --freeze` with the original
state, plan and enrollment hashes, `--workers-verified-sha256`,
`--pg17-booted-sha256`, and `--pg18-booted-sha256`. This GET-only step
pins all four original VM and OS disk UUIDs and the retained network.
The guard alone snapshots eligible OS disks and retires the exact lane
groups. After the deadline, use `retire-horizondb-p2-neo4j44.py` with the
original state, prepared, enrollment, and `--frozen-sha256` hashes and
a separate `--approval` and `--approval-sha256`. The
`agefreighter-horizondb-p2-neo4j44-retirement-approval-v1` approval pins
`stateDir`, `subscriptionId`, `waveId`, the three receipt hashes,
`removeExactEmptySourceSubnets: true`, the exact ordered `subnetIds`,
and UTC `approvedAtUtc`/`expiresAtUtc` no later than guard expiry.
`--remove-subnet 17` sends one subnet DELETE only after independently
verifying both groups, writers and endpoints absent, all four original
private snapshots and unchanged retained networking. `--remove-subnet 18`
also needs `--pg17-intent-sha256` and PG17's final 404. Each command
rechecks the exact empty child and its ETag after recording a durable
intent. Never replay a DELETE after an ambiguous response. `--observe`
with both original intent hashes confirms both child and parent reads
and saves `retirement-independently-verified.json` without writes to Azure.
If placement or the four-disk freeze is incomplete, leave the guard
in place; do not broaden cleanup or use a full-pair receipt to report success.

For an authorized live wave, submit the exact reviewed command with
`dispatch-horizondb-p2-neo4j44-command.py STAGE --submit`. `STAGE` is
one of `loader-part-N`, `fixtures`, `seed`, `source-before`, `writer-sql`,
`clean-start`, or `clean-evidence`.
Supply `--state`, `--major`, `--prepared-sha256`, `--enrollment-sha256`,
and `--review-sha256`. Separately supply `--approval FILE` and
`--approval-sha256` for the operator's approved JSON:

| Fields | Required value |
| --- | --- |
| `format`, `allowOneShot` | `agefreighter-horizondb-p2-neo4j44-run-command-approval-v1`, `true` |
| `stateDir`, `stage`, `reviewSha256` | Original private state directory's absolute path, exact stage, original review file hash |
| `commandId`, `loaderVmId` | Full reviewed Run Command resource ID and original physical loader VM UUID |
| `subscriptionId`, `waveId`, `major`, `leaseId` | Exact approved subscription, wave, PostgreSQL major (number) and lane lease |
| `preparedSha256`, `enrollmentSha256` | Original plan and live enrollment file hashes |
| `approvedAtUtc`, `expiresAtUtc` | UTC approval and expiry, at most five minutes apart and within the original lane |

Submission rebuilds the command and waits for the newest scheduled
guard to retain both lanes, rather than accepting an older result while
the newest job is pending. This GET-only wait ends before the original
approval and launch cutoffs, with time reserved for dispatch. If the
guard is still pending then, no intent is claimed and no PUT is sent.
With a fresh paired retain, submission syncs a single private
`STAGE-pg<major>-command-intent.json` before sending the PUT. Use only
one operator for the original state; do not submit the same command
through another client. HTTP acceptance is not guest success. If a
response is missing, rejected or ambiguous, retain the intent: do not
repeat the PUT. Use the same arguments with
`--observe-intent-sha256` in place of `--submit` and the hash of the
original intent file. That mode performs GETs only and reports the
matched command state. An absent command is unconfirmed, not
permission to retry. For the loader parts, `fixtures`, and `seed`, use
`--verify-staging-intent-sha256` with the same intent hash to verify
terminal exit zero and publish `STAGE-pg<major>-verified.json`. Use
the stage's separate terminal verifier for the later commands.
These tools do not authorize a new operating window or work around an
expired lease.

Outside the shorter approved profile, the runner itself requires at least
13h46m remaining before the lease ends:
15 minutes for setup, 10 hours across the four cases, one minute of
handoff, three hours for source-after, and separate 15-minute evidence
and retirement margins. These are admission bounds, not measured P2
Neo4j timings. It creates a fresh run database on the exact PG17 or PG18
writer and verifies AGE 1.8, full target parity for each case, and the
atomic live/backup switch plus the retained backup digest for `replace`.
`neo4j-results/clean-suite.json` binds the four-case target receipt to
the unchanged source-after proof. Require its hash in the launcher's
`neo4j-results/process-completed.json` exit-zero receipt; a target-only
receipt is not a pass. With no recovery admission the launcher runs
only `TestHorizonDBP2Neo4jMigrateClean`.

For a separately authorized Neo4j 4.4.48 process case on a fresh loader lease,
add `--process-recovery-sha256 SHA` to the same command. Stage the
root-owned `0600` `neo4j-process-recovery-admission.json` beside the other
admissions, with `format: agefreighter-horizondb-p2-neo4j-process-recovery-v1`,
the original `leaseId`, and `writerAdmissionSha256`. Allow at least
6h46m plus 30 seconds for the systemd handoff. The launcher uses a shared
one-shot claim to prevent a clean and recovery run on the same loader.
The recovery worker uses a fresh database and kills only its own child
loader at 25–<30% committed. It checks the original job, generation and
durable checkpoint before starting resume within 15 minutes. Require
`neo4j-process-recovery/process-completed.json` to link the zero exit
to the full target comparison and unchanged source-after proof. The
process launcher cannot restart the source, block a network or reboot a VM.

The separate Neo4j 5.26.30 target-connectivity case uses
`--target-recovery-sha256 SHA` and `neo4j-target-recovery-admission.json`
with `format: agefreighter-horizondb-p2-neo4j-target-recovery-v1`,
`source: neo4j526`, the original `leaseId`, and `writerAdmissionSha256`.
Only the loader's private mount namespace routes its writer through
the loopback relay; the observer and source remain connected normally.
Require at least one original connection closed at 60–<70% committed,
resume from the same checkpoint within 15 minutes after restoration,
and verify the full graph and unchanged source before accepting
`neo4j-target-recovery/process-completed.json`. This path does not restart
the source, target or VM. Each mode requires separate live approval.

For the separately authorized Neo4j 4.4.48 **source container** case, use
`--source-recovery-sha256 SHA` with
`neo4j-source-recovery-admission.json`. Its format is
`agefreighter-horizondb-p2-neo4j-source-recovery-v1` and it binds
`source: neo4j44`, `leaseId`, `writerAdmissionSha256`, and the independently
observed `containerId` (full Docker ID) and `containerStartedAtUtc` of the
original frozen source. Use a separate loader lease and recovery database.
The loader never dispatches a source mutation.

The approved source operator must independently verify the current
`neo4j-source-recovery/resume-source-arm.json` (40–<45% committed), the
exact `-source` VM and the running read-only container before requesting
one stop. Wait for the original loader's `resume-source-exit.json`, which
records a source read failure plus an actual refusal or reset on the exact
private Bolt endpoint, and the original container's stopped state before
requesting one start of **that same container**. Do not remove, recreate,
or restart the VM. Transfer the independent root-owned `0600`
`resume-source-restart.json` atomically to the loader; it must contain
`armSha256`, `sourceHost`, `stoppedContainerId`, `startedContainerId`,
`originalContainerStartedAtUtc`, `stopSubmittedAtUtc`, `stoppedAtUtc`,
`startSubmittedAtUtc`, `containerStartedAtUtc`, and `verifiedAtUtc` from
source readbacks. This must finish within ten minutes of arming and
within the original lease. An ambiguous stop/start is not a pass and
must not be replayed.

The loader re-verifies the admitted TLS identity and resumes the same
job, configuration, graph generation and durable checkpoint within
15 minutes of the container start. Require the complete target digest,
unchanged source-after proof and
`neo4j-source-recovery/process-completed.json` exit zero. The source
operator and infrastructure still need separate live approval and
validation; offline receipt tests are not Azure qualification.

For the separately authorized Neo4j 5.26.30 **loader VM reboot**, use a
fresh dedicated loader lease after the corresponding clean route is
verified. Stage root-owned `0600` `neo4j-loader-reboot-admission.json`
with `format: agefreighter-horizondb-p2-neo4j-loader-reboot-v1`,
`source: neo4j526`, `leaseId`, `writerAdmissionSha256`, the exact ARM
`loaderResourceId`, and `loaderFixtureReceiptSha256` pinning
`fixture-receipt.json`. Before initial launch, the original ext4 LUN 0
fixture must be mounted at `/mnt/agefreighter-p2` by a UUID-bound
systemd mount unit with `ro,noload,nosuid,nodev`. Allow at least 6h46m30s
on the original lease for setup, target recovery, source verification
and retention reserves.

Run `python3 run-horizondb-p2-neo4j-reboot.py start initial SOURCE_SHA
WRITER_SHA REBOOT_SHA`. This claims the same one-shot slot as the clean
and other fault launchers. The initial detached service creates the
database and job once and atomically publishes
`neo4j-loader-reboot/recovery-arm.json` and `recovery-arm-ready.json`
at 42,000,000–<44,800,000 committed rows. It must still be running.
Within two minutes of arming and while the checkpoint is still in that
window, an independently authorized operator may perform one restart
of **only** the admitted loader. The guest launcher never dispatches a
restart. Ambiguous execution, missing arm, or a reached upper bound is
not a pass and does not permit replay.

After the reboot, restage the original source password through the
approved private channel into its `0600` tmpfs location, without writing
it to disk. Stage root-owned `0600` `neo4j-loader-reboot-events.json`:
`recoveryArmSha256`, `activityCorrelationId`, and `events` containing the
two independently observed Administrative `Started` and `Succeeded`
Azure restart records (`eventDataId`, `resourceId`, `correlationId`,
`category`, `operationName`, `status`, `eventTimestamp`,
`submissionTimestamp`). Verify that the activity window contains only
the single approved restart. Run the same command with `start resume`
and `--restart-evidence-sha256 EVENTS_SHA`. Only this phase may restore a
missing fixture using the original mount unit at an empty mountpoint.
The loader requires a changed Linux boot ID, re-verifies the frozen TLS
source, renews its Entra credential at the same tmpfs DSN path and, without
DDL, resumes the same job, configuration and graph generation within 15
minutes of the correlated restart start. Require the complete 56,000,000
rows and 561 matching target ranges, unchanged source-after proof and
`neo4j-loader-reboot/resume/process-completed.json` exit zero. The launcher
and evidence gates do not constitute a live qualification or authorization.

## HorizonDB P2 Gremlin fixture preparation

Use `portablefixture --cosmos-format gremlin --manifest DELTA_MANIFEST
--base-manifest BASE_MANIFEST --output NEW_DIRECTORY` for each standalone
append or upsert input. The original base is needed even though it is not
exported: append edges can reference both old and newly appended vertices.
The offline verifier compares partitions, physical endpoint identities,
and properties after decoding the backing documents. For P2 it streams
the portable files in source-key order instead of buffering a whole label.
Omit `--base-manifest` when preparing the base itself.

`gremlin-canonical-verification.json` proves offline fixture parity only.
Use separate final-graph oracles for the HorizonDB target after append
and upsert. Live Cosmos source identity, immutability and RU evidence must
be verified on the separately approved private account.

## HorizonDB P2 Cosmos source immutability

The `rangedigest.CosmosIdentitySnapshot` helper matches each document's
`(partitionKey,id)` to the pinned raw fixture by source key, then hashes the
live ETag in deterministic source-key ranges. This works for both NoSQL and
Gremlin backing documents, including wrapped Gremlin vertex keys. It accepts
unordered and empty continuation pages, but rejects duplicate or missing keys
and unexpected documents. Use 100,000 rows per range for P2 and
`CompareCosmosSnapshots` on the before/after receipts for each dataset.

The scans depend on a frozen source: they do not have cross-partition snapshot
isolation. Bind both receipts to the same admitted account, database, container
resource ID, seed receipt, and lease. Verify private DNS, no TTL, and a scoped
read-only worker identity distinct from the seeder. Read the pinned raw fixture
from read-only staging. ETags attest to document versions, not canonical content
or target parity.

On a future approved loader, run only `TestHorizonDBP2CosmosSourceProof`
with `AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_ADMISSION` pointing to the private
admission file, its `..._SOURCE_ADMISSION_SHA256`, and `..._SOURCE_PHASE` set
to `before` or `after`. After also requires `..._SOURCE_BEFORE_SHA256` from
independent readback. The admission pins the executable, guard, seed readback,
global and Japan East private endpoint IPs, and full scan duration and RU
budget. The worker checks the exact VM system identity on Cosmos tokens and
verifies database and container resource IDs, container ETags, index settings
and disabled TTL before and after each scan. It sends no write probes: the
independent seed readback must confirm seeder revocation and query-only reader
access. The operator must also serialize source scans and migrations on the
same account. Only a completed phase emits `cosmos-source-<phase>/receipt.json`
under `/var/lib/agefreighter-p2`; a source receipt proves neither target
migration nor recovery.

The helper projects four fields with an indexed label equality, plus a separate
`SELECT VALUE 1` pass to catch documents outside the known labels. It does not
rely on a gateway cross-partition aggregate or `ORDER BY`. One table of row
state is reused (at most 307 MiB at P2, plus pages and runtime memory). The RU
limit stops new requests on the observed page charges; an in-flight page can
cross the limit and fail the proof. Before admitting a full scan, use a small,
separately approved probe of the exact projections to verify the indexing
policy, key shapes, continuation behavior, and measured RU rate. Budget both
passes and keep the five-minute sustained-throttling stop. Do not treat
offline pager results as a measurement of Azure RU or runtime.

For the separately approved tiny probe, use
`TestHorizonDBP2CosmosSourceCanary` with `AGEFREIGHTER_HORIZON_P2_COSMOS_CANARY_ADMISSION`
and its `_SHA256` pin on the admitted private loader. Use a disposable
account prefixed `afhp2canary` with the same private DNS, index and read-only identity
contract and the same three container definitions. Seed only `base` with
the selected layout of the frozen tiny fixture (seed `20260829`, one shard,
160 vertices and 400 edges). Mount its raw manifest at `raw/base/manifest.json`
under `/mnt/agefreighter-p2`. The reader verifies container metadata both
before and after, requires live continuation of the production projections,
and records observed page charges and throttles under the admitted RU ceiling.
The scan stops within four minutes, below the five-minute sustained-throttle
window. The one-shot `cosmos-source-canary/receipt.json` is not a P2 `before`
receipt and the full P2 workers reject the canary account.

## HorizonDB P2 Cosmos split clean migration

On a fresh, separately approved loader, stage the root-owned `0600`
`cosmos-source-admission.json` and `cosmos-migration-admission.json` in
`/var/lib/agefreighter-p2`. The source admission and successful `before`
receipt must come from the same sealed binary and lease. The writer admission
selects exactly `create-replace` or `create-append-upsert`, with an independent
`caseSeconds` bound for each case. Do not derive these bounds from CSV or
Neo4j. The writer must be ready after source-before, with time left for
setup, all selected cases, a full source-after scan, evidence and retirement.

Stage SHA-bound `<dataset>-portable.json` and `<dataset>-target-oracle.json`
in `/var/lib/agefreighter-p2/cosmos-staging` for the selected group. Use the
final-graph oracles, not the standalone delta roots. The production connector
uses the VM's system identity (`AZURE_TOKEN_CREDENTIALS=ManagedIdentityCredential`,
no `AZURE_CLIENT_ID` or proxy); writer auth uses a separate identity. Confirm
that network policy limits the production connector to the approved Cosmos
private account in Japan East. The worker rechecks global and regional private
DNS, observes Cosmos RU and throttling, and does not inject faults.

Install that binary at `/usr/local/lib/agefreighter-p2-cosmos/qualification.test`
as root-owned `0700`. Stage the pinned launcher and `horizondb_p2_launcher.py`
beside each other in a root-owned directory:

```sh
python3 run-horizondb-p2-cosmos-clean.py start SOURCE_ADMISSION_SHA256 MIGRATION_ADMISSION_SHA256
```

The launcher adds a 30-second systemd handoff reserve and durably claims one
group before starting. The active marker is not a pass. Do not replay an
ambiguous or failed attempt. Require `cosmos-results/process-completed.json`
to bind process exit zero to `clean-suite.json`, all selected target
comparisons, the retained backup and visibility evidence for replace, and
the unchanged source-after identity/ETag ranges. Both groups must pass
independently for each route. The launcher does not serialize different VMs
against the same account; the operator must enforce that before admission.

## HorizonDB P2 PostgreSQL source subnets

`horizondb-p2-postgresql-source-subnets.bicep` adds only
`p2-postgres-pg17` (`10.86.2.0/28`) and `p2-postgres-pg18`
(`10.86.2.16/28`) to the retained `afht-20261118-vnet`. Run a full-payload,
incremental `az deployment group what-if` in the retained tiny resource group.
Require only those two child creates after confirming neither prefix is in use.
Do not redeploy the parent or change `tiny`, its NSG, routing, or NAT.
Do not reapply `horizondb-tiny.bicep` while these subnets exist: its inline
subnet list does not include them.

The empty subnets have no default outbound access or NAT. Before attaching
a source VM, verify its private bootstrap path and attach its lane-specific
NIC NSG with only the corresponding loader's private `/32` allowed inbound
to TCP/5432. Retire only the two exact subnet children after the disposable
groups are verified absent and the subnets have no remaining consumers.
The subnet template does not deploy or authorize any VM or database.

## HorizonDB P2 PostgreSQL lane stages

Select `source=postgresql` explicitly on the wave template. It targets only
the two PostgreSQL groups. Use a separate immutable Automation runbook and
lease receipt for these groups; the renderer includes a configuration hash
suffix for non-CSV enrollments, even when the wave ID is shared. Do not amend
the running CSV guard. For a retry, use a new guard-validated `YYYYMMDD-wNN`
wave and new lease IDs. Match its wave ID in Bicep's `wave` parameter,
`P2_POSTGRESQL_WAVE_ID` on the fixture, staging and client scripts,
`--wave-id` on the source renderer, and `waveId` in both Go admissions.
Omitting the wave selects only the original `20261123-w01` scope. Bundle
verification rejects handoffs from a different wave. Keep the previous
receipts for comparison; do not replay their provisioning or launch scripts.
The default guard limit remains USD 3,750 when omitted. For the
user-approved USD 5,250/month HorizonDB qualification envelope from
November 2026 onward, set `monthlyLimitUSD: 5250` explicitly in each new,
reviewed P2 guard. The wave ID must match the UTC billing month, and the
lease, polling allowance and cleanup reserve must fit within that same
month. Keep existing guards and Azure budget resources unchanged.
If the user has approved the organization auto-stop exception for this retry,
set `postgresqlAutoStopException=true` for `enroll` and verify `CostControl=Ignore`
on both exact new groups before allocating workers. The default is unchanged;
the exception does not extend the lease or remove either shutdown control.
The `workers` stage adds a zone-1 loader and a private
1-TiB Premium SSD v2 source disk at LUN1. Install the independently checked
Linux/amd64 `portablefixture-delta` binary into
`/usr/local/lib/agefreighter-p2-postgresql`, then run
`scripts/bootstrap-horizondb-p2-csv.sh --postgresql-fixtures EXPORT_SHA256`.
The shared generator verifies the ordinary portable base, append, and upsert
exports and mounts the LUN0 fixture disk read-only before emitting
`P2_POSTGRESQL_FIXTURE`. Then stage the bundle with
`scripts/stage-horizondb-p2-postgresql.sh` and its sibling bundle tool.
It captures the signed Ubuntu package closure from the pinned loader image,
the pinned linux/amd64 PostgreSQL 17.6 image, and a receipt covering every
fixture and runtime file. Verify the pinned manifest digest (containerd
store) or config digest (classic store), before export and after offline
load; run the loaded image by its verified ID. If staging stopped at the
local image identity check with that exact image already pulled, retry
only `--resume-image FILESYSTEM_UUID` on the originally initialized LUN1
disk. Do not recopy fixtures, reinstall packages, or reformat the disk.
Require terminal success and the
`P2_POSTGRESQL_BUNDLE` marker, then detach the unmounted disk without deleting
it. Verify the exact disk ID, lease tags, zone and unattached state before
previewing `horizondb-p2-postgresql-source.bicep`.

Install the reviewed `horizondb-p2-postgresql-client.sh` and
`horizondb-p2-postgresql-trust.py` under
`/usr/local/lib/agefreighter-p2-postgresql` on the dedicated loader. Run the
client script's `prepare` step after staging. It seals a lane-only reader key
to the loader's vTPM and emits only the public CA certificate on stdout.
Use `scripts/horizondb-p2-render-postgresql-source.py` to prepare `customData`
from that certificate, the verified loader IPv4, the handoff filesystem UUID
and receipt SHA-256. Pass the same loader IP to Bicep; the source NIC accepts
TCP/5432 only from that address and has no public IP. First boot verifies the
SCSI LUN0 before installing the sealed packages or loading the image. APT
uses empty sources in a private network namespace: it can acquire the local
`.deb` files but cannot contact a repository. Do not use `--no-download`
with these explicit package paths; Noble APT then fails with a non-absolute
archive pathname. It seeds
the three typed schemas without a network listener. The durable service then
starts with TLS client-certificate authentication, a SELECT-only `p2_reader`,
and a vTPM-sealed server key.

Use the exact source VM's managed boot diagnostics to read the
`P2_POSTGRESQL_SOURCE_READY` marker and bind the server certificate SHA-256
to the handoff receipt. Decode `az vm boot-diagnostics get-boot-log -o json`
as a JSON string before matching lines; TSV output escapes the newlines.
If the exact lane and bundle emit a `P2_POSTGRESQL_SOURCE_FAILED` marker,
stop before pinning or running COPY, even if VM provisioning succeeded.
Detailed first-boot errors are retained on the private source OS disk at
`/var/lib/agefreighter-p2-postgresql-source/first-boot.log`.
The boot markers contain no private keys or credentials.
After preserving the failure evidence, an approved source VM recreation can
set `reuseExistingSourceResources=true`. Preserve the existing NIC, NSG
and sealed data disk. Azure removes the linked shutdown schedule when it
deletes the VM; require the preview to show only the VM and restoration of
that exact schedule, without changing its deadline. Do not reuse the failed
OS disk or proceed to the HorizonDB writer on Azure VM provisioning alone.
Pass the boot log from the exact VM to `pin BUNDLE_SHA BOOT_LOG` on its loader.
The loader trusts the private endpoint's certificate only if its fingerprint
and IP SAN match. The client systemd unit restores the reader key and fixed
`verify-full` DSN into `/run` after reboot; require the same DSN hash and a
fresh authenticated source read. No source-side VM extensions, downloads,
or retained-network changes are required.

Run `TestHorizonDBP2PostgreSQLSource` on that loader with
`AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_ADMISSION` pointing to the independent
admission receipt and `AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_PHASE=before`.
It verifies the source TLS certificate, PostgreSQL 17.6 and read-only
permissions, then compares ordered connector COPY ranges for all three
schemas to the independent fixture. The clean runner performs the `after`
check automatically with the same restored reader; do not replay `pin` or
run a separate `after` check alongside it.

For initial source deployment, require only the source NIC, NSG, VM and
fallback shutdown as explicit creates. Before previewing `writers`, require
terminal verification success and the `before` receipt: 56,000,000 base
rows and 560,000 rows in each standalone delta, with every range matching
its oracle. ARM deployment success and a boot marker do not prove source
parity. The first-boot receipt also does not prove client key restoration
across a reboot.

On an admitted worker, `TestHorizonDBP2PostgreSQLMigrateClean` runs the four
clean modes and records the range checks, including old-graph visibility and
backup parity during replace. Verify and install
`scripts/run-horizondb-p2-postgresql-clean.sh` from the reviewed build, then
invoke it with `bash ... start` on the admitted Ubuntu 24.04 loader. The
launcher requires an inactive `apt-daily-upgrade.service` and excludes only
`agefreighter-p2-postgresql-clean.service` from `needrestart`; automatic
updates and other service restart rules stay enabled. The unit durably
claims the attempt before running the test binary so a restart cannot replay
a committed migration. If interrupted, preserve the systemd journal and
upgrade logs as well as the case receipts.
Separate read-only verification of the committed job or source cannot replace
the terminal clean-suite receipt or authorize a recovery fault.

The runner reserves 15 minutes for setup, the full
10-hour target budget, a one-minute handoff, 90 minutes for the source-after
proof, and 15 minutes each for evidence and retirement. Run the whole test
without a subtest filter. `postgresql-results/clean-cases.json` proves the
target cases only. Require terminal runner success and
`postgresql-results/clean-suite.json` matching both that receipt and
`postgresql-source-after/receipt.json` before marking the clean lane passed.

Only after a clean-suite pass and separate restart approval, with at least
5 hours 1 minute left in the original lease, stage and verify
`scripts/run-horizondb-p2-postgresql-recovery.py` on the same admitted
loader. Run it with `python3 ... start initial` to launch the whole
recovery test under its transient systemd unit. Each phase claims its
attempt durably before invoking the binary. Only the two recovery units
are excluded by the added `needrestart` rule. A start marker is not a
pass or permission to replay. Do not restart a VM until the loader
publishes the SHA-256 of the synced `recovery-arm.json` on its durable
OS disk; the same digest appears in `P2_POSTGRESQL_RECOVERY_ARMED`.
The arm identifies the exact VM: the source at 40–45% on PG17 or the
loader at 75–80% on PG18. Before dispatch, the operator can run the
collector with `--verify-only --resource-id ID --job-id ID --arm FILE
--arm-sha256 SHA` to check the original job, approved VM, lower-inclusive
and upper-exclusive row range, and two-minute dispatch cutoff without
calling Azure. The controller must still prove that the handoff is fast
enough and confirm the actual interruption and durable checkpoint.
After dispatch, the operator can run
`python3 scripts/horizondb-p2-postgresql-restart-evidence.py --arm FILE --arm-sha256 SHA --correlation-id ID`
to read Azure Activity Log and emit the JSON evidence. Use the digest
observed from the loader and the correlation from the dispatched request.

To keep the full arm and its checkpoint token on the loader, stage the
reviewed collector there and start a uniquely named Managed Run Command
`p2-postgres-arm-<uuid>` before the job reaches the fault window. Invoke the
collector in that command with
`--observe-arm --resource-id ID --job-id ID --until UTC`, using the separately
verified original job ID and exact approved restart target. The observer
waits for `recovery-arm-ready.json`, published only after the arm and its
directory are synced. It binds that digest to the original durable identity
and loader boot, then emits only the arm digest, target, job ID, row count
and time bounds. Capture the ARM GET
with expanded `instanceView`; leave it private. To verify the handoff,
replace `--arm FILE --arm-sha256 SHA` with
`--observer-result FILE --observer-name NAME --resource-id ID --job-id ID`
on the `--verify-only` or `--correlation-id` command. The reader requires the
exact loader command and terminal execution success, not provisioning
success or a zero exit code alone. Rehearse transport using a harmless
unique marker under a separate command name before relying on its latency.

For a separately reviewed successor wave, the operator-side
`scripts/horizondb-p2-postgresql-marker-transport.py` exposes
`RecoveryMarkers` for the controller. Construct it with the approved
loader, original UTC lease bounds, and one private `0700` state directory
shared by the wave. Use `rehearse()` and `arm()` for the two 30-second
handoffs and `marker()` for the original-job, resume, and terminal
markers. The adapter verifies the scope and timing; the wave controller
still owns same-admission clean verification, lease and budget checks,
separate restart approval, and Activity Log gates.

For successor provisioning, verify each fresh `az deployment {sub,group}
what-if --validation-level Provider --result-format FullResourcePayloads`
output with `scripts/horizondb-p2-postgresql-what-if.py --review FILE
--review-sha256 SHA --preview FILE --template FILE --parameters FILE`.
Without `--capture` it makes no Azure requests. With `--capture`, it
runs only Provider What-if with private copies of the pinned compiled
ARM template and parameter file and saves a validated preview without
overwriting an existing one. The review (`agefreighter-postgresql-p2-preview-v1`)
binds `stage` (`enroll`, `subnets`, `workers`, `source`, or `writers`),
`subscriptionId`, `waveId`, the UTC `fallbackShutdownTime` (`HHmm`),
`templateSha256` and `parametersSha256` for the exact invocation, and
`ignoredResourceIds` from a separate scoped inventory, not from What-if.
Supply both `lanes` (`major`, `lease_id`), except `source` takes only one
lane with `loader_ipv4` and `cloud_init_sha256` from the disk handoff.
Include the verified `automationPrincipal` for enrollment or each lane's
`loader_principal` for writers. Provider What-if can redact source
cloud-init and return identity references. The gate checks the pinned
parameter bytes and exact references; read back the resolved role
assignments after deployment. The result is a local receipt, not
permission to apply or proof of budget, capacity, or SQL readiness.

After verifying the predecessor's full retirement, capture the
unfiltered subscription-level posted cost for the successor's UTC billing month with
`scripts/horizondb-p2-postgresql-cost.py --subscription UUID --wave WAVE
--output NEW_FILE`. This issues only a Cost Management query for daily
ActualCost from the UTC month start to the current time. No rows, mixed
currency, pagination, a different month or scope, and failed requests
all block admission; a successful explicit USD 0 row is different from
missing data. The file is not a forecast or deployment approval.

Review the additional current-month commitments independently: include
the subscription's unposted spend and already committed costs, including
retained resources, without subtracting possible overlap that has not been
verified. Record `format: agefreighter-postgresql-p2-cost-commitments-v1`,
`subscriptionId`, `waveId`, `billingMonthUtc` (`YYYY-MM`), `reviewedAtUtc`,
the original `postedCostSha256`, and `additionalCommitments` entries with
distinct `reference`, documented `basis`, and nonnegative `amountUSD`.
Do not treat an unreviewed zero as committed cost. Keep both inputs private
and no more than one hour old when preparing enrollment. Then use
`scripts/prepare-horizondb-p2-postgresql-enrollment.py --proposal FILE
--proposal-sha256 SHA --retirement FILE --physical-snapshots FILE
--posted-cost FILE --cost-commitments FILE --templates DIR --state-dir DIR`.
The separately reviewed `agefreighter-postgresql-p2-enrollment-v2`
proposal binds `predecessorRetirementSha256` and
`predecessorPhysicalSnapshotsSha256`, the canonical new state directory,
the exact `settings` consumed by the P2 guard, `automationPrincipal`,
Ed25519 `sshPublicKey`, Japan East, and the scoped subnet, NAT and
auto-stop choices. The historical `20261128-w01` enrollment uses w04's
retirement and physical snapshot receipts; `20261129-w01` uses those
of `20261128-w01`, and `20261130-w01` uses those of `20261129-w01`.
A new successor requires `20261130-w01`'s
`retirement-independently-verified.json` and original `retirement-frozen.json`,
linked by the original freeze hash and approval pin.
The full receipt must verify both source subnet children absent,
the retained network unchanged, and all four private snapshots. The
guard-only receipt and proof of empty but present subnets are insufficient.
Apply rechecks the exact retired groups, writers, and subnet 404s and all
four physical snapshot links before recording an intent. An expired
cleanup window requires fresh scoped approval; it is not extended by
enrollment preparation. The proposal's `cost` specifies `checkedAtUtc`, `postedMtdUSD`,
`committedMtdUSD`, `approvedProjectedMtdUSD` and `evidenceSha256`
(`posted-cost.json` and `cost-commitments.json`). The checked time and
posted total must match the capture; committed total is posted plus reviewed
additional commitments. The guard baseline cannot be lower than that sum.
Pin the enrollment
tools and compiled `wave.arm.json`, `subnets.arm.json`, and
`source.arm.json` in `artifactsSha256` (`TOOLS` and `TEMPLATES` in the
preparer name the required files). Use the explicit USD 5,250 guard cap
for the approved successor; do not lower or omit any reserve. Use the
generated stage parameters, `enroll-review.json`, guard source, and deterministic schedule and
link IDs from a fresh `0700` state directory. `prepared.json` always
says `live: false`; it is not the live enrollment consumed by the
recovery operator. Require fresh capacity, validation, approved scope,
and live schedule/readback before starting workers.

Use `scripts/validate-horizondb-p2-postgresql-stage.py --stage STAGE
--state-dir DIR --prepared-sha256 SHA --output NEW_DIR --inspect-policy`
to inventory effective assignments. Review `policy-assignments.json`
independently before pinning `policy-candidate.json`; the inventory alone
is not a policy approval. Use the same command with a new output directory
and `--policy-review FILE --policy-review-sha256 SHA` instead of
`--inspect-policy` to validate. For `enroll` no other input is needed.
For `workers` pin `worker-reviews/review-inputs.json` with `--input-sha256`;
for `source`, pin that lane's `source-prepared.json` and pass `--major`;
for `writers`, pin `writers-prepared.json`. Review the effective policies
at the subscription for enrollment, the retained and both lane groups for
workers, the selected lane for source, and both lanes for writers.

The validator runs Provider `validate` and full-payload Provider What-if
on the same pinned bytes. Both must pass the exact scope and Create-only
checks; a changed policy inventory, an incomplete result, or a late
response blocks the receipt. Checkov runs locally for workers, source and
writers; the current Checkov has no native checks for the active HorizonDB
writer artifact, so exact writer payload review and Provider validation
are required regardless of Checkov's exit status. Keep `validation.json`
with its raw evidence files. The apply commands verify every evidence
hash and accept a receipt no more than ten minutes old at entry. Validation
does not authorize an apply or change the Azure deployment-plan status.

After successful **successor** Provider/policy validation and exact
authorization, `scripts/apply-horizondb-p2-postgresql-enrollment.py
--state-dir DIR --activation FILE --activation-sha256 SHA --validation
FILE --review FILE` applies only empty enrollment and the new guard.
Its `agefreighter-postgresql-p2-enrollment-activation-v1` receipt binds
`stateDir`, `waveId`, `subscriptionId`, `preparedSha256`, `validationSha256`,
`enrollReviewSha256`, and `applyEmptyEnrollment: true`. The validation
receipt (`agefreighter-postgresql-p2-enrollment-validation-v1`) binds
the same prepared and review hashes, `stage: enroll` and `passed: true`
only after validation. The executor confirms the retired groups, writers
and subnets are still absent and rereads all four retained snapshots.
A missing snapshot, public access, or a different physical source disk
blocks enrollment. It rereads posted cost for the same UTC month and
requires the fresh total plus the original additional commitments to fit
the reviewed baseline. It also checks capacity and a new
Provider What-if, then persists a one-shot intent before any enrollment
mutation. If the outcome is ambiguous, reconcile instead of resubmitting.

After authorized enrollment and guard publication, but before workers,
run `scripts/reconcile-horizondb-p2-postgresql-enrollment.py --state-dir
DIR --prepared-sha256 SHA`. It reads only the pinned scope in Azure:
the published bytes and Automation identity, four enabled schedules and
links, and the two empty lane groups and their exact guard roles. The
exclusive `live-enrollment.json` uses the existing recovery operator
format. Azure Automation may return `Etc/UTC` for `UTC`; the reader checks
the exact UTC instants and both exact schedule/link IDs either way. For
an already-attempted enrollment, a separately pinned
`enrollment-reader-review.json` can bind corrected bytes for only the two
enrollment/guard readers to the original preparation and durable intent.
Pass the review hash as `--prepared-sha256` for reconciliation and later
stages. This does not change `prepared.json`, republish a guard or make
enrollment replayable.

For loader fixture staging, the `fixtureRoots` map pins the raw base and
standalone delta inputs. The ordinary append and upsert oracles instead
bind all contributing input roots through `scenario-v1`. Check the
composed oracle and the guest's standalone input hashes separately.

Run the same command with `--prepare-worker-reviews
--enrollment-sha256 SHA` before lease start plus two minutes. It pins the
subnet Ignore set from a complete retained-group GET, not from What-if, and
the worker Ignore set from the two verified empty lane groups. Validate both
reviews together; start early enough to complete validation before lease start
plus six minutes and fresh worker admission before plus eight minutes.
Within the first eight lease minutes, add `--admit-workers
--enrollment-sha256 SHA` to check the latest scheduled `retain` for both
lanes and refresh region and VM-family quota. This produces a no-deploy
receipt valid for at most two minutes; it does not replace a fresh
Provider preview or stage authorization.

For the worker apply, use
`scripts/apply-horizondb-p2-postgresql-workers.py --apply --state-dir DIR
--approval FILE --approval-sha256 SHA --validation FILE --subnets-review
FILE --workers-review FILE`. The separate
`agefreighter-postgresql-p2-worker-activation-v1` approval binds
`stateDir`, `waveId`, `subscriptionId`, `preparedSha256`, `enrollmentSha256`,
`executorSha256`, `validationSha256`, and `reviewsSha256` (`subnets` and
`workers`) with `applyPrivateWorkers: true`. The validation receipt
(`agefreighter-postgresql-p2-worker-validation-v1`) binds the prepared,
enrollment and review hashes after both exact stages pass. The executor
runs fresh Provider previews and checks scheduled retain and quota
before creating only the isolated subnet children, then checks guard
and quota again before submitting the private loaders. If submission
is ambiguous, use `--reconcile` with the original approval and intents;
never resubmit. `workers-live-verified.json` records both verified
private loader identities, disk and NIC bindings, and shutdowns. If only
the subnets were created, keep them in the exact retirement scope; do
not start the source handoff. This command never deploys a source or
writer.

To stage fixtures and the offline source bundle, use
`scripts/prepare-horizondb-p2-postgresql-loader.py --apply --state-dir
DIR --approval FILE --approval-sha256 SHA --overlay-root DIR
--fixture-oracle FILE`. The separate
`agefreighter-postgresql-p2-loader-staging-v1` approval has
`stagePrivateLoader: true` and pins `stateDir`, `major`, `waveId`,
`subscriptionId`, `preparedSha256`, `enrollmentSha256`,
`workersVerifiedSha256`, `executorSha256`, `handoffExecutorSha256`,
`candidateCommit`, `overlaySha256`, `fixtureOracleSha256`,
`fixtureExecutableSha256`, and `executableSha256`. Use the reviewed
overlay root containing the exact qualification files and pass the same
qualification binary digest to clean and recovery. `--check` verifies
input bytes and all three bounded payloads without Azure requests.
Each applied phase checks scheduled retain and the exact attached source
disk and preserves 14h10m for the later stages. Fixture parity against the
independently pinned oracle must pass before building and sealing the
offline bundle. `--reconcile` reads only already-claimed commands
through their original cutoffs; it cannot start a missing phase. The
terminal `bundle-stage-verified.json` identifies the original loader and
physical disk, filesystem UUID, bundle digest, and executable.

To produce the detachment and public CA inputs, use
`scripts/detach-horizondb-p2-postgresql-source.py --apply --state-dir
DIR --approval FILE --approval-sha256 SHA`. It requires
`source-staging-pg<major>/bundle-stage-verified.json` from an already
sealed staging run and a separate `agefreighter-postgresql-p2-detach-v1`
approval with `detachSealedSourceDisk: true`. Pin `stateDir`, `major`,
`waveId`, `subscriptionId`, `preparedSha256`, `enrollmentSha256`,
`workersVerifiedSha256`, `handoffSha256`, `executorSha256`,
`clientToolSha256`, and `trustToolSha256`. A one-shot command checks the
bundle bytes and unmounted LUN1 in the original loader and returns only
its public client CA. A fresh scheduled retain and exact disk identity
check must pass before detaching, with 14h05m preserved for the following
stages. After ambiguous submission, use `--reconcile` with the original
approval; do not resubmit. `source-disk-detached.json` binds unchanged
disk identity, fixture LUN0, the CA hash and the original handoff.

After Azure has independently confirmed detachment, use
`scripts/prepare-horizondb-p2-postgresql-source.py --state-dir DIR
--approval FILE --approval-sha256 SHA --handoff FILE --detached FILE
--client-ca FILE` for one major at a time. The
`agefreighter-postgresql-p2-source-input-v1` approval pins `stateDir`,
`major`, `waveId`, `subscriptionId`, `preparedSha256`, `enrollmentSha256`,
`workersVerifiedSha256`, `handoffSha256`, `detachedSha256`,
`clientCaSha256`, `executableSha256`, `preparerSha256`, and
`sourceToolsSha256` (the renderer and its three included guest tools).
It also supplies `ignoredResourceIds` from the exact lane inventory,
not the What-if response. The preparer binds the verified loader IP,
filesystem UUID, physical disk ID, and CA, and creates
`source-pg<major>/source.parameters.json` and `source-review.json` for
the Provider preview. It never submits Azure changes.

Use `scripts/apply-horizondb-p2-postgresql-source.py --apply --state-dir
DIR --approval FILE --approval-sha256 SHA --validation FILE
--peer-approval FILE --peer-approval-sha256 SHA --peer-validation FILE`
only after the exact successor source validation passes for both lanes. Each
`agefreighter-postgresql-p2-source-activation-v1` approval pins `stateDir`,
`major`, `waveId`, `subscriptionId`, `preparedSha256`, `enrollmentSha256`,
`workersVerifiedSha256`, `sourcePreparedSha256`, `validationSha256`,
`executorSha256`, and `trustToolSha256`, with `applyPrivateSource: true`.
The validation receipt (`agefreighter-postgresql-p2-source-validation-v1`)
binds `sourcePreparedSha256`, `sourceReviewSha256`, and `passed: true`.
The executor checks both detached disks and isolated networks, both
Create-only Provider previews, and scheduled `retain`. It then verifies
32 available regional and EBDSv5-family vCPUs once before either source
is submitted. With more than 14 hours remaining, it records a single
durable `source-pair-apply-intent.json` binding both deployments and
submits each at most once. If either submission is ambiguous, use
`--observe` separately with each original approval; never reapply. Observation
checks the exact source VM, private NIC/NSG, disk attachment, shutdown,
and bundled boot marker. It persists `source-infrastructure-verified.json`
before reading the boot log. It reads Azure CLI TSV serial bytes so invalid
UTF-8 in unrelated boot messages cannot prevent the exact ASCII marker checks.
Do not treat malformed output or an explicit failure marker as readiness.
With the original lane approval,
`--observe-infrastructure` performs only the Azure readback before lease
cutoff, even if the guest boot window has closed. A failed boot marker
remains terminal for qualification. A successful
`source-boot-ready.json` records the public certificate fingerprint,
not SQL parity. Verify mTLS and all source ranges separately before
creating a writer.

For that read-only scan, use
`scripts/verify-horizondb-p2-postgresql-source.py --state-dir DIR
--approval FILE --approval-sha256 SHA --source-approval FILE
--fixture-oracle FILE --standalone-oracle FILE`. The separate
`agefreighter-postgresql-p2-source-parity-v1` approval pins `stateDir`,
`major`, `waveId`, `executorSha256`, `sourceExecutorSha256`,
`sourceApprovalSha256`, `sourceBootSha256`, `executableSha256`,
`clientToolSha256`, `fixtureOracleSha256`, and `standaloneOracleSha256`,
with `verifyReadOnlySource: true`. It checks the original VM, certificate
and guard, then runs the pinned COPY test once on the exact loader.
Allow at least 45 minutes for COPY and preserve 12h56m for writer
admission and the existing 12h16m clean gate. The observer reconciles all
597 ranges (56M base rows, 560k rows per standalone delta) against the
independently pinned roots and retains the original guest receipt hash.
An incomplete scan or mismatched range earns no parity credit. The
receipt does not authorize writer creation.

After both source scans pass, use
`scripts/prepare-horizondb-p2-postgresql-writers.py --state-dir DIR
--review FILE --review-sha256 SHA --fixture-oracle FILE
--standalone-oracle FILE`. The `agefreighter-postgresql-p2-writer-input-v1`
review pins `stateDir`, `waveId`, `subscriptionId`, `preparedSha256`,
`enrollmentSha256`, `workersVerifiedSha256`, `preparerSha256`,
`parityToolSha256`, `executableSha256`, `fixtureOracleSha256`,
`standaloneOracleSha256`, and `lanes`. Each entry in `lanes` (`"17"` and
`"18"`) pins `sourcePreparedSha256`, `sourceBootSha256`, and
`sourceParitySha256`. This offline command checks both source receipts
against the independent oracles and exact leases, with more than
12h51m remaining. It writes `writers/writer-review.json` for Provider
What-if and `writers/active-writer-scan.arm.json` for the policy scan.
Its `writers-prepared.json` binds those files to the original source
and executable hashes. It does not validate or create live writers.

For the separately authorized paired creation, use
`scripts/apply-horizondb-p2-postgresql-writers.py --state-dir DIR
--approval FILE --approval-sha256 SHA --validation FILE --apply`.
The `agefreighter-postgresql-p2-writer-activation-v1` approval pins
`stateDir`, `waveId`, `subscriptionId`, `executorSha256`,
`preparedSha256`, `enrollmentSha256`, `writersPreparedSha256`, and
`validationSha256`, with `applyPairedWriters: true`. The separately
reviewed `agefreighter-postgresql-p2-writer-validation-v1` receipt
requires `passed: true` and pins `writersPreparedSha256`,
`writerReviewSha256`, and `activeWriterScanSha256`. Before submitting
once, the executor checks current scheduled retain, the original private
loaders and source disks, the retained NAT, and fresh Create-only
Provider What-if. Submit with more than 12h47m remaining and verify by
12h24m remaining. After an ambiguous submission, use `--observe` with
the original approval, not `--apply`. The verified ARM receipt proves
one default-parameter writer per lane with no Entra administrator yet.

Use `scripts/configure-horizondb-p2-postgresql-writer.py --state-dir DIR
--approval FILE --approval-sha256 SHA --writer-activation FILE --apply`
separately for each lane. The `agefreighter-postgresql-p2-writer-setup-v1`
approval pins `stateDir`, `waveId`, `subscriptionId`, `major`,
`executorSha256`, `writerExecutorSha256`, `writerActivationSha256`, and
`writersArmSha256`, with `configureExactWriter: true`. With more than
12h23m left, associate the exact AGE parameter group once, wait for
`Ready`, then add only the original loader's Entra administrator after
checking the guard again. Record `writer-controlplane-ready-pgMAJOR.json`
by 12h19m remaining. `--observe` verifies the two original attempts;
it cannot start a missing step or replay a request with an unknown
outcome. Both ARM receipts explicitly leave SQL readiness unproven.

For the separately approved read-only check, use
`scripts/verify-horizondb-p2-postgresql-writer.py --state-dir DIR
--approval FILE --approval-sha256 SHA --writer-activation FILE
--writer-setup FILE --run`. The `agefreighter-postgresql-p2-writer-sql-v1`
approval sets `probeExactWriter: true` and pins `stateDir`, `waveId`,
`subscriptionId`, `major`, `executorSha256`, `setupExecutorSha256`,
`writerSetupSha256`, `writerControlplaneSha256`, `bundleStageSha256`, and
`probeSourceSha256`. A single bounded Run Command on the original loader
builds the pinned probe from the staged cache and connects with
hostname-verified TLS and the sole Entra identity. SQL must prove the
requested major, AGE 1.8 available and preloaded, no pending restart,
and a fresh migration database name. The initial credential must last
through the lease plus five minutes; this is not token renewal proof.
Record `writer-sql-ready-pgMAJOR.json` by 12h17m remaining. The reader
accepts the admitted major's numeric `server_version` with or without
the exact Azure HorizonDB release-build suffix and preserves it in the
receipt. `--observe` can only read the original command's result.

Use `scripts/start-horizondb-p2-postgresql-clean.py` with the same
CLI approval and writer receipt arguments, replacing `--run` with
`--start`. The separate `agefreighter-postgresql-p2-clean-start-v1`
approval sets `startExactClean: true` and pins `stateDir`, `waveId`,
`subscriptionId`, `major`, `executorSha256`, `setupExecutorSha256`,
`sqlExecutorSha256`, `writerSetupSha256`, `writerSqlSha256` and
`artifactsSha256` (the clean shell launcher, recovery launcher and restart
collector). A fresh retain and the original source and loader inventory
are required before writing the exact `clean-admission-pgMAJOR.json`
bytes and launching once with enough time before the 12h16m admission
gate. Preserve those original bytes for recovery. `--observe` is
GET-only and does not start a missing command. A start receipt proves
the unit became active, not that any clean case passed.

After both source VMs have been verified on Azure, freeze the four original
physical OS disk IDs with `scripts/retire-horizondb-p2-postgresql.py --state-dir DIR
--approval FILE --approval-sha256 SHA --freeze`, before the lease ends.
Freeze rechecks the physical IDs already recorded by the worker and source
infrastructure readbacks, not just the disk resource names.
The `agefreighter-postgresql-p2-retirement-v2` approval pins `stateDir`,
`waveId`, `subscriptionId`, `executorSha256`, `preparedSha256`,
`enrollmentSha256`, `workersVerifiedSha256`, `sourcePairIntentSha256`, and
`sourceInfrastructureSha256` (keys `"17"` and `"18"`), with
`removeExactEmptySourceSubnets: true`.
This executor does **not** deallocate VMs, create snapshots, or remove
groups or writers. The scheduled guard still snapshots before retiring
the disposable groups. Guest boot failure does not invalidate the physical
disk evidence or earn qualification credit.

If both loaders were verified but source apply was **never attempted**,
use a separately reviewed `agefreighter-postgresql-p2-retirement-loaders-only-v1`
approval with the same enrollment and worker bindings, omitting both
source proof fields. The original source-submit window must have closed,
with no apply intent and exact Azure 404s for both source deployments,
source VMs, source OS disks, and writers. The complete live VM inventory
must contain only the original loader in each group. Freeze and retain
two physical OS snapshots, not four; this earns no source qualification.
A missing loader, an ambiguous source apply, or any unverified VM or
disk requires separate reconciliation instead of this branch.

After cutoff and before guard expiry, pass `--frozen-sha256 SHA
--remove-subnet 17` and then `--remove-subnet 18`. Each requires both
groups and writers to return 404, every frozen private snapshot
to match original disk resource and physical IDs, and the exact subnet
to have no consumers. An existing policy-owned subnet NSG is permitted
only at its expected retained ID and with no custom rules or foreign
consumers. No NSG, NAT or parent VNet is modified. An uncertain DELETE
can only be observed, never replayed; PG18 requires PG17's 404.
Finally, `--observe --frozen-sha256 SHA` independently checks both
subnets absent and the retained network unchanged. A change to a default
rule's ETag is accepted only for an already removed subnet's detached,
unmodified policy NSG and only when it matches the NSG's current ETag.
This bounded GET-only readback remains available after guard expiry.

The transport durably claims each loader/phase before one asynchronous
ARM PUT and polls only the exact expanded command resource. Even a new
nonce cannot retry an ambiguous submission. Only transient reads of the
same command can retry, within the original cutoff. The adapter refreshes
the subscription-scoped ARM token during long polls and never records
the credential. An unsuccessful resume observed on the exact command
persists a private receipt with the command ID, intent and script hashes,
provisioning and execution states, exit code, and any recognized diagnostic
categories. Arbitrary guest output is not retained. The receipt is not
recovery proof and never permits replay.
An approval with `restartFaults: false` permits local `--check` and clean
evidence collection or observation only; `--run` rejects it.
Neither the transport nor the successor dispatch gate was used on w04.

The bounded `scripts/horizondb-p2-postgresql-dispatch-gate.py` adapter
connects this transport to the unchanged one-shot collector. It has no
standalone CLI. Use the sealed candidate's
`scripts/run-horizondb-p2-postgresql-operator.py --check` to verify a
separately approved lane before invoking `--run`. The wave controller
still provisions and admits the lane, stages the pinned guest launcher
and collector, and supplies the **original bytes** of the clean
admission, the pinned oracle, the live guard enrollment, and the
independently pinned approval receipt. Bind the approved scope, artifact
hashes, projection and private state directory in that receipt. The
operator rejects a disabled or changed guard schedule, an outdated
scheduled result, or a projection above the approved amount.

After the clean unit is claimed, add `--wait-clean` to `--run` (or to
`--collect-clean` to stop before recovery). One bounded command waits
on the original unit until the recovery cutoff reserve. If its
submission outcome is unknown, `--observe-clean --wait-clean` reads
only that original command; it never restarts either machine. Use
`--run --clean-proof-sha256 SHA` to revalidate that exact saved proof
without submitting a new clean observer. Recovery still requires a
fresh scheduled `retain` and both marker guards.

The operator reads terminal cases, suite and exit-zero receipts as
original bytes from the exact loader. It separately reconciles the four
final graphs, atomic promotion of the replacement, the old graph's
retained backup, and the source-after digest. Only the small, sanitized
proof leaves the guest; the read does not mutate the source or writer.
Use the operator only after the clean unit has stopped and its terminal
receipt exists.

The gate rechecks all proof links on the exact loader before launching
recovery, requires both 30-second receipts, and verifies that the final
observer read still names the same durable arm. It uses one private
`0700` wave state directory; do not move or recreate it to recover from
an ambiguous request. ARM acceptance is not a pass. Call `finish()` with
the same admission, state directory, and separately pinned full P2
oracle receipt. It reads the collector's correlated Activity Log proof
and launches at most one resume within 15 minutes of the Azure `Started`
event. It writes `pg<major>-recovery-completed.json` only if the
same job, configuration and graph generation finish with target and
source-after parity and a linked exit-zero proof. A failed or ambiguous
dispatch cannot resume. The controller still owns snapshot-first
retirement.

The observer and evidence collection modes never restart a VM. Exit 2
means one of the events is not yet queryable; retry only within the
still-open resume window.
After a successful transport rehearsal and separate approval for the
exact live fault, the operator can use `--dispatch-permit FILE
--permit-sha256 SHA`. The permit binds `action` to
`Microsoft.Compute/virtualMachines/restart/action`, the exact target
`resourceId`, ARM `vmId`, original `jobId`, `leaseId`, existing
`observerName`, `leaseStartUtc`, `leaseDeadlineUtc`, and one absolute
operator-owned `0700` `stateDir` shared by all attempts for that wave.
Pin its digest independently; do not generate or use a permit for an
unapproved lane. The dispatcher reads the running target and terminal
observer from Azure, then syncs an exclusive intent before one restart
request. The accepted response binds ARM correlation to the arm digest.
Use `--dispatch-receipt FILE` on that response to query Activity Log;
it requires the matching intent and the `observerResult` preserved there,
without accepting a replacement correlation or arm. A timeout, duplicate
intent, or missing correlation is not permission to retry. Preserve the
intent and inspect Azure; stop if the exact restart cannot be proven before
the cutoff.
Stage the private JSON evidence once at
`/var/lib/agefreighter-p2/postgresql-restart-evidence.json` with owner root
and mode `0600`. Run the verified launcher with `python3 ... start resume
SHA`, using the independently collected evidence SHA. The initial unit
must have stopped. The PG17 loader must still be in the original boot and
have its linked exit-zero interruption receipt; PG18 must be in a new
boot. Both require the read-only fixture mount and restored TPM-sealed
client. PostgreSQL fixture preparation enables an ext4 mount unit bound
to the original filesystem UUID and never enables a writable boot mount.
If the mount is absent at PG18 resume, the launcher can start only that
unit after verifying the admitted fixture receipt, original restart
window, new boot, the LUN 0 filesystem, and an empty mountpoint. It
checks the exact mounted device and read-only state again before starting
the job; it refuses to replace an unexpected mount. The launcher passes
the staged evidence to the recovery test.
It must include `recoveryArmSha256`, the dispatch's `activityCorrelationId`,
and `events` from that correlation. Keep only `eventDataId`, `resourceId`,
`correlationId`, `category.value` as `category`, `operationName.value` as
`operationName`, `status.value` as `status`, `eventTimestamp`, and
`submissionTimestamp`. The runner derives the receipt from one
Administrative `Started` and one `Succeeded` event for the exact restart
action and VM, rejects an ambiguous or failed correlated restart, and
requires both events to be queryable before resuming.
Do not infer a reboot from a timed-out Run Command. For PG17 the original
worker must also record a source read failure and a failed fresh connection
to the pinned source endpoint; unrelated job, authentication, and
configuration errors do not count as a source outage. Resume requires
the expected guest boot change, the unchanged job and configuration, and
a valid checkpoint within the original time and row windows. The worker
revalidates the authorized checkpoint and 15-minute cutoff immediately
before resuming and records `recovery-resume/resume-started.json`. Initial and
resume share one three-hour deadline anchored to the persisted attempt
start; the lease also reserves a one-minute handoff, the 90-minute
source-after scan, and 15 minutes each for evidence and retirement. When the
recovered target is fully verified, the resume test automatically runs the
separate `recovery-after` source scan. Require the exit-zero
`recovery-resume/process-completed.json` and its linked
`recovery-resume/recovery-suite.json` binding the original clean suite,
worker resume, target parity, and post-recovery source evidence. Do not
mark recovery passed from target parity alone. These controls have not yet
run against the PostgreSQL Azure lanes.

## HorizonDB P2 feasibility study

The HorizonDB study keeps its preview resources separate from the established
Flexible Server topology:

- `horizondb-p2-control.parameters.json` applies the frozen P2 capacity to
  `main.bicep` in Australia East.
- `horizondb.bicep` creates the matched HorizonDB cluster and AGE parameter
  group. Its secure password must be supplied at deployment time.
- `horizondb-p2.parameters.json` freezes the reviewed 8-vCore, two-replica,
  PostgreSQL 18 candidate.
- `horizondb-private-endpoint.bicep` is deployed only after the cluster's live
  Private Link group ID and DNS zone have been read from Azure. Those preview
  values are deliberately not guessed in source control.

The study run sheet and current status are in
[`../docs/horizondb-age-p2-feasibility-plan.md`](../docs/horizondb-age-p2-feasibility-plan.md)
and
[`../results/summaries/horizondb-p2-feasibility-progress.md`](../results/summaries/horizondb-p2-feasibility-progress.md).
