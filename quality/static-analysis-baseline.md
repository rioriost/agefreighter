# AGEFreighter Static Analysis, Duplication, and Dependency Baseline

This document records the baseline results and remediation actions for **Phase 01 (Multi-Layer Static Analysis)** and **Phase 02 (Structural Duplication & Dependency Audit)** from `docs/agefreighter-quality-plan.html`.

---

## 1. Multi-Layer Static Analysis Baseline (Phase 01)

### 1.1 Go Toolchain (`golangci-lint` v2 + AST/Types Architecture Gate)

- **Configuration**: `.golangci.yml` (v2)
- **Enabled Analyzers**:
  - `govet`
  - `staticcheck`
  - `errcheck` (`check-blank: false`, `exclude-functions: fmt.Fprint*`)
  - `ineffassign`
  - `unused`
  - `dupl` (`threshold: 150`)
  - `depguard` (enforces `cmd/agefreighter` isolation from `internal/tools` and `production-simulation`, and `internal/runner` isolation from `internal/cli` and `internal/app`)
- **Custom AST / Control-Flow Invariant Gate**: `internal/architecture/static_quality_test.go` (`TestProductionGoASTQualityInvariants`)
  - Forbids empty error branches (`if err != nil {}`) in `cmd/`, `internal/`, and `pkg/`.
  - Forbids direct `panic(...)` calls in production packages.
  - Forbids importing `testing`, `testing/quick`, or `net/http/httptest` in production files.
  - Forbids discarding error returns (`_ = ...`) from critical persistence/commit calls (`replaceJSON`, `writeNew`, `writeNewJSON`, `Rename`, `Commit`, `Sync`).

#### Findings Remediated in Go

| Category | Location | Issue Detected | Resolution |
| --- | --- | --- | --- |
| Dead struct fields (`unused`) | `internal/app/profile.go` | `profileExecution.inputBytes` and `inputBytesKnown` were never read | Removed dead fields |
| Dead function (`unused`) | `internal/source/cosmos/mapping.go` | `compileProperties` wrapper was unused | Removed unused function |
| Unreachable `panic` (`AST gate`) | `internal/source/cosmos/resume.go` | `formatResumeToken` contained an unreachable `if err != nil { panic(...) }` branch on a flat builtin struct | Removed unreachable `panic` branch |
| Deprecated API (`SA1019`) | `internal/observability/observability.go` | Deprecated `trace.NewNoopTracerProvider()` | Replaced with `noop.NewTracerProvider()` |
| Deprecated API (`SA1019`) | `internal/source/neo4j/client.go`, `iterator_test.go`, `integration_test.go` | Deprecated `neodriver.NewDriverWithContext` and `Value.Emit()` | Replaced with `neodriver.NewDriver` and `Value.String()` |
| Nil context (`SA1012`) | `internal/source/neo4j/client.go`, `iterator.go`, `internal/source/postgres/fingerprint.go` | Passed `nil` context to `safeError` / `initializationFailure` | Passed active `ctx` or `context.Background()` |
| Unchecked error (`errcheck`) | `internal/app/inventory.go`, `inventory_csv.go`, `internal/source/postgres/reader.go`, `production-simulation/internal/fixture/generate.go` | Unchecked `closeSource()`, `rows.Close()`, and `writer.Flush()` | Explicitly propagated or ignored cleanup close where prior error takes precedence |
| Duplicate test code (`dupl`) | `internal/app/app_test.go`, `internal/source/cosmos/iterator_test.go` | Cloned test helpers across constraint and ordering tests | Extracted `assertCreateConstraintValidationFailure` and `assertOrderedThreeVertices` |

**Current Status**: `golangci-lint run ./...` -> **0 issues**; `go test ./internal/architecture/...` -> **PASS**.

---

### 1.2 TypeScript / VS Code Extension (`eslint` + `typescript-eslint` + `CodeQL`)

- **Configuration**: `extensions/vscode/eslint.config.mjs`
- **Key Rules Enabled**:
  - `@typescript-eslint/no-floating-promises`: `error`
  - `@typescript-eslint/no-misused-promises`: `error`
  - `@typescript-eslint/await-thenable`: `error`
  - `no-empty`: `error` (`allowEmptyCatch: false`)
  - `no-restricted-imports`: `error` (prevents `src/core/**` from importing `vscode` or test modules, and prevents production files from importing `src/test/**`)
- **CodeQL**: `.github/workflows/codeql.yml` updated to analyze both `go` (`autobuild`) and `javascript-typescript` (`none`).

#### Findings Remediated in TypeScript

| Category | Location | Issue Detected | Resolution |
| --- | --- | --- | --- |
| Empty catch block (`no-empty`) | `extensions/vscode/src/core/process.ts` | Empty `catch {}` around child process kill on cancellation/timeout | Added explicit best-effort termination comment explaining why exited-process errors are non-fatal |
| Unused assignment (`no-useless-assignment`) | `extensions/vscode/src/core/runnerReport.ts` | Redundant initializer `let detail = ''` before `try/catch` assignment | Assigned via helper return from `try/catch` |
| Mutation style (`prefer-const`) | `extensions/vscode/src/runnerExecutionPanel.ts` | `let timer` never reassigned | Changed to `const timer` |
| Unnecessary regex escape (`no-useless-escape`) | `extensions/vscode/src/test/unit/runnerUsability.test.ts` | Unnecessary `\/` inside character class | Simplified regex character class |

**Current Status**: `(cd extensions/vscode && npm run lint)` -> **0 errors, 0 warnings**.

---

## 2. Structural Duplication & Dependency Audit (Phase 02)

### 2.1 Dead Code & Module Boundary Verification (`knip` & `dependency-cruiser`)

- **`knip`** (`extensions/vscode/knip.json`):
  - Scans `src/**/*.ts` against extension entrypoints, guided workflow modules, core runner modules, and test harnesses.
  - Result: **0 unused files, 0 unused dependencies, 0 unlisted dependencies, 0 unused exports**.
- **`dependency-cruiser`** (`extensions/vscode/.dependency-cruiser.cjs`):
  - Verified **212 modules** and **593 dependencies**.
  - Rules enforced:
    1. `no-circular` (runtime module dependency cycles forbidden)
    2. `core-no-vscode` (`src/core/**` remains pure and independent of the `vscode` runtime API)
    3. `core-no-runtime-guided` (`src/core/**` does not depend on `src/guided/**` at runtime)
    4. `prod-no-test` (production modules under `src/` never import `src/test/**`)
  - Result: **0 dependency violations**.

### 2.2 Dependency Vulnerability & Hygiene Audit

- **Go (`go.mod` / `go.sum`)**:
  - `go mod verify` -> `all modules verified`.
  - Direct dependencies limited to essential runtime/driver/telemetry packages (`pgx/v5`, `neo4j-go-driver/v5`, `azcosmos`, `azidentity`, `azblob`, `cobra`, `otel`, `yaml.v3`).
  - Remediated `GO-2026-7051` (`golang.org/x/net` upgraded from `v0.60.0` to `v0.64.0`); `govulncheck ./...` reports **No vulnerabilities found**.
- **VS Code Extension (`extensions/vscode/package.json`)**:
  - Runtime `dependencies` limited to 2 packages: `@azure/storage-blob` (`12.33.0`) and `@microsoft/vscode-azext-azureauth` (`^5.1.1`).
  - Transitive advisory remediation: `@stryker-mutator/core` pulled `typed-rest-client` with `qs@6.15.1`; added `"qs": "^6.17.1"` to `overrides`.
  - Result: `npm audit` / OSV.dev scan reports **0 vulnerabilities** across all 554 lockfile packages.

### 2.3 Structural Duplication Analysis (`jscpd`)

- **Configuration**: `.jscpd.json` (`minLines: 10`, `minTokens: 80`, `threshold: 2%`).
- **Repository-Wide Summary**:
  - **TypeScript (`extensions/vscode/src`)**: 75 files analyzed, **0 clones (0.00% duplication)**.
  - **Overall Repository (`go`, `typescript`, `javascript`, `python`, `bash`)**: **1.40% duplicated lines** (below the 2.0% threshold gate).

#### Classification of Detected Clone Families

| Clone Family | Representative Files | Classification | Rationale / Action Taken |
| --- | --- | --- | --- |
| Runner CLI command & scrubbed environment builder | `internal/runner/manager.go` <-> `internal/runner/migration.go` | **Unnecessary Duplication (Refactored)** | Consolidated into `Manager.newBoundedCommand(ctx, dir, secrets, args)` in `internal/runner/manager.go` so environment scrubbing (`PATH`, `LANG`, `HOME`, sorted secrets) and `boundedOutput` limits have a single source of truth. |
| Test assertion blocks for constraint & vertex ordering | `internal/app/app_test.go`, `internal/source/cosmos/iterator_test.go` | **Unnecessary Duplication (Refactored)** | Consolidated into parameterized test helpers (`assertCreateConstraintValidationFailure`, `assertOrderedThreeVertices`). |
| Source adapter iterator & mapping state machines | `internal/source/neo4j/{iterator,mapping,fingerprint}.go` <-> `internal/source/postgres/{iterator,mapping,fingerprint}.go` <-> `internal/source/cosmos/iterator.go` | **Necessary Duplication (Architectural Boundary)** | `internal/architecture/dependencies_test.go` enforces strict isolation between `neo4j`, `postgres`, `cosmos`, and `csv` source packages so driver types and source-specific resume tokens never couple across adapters. |
| Target engine load sinks (`age` vs `pggraph`) | `internal/age/load_sink.go`, `internal/app/app.go` <-> `internal/pggraph/load_sink.go`, `internal/app/pggraph.go` | **Necessary Duplication (Architectural Boundary)** | Apache AGE (`ag_catalog`) and HorizonDB (`pg_graph`) have distinct catalog schemas, SQL grammars, and transaction lifecycles isolated into separate packages. |
| CLI binary signal entrypoints | `cmd/agefreighter/main.go` <-> `cmd/agefreighter-tools/main.go` | **Acceptable Duplication** | Separate `main` packages; `cmd/agefreighter` is forbidden from importing `internal/tools` by `TestDependencyBoundaries`. |
| Metadata store read queries & schema checks | `internal/meta/{job,read,schema}.go` | **Acceptable Duplication** | Explicit per-table SQL scan loops (`pgx.Rows`) for job, generation, and checkpoint records where reflection/generics would obscure SQL column ordering. |
| Qualification harness scripts | `production-simulation/vscode-e2e/scripts/*_v2.py` <-> `*_v4.py`, `start-p2-*` <-> `start-p3-*` | **Acceptable Duplication** | Historical wave-specific qualification scripts preserved as immutable evidence for P2/P3/B06 runs. |

### 2.4 Review of TypeScript `src/core/runner*.ts` Control Structures

We audited `runnerLifecycle.ts`, `runnerExecution.ts`, `runnerResume.ts`, `runnerReceipts.ts`, `runnerStorageLifecycle.ts`, and `runnerTargetPreflight.ts`:
- **Already Shared Core Primitives (Retained)**:
  - `runner.ts`: Record persistence (`readRunnerRecord`, `writeRunnerRecord`), UUID/identifier validation (`isUuid`, `isSafeIdentifier`), and path resolution.
  - `runnerArm.ts`: ARM polling, VM run-command invocation, and Azure REST error sanitization.
  - `runnerGuest.ts`: Guest command payload construction, base64 encoding, and guest status parsing.
  - `runnerReport.ts`: Redacted report decoding and schema verification.
- **Intentionally Separated Workflow Boundaries (Retained as Necessary Separation)**:
  - `runnerExecution.ts` vs `runnerResume.ts`: Initial migration (`migrate-source`) and resume (`inspect-resume` -> `resume-migration`) have distinct precondition gates (`targetPreflight` vs `resumeInspection`) and distinct lease/operation state transitions (`RunnerRecord.execution` vs `RunnerRecord.resume`). Merging them would weaken the fail-closed precondition invariants modeled in `formal/tla/Runner.tla`.
  - `runnerReceipts.ts` vs `runnerStorageLifecycle.ts`: Receipt verification checks cryptographic digests (`sha256Hex`) before allowing any destructive action, whereas storage lifecycle manages Azure Blob/Storage Account teardown after terminal evidence is recorded.

---

## 3. Contract, Property-Based, Metamorphic, and Mutation Testing (Phase 03)

- **CLI–Extension Contract Synchronization (`internal/architecture/contract_sync_test.go`)**:
  - Verifies exact synchronization between `internal/runner/protocol.go` (`Request.Action` switch) and `extensions/vscode/src/core/runnerGuest.ts` (`GuestCommand["action"]`).
  - Verifies exact synchronization between `internal/runner/readiness.go` (`Capabilities`) and the VS Code extension's capability gates.
  - Verifies fail-closed rejection on unknown JSON fields, trailing tokens, unsupported schema versions, and secrets on read-only actions.
- **Property-Based & Metamorphic Testing**:
  - Go: `pkg/model/property_metamorphic_test.go` (key-order canonicalization, non-empty string round-trip, NaN/Inf fail-closed rejection) and `internal/pggraph/digest_property_test.go` (`canonicalJSON`, `vertexRecordDigest`, `edgeRecordDigest` permutation invariance and endpoint sensitivity).
  - TypeScript (`fast-check`): `extensions/vscode/src/test/unit/runnerProperty.test.ts` (`verifyReportBytes` tamper detection, `redactText`/`redactForModel` secret scrubbing and idempotence, `validateJobId` path-traversal rejection, `escapeHTML` injection prevention).
- **Mutation Testing (`extensions/vscode/stryker.config.mjs`)**:
  - Target modules: `src/core/operations.ts`, `src/core/report.ts`, `src/core/security.ts`.
  - Result: **96.74% mutation score** (208/215 mutants killed; `operations.ts` 99.22%, `report.ts` 100.00%, `security.ts` 91.67%; configured break threshold: 75%).

---

## 4. Formal Verification (TLA+) & Spec-to-Code Traceability (Phase 04)

- **TLA+ Specification (`formal/tla/Runner.tla`, `formal/tla/Runner.cfg`)**:
  - Models the Azure Linux runner and migration lifecycle, including `ProvisionRunner`, `RebootRunner`, `DispatchAssess`, `DispatchMigrate`, `StartWorkerAcquireLease`, `RejectStaleBootSubmittedOp`, `CompleteWorkerWithSealedReport`, `FailWorkerReleaseLease`, `InspectResumeVerify`, `DispatchResume`, `VerifyReceipts`, `DeleteStorageAfterReceipts`, and `TerminateRunnerAfterReceipts`.
  - Verified with TLC (`make tla-check`): **1,142 states generated, 561 distinct states found, depth 13, 0 errors**.
  - Verified Invariants:
    1. `TypeOK`
    2. `SingleActiveLease`
    3. `BootBindingPreserved`
    4. `ResumeRequiresVerifiedInspection`
    5. `ReceiptVerifiedBeforeTeardown`
    6. `TerminalEvidenceImmutable`
- **Spec-to-Code Traceability (`quality/transition-map.json`, `internal/architecture/tla_traceability_test.go`)**:
  - `TestTLASpecToCodeTraceability` automatically verifies that every TLA+ action and invariant in `formal/tla/Runner.tla` and `formal/tla/Runner.cfg` is mapped in `quality/transition-map.json` and resolves to existing Go/TypeScript implementation symbols and unit tests.

