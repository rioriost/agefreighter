//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2PostgresMigrationEnv  = "AGEFREIGHTER_HORIZON_P2_POSTGRES_MIGRATION_ADMISSION"
	p2PostgresWorkerEnv     = "AGEFREIGHTER_HORIZON_P2_POSTGRES_WORKER"
	p2PostgresResultDir     = p2CSVEvidenceDir + "/postgresql-results"
	p2PostgresRecoveryDSN   = "/dev/shm/agefreighter-p2-postgresql-target/target.dsn"
	p2PostgresTargetReceipt = p2PostgresResultDir + "/clean-cases.json"
	p2PostgresSuiteReceipt  = p2PostgresResultDir + "/clean-suite.json"
	p2PostgresSetupReserve  = 15 * time.Minute
	p2PostgresSourceHandoff = time.Minute
	p2PostgresDigestRetry   = time.Minute
)

type p2PostgresCleanReceipt struct {
	Active   int64     `json:"activeGeneration"`
	Source   string    `json:"sourceBeforeSha256"`
	Modes    []string  `json:"modes"`
	Finished time.Time `json:"finishedAtUtc"`
}

func (r p2PostgresCleanReceipt) validate(a p2PostgresMigrationAdmission) error {
	if r.Active <= 0 || r.Source != a.Before || !r.Finished.After(a.WriterReady) ||
		r.Finished.After(p2PostgresTargetDeadline(a.Deadline)) ||
		!slices.Equal(r.Modes, []string{"create", "replace", "append", "upsert"}) {
		return errors.New("require all four verified PostgreSQL target cases within the clean window")
	}
	return nil
}

type p2PostgresCleanSuiteReceipt struct {
	TargetClean string    `json:"targetCleanSha256"`
	SourceAfter string    `json:"sourceAfterSha256"`
	Finished    time.Time `json:"finishedAtUtc"`
}

func (r p2PostgresCleanSuiteReceipt) validate(a p2PostgresMigrationAdmission, target p2PostgresCleanReceipt, targetSHA, afterSHA string, now time.Time) error {
	if err := target.validate(a); err != nil {
		return err
	}
	if !p1SHA.MatchString(r.TargetClean) || !p1SHA.MatchString(r.SourceAfter) ||
		r.TargetClean != targetSHA || r.SourceAfter != afterSHA ||
		!r.Finished.After(target.Finished) || r.Finished.After(now) ||
		r.Finished.After(a.Deadline.Add(-p2PostgresRetirementMargin-p2PostgresEvidenceMargin)) {
		return errors.New("require the terminal PostgreSQL clean suite receipt bound to both target and source-after proofs")
	}
	return nil
}

type p2PostgresMigrationAdmission struct {
	p2PostgresSourceAdmission
	Subscription string    `json:"subscriptionId"`
	Lease        string    `json:"leaseId"`
	Identity     string    `json:"identityClientId"`
	Host         string    `json:"writerHost"`
	WriterReady  time.Time `json:"writerReadyAtUtc"`
	Before       string    `json:"sourceBeforeSha256"`
	Fixture      string    `json:"fixtureReceiptSha256"`
	DeltaTool    string    `json:"portableDeltaExecutableSha256"`
	Executable   string    `json:"executableSha256"`
}

func (a p2PostgresMigrationAdmission) database() string {
	return fmt.Sprintf("hs_p2_%s_postgresql_pg%d", strings.ReplaceAll(a.waveID(), "-", "_"), a.Major)
}

func (a p2PostgresMigrationAdmission) groupID() string {
	return fmt.Sprintf("/subscriptions/%s/resourceGroups/rg-agefreighter-horizon-p2-%s-postgresql-pg%d", a.Subscription, a.waveID(), a.Major)
}

func (a p2PostgresMigrationAdmission) writerID() string {
	return a.groupID() + "/providers/" + p1MetricsProvider + "/" + a.worker()
}

func (a p2PostgresMigrationAdmission) graph(c p1Case) string {
	if c.recovery {
		return a.database() + "_recovery"
	}
	return a.database()
}

func (a p2PostgresMigrationAdmission) validate(host string, now time.Time) error {
	if err := a.p2PostgresSourceAdmission.validate(host, now); err != nil {
		return err
	}
	if !p1UUIDPattern.MatchString(a.Subscription) || !p1UUIDPattern.MatchString(a.Lease) ||
		!p1UUIDPattern.MatchString(a.Identity) || !p1SHA.MatchString(a.Before) ||
		!p1SHA.MatchString(a.Fixture) || !p1SHA.MatchString(a.DeltaTool) || !p1SHA.MatchString(a.Executable) ||
		!regexp.MustCompile(`^`+a.worker()+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(a.Host) {
		return errors.New("require the independently admitted PostgreSQL source proof, writer, and lease receipts")
	}
	if !a.WriterReady.Before(now) || a.WriterReady.Before(a.Deadline.Add(-16*time.Hour)) {
		return errors.New("writer readiness is outside the original P2 PostgreSQL lease")
	}
	return nil
}

func readP2PostgresMigrationAdmission(t *testing.T) p2PostgresMigrationAdmission {
	t.Helper()
	var a p2PostgresMigrationAdmission
	p1ReadJSON(t, os.Getenv(p2PostgresMigrationEnv), &a)
	host, err := os.Hostname()
	if err != nil || runtime.GOOS != "linux" || os.Geteuid() != 0 {
		t.Fatal("require the dedicated Linux PostgreSQL migration worker")
	}
	if err := a.validate(host, time.Now()); err != nil {
		t.Fatal(err)
	}
	executable, err := os.Executable()
	a.verifyBundle(t)
	if err != nil || p1FileSHA(t, executable) != a.Executable || p1FileSHA(t, p2PostgresSourceBefore) != a.Before ||
		p1FileSHA(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json")) != a.Fixture {
		t.Fatal("worker, read-only source proof, or fixture differs from its admission")
	}
	var before p2PostgresSourceEvidence
	p1ReadJSON(t, p2PostgresSourceBefore, &before)
	dsn, err := os.ReadFile(p2PostgresReader)
	pin, pinErr := os.ReadFile(filepath.Join(p2PostgresTrustDir, "source-pin.txt"))
	fields := strings.Fields(string(pin))
	if err != nil || string(dsn) != a.readerDSN() || pinErr != nil || len(fields) != 3 ||
		fields[0] != fmt.Sprintf("pg%d", a.Major) || fields[1] != a.Bundle || fields[2] != before.Certificate ||
		before.Bundle != a.Bundle || before.ReaderDSN != p1FileSHA(t, p2PostgresReader) ||
		!p1SHA.MatchString(before.Certificate) || len(before.Datasets) != len(p2CSVRoots) {
		t.Fatal("restored source credential differs from the verified first source read")
	}
	for _, name := range p1FixtureOrder {
		m, ok := before.Datasets[name]
		rows := int64(p2CSVDeltaRows)
		if name == "base" {
			rows = p2CSVBaseRows
		}
		if !ok || m.Source != "postgresql" || m.FixtureRoot != p2CSVRoots[name].raw ||
			m.RecordCount != rows || (name == "base" && m.RootSHA256 != p2CSVRoots[name].canonical) || len(m.Leaves) == 0 {
			t.Fatalf("source proof does not cover the complete %s schema", name)
		}
	}
	return a
}

func p2PostgresJob(a p2PostgresMigrationAdmission, c p1Case, export portable.Manifest, secret string) config.LoadJob {
	job := tinyJob(export, "", "postgresql", a.Major)
	source := p2PostgresConnector(export, c.dataset, a.Major)
	job.Source.PostgreSQL = &source
	job.Metadata.Name = a.worker() + "-" + c.name
	job.Target.Mode, job.Target.Graph = c.mode, a.graph(c)
	job.Target.Connection = config.SecretRef{File: secret}
	job.Runtime.BatchRows, job.Runtime.BatchBytes, job.Runtime.MaxTargetConnections = 20_000, 64<<20, 4
	return job
}

func p2PostgresTargetDeadline(leaseDeadline time.Time) time.Time {
	return p2PostgresSourceAfterStartBy(leaseDeadline).Add(-p2PostgresSourceHandoff)
}

func p2OrdinaryCleanCases() ([]p1Case, time.Duration) {
	cases := slices.DeleteFunc(p2CSVCases(), func(c p1Case) bool { return c.recovery })
	var bound time.Duration
	for _, c := range cases {
		bound += c.bound
	}
	return cases, bound
}

func p2PostgresTargetWindow(now, leaseDeadline time.Time, caseBudget time.Duration) (targetDeadline, setupDeadline time.Time, err error) {
	targetDeadline = p2PostgresTargetDeadline(leaseDeadline)
	setupDeadline = targetDeadline.Add(-caseBudget)
	if now.Add(p2PostgresSetupReserve).After(setupDeadline) {
		return time.Time{}, time.Time{}, errors.New("insufficient remaining lease for PostgreSQL setup, all four clean cases, and source-after verification")
	}
	return targetDeadline, setupDeadline, nil
}

func TestHorizonDBP2PostgreSQLMigrateClean(t *testing.T) {
	if os.Getenv(p2PostgresMigrationEnv) == "" || os.Getenv(p2PostgresWorkerEnv) != "" {
		t.Skip("explicit P2 PostgreSQL migration lease required")
	}
	a := readP2PostgresMigrationAdmission(t)
	cases, bound := p2OrdinaryCleanCases()
	targetDeadline, setupDeadline, err := p2PostgresTargetWindow(time.Now(), a.Deadline, bound)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(p2PostgresResultDir, 0700); err != nil {
		t.Fatal(err)
	}
	writeTinyJSON(t, filepath.Join(p2PostgresResultDir, "admission.json"), a)
	var clean p2PostgresCleanReceipt
	if !t.Run("target", func(t *testing.T) {
		clean = runP2PostgresCleanTarget(t, a, cases, targetDeadline, setupDeadline)
	}) {
		t.Fatal("PostgreSQL target clean phase failed")
	}
	clean.Finished = time.Now().UTC()
	if err := clean.validate(a); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, p2PostgresTargetReceipt, clean)

	deadline, err := p2PostgresSourceAfterDeadline(time.Now(), a.Deadline)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	verifyP2PostgresSource(t, ctx, a.p2PostgresSourceAdmission, "after", a.Before)
	targetSHA, afterSHA := p1FileSHA(t, p2PostgresTargetReceipt), p1FileSHA(t, p2PostgresSourceAfter)
	suite := p2PostgresCleanSuiteReceipt{TargetClean: targetSHA, SourceAfter: afterSHA, Finished: time.Now().UTC()}
	if err := ctx.Err(); err != nil {
		t.Fatalf("PostgreSQL clean suite did not finish within the source-after window: %v", err)
	}
	if err := suite.validate(a, clean, targetSHA, afterSHA, suite.Finished); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, p2PostgresSuiteReceipt, suite)
}

func runP2PostgresCleanTarget(t *testing.T, a p2PostgresMigrationAdmission, cases []p1Case, targetDeadline, setupDeadline time.Time) p2PostgresCleanReceipt {
	t.Helper()
	target := p2CleanTarget{
		worker: a.worker(), host: a.Host, writer: a.writerID(), database: a.database(), identity: a.Identity,
		output: p2PostgresResultDir, selector: "^TestHorizonDBP2PostgreSQLMigrationWorker$", workerEnv: p2PostgresWorkerEnv,
		major: a.Major, deadline: a.Deadline, writerReady: a.WriterReady,
	}
	clean := runP2CleanTarget(t, target, cases, targetDeadline, setupDeadline,
		func(context.Context) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
			return loadP2FixtureEvidence(t, a.WriterReady, a.Deadline, a.DeltaTool)
		},
		func(c p1Case, export portable.Manifest, secret string) config.LoadJob {
			return p2PostgresJob(a, c, export, secret)
		})
	return p2PostgresCleanReceipt{Active: clean.active, Modes: clean.modes, Source: a.Before}
}

type p2CleanTarget struct {
	worker, host, writer, database, identity string
	output, selector, workerEnv              string
	cosmosAccount                            string
	gremlin                                  bool
	major                                    int
	processFaultCeilingPercent               int64
	targetConnectivityFault                  bool
	cosmosSourceFault                        *p2CosmosSourceProxy
	sourceFault                              *p2Neo4jSourceFault
	deadline, writerReady                    time.Time
}

type p2CleanOutcome struct {
	active     int64
	modes      []string
	recoveryID string
}

func createP2TargetDatabase(t *testing.T, ctx context.Context, cancel context.CancelFunc, a p1Admission,
	target p2CleanTarget, admin string,
) {
	t.Helper()
	defer startHorizonCredentials(t, ctx, cancel, a, "postgres", target.worker, admin)()
	conn := connectP1(t, ctx, admin, target.host)
	defer conn.Close(context.Background())
	probe, stop := context.WithTimeout(ctx, 90*time.Second)
	valid := p2WriterContract(t, probe, conn, target.major, target.worker, "postgres")
	stop()
	if !valid {
		t.Fatal("maintenance session differs from the admitted P2 lane's writer")
	}
	// DDL can outlast the readiness probe; do not retry an ambiguous create.
	if _, err := conn.Exec(ctx, "CREATE DATABASE "+pgx.Identifier{target.database}.Sanitize()+" TEMPLATE template0"); err != nil {
		p1DatabaseFailure(t, "create fresh P2 run database", err)
	}
}

func initializeP2TargetDatabase(t *testing.T, ctx context.Context, target p2CleanTarget, secret string) (string, string) {
	t.Helper()
	conn := connectP1(t, ctx, secret, target.host)
	defer conn.Close(context.Background())
	if !p2WriterContract(t, ctx, conn, target.major, target.worker, target.database) {
		t.Fatal("fresh database is outside the admitted writer")
	}
	if _, err := conn.Exec(ctx, "CREATE EXTENSION age"); err != nil {
		p1DatabaseFailure(t, "install AGE in the fresh database", err)
	}
	var postgres, ageVersion string
	var empty bool
	if err := conn.QueryRow(ctx, `SELECT version(), (SELECT extversion FROM pg_extension WHERE extname='age'),
		to_regnamespace('agefreighter_meta') IS NULL AND NOT EXISTS (SELECT 1 FROM ag_catalog.ag_graph)`).Scan(&postgres, &ageVersion, &empty); err != nil {
		p1DatabaseFailure(t, "P2 writer SQL admission", err)
	}
	if !empty || !strings.HasPrefix(ageVersion, "1.8.") {
		t.Fatalf("P2 requires the exact fresh PG%d/AGE 1.8 environment", target.major)
	}
	return postgres, ageVersion
}

func runP2CleanTarget(t *testing.T, target p2CleanTarget, cases []p1Case, targetDeadline, setupDeadline time.Time,
	fixture func(context.Context) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest),
	jobFor func(p1Case, portable.Manifest, string) config.LoadJob,
) p2CleanOutcome {
	t.Helper()
	ctx, cancel := context.WithDeadline(t.Context(), targetDeadline)
	defer cancel()
	setup, finishSetup := context.WithDeadline(ctx, setupDeadline)
	defer finishSetup()
	paths, exports, oracles := fixture(setup)
	if err := setup.Err(); err != nil {
		t.Fatalf("P2 fixture admission left insufficient time for all clean cases: %v", err)
	}
	legacy := p1Admission{Host: target.host, Deadline: target.deadline, IdentityClientID: target.identity, WriterReadyAt: target.writerReady,
		FixtureDir: p2CSVFixtureDir, Output: target.output, TokenValidThroughLease: true}
	var started time.Time
	stopMonitor := startHorizonTelemetry(t, ctx, cancel, legacy, target.worker, target.writer, target.identity, p2CSVStorageLimit, false, 8*time.Minute)
	defer func() { stopMonitor(started) }()
	if target.cosmosAccount != "" {
		stopSource := startP1CosmosTelemetry(t, ctx, cancel, target.cosmosAccount, target.output)
		defer func() { stopSource(!started.IsZero()) }()
	}

	secretDir := p1SecretDir(t)
	createP2TargetDatabase(t, setup, cancel, legacy, target, filepath.Join(secretDir, "postgres.dsn"))
	if err := os.Rename(filepath.Join(target.output, "credential-validity.json"),
		filepath.Join(target.output, "maintenance-credential-validity.json")); err != nil {
		t.Fatal(err)
	}
	secret := filepath.Join(secretDir, "target.dsn")
	defer startHorizonCredentials(t, ctx, cancel, legacy, target.database, target.worker, secret)()
	pg, ageVersion := initializeP2TargetDatabase(t, setup, target, secret)
	finishSetup()
	var clean p2CleanOutcome
	var createID string
	started = time.Now()
	remaining := targetDeadline.Sub(setupDeadline)
	for _, c := range cases {
		if !t.Run(c.name, func(t *testing.T) {
			if time.Until(targetDeadline) < remaining {
				t.Fatal("remaining target cases do not fit before the source-after reserve")
			}
			caseCtx, stop := context.WithTimeout(ctx, c.bound)
			defer stop()
			conn := connectP1(t, caseCtx, secret, target.host)
			defer conn.Close(context.Background())
			output := target.output
			job := jobFor(c, exports[c.dataset], secret)
			path, id := filepath.Join(output, c.name+".json"), horizonModeJobID(t)
			writeTinyJSON(t, path, job)
			writeTinyJSON(t, filepath.Join(output, c.name+"-identity.json"), map[string]string{"jobId": id, "mode": c.name})
			controls := horizonCSVControls{liveRSS: true}
			var observer *p2CSVReplaceObserver
			if c.mode == config.LoadReplace {
				observer = newP2CSVReplaceObserver(t, caseCtx, conn, job.Target.Graph, id, clean.active)
				controls.observe = observer.sample
			}
			caseStarted := time.Now().UTC()
			if c.recovery {
				if target.sourceFault != nil && target.cosmosSourceFault == nil && !target.targetConnectivityFault && target.processFaultCeilingPercent == 0 {
					controls.sourceFault = target.sourceFault
				} else if target.sourceFault == nil && target.cosmosSourceFault != nil && !target.targetConnectivityFault && target.processFaultCeilingPercent == 0 {
					controls.cosmosSource = target.cosmosSourceFault
				} else if target.sourceFault == nil && target.cosmosSourceFault == nil && target.targetConnectivityFault && target.processFaultCeilingPercent == 0 {
					controls.network = newP2CSVProxy(t, caseCtx, target.host, output)
				} else if target.sourceFault == nil && target.cosmosSourceFault == nil && !target.targetConnectivityFault && target.processFaultCeilingPercent > 25 &&
					target.processFaultCeilingPercent <= 50 {
					controls.faultCeilingPercent = target.processFaultCeilingPercent
				} else {
					t.Fatal("require one reviewed fault window before starting a recovery child")
				}
				controls.recoveredAt = new(time.Time)
			}
			run := func(resume bool, previous meta.Job) meta.Job {
				env := []string{target.workerEnv + "=" + c.name, "AGEFREIGHTER_HORIZON_P2_JOB_ID=" + id}
				if c.recovery {
					env = append(env, fmt.Sprintf("AGEFREIGHTER_HORIZON_P2_RESUME=%t", resume))
				}
				return runHorizonCSVProcess(t, caseCtx, conn, output, c, path, id, resume, previous,
					target.selector, env, controls)
			}
			before := run(false, meta.Job{})
			if c.recovery {
				run(true, before)
				clean.recoveryID = id
			}
			var result app.LoadResult
			p1ReadJSON(t, filepath.Join(output, c.name+"-load.json"), &result)
			stored, err := app.Verify(caseCtx, path, id)
			if err != nil {
				p1DatabaseFailure(t, "built-in target verification", err)
			}
			faultMin, faultMax := controls.faultWindow(c.rows)
			if err := validateHorizonCommit(c, id, clean.active, before, stored, result, faultMin, faultMax); err != nil {
				t.Fatal(err)
			}
			if target.cosmosAccount != "" {
				usage := result.SourceTelemetry
				if usage == nil || usage.Connector != "cosmos-nosql" || usage.Pages < 1 ||
					usage.RequestCharge <= 0 || math.IsNaN(usage.RequestCharge) || math.IsInf(usage.RequestCharge, 0) ||
					usage.ThrottledRequests < 0 {
					t.Fatal("Cosmos loader did not report request units, query pages and throttling")
				}
			}
			measureP2CSVBatchLatency(t, caseCtx, conn, output, c, id)
			if c.name == "create" {
				createID = id
			}
			if observer != nil {
				observer.verifyPromotion(t, caseCtx, output, stored)
			}
			actual := verifyP2CleanDigest(t, caseCtx, secret, "independent canonical verification", p1Scenario(paths, c.digest), id, target.gremlin)
			want := oracles[c.digest]
			if want.RecordCount != c.finalRows {
				t.Fatal("case row total differs from its admitted oracle")
			}
			comparison, err := compareP1Target(target.gremlin, want, actual)
			writeTinyJSON(t, filepath.Join(output, c.name+"-verification.json"), map[string]any{
				"jobId": id, "mode": c.name, "candidate": p2CSVCommit, "postgresql": pg, "age": ageVersion,
				"expected": want, "actual": actual, "comparison": comparison, "generation": stored.GraphGenerationID,
				"startedAtUtc": caseStarted, "verifiedAtUtc": time.Now().UTC(), "committedRows": stored.CommittedRows})
			if err != nil {
				t.Fatal(err)
			}
			if observer != nil {
				backup := verifyP2CleanDigest(t, caseCtx, secret, "independent retained backup verification",
					p1Scenario(paths, "base"), createID, target.gremlin)
				observer.verifyBackup(t, output, backup, want, target.gremlin)
			}
			if err := caseCtx.Err(); err != nil {
				t.Fatalf("P2 target case exceeded its verification window: %v", err)
			}
			clean.active = stored.GraphGenerationID
			clean.modes = append(clean.modes, c.name)
		}) {
			t.Fatal("P2 stopped after a failed clean case")
		}
		remaining -= c.bound
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("P2 target clean phase did not finish within its window: %v", err)
	}
	return clean
}

func verifyP2CleanDigest(t *testing.T, ctx context.Context, secret, step string, scenario rangedigest.Scenario, jobID string, gremlin bool) rangedigest.Manifest {
	t.Helper()
	result, err := retryP2PostgresDigest(ctx, p2PostgresDigestRetry, func() (rangedigest.Manifest, error) {
		dsn, err := os.ReadFile(secret)
		if err != nil {
			return rangedigest.Manifest{}, errors.New("private writer connection is unavailable")
		}
		return rangedigest.ScaleScenarioTargetManifest(ctx, string(dsn), scenario, jobID, 100_000, gremlin)
	}, func() {
		t.Logf("%s interrupted by SQLSTATE 57P01; allowing one new read-only snapshot for job %s", step, jobID)
	})
	if err != nil {
		p1DatabaseFailure(t, step, err)
	}
	return result
}

func retryP2PostgresDigest(ctx context.Context, delay time.Duration, read func() (rangedigest.Manifest, error),
	onDisconnect func(),
) (rangedigest.Manifest, error) {
	result, err := read()
	var pgErr *pgconn.PgError
	if !errors.As(err, &pgErr) || pgErr.Code != "57P01" {
		return result, err
	}
	onDisconnect()
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return rangedigest.Manifest{}, ctx.Err()
	case <-timer.C:
		if err := ctx.Err(); err != nil {
			return rangedigest.Manifest{}, err
		}
	}
	return read()
}

func TestHorizonDBP2PostgreSQLDigestRetry(t *testing.T) {
	shutdown := fmt.Errorf("scale edge: %w", &pgconn.PgError{Code: "57P01"})
	mismatch := errors.New("physical row count differs from expected")
	noRetry := &pgconn.PgError{Code: "57014"}
	for _, tc := range []struct {
		name        string
		first, next error
		cancel      bool
		wantErr     error
		wantReads   int
	}{
		{"shutdown retries read", shutdown, nil, false, nil, 2},
		{"shutdown retries at most once", shutdown, shutdown, false, shutdown, 2},
		{"deadline prevents retry", shutdown, nil, true, context.Canceled, 1},
		{"row mismatch is not retried", mismatch, nil, false, mismatch, 1},
		{"query cancellation is not retried", noRetry, nil, false, noRetry, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			reads := 0
			got, err := retryP2PostgresDigest(ctx, 0, func() (rangedigest.Manifest, error) {
				reads++
				if reads == 1 {
					return rangedigest.Manifest{}, tc.first
				}
				return rangedigest.Manifest{RecordCount: 56_560_000}, tc.next
			}, func() {
				if tc.cancel {
					cancel()
				}
			})
			if reads != tc.wantReads || !errors.Is(err, tc.wantErr) || err == nil && got.RecordCount != 56_560_000 {
				t.Fatalf("read count %d, rows %d, error %v; want %d reads and %v", reads, got.RecordCount, err, tc.wantReads, tc.wantErr)
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLCleanWindow(t *testing.T) {
	lease := time.Date(2026, 11, 25, 14, 30, 0, 0, time.UTC)
	at := func(hour, min int) time.Time { return time.Date(2026, 11, 25, hour, min, 0, 0, time.UTC) }
	_, bound := p2OrdinaryCleanCases()
	target, setup, err := p2PostgresTargetWindow(at(2, 14), lease, bound)
	if err != nil {
		t.Fatal(err)
	}
	if !setup.Equal(at(2, 29)) || !target.Equal(at(12, 29)) {
		t.Fatalf("setup deadline %v, target deadline %v; require the full case budget and source handoff", setup, target)
	}
	if _, _, err := p2PostgresTargetWindow(at(2, 14).Add(time.Nanosecond), lease, bound); err == nil {
		t.Fatal("admitted a clean launch without its full setup and source-after reserves")
	}
	for _, scan := range []struct{ start, finish time.Time }{{at(10, 30), at(12, 0)}, {at(12, 30), at(14, 0)}} {
		deadline, err := p2PostgresSourceAfterDeadline(scan.start, lease)
		if err != nil || !deadline.Equal(scan.finish) {
			t.Fatalf("source-after starting %v: deadline %v, error %v; want %v", scan.start, deadline, err, scan.finish)
		}
	}
	if _, err := p2PostgresSourceAfterDeadline(at(12, 30).Add(time.Nanosecond), lease); err == nil {
		t.Fatal("admitted a source-after scan inside its evidence and retirement reserve")
	}
}

func TestHorizonDBP2PostgreSQLCleanSuiteProof(t *testing.T) {
	start := time.Date(2026, 11, 25, 1, 0, 0, 0, time.UTC)
	beforeSHA, targetSHA, afterSHA := strings.Repeat("a", 64), strings.Repeat("b", 64), strings.Repeat("c", 64)
	a := p2PostgresMigrationAdmission{
		p2PostgresSourceAdmission: p2PostgresSourceAdmission{Deadline: start.Add(13*time.Hour + 30*time.Minute)},
		WriterReady:               start, Before: beforeSHA,
	}
	clean := p2PostgresCleanReceipt{Active: 4, Source: beforeSHA, Modes: []string{"create", "replace", "append", "upsert"}, Finished: start.Add(8 * time.Hour)}
	suite := p2PostgresCleanSuiteReceipt{TargetClean: targetSHA, SourceAfter: afterSHA, Finished: start.Add(9 * time.Hour)}
	now := a.Deadline.Add(-time.Minute)
	if err := suite.validate(a, clean, targetSHA, afterSHA, now); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(*p2PostgresCleanReceipt, *p2PostgresCleanSuiteReceipt)
	}{
		{"missing source-after", func(_ *p2PostgresCleanReceipt, s *p2PostgresCleanSuiteReceipt) { s.SourceAfter = "" }},
		{"unbound source-after", func(_ *p2PostgresCleanReceipt, s *p2PostgresCleanSuiteReceipt) { s.SourceAfter = beforeSHA }},
		{"unbound target", func(_ *p2PostgresCleanReceipt, s *p2PostgresCleanSuiteReceipt) { s.TargetClean = afterSHA }},
		{"filtered target cases", func(c *p2PostgresCleanReceipt, _ *p2PostgresCleanSuiteReceipt) { c.Modes = c.Modes[:3] }},
		{"wrong source-before", func(c *p2PostgresCleanReceipt, _ *p2PostgresCleanSuiteReceipt) { c.Source = afterSHA }},
		{"terminal before target", func(c *p2PostgresCleanReceipt, s *p2PostgresCleanSuiteReceipt) { s.Finished = c.Finished }},
		{"terminal during evidence reserve", func(_ *p2PostgresCleanReceipt, s *p2PostgresCleanSuiteReceipt) { s.Finished = now }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, s := clean, suite
			tc.change(&c, &s)
			if err := s.validate(a, c, targetSHA, afterSHA, now); err == nil {
				t.Fatal("accepted incomplete or unbound clean-suite evidence")
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLMigrationWorker(t *testing.T) {
	name := os.Getenv(p2PostgresWorkerEnv)
	if name == "" || os.Getenv(p2PostgresMigrationEnv) == "" {
		t.Skip("explicit P2 PostgreSQL worker lease required")
	}
	a := readP2PostgresMigrationAdmission(t)
	id := os.Getenv("AGEFREIGHTER_HORIZON_P2_JOB_ID")
	if !p1UUIDPattern.MatchString(id) {
		t.Fatal("require original P2 PostgreSQL job identity")
	}
	for _, c := range p2CSVCases() {
		initial, resume := name == "resume-initial", name == "resume-resume"
		if (!c.recovery && c.name != name) || (c.recovery && !initial && !resume) {
			continue
		}
		path := filepath.Join(p2PostgresResultDir, c.name+".json")
		job, err := config.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		var export portable.Manifest
		p1ReadJSON(t, filepath.Join(p2CSVFixtureDir, "csv-"+c.dataset, portable.ManifestFilename), &export)
		validSecret := p1SecretPath.MatchString(job.Target.Connection.File)
		deadline := a.Deadline.Add(-15 * time.Minute)
		var identity p2PostgresRecoveryIdentity
		if c.recovery {
			validSecret = job.Target.Connection.File == p2PostgresRecoveryDSN
			p1ReadJSON(t, filepath.Join(p2PostgresResultDir, "recovery-identity.json"), &identity)
			if id != identity.ID || p1FileSHA(t, path) != identity.Config ||
				p1FileSHA(t, os.Getenv(p2PostgresMigrationEnv)) != identity.Admission {
				t.Fatal("recovery worker cannot change the job identity or configuration")
			}
			deadline, err = p2PostgresRecoveryDeadline(identity.Started, time.Now(), a.Deadline, c.bound)
			if err != nil {
				t.Fatal(err)
			}
		}
		if job.Source.Type != config.SourcePostgreSQL || job.Source.PostgreSQL == nil ||
			!reflect.DeepEqual(*job.Source.PostgreSQL, p2PostgresConnector(export, c.dataset, a.Major)) ||
			job.Target.Type != config.TargetApacheAGE || job.Target.Mode != c.mode || job.Target.Graph != a.graph(c) ||
			!validSecret {
			t.Fatal("worker job escaped its admitted PostgreSQL source and HorizonDB writer")
		}
		raw, readErr := os.ReadFile(job.Target.Connection.File)
		dsn, parseErr := url.Parse(string(raw))
		if readErr != nil || parseErr != nil || dsn.Scheme != "postgresql" || dsn.Host != a.Host+":5432" ||
			dsn.Path != "/"+a.database() || dsn.RawQuery != "sslmode=verify-full" ||
			dsn.User == nil || dsn.User.Username() != a.worker() {
			t.Fatal("worker target is outside the admitted writer identity")
		}
		ctx, cancel := context.WithDeadline(t.Context(), deadline)
		defer cancel()
		load := app.LoadWithID
		if resume {
			p2AdmitPostgresResume(t, a, identity)
			load = app.Resume
		}
		result, err := load(ctx, path, id)
		if err != nil {
			if initial && a.Major == 17 {
				p2ConfirmPostgresSourceExit(t, ctx, a, id, err)
				t.Log("initial PostgreSQL worker confirmed loss of its source")
				os.Exit(p2PostgresSourceFaultExit)
			}
			p1DatabaseFailure(t, "P2 PostgreSQL load", err)
		}
		writeTinyJSON(t, filepath.Join(p2PostgresResultDir, c.name+"-load.json"), result)
		return
	}
	t.Fatal("unknown P2 PostgreSQL case")
}
