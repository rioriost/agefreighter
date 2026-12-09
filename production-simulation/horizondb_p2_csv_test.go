//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/rioriost/agefreighter/internal/age"
	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2CSVAdmissionEnv = "AGEFREIGHTER_HORIZON_P2_CSV_ADMISSION"
	p2CSVWorkerEnv    = "AGEFREIGHTER_HORIZON_P2_CSV_WORKER"
	p2CSVCommit       = "fb7210b3dc961df26949db905943e083f8c5e4d0"
	p2CSVEvidenceDir  = "/var/lib/agefreighter-p2"
	p2CSVFixtureDir   = "/mnt/agefreighter-p2"
	p2CSVBaseRows     = 56_000_000
	p2CSVDeltaRows    = 560_000
	p2CSVStorageLimit = 512 << 30
	p2CSVMinRunTime   = 10 * time.Hour
)

var p2CSVRoots = map[string]struct{ raw, canonical string }{
	"base":   {"561f3de625ab4ff26ac0c38f0c01bb2747a71de2ac8a096239212caea637e780", "c546ef41943f957299ede2d8e07d42925ee58ee69ed13a425e18c922ff67ddd3"},
	"append": {"fba47f5963ae0a3d71e443ce34a8d33e165f2e1f7a1b451c594d21b651b5f42f", "939dfba9f415ad045c3f21b0b1d291cbc5fe85c599b75128212178f1a34da6ec"},
	"upsert": {"994dd124bc2f8d6aa2b9da2f4fef996bffbe402b53f17520413d9a5729239c65", "3dd805cafc0d2dceff87c7dd85fa79edc5898125e16472fd47f15a52a53f6ab1"},
}

type p2CSVFixtureReceipt struct {
	Commit     string    `json:"candidateCommit"`
	DiskUUID   string    `json:"fixtureDiskUUID"`
	PreparedAt time.Time `json:"preparedAtUtc"`
	DeltaTool  string    `json:"portableDeltaExecutableSha256,omitempty"`
	Datasets   map[string]struct {
		Raw          string `json:"raw"`
		Canonical    string `json:"canonical"`
		Rows         int64  `json:"finalRows"`
		OracleSHA256 string `json:"oracleSha256"`
		CSVHash      string `json:"portableSha256"`
	} `json:"datasets"`
}

type p2CSVAdmission struct {
	SubscriptionID string    `json:"subscriptionId"`
	LeaseID        string    `json:"leaseId"`
	Major          int       `json:"postgresqlMajor"`
	Deadline       time.Time `json:"deadlineUtc"`
	WriterReadyAt  time.Time `json:"writerReadyAtUtc"`
	Host           string    `json:"writerHost"`
	Identity       string    `json:"identityClientId"`
	GuardDigest    string    `json:"guardConfigSha256"`
	FixtureDigest  string    `json:"fixtureReceiptSha256"`
	Executable     string    `json:"executableSha256"`
}

func (a p2CSVAdmission) worker() string { return fmt.Sprintf("afhp2-20261123-w01-csv-pg%d", a.Major) }
func (a p2CSVAdmission) database() string {
	return fmt.Sprintf("hs_p2_20261123_w01_csv_pg%d", a.Major)
}
func (a p2CSVAdmission) writer() string {
	return fmt.Sprintf("/subscriptions/%s/resourceGroups/rg-agefreighter-horizon-p2-20261123-w01-csv-pg%d/providers/%s/%s",
		a.SubscriptionID, a.Major, p1MetricsProvider, a.worker())
}

func (a p2CSVAdmission) validate(host string, now time.Time) error {
	if (a.Major != 17 && a.Major != 18) || host != a.worker() ||
		!p1UUIDPattern.MatchString(a.SubscriptionID) || !p1UUIDPattern.MatchString(a.LeaseID) ||
		!p1UUIDPattern.MatchString(a.Identity) || !p1SHA.MatchString(a.Executable) ||
		!p1SHA.MatchString(a.GuardDigest) || !p1SHA.MatchString(a.FixtureDigest) ||
		!regexp.MustCompile(`^`+a.worker()+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(a.Host) {
		return errors.New("require the independently admitted P2 CSV worker, writer, and lease receipts")
	}
	if !a.WriterReadyAt.Before(now) || a.WriterReadyAt.Before(a.Deadline.Add(-16*time.Hour)) ||
		a.Deadline.Sub(now) > 16*time.Hour || a.Deadline.Sub(now) < 15*time.Minute {
		return errors.New("P2 CSV writer and case must be within the original lease")
	}
	return nil
}

func readP2CSVAdmission(t *testing.T) p2CSVAdmission {
	t.Helper()
	var a p2CSVAdmission
	p1ReadJSON(t, os.Getenv(p2CSVAdmissionEnv), &a)
	host, err := os.Hostname()
	if err != nil || runtime.GOOS != "linux" {
		t.Fatal("require the dedicated Linux worker")
	}
	if err := a.validate(host, time.Now()); err != nil {
		t.Fatal(err)
	}
	executable, err := os.Executable()
	if err != nil || p1FileSHA(t, executable) != a.Executable ||
		p1FileSHA(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json")) != a.FixtureDigest {
		t.Fatal("worker executable or independently verified fixture receipt differs")
	}
	return a
}

func p2CSVCases() []p1Case {
	return []p1Case{
		{"create", "base", "base", config.LoadCreate, p2CSVBaseRows, p2CSVBaseRows, 3 * time.Hour, false},
		{"replace", "base", "base", config.LoadReplace, p2CSVBaseRows, p2CSVBaseRows, 4 * time.Hour, false},
		{"append", "append", "append", config.LoadAppend, p2CSVDeltaRows, p2CSVBaseRows + p2CSVDeltaRows, 90 * time.Minute, false},
		{"upsert", "upsert", "upsert", config.LoadUpsert, p2CSVDeltaRows, p2CSVBaseRows + p2CSVDeltaRows, 90 * time.Minute, false},
		{"resume", "base", "base", config.LoadCreate, p2CSVBaseRows, p2CSVBaseRows, 3 * time.Hour, true},
	}
}

func p2CSVGraph(a p2CSVAdmission, c p1Case) string {
	if c.recovery {
		return a.database() + "_recovery"
	}
	return a.database()
}

func TestHorizonDBP2CSV(t *testing.T) {
	if os.Getenv(p2CSVAdmissionEnv) == "" || os.Getenv(p2CSVWorkerEnv) != "" {
		t.Skip("explicit P2 CSV lease required")
	}
	a := readP2CSVAdmission(t)
	if time.Until(a.Deadline) < p2CSVMinRunTime+15*time.Minute {
		t.Fatal("insufficient remaining time for the P2 CSV wave")
	}
	ctx, cancel := context.WithDeadline(t.Context(), a.Deadline.Add(-15*time.Minute))
	defer cancel()
	output := filepath.Join(p2CSVEvidenceDir, "results")
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	writeTinyJSON(t, filepath.Join(output, "admission.json"), a)
	legacy := p1Admission{Host: a.Host, Deadline: a.Deadline, IdentityClientID: a.Identity, WriterReadyAt: a.WriterReadyAt,
		FixtureDir: p2CSVFixtureDir, Output: output, TokenValidThroughLease: true}
	var started time.Time
	stopMonitor := startHorizonTelemetry(t, ctx, cancel, legacy, a.worker(), a.writer(), a.Identity, p2CSVStorageLimit, false, 8*time.Minute)
	defer func() { stopMonitor(started) }()

	paths, exports, oracles := loadP2CSVEvidence(t, a)
	secretDir := p1SecretDir(t)
	admin := filepath.Join(secretDir, "postgres.dsn")
	func() {
		defer startHorizonCredentials(t, ctx, cancel, legacy, "postgres", a.worker(), admin)()
		maintenance := connectP1(t, ctx, admin, a.Host)
		defer maintenance.Close(context.Background())
		probe, stop := context.WithTimeout(ctx, 90*time.Second)
		defer stop()
		if !p2CSVWriterContract(t, probe, maintenance, a, "postgres") {
			t.Fatal("maintenance session differs from admitted writer, PostgreSQL major, identity or preload")
		}
		if _, err := maintenance.Exec(probe, "CREATE DATABASE "+pgx.Identifier{a.database()}.Sanitize()+" TEMPLATE template0"); err != nil {
			p1DatabaseFailure(t, "create fresh run database", err)
		}
	}()
	if err := os.Rename(filepath.Join(output, "credential-validity.json"),
		filepath.Join(output, "maintenance-credential-validity.json")); err != nil {
		t.Fatal(err)
	}
	secret := filepath.Join(secretDir, "target.dsn")
	defer startHorizonCredentials(t, ctx, cancel, legacy, a.database(), a.worker(), secret)()
	conn := connectP1(t, ctx, secret, a.Host)
	defer conn.Close(context.Background())
	if !p2CSVWriterContract(t, ctx, conn, a, a.database()) {
		t.Fatal("fresh database is outside the admitted writer")
	}
	if _, err := conn.Exec(ctx, `CREATE EXTENSION age`); err != nil {
		p1DatabaseFailure(t, "install AGE in the fresh database", err)
	}
	var pg, ageVersion string
	var empty bool
	if err := conn.QueryRow(ctx, `SELECT version(), (SELECT extversion FROM pg_extension WHERE extname='age'),
		to_regnamespace('agefreighter_meta') IS NULL AND NOT EXISTS (SELECT 1 FROM ag_catalog.ag_graph)`).Scan(&pg, &ageVersion, &empty); err != nil {
		p1DatabaseFailure(t, "P2 writer SQL admission", err)
	}
	if !empty || !strings.HasPrefix(ageVersion, "1.8.") {
		t.Fatalf("P2 requires the exact fresh PG%d/AGE 1.8 environment", a.Major)
	}
	var active int64
	var createID string
	started = time.Now()
	for _, c := range p2CSVCases() {
		if !t.Run(c.name, func(t *testing.T) {
			if time.Until(a.Deadline) < c.bound+15*time.Minute {
				t.Fatal("case does not fit the remaining admitted lease")
			}
			caseCtx, stop := context.WithTimeout(ctx, c.bound)
			defer stop()
			job := tinyJob(exports[c.dataset], filepath.Join(p2CSVFixtureDir, "csv-"+c.dataset), "csv", a.Major)
			job.Metadata.Name = a.worker() + "-" + c.name
			job.Target.Mode, job.Target.Graph = c.mode, p2CSVGraph(a, c)
			job.Target.Connection = config.SecretRef{File: secret}
			job.Runtime.BatchRows, job.Runtime.BatchBytes, job.Runtime.MaxTargetConnections = 20_000, 64<<20, 4
			path := filepath.Join(output, c.name+".json")
			writeTinyJSON(t, path, job)
			id := horizonModeJobID(t)
			writeTinyJSON(t, filepath.Join(output, c.name+"-identity.json"), map[string]string{"jobId": id, "mode": c.name})
			controls := horizonCSVControls{liveRSS: true}
			var observer *p2CSVReplaceObserver
			if c.mode == config.LoadReplace {
				observer = newP2CSVReplaceObserver(t, caseCtx, conn, job.Target.Graph, id, active)
				controls.observe = observer.sample
			}
			if c.recovery && a.Major == 18 {
				controls.network = newP2CSVProxy(t, caseCtx, a.Host, output)
			}
			if c.recovery {
				controls.recoveredAt = new(time.Time)
			}
			run := func(resume bool, previous meta.Job) meta.Job {
				return runHorizonCSVProcess(t, caseCtx, conn, output, c, path, id, resume, previous,
					"^TestHorizonDBP2CSVWorker$", []string{p2CSVWorkerEnv + "=" + c.name, "AGEFREIGHTER_HORIZON_P2_JOB_ID=" + id,
						fmt.Sprintf("AGEFREIGHTER_HORIZON_P2_RESUME=%t", resume)}, controls)
			}
			caseStarted := time.Now().UTC()
			before := run(false, meta.Job{})
			if c.recovery {
				run(true, before)
			}
			var result app.LoadResult
			p1ReadJSON(t, filepath.Join(output, c.name+"-load.json"), &result)
			stored, err := app.Verify(caseCtx, path, id)
			if err != nil {
				p1DatabaseFailure(t, "built-in target verification", err)
			}
			faultMin, faultMax := controls.faultWindow(c.rows)
			if err := validateHorizonCommit(c, id, active, before, stored, result, faultMin, faultMax); err != nil {
				t.Fatal(err)
			}
			measureP2CSVBatchLatency(t, caseCtx, conn, output, c, id)
			if c.name == "create" {
				createID = id
			}
			if !c.recovery {
				active = stored.GraphGenerationID
			}
			dsn, err := os.ReadFile(secret)
			if err != nil {
				t.Fatal("private writer connection is unavailable")
			}
			actual, err := rangedigest.ScaleScenarioTargetManifest(caseCtx, string(dsn), p1Scenario(paths, c.digest), id, 100_000, false)
			if err != nil {
				p1DatabaseFailure(t, "independent canonical verification", err)
			}
			want := oracles[c.digest]
			if want.RecordCount != c.finalRows {
				t.Fatal("case row total differs from its admitted oracle")
			}
			comparison, err := rangedigest.Compare(want, actual)
			writeTinyJSON(t, filepath.Join(output, c.name+"-verification.json"), map[string]any{
				"jobId": id, "mode": c.name, "candidate": p2CSVCommit, "postgresql": pg, "age": ageVersion,
				"expected": want, "actual": actual, "comparison": comparison, "generation": stored.GraphGenerationID,
				"startedAtUtc": caseStarted, "verifiedAtUtc": time.Now().UTC(), "committedRows": stored.CommittedRows})
			if err != nil {
				t.Fatal(err)
			}
			if observer != nil {
				observer.verify(t, caseCtx, output, string(dsn), paths["base"], createID, stored, want)
			}
		}) {
			t.Fatal("P2 CSV stopped after a failed case")
		}
	}
	for _, name := range p1FixtureOrder {
		p1CSVIntegrity(t, p2CSVFixtureDir, name, exports[name])
	}
}

func readP2WorkerPeakRSS(pid int) (int64, error) {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil // Wait4 supplies the final peak after the child exits.
	}
	if err != nil {
		return 0, err
	}
	for line := range strings.SplitSeq(string(raw), "\n") {
		if !strings.HasPrefix(line, "VmHWM:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 3 && fields[2] == "kB" {
			rs, err := strconv.ParseInt(fields[1], 10, 64)
			if err == nil && rs >= 0 {
				return rs, nil
			}
		}
		return 0, errors.New("invalid Linux loader peak RSS")
	}
	if strings.Contains(string(raw), "State:\tZ") || strings.Contains(string(raw), "State:\tX") {
		return 0, nil
	}
	return 0, errors.New("Linux loader peak RSS is unavailable")
}

func measureP2CSVBatchLatency(t *testing.T, ctx context.Context, conn *pgx.Conn, dir string, c p1Case, id string) {
	t.Helper()
	var count, rows int64
	var median, p99 float64
	if err := conn.QueryRow(ctx, `SELECT count(*), COALESCE(sum(rows),0)::bigint,
		COALESCE(percentile_disc(0.5) WITHIN GROUP (ORDER BY elapsed_ms),0),
		COALESCE(percentile_disc(0.99) WITHIN GROUP (ORDER BY elapsed_ms),0)
		FROM (SELECT rows,extract(epoch from finished_at-started_at)::double precision*1000 AS elapsed_ms
			FROM agefreighter_meta.load_batch WHERE job_id=$1::uuid AND status='committed' AND finished_at IS NOT NULL) b`, id).
		Scan(&count, &rows, &median, &p99); err != nil {
		p1DatabaseFailure(t, "committed batch latency measurement", err)
	}
	if count == 0 || rows != c.rows || median <= 0 || p99 < median {
		t.Fatal("committed batch timing evidence does not cover the expected load")
	}
	writeTinyJSON(t, filepath.Join(dir, c.name+"-latency.json"), map[string]any{
		"jobId": id, "batches": count, "rows": rows, "medianMillis": median, "p99Millis": p99, "p99ToMedian": p99 / median})
}

func p2CSVWriterContract(t *testing.T, ctx context.Context, conn *pgx.Conn, a p2CSVAdmission, database string) bool {
	t.Helper()
	return p2WriterContract(t, ctx, conn, a.Major, a.worker(), database)
}

func p2WriterContract(t *testing.T, ctx context.Context, conn *pgx.Conn, major int, role, database string) bool {
	t.Helper()
	var valid bool
	if err := conn.QueryRow(ctx, `SELECT current_setting('server_version_num')::integer / 10000 = $1
		AND current_user=$2 AND current_database()=$3 AND NOT pg_is_in_recovery() AND NOT pending_restart
		AND 'age'=ANY(string_to_array(replace(setting, ' ', ''), ','))
		FROM pg_settings WHERE name='shared_preload_libraries'`, major, role, database).Scan(&valid); err != nil {
		p1DatabaseFailure(t, "P2 writer SQL admission", err)
	}
	return valid
}

func loadP2CSVEvidence(t *testing.T, a p2CSVAdmission) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
	t.Helper()
	return loadP2FixtureEvidence(t, a.WriterReadyAt, a.Deadline, "")
}

func loadP2FixtureEvidence(t *testing.T, writerReady, deadline time.Time, deltaTool string) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
	t.Helper()
	var receipt p2CSVFixtureReceipt
	p1ReadJSON(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json"), &receipt)
	if receipt.Commit != p2CSVCommit || !p1UUIDPattern.MatchString(receipt.DiskUUID) ||
		!receipt.PreparedAt.Before(writerReady) || receipt.PreparedAt.Before(deadline.Add(-16*time.Hour)) ||
		receipt.DeltaTool != deltaTool || len(receipt.Datasets) != len(p2CSVRoots) {
		t.Fatal("fixture receipt does not identify this prepared P2 wave")
	}
	paths, exports, oracles := map[string]string{}, map[string]portable.Manifest{}, map[string]rangedigest.Manifest{}
	for _, name := range p1FixtureOrder {
		paths[name] = filepath.Join(p2CSVFixtureDir, "raw", name, "manifest.json")
		var m portable.Manifest
		var oracle rangedigest.Manifest
		proof, root := receipt.Datasets[name], p2CSVRoots[name]
		portablePath := filepath.Join(p2CSVEvidenceDir, name+"-portable.json")
		oraclePath := filepath.Join(p2CSVEvidenceDir, name+"-digest.json")
		if proof.Raw != root.raw || proof.Canonical != root.canonical ||
			p1FileSHA(t, portablePath) != proof.CSVHash || p1FileSHA(t, oraclePath) != proof.OracleSHA256 {
			t.Fatalf("verified fixture evidence differs for %s", name)
		}
		p1ReadJSON(t, portablePath, &m)
		p1ReadJSON(t, oraclePath, &oracle)
		verts, edges, final := int64(160_000), int64(400_000), int64(p2CSVBaseRows+p2CSVDeltaRows)
		if name == "base" {
			verts, edges, final = 16_000_000, 40_000_000, p2CSVBaseRows
		}
		if m.Plan.Phase != "p2" || m.Plan.VertexTotal != verts || m.Plan.EdgeTotal != edges || m.FixtureRoot != root.raw ||
			proof.Rows != final || oracle.RecordCount != final || oracle.RootSHA256 != root.canonical || oracle.Source != "fixture" {
			t.Fatalf("CSV source and oracle do not match the approved %s P2 volume and root", name)
		}
		p1CSVIntegrity(t, p2CSVFixtureDir, name, m)
		exports[name], oracles[name] = m, oracle
	}
	return paths, exports, oracles
}

type p2CSVReplaceSample struct {
	At         time.Time      `json:"observedAtUtc"`
	Status     meta.JobStatus `json:"status"`
	Rows       int64          `json:"committedRows"`
	LiveOID    uint32         `json:"liveGraphOid"`
	BackupOID  uint32         `json:"backupGraphOid"`
	Active     int64          `json:"activeGeneration"`
	Candidate  int64          `json:"replacementGeneration"`
	OldRetired bool           `json:"oldGenerationRetired"`
}

type p2CSVReplaceObserver struct {
	conn                      *pgx.Conn
	graph, backup, job        string
	old                       int64
	initial, during, promoted p2CSVReplaceSample
}

func newP2CSVReplaceObserver(t *testing.T, ctx context.Context, conn *pgx.Conn, graph, job string, old int64) *p2CSVReplaceObserver {
	t.Helper()
	backup, err := age.DeriveGraphName(graph, age.BackupName, job)
	if err != nil {
		t.Fatal(err)
	}
	o := &p2CSVReplaceObserver{conn: conn, graph: graph, backup: backup, job: job, old: old}
	o.initial, err = o.read(ctx)
	if err != nil {
		p1DatabaseFailure(t, "replace visibility baseline", err)
	}
	if o.initial.Status != "" || o.initial.Active <= 0 || o.initial.Active != old || o.initial.LiveOID == 0 ||
		o.initial.BackupOID != 0 || o.initial.OldRetired {
		t.Fatal("require the original active graph and no backup before replace")
	}
	return o
}

func (o *p2CSVReplaceObserver) read(ctx context.Context) (p2CSVReplaceSample, error) {
	var s p2CSVReplaceSample
	err := o.conn.QueryRow(ctx, `SELECT clock_timestamp(), COALESCE(j.status,''), COALESCE(j.committed_rows,0),
		COALESCE(l.graphid,'0'::oid), COALESCE(b.graphid,'0'::oid), COALESCE(g.graph_generation_id,0),
		COALESCE(j.graph_generation_id,0), EXISTS(
			SELECT 1 FROM agefreighter_meta.graph_generation p
			WHERE p.graph_generation_id=$4 AND p.state='retired' AND p.graph_name=$3 AND p.graph_oid=b.graphid)
		FROM (VALUES (1)) AS anchor
		LEFT JOIN agefreighter_meta.load_job j ON j.job_id=$1::uuid
		LEFT JOIN ag_catalog.ag_graph l ON l.name=$2 AND l.namespace=l.graphid
		LEFT JOIN pg_namespace n ON n.oid=l.graphid AND n.nspname=l.name
		LEFT JOIN agefreighter_meta.graph_generation g ON g.state='active' AND g.graph_name=l.name AND g.graph_oid=n.oid
		LEFT JOIN ag_catalog.ag_graph b ON b.name=$3 AND b.namespace=b.graphid`, o.job, o.graph, o.backup, o.old).
		Scan(&s.At, &s.Status, &s.Rows, &s.LiveOID, &s.BackupOID, &s.Active, &s.Candidate, &s.OldRetired)
	return s, err
}

func (o *p2CSVReplaceObserver) sample(ctx context.Context) error {
	s, err := o.read(ctx)
	if err != nil {
		return fmt.Errorf("replace visibility observer failed (%T)", err)
	}
	if s.Status == meta.JobCommitted {
		if s.LiveOID == 0 || s.LiveOID == o.initial.LiveOID || s.Active <= 0 || s.Active == o.old ||
			s.Active != s.Candidate || s.BackupOID != o.initial.LiveOID || !s.OldRetired || s.Rows != p2CSVBaseRows {
			return errors.New("replace committed without an atomic live/backup generation switch")
		}
		o.promoted = s
	} else {
		if !o.promoted.At.IsZero() || s.LiveOID != o.initial.LiveOID || s.Active != o.old || s.BackupOID != 0 || s.OldRetired {
			return errors.New("replace made a partially promoted graph visible")
		}
		if s.Status == meta.JobRunning && s.Rows > 0 && s.Rows < p2CSVBaseRows {
			o.during = s
		}
	}
	return nil
}

func (o *p2CSVReplaceObserver) verify(t *testing.T, ctx context.Context, output, dsn, fixture, originalJob string,
	replacement meta.Job, expected rangedigest.Manifest,
) {
	t.Helper()
	o.verifyPromotion(t, ctx, output, replacement)
	backup, err := rangedigest.ScaleTargetManifest(ctx, dsn, fixture, originalJob, 100_000, false)
	if err != nil {
		p1DatabaseFailure(t, "independent retained backup verification", err)
	}
	o.verifyBackup(t, output, backup, expected, false)
}

func (o *p2CSVReplaceObserver) verifyPromotion(t *testing.T, ctx context.Context, output string, replacement meta.Job) {
	t.Helper()
	if err := o.sample(ctx); err != nil {
		t.Fatal(err)
	}
	if o.during.At.IsZero() || o.promoted.At.IsZero() || o.promoted.Active != replacement.GraphGenerationID ||
		replacement.BackupGraphName != o.backup || replacement.BackupCleanedAt != nil {
		t.Fatal("replace lacks before/during/after proof of the old graph and retained backup")
	}
	writeTinyJSON(t, filepath.Join(output, "replace-visibility.json"), map[string]any{
		"before": o.initial, "during": o.during, "after": o.promoted, "backupGraph": o.backup})
}

func (o *p2CSVReplaceObserver) verifyBackup(t *testing.T, output string, backup, expected rangedigest.Manifest, gremlin bool) {
	t.Helper()
	if backup.Graph != o.backup {
		t.Fatal("backup digest did not address the retired generation")
	}
	comparison, err := compareP1Target(gremlin, expected, backup)
	writeTinyJSON(t, filepath.Join(output, "replace-backup.json"), map[string]any{"backup": backup, "comparison": comparison})
	if err != nil {
		t.Fatal(err)
	}
}

func TestHorizonDBP2CSVWorker(t *testing.T) {
	name := os.Getenv(p2CSVWorkerEnv)
	if name == "" || os.Getenv(p2CSVAdmissionEnv) == "" {
		t.Skip("explicit P2 CSV worker lease required")
	}

	a := readP2CSVAdmission(t)
	for _, c := range p2CSVCases() {
		if c.name != name {
			continue
		}
		output := filepath.Join(p2CSVEvidenceDir, "results")
		path := filepath.Join(output, c.name+".json")
		job, err := config.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		id, resume := os.Getenv("AGEFREIGHTER_HORIZON_P2_JOB_ID"), os.Getenv("AGEFREIGHTER_HORIZON_P2_RESUME")
		if !p1UUIDPattern.MatchString(id) || (resume != "true" && resume != "false") || (resume == "true" && !c.recovery) ||
			job.Source.Type != config.SourceCSV || job.Source.CSV == nil || job.Target.Type != config.TargetApacheAGE ||
			job.Target.Mode != c.mode || job.Target.Graph != p2CSVGraph(a, c) || !p1SecretPath.MatchString(job.Target.Connection.File) {
			t.Fatal("loader is outside the admitted P2 CSV job")
		}
		for _, v := range job.Source.CSV.Vertices {
			if filepath.Dir(v.Path) != filepath.Join(p2CSVFixtureDir, "csv-"+c.dataset) {
				t.Fatal("vertex CSV differs from admitted dataset")
			}
		}
		for _, e := range job.Source.CSV.Edges {
			if filepath.Dir(e.Path) != filepath.Join(p2CSVFixtureDir, "csv-"+c.dataset) {
				t.Fatal("edge CSV differs from admitted dataset")
			}
		}
		raw, readErr := os.ReadFile(job.Target.Connection.File)
		dsn, parseErr := url.Parse(string(raw))
		if readErr != nil || parseErr != nil || dsn.Scheme != "postgresql" || dsn.Host != a.Host+":5432" ||
			dsn.Path != "/"+a.database() || dsn.RawQuery != "sslmode=verify-full" ||
			dsn.User == nil || dsn.User.Username() != a.worker() {
			t.Fatal("loader target is outside the admitted writer identity")
		}
		ctx, cancel := context.WithDeadline(t.Context(), a.Deadline.Add(-15*time.Minute))
		defer cancel()
		network := c.recovery && a.Major == 18
		if network {
			requireP2TargetFaultRoute(t, ctx, a.Host)
		}
		load := app.LoadWithID
		if resume == "true" {
			load = app.Resume
		}
		result, err := load(ctx, path, id)
		if err != nil {
			if network && resume == "false" {
				t.Logf("isolated loader could not complete its target operation (%T)", err)
				os.Exit(p2CSVFaultExit)
			}
			p1DatabaseFailure(t, "P2 CSV load", err)
		}
		writeTinyJSON(t, filepath.Join(output, c.name+"-load.json"), result)
		return
	}
	t.Fatal("unknown P2 CSV case")
}

func TestHorizonDBP2CSVRejectsWrongLaneOrExpiredLease(t *testing.T) {
	now := time.Now()
	uuid := "a9cec059-2953-4f4b-9aa4-222833e1834d"
	hash := strings.Repeat("a", 64)
	a := p2CSVAdmission{SubscriptionID: uuid, LeaseID: uuid, Identity: uuid, Major: 18, Deadline: now.Add(12 * time.Hour),
		WriterReadyAt: now.Add(-time.Minute), Host: "afhp2-20261123-w01-csv-pg18.rw.sim.japaneast.horizondb.azure.com",
		GuardDigest: hash, FixtureDigest: hash, Executable: hash}
	if err := a.validate(a.worker(), now); err != nil {
		t.Fatal(err)
	}
	wrongMajor, reader, expiring := a, a, a
	wrongMajor.Host = strings.Replace(a.Host, "-pg18", "-pg17", 1)
	reader.Host = strings.Replace(a.Host, ".rw.", ".ro.", 1)
	expiring.Deadline = now.Add(14 * time.Minute)
	for _, invalid := range []p2CSVAdmission{wrongMajor, reader, expiring} {
		if err := invalid.validate(a.worker(), now); err == nil {
			t.Fatal("admitted a different writer, reader endpoint, or insufficient lease")
		}
	}
	if err := a.validate(strings.Replace(a.worker(), "-pg18", "-pg17", 1), now); err == nil {
		t.Fatal("admitted a different worker")
	}
}
