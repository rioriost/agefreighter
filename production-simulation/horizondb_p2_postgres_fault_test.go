//go:build linux || darwin

package simulation_test

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/internal/pipeline"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2PostgresRecoveryEnv     = "AGEFREIGHTER_HORIZON_P2_POSTGRES_RECOVERY_PHASE"
	p2PostgresSourceFaultExit = 78
	p2PostgresRestartAction   = "Microsoft.Compute/virtualMachines/restart/action"
	p2PostgresResumeDir       = p2PostgresResultDir + "/recovery-resume"
)

type p2PostgresRecoveryIdentity struct {
	ID        string    `json:"jobId"`
	Config    string    `json:"jobConfigSha256"`
	Admission string    `json:"admissionSha256"`
	Started   time.Time `json:"startedAtUtc"`
}

type p2PostgresIncarnation struct {
	LoaderBoot string    `json:"loaderBootId"`
	SourceBoot time.Time `json:"sourcePostmasterStartedAtUtc"`
}

type p2PostgresFaultArm struct {
	p2PostgresRecoveryIdentity
	At          time.Time             `json:"observedAtUtc"`
	Resource    string                `json:"restartResourceId"`
	Incarnation p2PostgresIncarnation `json:"before"`
	Checkpoint  meta.Job              `json:"checkpoint"`
}

type p2PostgresRestartReceipt struct {
	ArmSHA          string    `json:"recoveryArmSha256"`
	Resource        string    `json:"resourceId"`
	Correlation     string    `json:"activityCorrelationId"`
	Operation       string    `json:"operation"`
	Status          string    `json:"status"`
	StartedEventID  string    `json:"startedEventId"`
	FinishedEventID string    `json:"finishedEventId"`
	Started         time.Time `json:"startedAtUtc"`
	Finished        time.Time `json:"finishedAtUtc"`
	Visible         time.Time `json:"activityVisibleAtUtc"`
}

type p2PostgresActivityEvent struct {
	ID          string    `json:"eventDataId"`
	Resource    string    `json:"resourceId"`
	Correlation string    `json:"correlationId"`
	Category    string    `json:"category"`
	Operation   string    `json:"operationName"`
	Status      string    `json:"status"`
	At          time.Time `json:"eventTimestamp"`
	Visible     time.Time `json:"submissionTimestamp"`
}

type p2PostgresRestartEvidence struct {
	ArmSHA      string                    `json:"recoveryArmSha256"`
	Correlation string                    `json:"activityCorrelationId"`
	Events      []p2PostgresActivityEvent `json:"events"`
}

type p2PostgresResumePermit struct {
	ID         string                   `json:"jobId"`
	Restart    p2PostgresRestartReceipt `json:"restart"`
	After      p2PostgresIncarnation    `json:"after"`
	Checkpoint meta.Job                 `json:"checkpoint"`
	Verified   time.Time                `json:"verifiedAtUtc"`
}

type p2PostgresRecoverySuiteReceipt struct {
	ID          string    `json:"jobId"`
	CleanSuite  string    `json:"cleanSuiteSha256"`
	Resume      string    `json:"resumeStartedSha256"`
	Target      string    `json:"targetVerificationSha256"`
	SourceAfter string    `json:"sourceAfterSha256"`
	Finished    time.Time `json:"finishedAtUtc"`
}

func (p p2PostgresResumePermit) validate(a p2PostgresMigrationAdmission, arm p2PostgresFaultArm, id, armSHA string, now time.Time) error {
	if p.ID != id || arm.ID != id || p.Restart.ArmSHA != armSHA || p.Verified.Before(p.Restart.Visible) || now.Before(p.Verified) {
		return errors.New("resume does not match the authorized job, arm and verification window")
	}
	return a.validateRecovery(arm, p.Restart, p.Checkpoint, p.After, now)
}

func p2AdmitPostgresResume(t *testing.T, a p2PostgresMigrationAdmission, identity p2PostgresRecoveryIdentity) {
	t.Helper()
	armPath := filepath.Join(p2PostgresResultDir, "recovery-arm.json")
	var arm p2PostgresFaultArm
	p1ReadJSON(t, armPath, &arm)
	if arm.p2PostgresRecoveryIdentity != identity {
		t.Fatal("resume worker did not receive the original armed identity")
	}
	permitPath := filepath.Join(p2PostgresResumeDir, "resume-restart.json")
	var permit p2PostgresResumePermit
	p1ReadJSON(t, permitPath, &permit)
	armSHA := p1FileSHA(t, armPath)
	now := time.Now().UTC()
	if err := permit.validate(a, arm, identity.ID, armSHA, now); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, filepath.Join(p2PostgresResumeDir, "resume-started.json"), map[string]any{
		"jobId": identity.ID, "authorizationSha256": p1FileSHA(t, permitPath), "resumedAtUtc": now,
	})
	if err := a.validateRestartTiming(arm, permit.Restart, time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
}

type p2PostgresSourceExit struct {
	ID     string    `json:"jobId"`
	Arm    string    `json:"armSha256"`
	At     time.Time `json:"observedAtUtc"`
	Reason string    `json:"sourceProbeFailure"`
}

func p2PostgresSourceDisconnect(loadErr, probeErr error) string {
	var read *pipeline.Error
	if !errors.As(loadErr, &read) || read.Class != pipeline.ErrorSource || read.Operation != "read source" ||
		errors.Is(read, context.Canceled) || errors.Is(read, context.DeadlineExceeded) {
		return ""
	}
	var pgErr *pgconn.PgError
	if errors.As(probeErr, &pgErr) {
		switch pgErr.Code {
		case "57P01", "57P02", "57P03":
			return pgErr.Code
		default:
			return ""
		}
	}
	var connErr *net.OpError
	switch {
	case errors.Is(probeErr, syscall.ECONNREFUSED):
		return "connection-refused"
	case errors.Is(probeErr, syscall.ECONNRESET):
		return "connection-reset"
	case errors.As(probeErr, &connErr) && connErr.Timeout():
		return "connection-timeout"
	default:
		return ""
	}
}

func (e p2PostgresSourceExit) validate(id, armSHA string, restart p2PostgresRestartReceipt) error {
	if e.ID != id || e.Arm != armSHA || e.At.Before(restart.Started) || e.At.After(restart.Finished.Add(time.Minute)) {
		return errors.New("source interruption did not stop the original loader")
	}
	switch e.Reason {
	case "connection-refused", "connection-reset", "connection-timeout", "57P01", "57P02", "57P03":
		return nil
	default:
		return errors.New("original loader did not observe the admitted PostgreSQL source becoming unavailable")
	}
}

func (a p2PostgresMigrationAdmission) faultTarget() string {
	vm := a.worker()
	if a.Major == 17 {
		vm += "-source"
	}
	return a.groupID() + "/providers/Microsoft.Compute/virtualMachines/" + vm
}

func p2PostgresFaultWindow(major int, rows int64) (int64, int64) {
	if major == 17 {
		return rows * 40 / 100, rows * 45 / 100
	}
	return rows * 75 / 100, rows * 80 / 100
}

func p2PostgresRecoveryDeadline(started, now, leaseDeadline time.Time, budget time.Duration) (time.Time, error) {
	deadline := started.Add(budget)
	if started.IsZero() || started.After(now) || !now.Before(deadline) {
		return time.Time{}, errors.New("original PostgreSQL recovery window is invalid or expired")
	}
	if deadline.After(p2PostgresTargetDeadline(leaseDeadline)) {
		return time.Time{}, errors.New("insufficient lease for PostgreSQL recovery and the source-after scan")
	}
	return deadline, nil
}

func (e p2PostgresRestartEvidence) receipt(arm p2PostgresFaultArm, armSHA, target string) (p2PostgresRestartReceipt, error) {
	return e.receiptForResource(arm.Resource, armSHA, target)
}

func (e p2PostgresRestartEvidence) receiptForResource(armedResource, armSHA, target string) (p2PostgresRestartReceipt, error) {
	if e.ArmSHA != armSHA || !strings.EqualFold(armedResource, target) || !p1UUIDPattern.MatchString(e.Correlation) {
		return p2PostgresRestartReceipt{}, errors.New("Azure restart evidence does not identify the armed dispatch")
	}
	var started, finished p2PostgresActivityEvent
	for _, ev := range e.Events {
		if !strings.EqualFold(ev.Correlation, e.Correlation) || !strings.EqualFold(ev.Operation, p2PostgresRestartAction) {
			continue
		}
		if !strings.EqualFold(ev.Resource, target) || ev.Category != "Administrative" ||
			!p1UUIDPattern.MatchString(ev.ID) || ev.At.IsZero() || ev.Visible.Before(ev.At) {
			return p2PostgresRestartReceipt{}, errors.New("correlated restart activity is malformed or names another VM")
		}
		switch ev.Status {
		case "Started":
			if started.ID != "" {
				return p2PostgresRestartReceipt{}, errors.New("ambiguous Azure restart start events")
			}
			started = ev
		case "Succeeded":
			if finished.ID != "" {
				return p2PostgresRestartReceipt{}, errors.New("ambiguous Azure restart terminal events")
			}
			finished = ev
		case "Accepted", "In Progress":
		default:
			return p2PostgresRestartReceipt{}, fmt.Errorf("unexpected Azure restart status %q", ev.Status)
		}
	}
	if started.ID == "" || finished.ID == "" || started.ID == finished.ID || !finished.At.After(started.At) {
		return p2PostgresRestartReceipt{}, errors.New("require distinct Azure restart start and success events in order")
	}
	visible := finished.Visible
	if started.Visible.After(visible) {
		visible = started.Visible
	}
	return p2PostgresRestartReceipt{
		ArmSHA: armSHA, Resource: target, Correlation: e.Correlation, Operation: p2PostgresRestartAction, Status: "Succeeded",
		StartedEventID: started.ID, FinishedEventID: finished.ID, Started: started.At, Finished: finished.At, Visible: visible,
	}, nil
}

func (a p2PostgresMigrationAdmission) validateRestartTiming(arm p2PostgresFaultArm, receipt p2PostgresRestartReceipt, resumeAt time.Time) error {
	if !strings.EqualFold(receipt.Resource, a.faultTarget()) ||
		receipt.Started.Before(arm.At) || receipt.Started.Sub(arm.At) > 2*time.Minute ||
		receipt.Visible.Before(receipt.Finished) || resumeAt.Before(receipt.Visible) ||
		resumeAt.Sub(receipt.Started) >= 15*time.Minute || !resumeAt.Before(a.Deadline.Add(-15*time.Minute)) {
		return errors.New("require a timely Azure restart of only the armed, lease-scoped VM")
	}
	return nil
}

func (a p2PostgresMigrationAdmission) validateRecovery(arm p2PostgresFaultArm, receipt p2PostgresRestartReceipt,
	before meta.Job, after p2PostgresIncarnation, resumeAt time.Time,
) error {
	if err := a.validateRestartTiming(arm, receipt, resumeAt); err != nil {
		return err
	}
	old := arm.Incarnation
	if !p1UUIDPattern.MatchString(old.LoaderBoot) || !p1UUIDPattern.MatchString(after.LoaderBoot) ||
		old.SourceBoot.IsZero() || after.SourceBoot.IsZero() ||
		(a.Major == 17 && (after.LoaderBoot != old.LoaderBoot || !after.SourceBoot.After(old.SourceBoot) || after.SourceBoot.Before(receipt.Started))) ||
		(a.Major == 18 && (after.LoaderBoot == old.LoaderBoot || !after.SourceBoot.Equal(old.SourceBoot))) {
		return errors.New("guest incarnations did not prove the source-only or loader-only restart")
	}
	minRows, maxRows := p2PostgresFaultWindow(a.Major, p2CSVBaseRows)
	return validateP2RestartCheckpoint(arm.ID, arm.Checkpoint, before, minRows, maxRows)
}

func validateP2RestartCheckpoint(id string, cp, before meta.Job, minRows, maxRows int64) error {
	if cp.Status != meta.JobRunning || (before.Status != meta.JobRunning && before.Status != meta.JobFailed) ||
		cp.ID != id || before.ID != id || !p1SHA.MatchString(cp.ConfigFingerprint) ||
		before.ConfigFingerprint != cp.ConfigFingerprint || cp.GraphGenerationID <= 0 ||
		before.GraphGenerationID != cp.GraphGenerationID || cp.CommittedRows < minRows ||
		before.CommittedRows < cp.CommittedRows || before.CommittedRows >= maxRows ||
		cp.NextBatchID <= 1 || before.NextBatchID < cp.NextBatchID || cp.ResumeToken == "" || before.ResumeToken == "" ||
		(before.NextBatchID == cp.NextBatchID && (before.ResumeToken != cp.ResumeToken || before.CommittedRows != cp.CommittedRows)) ||
		cp.RejectedRows != 0 || cp.SourceRejectedRows != 0 || before.RejectedRows != 0 || before.SourceRejectedRows != 0 {
		return errors.New("restart did not preserve the armed job, configuration, graph generation and fault window")
	}
	return nil
}

func p2PostgresSyncJSON(t *testing.T, path string, value any) {
	t.Helper()
	if err := p2PostgresPublishJSON(path, value); err != nil {
		t.Fatal(err)
	}
}

func p2PostgresPublishJSON(path string, value any) (err error) {
	dir := filepath.Dir(path)
	f, err := os.CreateTemp(dir, ".postgresql-recovery-*")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.Remove(f.Name())) }()
	writeErr := json.NewEncoder(f).Encode(value)
	if writeErr == nil {
		writeErr = f.Sync()
	}
	if err := errors.Join(writeErr, f.Close()); err != nil {
		return err
	}
	// The dispatcher must never see a partially written or replaced fault arm.
	if err := os.Link(f.Name(), path); err != nil {
		return err
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	return errors.Join(d.Sync(), d.Close())
}

func p2ConfirmPostgresSourceExit(t *testing.T, ctx context.Context, a p2PostgresMigrationAdmission, jobID string, loadErr error) {
	t.Helper()
	armPath := filepath.Join(p2PostgresResultDir, "recovery-arm.json")
	var arm p2PostgresFaultArm
	p1ReadJSON(t, armPath, &arm)
	if arm.ID != jobID || arm.Admission != p1FileSHA(t, os.Getenv(p2PostgresMigrationEnv)) ||
		!strings.EqualFold(arm.Resource, a.faultTarget()) {
		t.Fatal("source exit did not follow the original armed job")
	}
	probe, stop := context.WithTimeout(ctx, 3*time.Second)
	defer stop()
	conn, err := pgx.Connect(probe, a.readerDSN())
	if err == nil {
		if err := conn.Close(probe); err != nil {
			p1DatabaseFailure(t, "close the source availability probe", err)
		}
		t.Fatal("original worker failed but the admitted PostgreSQL source is still available")
	}
	reason := p2PostgresSourceDisconnect(loadErr, err)
	if reason == "" || ctx.Err() != nil {
		t.Fatal("original worker did not prove a PostgreSQL source read interruption")
	}
	p2PostgresSyncJSON(t, filepath.Join(p2PostgresResultDir, "recovery-initial", "source-exit.json"),
		p2PostgresSourceExit{ID: jobID, Arm: p1FileSHA(t, armPath), At: time.Now().UTC(), Reason: reason})
}

func p2ReadPostgresIncarnation(t *testing.T, ctx context.Context, a p2PostgresMigrationAdmission) p2PostgresIncarnation {
	t.Helper()
	raw, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	boot := strings.TrimSpace(string(raw))
	if err != nil || !p1UUIDPattern.MatchString(boot) {
		t.Fatal("require the loader's Linux boot ID")
	}
	probe, stop := context.WithTimeout(ctx, 30*time.Second)
	defer stop()
	conn, err := pgx.Connect(probe, a.readerDSN())
	if err != nil {
		p1DatabaseFailure(t, "authenticated PostgreSQL source restart probe", err)
	}
	defer conn.Close(context.Background())
	var source p2PostgresSourceEvidence
	p1ReadJSON(t, p2PostgresSourceBefore, &source)
	wire, ok := conn.PgConn().Conn().(*tls.Conn)
	if !ok {
		t.Fatal("restart probe is not a mutual-TLS connection")
	}
	peers := wire.ConnectionState().PeerCertificates
	if len(peers) == 0 {
		t.Fatal("restart probe has no server certificate")
	}
	presented := sha256.Sum256(peers[0].Raw)
	if hex.EncodeToString(presented[:]) != source.Certificate {
		t.Fatal("restart probe reached a different source certificate")
	}
	var started time.Time
	if err := conn.QueryRow(probe, `SELECT pg_postmaster_start_time() WHERE current_user = 'p2_reader'
		AND current_setting('server_version_num') = '170006' AND current_setting('transaction_read_only') = 'on'`).
		Scan(&started); err != nil {
		p1DatabaseFailure(t, "PostgreSQL source incarnation", err)
	}
	return p2PostgresIncarnation{LoaderBoot: boot, SourceBoot: started.UTC()}
}

func (a p2PostgresMigrationAdmission) matchesCleanAdmission(clean p2PostgresMigrationAdmission) bool {
	a.Deadline, clean.Deadline = a.Deadline.UTC(), clean.Deadline.UTC()
	a.WriterReady, clean.WriterReady = a.WriterReady.UTC(), clean.WriterReady.UTC()
	return a == clean
}

func TestHorizonDBP2PostgreSQLMigrateRecovery(t *testing.T) {
	phase := os.Getenv(p2PostgresRecoveryEnv)
	if phase == "" || os.Getenv(p2PostgresWorkerEnv) != "" {
		t.Skip("explicit P2 PostgreSQL recovery phase required")
	}
	if phase != "initial" && phase != "resume" {
		t.Fatal("expected initial or resume recovery phase")
	}
	a := readP2PostgresMigrationAdmission(t)
	aSHA := p1FileSHA(t, os.Getenv(p2PostgresMigrationEnv))
	var cleanAdmission p2PostgresMigrationAdmission
	p1ReadJSON(t, filepath.Join(p2PostgresResultDir, "admission.json"), &cleanAdmission)
	if !a.matchesCleanAdmission(cleanAdmission) {
		t.Fatal("recovery requires the same clean-phase admission")
	}
	var clean p2PostgresCleanReceipt
	p1ReadJSON(t, p2PostgresTargetReceipt, &clean)
	var suite p2PostgresCleanSuiteReceipt
	p1ReadJSON(t, p2PostgresSuiteReceipt, &suite)
	if err := suite.validate(a, clean, p1FileSHA(t, p2PostgresTargetReceipt), p1FileSHA(t, p2PostgresSourceAfter), time.Now()); err != nil {
		t.Fatal(err)
	}
	cases := p2CSVCases()
	c := cases[len(cases)-1]
	path := filepath.Join(p2PostgresResultDir, c.name+".json")
	identityPath := filepath.Join(p2PostgresResultDir, "recovery-identity.json")
	armPath := filepath.Join(p2PostgresResultDir, "recovery-arm.json")
	now := time.Now().UTC()
	identity := p2PostgresRecoveryIdentity{Started: now, Admission: aSHA}
	if phase == "resume" {
		p1ReadJSON(t, identityPath, &identity)
		if !p1UUIDPattern.MatchString(identity.ID) || identity.Config != p1FileSHA(t, path) || identity.Admission != aSHA ||
			!identity.Started.After(suite.Finished) {
			t.Fatal("recovery cannot change job identity, configuration, or original admission")
		}
	}
	deadline, err := p2PostgresRecoveryDeadline(identity.Started, now, a.Deadline, c.bound)
	if err != nil {
		t.Fatal(err)
	}
	var arm p2PostgresFaultArm
	var receipt p2PostgresRestartReceipt
	if phase == "resume" {
		var evidence p2PostgresRestartEvidence
		p1ReadJSON(t, armPath, &arm)
		armSHA := p1FileSHA(t, armPath)
		if arm.p2PostgresRecoveryIdentity != identity || arm.At.Before(identity.Started) {
			t.Fatal("armed job differs from the original recovery identity")
		}
		p1ReadJSON(t, os.Getenv("AGEFREIGHTER_HORIZON_P2_POSTGRES_RESTART_RECEIPT"), &evidence)
		receipt, err = evidence.receipt(arm, armSHA, a.faultTarget())
		if err != nil {
			t.Fatal(err)
		}
		if err := a.validateRestartTiming(arm, receipt, time.Now().UTC()); err != nil {
			t.Fatal(err)
		}
		if a.Major == 17 {
			var exited p2PostgresSourceExit
			p1ReadJSON(t, filepath.Join(p2PostgresResultDir, "recovery-initial", "interrupted.json"), &exited)
			if err := exited.validate(identity.ID, armSHA, receipt); err != nil {
				t.Fatal(err)
			}
		}
	}
	if !t.Run("target", func(t *testing.T) {
		runP2PostgresRecoveryTarget(t, a, c, identity, arm, receipt, phase, deadline, clean.Active)
	}) {
		t.Fatal("PostgreSQL recovery target phase failed")
	}
	if phase == "initial" {
		return
	}

	sourceDeadline, err := p2PostgresSourceAfterDeadline(time.Now(), a.Deadline)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), sourceDeadline)
	defer cancel()
	verifyP2PostgresSource(t, ctx, a.p2PostgresSourceAdmission, "recovery-after", a.Before)
	suiteReceipt := p2PostgresRecoverySuiteReceipt{
		ID: identity.ID, CleanSuite: p1FileSHA(t, p2PostgresSuiteReceipt),
		Resume:      p1FileSHA(t, filepath.Join(p2PostgresResumeDir, "resume-started.json")),
		Target:      p1FileSHA(t, filepath.Join(p2PostgresResumeDir, "verification.json")),
		SourceAfter: p1FileSHA(t, filepath.Join(p2CSVEvidenceDir, "postgresql-source-recovery-after", "receipt.json")),
		Finished:    time.Now().UTC(),
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("PostgreSQL recovery suite missed the source-after window: %v", err)
	}
	p2PostgresSyncJSON(t, filepath.Join(p2PostgresResumeDir, "recovery-suite.json"), suiteReceipt)
}

func runP2PostgresRecoveryTarget(t *testing.T, a p2PostgresMigrationAdmission, c p1Case, identity p2PostgresRecoveryIdentity,
	arm p2PostgresFaultArm, receipt p2PostgresRestartReceipt, phase string, deadline time.Time, active int64,
) {
	t.Helper()
	path := filepath.Join(p2PostgresResultDir, c.name+".json")
	identityPath := filepath.Join(p2PostgresResultDir, "recovery-identity.json")
	armPath := filepath.Join(p2PostgresResultDir, "recovery-arm.json")
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	output := filepath.Join(p2PostgresResultDir, "recovery-"+phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	requireHorizonTmpfs(t)
	secretDir := filepath.Dir(p2PostgresRecoveryDSN)
	if err := os.Mkdir(secretDir, 0700); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.Remove(p2PostgresRecoveryDSN); err != nil && !errors.Is(err, os.ErrNotExist) {
			t.Error(err)
		}
		if err := os.Remove(secretDir); err != nil {
			t.Error(err)
		}
	})
	if phase == "initial" {
		var export portable.Manifest
		p1ReadJSON(t, filepath.Join(p2CSVFixtureDir, "csv-base", portable.ManifestFilename), &export)
		if export.Version != 1 || export.FixtureRoot != p2CSVRoots["base"].raw || export.Plan.Phase != "p2" {
			t.Fatal("recovery requires the original P2 base fixture")
		}
		p2PostgresSyncJSON(t, path, p2PostgresJob(a, c, export, p2PostgresRecoveryDSN))
		identity.ID, identity.Config = horizonModeJobID(t), p1FileSHA(t, path)
		p2PostgresSyncJSON(t, identityPath, identity)
	}
	legacy := p1Admission{Host: a.Host, Deadline: a.Deadline, IdentityClientID: a.Identity, WriterReadyAt: a.WriterReady,
		FixtureDir: p2CSVFixtureDir, Output: output, TokenValidThroughLease: true}
	defer startHorizonCredentials(t, ctx, cancel, legacy, a.database(), a.worker(), p2PostgresRecoveryDSN)()
	conn := connectP1(t, ctx, p2PostgresRecoveryDSN, a.Host)
	defer conn.Close(context.Background())
	if !p2WriterContract(t, ctx, conn, a.Major, a.worker(), a.database()) {
		t.Fatal("recovery cannot switch writers")
	}
	incarnation := p2ReadPostgresIncarnation(t, ctx, a)
	var started time.Time
	stopMonitor := startHorizonTelemetry(t, ctx, cancel, legacy, a.worker(), a.writerID(), a.Identity, p2CSVStorageLimit, false, 8*time.Minute)
	defer func() { stopMonitor(started) }()

	run := func(sample meta.Job, controls horizonCSVControls) {
		workerCase := c
		workerCase.recovery = false
		started = time.Now().UTC()
		runHorizonCSVProcess(t, ctx, conn, output, workerCase, path, identity.ID, false, sample,
			"^TestHorizonDBP2PostgreSQLMigrationWorker$", []string{p2PostgresWorkerEnv + "=resume-" + phase,
				"AGEFREIGHTER_HORIZON_P2_JOB_ID=" + identity.ID}, controls)
	}
	minRows, maxRows := p2PostgresFaultWindow(a.Major, c.rows)
	if phase == "initial" {
		var armed bool
		var expectedExit bool
		run(meta.Job{}, horizonCSVControls{liveRSS: true, checkpoint: func(sampleCtx context.Context, current meta.Job) error {
			if current.CommittedRows >= maxRows {
				return errors.New("recovery worker exceeded the admitted fault window without interruption")
			}
			if current.CommittedRows >= minRows && !armed {
				probe, stop := context.WithTimeout(sampleCtx, 10*time.Second)
				checkpoint, err := app.Status(probe, path, identity.ID)
				stop()
				if err != nil {
					return fmt.Errorf("read durable fault arm checkpoint: %T", err)
				}
				if checkpoint.Status != meta.JobRunning || checkpoint.CommittedRows < current.CommittedRows || checkpoint.CommittedRows >= maxRows ||
					checkpoint.ResumeToken == "" || checkpoint.NextBatchID <= 1 ||
					!p1SHA.MatchString(checkpoint.ConfigFingerprint) || checkpoint.GraphGenerationID <= 0 {
					return errors.New("recovery worker lacks a valid fault arm checkpoint")
				}
				checkpoint.ErrorMessage = ""
				p2PostgresSyncJSON(t, armPath, p2PostgresFaultArm{p2PostgresRecoveryIdentity: identity, At: time.Now().UTC(),
					Resource: a.faultTarget(), Incarnation: incarnation, Checkpoint: checkpoint})
				// The arm filename is visible before its directory sync completes.
				digest := p1FileSHA(t, armPath)
				p2PostgresSyncJSON(t, filepath.Join(p2PostgresResultDir, "recovery-arm-ready.json"),
					map[string]string{"recoveryArmSha256": digest})
				t.Logf("P2_POSTGRESQL_RECOVERY_ARMED %s", digest)
				armed = true
			}
			return nil
		}, allowedExit: func(err error) bool {
			var exit *exec.ExitError
			expectedExit = a.Major == 17 && armed && errors.As(err, &exit) && exit.ExitCode() == p2PostgresSourceFaultExit
			return expectedExit
		}})
		if !expectedExit {
			t.Fatal("initial worker exited without the required external interruption")
		}
		var exited p2PostgresSourceExit
		p1ReadJSON(t, filepath.Join(output, "source-exit.json"), &exited)
		if exited.ID != identity.ID || exited.Arm != p1FileSHA(t, armPath) || exited.At.Before(identity.Started) {
			t.Fatal("source exit evidence does not belong to the initial worker")
		}
		p2PostgresSyncJSON(t, filepath.Join(output, "interrupted.json"), exited)
		return
	}
	before, err := app.Status(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "recover original target checkpoint", err)
	}
	verifiedAt := time.Now().UTC()
	if err := a.validateRecovery(arm, receipt, before, incarnation, verifiedAt); err != nil {
		t.Fatal(err)
	}
	before.ErrorMessage = ""
	p2PostgresSyncJSON(t, filepath.Join(output, "resume-restart.json"),
		p2PostgresResumePermit{ID: identity.ID, Restart: receipt, After: incarnation, Checkpoint: before, Verified: verifiedAt})
	run(before, horizonCSVControls{liveRSS: true})
	var result app.LoadResult
	p1ReadJSON(t, filepath.Join(p2PostgresResultDir, c.name+"-load.json"), &result)
	stored, err := app.Verify(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "verify resumed PostgreSQL job", err)
	}
	if err := validateHorizonCommit(c, identity.ID, active, before, stored, result, minRows, maxRows); err != nil {
		t.Fatal(err)
	}
	dsn, err := os.ReadFile(p2PostgresRecoveryDSN)
	if err != nil {
		t.Fatal("private writer connection is unavailable")
	}
	base := filepath.Join(p2CSVFixtureDir, "raw", "base", "manifest.json")
	actual, err := rangedigest.ScaleScenarioTargetManifest(ctx, string(dsn), rangedigest.Scenario{Base: base}, identity.ID, 100_000, false)
	if err != nil {
		p1DatabaseFailure(t, "independent recovered graph digest", err)
	}
	var fixture p2CSVFixtureReceipt
	p1ReadJSON(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json"), &fixture)
	oraclePath := filepath.Join(p2CSVEvidenceDir, "base-digest.json")
	if p1FileSHA(t, oraclePath) != fixture.Datasets["base"].OracleSHA256 || fixture.DeltaTool != a.DeltaTool {
		t.Fatal("independent base digest changed since clean qualification")
	}
	var oracle rangedigest.Manifest
	p1ReadJSON(t, oraclePath, &oracle)
	if oracle.RootSHA256 != p2CSVRoots["base"].canonical || oracle.RecordCount != p2CSVBaseRows {
		t.Fatal("recovery oracle differs from the original full fixture")
	}
	comparison, err := rangedigest.Compare(oracle, actual)
	writeTinyJSON(t, filepath.Join(output, "verification.json"), map[string]any{
		"jobId": identity.ID, "before": before, "after": stored, "actual": actual, "comparison": comparison,
	})
	if err != nil {
		t.Fatal(err)
	}
	measureP2CSVBatchLatency(t, ctx, conn, output, c, identity.ID)
}

func TestHorizonDBP2PostgreSQLRecoveryAdmission(t *testing.T) {
	var admission p2PostgresMigrationAdmission
	if err := json.Unmarshal([]byte(`{
		"deadlineUtc":"2026-11-28T17:45:00+00:00",
		"writerReadyAtUtc":"2026-11-28T04:04:37.489879+00:00",
		"leaseId":"00000000-0000-4000-8000-000000000001"
	}`), &admission); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "admission.json")
	writeTinyJSON(t, path, admission)
	var clean p2PostgresMigrationAdmission
	p1ReadJSON(t, path, &clean)
	if !admission.matchesCleanAdmission(clean) {
		t.Fatal("rejected original admission after the clean JSON round trip")
	}
	for _, tc := range []struct {
		name   string
		change func(*p2PostgresMigrationAdmission)
	}{
		{"deadline", func(a *p2PostgresMigrationAdmission) { a.Deadline = a.Deadline.Add(time.Nanosecond) }},
		{"writer readiness", func(a *p2PostgresMigrationAdmission) { a.WriterReady = a.WriterReady.Add(time.Nanosecond) }},
		{"lease", func(a *p2PostgresMigrationAdmission) { a.Lease = "00000000-0000-4000-8000-000000000002" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			changed := clean
			tc.change(&changed)
			if admission.matchesCleanAdmission(changed) {
				t.Fatal("accepted a different clean admission")
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLRecoveryDeadline(t *testing.T) {
	started := time.Date(2026, 11, 27, 0, 0, 0, 0, time.UTC)
	budget := 3 * time.Hour
	lease := started.Add(5*time.Hour + time.Minute)
	want := started.Add(budget)
	for _, current := range []time.Time{started, started.Add(time.Hour)} {
		if got, err := p2PostgresRecoveryDeadline(started, current, lease, budget); err != nil || !got.Equal(want) {
			t.Fatalf("recovery deadline = %v, %v; want %v on initial and resume", got, err, want)
		}
	}
	for _, tc := range []struct {
		name        string
		now, cutoff time.Time
	}{
		{"source reserve does not fit", started, lease.Add(-time.Second)},
		{"resume cannot extend deadline", want, lease},
		{"unstarted attempt", started.Add(-time.Second), lease},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := p2PostgresRecoveryDeadline(started, tc.now, tc.cutoff, budget); err == nil {
				t.Fatal("admitted an invalid recovery window")
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLFaultProof(t *testing.T) {
	at := time.Now().UTC()
	hash := strings.Repeat("a", 64)
	id := "00000000-0000-4000-8000-000000000001"
	other := "00000000-0000-4000-8000-000000000002"
	for _, major := range []int{17, 18} {
		t.Run(fmt.Sprint(major), func(t *testing.T) {
			a := p2PostgresMigrationAdmission{Subscription: id,
				p2PostgresSourceAdmission: p2PostgresSourceAdmission{Major: major, Wave: "20261201-w02", Deadline: at.Add(time.Hour)}}
			minRows, maxRows := p2PostgresFaultWindow(major, p2CSVBaseRows)
			checkpoint := meta.Job{ID: id, Status: meta.JobRunning, ConfigFingerprint: hash,
				CommittedRows: minRows, GraphGenerationID: 2, NextBatchID: 102, ResumeToken: "before"}
			arm := p2PostgresFaultArm{p2PostgresRecoveryIdentity: p2PostgresRecoveryIdentity{ID: id}, At: at,
				Resource: a.faultTarget(), Checkpoint: checkpoint,
				Incarnation: p2PostgresIncarnation{LoaderBoot: id, SourceBoot: at.Add(-time.Hour)}}
			receipt := p2PostgresRestartReceipt{ArmSHA: hash, Resource: a.faultTarget(), Correlation: other,
				Operation: p2PostgresRestartAction, Status: "Succeeded", Started: at.Add(time.Second),
				Finished: at.Add(time.Minute), Visible: at.Add(90 * time.Second)}
			after := arm.Incarnation
			if major == 17 {
				after.SourceBoot = receipt.Finished
			} else {
				after.LoaderBoot = other
			}
			resume := at.Add(2 * time.Minute)
			if err := a.validateRecovery(arm, receipt, checkpoint, after, resume); err != nil {
				t.Fatal(err)
			}
			permit := p2PostgresResumePermit{ID: id, Restart: receipt, After: after, Checkpoint: checkpoint, Verified: resume}
			limit := receipt.Started.Add(15 * time.Minute)
			if err := permit.validate(a, arm, id, hash, limit.Add(-time.Millisecond)); err != nil {
				t.Fatal(err)
			}
			if permit.validate(a, arm, id, hash, limit) == nil {
				t.Fatal("a timely parent read cannot admit a late resume worker")
			}
			if permit.validate(a, arm, id, strings.Repeat("b", 64), resume) == nil {
				t.Fatal("worker admitted a permit for a different arm")
			}
			wrongTarget := receipt
			wrongTarget.Resource += "-other"
			oldWave := receipt
			oldWave.Resource = strings.ReplaceAll(receipt.Resource, "20261201-w02", p2PostgresFirstWave)
			wrongCheckpoint := checkpoint
			wrongCheckpoint.CommittedRows = maxRows
			wrongConfig := checkpoint
			wrongConfig.ConfigFingerprint = strings.Repeat("b", 64)
			for _, bad := range []struct {
				r p2PostgresRestartReceipt
				c meta.Job
				i p2PostgresIncarnation
				t time.Time
			}{
				{wrongTarget, checkpoint, after, resume},
				{oldWave, checkpoint, after, resume},
				{receipt, checkpoint, arm.Incarnation, resume},
				{receipt, wrongCheckpoint, after, resume},
				{receipt, wrongConfig, after, resume},
				{receipt, checkpoint, after, receipt.Visible.Add(-time.Millisecond)},
				{receipt, checkpoint, after, receipt.Started.Add(15 * time.Minute)},
			} {
				if a.validateRecovery(arm, bad.r, bad.c, bad.i, bad.t) == nil {
					t.Fatal("admitted a wrong VM, unchanged guest, out-of-window checkpoint, changed job or late resume")
				}
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLRestartEvidence(t *testing.T) {
	at := time.Date(2026, 11, 27, 0, 0, 0, 0, time.UTC)
	hash := strings.Repeat("a", 64)
	corr := "00000000-0000-4000-8000-000000000001"
	a := p2PostgresMigrationAdmission{Subscription: corr,
		p2PostgresSourceAdmission: p2PostgresSourceAdmission{Major: 18, Wave: "20261201-w02"}}
	target := a.faultTarget()
	arm := p2PostgresFaultArm{At: at, Resource: target}
	started := p2PostgresActivityEvent{ID: "00000000-0000-4000-8000-000000000002",
		Resource: strings.ToLower(target), Correlation: corr, Category: "Administrative", Operation: p2PostgresRestartAction,
		Status: "Started", At: at.Add(time.Second), Visible: at.Add(2 * time.Minute)}
	finished := started
	finished.ID, finished.Status = "00000000-0000-4000-8000-000000000003", "Succeeded"
	finished.At, finished.Visible = at.Add(30*time.Second), at.Add(time.Minute)
	accepted := started
	accepted.ID, accepted.Status = "00000000-0000-4000-8000-000000000004", "Accepted"
	unrelated := finished
	unrelated.Operation = "Microsoft.Compute/virtualMachines/write"
	e := p2PostgresRestartEvidence{ArmSHA: hash, Correlation: corr,
		Events: []p2PostgresActivityEvent{unrelated, finished, accepted, started}}
	got, err := e.receipt(arm, hash, target)
	if err != nil || got.StartedEventID != started.ID || got.FinishedEventID != finished.ID || !got.Visible.Equal(started.Visible) {
		t.Fatalf("did not derive the receipt from both matching events: %+v, %v", got, err)
	}

	for _, tc := range []struct {
		name string
		edit func(*p2PostgresRestartEvidence)
	}{
		{"wrong arm", func(e *p2PostgresRestartEvidence) { e.ArmSHA = strings.Repeat("b", 64) }},
		{"success has a different correlation", func(e *p2PostgresRestartEvidence) { e.Events[1].Correlation = started.ID }},
		{"same correlation also restarted the source", func(e *p2PostgresRestartEvidence) {
			other := finished
			other.Resource += "-source"
			e.Events = append(e.Events, other)
		}},
		{"duplicate success", func(e *p2PostgresRestartEvidence) { e.Events = append(e.Events, finished) }},
		{"failure under same correlation", func(e *p2PostgresRestartEvidence) { e.Events[2].Status = "Failed" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := e
			bad.Events = append([]p2PostgresActivityEvent(nil), e.Events...)
			tc.edit(&bad)
			if _, err := bad.receipt(arm, hash, target); err == nil {
				t.Fatal("admitted invalid Azure restart evidence")
			}
		})
	}
}

func TestHorizonDBP2PostgreSQLSourceDisconnect(t *testing.T) {
	read := &pipeline.Error{Class: pipeline.ErrorSource, Operation: "read source", Err: errors.New("COPY failed")}
	refused := &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	for _, tc := range []struct {
		name        string
		load, probe error
		want        string
	}{
		{"disconnected COPY", errors.Join(read, errors.New("failed to record job state")), refused, "connection-refused"},
		{"source shutting down", read, &pgconn.PgError{Code: "57P01"}, "57P01"},
		{"source still available", read, nil, ""},
		{"authentication failed", read, &pgconn.PgError{Code: "28P01"}, ""},
		{"target failure", &pipeline.Error{Class: pipeline.ErrorSinkWrite, Err: read.Err}, refused, ""},
		{"source initialization failure", &pipeline.Error{Class: pipeline.ErrorSource, Operation: "close source", Err: read.Err}, refused, ""},
		{"cancelled source read", &pipeline.Error{Class: pipeline.ErrorSource, Operation: "read source", Err: context.Canceled}, refused, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := p2PostgresSourceDisconnect(tc.load, tc.probe); got != tc.want {
				t.Fatalf("source disconnect = %q; want %q", got, tc.want)
			}
		})
	}

	at := time.Date(2026, 11, 27, 0, 0, 0, 0, time.UTC)
	restart := p2PostgresRestartReceipt{Started: at, Finished: at.Add(time.Minute)}
	e := p2PostgresSourceExit{ID: "original", Arm: "armed", At: at.Add(time.Second), Reason: "connection-refused"}
	if err := e.validate(e.ID, e.Arm, restart); err != nil {
		t.Fatal(err)
	}
	e.Reason = ""
	if err := e.validate(e.ID, e.Arm, restart); err == nil {
		t.Fatal("accepted a generic worker exit without source loss evidence")
	}
}

func TestHorizonDBP2PostgreSQLPublishArm(t *testing.T) {
	path := filepath.Join(t.TempDir(), "recovery-arm.json")
	arm := p2PostgresFaultArm{Resource: "first"}
	if err := p2PostgresPublishJSON(path, arm); err != nil {
		t.Fatal(err)
	}
	if err := p2PostgresPublishJSON(path, p2PostgresFaultArm{Resource: "second"}); !errors.Is(err, os.ErrExist) {
		t.Fatalf("cannot overwrite a visible fault arm: %v", err)
	}
	var published p2PostgresFaultArm
	p1ReadJSON(t, path, &published)
	if published.Resource != arm.Resource {
		t.Fatal("second publication replaced the original arm")
	}
}
