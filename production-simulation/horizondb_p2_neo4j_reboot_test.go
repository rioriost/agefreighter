//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2Neo4jRebootPhaseEnv = "AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_PHASE"
	p2Neo4jRebootPinEnv   = "AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_ADMISSION_SHA256"
	p2Neo4jRebootEventEnv = "AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_EVIDENCE_SHA256"
	p2Neo4jRebootChildEnv = "AGEFREIGHTER_HORIZON_P2_NEO4J_REBOOT_WORKER"
	p2Neo4jRebootDir      = p2CSVEvidenceDir + "/neo4j-loader-reboot"
	p2Neo4jRebootIntake   = p2CSVEvidenceDir + "/neo4j-loader-reboot-admission.json"
	p2Neo4jRebootEvents   = p2CSVEvidenceDir + "/neo4j-loader-reboot-events.json"
	p2Neo4jRebootDSN      = "/dev/shm/agefreighter-p2-neo4j-reboot/target.dsn"
	p2Neo4jRebootMin      = p2CSVBaseRows * 75 / 100
	p2Neo4jRebootMax      = p2CSVBaseRows * 80 / 100
)

type p2Neo4jRebootAdmission struct {
	Format  string `json:"format"`
	Source  string `json:"source"`
	Lease   string `json:"leaseId"`
	Writer  string `json:"writerAdmissionSha256"`
	Loader  string `json:"loaderResourceId"`
	Fixture string `json:"loaderFixtureReceiptSha256"`
}

func (a p2Neo4jRebootAdmission) validate(source p2Neo4jAdmission, writer p2Neo4jWriterAdmission, writerSHA string) error {
	loader := fmt.Sprintf("/subscriptions/%s/resourceGroups/rg-agefreighter-horizon-p2-%s-%s-pg%d/providers/Microsoft.Compute/virtualMachines/%s",
		writer.Subscription, source.Wave, source.Source, source.Major, source.worker())
	if a.Format != "agefreighter-horizondb-p2-neo4j-loader-reboot-v1" || a.Source != "neo4j526" || source.Source != a.Source ||
		a.Lease != source.Lease || !p1UUIDPattern.MatchString(a.Lease) || a.Writer != writerSHA || !p1SHA.MatchString(writerSHA) ||
		a.Loader != loader || !p1SHA.MatchString(a.Fixture) {
		return errors.New("require a separate Neo4j 5.26 reboot admission for the exact loader, lease, writer and fixture")
	}
	return nil
}

type p2Neo4jRebootArm struct {
	p2PostgresRecoveryIdentity
	At         time.Time `json:"observedAtUtc"`
	Resource   string    `json:"restartResourceId"`
	LoaderBoot string    `json:"loaderBootId"`
	Checkpoint meta.Job  `json:"checkpoint"`
}

func (a p2Neo4jRebootArm) restart(e p2PostgresRestartEvidence, armSHA, resource, boot string, now, deadline time.Time) (p2PostgresRestartReceipt, error) {
	if len(e.Events) != 2 {
		return p2PostgresRestartReceipt{}, errors.New("require exactly one Neo4j loader restart's two terminal events")
	}
	r, err := e.receiptForResource(a.Resource, armSHA, resource)
	if err != nil {
		return r, err
	}
	if !p1UUIDPattern.MatchString(a.LoaderBoot) || !p1UUIDPattern.MatchString(boot) || boot == a.LoaderBoot ||
		a.At.Before(a.Started) || r.Started.Before(a.At) || r.Started.Sub(a.At) >= 2*time.Minute ||
		now.Before(r.Visible) || now.Sub(r.Started) >= 15*time.Minute || !now.Before(deadline) {
		return r, errors.New("require a new loader boot and correlated restart in the original Neo4j window")
	}
	return r, nil
}

func validateP2Neo4jRebootCheckpoint(id string, armed, durable meta.Job) error {
	if durable.CommittedBytes < armed.CommittedBytes {
		return errors.New("Neo4j reboot checkpoint bytes regressed")
	}
	return validateP2RestartCheckpoint(id, armed, durable, p2Neo4jRebootMin, p2Neo4jRebootMax)
}

func readP2Neo4jRebootAdmission(t *testing.T, source p2Neo4jAdmission, writer p2Neo4jWriterAdmission) (p2Neo4jRebootAdmission, string) {
	t.Helper()
	requireP2Neo4jPrivateAdmission(t, p2Neo4jRebootIntake)
	requireP2Neo4jPrivateAdmission(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json"))
	digest := p1FileSHA(t, p2Neo4jRebootIntake)
	var admission p2Neo4jRebootAdmission
	p1ReadJSON(t, p2Neo4jRebootIntake, &admission)
	if digest != os.Getenv(p2Neo4jRebootPinEnv) ||
		admission.Fixture != p1FileSHA(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json")) {
		t.Fatal("Neo4j loader reboot admission or fixture changed")
	}
	if err := admission.validate(source, writer, p1FileSHA(t, os.Getenv(p2Neo4jMigrationEnv))); err != nil {
		t.Fatal(err)
	}
	return admission, digest
}

func p2Neo4jRebootTarget(source p2Neo4jAdmission, writer p2Neo4jWriterAdmission) p2CleanTarget {
	target := writer.target(source)
	target.database += "_loader_reboot"
	return target
}

func p2Neo4jRebootProof(t *testing.T, admission p2Neo4jRebootAdmission, identity p2PostgresRecoveryIdentity,
	now, deadline time.Time,
) (p2Neo4jRebootArm, p2PostgresRestartReceipt, string, string) {
	t.Helper()
	armPath := filepath.Join(p2Neo4jRebootDir, "recovery-arm.json")
	readyPath := filepath.Join(p2Neo4jRebootDir, "recovery-arm-ready.json")
	for _, path := range []string{armPath, readyPath, p2Neo4jRebootEvents} {
		requireP2Neo4jPrivateAdmission(t, path)
	}
	var arm p2Neo4jRebootArm
	var evidence p2PostgresRestartEvidence
	var ready struct {
		ArmSHA string `json:"recoveryArmSha256"`
	}
	p1ReadJSON(t, armPath, &arm)
	p1ReadJSON(t, readyPath, &ready)
	p1ReadJSON(t, p2Neo4jRebootEvents, &evidence)
	armSHA := p1FileSHA(t, armPath)
	if armSHA != ready.ArmSHA || p1FileSHA(t, p2Neo4jRebootEvents) != os.Getenv(p2Neo4jRebootEventEnv) ||
		arm.p2PostgresRecoveryIdentity != identity {
		t.Fatal("restart evidence does not bind the original Neo4j recovery job")
	}
	boot := p2Neo4jLoaderBoot(t)
	restart, err := arm.restart(evidence, armSHA, admission.Loader, boot, now, deadline)
	if err != nil {
		t.Fatal(err)
	}
	return arm, restart, armSHA, boot
}

func p2Neo4jLoaderBoot(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	boot := strings.TrimSpace(string(raw))
	if err != nil || !p1UUIDPattern.MatchString(boot) {
		t.Fatal("require the original Neo4j loader's Linux boot ID")
	}
	return boot
}

func p2Neo4jRebootIdentity(t *testing.T, path, digest string, after time.Time) p2PostgresRecoveryIdentity {
	t.Helper()
	var identity p2PostgresRecoveryIdentity
	identityPath := filepath.Join(p2Neo4jRebootDir, "recovery-identity.json")
	requireP2Neo4jPrivateAdmission(t, identityPath)
	requireP2Neo4jPrivateAdmission(t, path)
	p1ReadJSON(t, identityPath, &identity)
	if !p1UUIDPattern.MatchString(identity.ID) || identity.Config != p1FileSHA(t, path) ||
		identity.Admission != digest || identity.Started.Before(after) {
		t.Fatal("require the same Neo4j recovery job and frozen configuration")
	}
	return identity
}

func TestHorizonDBP2Neo4jMigrateLoaderReboot(t *testing.T) {
	phase := os.Getenv(p2Neo4jRebootPhaseEnv)
	if phase == "" || os.Getenv(p2Neo4jRebootChildEnv) != "" {
		t.Skip("explicit Neo4j 5.26 loader reboot phase required")
	}
	if (phase != "initial" && phase != "resume") || p2Neo4jAdmittedRecovery(t) != "" || os.Getenv(p2Neo4jWorkerEnv) != "" {
		t.Fatal("admit exactly one Neo4j loader reboot phase")
	}
	source, sourceSHA, writer := readP2Neo4jMigration(t)
	admission, digest := readP2Neo4jRebootAdmission(t, source, writer)
	beforeSource := readP2Neo4jBefore(t, source, sourceSHA, writer.Before, time.Now())
	target, c := p2Neo4jRebootTarget(source, writer), p2Neo4jRecoveryCase()
	path := filepath.Join(p2Neo4jRebootDir, c.name+".json")
	now := time.Now().UTC()
	identity := p2PostgresRecoveryIdentity{Started: now, Admission: digest}
	if phase == "resume" {
		identity = p2Neo4jRebootIdentity(t, path, digest, writer.WriterReady)
	}
	deadline := identity.Started.Add(c.bound)
	if identity.Started.After(now) || !now.Before(deadline) ||
		deadline.After(p2Neo4jTargetDeadline(source.Deadline)) ||
		(phase == "initial" && deadline.Add(p2PostgresSetupReserve).After(p2Neo4jTargetDeadline(source.Deadline))) {
		t.Fatal("Neo4j reboot target and source verification must fit the original lease")
	}
	var arm p2Neo4jRebootArm
	var restart p2PostgresRestartReceipt
	var armSHA, boot string
	if phase == "resume" {
		arm, restart, armSHA, boot = p2Neo4jRebootProof(t, admission, identity, now, deadline)
	} else {
		boot = p2Neo4jLoaderBoot(t)
		if err := os.Mkdir(p2Neo4jRebootDir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(p2Neo4jRebootDir, phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	requireHorizonTmpfs(t)
	secretDir := filepath.Dir(p2Neo4jRebootDSN)
	if err := os.Mkdir(secretDir, 0700); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		for _, path := range []string{p2Neo4jRebootDSN, filepath.Join(secretDir, "postgres.dsn"), secretDir} {
			if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
				t.Error(err)
			}
		}
	})
	credentials := p1Admission{Host: target.host, Deadline: source.Deadline, IdentityClientID: target.identity,
		WriterReadyAt: writer.WriterReady, FixtureDir: p2CSVFixtureDir, Output: output, TokenValidThroughLease: true}
	if phase == "initial" {
		setup, done := context.WithDeadline(ctx, identity.Started.Add(p2PostgresSetupReserve))
		defer done()
		exports := readP2Neo4jFixture(t, source)
		sources := readP2Neo4jSources(t, source, exports)
		requireP2Neo4jFrozen(t, setup, source, sources, exports, readP2Neo4jPassword(t))
		p2Neo4jTargetOracles(t, writer)
		createP2TargetDatabase(t, setup, cancel, credentials, target, filepath.Join(secretDir, "postgres.dsn"))
		if err := os.Rename(filepath.Join(output, "credential-validity.json"),
			filepath.Join(output, "maintenance-credential-validity.json")); err != nil {
			t.Fatal(err)
		}
		p2PostgresSyncJSON(t, path, p2Neo4jJob(c, target, sources[c.dataset], p2Neo4jRebootDSN))
		identity.ID, identity.Config = horizonModeJobID(t), p1FileSHA(t, path)
		p2PostgresSyncJSON(t, filepath.Join(p2Neo4jRebootDir, "recovery-identity.json"), identity)
	}
	var started time.Time
	stopMonitor := startHorizonTelemetry(t, ctx, cancel, credentials, target.worker, target.writer, target.identity, p2CSVStorageLimit, false, 8*time.Minute)
	defer func() {
		if stopMonitor != nil {
			stopMonitor(started)
		}
	}()
	defer startHorizonCredentials(t, ctx, cancel, credentials, target.database, target.worker, p2Neo4jRebootDSN)()
	if phase == "initial" {
		setup, done := context.WithDeadline(ctx, identity.Started.Add(p2PostgresSetupReserve))
		initializeP2TargetDatabase(t, setup, target, p2Neo4jRebootDSN)
		done()
	}
	conn := connectP1(t, ctx, p2Neo4jRebootDSN, target.host)
	defer conn.Close(context.Background())
	if !p2WriterContract(t, ctx, conn, target.major, target.worker, target.database) {
		t.Fatal("reboot cannot switch HorizonDB writers")
	}
	var postgres, ageVersion string
	if err := conn.QueryRow(ctx, `SELECT version(), extversion FROM pg_extension WHERE extname='age'`).Scan(&postgres, &ageVersion); err != nil {
		p1DatabaseFailure(t, "read the original Neo4j reboot target version", err)
	}
	if !strings.HasPrefix(ageVersion, "1.8.") {
		t.Fatal("Neo4j reboot requires Apache AGE 1.8 on the original writer")
	}
	run := func(sample meta.Job, controls horizonCSVControls) {
		workerCase := c
		workerCase.recovery = false
		started = time.Now().UTC()
		runHorizonCSVProcess(t, ctx, conn, output, workerCase, path, identity.ID, phase == "resume", sample,
			"^TestHorizonDBP2Neo4jLoaderRebootWorker$", []string{p2Neo4jRebootChildEnv + "=1"}, controls)
	}
	if phase == "initial" {
		var armed bool
		run(meta.Job{}, horizonCSVControls{liveRSS: true, checkpoint: func(probe context.Context, sample meta.Job) error {
			if sample.CommittedRows >= p2Neo4jRebootMax {
				return errors.New("passed the Neo4j reboot checkpoint without the approved interruption")
			}
			if sample.CommittedRows < p2Neo4jRebootMin || armed {
				return nil
			}
			point, stop := context.WithTimeout(probe, 10*time.Second)
			defer stop()
			if err := freezeP2RebootWorkers(identity.ID); err != nil {
				return fmt.Errorf("freeze Neo4j reboot worker: %w", err)
			}
			cp, err := app.Status(point, path, identity.ID)
			if err != nil {
				return fmt.Errorf("read durable Neo4j reboot checkpoint: %T", err)
			}
			if cp.CommittedRows < sample.CommittedRows ||
				validateP2Neo4jRebootCheckpoint(identity.ID, cp, cp) != nil {
				return errors.New("Neo4j reboot requires the original durable job at 75--<80%")
			}
			cp.ErrorMessage = ""
			armPath := filepath.Join(p2Neo4jRebootDir, "recovery-arm.json")
			p2PostgresSyncJSON(t, armPath, p2Neo4jRebootArm{identity, time.Now().UTC(), admission.Loader, boot, cp})
			p2PostgresSyncJSON(t, filepath.Join(p2Neo4jRebootDir, "recovery-arm-ready.json"),
				map[string]string{"recoveryArmSha256": p1FileSHA(t, armPath)})
			armed = true
			return nil
		}})
		t.Fatal("initial worker exited without the required external loader restart")
	}

	before, err := app.Status(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "read the original Neo4j reboot checkpoint", err)
	}
	if err := validateP2Neo4jRebootCheckpoint(identity.ID, arm.Checkpoint, before); err != nil {
		t.Fatal(err)
	}
	before.ErrorMessage = ""
	run(before, horizonCSVControls{liveRSS: true})
	var result app.LoadResult
	p1ReadJSON(t, filepath.Join(output, "resume-load.json"), &result)
	stored, err := app.Verify(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "verify resumed Neo4j reboot job", err)
	}
	if err := validateHorizonCommit(c, identity.ID, 0, before, stored, result, p2Neo4jRebootMin, p2Neo4jRebootMax); err != nil {
		t.Fatal(err)
	}
	stored.ErrorMessage = ""
	paths, oracles := p2Neo4jTargetOracles(t, writer)
	actual := verifyP2CleanDigest(t, ctx, p2Neo4jRebootDSN, "independent Neo4j reboot target digest",
		rangedigest.Scenario{Base: paths["base"]}, identity.ID, false)
	comparison, err := rangedigest.Compare(oracles["base"], actual)
	if err != nil {
		t.Fatal(err)
	}
	measureP2CSVBatchLatency(t, ctx, conn, output, c, identity.ID)
	if err := ctx.Err(); err != nil {
		t.Fatal(err)
	}
	verification := filepath.Join(output, "verification.json")
	p2PostgresSyncJSON(t, verification, map[string]any{
		"jobId": identity.ID, "before": before, "after": stored, "comparison": comparison, "expected": oracles["base"], "actual": actual,
		"postgresql": postgres, "age": ageVersion, "verifiedAtUtc": time.Now().UTC(),
	})
	stopMonitor(started)
	stopMonitor = nil
	after := p2Neo4jSourceAfter(t, source, sourceSHA, beforeSource, "loader-reboot-after")
	p2PostgresSyncJSON(t, filepath.Join(output, "recovery-suite.json"), map[string]any{
		"jobId": identity.ID, "rebootAdmissionSha256": digest, "armSha256": armSHA,
		"restart": restart, "loaderBootId": boot, "sourceBeforeSha256": writer.Before,
		"sourceAfterSha256": p1FileSHA(t, after), "targetVerificationSha256": p1FileSHA(t, verification),
		"resumeStartedSha256": p1FileSHA(t, filepath.Join(output, "resume-started.json")), "finishedAtUtc": time.Now().UTC(),
	})
}

func TestHorizonDBP2Neo4jLoaderRebootWorker(t *testing.T) {
	if os.Getenv(p2Neo4jRebootChildEnv) != "1" {
		t.Skip("explicit Neo4j 5.26 reboot worker required")
	}
	phase := os.Getenv(p2Neo4jRebootPhaseEnv)
	if (phase != "initial" && phase != "resume") || p2Neo4jAdmittedRecovery(t) != "" || os.Getenv(p2Neo4jWorkerEnv) != "" {
		t.Fatal("invalid Neo4j loader reboot worker phase")
	}
	source, _, writer := readP2Neo4jMigration(t)
	admission, digest := readP2Neo4jRebootAdmission(t, source, writer)
	target, c := p2Neo4jRebootTarget(source, writer), p2Neo4jRecoveryCase()
	path := filepath.Join(p2Neo4jRebootDir, c.name+".json")
	identity := p2Neo4jRebootIdentity(t, path, digest, writer.WriterReady)
	deadline := identity.Started.Add(c.bound)
	ctx, stop := context.WithDeadline(t.Context(), deadline)
	defer stop()
	job, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	exports := readP2Neo4jFixture(t, source)
	sources := readP2Neo4jSources(t, source, exports)
	if err := validateP2WorkerJob(job, p2Neo4jJob(c, target, sources[c.dataset], p2Neo4jRebootDSN), target,
		readP2WorkerSecret(t, p2Neo4jRebootDSN)); err != nil {
		t.Fatal(err)
	}
	load := app.LoadWithID
	output := filepath.Join(p2Neo4jRebootDir, phase)
	if phase == "resume" {
		arm, restart, armSHA, boot := p2Neo4jRebootProof(t, admission, identity, time.Now().UTC(), deadline)
		probe, done := context.WithDeadline(ctx, restart.Started.Add(15*time.Minute))
		defer done()
		requireP2Neo4jFrozen(t, probe, source, sources, exports, readP2Neo4jPassword(t))
		stored, err := app.Status(probe, path, identity.ID)
		if err != nil {
			p1DatabaseFailure(t, "Neo4j reboot worker checkpoint", err)
		}
		if err := validateP2Neo4jRebootCheckpoint(identity.ID, arm.Checkpoint, stored); err != nil {
			t.Fatal(err)
		}
		stored.ErrorMessage = ""
		at := time.Now().UTC()
		if !at.Before(restart.Started.Add(15*time.Minute)) || !at.Before(deadline) {
			t.Fatal("Neo4j resume handoff passed the restart window")
		}
		p2PostgresSyncJSON(t, filepath.Join(output, "resume-started.json"), map[string]any{
			"jobId": identity.ID, "armSha256": armSHA, "restartEvidenceSha256": os.Getenv(p2Neo4jRebootEventEnv),
			"loaderBootId": boot, "checkpoint": stored, "resumedAtUtc": at})
		if !time.Now().Before(restart.Started.Add(15 * time.Minute)) {
			t.Fatal("Neo4j resume proof passed the restart window")
		}
		load = app.Resume
	}
	result, err := load(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "Neo4j loader reboot "+phase, err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, phase+"-load.json"), result)
}

func freezeP2RebootWorkers(jobID string) error {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return err
	}
	self := os.Getpid()
	var frozen int
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		var pid int
		if _, err := fmt.Sscanf(entry.Name(), "%d", &pid); err != nil || pid <= 1 || pid == self {
			continue
		}
		cmdline, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "cmdline"))
		if err != nil || !strings.Contains(string(cmdline), "LoaderRebootWorker") {
			continue
		}
		environ, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "environ"))
		if err == nil && jobID != "" && strings.Contains(string(environ), "AGEFREIGHTER_HORIZON_P2_JOB_ID=") &&
			!strings.Contains(string(environ), "AGEFREIGHTER_HORIZON_P2_JOB_ID="+jobID) {
			continue
		}
		if err := syscall.Kill(pid, syscall.SIGSTOP); err == nil {
			frozen++
		}
	}
	if frozen == 0 {
		return errors.New("no active LoaderRebootWorker child found to freeze")
	}
	return nil
}


func TestHorizonDBP2Neo4jLoaderRebootRequiresExactNewBoot(t *testing.T) {
	job := "00000000-0000-0000-0000-000000000001"
	boot := "00000000-0000-0000-0000-000000000002"
	newBoot := "00000000-0000-0000-0000-000000000003"
	resource := "/subscriptions/00000000-0000-0000-0000-000000000004/resourceGroups/rg-agefreighter-horizon-p2-20261202-w01-neo4j526-pg18/providers/Microsoft.Compute/virtualMachines/afhp2-20261202-w01-neo4j526-pg18"
	hash := strings.Repeat("a", 64)
	at := time.Date(2026, 12, 2, 1, 0, 0, 0, time.UTC)
	cp := meta.Job{ID: job, Status: meta.JobRunning, ConfigFingerprint: hash, GraphGenerationID: 7,
		NextBatchID: 2101, ResumeToken: "original", CommittedRows: p2Neo4jRebootMin, CommittedBytes: 123}
	arm := p2Neo4jRebootArm{p2PostgresRecoveryIdentity{ID: job, Started: at.Add(-time.Hour)}, at, resource, boot, cp}
	start := at.Add(time.Second)
	ev := p2PostgresRestartEvidence{ArmSHA: hash, Correlation: job, Events: []p2PostgresActivityEvent{
		{ID: boot, Resource: resource, Correlation: job, Category: "Administrative", Operation: p2PostgresRestartAction, Status: "Started", At: start, Visible: start},
		{ID: newBoot, Resource: resource, Correlation: job, Category: "Administrative", Operation: p2PostgresRestartAction, Status: "Succeeded", At: start.Add(time.Minute), Visible: start.Add(time.Minute)},
	}}
	deadline := at.Add(2 * time.Hour)
	if _, err := arm.restart(ev, hash, resource, newBoot, start.Add(2*time.Minute), deadline); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name, boot, resource, sha string
		now                       time.Time
	}{
		{"same boot", boot, resource, hash, start.Add(time.Minute)},
		{"other VM", newBoot, resource + "-source", hash, start.Add(time.Minute)},
		{"different arm", newBoot, resource, strings.Repeat("b", 64), start.Add(time.Minute)},
		{"unposted success", newBoot, resource, hash, start.Add(59 * time.Second)},
		{"expired", newBoot, resource, hash, start.Add(15 * time.Minute)},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := arm.restart(ev, test.sha, test.resource, test.boot, test.now, deadline); err == nil {
				t.Fatal("admitted an invalid restart")
			}
			extra := ev
			extra.Events = append(extra.Events, ev.Events[0])
			if _, err := arm.restart(extra, hash, resource, newBoot, start.Add(2*time.Minute), deadline); err == nil {
				t.Fatal("admitted an ambiguous restart")
			}
		})
	}
	if err := validateP2Neo4jRebootCheckpoint(job, cp, cp); err != nil {
		t.Fatal(err)
	}
	for _, edit := range []func(*meta.Job){
		func(j *meta.Job) { j.GraphGenerationID++ },
		func(j *meta.Job) { j.ResumeToken = "other" },
		func(j *meta.Job) { j.CommittedBytes-- },
		func(j *meta.Job) { j.CommittedRows = p2Neo4jRebootMax; j.NextBatchID++ },
	} {
		changed := cp
		edit(&changed)
		if err := validateP2Neo4jRebootCheckpoint(job, cp, changed); err == nil {
			t.Fatal("admitted a different or out-of-window checkpoint")
		}
	}
}
