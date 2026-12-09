//go:build linux || darwin

package simulation_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2Neo4jMigrationEnv     = "AGEFREIGHTER_HORIZON_P2_NEO4J_MIGRATION_ADMISSION"
	p2Neo4jRecoveryEnv      = "AGEFREIGHTER_HORIZON_P2_NEO4J_PROCESS_RECOVERY_ADMISSION"
	p2Neo4jWorkerEnv        = "AGEFREIGHTER_HORIZON_P2_NEO4J_WORKER"
	p2Neo4jTargetFaultEnv   = "AGEFREIGHTER_HORIZON_P2_NEO4J_TARGET_RECOVERY_ADMISSION"
	p2Neo4jSourceFaultEnv   = "AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_RECOVERY_ADMISSION"
	p2Neo4jResultDir        = p2CSVEvidenceDir + "/neo4j-results"
	p2Neo4jRecoveryDir      = p2CSVEvidenceDir + "/neo4j-process-recovery"
	p2Neo4jTargetFaultDir   = p2CSVEvidenceDir + "/neo4j-target-recovery"
	p2Neo4jSourceFaultDir   = p2CSVEvidenceDir + "/neo4j-source-recovery"
	p2Neo4jSourceAfterLimit = 3 * time.Hour
	p2Neo4jKillCeiling      = 30
)

type p2Neo4jRecoveryKind string

const (
	p2Neo4jProcessRecovery p2Neo4jRecoveryKind = "process"
	p2Neo4jTargetRecovery  p2Neo4jRecoveryKind = "target"
	p2Neo4jSourceRecovery  p2Neo4jRecoveryKind = "source"
)

type p2Neo4jRecoveryAdmission struct {
	Format           string    `json:"format"`
	Source           string    `json:"source,omitempty"`
	Lease            string    `json:"leaseId"`
	Writer           string    `json:"writerAdmissionSha256"`
	Container        string    `json:"containerId,omitempty"`
	ContainerStarted time.Time `json:"containerStartedAtUtc,omitzero"`
}

func (a p2Neo4jRecoveryAdmission) validate(source p2Neo4jAdmission, writerSHA string, kind p2Neo4jRecoveryKind) error {
	allowed := false
	noContainer := a.Container == "" && a.ContainerStarted.IsZero()
	switch kind {
	case p2Neo4jProcessRecovery:
		allowed = a.Source == "" && source.Source == "neo4j44" && noContainer
	case p2Neo4jTargetRecovery:
		allowed = a.Source == "neo4j526" && source.Source == a.Source && noContainer
	case p2Neo4jSourceRecovery:
		allowed = a.Source == "neo4j44" && source.Source == a.Source && p1SHA.MatchString(a.Container) &&
			!a.ContainerStarted.IsZero() && !a.ContainerStarted.Before(source.Starts) && a.ContainerStarted.Before(source.Deadline)
	}
	if !allowed || a.Format != "agefreighter-horizondb-p2-neo4j-"+string(kind)+"-recovery-v1" ||
		!p1UUIDPattern.MatchString(a.Lease) || a.Lease != source.Lease ||
		!p1SHA.MatchString(writerSHA) || a.Writer != writerSHA {
		return errors.New("recovery requires the exact separately admitted Neo4j fault, source, lease and writer")
	}
	return nil
}

type p2Neo4jWriterAdmission struct {
	Subscription    string            `json:"subscriptionId"`
	Identity        string            `json:"identityClientId"`
	Host            string            `json:"writerHost"`
	WriterReady     time.Time         `json:"writerReadyAtUtc"`
	SourceAdmission string            `json:"sourceAdmissionSha256"`
	Before          string            `json:"sourceBeforeSha256"`
	Oracles         map[string]string `json:"targetOracleSha256"`
	CleanProfile    string            `json:"cleanProfile,omitempty"`
	WriterPrivateIP string            `json:"writerPrivateIPv4,omitempty"`
	WriterSQL       string            `json:"writerSqlSha256,omitempty"`
	LoaderVMID      string            `json:"loaderVmId,omitempty"`
}

const p2Neo4j44CleanProfile = p2Neo4j44CleanWave + "-neo4j44-clean-6h"

func p2Neo4jCleanCases(source p2Neo4jAdmission, profile string) ([]p1Case, time.Duration, error) {
	cases, budget := p2OrdinaryCleanCases()
	if profile == "" {
		return cases, budget, nil
	}
	if profile != p2Neo4j44CleanProfile || !source.approved44CleanLane() {
		return nil, 0, errors.New("Neo4j clean timing profile is not admitted for this route")
	}
	bounds := map[string]time.Duration{
		"create": 105 * time.Minute, "replace": 135 * time.Minute, "append": time.Hour, "upsert": time.Hour,
	}
	budget = 0
	for i := range cases {
		if bound, ok := bounds[cases[i].name]; ok && bound < cases[i].bound {
			cases[i].bound = bound
			budget += bound
		} else {
			return nil, 0, errors.New("Neo4j clean timing profile must only shorten the four admitted clean cases")
		}
	}
	return cases, budget, nil
}

func (a p2Neo4jWriterAdmission) validate(source p2Neo4jAdmission, digest string, now time.Time) error {
	if !p1UUIDPattern.MatchString(a.Subscription) || !p1UUIDPattern.MatchString(a.Identity) ||
		!p1SHA.MatchString(digest) || a.SourceAdmission != digest || !p1SHA.MatchString(a.Before) ||
		!regexp.MustCompile(`^`+source.worker()+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(a.Host) {
		return errors.New("require the independently admitted Neo4j lane, source-before proof and exact HorizonDB writer")
	}
	if a.WriterReady.Before(source.Starts) || !a.WriterReady.Before(now) || len(a.Oracles) != len(p1FixtureOrder) {
		return errors.New("writer and target oracles must be admitted in the original Neo4j lease")
	}
	for _, dataset := range p1FixtureOrder {
		if !p1SHA.MatchString(a.Oracles[dataset]) {
			return fmt.Errorf("require the admitted %s target oracle digest", dataset)
		}
	}
	if a.CleanProfile != "" || a.WriterPrivateIP != "" || a.WriterSQL != "" || a.LoaderVMID != "" {
		ip, err := netip.ParseAddr(a.WriterPrivateIP)
		if a.CleanProfile != p2Neo4j44CleanProfile || !source.approved44CleanLane() || err != nil ||
			!netip.MustParsePrefix("10.86.1.0/24").Contains(ip) || a.WriterPrivateIP != ip.String() ||
			!p1SHA.MatchString(a.WriterSQL) || !p1UUIDPattern.MatchString(a.LoaderVMID) {
			return errors.New("clean timing profile requires the private writer endpoint, SQL proof and original loader VM")
		}
	}
	return nil
}

func (a p2Neo4jWriterAdmission) target(source p2Neo4jAdmission) p2CleanTarget {
	worker := source.worker()
	writer := fmt.Sprintf("/subscriptions/%s/resourceGroups/rg-agefreighter-horizon-p2-%s-%s-pg%d/providers/%s/%s",
		a.Subscription, source.Wave, source.Source, source.Major, p1MetricsProvider, worker)
	database := fmt.Sprintf("hs_p2_%s_%s_pg%d", strings.ReplaceAll(source.Wave, "-", "_"), source.Source, source.Major)
	return p2CleanTarget{
		worker: worker, host: a.Host, writer: writer, database: database, identity: a.Identity,
		output: p2Neo4jResultDir, selector: "^TestHorizonDBP2Neo4jMigrationWorker$", workerEnv: p2Neo4jWorkerEnv,
		major: source.Major, deadline: source.Deadline, writerReady: a.WriterReady,
	}
}

func readP2Neo4jMigration(t *testing.T) (p2Neo4jAdmission, string, p2Neo4jWriterAdmission) {
	t.Helper()
	source, digest := readP2Neo4jAdmission(t, os.Getenv(p2Neo4jAdmissionEnv), false)
	path := os.Getenv(p2Neo4jMigrationEnv)
	requireP2Neo4jPrivateAdmission(t, path)
	var writer p2Neo4jWriterAdmission
	p1ReadJSON(t, path, &writer)
	if err := writer.validate(source, digest, time.Now()); err != nil {
		t.Fatal(err)
	}
	return source, digest, writer
}

func (kind p2Neo4jRecoveryKind) envKey() string {
	switch kind {
	case p2Neo4jTargetRecovery:
		return p2Neo4jTargetFaultEnv
	case p2Neo4jSourceRecovery:
		return p2Neo4jSourceFaultEnv
	case p2Neo4jProcessRecovery:
		return p2Neo4jRecoveryEnv
	default:
		panic("unknown Neo4j recovery kind")
	}
}

func p2Neo4jAdmittedRecovery(t *testing.T) p2Neo4jRecoveryKind {
	t.Helper()
	var selected p2Neo4jRecoveryKind
	for _, kind := range []p2Neo4jRecoveryKind{p2Neo4jProcessRecovery, p2Neo4jTargetRecovery, p2Neo4jSourceRecovery} {
		if os.Getenv(kind.envKey()) != "" {
			if selected != "" {
				t.Fatal("admit exactly one Neo4j recovery fault")
			}
			selected = kind
		}
	}
	return selected
}

func readP2Neo4jRecoveryAdmission(t *testing.T, source p2Neo4jAdmission, kind p2Neo4jRecoveryKind) (p2Neo4jRecoveryAdmission, string) {
	t.Helper()
	path := os.Getenv(kind.envKey())
	requireP2Neo4jPrivateAdmission(t, path)
	var recovery p2Neo4jRecoveryAdmission
	p1ReadJSON(t, path, &recovery)
	if err := recovery.validate(source, p1FileSHA(t, os.Getenv(p2Neo4jMigrationEnv)), kind); err != nil {
		t.Fatal(err)
	}
	return recovery, p1FileSHA(t, path)
}

func p2Neo4jRecoveryCase() p1Case {
	return p1Case{"resume", "base", "base", config.LoadCreate, p2CSVBaseRows, p2CSVBaseRows, 3 * time.Hour, true}
}

func p2Neo4jRecoveryTarget(source p2Neo4jAdmission, writer p2Neo4jWriterAdmission, kind p2Neo4jRecoveryKind) p2CleanTarget {
	target := writer.target(source)
	switch kind {
	case p2Neo4jTargetRecovery:
		target.database += "_target_recovery"
		target.output = p2Neo4jTargetFaultDir
		target.targetConnectivityFault = true
	case p2Neo4jSourceRecovery:
		target.database += "_source_recovery"
		target.output = p2Neo4jSourceFaultDir
	case p2Neo4jProcessRecovery:
		target.database += "_recovery"
		target.output = p2Neo4jRecoveryDir
		target.processFaultCeilingPercent = p2Neo4jKillCeiling
	default:
		panic("unknown Neo4j recovery kind")
	}
	return target
}

type p2Neo4jFault struct {
	JobID       string    `json:"jobId"`
	Signal      string    `json:"signal"`
	Fault       string    `json:"fault"`
	Injected    time.Time `json:"injectedAtUtc"`
	Restored    time.Time `json:"restoredAtUtc"`
	BeforeKill  int64     `json:"committedBeforeKill"`
	BeforeCut   int64     `json:"committedBeforeInterruption"`
	Closed      int       `json:"closedConnections"`
	Denied      int       `json:"rejectedConnections"`
	Rows        int64     `json:"durableCommittedRows"`
	Next        uint64    `json:"durableNextBatch"`
	Checkpoint  string    `json:"durableCheckpoint"`
	Generation  int64     `json:"generation"`
	Config      string    `json:"jobConfigSha256"`
	SourceArm   string    `json:"sourceArmSha256"`
	SourceExit  string    `json:"sourceExitSha256"`
	SourceProof string    `json:"sourceRestartSha256"`
}

func (f p2Neo4jFault) validate(source p2Neo4jAdmission, id string, stored meta.Job, now time.Time, kind p2Neo4jRecoveryKind) error {
	minRows, maxRows := (horizonCSVControls{faultCeilingPercent: p2Neo4jKillCeiling}).faultWindow(p2CSVBaseRows)
	cleared, armed := f.Injected, f.BeforeKill
	var validFault bool
	switch kind {
	case p2Neo4jProcessRecovery:
		validFault = f.Signal == "SIGKILL" && f.Fault == "" && stored.Status == meta.JobRunning
	case p2Neo4jTargetRecovery:
		minRows, maxRows = p2CSVBaseRows*p2TargetFaultFloor/100, p2CSVBaseRows*p2TargetFaultCeiling/100
		cleared, armed = f.Restored, f.BeforeCut
		validFault = f.Fault == p2TargetFaultName && f.Signal == "" && f.Closed > 0 && f.Denied >= 0 &&
			(stored.Status == meta.JobRunning || stored.Status == meta.JobFailed)
	case p2Neo4jSourceRecovery:
		minRows, maxRows = p2CSVBaseRows*p2Neo4jSourceFloor/100, p2CSVBaseRows*p2Neo4jSourceCeiling/100
		cleared, armed = f.Restored, f.BeforeCut
		validFault = f.Fault == p2Neo4jSourceFaultName && f.Signal == "" && stored.Status == meta.JobFailed &&
			p1SHA.MatchString(f.SourceArm) && p1SHA.MatchString(f.SourceExit) && p1SHA.MatchString(f.SourceProof) &&
			p1SHA.MatchString(f.Config) && f.Config == stored.ConfigFingerprint
	}
	if !validFault || f.JobID != id || f.Injected.Before(source.Starts) || cleared.Before(f.Injected) || cleared.After(now) ||
		now.Sub(cleared) >= 15*time.Minute || armed < minRows || f.Rows < armed || f.Rows >= maxRows ||
		f.Next <= 1 || f.Checkpoint == "" || f.Generation <= 0 ||
		stored.ID != id || stored.ConfigFingerprint == "" ||
		stored.CommittedRows != f.Rows || stored.NextBatchID != f.Next || stored.ResumeToken != f.Checkpoint ||
		stored.GraphGenerationID != f.Generation || stored.RejectedRows != 0 || stored.SourceRejectedRows != 0 {
		return errors.New("resume requires the original durable Neo4j fault checkpoint within fifteen minutes")
	}
	return nil
}

func p2Neo4jTargetDeadline(lease time.Time) time.Time {
	return lease.Add(-p2PostgresRetirementMargin - p2PostgresEvidenceMargin - p2Neo4jSourceAfterLimit - p2PostgresSourceHandoff)
}

func p2Neo4jTargetOracles(t *testing.T, writer p2Neo4jWriterAdmission) (map[string]string, map[string]rangedigest.Manifest) {
	t.Helper()
	paths, oracles := map[string]string{}, map[string]rangedigest.Manifest{}
	for _, dataset := range p1FixtureOrder {
		paths[dataset] = filepath.Join(p2CSVFixtureDir, "raw", dataset, "manifest.json")
		path := filepath.Join(p2Neo4jSetupDir, dataset+"-target-oracle.json")
		if p1FileSHA(t, path) != writer.Oracles[dataset] {
			t.Fatalf("target oracle for %s differs from its admission", dataset)
		}
		var oracle rangedigest.Manifest
		p1ReadJSON(t, path, &oracle)
		rows, leaves := int64(p2CSVBaseRows+p2CSVDeltaRows), 577
		if dataset == "base" {
			rows, leaves = p2CSVBaseRows, 561
		}
		if oracle.Source != "fixture" || oracle.Version != rangedigest.ManifestVersion ||
			oracle.CanonicalVersion != rangedigest.CanonicalVersion || oracle.RangeRows != p2Neo4jRangeRows ||
			oracle.RecordCount != rows || len(oracle.Leaves) != leaves || oracle.RootSHA256 != p2CSVRoots[dataset].canonical ||
			!p1SHA.MatchString(oracle.FixtureRoot) || (dataset == "base" && oracle.FixtureRoot != p2CSVRoots[dataset].raw) {
			t.Fatalf("target oracle for %s does not describe the complete approved P2 graph", dataset)
		}
		oracles[dataset] = oracle
	}
	return paths, oracles
}

func p2Neo4jJob(c p1Case, target p2CleanTarget, source config.Source, secret string) config.LoadJob {
	job := tinyJob(portable.Manifest{}, "", "", target.major)
	job.Source = source
	job.Metadata.Name = target.worker + "-" + c.name
	job.Target.Mode, job.Target.Graph = c.mode, target.database
	job.Target.Connection = config.SecretRef{File: secret}
	job.Runtime.BatchRows, job.Runtime.BatchBytes, job.Runtime.MaxTargetConnections = 20_000, 64<<20, 4
	return job
}

func validateP2CleanWorkerJob(job, expected config.LoadJob, target p2CleanTarget, raw string) error {
	if !p1SecretPath.MatchString(job.Target.Connection.File) {
		return errors.New("worker job differs from the admitted clean case")
	}
	return validateP2WorkerJob(job, expected, target, raw)
}

func validateP2WorkerJob(job, expected config.LoadJob, target p2CleanTarget, raw string) error {
	body, err := json.Marshal(expected)
	if err != nil {
		return err
	}
	parsed, err := config.Parse(body)
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(job, parsed) {
		return errors.New("worker job differs from the admitted clean case")
	}
	dsn, err := url.Parse(raw)
	if err != nil || dsn.Scheme != "postgresql" || dsn.Host != target.host+":5432" || dsn.Path != "/"+target.database ||
		dsn.RawPath != "" || dsn.RawQuery != "sslmode=verify-full" || dsn.Fragment != "" || dsn.User == nil ||
		dsn.User.Username() != target.worker {
		return errors.New("worker target is outside the admitted writer identity")
	}
	if password, ok := dsn.User.Password(); !ok || password == "" {
		return errors.New("private writer token is missing")
	}
	return nil
}

func readP2CleanWorkerSecret(t *testing.T, secret string) string {
	t.Helper()
	if !p1SecretPath.MatchString(secret) {
		t.Fatal("require the private HorizonDB connection file")
	}
	return readP2WorkerSecret(t, secret)
}

func readP2WorkerSecret(t *testing.T, secret string) string {
	t.Helper()
	requireHorizonTmpfs(t)
	info, err := os.Lstat(secret)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 {
		t.Fatal("require a private HorizonDB connection file on tmpfs")
	}
	raw, err := os.ReadFile(secret)
	if err != nil {
		t.Fatal("private HorizonDB connection file is unavailable")
	}
	return string(raw)
}

func TestHorizonDBP2Neo4jMigrateClean(t *testing.T) {
	if os.Getenv(p2Neo4jMigrationEnv) == "" || os.Getenv(p2Neo4jWorkerEnv) != "" ||
		p2Neo4jAdmittedRecovery(t) != "" || os.Getenv(p2Neo4jRebootPhaseEnv) != "" {
		t.Skip("explicit Neo4j P2 clean migration lease required")
	}
	source, digest, writer := readP2Neo4jMigration(t)
	before := readP2Neo4jBefore(t, source, digest, writer.Before, time.Now())
	cases, budget, err := p2Neo4jCleanCases(source, writer.CleanProfile)
	if err != nil {
		t.Fatal(err)
	}
	targetDeadline := p2Neo4jTargetDeadline(source.Deadline)
	setupDeadline := targetDeadline.Add(-budget)
	if time.Now().Add(p2PostgresSetupReserve).After(setupDeadline) {
		t.Fatal("insufficient lease for Neo4j setup, four clean cases, and source-after verification")
	}
	if err := os.Mkdir(p2Neo4jResultDir, 0700); err != nil {
		t.Fatal(err)
	}
	admissionSHA := p1FileSHA(t, os.Getenv(p2Neo4jMigrationEnv))
	target := writer.target(source)
	var outcome p2CleanOutcome
	if !t.Run("target", func(t *testing.T) {
		outcome = runP2Neo4jTarget(t, source, writer, target, cases, targetDeadline, setupDeadline)
	}) {
		t.Fatal("Neo4j target clean phase failed")
	}
	finished := time.Now().UTC()
	if outcome.active <= 0 || !slices.Equal(outcome.modes, []string{"create", "replace", "append", "upsert"}) ||
		finished.After(targetDeadline) {
		t.Fatal("require all four verified Neo4j target cases within the clean window")
	}
	targetPath := filepath.Join(p2Neo4jResultDir, "clean-cases.json")
	p2PostgresSyncJSON(t, targetPath, map[string]any{
		"admissionSha256": admissionSHA, "sourceBeforeSha256": writer.Before,
		"activeGeneration": outcome.active, "modes": outcome.modes, "finishedAtUtc": finished,
	})
	after := p2Neo4jSourceAfter(t, source, digest, before, "after")
	p2PostgresSyncJSON(t, filepath.Join(p2Neo4jResultDir, "clean-suite.json"), map[string]any{
		"admissionSha256": admissionSHA, "targetCleanSha256": p1FileSHA(t, targetPath),
		"sourceAfterSha256": p1FileSHA(t, after), "finishedAtUtc": time.Now().UTC(),
	})
}

func runP2Neo4jTarget(t *testing.T, source p2Neo4jAdmission, writer p2Neo4jWriterAdmission, target p2CleanTarget,
	cases []p1Case, targetDeadline, setupDeadline time.Time,
) p2CleanOutcome {
	t.Helper()
	var sources map[string]config.Source
	return runP2CleanTarget(t, target, cases, targetDeadline, setupDeadline,
		func(ctx context.Context) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
			exports := readP2Neo4jFixture(t, source)
			sources = readP2Neo4jSources(t, source, exports)
			requireP2Neo4jFrozen(t, ctx, source, sources, exports, readP2Neo4jPassword(t))
			paths, oracles := p2Neo4jTargetOracles(t, writer)
			return paths, exports, oracles
		},
		func(c p1Case, _ portable.Manifest, secret string) config.LoadJob {
			return p2Neo4jJob(c, target, sources[c.dataset], secret)
		})
}

func p2Neo4jSourceAfter(t *testing.T, source p2Neo4jAdmission, digest string, before p2Neo4jSourceEvidence, phase string) string {
	t.Helper()
	cutoff := source.Deadline.Add(-p2PostgresRetirementMargin - p2PostgresEvidenceMargin)
	if time.Now().Add(p2Neo4jSourceAfterLimit).After(cutoff) {
		t.Fatal("insufficient lease for Neo4j source-after verification")
	}
	ctx, stop := context.WithTimeout(t.Context(), p2Neo4jSourceAfterLimit)
	defer stop()
	after := verifyP2Neo4jSource(t, ctx, source, digest, phase, &before)
	if err := ctx.Err(); err != nil {
		t.Fatalf("Neo4j suite exceeded its source-after cutoff: %v", err)
	}
	if time.Now().After(cutoff) {
		t.Fatal("Neo4j suite exceeded its evidence cutoff")
	}
	return after
}

func TestHorizonDBP2Neo4jMigrateProcessRecovery(t *testing.T) {
	runP2Neo4jRecovery(t, p2Neo4jProcessRecovery)
}

func TestHorizonDBP2Neo4jMigrateTargetRecovery(t *testing.T) {
	runP2Neo4jRecovery(t, p2Neo4jTargetRecovery)
}

func TestHorizonDBP2Neo4jMigrateSourceRecovery(t *testing.T) {
	runP2Neo4jRecovery(t, p2Neo4jSourceRecovery)
}

func runP2Neo4jRecovery(t *testing.T, kind p2Neo4jRecoveryKind) {
	t.Helper()
	if p2Neo4jAdmittedRecovery(t) != kind || os.Getenv(p2Neo4jWorkerEnv) != "" || os.Getenv(p2Neo4jRebootPhaseEnv) != "" {
		t.Skip("explicit Neo4j P2 fault recovery lease required")
	}
	source, digest, writer := readP2Neo4jMigration(t)
	if writer.CleanProfile != "" {
		t.Fatal("the Neo4j clean timing profile does not admit a fault")
	}
	recovery, recoverySHA := readP2Neo4jRecoveryAdmission(t, source, kind)
	before := readP2Neo4jBefore(t, source, digest, writer.Before, time.Now())
	target, c := p2Neo4jRecoveryTarget(source, writer, kind), p2Neo4jRecoveryCase()
	if kind == p2Neo4jSourceRecovery {
		target.sourceFault = &p2Neo4jSourceFault{source, recovery, recoverySHA}
	}
	deadline := p2Neo4jTargetDeadline(source.Deadline)
	setupDeadline := deadline.Add(-c.bound)
	if time.Now().Add(p2PostgresSetupReserve).After(setupDeadline) {
		t.Fatal("insufficient lease for Neo4j recovery and source-after verification")
	}
	if err := os.Mkdir(target.output, 0700); err != nil {
		t.Fatal(err)
	}
	var outcome p2CleanOutcome
	if !t.Run("target", func(t *testing.T) {
		outcome = runP2Neo4jTarget(t, source, writer, target, []p1Case{c}, deadline, setupDeadline)
	}) {
		t.Fatal("Neo4j recovery target phase failed")
	}
	if outcome.active <= 0 || !p1UUIDPattern.MatchString(outcome.recoveryID) ||
		!slices.Equal(outcome.modes, []string{c.name}) || time.Now().After(deadline) {
		t.Fatal("require the committed same-job Neo4j recovery result within the target deadline")
	}
	after := p2Neo4jSourceAfter(t, source, digest, before, string(kind)+"-recovery-after")
	p2PostgresSyncJSON(t, filepath.Join(target.output, string(kind)+"-recovery-suite.json"), map[string]any{
		"jobId": outcome.recoveryID, "activeGeneration": outcome.active, "recoveryAdmissionSha256": recoverySHA,
		"sourceBeforeSha256":       writer.Before,
		"faultSha256":              p1FileSHA(t, filepath.Join(target.output, "resume-fault.json")),
		"resumeSha256":             p1FileSHA(t, filepath.Join(target.output, "resume-restart.json")),
		"targetVerificationSha256": p1FileSHA(t, filepath.Join(target.output, "resume-verification.json")),
		"sourceAfterSha256":        p1FileSHA(t, after), "finishedAtUtc": time.Now().UTC(),
	})
}

func TestHorizonDBP2Neo4jMigrationWorker(t *testing.T) {
	name := os.Getenv(p2Neo4jWorkerEnv)
	if name == "" || os.Getenv(p2Neo4jMigrationEnv) == "" {
		t.Skip("explicit Neo4j P2 clean worker lease required")
	}
	if os.Getenv(p2Neo4jRebootPhaseEnv) != "" {
		t.Fatal("one-boot Neo4j worker cannot run under the reboot admission")
	}
	source, digest, writer := readP2Neo4jMigration(t)
	readP2Neo4jBefore(t, source, digest, writer.Before, time.Now())
	target := writer.target(source)
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_RESUME")
	kind := p2Neo4jAdmittedRecovery(t)
	var c p1Case
	load := app.LoadWithID
	if kind != "" {
		if writer.CleanProfile != "" {
			t.Fatal("the Neo4j clean timing profile does not admit a fault")
		}
		recovery, recoverySHA := readP2Neo4jRecoveryAdmission(t, source, kind)
		c = p2Neo4jRecoveryCase()
		if name != c.name || (phase != "false" && phase != "true") {
			t.Fatal("require the exact Neo4j recovery case and worker phase")
		}
		target = p2Neo4jRecoveryTarget(source, writer, kind)
		if kind == p2Neo4jSourceRecovery {
			target.sourceFault = &p2Neo4jSourceFault{source, recovery, recoverySHA}
		}
		if phase == "true" {
			load = app.Resume
		}
	} else {
		cases, _, err := p2Neo4jCleanCases(source, writer.CleanProfile)
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(cases, func(c p1Case) bool { return c.name == name })
		if i < 0 || phase != "" {
			t.Fatal("unknown Neo4j clean case or unexpected recovery phase")
		}
		c = cases[i]
	}
	id := os.Getenv("AGEFREIGHTER_HORIZON_P2_JOB_ID")
	var receipt struct {
		Job  string `json:"jobId"`
		Mode string `json:"mode"`
	}
	p1ReadJSON(t, filepath.Join(target.output, c.name+"-identity.json"), &receipt)
	if !p1UUIDPattern.MatchString(id) || receipt.Job != id || receipt.Mode != c.name {
		t.Fatal("require the original Neo4j clean case job identity")
	}
	path := filepath.Join(target.output, c.name+".json")
	job, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	export := readP2Neo4jFixture(t, source)[c.dataset]
	connector, err := p2Neo4jConnector(source, export, c.dataset)
	if err != nil {
		t.Fatal(err)
	}
	secret := job.Target.Connection.File
	if err := validateP2CleanWorkerJob(job, p2Neo4jJob(c, target, connector, secret), target, readP2CleanWorkerSecret(t, secret)); err != nil {
		t.Fatal(err)
	}
	ctx, stop := context.WithDeadline(t.Context(), p2Neo4jTargetDeadline(source.Deadline))
	defer stop()
	if kind == p2Neo4jTargetRecovery {
		requireP2TargetFaultRoute(t, ctx, writer.Host)
	}
	if err := verifyP2Neo4jTLS(ctx, source); err != nil {
		failP1Neo4j(t, "Neo4j clean worker source identity", err)
	}
	readP2Neo4jPassword(t)
	if c.recovery && phase == "true" {
		var fault p2Neo4jFault
		p1ReadJSON(t, filepath.Join(target.output, "resume-fault.json"), &fault)
		probe, done := context.WithTimeout(ctx, 30*time.Second)
		stored, err := app.Status(probe, path, id)
		done()
		if err != nil {
			p1DatabaseFailure(t, "original Neo4j recovery checkpoint", err)
		}
		if err := fault.validate(source, id, stored, time.Now(), kind); err != nil {
			t.Fatal(err)
		}
		if target.sourceFault != nil {
			for name, digest := range map[string]string{
				"resume-source-arm.json": fault.SourceArm, "resume-source-exit.json": fault.SourceExit,
				"resume-source-restart.json": fault.SourceProof,
			} {
				proof := filepath.Join(target.output, name)
				requireP2Neo4jPrivateAdmission(t, proof)
				if p1FileSHA(t, proof) != digest {
					t.Fatal("source interruption evidence changed after recovery admission")
				}
			}
		}
	}
	result, err := load(ctx, path, id)
	if err != nil {
		if target.sourceFault != nil && phase == "false" {
			target.sourceFault.observeExit(t, ctx, target.output, id, err)
		}
		if kind == p2Neo4jTargetRecovery && phase == "false" {
			t.Logf("isolated loader could not complete its target operation (%T)", err)
			os.Exit(p2CSVFaultExit)
		}
		p1DatabaseFailure(t, "P2 Neo4j "+c.name+" load", err)
	}
	writeTinyJSON(t, filepath.Join(target.output, c.name+"-load.json"), result)
}

func TestHorizonDBP2Neo4jWriterAdmission(t *testing.T) {
	now := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	id, digest := "00000000-0000-0000-0000-000000000001", strings.Repeat("a", 64)
	source := p2Neo4jAdmission{
		Wave: p2Neo4j44CleanWave, Source: "neo4j44", Major: 17, SourceIP: p2Neo4j44CleanPG17,
		Starts: now.Add(-time.Hour), Deadline: now.Add(15 * time.Hour),
	}
	writer := p2Neo4jWriterAdmission{
		Subscription: id, Identity: id,
		Host: source.worker() + ".rw.abc123.japaneast.horizondb.azure.com", WriterReady: now.Add(-time.Minute),
		SourceAdmission: digest, Before: strings.Repeat("b", 64),
		Oracles:      map[string]string{"base": digest, "append": digest, "upsert": digest},
		CleanProfile: p2Neo4j44CleanProfile, WriterPrivateIP: "10.86.1.12",
		WriterSQL: digest, LoaderVMID: id,
	}
	path := filepath.Join(t.TempDir(), "admission.json")
	writeTinyJSON(t, path, writer)
	var loaded p2Neo4jWriterAdmission
	p1ReadJSON(t, path, &loaded)
	if err := loaded.validate(source, digest, now); err != nil {
		t.Fatal(err)
	}
	for _, edit := range []func(*p2Neo4jWriterAdmission){
		func(w *p2Neo4jWriterAdmission) { w.SourceAdmission = w.Before },
		func(w *p2Neo4jWriterAdmission) { w.Host = strings.Replace(w.Host, "-pg17", "-pg18", 1) },
		func(w *p2Neo4jWriterAdmission) { w.WriterReady = source.Starts.Add(-time.Second) },
		func(w *p2Neo4jWriterAdmission) { w.Before = "" },
		func(w *p2Neo4jWriterAdmission) {
			w.Oracles = map[string]string{"base": digest, "append": digest, "other": digest}
		},
		func(w *p2Neo4jWriterAdmission) { w.WriterPrivateIP = "" },
		func(w *p2Neo4jWriterAdmission) { w.WriterPrivateIP = "10.86.2.12" },
		func(w *p2Neo4jWriterAdmission) { w.WriterSQL = "" },
		func(w *p2Neo4jWriterAdmission) { w.LoaderVMID = "" },
		func(w *p2Neo4jWriterAdmission) { w.CleanProfile = "" },
	} {
		invalid := loaded
		edit(&invalid)
		if err := invalid.validate(source, digest, now); err == nil {
			t.Fatal("invalid writer scope admitted")
		}
	}
}

func TestHorizonDBP2Neo4jRecoveryAdmission(t *testing.T) {
	lease, other := "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
	writerSHA, otherSHA := strings.Repeat("a", 64), strings.Repeat("b", 64)
	source := p2Neo4jAdmission{Source: "neo4j44", Major: 17, Lease: lease}
	approval := p2Neo4jRecoveryAdmission{Format: "agefreighter-horizondb-p2-neo4j-process-recovery-v1", Lease: lease, Writer: writerSHA}
	source526 := p2Neo4jAdmission{Source: "neo4j526", Major: 18, Lease: lease}
	approval526 := p2Neo4jRecoveryAdmission{Format: "agefreighter-horizondb-p2-neo4j-target-recovery-v1", Source: "neo4j526", Lease: lease, Writer: writerSHA}
	if approval.validate(source, writerSHA, p2Neo4jProcessRecovery) != nil ||
		approval526.validate(source526, writerSHA, p2Neo4jTargetRecovery) != nil ||
		approval526.validate(source526, writerSHA, p2Neo4jProcessRecovery) == nil ||
		approval.validate(p2Neo4jAdmission{Source: "neo4j44", Major: 17, Lease: other}, writerSHA, p2Neo4jProcessRecovery) == nil ||
		approval.validate(source526, writerSHA, p2Neo4jProcessRecovery) == nil ||
		approval.validate(source, otherSHA, p2Neo4jProcessRecovery) == nil {
		t.Fatal("unexpected recovery admission result")
	}
	var writer p2Neo4jWriterAdmission
	process := p2Neo4jRecoveryTarget(source, writer, p2Neo4jProcessRecovery)
	target := p2Neo4jRecoveryTarget(source526, writer, p2Neo4jTargetRecovery)
	if process.database == writer.target(source).database || process.targetConnectivityFault ||
		target.database == writer.target(source526).database || !target.targetConnectivityFault ||
		target.processFaultCeilingPercent != 0 || target.output == process.output {
		t.Fatal("recovery fault or evidence scope does not match the admission")
	}
	for _, edit := range []func(*p2Neo4jAdmission, *p2Neo4jRecoveryAdmission){
		func(s *p2Neo4jAdmission, _ *p2Neo4jRecoveryAdmission) { *s = source },
		func(_ *p2Neo4jAdmission, a *p2Neo4jRecoveryAdmission) { a.Source = "" },
		func(_ *p2Neo4jAdmission, a *p2Neo4jRecoveryAdmission) { a.Source = "neo4j44" },
		func(_ *p2Neo4jAdmission, a *p2Neo4jRecoveryAdmission) { a.Lease = other },
		func(_ *p2Neo4jAdmission, a *p2Neo4jRecoveryAdmission) { a.Writer = otherSHA },
	} {
		s, invalid := source526, approval526
		edit(&s, &invalid)
		if invalid.validate(s, writerSHA, p2Neo4jTargetRecovery) == nil {
			t.Fatal("out-of-scope Neo4j 5.26 target recovery was admitted")
		}
	}
}

func checkP2Neo4jFaultCases(t *testing.T, src string, fault p2Neo4jFault, status meta.JobStatus, wait time.Duration, kind p2Neo4jRecoveryKind, edits ...func(*p2Neo4jFault, *meta.Job)) {
	t.Helper()
	fault.JobID, fault.Injected, fault.Checkpoint, fault.Generation = "00000000-0000-0000-0000-000000000001", time.Date(2026, 12, 1, 5, 0, 0, 0, time.UTC), "original", 7
	now := fault.Injected.Add(wait)
	source := p2Neo4jAdmission{Source: src, Starts: fault.Injected.Add(-time.Hour)}
	job := meta.Job{ID: fault.JobID, Status: status, CommittedRows: fault.Rows, NextBatchID: fault.Next,
		ResumeToken: fault.Checkpoint, GraphGenerationID: fault.Generation, ConfigFingerprint: strings.Repeat("a", 64)}
	if err := fault.validate(source, fault.JobID, job, now, kind); err != nil {
		t.Fatal(err)
	}
	for _, edit := range edits {
		f, j := fault, job
		edit(&f, &j)
		if f.validate(source, fault.JobID, j, now, kind) == nil {
			t.Fatal("unqualified recovery was admitted")
		}
	}
}

func TestHorizonDBP2Neo4jProcessRecoveryRequiresOriginalCheckpoint(t *testing.T) {
	checkP2Neo4jFaultCases(t, "", p2Neo4jFault{Signal: "SIGKILL", BeforeKill: 14_000_000, Rows: 14_020_000, Next: 702},
		meta.JobRunning, time.Minute, p2Neo4jProcessRecovery,
		func(f *p2Neo4jFault, _ *meta.Job) { f.Signal = "SIGTERM" },
		func(f *p2Neo4jFault, _ *meta.Job) { f.BeforeKill-- },
		func(f *p2Neo4jFault, j *meta.Job) { f.Rows = 16_800_000; j.CommittedRows = f.Rows },
		func(_ *p2Neo4jFault, j *meta.Job) { j.GraphGenerationID++ },
		func(_ *p2Neo4jFault, j *meta.Job) { j.NextBatchID++ },
		func(_ *p2Neo4jFault, j *meta.Job) { j.ResumeToken = "other" },
		func(f *p2Neo4jFault, _ *meta.Job) { f.Injected = f.Injected.Add(-14 * time.Minute) })
}

func TestHorizonDBP2Neo4jTargetRecoveryRequiresOriginalCheckpoint(t *testing.T) {
	restored := time.Date(2026, 12, 1, 5, 2, 0, 0, time.UTC)
	checkP2Neo4jFaultCases(t, "neo4j526", p2Neo4jFault{Fault: p2TargetFaultName, Restored: restored, BeforeCut: 33_600_000, Closed: 1, Rows: 33_620_000, Next: 1682},
		meta.JobFailed, 16*time.Minute, p2Neo4jTargetRecovery,
		func(f *p2Neo4jFault, _ *meta.Job) { f.Signal = "SIGKILL" },
		func(f *p2Neo4jFault, _ *meta.Job) { f.Closed = 0 },
		func(f *p2Neo4jFault, _ *meta.Job) { f.BeforeCut-- },
		func(f *p2Neo4jFault, j *meta.Job) { f.Rows = 39_200_000; j.CommittedRows = f.Rows },
		func(f *p2Neo4jFault, _ *meta.Job) { f.Restored = f.Injected.Add(-time.Second) },
		func(f *p2Neo4jFault, _ *meta.Job) { f.Restored = f.Injected.Add(time.Minute) },
		func(_ *p2Neo4jFault, j *meta.Job) { j.NextBatchID++ })
}

func TestHorizonDBP2Neo4jCleanWorkerScope(t *testing.T) {
	const secret = "/dev/shm/agefreighter-p1-1234/target.dsn"
	export := portable.Manifest{Tables: []portable.Table{
		{Kind: "node", Name: "Item", Columns: []string{"source_key", "external_id"}},
		{Kind: "edge", Name: "Contains", StartLabel: "Item", EndLabel: "Item",
			Columns: []string{"source_key", "relationship_id", "start_id", "end_id"}},
	}}
	cases, _ := p2OrdinaryCleanCases()
	for _, a := range []p2Neo4jAdmission{
		{Wave: "20261201-w01", Source: "neo4j44", Major: 17, SourceIP: "10.86.2.4"},
		{Wave: "20261201-w02", Source: "neo4j526", Major: 18, SourceIP: "10.86.2.20"},
	} {
		for _, c := range cases {
			t.Run(a.Source+"/"+c.name, func(t *testing.T) {
				writer := p2Neo4jWriterAdmission{Host: a.worker() + ".rw.abc123.japaneast.horizondb.azure.com"}
				target := writer.target(a)
				source, err := p2Neo4jConnector(a, export, c.dataset)
				if err != nil {
					t.Fatal(err)
				}
				expected := p2Neo4jJob(c, target, source, secret)
				path := filepath.Join(t.TempDir(), "job.json")
				writeTinyJSON(t, path, expected)
				loaded, err := config.Load(path)
				if err != nil {
					t.Fatal(err)
				}
				dsn := "postgresql://" + target.worker + ":fixture@" + writer.Host + ":5432/" + target.database + "?sslmode=verify-full"
				if err := validateP2CleanWorkerJob(loaded, expected, target, dsn); err != nil {
					t.Fatal(err)
				}
				for _, bad := range []string{
					strings.Replace(dsn, "sslmode=verify-full", "sslmode=require", 1),
					strings.Replace(dsn, "/"+target.database, "/postgres", 1),
				} {
					if err := validateP2CleanWorkerJob(loaded, expected, target, bad); err == nil {
						t.Fatal("worker accepted a different writer contract")
					}
				}
				loaded.Source.Neo4j.Vertices[0].Query += " "
				if err := validateP2CleanWorkerJob(loaded, expected, target, dsn); err == nil {
					t.Fatal("worker accepted a changed source query")
				}
			})
		}
	}
}
