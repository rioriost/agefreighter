//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/internal/pipeline"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

type p2CosmosRecoveryKind string

const (
	p2CosmosProcessRecovery p2CosmosRecoveryKind = "process"
	p2CosmosSourceRecovery  p2CosmosRecoveryKind = "source"
	p2CosmosTargetRecovery  p2CosmosRecoveryKind = "target"

	p2CosmosProcessRecoveryPinEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_PROCESS_RECOVERY_ADMISSION_SHA256"
	p2CosmosSourceRecoveryPinEnv  = "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_RECOVERY_ADMISSION_SHA256"
	p2CosmosTargetRecoveryPinEnv  = "AGEFREIGHTER_HORIZON_P2_COSMOS_TARGET_RECOVERY_ADMISSION_SHA256"
	p2CosmosProcessRecoveryIntake = p2CSVEvidenceDir + "/cosmos-process-recovery-admission.json"
	p2CosmosSourceRecoveryIntake  = p2CSVEvidenceDir + "/cosmos-source-recovery-admission.json"
	p2CosmosTargetRecoveryIntake  = p2CSVEvidenceDir + "/cosmos-target-recovery-admission.json"
	p2CosmosProcessRecoveryDir    = p2CSVEvidenceDir + "/cosmos-process-recovery"
	p2CosmosSourceRecoveryDir     = p2CSVEvidenceDir + "/cosmos-source-recovery"
	p2CosmosTargetRecoveryDir     = p2CSVEvidenceDir + "/cosmos-target-recovery"
	p2CosmosResumeGroup           = "resume"
	p2CosmosSourceFaultName       = "lane-local Cosmos source connectivity"
	p2CosmosSourceLoopbackGlobal  = "127.0.0.2"
	p2CosmosSourceLoopbackRegion  = "127.0.0.3"

	p2CosmosRebootPhaseEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_REBOOT_PHASE"
	p2CosmosRebootPinEnv   = "AGEFREIGHTER_HORIZON_P2_COSMOS_REBOOT_ADMISSION_SHA256"
	p2CosmosRebootEventEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_REBOOT_EVIDENCE_SHA256"
	p2CosmosRebootChildEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_REBOOT_WORKER"
	p2CosmosRebootDir      = p2CSVEvidenceDir + "/cosmos-loader-reboot"
	p2CosmosRebootIntake   = p2CSVEvidenceDir + "/cosmos-loader-reboot-admission.json"
	p2CosmosRebootEvents   = p2CSVEvidenceDir + "/cosmos-loader-reboot-events.json"
	p2CosmosRebootDSN      = "/dev/shm/agefreighter-p2-cosmos-reboot/target.dsn"
)

type p2CosmosRecoveryAdmission struct {
	Format string `json:"format"`
	Source string `json:"source"`
	Lease  string `json:"leaseId"`
	Writer string `json:"writerAdmissionSha256"`
}

func (a p2CosmosRecoveryAdmission) validate(source p2CosmosAdmission, writerSHA string, kind p2CosmosRecoveryKind) error {
	expectedSource := "cosmos"
	if kind == p2CosmosTargetRecovery {
		expectedSource = "gremlin"
	}
	if a.Format != fmt.Sprintf("agefreighter-horizondb-p2-cosmos-%s-recovery-v1", kind) ||
		a.Source != expectedSource || source.Source != expectedSource ||
		a.Lease != source.Lease || !p1UUIDPattern.MatchString(a.Lease) ||
		a.Writer != writerSHA || !p1SHA.MatchString(writerSHA) {
		return fmt.Errorf("require a separate Cosmos %s recovery admission for the exact source, lease and writer", kind)
	}
	return nil
}

func p2CosmosAdmittedRecovery(t *testing.T) p2CosmosRecoveryKind {
	t.Helper()
	var admitted []p2CosmosRecoveryKind
	for _, spec := range []struct {
		kind p2CosmosRecoveryKind
		env  string
	}{
		{p2CosmosProcessRecovery, p2CosmosProcessRecoveryPinEnv},
		{p2CosmosSourceRecovery, p2CosmosSourceRecoveryPinEnv},
		{p2CosmosTargetRecovery, p2CosmosTargetRecoveryPinEnv},
	} {
		if os.Getenv(spec.env) != "" {
			admitted = append(admitted, spec.kind)
		}
	}
	if len(admitted) > 1 {
		t.Fatal("admit at most one Cosmos fault recovery mode per process")
	}
	if len(admitted) == 1 {
		return admitted[0]
	}
	return ""
}

func p2CosmosRecoveryIntakePath(kind p2CosmosRecoveryKind) (string, string) {
	switch kind {
	case p2CosmosProcessRecovery:
		return p2CosmosProcessRecoveryIntake, p2CosmosProcessRecoveryPinEnv
	case p2CosmosSourceRecovery:
		return p2CosmosSourceRecoveryIntake, p2CosmosSourceRecoveryPinEnv
	case p2CosmosTargetRecovery:
		return p2CosmosTargetRecoveryIntake, p2CosmosTargetRecoveryPinEnv
	default:
		panic("unsupported Cosmos recovery kind")
	}
}

func readP2CosmosRecoveryAdmission(t *testing.T, source p2CosmosAdmission, writerSHA string, kind p2CosmosRecoveryKind) (p2CosmosRecoveryAdmission, string) {
	t.Helper()
	intake, env := p2CosmosRecoveryIntakePath(kind)
	digest := os.Getenv(env)
	var admission p2CosmosRecoveryAdmission
	p2CosmosReadPinned(t, intake, digest, &admission)
	if err := admission.validate(source, writerSHA, kind); err != nil {
		t.Fatal(err)
	}
	return admission, digest
}

func (w p2CosmosWriterAdmission) recoveryCase() (p1Case, time.Duration, error) {
	if w.Group != p2CosmosResumeGroup || len(w.CaseSeconds) != 1 {
		return p1Case{}, 0, errors.New("Cosmos recovery requires the single resume case group")
	}
	seconds := w.CaseSeconds["resume"]
	if seconds < 1 || seconds > 24*60*60 {
		return p1Case{}, 0, errors.New("invalid Cosmos resume case budget")
	}
	c := p2Neo4jRecoveryCase()
	c.bound = time.Duration(seconds) * time.Second
	return c, c.bound, nil
}

func (w p2CosmosWriterAdmission) validateRecovery(a p2CosmosAdmission, digest string, before p2CosmosProof, now time.Time) error {
	prefix := regexp.QuoteMeta("afhp2-" + a.lane())
	if !p1UUIDPattern.MatchString(w.Identity) || !p1SHA.MatchString(digest) || w.SourceAdmission != digest || !p1SHA.MatchString(w.Before) ||
		!regexp.MustCompile(`^`+prefix+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(w.Host) ||
		w.WriterReady.Before(before.Finished) || !w.WriterReady.Before(now) {
		return errors.New("require the exact Cosmos source admission and a HorizonDB writer admitted after source-before")
	}
	if _, _, err := w.recoveryCase(); err != nil {
		return err
	}
	if len(w.Portables) != 1 || len(w.Oracles) != 1 || !p1SHA.MatchString(w.Portables["base"]) || !p1SHA.MatchString(w.Oracles["base"]) {
		return errors.New("Cosmos recovery requires the pinned base portable manifest and target oracle")
	}
	return nil
}

func readP2CosmosRecoveryMigration(t *testing.T, kind p2CosmosRecoveryKind) (p2CosmosAdmission, string, p2CosmosSeedReadback, p2CosmosWriterAdmission, string) {
	t.Helper()
	a, digest := readP2CosmosAdmission(t, p2CosmosAdmissionEnv, true)
	now := time.Now().UTC()
	seed := readP2CosmosSeed(t, a, now)
	var writer p2CosmosWriterAdmission
	writerSHA := os.Getenv(p2CosmosMigrationEnv + "_SHA256")
	p2CosmosReadPinned(t, os.Getenv(p2CosmosMigrationEnv), writerSHA, &writer)
	before := readP2CosmosBefore(t, a, seed, digest, writer.Before, now)
	if err := writer.validateRecovery(a, digest, before, now); err != nil {
		t.Fatal(err)
	}
	readP2CosmosRecoveryAdmission(t, a, writerSHA, kind)
	return a, digest, seed, writer, writerSHA
}

func p2CosmosRecoveryTarget(a p2CosmosAdmission, w p2CosmosWriterAdmission, kind p2CosmosRecoveryKind) p2CleanTarget {
	target := w.target(a)
	switch kind {
	case p2CosmosProcessRecovery:
		target.database += "_process_recovery"
		target.output = p2CosmosProcessRecoveryDir
		target.processFaultCeilingPercent = 30
	case p2CosmosSourceRecovery:
		target.database += "_source_recovery"
		target.output = p2CosmosSourceRecoveryDir
	case p2CosmosTargetRecovery:
		target.database += "_target_recovery"
		target.output = p2CosmosTargetRecoveryDir
		target.targetConnectivityFault = true
	default:
		panic("unsupported Cosmos recovery kind")
	}
	return target
}

type p2CosmosSourceProxy struct {
	global   *p2CSVProxy
	regional *p2CSVProxy
	hosts    string
}

func newP2CosmosSourceProxy(t *testing.T, ctx context.Context, a p2CosmosAdmission, dir string) *p2CosmosSourceProxy {
	t.Helper()
	proxy, err := listenP2CosmosSourceProxy(ctx, a, dir, p2CosmosSourceLoopbackGlobal+":443", p2CosmosSourceLoopbackRegion+":443")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(proxy.close)
	return proxy
}

func listenP2CosmosSourceProxy(ctx context.Context, a p2CosmosAdmission, dir, globalListen, regionalListen string) (*p2CosmosSourceProxy, error) {
	global, err := listenP2CSVProxy(ctx, globalListen, net.JoinHostPort(a.PrivateIP, "443"))
	if err != nil {
		return nil, err
	}
	regional, err := listenP2CSVProxy(ctx, regionalListen, net.JoinHostPort(a.RegionalIP, "443"))
	if err != nil {
		global.close()
		return nil, err
	}
	globalHost, _, _ := net.SplitHostPort(global.listener.Addr().String())
	regionalHost, _, _ := net.SplitHostPort(regional.listener.Addr().String())
	hosts := filepath.Join(dir, "cosmos-source.hosts")
	content := fmt.Sprintf("127.0.0.1 localhost\n%s %s\n%s %s\n::1 localhost\n",
		globalHost, a.dnsName(), regionalHost, a.Account+"-japaneast.documents.azure.com")
	if err := os.WriteFile(hosts, []byte(content), 0600); err != nil {
		global.close()
		regional.close()
		return nil, err
	}
	return &p2CosmosSourceProxy{global: global, regional: regional, hosts: hosts}, nil
}

func (p *p2CosmosSourceProxy) command(ctx context.Context, args []string) *exec.Cmd {
	prefix := []string{"--mount", "--propagation", "private", "--", "/bin/sh", "-ec",
		`mount --bind "$1" /etc/hosts; shift; exec "$@"`, "agefreighter-loader", p.hosts}
	return exec.CommandContext(ctx, "/usr/bin/unshare", append(prefix, args...)...)
}

func (p *p2CosmosSourceProxy) interrupt() int {
	return p.global.interrupt() + p.regional.interrupt()
}

func (p *p2CosmosSourceProxy) deniedCount() int {
	p.global.mu.Lock()
	g := p.global.denied
	p.global.mu.Unlock()
	p.regional.mu.Lock()
	r := p.regional.denied
	p.regional.mu.Unlock()
	return g + r
}

func (p *p2CosmosSourceProxy) restore() int {
	return p.global.restore() + p.regional.restore()
}

func (p *p2CosmosSourceProxy) close() {
	p.global.close()
	p.regional.close()
}

func requireP2CosmosSourceFaultRoute(t *testing.T, ctx context.Context, a p2CosmosAdmission) {
	t.Helper()
	expected := map[string]netip.Addr{
		a.dnsName(): netip.MustParseAddr(p2CosmosSourceLoopbackGlobal),
		a.Account + "-japaneast.documents.azure.com": netip.MustParseAddr(p2CosmosSourceLoopbackRegion),
	}
	resolver := &net.Resolver{PreferGo: true}
	for host, want := range expected {
		dnsCtx, stop := context.WithTimeout(ctx, 10*time.Second)
		addresses, err := resolver.LookupNetIP(dnsCtx, "ip4", host)
		stop()
		if err != nil || len(addresses) != 1 || addresses[0].Unmap() != want {
			t.Fatalf("Cosmos source fault worker lacks its isolated loopback route for %s", host)
		}
	}
}

func observeP2CosmosSourceExit(t *testing.T, ctx context.Context, output, id string, loadErr error) {
	t.Helper()
	var read *pipeline.Error
	if !errors.As(loadErr, &read) || read.Class != pipeline.ErrorSource || read.Operation != "read source" ||
		errors.Is(loadErr, context.Canceled) || errors.Is(loadErr, context.DeadlineExceeded) || ctx.Err() != nil {
		return
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "resume-source-exit.json"), map[string]any{
		"jobId": id, "observedAtUtc": time.Now().UTC(), "errorClass": string(read.Class), "operation": read.Operation,
	})
	os.Exit(p2Neo4jSourceFaultExit)
}

func TestHorizonDBP2CosmosMigrateProcessRecovery(t *testing.T) {
	runP2CosmosRecovery(t, p2CosmosProcessRecovery)
}

func TestHorizonDBP2CosmosMigrateSourceRecovery(t *testing.T) {
	runP2CosmosRecovery(t, p2CosmosSourceRecovery)
}

func TestHorizonDBP2CosmosMigrateTargetRecovery(t *testing.T) {
	runP2CosmosRecovery(t, p2CosmosTargetRecovery)
}

func runP2CosmosRecovery(t *testing.T, kind p2CosmosRecoveryKind) {
	t.Helper()
	if p2CosmosAdmittedRecovery(t) != kind || os.Getenv(p2CosmosWorkerEnv) != "" || os.Getenv(p2CosmosRebootPhaseEnv) != "" {
		t.Skip("explicit P2 Cosmos fault recovery lease required")
	}
	a, digest, seed, writer, writerSHA := readP2CosmosRecoveryMigration(t, kind)
	_, recoverySHA := readP2CosmosRecoveryAdmission(t, a, writerSHA, kind)
	c, budget, err := writer.recoveryCase()
	if err != nil {
		t.Fatal(err)
	}
	targetDeadline, setupDeadline, err := p2CosmosTargetWindow(a, time.Now(), budget)
	if err != nil {
		t.Fatal(err)
	}
	afterPhase := string(kind) + "-recovery-after"
	if _, err := os.Lstat(filepath.Join(p2CSVEvidenceDir, "cosmos-source-"+afterPhase)); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("require a fresh Cosmos recovery source-after phase")
	}
	target := p2CosmosRecoveryTarget(a, writer, kind)
	if err := os.Mkdir(target.output, 0700); err != nil {
		t.Fatal("cannot claim the one-shot Cosmos recovery group:", err)
	}
	if kind == p2CosmosSourceRecovery {
		target.cosmosSourceFault = newP2CosmosSourceProxy(t, t.Context(), a, target.output)
	}
	var outcome p2CleanOutcome
	if !t.Run("target", func(t *testing.T) {
		outcome = runP2CleanTarget(t, target, []p1Case{c}, targetDeadline, setupDeadline,
			func(ctx context.Context) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
				requireP2CosmosFixtureMount(t, ctx)
				reader, close, err := p2CosmosOpenReader(ctx, a)
				if err != nil {
					t.Fatal(err)
				}
				defer close()
				ru := a.MaxRU
				if err := reader.verify(ctx, seed, &ru); err != nil {
					t.Fatal(err)
				}
				return p2CosmosCleanFixture(t, writer, target.gremlin)
			}, func(c p1Case, export portable.Manifest, secret string) config.LoadJob {
				return p2CosmosJob(a, target, c, export, secret)
			})
	}) {
		t.Fatal("Cosmos recovery target phase failed")
	}
	if outcome.active <= 0 || !p1UUIDPattern.MatchString(outcome.recoveryID) ||
		!slices.Equal(outcome.modes, []string{c.name}) || time.Now().After(targetDeadline) {
		t.Fatal("require the committed same-job Cosmos recovery result within the target deadline")
	}
	after := runP2CosmosSourceProof(t, a, digest, afterPhase, writer.Before)
	finished := time.Now().UTC()
	if !finished.Before(a.cutoff()) {
		t.Fatal("Cosmos recovery suite exceeded its evidence cutoff")
	}
	p2PostgresSyncJSON(t, filepath.Join(target.output, string(kind)+"-recovery-suite.json"), map[string]any{
		"jobId": outcome.recoveryID, "activeGeneration": outcome.active, "recoveryAdmissionSha256": recoverySHA,
		"sourceAdmissionSha256": digest, "writerAdmissionSha256": writerSHA, "sourceBeforeSha256": writer.Before,
		"faultSha256":              p1FileSHA(t, filepath.Join(target.output, "resume-fault.json")),
		"resumeSha256":             p1FileSHA(t, filepath.Join(target.output, "resume-restart.json")),
		"targetVerificationSha256": p1FileSHA(t, filepath.Join(target.output, "resume-verification.json")),
		"sourceAfterSha256":        p1FileSHA(t, after), "finishedAtUtc": finished,
	})
}

type p2CosmosRebootAdmission struct {
	Format  string `json:"format"`
	Source  string `json:"source"`
	Lease   string `json:"leaseId"`
	Writer  string `json:"writerAdmissionSha256"`
	Loader  string `json:"loaderResourceId"`
	Fixture string `json:"loaderFixtureReceiptSha256"`
}

func (a p2CosmosRebootAdmission) validate(source p2CosmosAdmission, writerSHA string) error {
	if a.Format != "agefreighter-horizondb-p2-cosmos-loader-reboot-v1" || a.Source != "gremlin" || source.Source != a.Source ||
		a.Lease != source.Lease || !p1UUIDPattern.MatchString(a.Lease) || a.Writer != writerSHA || !p1SHA.MatchString(writerSHA) ||
		a.Loader != source.workerResource() || !p1SHA.MatchString(a.Fixture) {
		return errors.New("require a separate Gremlin loader reboot admission for the exact loader, lease, writer and fixture")
	}
	return nil
}

func readP2CosmosRebootAdmission(t *testing.T, source p2CosmosAdmission, writerSHA string) (p2CosmosRebootAdmission, string) {
	t.Helper()
	requireP2Neo4jPrivateAdmission(t, p2CosmosRebootIntake)
	requireP2Neo4jPrivateAdmission(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json"))
	digest := os.Getenv(p2CosmosRebootPinEnv)
	var admission p2CosmosRebootAdmission
	p2CosmosReadPinned(t, p2CosmosRebootIntake, digest, &admission)
	if admission.Fixture != p1FileSHA(t, filepath.Join(p2CSVEvidenceDir, "fixture-receipt.json")) {
		t.Fatal("Gremlin loader reboot fixture receipt changed")
	}
	if err := admission.validate(source, writerSHA); err != nil {
		t.Fatal(err)
	}
	return admission, digest
}

func p2CosmosRebootTarget(source p2CosmosAdmission, writer p2CosmosWriterAdmission) p2CleanTarget {
	target := writer.target(source)
	target.database += "_loader_reboot"
	target.output = p2CosmosRebootDir
	return target
}

func p2CosmosRebootProof(t *testing.T, admission p2CosmosRebootAdmission, identity p2PostgresRecoveryIdentity,
	now, deadline time.Time,
) (p2Neo4jRebootArm, p2PostgresRestartReceipt, string, string) {
	t.Helper()
	armPath := filepath.Join(p2CosmosRebootDir, "recovery-arm.json")
	readyPath := filepath.Join(p2CosmosRebootDir, "recovery-arm-ready.json")
	for _, path := range []string{armPath, readyPath, p2CosmosRebootEvents} {
		requireP2Neo4jPrivateAdmission(t, path)
	}
	var arm p2Neo4jRebootArm
	var evidence p2PostgresRestartEvidence
	var ready struct {
		ArmSHA string `json:"recoveryArmSha256"`
	}
	p1ReadJSON(t, armPath, &arm)
	p1ReadJSON(t, readyPath, &ready)
	p1ReadJSON(t, p2CosmosRebootEvents, &evidence)
	armSHA := p1FileSHA(t, armPath)
	if armSHA != ready.ArmSHA || p1FileSHA(t, p2CosmosRebootEvents) != os.Getenv(p2CosmosRebootEventEnv) ||
		arm.p2PostgresRecoveryIdentity != identity {
		t.Fatal("restart evidence does not bind the original Gremlin recovery job")
	}
	boot := p2Neo4jLoaderBoot(t)
	restart, err := arm.restart(evidence, armSHA, admission.Loader, boot, now, deadline)
	if err != nil {
		t.Fatal(err)
	}
	return arm, restart, armSHA, boot
}

func p2CosmosRebootIdentity(t *testing.T, path, digest string, after time.Time) p2PostgresRecoveryIdentity {
	t.Helper()
	var identity p2PostgresRecoveryIdentity
	identityPath := filepath.Join(p2CosmosRebootDir, "recovery-identity.json")
	requireP2Neo4jPrivateAdmission(t, identityPath)
	requireP2Neo4jPrivateAdmission(t, path)
	p1ReadJSON(t, identityPath, &identity)
	if !p1UUIDPattern.MatchString(identity.ID) || identity.Config != p1FileSHA(t, path) ||
		identity.Admission != digest || identity.Started.Before(after) {
		t.Fatal("require the same Gremlin recovery job and frozen configuration")
	}
	return identity
}

func TestHorizonDBP2CosmosMigrateLoaderReboot(t *testing.T) {
	phase := os.Getenv(p2CosmosRebootPhaseEnv)
	if phase == "" || os.Getenv(p2CosmosRebootChildEnv) != "" {
		t.Skip("explicit Gremlin loader reboot phase required")
	}
	if (phase != "initial" && phase != "resume") || p2CosmosAdmittedRecovery(t) != "" || os.Getenv(p2CosmosWorkerEnv) != "" {
		t.Fatal("admit exactly one Gremlin loader reboot phase")
	}
	source, sourceSHA := readP2CosmosAdmission(t, p2CosmosAdmissionEnv, true)
	now := time.Now().UTC()
	seed := readP2CosmosSeed(t, source, now)
	var writer p2CosmosWriterAdmission
	writerSHA := os.Getenv(p2CosmosMigrationEnv + "_SHA256")
	p2CosmosReadPinned(t, os.Getenv(p2CosmosMigrationEnv), writerSHA, &writer)
	beforeSource := readP2CosmosBefore(t, source, seed, sourceSHA, writer.Before, now)
	if err := writer.validateRecovery(source, sourceSHA, beforeSource, now); err != nil {
		t.Fatal(err)
	}
	admission, digest := readP2CosmosRebootAdmission(t, source, writerSHA)
	target := p2CosmosRebootTarget(source, writer)
	c, _, err := writer.recoveryCase()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(p2CosmosRebootDir, c.name+".json")
	identity := p2PostgresRecoveryIdentity{Started: now, Admission: digest}
	if phase == "resume" {
		identity = p2CosmosRebootIdentity(t, path, digest, writer.WriterReady)
	}
	deadline := identity.Started.Add(c.bound)
	if identity.Started.After(now) || !now.Before(deadline) ||
		deadline.After(p2CosmosTargetDeadline(source)) ||
		(phase == "initial" && deadline.Add(p2PostgresSetupReserve).After(p2CosmosTargetDeadline(source))) {
		t.Fatal("Gremlin reboot target and source verification must fit the original lease")
	}
	var arm p2Neo4jRebootArm
	var restart p2PostgresRestartReceipt
	var armSHA, boot string
	if phase == "resume" {
		arm, restart, armSHA, boot = p2CosmosRebootProof(t, admission, identity, now, deadline)
	} else {
		boot = p2Neo4jLoaderBoot(t)
		if err := os.Mkdir(p2CosmosRebootDir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(p2CosmosRebootDir, phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	requireHorizonTmpfs(t)
	secretDir := filepath.Dir(p2CosmosRebootDSN)
	if err := os.Mkdir(secretDir, 0700); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		for _, p := range []string{p2CosmosRebootDSN, filepath.Join(secretDir, "postgres.dsn"), secretDir} {
			if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
				t.Error(err)
			}
		}
	})
	credentials := p1Admission{Host: target.host, Deadline: source.Deadline, IdentityClientID: target.identity,
		WriterReadyAt: writer.WriterReady, FixtureDir: p2CSVFixtureDir, Output: output, TokenValidThroughLease: true}
	var paths map[string]string
	var exports map[string]portable.Manifest
	var oracles map[string]rangedigest.Manifest
	if phase == "initial" {
		setup, done := context.WithDeadline(ctx, identity.Started.Add(p2PostgresSetupReserve))
		defer done()
		requireP2CosmosFixtureMount(t, setup)
		reader, closeReader, err := p2CosmosOpenReader(setup, source)
		if err != nil {
			t.Fatal(err)
		}
		ru := source.MaxRU
		if err := reader.verify(setup, seed, &ru); err != nil {
			closeReader()
			t.Fatal(err)
		}
		closeReader()
		paths, exports, oracles = p2CosmosCleanFixture(t, writer, target.gremlin)
		createP2TargetDatabase(t, setup, cancel, credentials, target, filepath.Join(secretDir, "postgres.dsn"))
		if err := os.Rename(filepath.Join(output, "credential-validity.json"),
			filepath.Join(output, "maintenance-credential-validity.json")); err != nil {
			t.Fatal(err)
		}
		p2PostgresSyncJSON(t, path, p2CosmosJob(source, target, c, exports[c.dataset], p2CosmosRebootDSN))
		identity.ID, identity.Config = horizonModeJobID(t), p1FileSHA(t, path)
		p2PostgresSyncJSON(t, filepath.Join(p2CosmosRebootDir, "recovery-identity.json"), identity)
	} else {
		requireP2CosmosFixtureMount(t, ctx)
		paths, exports, oracles = p2CosmosCleanFixture(t, writer, target.gremlin)
	}
	var started time.Time
	stopMonitor := startHorizonTelemetry(t, ctx, cancel, credentials, target.worker, target.writer, target.identity, p2CSVStorageLimit, false, 8*time.Minute)
	defer func() {
		if stopMonitor != nil {
			stopMonitor(started)
		}
	}()
	stopSource := startP1CosmosTelemetry(t, ctx, cancel, target.cosmosAccount, output)
	defer func() {
		if stopSource != nil {
			stopSource(!started.IsZero())
		}
	}()
	defer startHorizonCredentials(t, ctx, cancel, credentials, target.database, target.worker, p2CosmosRebootDSN)()
	if phase == "initial" {
		setup, done := context.WithDeadline(ctx, identity.Started.Add(p2PostgresSetupReserve))
		initializeP2TargetDatabase(t, setup, target, p2CosmosRebootDSN)
		done()
	}
	conn := connectP1(t, ctx, p2CosmosRebootDSN, target.host)
	defer conn.Close(context.Background())
	if !p2WriterContract(t, ctx, conn, target.major, target.worker, target.database) {
		t.Fatal("reboot cannot switch HorizonDB writers")
	}
	var postgres, ageVersion string
	if err := conn.QueryRow(ctx, `SELECT version(), extversion FROM pg_extension WHERE extname='age'`).Scan(&postgres, &ageVersion); err != nil {
		p1DatabaseFailure(t, "read the original Gremlin reboot target version", err)
	}
	if !strings.HasPrefix(ageVersion, "1.8.") {
		t.Fatal("Gremlin reboot requires Apache AGE 1.8 on the original writer")
	}
	run := func(sample meta.Job, controls horizonCSVControls) {
		workerCase := c
		workerCase.recovery = false
		started = time.Now().UTC()
		runHorizonCSVProcess(t, ctx, conn, output, workerCase, path, identity.ID, phase == "resume", sample,
			"^TestHorizonDBP2CosmosLoaderRebootWorker$", []string{p2CosmosRebootChildEnv + "=1"}, controls)
	}
	if phase == "initial" {
		var armed bool
		run(meta.Job{}, horizonCSVControls{liveRSS: true, checkpoint: func(probe context.Context, sample meta.Job) error {
			if sample.CommittedRows >= p2Neo4jRebootMax {
				return errors.New("passed the Gremlin reboot checkpoint without the approved interruption")
			}
			if sample.CommittedRows < p2Neo4jRebootMin || armed {
				return nil
			}
			point, stop := context.WithTimeout(probe, 10*time.Second)
			defer stop()
			if err := freezeP2RebootWorkers(identity.ID); err != nil {
				return fmt.Errorf("freeze Gremlin reboot worker: %w", err)
			}
			cp, err := app.Status(point, path, identity.ID)
			if err != nil {
				return fmt.Errorf("read durable Gremlin reboot checkpoint: %T", err)
			}
			if cp.CommittedRows < sample.CommittedRows ||
				validateP2Neo4jRebootCheckpoint(identity.ID, cp, cp) != nil {
				return errors.New("Gremlin reboot requires the original durable job at 75--<80%")
			}
			cp.ErrorMessage = ""
			armPath := filepath.Join(p2CosmosRebootDir, "recovery-arm.json")
			p2PostgresSyncJSON(t, armPath, p2Neo4jRebootArm{identity, time.Now().UTC(), admission.Loader, boot, cp})
			p2PostgresSyncJSON(t, filepath.Join(p2CosmosRebootDir, "recovery-arm-ready.json"),
				map[string]string{"recoveryArmSha256": p1FileSHA(t, armPath)})
			armed = true
			return nil
		}})
		t.Fatal("initial Gremlin worker exited without the required external loader restart")
	}

	before, err := app.Status(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "read the original Gremlin reboot checkpoint", err)
	}
	if err := validateP2Neo4jRebootCheckpoint(identity.ID, arm.Checkpoint, before); err != nil {
		t.Fatal(err)
	}
	before.ErrorMessage = ""
	run(before, horizonCSVControls{liveRSS: true})
	var result app.LoadResult
	p1ReadJSON(t, filepath.Join(output, "resume-load.json"), &result)
	usage := result.SourceTelemetry
	if usage == nil || usage.Connector != "cosmos-nosql" || usage.Pages < 1 ||
		usage.RequestCharge <= 0 || math.IsNaN(usage.RequestCharge) || math.IsInf(usage.RequestCharge, 0) ||
		usage.ThrottledRequests < 0 {
		t.Fatal("Gremlin reboot loader did not report request units, query pages and throttling")
	}
	stored, err := app.Verify(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "verify resumed Gremlin reboot job", err)
	}
	if err := validateHorizonCommit(c, identity.ID, 0, before, stored, result, p2Neo4jRebootMin, p2Neo4jRebootMax); err != nil {
		t.Fatal(err)
	}
	stored.ErrorMessage = ""
	actual := verifyP2CleanDigest(t, ctx, p2CosmosRebootDSN, "independent Gremlin reboot target digest",
		rangedigest.Scenario{Base: paths["base"]}, identity.ID, target.gremlin)
	comparison, err := compareP1Target(target.gremlin, oracles["base"], actual)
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
	stopSource(true)
	stopSource = nil
	stopMonitor(started)
	stopMonitor = nil
	after := runP2CosmosSourceProof(t, source, sourceSHA, "loader-reboot-after", writer.Before)
	p2PostgresSyncJSON(t, filepath.Join(output, "recovery-suite.json"), map[string]any{
		"jobId": identity.ID, "rebootAdmissionSha256": digest, "armSha256": armSHA,
		"restart": restart, "loaderBootId": boot, "sourceBeforeSha256": writer.Before,
		"sourceAfterSha256": p1FileSHA(t, after), "targetVerificationSha256": p1FileSHA(t, verification),
		"resumeStartedSha256": p1FileSHA(t, filepath.Join(output, "resume-started.json")), "finishedAtUtc": time.Now().UTC(),
	})
}

func TestHorizonDBP2CosmosLoaderRebootWorker(t *testing.T) {
	if os.Getenv(p2CosmosRebootChildEnv) != "1" {
		t.Skip("explicit Gremlin reboot worker required")
	}
	phase := os.Getenv(p2CosmosRebootPhaseEnv)
	if (phase != "initial" && phase != "resume") || p2CosmosAdmittedRecovery(t) != "" || os.Getenv(p2CosmosWorkerEnv) != "" {
		t.Fatal("invalid Gremlin loader reboot worker phase")
	}
	source, sourceSHA := readP2CosmosAdmission(t, p2CosmosAdmissionEnv, true)
	now := time.Now().UTC()
	seed := readP2CosmosSeed(t, source, now)
	var writer p2CosmosWriterAdmission
	writerSHA := os.Getenv(p2CosmosMigrationEnv + "_SHA256")
	p2CosmosReadPinned(t, os.Getenv(p2CosmosMigrationEnv), writerSHA, &writer)
	beforeSource := readP2CosmosBefore(t, source, seed, sourceSHA, writer.Before, now)
	if err := writer.validateRecovery(source, sourceSHA, beforeSource, now); err != nil {
		t.Fatal(err)
	}
	admission, digest := readP2CosmosRebootAdmission(t, source, writerSHA)
	target := p2CosmosRebootTarget(source, writer)
	c, _, err := writer.recoveryCase()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(p2CosmosRebootDir, c.name+".json")
	identity := p2CosmosRebootIdentity(t, path, digest, writer.WriterReady)
	deadline := identity.Started.Add(c.bound)
	ctx, stop := context.WithDeadline(t.Context(), deadline)
	defer stop()
	if err := p2CosmosResolvePrivate(ctx, source.endpoints()); err != nil {
		t.Fatal(err)
	}
	job, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	export := p2CosmosPortable(t, c.dataset, writer, target.gremlin)
	if err := validateP2WorkerJob(job, p2CosmosJob(source, target, c, export, p2CosmosRebootDSN), target,
		readP2WorkerSecret(t, p2CosmosRebootDSN)); err != nil {
		t.Fatal(err)
	}
	load := app.LoadWithID
	output := filepath.Join(p2CosmosRebootDir, phase)
	if phase == "resume" {
		arm, restart, armSHA, boot := p2CosmosRebootProof(t, admission, identity, time.Now().UTC(), deadline)
		probe, done := context.WithDeadline(ctx, restart.Started.Add(15*time.Minute))
		defer done()
		reader, closeReader, err := p2CosmosOpenReader(probe, source)
		if err != nil {
			t.Fatal(err)
		}
		ru := source.MaxRU
		if err := reader.verify(probe, seed, &ru); err != nil {
			closeReader()
			t.Fatal(err)
		}
		closeReader()
		stored, err := app.Status(probe, path, identity.ID)
		if err != nil {
			p1DatabaseFailure(t, "Gremlin reboot worker checkpoint", err)
		}
		if err := validateP2Neo4jRebootCheckpoint(identity.ID, arm.Checkpoint, stored); err != nil {
			t.Fatal(err)
		}
		stored.ErrorMessage = ""
		at := time.Now().UTC()
		if !at.Before(restart.Started.Add(15*time.Minute)) || !at.Before(deadline) {
			t.Fatal("Gremlin resume handoff passed the restart window")
		}
		p2PostgresSyncJSON(t, filepath.Join(output, "resume-started.json"), map[string]any{
			"jobId": identity.ID, "armSha256": armSHA, "restartEvidenceSha256": os.Getenv(p2CosmosRebootEventEnv),
			"loaderBootId": boot, "checkpoint": stored, "resumedAtUtc": at})
		if !time.Now().Before(restart.Started.Add(15 * time.Minute)) {
			t.Fatal("Gremlin resume proof passed the restart window")
		}
		load = app.Resume
	}
	result, err := load(ctx, path, identity.ID)
	if err != nil {
		p1DatabaseFailure(t, "Gremlin loader reboot "+phase, err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, phase+"-load.json"), result)
}

func TestHorizonDBP2CosmosRecoveryAdmissionsAndSourceFaultIsolation(t *testing.T) {
	a := testP2CosmosAdmission()
	a.Source = "cosmos"
	writerSHA := strings.Repeat("a", 64)
	for _, kind := range []p2CosmosRecoveryKind{p2CosmosProcessRecovery, p2CosmosSourceRecovery, p2CosmosTargetRecovery} {
		source := a
		if kind == p2CosmosTargetRecovery {
			source.Source = "gremlin"
		}
		adm := p2CosmosRecoveryAdmission{
			Format: fmt.Sprintf("agefreighter-horizondb-p2-cosmos-%s-recovery-v1", kind),
			Source: source.Source, Lease: source.Lease, Writer: writerSHA,
		}
		if err := adm.validate(source, writerSHA, kind); err != nil {
			t.Fatalf("valid %s recovery admission failed: %v", kind, err)
		}
		other := source
		other.Source = "gremlin"
		if kind == p2CosmosTargetRecovery {
			other.Source = "cosmos"
		}
		if err := adm.validate(other, writerSHA, kind); err == nil {
			t.Fatalf("wrong source accepted for %s recovery", kind)
		}
	}
	gremlinSource := a
	gremlinSource.Source = "gremlin"
	reboot := p2CosmosRebootAdmission{
		Format: "agefreighter-horizondb-p2-cosmos-loader-reboot-v1", Source: "gremlin",
		Lease: gremlinSource.Lease, Writer: writerSHA, Loader: gremlinSource.workerResource(), Fixture: writerSHA,
	}
	if err := reboot.validate(gremlinSource, writerSHA); err != nil {
		t.Fatalf("valid Gremlin reboot admission failed: %v", err)
	}
	if err := reboot.validate(a, writerSHA); err == nil {
		t.Fatal("non-Gremlin source accepted for Gremlin loader reboot")
	}
	gremlinShared := gremlinSource
	gremlinShared.SourceWave = "20261127-w01"
	if gremlinShared.accountResource() != "/subscriptions/"+gremlinShared.Subscription+"/resourceGroups/rg-agefreighter-horizon-p2-20261127-w01-gremlin-source/providers/Microsoft.DocumentDB/databaseAccounts/"+gremlinShared.Account {
		t.Fatalf("unexpected shared sourceWave accountResource: %s", gremlinShared.accountResource())
	}
	now := gremlinShared.cutoff().Add(-30 * time.Minute)
	if _, err := gremlinShared.scanDeadline("afhp2-"+gremlinShared.lane(), now); err != nil {
		t.Fatalf("valid sourceWaveId rejected: %v", err)
	}
	gremlinShared.SourceWave = "bad-wave"
	if _, err := gremlinShared.scanDeadline("afhp2-"+gremlinShared.lane(), now); err == nil {
		t.Fatal("invalid sourceWaveId accepted")
	}
}
