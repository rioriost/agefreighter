//go:build linux || darwin

package simulation_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2CosmosMigrationEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_MIGRATION_ADMISSION"
	p2CosmosWorkerEnv    = "AGEFREIGHTER_HORIZON_P2_COSMOS_WORKER"
	p2CosmosResultDir    = p2CSVEvidenceDir + "/cosmos-results"
	p2CosmosReplaceGroup = "create-replace"
	p2CosmosDeltaGroup   = "create-append-upsert"
)

type p2CosmosWriterAdmission struct {
	Identity        string            `json:"identityClientId"`
	Host            string            `json:"writerHost"`
	WriterReady     time.Time         `json:"writerReadyAtUtc"`
	SourceAdmission string            `json:"sourceAdmissionSha256"`
	Before          string            `json:"sourceBeforeSha256"`
	Group           string            `json:"cleanGroup"`
	CaseSeconds     map[string]int    `json:"caseSeconds"`
	Portables       map[string]string `json:"portableManifestSha256"`
	Oracles         map[string]string `json:"targetOracleSha256"`
}

func (w p2CosmosWriterAdmission) cases() ([]p1Case, time.Duration, error) {
	var modes []string
	switch w.Group {
	case p2CosmosReplaceGroup:
		modes = []string{"create", "replace"}
	case p2CosmosDeltaGroup:
		modes = []string{"create", "append", "upsert"}
	default:
		return nil, 0, errors.New("require one of the two ordered Cosmos clean groups")
	}
	cases, _ := p2OrdinaryCleanCases()
	cases = slices.DeleteFunc(cases, func(c p1Case) bool { return !slices.Contains(modes, c.name) })
	if len(w.CaseSeconds) != len(cases) {
		return nil, 0, errors.New("require a time budget for each case in the selected Cosmos clean group")
	}
	var sum time.Duration
	for i := range cases {
		seconds := w.CaseSeconds[cases[i].name]
		if seconds < 1 || seconds > 24*60*60 {
			return nil, 0, fmt.Errorf("invalid Cosmos %s case budget", cases[i].name)
		}
		cases[i].bound = time.Duration(seconds) * time.Second
		sum += cases[i].bound
	}
	return cases, sum, nil
}

func p2CosmosTargetDeadline(a p2CosmosAdmission) time.Time {
	return a.cutoff().Add(-time.Duration(a.MaxSeconds)*time.Second - p2PostgresSourceHandoff)
}

func p2CosmosTargetWindow(a p2CosmosAdmission, now time.Time, budget time.Duration) (time.Time, time.Time, error) {
	target := p2CosmosTargetDeadline(a)
	setup := target.Add(-budget)
	if budget <= 0 || now.Add(p2PostgresSetupReserve).After(setup) {
		return time.Time{}, time.Time{}, errors.New("Cosmos clean group does not fit before the full source-after and retirement reserves")
	}
	return target, setup, nil
}

func (w p2CosmosWriterAdmission) validate(a p2CosmosAdmission, digest string, before p2CosmosProof, now time.Time) error {
	prefix := regexp.QuoteMeta("afhp2-" + a.lane())
	if !p1UUIDPattern.MatchString(w.Identity) || !p1SHA.MatchString(digest) || w.SourceAdmission != digest || !p1SHA.MatchString(w.Before) ||
		!regexp.MustCompile(`^`+prefix+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(w.Host) ||
		w.WriterReady.Before(before.Finished) || !w.WriterReady.Before(now) {
		return errors.New("require the exact Cosmos source admission and a HorizonDB writer admitted after source-before")
	}
	cases, _, err := w.cases()
	if err != nil {
		return err
	}
	datasets := make(map[string]bool)
	for _, c := range cases {
		datasets[c.dataset] = true
	}
	if len(w.Portables) != len(datasets) || len(w.Oracles) != len(datasets) {
		return errors.New("require exactly the input manifests and final target oracles for the selected Cosmos clean group")
	}
	for dataset := range datasets {
		if !p1SHA.MatchString(w.Portables[dataset]) || !p1SHA.MatchString(w.Oracles[dataset]) {
			return fmt.Errorf("Cosmos %s fixture mapping or target oracle is not independently pinned", dataset)
		}
	}
	return nil
}

func (w p2CosmosWriterAdmission) target(a p2CosmosAdmission) p2CleanTarget {
	worker := "afhp2-" + a.lane()
	return p2CleanTarget{
		worker: worker, host: w.Host, identity: w.Identity, major: a.Major, deadline: a.Deadline, writerReady: w.WriterReady,
		database: "hs_p2_" + strings.ReplaceAll(a.lane(), "-", "_"),
		writer:   fmt.Sprintf("/subscriptions/%s/resourceGroups/rg-agefreighter-horizon-p2-%s/providers/%s/%s", a.Subscription, a.lane(), p1MetricsProvider, worker),
		output:   p2CosmosResultDir, selector: "^TestHorizonDBP2CosmosMigrationWorker$", workerEnv: p2CosmosWorkerEnv,
		cosmosAccount: a.accountResource(), gremlin: a.Source == "gremlin",
	}
}

func readP2CosmosCleanAdmission(t *testing.T) (p2CosmosAdmission, string, p2CosmosSeedReadback, p2CosmosWriterAdmission, string) {
	t.Helper()
	a, digest := readP2CosmosAdmission(t, p2CosmosAdmissionEnv, true)
	now := time.Now().UTC()
	seed := readP2CosmosSeed(t, a, now)
	var writer p2CosmosWriterAdmission
	writerSHA := os.Getenv(p2CosmosMigrationEnv + "_SHA256")
	p2CosmosReadPinned(t, os.Getenv(p2CosmosMigrationEnv), writerSHA, &writer)
	before := readP2CosmosBefore(t, a, seed, digest, writer.Before, now)
	if err := writer.validate(a, digest, before, now); err != nil {
		t.Fatal(err)
	}
	return a, digest, seed, writer, writerSHA
}

func p2CosmosPortable(t *testing.T, name string, w p2CosmosWriterAdmission, gremlin bool) portable.Manifest {
	t.Helper()
	var export portable.Manifest
	p2CosmosReadPinned(t, filepath.Join(p2CosmosStagingDir, name+"-portable.json"), w.Portables[name], &export)
	format := ""
	if gremlin {
		format = portable.GremlinDocumentFormat
	}
	vertices, edges := int64(160_000), int64(400_000)
	if name == "base" {
		vertices, edges = 16_000_000, 40_000_000
	}
	if export.Version != 1 || export.DocumentFormat != format || export.FixtureRoot != p2CSVRoots[name].raw ||
		export.Plan.Phase != fixture.PhaseP2 || export.Plan.VertexTotal != vertices || export.Plan.EdgeTotal != edges ||
		len(export.Tables) != len(export.Plan.VertexSpecs)+len(export.Plan.EdgeSpecs) || len(export.Tables) == 0 {
		t.Fatalf("Cosmos %s source mapping does not describe the pinned P2 layout", name)
	}
	return export
}

var p2CosmosFinalFixtureRoots = map[string]string{
	"base":   p2CSVRoots["base"].raw,
	"append": "aa7ed509ae66325056036d12e6930e4ac4186f1262ec4a8eee5e3de9f2589b79",
	"upsert": "00b0d8658d276442e24e1322cd24f2843b08b657aee0b01e6891bbc2696c0595",
}

var p2CosmosGremlinRoots = map[string]string{
	"base":   "a8fbb6eef31b376000791d80df630c11f23c900a6db6fca101f9a7a1a4d16500",
	"append": "bbbb98ebf8031abb0b80a2d8c93760f8b380e2cabb0571659c63f73d69963cfe",
	"upsert": "f8d054afed7ec59e6089450742b62bfcf797c9fc0138a729b9ba638e235b3b38",
}

func validateP2CosmosOracle(name string, gremlin bool, oracle rangedigest.Manifest) error {
	version, root := rangedigest.CanonicalVersion, p2CSVRoots[name].canonical
	if gremlin {
		version, root = rangedigest.GremlinCanonicalVersion, p2CosmosGremlinRoots[name]
	}
	rows, leaves := int64(p2CSVBaseRows+p2CSVDeltaRows), 577
	if name == "base" {
		rows, leaves = p2CSVBaseRows, 561
	}
	if root == "" || oracle.Version != rangedigest.ManifestVersion || oracle.Source != "fixture" ||
		oracle.CanonicalVersion != version || oracle.FixtureRoot != p2CosmosFinalFixtureRoots[name] ||
		oracle.RootSHA256 != root || oracle.RangeRows != 100_000 || oracle.RecordCount != rows || len(oracle.Leaves) != leaves {
		return fmt.Errorf("Cosmos %s target oracle does not describe the pinned final graph", name)
	}
	return nil
}

func p2CosmosCleanFixture(t *testing.T, w p2CosmosWriterAdmission, gremlin bool) (map[string]string, map[string]portable.Manifest, map[string]rangedigest.Manifest) {
	t.Helper()
	paths, exports, oracles := map[string]string{}, map[string]portable.Manifest{}, map[string]rangedigest.Manifest{}
	for name := range w.Portables {
		paths[name] = filepath.Join(p2CSVFixtureDir, "raw", name, "manifest.json")
		exports[name] = p2CosmosPortable(t, name, w, gremlin)
		var oracle rangedigest.Manifest
		p2CosmosReadPinned(t, filepath.Join(p2CosmosStagingDir, name+"-target-oracle.json"), w.Oracles[name], &oracle)
		if err := validateP2CosmosOracle(name, gremlin, oracle); err != nil {
			t.Fatal(err)
		}
		oracles[name] = oracle
	}
	return paths, exports, oracles
}

func p2CosmosJob(a p2CosmosAdmission, target p2CleanTarget, c p1Case, export portable.Manifest, secret string) config.LoadJob {
	job := tinyJob(export, "", a.Source, a.Major)
	source := job.Source.Cosmos
	source.Endpoint, source.Database, source.PageSize = "https://"+a.dnsName()+":443/", p1CosmosDatabase, 1000
	if source.Gremlin != nil {
		source.Gremlin.Container, source.Gremlin.MaxDiscoveryDocuments = c.dataset, 100_000
	}
	for i := range source.Vertices {
		source.Vertices[i].Container = c.dataset
	}
	for i := range source.Edges {
		source.Edges[i].Container = c.dataset
	}
	job.Metadata.Name = target.worker + "-" + c.name
	job.Target.Mode, job.Target.Graph = c.mode, target.database
	job.Target.Connection = config.SecretRef{File: secret}
	job.Runtime.BatchRows, job.Runtime.BatchBytes, job.Runtime.MaxTargetConnections = 20_000, 64<<20, 4
	return job
}

func TestHorizonDBP2CosmosMigrateClean(t *testing.T) {
	if os.Getenv(p2CosmosMigrationEnv) == "" || os.Getenv(p2CosmosWorkerEnv) != "" ||
		p2CosmosAdmittedRecovery(t) != "" || os.Getenv(p2CosmosRebootPhaseEnv) != "" {
		t.Skip("explicit P2 Cosmos split clean lease required")
	}
	a, digest, seed, writer, writerSHA := readP2CosmosCleanAdmission(t)
	cases, budget, err := writer.cases()
	if err != nil {
		t.Fatal(err)
	}
	targetDeadline, setupDeadline, err := p2CosmosTargetWindow(a, time.Now(), budget)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(filepath.Join(p2CSVEvidenceDir, "cosmos-source-after")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("require a fresh Cosmos source-after phase")
	}
	target := writer.target(a)
	if err := os.Mkdir(target.output, 0700); err != nil {
		t.Fatal("cannot claim the one-shot Cosmos clean group:", err)
	}
	var outcome p2CleanOutcome
	if !t.Run("target", func(t *testing.T) {
		outcome = runP2CleanTarget(t, target, cases, targetDeadline, setupDeadline,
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
		t.Fatal("Cosmos target clean group failed")
	}
	modes := make([]string, len(cases))
	for i, c := range cases {
		modes[i] = c.name
	}
	finished := time.Now().UTC()
	if outcome.active <= 0 || !slices.Equal(outcome.modes, modes) || finished.After(targetDeadline) {
		t.Fatal("Cosmos clean group did not verify every selected target case")
	}
	targetPath := filepath.Join(target.output, "clean-cases.json")
	p2PostgresSyncJSON(t, targetPath, map[string]any{
		"admissionSha256": writerSHA, "sourceBeforeSha256": writer.Before, "cleanGroup": writer.Group,
		"activeGeneration": outcome.active, "modes": outcome.modes, "finishedAtUtc": finished,
	})
	after := runP2CosmosSourceProof(t, a, digest, "after", writer.Before)
	targetSHA, afterSHA := p1FileSHA(t, targetPath), p1FileSHA(t, after)
	finished = time.Now().UTC()
	if !finished.Before(a.cutoff()) {
		t.Fatal("Cosmos clean group exceeded its evidence cutoff")
	}
	p2PostgresSyncJSON(t, filepath.Join(target.output, "clean-suite.json"), map[string]any{
		"admissionSha256": writerSHA, "sourceAdmissionSha256": digest, "cleanGroup": writer.Group,
		"targetCleanSha256": targetSHA, "sourceAfterSha256": afterSHA, "finishedAtUtc": finished,
	})
}

func TestHorizonDBP2CosmosMigrationWorker(t *testing.T) {
	name := os.Getenv(p2CosmosWorkerEnv)
	if name == "" || os.Getenv(p2CosmosMigrationEnv) == "" {
		t.Skip("explicit P2 Cosmos migration worker admission required")
	}
	if os.Getenv(p2CosmosRebootPhaseEnv) != "" {
		t.Fatal("one-boot Cosmos worker cannot run under the reboot admission")
	}
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_RESUME")
	kind := p2CosmosAdmittedRecovery(t)
	var a p2CosmosAdmission
	var writer p2CosmosWriterAdmission
	var writerSHA string
	var c p1Case
	var target p2CleanTarget
	load := app.LoadWithID
	startedFile := name + "-started.json"
	if kind != "" {
		a, _, _, writer, writerSHA = readP2CosmosRecoveryMigration(t, kind)
		var err error
		c, _, err = writer.recoveryCase()
		if err != nil || name != c.name || (phase != "false" && phase != "true") {
			t.Fatal("require the exact Cosmos recovery case and worker phase")
		}
		target = p2CosmosRecoveryTarget(a, writer, kind)
		if phase == "true" {
			load = app.Resume
			startedFile = c.name + "-resume-started.json"
		} else {
			startedFile = c.name + "-initial-started.json"
		}
	} else {
		a, _, _, writer, writerSHA = readP2CosmosCleanAdmission(t)
		cases, _, err := writer.cases()
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(cases, func(c p1Case) bool { return c.name == name })
		if i < 0 || phase != "" {
			t.Fatal("Cosmos worker case is outside the admitted clean group")
		}
		c, target = cases[i], writer.target(a)
	}
	id := os.Getenv("AGEFREIGHTER_HORIZON_P2_JOB_ID")
	var receipt struct {
		Job  string `json:"jobId"`
		Mode string `json:"mode"`
	}
	p1ReadJSON(t, filepath.Join(target.output, c.name+"-identity.json"), &receipt)
	if !p1UUIDPattern.MatchString(id) || receipt.Job != id || receipt.Mode != c.name {
		t.Fatal("require the original Cosmos clean job identity")
	}
	path := filepath.Join(target.output, c.name+".json")
	job, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	secret := job.Target.Connection.File
	raw := readP2CleanWorkerSecret(t, secret)
	expected := p2CosmosJob(a, target, c, p2CosmosPortable(t, c.dataset, writer, target.gremlin), secret)
	if err := validateP2CleanWorkerJob(job, expected, target, raw); err != nil {
		t.Fatal(err)
	}
	ctx, stop := context.WithDeadline(t.Context(), p2CosmosTargetDeadline(a))
	defer stop()
	if kind == p2CosmosTargetRecovery {
		requireP2TargetFaultRoute(t, ctx, writer.Host)
	}
	if kind == p2CosmosSourceRecovery {
		requireP2CosmosSourceFaultRoute(t, ctx, a)
	} else if err := p2CosmosResolvePrivate(ctx, a.endpoints()); err != nil {
		t.Fatal(err)
	}
	p2PostgresSyncJSON(t, filepath.Join(target.output, startedFile), map[string]string{"jobId": id, "admissionSha256": writerSHA})
	result, err := load(ctx, path, id)
	if err != nil {
		if kind == p2CosmosSourceRecovery && phase == "false" {
			observeP2CosmosSourceExit(t, ctx, target.output, id, err)
		}
		if kind == p2CosmosTargetRecovery && phase == "false" {
			t.Logf("isolated Cosmos loader could not complete its target operation (%T)", err)
			os.Exit(p2CSVFaultExit)
		}
		p1DatabaseFailure(t, "P2 Cosmos "+c.name+" load", err)
	}
	writeTinyJSON(t, filepath.Join(target.output, c.name+"-load.json"), result)
}

func TestHorizonDBP2CosmosSplitCleanAdmission(t *testing.T) {
	a := testP2CosmosAdmission()
	digest := strings.Repeat("a", 64)
	before := p2CosmosProof{Finished: a.Starts.Add(10 * time.Minute)}
	w := p2CosmosWriterAdmission{
		Identity: a.Reader, Host: "afhp2-" + a.lane() + ".rw.abc123.japaneast.horizondb.azure.com",
		WriterReady: before.Finished.Add(time.Minute), SourceAdmission: digest, Before: strings.Repeat("f", 64),
		Group: p2CosmosReplaceGroup, CaseSeconds: map[string]int{"create": 3600, "replace": 3600},
		Portables: map[string]string{"base": digest}, Oracles: map[string]string{"base": digest},
	}
	now := a.Starts.Add(30 * time.Minute)
	if err := w.validate(a, digest, before, now); err != nil {
		t.Fatal(err)
	}
	cases, allotted, err := w.cases()
	if err != nil || len(cases) != 2 || cases[0].mode != config.LoadCreate || cases[1].mode != config.LoadReplace {
		t.Fatalf("replace is not preceded by a fresh create: %v, %v", cases, err)
	}
	if _, _, err := p2CosmosTargetWindow(a, now, allotted); err != nil {
		t.Fatal(err)
	}
	lastStart := a.cutoff().Add(-30*time.Minute - time.Minute - 15*time.Minute - 2*time.Hour)
	if _, _, err := p2CosmosTargetWindow(a, lastStart.Add(time.Nanosecond), allotted); err == nil {
		t.Fatal("target cases can consume time reserved for the complete source-after scan")
	}
	w.Group = p2CosmosDeltaGroup
	w.CaseSeconds = map[string]int{"create": 3600, "append": 1200, "upsert": 1200}
	w.Portables = map[string]string{"base": digest, "append": digest, "upsert": digest}
	w.Oracles = w.Portables
	if err := w.validate(a, digest, before, now); err != nil {
		t.Fatal(err)
	}
	cases, _, err = w.cases()
	if err != nil || len(cases) != 3 || cases[0].mode != config.LoadCreate || cases[1].mode != config.LoadAppend ||
		cases[2].mode != config.LoadUpsert {
		t.Fatalf("delta group did not preserve the new-base, append and upsert order: %v, %v", cases, err)
	}
	w.CaseSeconds["replace"] = 1200
	delete(w.CaseSeconds, "create")
	if err := w.validate(a, digest, before, now); err == nil {
		t.Fatal("a mixed target case group without its fresh create was admitted")
	}
	w.CaseSeconds["create"] = 3600
	delete(w.CaseSeconds, "replace")
	w.WriterReady = before.Finished.Add(-time.Nanosecond)
	if err := w.validate(a, digest, before, now); err == nil {
		t.Fatal("a writer admitted before source verification was accepted")
	}
}

func TestHorizonDBP2CosmosCleanJobRejectsSourceDrift(t *testing.T) {
	const secret = "/dev/shm/agefreighter-p1-1234/target.dsn"
	export := portable.Manifest{Tables: []portable.Table{
		{Kind: "node", Name: "Item", Columns: []string{"source_key", "external_id"}, Types: map[string]string{"source_key": "int64"}},
		{Kind: "edge", Name: "Contains", StartLabel: "Item", EndLabel: "Item",
			Columns: []string{"source_key", "relationship_id", "start_id", "end_id"}, Types: map[string]string{"source_key": "int64"}},
	}}
	for _, mode := range []string{"cosmos", "gremlin"} {
		t.Run(mode, func(t *testing.T) {
			a := testP2CosmosAdmission()
			a.Source = mode
			target := (p2CosmosWriterAdmission{Host: "afhp2-" + a.lane() + ".rw.abc123.japaneast.horizondb.azure.com"}).target(a)
			c := p1Case{name: "append", dataset: "append", mode: config.LoadAppend}
			job := p2CosmosJob(a, target, c, export, secret)
			dsn := fmt.Sprintf("postgresql://%s:offline@%s:5432/%s?sslmode=verify-full", target.worker, target.host, target.database)
			raw, err := json.Marshal(job)
			if err != nil {
				t.Fatal(err)
			}
			got, err := config.Parse(raw)
			if err != nil {
				t.Fatal(err)
			}
			if err := validateP2CleanWorkerJob(got, job, target, dsn); err != nil {
				t.Fatal(err)
			}
			if got.Source.Cosmos.Gremlin != nil {
				got.Source.Cosmos.Gremlin.Container = "base"
			} else {
				got.Source.Cosmos.Edges[0].Container = "base"
			}
			if err := validateP2CleanWorkerJob(got, job, target, dsn); err == nil {
				t.Fatal("an append worker can read from the base container")
			}
		})
	}
}

func TestHorizonDBP2CosmosGremlinBackupUsesPartitionedParity(t *testing.T) {
	graph := "retired_graph"
	oracle := rangedigest.Manifest{
		Version: rangedigest.ManifestVersion, CanonicalVersion: rangedigest.GremlinCanonicalVersion, Source: "fixture",
		FixtureRoot: "offline", RootSHA256: "offline-root", RangeRows: 100_000, RecordCount: 1,
		Leaves: []rangedigest.Leaf{{Kind: "v", Name: "Item", Rows: 1, SHA256: "offline-leaf"}},
	}
	backup := oracle
	backup.Source, backup.Graph = "apache-age", graph
	dir := t.TempDir()
	(&p2CSVReplaceObserver{backup: graph}).verifyBackup(t, dir, backup, oracle, true)
	var receipt struct {
		Backup     rangedigest.Manifest   `json:"backup"`
		Comparison rangedigest.Comparison `json:"comparison"`
	}
	p1ReadJSON(t, filepath.Join(dir, "replace-backup.json"), &receipt)
	if receipt.Comparison.Status != "pass" || receipt.Backup.Graph != graph {
		t.Fatal("Gremlin backup was not independently checked against the partitioned oracle")
	}
}
