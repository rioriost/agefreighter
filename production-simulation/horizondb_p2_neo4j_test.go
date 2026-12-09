//go:build linux || darwin

package simulation_test

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/neo4j/neo4j-go-driver/v6/neo4j"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2Neo4jAdmissionEnv = "AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_ADMISSION"
	p2Neo4jSeedEnv      = "AGEFREIGHTER_HORIZON_P2_NEO4J_SEED_ADMISSION"
	p2Neo4jOfflineEnv   = "AGEFREIGHTER_HORIZON_P2_NEO4J_OFFLINE_SEED_ADMISSION"
	p2Neo4jPassword     = "/run/agefreighter-p2-neo4j-client/password"
	p2Neo4jSetupDir     = p2CSVEvidenceDir + "/neo4j-staging"
	p2Neo4jBefore       = p2CSVEvidenceDir + "/neo4j-source-before/receipt.json"
	p2Neo4jRangeRows    = 100_000
	p2Neo4j44CleanWave  = "20261202-w01"
	p2Neo4j44CleanPG17  = "10.86.2.36"
	p2Neo4j44CleanPG18  = "10.86.2.52"
)

type p2Neo4jAdmission struct {
	Wave        string    `json:"waveId"`
	Source      string    `json:"source"`
	Major       int       `json:"postgresqlMajor"`
	Lease       string    `json:"leaseId"`
	Starts      time.Time `json:"startedAtUtc"`
	Deadline    time.Time `json:"deadlineUtc"`
	SourceIP    string    `json:"sourceIPv4"`
	Certificate string    `json:"sourceCertificateSha256"`
	Guard       string    `json:"guardConfigSha256"`
	Fixture     string    `json:"sourceFixtureReceiptSha256"`
	Executable  string    `json:"executableSha256"`
}

func (a p2Neo4jAdmission) worker() string {
	return fmt.Sprintf("afhp2-%s-%s-pg%d", a.Wave, a.Source, a.Major)
}

func (a p2Neo4jAdmission) version() string {
	switch a.Source {
	case "neo4j44":
		return "4.4.48"
	case "neo4j526":
		return "5.26.30"
	default:
		return ""
	}
}

func (a p2Neo4jAdmission) validate(host string, now time.Time) error {
	if a.version() == "" || (a.Major != 17 && a.Major != 18) ||
		!p2PostgresWavePattern.MatchString(a.Wave) || host != a.worker() ||
		!p1UUIDPattern.MatchString(a.Lease) || !p1SHA.MatchString(a.Certificate) ||
		!p1SHA.MatchString(a.Guard) || !p1SHA.MatchString(a.Fixture) || !p1SHA.MatchString(a.Executable) {
		return errors.New("require the independently admitted P2 Neo4j loader, lease, and source proofs")
	}
	if _, err := time.Parse("20060102", a.Wave[:8]); err != nil {
		return errors.New("invalid P2 Neo4j wave date")
	}
	ip, err := netip.ParseAddr(a.SourceIP)
	if err != nil || !ip.Is4() || !ip.IsPrivate() || a.SourceIP != ip.String() {
		return errors.New("P2 Neo4j source must use the exact admitted private IPv4 address")
	}
	if now.Before(a.Starts) || a.Deadline.After(a.Starts.Add(24*time.Hour)) ||
		!now.Before(a.Deadline.Add(-p2PostgresRetirementMargin-p2PostgresEvidenceMargin)) {
		return errors.New("P2 Neo4j source proof cannot run outside its lease and evidence reserves")
	}
	return nil
}

func (a p2Neo4jAdmission) address() string {
	return net.JoinHostPort(a.SourceIP, "7687")
}

func (a p2Neo4jAdmission) approved44CleanLane() bool {
	if a.Wave != p2Neo4j44CleanWave || a.Source != "neo4j44" || !a.Deadline.After(a.Starts) ||
		a.Deadline.Sub(a.Starts) > 16*time.Hour {
		return false
	}
	return (a.Major == 17 && a.SourceIP == p2Neo4j44CleanPG17) ||
		(a.Major == 18 && a.SourceIP == p2Neo4j44CleanPG18)
}

func (a p2Neo4jAdmission) offlineSeedAddress() (p2Neo4jAdmission, error) {
	if !a.approved44CleanLane() {
		return a, errors.New("offline Neo4j seeding requires an approved 16-hour Neo4j 4.4 clean lane")
	}
	a.SourceIP = "127.0.0.1"
	return a, nil
}

func (a p2Neo4jAdmission) run() string {
	return fmt.Sprintf("r%spg%d", strings.ReplaceAll(a.Wave, "-", ""), a.Major)
}

func p2Neo4jConnector(a p2Neo4jAdmission, export portable.Manifest, dataset string) (config.Source, error) {
	n := &config.Neo4jSource{URI: "bolt+s://" + a.address(), Database: "neo4j", Username: "neo4j",
		Password: &config.SecretRef{File: p2Neo4jPassword}, MultiLabelPolicy: config.Neo4jMultiLabelConfigured}
	run := a.run()
	if err := setHorizonNeo4jMappings(n, export, a.Source, run, dataset, fixture.PhaseP2); err != nil {
		return config.Source{}, err
	}
	// Use a run-scoped identity even for datasets with the same graph labels.
	n.SourceID = "horizon-p2-" + a.Source + "-" + run + "-" + dataset
	return config.Source{Type: config.SourceNeo4j, Namespace: "production-simulation", Neo4j: n}, nil
}

type p2Neo4jFixtureReceipt struct {
	PreparedAt time.Time         `json:"preparedAtUtc"`
	Portable   map[string]string `json:"portableManifestSha256"`
}

type p2Neo4jSourceEvidence struct {
	Admission   string                          `json:"admissionSha256"`
	Version     string                          `json:"version"`
	Certificate string                          `json:"certificateSha256"`
	Started     time.Time                       `json:"startedAtUtc"`
	Finished    time.Time                       `json:"finishedAtUtc"`
	Datasets    map[string]rangedigest.Manifest `json:"datasets"`
}

func (e p2Neo4jSourceEvidence) validate(a p2Neo4jAdmission, digest string, latest time.Time) error {
	if e.Admission != digest || e.Version != a.version() || e.Certificate != a.Certificate ||
		e.Started.Before(a.Starts) || !e.Finished.After(e.Started) || e.Finished.After(latest) ||
		e.Finished.After(a.Deadline.Add(-p2PostgresRetirementMargin-p2PostgresEvidenceMargin)) ||
		len(e.Datasets) != len(p1FixtureOrder) {
		return errors.New("source receipt does not identify a completed proof on the admitted Neo4j lane")
	}
	for _, dataset := range p1FixtureOrder {
		rows, leaves, root := p2Neo4jStandalone(dataset)
		m := e.Datasets[dataset]
		if m.Version != rangedigest.ManifestVersion || m.CanonicalVersion != rangedigest.CanonicalVersion ||
			m.Source != "neo4j" || m.FixtureRoot != p2CSVRoots[dataset].raw || m.RangeRows != p2Neo4jRangeRows ||
			m.RecordCount != rows || len(m.Leaves) != leaves || m.RootSHA256 != root {
			return fmt.Errorf("source receipt does not cover the complete Neo4j %s dataset", dataset)
		}
	}
	return nil
}

func p2Neo4jStandalone(dataset string) (int64, int, string) {
	switch dataset {
	case "base":
		return p2CSVBaseRows, 561, p2CSVRoots["base"].canonical
	case "append":
		return p2CSVDeltaRows, 18, "855cd7a592675e52684b6cf8f94f3abc64166d9f7f3fd6f6dfcb1a3dfc34c8ac"
	case "upsert":
		return p2CSVDeltaRows, 18, "ce9b79943ec482f60a4af59d33b35748292bc6e0cb60784b208411fc7ee3cd36"
	}
	panic("unknown P2 fixture dataset: " + dataset)
}

func readP2Neo4jBefore(t *testing.T, a p2Neo4jAdmission, admissionSHA, beforeSHA string, latest time.Time) p2Neo4jSourceEvidence {
	t.Helper()
	if !p1SHA.MatchString(beforeSHA) || p1FileSHA(t, p2Neo4jBefore) != beforeSHA {
		t.Fatal("source-before receipt differs from the independent readback")
	}
	var before p2Neo4jSourceEvidence
	p1ReadJSON(t, p2Neo4jBefore, &before)
	if err := before.validate(a, admissionSHA, latest); err != nil {
		t.Fatal(err)
	}
	return before
}

func requireP2Neo4jPrivateAdmission(t *testing.T, path string) {
	t.Helper()
	if !filepath.IsAbs(path) {
		t.Fatal("require the absolute P2 Neo4j admission receipt path")
	}
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 || runtime.GOOS != "linux" || os.Geteuid() != 0 {
		t.Fatal("require a private admission on the dedicated Linux P2 Neo4j VM")
	}
	if stat, ok := info.Sys().(*syscall.Stat_t); !ok || stat.Uid != 0 {
		t.Fatal("require a root-owned P2 Neo4j admission or evidence file")
	}
}

func readP2Neo4jAdmission(t *testing.T, path string, sourceVM bool) (p2Neo4jAdmission, string) {
	t.Helper()
	requireP2Neo4jPrivateAdmission(t, path)
	var a p2Neo4jAdmission
	p1ReadJSON(t, path, &a)
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	if sourceVM {
		if !strings.HasSuffix(host, "-source") {
			t.Fatal("only the exact source VM may seed the P2 Neo4j fixture")
		}
		host = strings.TrimSuffix(host, "-source")
	}
	if err := a.validate(host, time.Now()); err != nil {
		t.Fatal(err)
	}
	executable, err := os.Executable()
	if err != nil || p1FileSHA(t, executable) != a.Executable {
		t.Fatal("Neo4j qualification executable differs from its approval")
	}
	return a, p1FileSHA(t, path)
}

func readP2Neo4jPassword(t *testing.T) string {
	t.Helper()
	info, err := os.Lstat(p2Neo4jPassword)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 {
		t.Fatal("require the dedicated private Neo4j credential")
	}
	password, err := os.ReadFile(p2Neo4jPassword)
	if err != nil || !regexp.MustCompile(`^[a-f0-9]{64}$`).Match(password) {
		t.Fatal("require the dedicated Neo4j credential in the approved format")
	}
	return string(password)
}

func readP2Neo4jFixture(t *testing.T, a p2Neo4jAdmission) map[string]portable.Manifest {
	t.Helper()
	path := filepath.Join(p2Neo4jSetupDir, "source-fixture.json")
	if p1FileSHA(t, path) != a.Fixture {
		t.Fatal("Neo4j source fixture receipt differs from its admission")
	}
	var receipt p2Neo4jFixtureReceipt
	p1ReadJSON(t, path, &receipt)
	if receipt.PreparedAt.Before(a.Starts) || receipt.PreparedAt.After(time.Now()) ||
		len(receipt.Portable) != len(p1FixtureOrder) {
		t.Fatal("require the three Neo4j fixture manifests prepared in the admitted lease")
	}
	exports := make(map[string]portable.Manifest, len(p1FixtureOrder))
	for _, dataset := range p1FixtureOrder {
		path := filepath.Join(p2CSVFixtureDir, "csv-"+dataset, portable.ManifestFilename)
		if p1FileSHA(t, path) != receipt.Portable[dataset] {
			t.Fatalf("portable %s manifest differs from its approved fixture", dataset)
		}
		var export portable.Manifest
		p1ReadJSON(t, path, &export)
		vertices, edges := int64(160_000), int64(400_000)
		if dataset == "base" {
			vertices, edges = 16_000_000, 40_000_000
		}
		if export.Version != 1 || export.DocumentFormat != "" || export.FixtureRoot != p2CSVRoots[dataset].raw ||
			export.Plan.Phase != fixture.PhaseP2 || export.Plan.VertexTotal != vertices || export.Plan.EdgeTotal != edges {
			t.Fatalf("portable %s is not the approved ordinary P2 fixture", dataset)
		}
		exports[dataset] = export
	}
	return exports
}

func verifyP2Neo4jTLS(ctx context.Context, a p2Neo4jAdmission) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	dialer := tls.Dialer{Config: &tls.Config{ServerName: a.SourceIP}}
	conn, err := dialer.DialContext(ctx, "tcp", a.address())
	if err != nil {
		return err
	}
	defer conn.Close()
	state := conn.(*tls.Conn).ConnectionState()
	if len(state.VerifiedChains) == 0 || len(state.PeerCertificates) == 0 ||
		fmt.Sprintf("%x", sha256.Sum256(state.PeerCertificates[0].Raw)) != a.Certificate {
		return errors.New("Neo4j TLS identity differs from the admitted source")
	}
	return nil
}

func verifyP2Neo4jPlans(ctx context.Context, a p2Neo4jAdmission, sources map[string]config.Source,
	exports map[string]portable.Manifest, password string,
) error {
	n := sources["base"].Neo4j
	driver, err := neo4j.NewDriverWithContext(n.URI, neo4j.BasicAuth(n.Username, password, ""))
	if err != nil {
		return err
	}
	defer driver.Close(context.Background())
	session := driver.NewSession(ctx, neo4j.SessionConfig{DatabaseName: n.Database, AccessMode: neo4j.AccessModeRead})
	defer session.Close(context.Background())
	result, err := session.Run(ctx, "CALL dbms.components() YIELD versions RETURN versions[0] AS version", nil)
	if err != nil {
		return err
	}
	record, err := result.Single(ctx)
	if err != nil {
		return err
	}
	if version, _ := record.Get("version"); version != a.version() {
		return errors.New("live Neo4j version differs from the admitted lane")
	}
	if err := requireNeo4jReadOnly(ctx, driver); err != nil {
		return err
	}
	for _, dataset := range p1FixtureOrder {
		source := sources[dataset]
		if _, err := requireNeo4jKeysets(ctx, session, &source, exports[dataset]); err != nil {
			return err
		}
	}
	return nil
}

func TestHorizonDBP2Neo4jSeed(t *testing.T) {
	admission, offline := os.Getenv(p2Neo4jSeedEnv), os.Getenv(p2Neo4jOfflineEnv)
	if admission == "" && offline == "" {
		t.Skip("explicit P2 Neo4j source seeding lease required")
	}
	if admission != "" && offline != "" {
		t.Fatal("require exactly one Neo4j seeding admission")
	}
	sourceVM := offline == ""
	if !sourceVM {
		admission = offline
	}
	a, digest := readP2Neo4jAdmission(t, admission, sourceVM)
	if !sourceVM {
		var err error
		a, err = a.offlineSeedAddress()
		if err != nil {
			t.Fatal(err)
		}
	}
	ctx, stop := context.WithDeadline(t.Context(), a.Deadline.Add(-p2PostgresRetirementMargin-p2PostgresEvidenceMargin))
	defer stop()
	exports, password := readP2Neo4jFixture(t, a), readP2Neo4jPassword(t)
	if err := verifyP2Neo4jTLS(ctx, a); err != nil {
		failP1Neo4j(t, "P2 Neo4j pre-seed TLS source", err)
	}
	directories := make(map[string]string, len(p1FixtureOrder))
	raw := filepath.Join(p2CSVFixtureDir, "raw")
	for _, dataset := range p1FixtureOrder {
		directories[dataset] = filepath.Join(p2CSVFixtureDir, "csv-"+dataset)
	}
	paths := rangedigest.Scenario{Base: filepath.Join(raw, "base", "manifest.json"),
		Append: filepath.Join(raw, "append", "manifest.json"), Upsert: filepath.Join(raw, "upsert", "manifest.json")}
	output := filepath.Join(p2CSVEvidenceDir, "neo4j-seed")
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	if err := seedHorizonNeo4jDatasets(t, ctx, paths, exports, directories, a.Source, a.run(), output, password, fixture.PhaseP2,
		func(job *config.LoadJob, export portable.Manifest, dataset string) error {
			source, err := p2Neo4jConnector(a, export, dataset)
			if err != nil {
				return err
			}
			job.Source = source
			return nil
		}); err != nil {
		failP1Neo4j(t, "P2 Neo4j source seed", err)
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("P2 Neo4j source seed exceeded its cutoff: %v", err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "seed-completed.json"), map[string]string{
		"admissionSha256": digest, "seedSha256": p1FileSHA(t, filepath.Join(output, "neo4j-source-seed.json")),
	})
}

func TestHorizonDBP2Neo4jOfflineSeedScope(t *testing.T) {
	now := time.Date(2026, 12, 2, 0, 0, 0, 0, time.UTC)
	a := p2Neo4jAdmission{Wave: p2Neo4j44CleanWave, Source: "neo4j44", Major: 17,
		SourceIP: p2Neo4j44CleanPG17, Starts: now, Deadline: now.Add(16 * time.Hour)}
	b := a
	b.Major, b.SourceIP = 18, p2Neo4j44CleanPG18
	for _, lane := range []p2Neo4jAdmission{a, b} {
		seed, err := lane.offlineSeedAddress()
		if err != nil || seed.address() != "127.0.0.1:7687" || seed.run() != lane.run() || seed.Source != lane.Source {
			t.Fatalf("seed must use loopback without changing fixture scope: %+v, %v", seed, err)
		}
		if _, _, err := p2Neo4jCleanCases(lane, lane.Wave+"-neo4j44-clean-6h"); err != nil {
			t.Fatal(err)
		}
	}
	for _, invalid := range []p2Neo4jAdmission{
		{Wave: a.Wave, Source: a.Source, Major: 18, SourceIP: a.SourceIP, Starts: now, Deadline: a.Deadline},
		{Wave: b.Wave, Source: b.Source, Major: 17, SourceIP: b.SourceIP, Starts: now, Deadline: b.Deadline},
		{Wave: a.Wave, Source: "neo4j526", Major: a.Major, SourceIP: a.SourceIP, Starts: now, Deadline: a.Deadline},
		{Wave: "20261203-w99", Source: a.Source, Major: a.Major, SourceIP: a.SourceIP, Starts: now, Deadline: a.Deadline},
		{Wave: a.Wave, Source: a.Source, Major: a.Major, SourceIP: a.SourceIP, Starts: now, Deadline: a.Deadline.Add(time.Nanosecond)},
	} {
		if _, err := invalid.offlineSeedAddress(); err == nil {
			t.Errorf("admitted an out-of-scope offline seed: %+v", invalid)
		}
	}
}

func TestHorizonDBP2Neo4jSource(t *testing.T) {
	admission := os.Getenv(p2Neo4jAdmissionEnv)
	if admission == "" {
		t.Skip("explicit P2 Neo4j source lease required")
	}
	a, digest := readP2Neo4jAdmission(t, admission, false)
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_SOURCE_PHASE")
	var before *p2Neo4jSourceEvidence
	switch phase {
	case "before":
	case "after", "recovery-after":
		proof := readP2Neo4jBefore(t, a, digest, os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_BEFORE_SHA256"), time.Now())
		before = &proof
	default:
		t.Fatal("require a before, after, or recovery-after Neo4j source proof")
	}
	ctx, stop := context.WithDeadline(t.Context(), a.Deadline.Add(-p2PostgresRetirementMargin-p2PostgresEvidenceMargin))
	defer stop()
	verifyP2Neo4jSource(t, ctx, a, digest, phase, before)
}

func verifyP2Neo4jSource(t *testing.T, ctx context.Context, a p2Neo4jAdmission, digest, phase string, before *p2Neo4jSourceEvidence) string {
	t.Helper()
	started := time.Now().UTC()
	exports := readP2Neo4jFixture(t, a)
	sources := readP2Neo4jSources(t, a, exports)
	password := readP2Neo4jPassword(t)
	output := filepath.Join(p2CSVEvidenceDir, "neo4j-source-"+phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	requireP2Neo4jFrozen(t, ctx, a, sources, exports, password)
	evidence := p2Neo4jSourceEvidence{Admission: digest, Version: a.version(), Certificate: a.Certificate,
		Started: started, Datasets: make(map[string]rangedigest.Manifest, len(p1FixtureOrder))}
	base := filepath.Join(p2CSVFixtureDir, "raw", "base", "manifest.json")
	for _, dataset := range p1FixtureOrder {
		var expected rangedigest.Manifest
		var err error
		if dataset == "base" {
			expected, err = rangedigest.FixtureManifest(ctx, base, p2Neo4jRangeRows)
		} else {
			delta := filepath.Join(p2CSVFixtureDir, "raw", dataset, "manifest.json")
			expected, err = rangedigest.DeltaFixtureManifest(ctx, base, delta, p2Neo4jRangeRows)
		}
		rows, leaves, root := p2Neo4jStandalone(dataset)
		raw := p2CSVRoots[dataset].raw
		if err != nil || expected.FixtureRoot != raw || expected.RecordCount != rows ||
			len(expected.Leaves) != leaves || expected.RootSHA256 != root {
			t.Fatalf("independent oracle is not the approved P2 Neo4j %s: %v", dataset, err)
		}
		source := sources[dataset]
		actual, err := rangedigest.Neo4jManifest(ctx, *source.Neo4j, password, source.Namespace, raw, p2Neo4jRangeRows)
		if err != nil {
			failP1Neo4j(t, "P2 Neo4j "+dataset+" source parity", err)
		}
		comparison, err := rangedigest.CompareNeo4j(expected, actual)
		writeTinyJSON(t, filepath.Join(output, dataset+"-comparison.json"), comparison)
		if err != nil {
			t.Fatal(err)
		}
		evidence.Datasets[dataset] = actual
	}
	if before != nil && !reflect.DeepEqual(before.Datasets, evidence.Datasets) {
		t.Fatal("Neo4j source counts or ordered property and physical endpoint ranges changed")
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("Neo4j source parity exceeded its verification cutoff: %v", err)
	}
	evidence.Finished = time.Now().UTC()
	if err := evidence.validate(a, digest, evidence.Finished); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(output, "receipt.json")
	p2PostgresSyncJSON(t, path, evidence)
	return path
}

func readP2Neo4jSources(t *testing.T, a p2Neo4jAdmission, exports map[string]portable.Manifest) map[string]config.Source {
	t.Helper()
	sources := make(map[string]config.Source, len(p1FixtureOrder))
	for _, dataset := range p1FixtureOrder {
		source, err := p2Neo4jConnector(a, exports[dataset], dataset)
		if err != nil {
			t.Fatal(err)
		}
		sources[dataset] = source
	}
	return sources
}

func requireP2Neo4jFrozen(t *testing.T, ctx context.Context, a p2Neo4jAdmission, sources map[string]config.Source,
	exports map[string]portable.Manifest, password string,
) {
	t.Helper()
	if err := verifyP2Neo4jTLS(ctx, a); err != nil {
		failP1Neo4j(t, "P2 Neo4j approved TLS source", err)
	}
	if err := verifyP2Neo4jPlans(ctx, a, sources, exports, password); err != nil {
		failP1Neo4j(t, "P2 Neo4j version, read-only and ordered plans", err)
	}
}

func TestHorizonDBP2Neo4jSourceAdmission(t *testing.T) {
	now := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	hash := strings.Repeat("a", 64)
	a := p2Neo4jAdmission{
		Wave: "20261201-w01", Source: "neo4j526", Major: 18, Lease: "00000000-0000-0000-0000-000000000001",
		Starts: now.Add(-time.Hour), Deadline: now.Add(15 * time.Hour), SourceIP: "10.86.2.4",
		Certificate: hash, Guard: hash, Fixture: hash, Executable: hash,
	}
	host := "afhp2-20261201-w01-neo4j526-pg18"
	if err := a.validate(host, now); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name string
		edit func(*p2Neo4jAdmission)
	}{
		{"other source version", func(a *p2Neo4jAdmission) { a.Source = "neo4j44" }},
		{"other target major", func(a *p2Neo4jAdmission) { a.Major = 17 }},
		{"wrong wave", func(a *p2Neo4jAdmission) { a.Wave = "20261201-w02" }},
		{"loopback", func(a *p2Neo4jAdmission) { a.SourceIP = "127.0.0.1" }},
		{"link local", func(a *p2Neo4jAdmission) { a.SourceIP = "169.254.169.254" }},
		{"embedded authority", func(a *p2Neo4jAdmission) { a.SourceIP = "10.86.2.4@other.invalid" }},
		{"unbound binary", func(a *p2Neo4jAdmission) { a.Executable = "" }},
		{"before lease", func(a *p2Neo4jAdmission) { a.Starts = now.Add(time.Second) }},
		{"no evidence time", func(a *p2Neo4jAdmission) { a.Deadline = now.Add(30 * time.Minute) }},
		{"over 24h", func(a *p2Neo4jAdmission) { a.Deadline = a.Starts.Add(24*time.Hour + time.Second) }},
	} {
		t.Run(test.name, func(t *testing.T) {
			invalid := a
			test.edit(&invalid)
			if err := invalid.validate(host, now); err == nil {
				t.Fatal("invalid source admitted")
			}
		})
	}
}

func TestHorizonDBP2Neo4jJobScope(t *testing.T) {
	output := t.TempDir()
	raw := filepath.Join(output, "raw")
	if _, err := fixture.Generate(t.Context(), fixture.GenerateConfig{
		Phase: fixture.PhaseTiny, Output: raw, Seed: 20260829, Shards: 1, Workers: 1,
	}); err != nil {
		t.Fatal(err)
	}
	export, err := portable.Export(t.Context(), filepath.Join(raw, "manifest.json"), filepath.Join(output, "portable"))
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range []p2Neo4jAdmission{
		{Wave: "20261201-w01", Source: "neo4j44", Major: 17, SourceIP: "10.86.2.4"},
		{Wave: "20261201-w02", Source: "neo4j526", Major: 18, SourceIP: "10.86.2.20"},
	} {
		t.Run(a.Source, func(t *testing.T) {
			job := tinyJob(export, "", a.Source, a.Major)
			connector, err := p2Neo4jConnector(a, export, "append")
			if err != nil {
				t.Fatal(err)
			}
			job.Source = connector
			path := filepath.Join(output, a.Source+".json")
			writeTinyJSON(t, path, job)
			loaded, err := config.Load(path)
			if err != nil {
				t.Fatal(err)
			}
			n := loaded.Source.Neo4j
			if n.URI != "bolt+s://"+a.SourceIP+":7687" || n.Password.File != p2Neo4jPassword ||
				n.Discovery != nil || n.FetchRows != 20_000 ||
				len(n.Vertices)+len(n.Edges) != len(export.Tables) {
				t.Fatalf("wrong dedicated Bolt source scope: %+v", n)
			}
			hint := " USING INDEX "
			if a.Source == "neo4j526" {
				hint = " USING INDEX SEEK "
			}
			want := "hs_p2_" + a.Source + "_r" + strings.ReplaceAll(a.Wave, "-", "") + fmt.Sprintf("pg%d_append_", a.Major)
			for _, q := range []string{n.Vertices[0].Query, n.Edges[0].Query} {
				if !strings.Contains(q, want) || !strings.Contains(q, hint) ||
					!strings.Contains(q, "> coalesce($afterKey, -1)") || !strings.HasSuffix(q, "ORDER BY source_key LIMIT $pageRows") {
					t.Errorf("missing lane-scoped indexed keyset: %s", q)
				}
			}
			if !strings.Contains(n.Edges[0].Query, "s.external_id AS start_id,e.external_id AS end_id") {
				t.Fatal("edge query does not read identities from the physical endpoints")
			}
			base, err := p2Neo4jConnector(a, export, "base")
			if err != nil || base.Neo4j.SourceID == n.SourceID {
				t.Fatal("base and append could share a checkpoint identity", err)
			}
			if err := horizonNeo4jQueries(&job, export, a.Source, "r20261201", "append", fixture.PhaseP2); err == nil {
				t.Fatal("legacy loopback path admitted P2")
			}
		})
	}
}

func TestHorizonDBP2Neo4jLocalBolt(t *testing.T) {
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_LOCAL_SMOKE")
	if phase == "" {
		t.Skip("explicit disposable local Neo4j smoke fixture required")
	}
	const uri = "bolt+ssc://127.0.0.1:37690"
	a := p2Neo4jAdmission{Wave: "20261201-w01", Source: os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_LOCAL_SOURCE"), Major: 18}
	var env string
	switch a.Source {
	case "neo4j44":
		env, a.Major = "AGEFREIGHTER_NEO4J44_URI", 17
	case "neo4j526":
		env = "AGEFREIGHTER_NEO4J526_URI"
	default:
		t.Fatal("require a pinned Neo4j source version")
	}
	password := os.Getenv("AGEFREIGHTER_NEO4J_PASSWORD")
	if os.Getenv(env) != uri || password == "" || (phase != "seed" && phase != "verify") {
		t.Fatal("require a disposable TLS Bolt server on the dedicated loopback port")
	}
	ctx, stop := context.WithTimeout(t.Context(), 2*time.Minute)
	defer stop()
	output := t.TempDir()
	raw := filepath.Join(output, "raw")
	if _, err := fixture.Generate(ctx, fixture.GenerateConfig{
		Phase: fixture.PhaseTiny, Output: raw, Seed: 20260829, Shards: 1, Workers: 1,
	}); err != nil {
		t.Fatal(err)
	}
	fixturePath := filepath.Join(raw, "manifest.json")
	dir := filepath.Join(output, "portable")
	export, err := portable.Export(ctx, fixturePath, dir)
	if err != nil {
		t.Fatal(err)
	}
	source, err := p2Neo4jConnector(a, export, "base")
	if err != nil {
		t.Fatal(err)
	}
	source.Neo4j.URI = uri
	if phase == "seed" {
		scope, err := horizonNeo4jScope(a.Source, a.run(), "base", fixture.PhaseP2)
		if err != nil {
			t.Fatal(err)
		}
		seed := export
		seed.Tables = append([]portable.Table(nil), export.Tables...)
		for i := range seed.Tables {
			table := &seed.Tables[i]
			table.Name = scope + "_" + table.Name
			if table.Kind == "edge" {
				table.StartLabel, table.EndLabel = scope+"_"+table.StartLabel, scope+"_"+table.EndLabel
			}
		}
		seedTinyNeo4j(t, ctx, seed, dir, env)
		n := source.Neo4j
		driver, err := neo4j.NewDriverWithContext(n.URI, neo4j.BasicAuth(n.Username, password, ""))
		if err != nil {
			t.Fatal(err)
		}
		defer driver.Close(context.Background())
		session := driver.NewSession(ctx, neo4j.SessionConfig{DatabaseName: n.Database, AccessMode: neo4j.AccessModeWrite})
		defer session.Close(context.Background())
		run := func(query string) {
			result, err := session.Run(ctx, query, nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := result.Consume(ctx); err != nil {
				t.Fatal(err)
			}
		}
		for _, table := range seed.Tables {
			pattern, entity := "(n:`"+table.Name+"`)", "n"
			if table.Kind == "edge" {
				pattern, entity = "()-[r:`"+table.Name+"`]-()", "r"
			}
			run("CREATE INDEX FOR " + pattern + " ON (" + entity + ".source_key)")
		}
		run("CALL db.awaitIndexes(60)")
		return
	}
	sources := map[string]config.Source{"base": source, "append": source, "upsert": source}
	exports := map[string]portable.Manifest{"base": export, "append": export, "upsert": export}
	if err := verifyP2Neo4jPlans(ctx, a, sources, exports, password); err != nil {
		failP1Neo4j(t, "local frozen Neo4j ordered plans", err)
	}
	expected, err := rangedigest.FixtureManifest(ctx, fixturePath, 17)
	if err != nil {
		t.Fatal(err)
	}
	source.Neo4j.FetchRows = 17
	actual, err := rangedigest.Neo4jManifest(ctx, *source.Neo4j, password, source.Namespace, export.FixtureRoot, 17)
	if err != nil {
		t.Fatal(err)
	}
	comparison, err := rangedigest.CompareNeo4j(expected, actual)
	if err != nil || comparison.ActualRows != 560 {
		t.Fatalf("local independent Neo4j oracle did not match: %+v, %v", comparison, err)
	}
	t.Logf("verified local Neo4j %s read-only source: %d rows, %d ranges, root %s",
		a.version(), comparison.ActualRows, comparison.Leaves, comparison.ActualRoot)
}

func TestHorizonDBP2Neo4j44LocalRehearsal(t *testing.T) {
	root := os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_REHEARSAL_ROOT")
	if root == "" {
		t.Skip("explicit local full-size Neo4j rehearsal fixture required")
	}
	const uri = "bolt+s://127.0.0.1:37690"
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_NEO4J_REHEARSAL_PHASE")
	password := os.Getenv("AGEFREIGHTER_NEO4J_PASSWORD")
	info, err := os.Lstat(root)
	if !filepath.IsAbs(root) || err != nil || !info.IsDir() || info.Mode().Perm() != 0700 ||
		os.Getenv("AGEFREIGHTER_NEO4J44_URI") != uri || !regexp.MustCompile(`^[a-f0-9]{64}$`).MatchString(password) ||
		(phase != "seed" && phase != "verify") || os.Getenv("GODEBUG") != "x509usefallbackroots=1" {
		t.Fatal("require a private rehearsal directory and a dedicated hostname-verified TLS loopback source")
	}
	cert, err := os.ReadFile(os.Getenv("SSL_CERT_FILE"))
	pool := x509.NewCertPool()
	if err != nil || !pool.AppendCertsFromPEM(cert) {
		t.Fatal("require the dedicated rehearsal TLS certificate")
	}
	x509.SetFallbackRoots(pool)
	ctx, stop := context.WithTimeout(t.Context(), 3*time.Hour)
	defer stop()
	started := time.Now().UTC()
	a := p2Neo4jAdmission{Wave: "20261202-w01", Source: "neo4j44", Major: 17}
	output := filepath.Join(root, "rehearsal-"+phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	dirs := make(map[string]string, len(p1FixtureOrder))
	raw := make(map[string]string, len(p1FixtureOrder))
	exports := make(map[string]portable.Manifest, len(p1FixtureOrder))
	sources := make(map[string]config.Source, len(p1FixtureOrder))
	for _, dataset := range p1FixtureOrder {
		dirs[dataset] = filepath.Join(root, "csv-"+dataset)
		raw[dataset] = filepath.Join(root, "raw", dataset, "manifest.json")
		var export portable.Manifest
		p1ReadJSON(t, filepath.Join(dirs[dataset], portable.ManifestFilename), &export)
		if export.Version != 1 || export.DocumentFormat != "" || export.Plan.Phase != fixture.PhaseP2 ||
			export.FixtureRoot != p2CSVRoots[dataset].raw {
			t.Fatalf("%s is not the approved ordinary P2 fixture", dataset)
		}
		source, err := p2Neo4jConnector(a, export, dataset)
		if err != nil {
			t.Fatal(err)
		}
		source.Neo4j.URI = uri
		sources[dataset], exports[dataset] = source, export
	}
	result := map[string]any{"kind": "local-source-rehearsal", "phase": phase, "startedAtUtc": started}
	if phase == "seed" {
		scenario := rangedigest.Scenario{Base: raw["base"], Append: raw["append"], Upsert: raw["upsert"]}
		if err := seedHorizonNeo4jDatasets(t, ctx, scenario, exports, dirs, a.Source, a.run(), output, password,
			fixture.PhaseP2, func(job *config.LoadJob, _ portable.Manifest, dataset string) error {
				job.Source = sources[dataset]
				return nil
			}); err != nil {
			failP1Neo4j(t, "local full-size Neo4j seed", err)
		}
		result["seedSha256"] = p1FileSHA(t, filepath.Join(output, "neo4j-source-seed.json"))
	} else {
		if err := verifyP2Neo4jPlans(ctx, a, sources, exports, password); err != nil {
			failP1Neo4j(t, "local full-size Neo4j read-only and ordered plans", err)
		}
		datasets := make(map[string]rangedigest.Comparison, len(p1FixtureOrder))
		for _, dataset := range p1FixtureOrder {
			var expected rangedigest.Manifest
			var err error
			if dataset == "base" {
				expected, err = rangedigest.FixtureManifest(ctx, raw["base"], p2Neo4jRangeRows)
			} else {
				expected, err = rangedigest.DeltaFixtureManifest(ctx, raw["base"], raw[dataset], p2Neo4jRangeRows)
			}
			rows, leaves, root := p2Neo4jStandalone(dataset)
			if err != nil || expected.FixtureRoot != p2CSVRoots[dataset].raw || expected.RecordCount != rows ||
				len(expected.Leaves) != leaves || expected.RootSHA256 != root {
				t.Fatalf("invalid independent %s oracle: %v", dataset, err)
			}
			source := sources[dataset]
			actual, err := rangedigest.Neo4jManifest(ctx, *source.Neo4j, password, source.Namespace, expected.FixtureRoot, p2Neo4jRangeRows)
			if err != nil {
				failP1Neo4j(t, "local full-size Neo4j "+dataset+" parity", err)
			}
			comparison, err := rangedigest.CompareNeo4j(expected, actual)
			if err != nil {
				t.Fatal(err)
			}
			datasets[dataset] = comparison
			t.Logf("verified %s: %d records, %d ranges, root %s", dataset, rows, leaves, root)
		}
		result["datasets"] = datasets
	}
	if err := ctx.Err(); err != nil {
		t.Fatal(err)
	}
	result["finishedAtUtc"] = time.Now().UTC()
	writeTinyJSON(t, filepath.Join(output, "result.json"), result)
}
