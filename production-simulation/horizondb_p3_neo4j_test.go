//go:build linux || darwin

package simulation_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/neo4j/neo4j-go-driver/v6/neo4j"
	"github.com/rioriost/agefreighter/internal/app"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/internal/meta"
	"github.com/rioriost/agefreighter/internal/report"
	sourceneo4j "github.com/rioriost/agefreighter/internal/source/neo4j"
	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p3Neo4jAdmissionEnv      = "AGEFREIGHTER_HORIZON_P3_NEO4J_ADMISSION"
	p3Neo4jSourcePhaseEnv    = "AGEFREIGHTER_HORIZON_P3_NEO4J_SOURCE_PHASE"
	p3Neo4jModeEnv           = "AGEFREIGHTER_HORIZON_P3_NEO4J_MODE"
	p3Neo4jWorkerEnv         = "AGEFREIGHTER_HORIZON_P3_NEO4J_WORKER"
	p3Neo4jWorkerJobIDEnv    = "AGEFREIGHTER_HORIZON_P3_JOB_ID"
	p3Neo4jWorkerResumeEnv   = "AGEFREIGHTER_HORIZON_P3_RESUME"
	p3Neo4jWorkerFaultEnv    = "AGEFREIGHTER_HORIZON_P3_FAULT_KIND"
	p3Neo4jFixtureDir        = "/mnt/agefreighter-p3"
	p3Neo4jEvidenceDir       = "/var/lib/agefreighter-p3"
	p3Neo4jClientPassword    = "/run/agefreighter-p3-neo4j-client/password"
	p3Neo4jCertPath          = p3Neo4jEvidenceDir + "/neo4j-source-tls/tls.crt"
	p3Neo4jVertices          = int64(160_000_000)
	p3Neo4jEdges             = int64(400_000_000)
	p3Neo4jTotalRows         = int64(560_000_000)
	p3Neo4jBatchRows         = 20_000
	p3Neo4jBatchBytes        = 64 << 20
	p3Neo4jFetchRows         = 5_000
	p3Neo4jTotalBatches      = uint64(28_000)
	p3Neo4jMemoryLimitBytes  = int64(4 << 30)
	p3Neo4jMaxRSSKiB         = int64(4 << 20)
	p3Neo4jRangeRows         = 100_000
	p3Neo4jRangeLeaves       = 5_600
	p3Neo4jRawRootSHA256     = "317768fa308d98046c6b20b3cb6adfab33a10673c648d533332b6f5d772a582d"
	p3Neo4jCanonicalSHA256   = "0302c456d17c6e9ee64552d68e2bf6a775e63cd3b09120f5bc342d329bddd1ba"
	p3Neo4jStorageLimitBytes = int64(1024 << 30)
)

type p3Neo4jAdmission struct {
	Wave                  string    `json:"wave"`
	Source                string    `json:"source"`
	Major                 int       `json:"postgresqlMajor"`
	SubscriptionID        string    `json:"subscriptionId"`
	LeaseID               string    `json:"leaseId"`
	Deadline              time.Time `json:"deadlineUtc"`
	WriterReadyAt         time.Time `json:"writerReadyAtUtc"`
	WriterHost            string    `json:"writerHost"`
	IdentityClientID      string    `json:"identityClientId"`
	SourcePrivateIP       string    `json:"sourcePrivateIp"`
	SourceCertSHA256      string    `json:"sourceCertSha256"`
	DiscoverySnapshotPath string    `json:"discoverySnapshotPath"`
	DiscoverySnapshotSHA  string    `json:"discoverySnapshotSha256"`
	RawManifestPath       string    `json:"rawManifestPath"`
	OracleManifestPath    string    `json:"oracleManifestPath"`
}

func (a p3Neo4jAdmission) worker() string {
	return fmt.Sprintf("afhp2-%s-%s-pg%d", a.Wave, a.Source, a.Major)
}

func (a p3Neo4jAdmission) database(recovery bool) string {
	base := fmt.Sprintf("hs_p3_%s_%s_pg%d", strings.ReplaceAll(a.Wave, "-", "_"), a.Source, a.Major)
	if recovery {
		return base + "_recovery"
	}
	return base
}

func (a p3Neo4jAdmission) neo4jVersion() string {
	if a.Source == "neo4j44" {
		return "4.4.48"
	}
	return "5.26.30"
}

func (a p3Neo4jAdmission) neo4jIndexType() string {
	if a.Source == "neo4j44" {
		return "BTREE"
	}
	return "RANGE"
}

func (a p3Neo4jAdmission) sourceID() string {
	if a.Source == "neo4j44" {
		return "production-simulation-neo4j-4.4.48"
	}
	return "production-simulation-neo4j-5.26.30"
}

func (a p3Neo4jAdmission) boltURI() string {
	return fmt.Sprintf("bolt+s://%s:7687", a.SourcePrivateIP)
}

func (a p3Neo4jAdmission) boltAddress() string {
	return fmt.Sprintf("%s:7687", a.SourcePrivateIP)
}

func (a p3Neo4jAdmission) validate() error {
	if a.Wave == "" || (a.Source != "neo4j44" && a.Source != "neo4j526") || (a.Major != 17 && a.Major != 18) {
		return errors.New("P3 Neo4j admission requires neo4j44/neo4j526 and PostgreSQL 17/18")
	}
	if !p1UUIDPattern.MatchString(a.SubscriptionID) || !p1UUIDPattern.MatchString(a.LeaseID) ||
		!p1UUIDPattern.MatchString(a.IdentityClientID) || !p1SHA.MatchString(a.SourceCertSHA256) ||
		!p1SHA.MatchString(a.DiscoverySnapshotSHA) || a.SourcePrivateIP == "" {
		return errors.New("P3 Neo4j admission identifiers or certificate/snapshot pins are invalid")
	}
	return nil
}

func p3Neo4jBuildJob(a p3Neo4jAdmission, modeName string, recovery bool, dsnFile string) config.LoadJob {
	job := tinyJob(portable.Manifest{}, "", "", a.Major)
	job.Metadata.Name = fmt.Sprintf("%s-p3-%s", a.worker(), modeName)
	job.Source = config.Source{
		Type:      config.SourceNeo4j,
		Namespace: job.Source.Namespace,
		Neo4j: &config.Neo4jSource{
			SourceID:         a.sourceID(),
			URI:              a.boltURI(),
			Database:         "neo4j",
			Username:         "neo4j",
			Password:         &config.SecretRef{File: p3Neo4jClientPassword},
			FetchRows:        p3Neo4jFetchRows,
			MultiLabelPolicy: config.Neo4jMultiLabelConfigured,
			Discovery: &config.Neo4jDiscovery{
				Enabled:           true,
				VertexKeyProperty: "source_key",
				VertexIDProperty:  "external_id",
				VertexIdentity:    config.Neo4jVertexIdentityInternalID,
				EdgeKeyProperty:   "source_key",
				EdgeIDProperty:    "relationship_id",
				MaxLabels:         64,
				MaxProperties:     64,
			},
		},
	}
	job.Target.Type = config.TargetApacheAGE
	job.Target.Connection = config.SecretRef{File: dsnFile}
	job.Target.Graph = a.database(recovery)
	job.Target.Mode = config.LoadCreate
	job.Errors.MissingEndpoint = config.MissingEndpointError
	job.Runtime.MemoryLimit = config.ByteSize(p3Neo4jMemoryLimitBytes)
	job.Runtime.BatchRows = p3Neo4jBatchRows
	job.Runtime.BatchBytes = config.ByteSize(p3Neo4jBatchBytes)
	job.Runtime.MaxTargetConnections = 4
	job.Runtime.OperationTimeout = config.Duration(30 * time.Minute)
	return job
}

type p3Neo4jFaultWindow struct {
	Kind    string
	MinRows int64
	MaxRows int64
}

func p3Neo4jRecoveryPlan(source string) ([]p3Neo4jFaultWindow, error) {
	switch source {
	case "neo4j44":
		return []p3Neo4jFaultWindow{
			{Kind: "process", MinRows: p3Neo4jTotalRows * 25 / 100, MaxRows: p3Neo4jTotalRows * 28 / 100},
			{Kind: "source", MinRows: p3Neo4jTotalRows * 40 / 100, MaxRows: p3Neo4jTotalRows * 44 / 100},
		}, nil
	case "neo4j526":
		return []p3Neo4jFaultWindow{
			{Kind: "target", MinRows: p3Neo4jTotalRows * p2TargetFaultFloor / 100, MaxRows: p3Neo4jTotalRows * p2TargetFaultCeiling / 100},
			{Kind: "loader-reboot", MinRows: p3Neo4jTotalRows * 75 / 100, MaxRows: p3Neo4jTotalRows * 80 / 100},
		}, nil
	default:
		return nil, fmt.Errorf("unsupported P3 Neo4j source %q", source)
	}
}

func TestHorizonDBP3Neo4jConfigAndRoutes(t *testing.T) {
	plan, err := fixture.BuildPlan(fixture.PhaseP3)
	if err != nil {
		t.Fatal(err)
	}
	if plan.VertexTotal != p3Neo4jVertices || plan.EdgeTotal != p3Neo4jEdges ||
		plan.VertexTotal+plan.EdgeTotal != p3Neo4jTotalRows {
		t.Fatalf("unexpected P3 fixture totals: vertices=%d edges=%d", plan.VertexTotal, plan.EdgeTotal)
	}

	routes := []struct {
		source       string
		snapshotFile string
		version      string
		indexType    string
	}{
		{"neo4j44", "configs/neo4j-4.4.48-discovery-snapshot.json", "4.4.48", "BTREE"},
		{"neo4j526", "configs/neo4j-5.26.30-discovery-snapshot.json", "5.26.30", "RANGE"},
	}

	uuid := "a9cec059-2953-4f4b-9aa4-222833e1834d"
	hash := strings.Repeat("a", 64)
	for _, route := range routes {
		for _, major := range []int{17, 18} {
			snapshot, err := sourceneo4j.LoadDiscoverySnapshot(route.snapshotFile)
			if err != nil {
				t.Fatalf("load snapshot %s: %v", route.snapshotFile, err)
			}
			a := p3Neo4jAdmission{
				Wave:                  "20261207-w20",
				Source:                route.source,
				Major:                 major,
				SubscriptionID:        uuid,
				LeaseID:               uuid,
				Deadline:              time.Now().UTC().Add(20 * time.Hour),
				WriterReadyAt:         time.Now().UTC().Add(-5 * time.Minute),
				WriterHost:            fmt.Sprintf("afhp2-20261207-w20-%s-pg%d.rw.sim.japaneast.horizondb.azure.com", route.source, major),
				IdentityClientID:      uuid,
				SourcePrivateIP:       "10.86.2.36",
				SourceCertSHA256:      hash,
				DiscoverySnapshotPath: route.snapshotFile,
				DiscoverySnapshotSHA:  hash,
			}
			if err := a.validate(); err != nil {
				t.Fatalf("validate admission %s-pg%d: %v", route.source, major, err)
			}
			if a.neo4jVersion() != route.version || a.neo4jIndexType() != route.indexType {
				t.Fatalf("unexpected version/index metadata for %s", route.source)
			}
			job := p3Neo4jBuildJob(a, "clean", false, "/dev/shm/target.dsn")
			resolvedSource, err := sourceneo4j.ResolveMappingsSnapshot(*job.Source.Neo4j, snapshot)
			if err != nil {
				t.Fatalf("resolve snapshot %s: %v", route.snapshotFile, err)
			}
			job.Source.Neo4j = &resolvedSource
			if err := job.Validate(); err != nil {
				t.Fatalf("validate resolved job %s-pg%d: %v", route.source, major, err)
			}
			if resolvedSource.ResolvedVertexIdentity != config.Neo4jVertexIdentityInternalID ||
				len(resolvedSource.Vertices) != 9 || len(resolvedSource.Edges) != 9 {
				t.Fatalf("unexpected resolved mappings for %s: identity=%q vertices=%d edges=%d",
					route.source, resolvedSource.ResolvedVertexIdentity, len(resolvedSource.Vertices), len(resolvedSource.Edges))
			}
			faults, err := p3Neo4jRecoveryPlan(route.source)
			if err != nil || len(faults) != 2 || faults[0].MinRows >= faults[0].MaxRows ||
				faults[1].MinRows <= faults[0].MaxRows || faults[1].MaxRows > p3Neo4jTotalRows {
				t.Fatalf("invalid recovery fault plan for %s: %+v (%v)", route.source, faults, err)
			}
		}
	}
}

type p3Neo4jSourceDatasetEvidence struct {
	VertexCounts  map[string]int64 `json:"vertexCounts"`
	EdgeCounts    map[string]int64 `json:"edgeCounts"`
	VertexTotal   int64            `json:"vertexTotal"`
	EdgeTotal     int64            `json:"edgeTotal"`
	TotalRows     int64            `json:"totalRows"`
	SourceProfile report.Document  `json:"sourceProfile"`
}

type p3Neo4jSourceReceipt struct {
	Wave             string                       `json:"wave"`
	Source           string                       `json:"source"`
	Major            int                          `json:"postgresqlMajor"`
	Phase            string                       `json:"phase"`
	VerifiedAtUTC    time.Time                    `json:"verifiedAtUtc"`
	Neo4jVersion     string                       `json:"neo4jVersion"`
	Neo4jEdition     string                       `json:"neo4jEdition"`
	IndexType        string                       `json:"indexType"`
	IndexCount       int                          `json:"indexCount"`
	SourcePrivateIP  string                       `json:"sourcePrivateIp"`
	SourceCertSHA256 string                       `json:"sourceCertSha256"`
	SnapshotSHA256   string                       `json:"discoverySnapshotSha256"`
	Dataset          p3Neo4jSourceDatasetEvidence `json:"dataset"`
}

func readP3Neo4jAdmission(t *testing.T) p3Neo4jAdmission {
	t.Helper()
	path := os.Getenv(p3Neo4jAdmissionEnv)
	if path == "" {
		t.Fatal("missing AGEFREIGHTER_HORIZON_P3_NEO4J_ADMISSION")
	}
	var a p3Neo4jAdmission
	p1ReadJSON(t, path, &a)
	if err := a.validate(); err != nil {
		t.Fatal(err)
	}
	if p1FileSHA(t, a.DiscoverySnapshotPath) != a.DiscoverySnapshotSHA {
		t.Fatal("discovery snapshot SHA-256 differs from admission")
	}
	return a
}

func connectP3Neo4jTLS(t *testing.T, ctx context.Context, a p3Neo4jAdmission, certPath string, password string) (neo4j.DriverWithContext, error) {
	t.Helper()
	certPEM, err := os.ReadFile(certPath)
	if err != nil {
		return nil, err
	}
	block, _ := pem.Decode(certPEM)
	if block == nil || block.Type != "CERTIFICATE" {
		return nil, errors.New("Neo4j source TLS certificate is not valid PEM")
	}
	pemSHA := fmt.Sprintf("%x", sha256.Sum256(certPEM))
	derSHA := fmt.Sprintf("%x", sha256.Sum256(block.Bytes))
	if a.SourceCertSHA256 != pemSHA && a.SourceCertSHA256 != derSHA {
		return nil, errors.New("Neo4j source TLS certificate SHA-256 differs from admission")
	}
	tlsCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	dialer := tls.Dialer{Config: &tls.Config{ServerName: a.SourcePrivateIP}}
	conn, err := dialer.DialContext(tlsCtx, "tcp", a.boltAddress())
	if err != nil {
		return nil, err
	}
	state := conn.(*tls.Conn).ConnectionState()
	_ = conn.Close()
	if len(state.VerifiedChains) == 0 || len(state.PeerCertificates) == 0 ||
		!bytes.Equal(state.PeerCertificates[0].Raw, block.Bytes) {
		return nil, errors.New("live Neo4j TLS peer certificate differs from admission")
	}
	driver, err := neo4j.NewDriverWithContext(
		a.boltURI(),
		neo4j.BasicAuth("neo4j", password, ""),
	)
	if err != nil {
		return nil, err
	}
	if err := driver.VerifyConnectivity(ctx); err != nil {
		_ = driver.Close(ctx)
		return nil, err
	}
	return driver, nil
}

func verifyP3Neo4jSource(t *testing.T, ctx context.Context, a p3Neo4jAdmission, phase string) p3Neo4jSourceReceipt {
	t.Helper()
	if phase != "before" && phase != "clean-after" && phase != "recovery-after" {
		t.Fatalf("unsupported P3 Neo4j source phase %q", phase)
	}
	rawPassword, err := os.ReadFile(p3Neo4jClientPassword)
	if err != nil {
		t.Fatalf("read P3 Neo4j client password: %v", err)
	}
	password := strings.TrimSpace(string(rawPassword))
	if password == "" {
		t.Fatal("empty P3 Neo4j client password")
	}

	t.Setenv("SSL_CERT_FILE", p3Neo4jCertPath)
	t.Setenv("AGEFREIGHTER_NEO4J_DISCOVERY_SNAPSHOT", a.DiscoverySnapshotPath)

	driver, err := connectP3Neo4jTLS(t, ctx, a, p3Neo4jCertPath, password)
	if err != nil {
		t.Fatalf("connect P3 Neo4j TLS: %v", err)
	}
	defer func() { _ = driver.Close(context.Background()) }()

	session := driver.NewSession(ctx, neo4j.SessionConfig{
		DatabaseName: "neo4j",
		AccessMode:   neo4j.AccessModeRead,
	})
	defer func() { _ = session.Close(context.Background()) }()

	versionRes, err := session.Run(ctx, `CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS version, edition`, nil)
	if err != nil {
		t.Fatalf("query Neo4j components: %v", err)
	}
	rec, err := versionRes.Single(ctx)
	if err != nil {
		t.Fatalf("read Neo4j component row: %v", err)
	}
	version, _ := rec.Get("version")
	edition, _ := rec.Get("edition")
	if fmt.Sprint(version) != a.neo4jVersion() || !strings.EqualFold(fmt.Sprint(edition), "community") {
		t.Fatalf("unexpected Neo4j component: version=%v edition=%v (want %s community)", version, edition, a.neo4jVersion())
	}

	writeSession := driver.NewSession(ctx, neo4j.SessionConfig{
		DatabaseName: "neo4j",
		AccessMode:   neo4j.AccessModeWrite,
	})
	_, writeErr := writeSession.Run(ctx, `CREATE (:_AgefreighterReadOnlyProbe {id: 1})`, nil)
	_ = writeSession.Close(context.Background())
	if writeErr == nil || !strings.Contains(strings.ToLower(writeErr.Error()), "read") {
		t.Fatalf("Neo4j source accepted write or returned unexpected error: %v", writeErr)
	}

	plan, err := fixture.BuildPlan(fixture.PhaseP3)
	if err != nil {
		t.Fatal(err)
	}

	expectedIndexes := make(map[string]string, 18)
	for _, v := range plan.VertexSpecs {
		expectedIndexes["NODE:"+v.Label] = a.neo4jIndexType()
	}
	for _, e := range plan.EdgeSpecs {
		expectedIndexes["RELATIONSHIP:"+e.Type] = a.neo4jIndexType()
	}

	idxRes, err := session.Run(ctx, `SHOW INDEXES YIELD state, type, entityType, labelsOrTypes, properties RETURN state, type, entityType, labelsOrTypes, properties`, nil)
	if err != nil {
		t.Fatalf("SHOW INDEXES failed: %v", err)
	}
	seenIndexes := 0
	for idxRes.Next(ctx) {
		row := idxRes.Record()
		stateVal, _ := row.Get("state")
		typeVal, _ := row.Get("type")
		entityVal, _ := row.Get("entityType")
		labelsVal, _ := row.Get("labelsOrTypes")
		propsVal, _ := row.Get("properties")
		labelsSlice, ok1 := labelsVal.([]any)
		propsSlice, ok2 := propsVal.([]any)
		if !ok1 || !ok2 || len(labelsSlice) != 1 || len(propsSlice) != 1 || fmt.Sprint(propsSlice[0]) != "source_key" {
			continue
		}
		key := fmt.Sprintf("%s:%s", fmt.Sprint(entityVal), fmt.Sprint(labelsSlice[0]))
		wantType, wanted := expectedIndexes[key]
		if !wanted {
			continue
		}
		if fmt.Sprint(stateVal) != "ONLINE" || fmt.Sprint(typeVal) != wantType {
			t.Fatalf("index %s has state=%v type=%v, want ONLINE/%s", key, stateVal, typeVal, wantType)
		}
		seenIndexes++
	}
	if err := idxRes.Err(); err != nil {
		t.Fatal(err)
	}
	if seenIndexes != 18 {
		t.Fatalf("found %d online source_key indexes, want 18", seenIndexes)
	}

	snapshot, err := sourceneo4j.LoadDiscoverySnapshot(a.DiscoverySnapshotPath)
	if err != nil {
		t.Fatal(err)
	}
	dummyJob := p3Neo4jBuildJob(a, "source-"+phase, false, "/dev/null")
	resolvedSource, err := sourceneo4j.ResolveMappingsSnapshot(*dummyJob.Source.Neo4j, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range resolvedSource.Vertices {
		if err := verifyP3Neo4jExplainPlan(ctx, session, v.Query); err != nil {
			t.Fatalf("vertex %s EXPLAIN failed: %v", v.Label, err)
		}
	}
	for _, e := range resolvedSource.Edges {
		if err := verifyP3Neo4jExplainPlan(ctx, session, e.Query); err != nil {
			t.Fatalf("edge %s EXPLAIN failed: %v", e.Label, err)
		}
	}

	vertexCounts := make(map[string]int64, len(plan.VertexSpecs))
	var vertexTotal int64
	for _, v := range plan.VertexSpecs {
		cnt, err := queryP3Neo4jInt64(ctx, session, fmt.Sprintf("MATCH (n:`%s`) RETURN count(n)", v.Label))
		if err != nil {
			t.Fatalf("count vertex %s: %v", v.Label, err)
		}
		if cnt != v.Count {
			t.Fatalf("vertex %s count = %d, want %d", v.Label, cnt, v.Count)
		}
		wantMin := v.FirstKey
		wantMax := v.FirstKey + v.Count - 1
		minKey, maxKey, err := queryP3Neo4jKeyBounds(ctx, session, true, v.Label)
		if err != nil || minKey != wantMin || maxKey != wantMax {
			t.Fatalf("vertex %s key bounds = [%d, %d] (err=%v), want [%d, %d]", v.Label, minKey, maxKey, err, wantMin, wantMax)
		}
		vertexCounts[v.Label] = cnt
		vertexTotal += cnt
	}

	edgeCounts := make(map[string]int64, len(plan.EdgeSpecs))
	var edgeTotal int64
	for _, e := range plan.EdgeSpecs {
		cnt, err := queryP3Neo4jInt64(ctx, session, fmt.Sprintf("MATCH ()-[r:`%s`]->() RETURN count(r)", e.Type))
		if err != nil {
			t.Fatalf("count edge %s: %v", e.Type, err)
		}
		if cnt != e.Count {
			t.Fatalf("edge %s count = %d, want %d", e.Type, cnt, e.Count)
		}
		wantMin := e.FirstKey
		wantMax := e.FirstKey + e.Count - 1
		minKey, maxKey, err := queryP3Neo4jKeyBounds(ctx, session, false, e.Type)
		if err != nil || minKey != wantMin || maxKey != wantMax {
			t.Fatalf("edge %s key bounds = [%d, %d] (err=%v), want [%d, %d]", e.Type, minKey, maxKey, err, wantMin, wantMax)
		}
		edgeCounts[e.Type] = cnt
		edgeTotal += cnt
	}

	if vertexTotal != p3Neo4jVertices || edgeTotal != p3Neo4jEdges {
		t.Fatalf("unexpected totals: vertices=%d edges=%d", vertexTotal, edgeTotal)
	}

	outDir := filepath.Join(p3Neo4jEvidenceDir, "neo4j-source-"+phase)
	if err := os.MkdirAll(outDir, 0700); err != nil {
		t.Fatal(err)
	}
	profileJobPath := filepath.Join(outDir, "source-profile-job.json")
	writeTinyJSON(t, profileJobPath, dummyJob)
	profile, err := app.SourceProfile(ctx, profileJobPath, app.ProfileOptions{
		Mode:       app.ProfileSample,
		SampleSize: app.MaxProfileSampleSize,
	})
	if err != nil {
		t.Fatalf("app.SourceProfile(ProfileSample) failed: %v", err)
	}
	if profile.Outcome == report.OutcomeFail || len(profile.Errors) != 0 {
		t.Fatalf("unexpected source profile: %+v", profile)
	}

	receipt := p3Neo4jSourceReceipt{
		Wave:             a.Wave,
		Source:           a.Source,
		Major:            a.Major,
		Phase:            phase,
		VerifiedAtUTC:    time.Now().UTC(),
		Neo4jVersion:     fmt.Sprint(version),
		Neo4jEdition:     fmt.Sprint(edition),
		IndexType:        a.neo4jIndexType(),
		IndexCount:       seenIndexes,
		SourcePrivateIP:  a.SourcePrivateIP,
		SourceCertSHA256: a.SourceCertSHA256,
		SnapshotSHA256:   a.DiscoverySnapshotSHA,
		Dataset: p3Neo4jSourceDatasetEvidence{
			VertexCounts:  vertexCounts,
			EdgeCounts:    edgeCounts,
			VertexTotal:   vertexTotal,
			EdgeTotal:     edgeTotal,
			TotalRows:     vertexTotal + edgeTotal,
			SourceProfile: profile,
		},
	}

	if phase != "before" {
		var before p3Neo4jSourceReceipt
		p1ReadJSON(t, filepath.Join(p3Neo4jEvidenceDir, "neo4j-source-before", "receipt.json"), &before)
		if before.Neo4jVersion != receipt.Neo4jVersion ||
			before.SourceCertSHA256 != receipt.SourceCertSHA256 ||
			before.SnapshotSHA256 != receipt.SnapshotSHA256 ||
			before.Dataset.VertexTotal != receipt.Dataset.VertexTotal ||
			before.Dataset.EdgeTotal != receipt.Dataset.EdgeTotal {
			t.Fatal("Neo4j source state drifted after migration")
		}
	}

	p2PostgresSyncJSON(t, filepath.Join(outDir, "receipt.json"), receipt)
	return receipt
}

func verifyP3Neo4jExplainPlan(ctx context.Context, session neo4j.SessionWithContext, cypher string) error {
	res, err := session.Run(ctx, "EXPLAIN "+cypher, map[string]any{
		"afterKey": int64(0),
		"pageRows": int64(p3Neo4jFetchRows),
	})
	if err != nil {
		return err
	}
	summary, err := res.Consume(ctx)
	if err != nil {
		return err
	}
	if summary.Plan() == nil {
		return errors.New("missing EXPLAIN plan")
	}
	var operators []string
	var collect func(p neo4j.Plan)
	collect = func(p neo4j.Plan) {
		operators = append(operators, p.Operator())
		for _, child := range p.Children() {
			collect(child)
		}
	}
	collect(summary.Plan())
	joined := strings.Join(operators, ",")
	if strings.Contains(joined, "Sort") {
		return fmt.Errorf("EXPLAIN plan contains Sort operator: %s", joined)
	}
	if !strings.Contains(joined, "IndexSeekByRange") && !strings.Contains(joined, "IndexSeek") {
		return fmt.Errorf("EXPLAIN plan lacks IndexSeek operator: %s", joined)
	}
	return nil
}

func queryP3Neo4jInt64(ctx context.Context, session neo4j.SessionWithContext, cypher string) (int64, error) {
	res, err := session.Run(ctx, cypher, nil)
	if err != nil {
		return 0, err
	}
	rec, err := res.Single(ctx)
	if err != nil {
		return 0, err
	}
	val, ok := rec.Values[0].(int64)
	if !ok {
		return 0, fmt.Errorf("unexpected count type %T", rec.Values[0])
	}
	return val, nil
}

func queryP3Neo4jKeyBounds(ctx context.Context, session neo4j.SessionWithContext, vertex bool, label string) (int64, int64, error) {
	var minQuery, maxQuery string
	if vertex {
		minQuery = fmt.Sprintf("MATCH (n:`%s`) WHERE n.source_key > 0 RETURN n.source_key ORDER BY n.source_key ASC LIMIT 1", label)
		maxQuery = fmt.Sprintf("MATCH (n:`%s`) WHERE n.source_key > 0 RETURN n.source_key ORDER BY n.source_key DESC LIMIT 1", label)
	} else {
		minQuery = fmt.Sprintf("MATCH ()-[r:`%s`]->() WHERE r.source_key > 0 RETURN r.source_key ORDER BY r.source_key ASC LIMIT 1", label)
		maxQuery = fmt.Sprintf("MATCH ()-[r:`%s`]->() WHERE r.source_key > 0 RETURN r.source_key ORDER BY r.source_key DESC LIMIT 1", label)
	}
	minVal, err := queryP3Neo4jInt64(ctx, session, minQuery)
	if err != nil {
		return 0, 0, err
	}
	maxVal, err := queryP3Neo4jInt64(ctx, session, maxQuery)
	if err != nil {
		return 0, 0, err
	}
	return minVal, maxVal, nil
}

func TestHorizonDBP3Neo4jSource(t *testing.T) {
	phase := os.Getenv(p3Neo4jSourcePhaseEnv)
	if phase == "" || os.Getenv(p3Neo4jAdmissionEnv) == "" {
		t.Skip("explicit P3 Neo4j source verification admission required")
	}
	a := readP3Neo4jAdmission(t)
	ctx, cancel := context.WithDeadline(t.Context(), a.Deadline.Add(-15*time.Minute))
	defer cancel()
	verifyP3Neo4jSource(t, ctx, a, phase)
}

func ensureP3FreshDatabase(t *testing.T, ctx context.Context, a p3Neo4jAdmission, dbName string, outDir string) string {
	t.Helper()
	_ = os.RemoveAll(outDir)
	if err := os.MkdirAll(outDir, 0700); err != nil {
		t.Fatal(err)
	}
	secretDir := p1SecretDir(t)
	adminDSN := filepath.Join(secretDir, "postgres.dsn")
	legacy := p1Admission{
		Host:                   a.WriterHost,
		Deadline:               a.Deadline,
		IdentityClientID:       a.IdentityClientID,
		WriterReadyAt:          a.WriterReadyAt,
		FixtureDir:             p3Neo4jFixtureDir,
		Output:                 outDir,
		TokenValidThroughLease: false,
	}
	func() {
		defer startHorizonCredentials(t, ctx, func() {}, legacy, "postgres", a.worker(), adminDSN)()
		maintenance := connectP1(t, ctx, adminDSN, a.WriterHost)
		defer maintenance.Close(context.Background())
		probeCtx, stop := context.WithTimeout(ctx, 2*time.Minute)
		defer stop()
		if !p2WriterContract(t, probeCtx, maintenance, a.Major, a.worker(), "postgres") {
			t.Fatal("maintenance session differs from admitted writer, PostgreSQL major, identity or preload")
		}
		var existing string
		rows, err := maintenance.Query(probeCtx, `SELECT datname FROM pg_database WHERE datname LIKE 'hs_p3_%'`)
		if err != nil {
			p1DatabaseFailure(t, "list existing P3 databases", err)
		}
		var dropList []string
		for rows.Next() {
			if err := rows.Scan(&existing); err != nil {
				rows.Close()
				t.Fatal(err)
			}
			dropList = append(dropList, existing)
		}
		rows.Close()
		for _, oldDB := range dropList {
			dropCtx, cancelDrop := context.WithTimeout(ctx, 5*time.Minute)
			_, err := maintenance.Exec(dropCtx, "DROP DATABASE IF EXISTS "+pgx.Identifier{oldDB}.Sanitize()+" WITH (FORCE)")
			cancelDrop()
			if err != nil {
				p1DatabaseFailure(t, "drop previous P3 database "+oldDB, err)
			}
		}
		createCtx, cancelCreate := context.WithTimeout(ctx, 2*time.Minute)
		_, err = maintenance.Exec(createCtx, "CREATE DATABASE "+pgx.Identifier{dbName}.Sanitize()+" TEMPLATE template0")
		cancelCreate()
		if err != nil {
			p1DatabaseFailure(t, "create fresh P3 database "+dbName, err)
		}
	}()
	_ = os.Rename(
		filepath.Join(outDir, "credential-validity.json"),
		filepath.Join(outDir, "maintenance-credential-validity.json"),
	)
	targetDSN := filepath.Join(secretDir, "target.dsn")
	return targetDSN
}

type p3SegmentControl struct {
	faultKind     string // "", "process", "source", "target", "loader-reboot"
	faultMinRows  int64
	faultMaxRows  int64
	proxy         *p2CSVProxy
	sourceRestart func(ctx context.Context, workerPID int, committed int64) (time.Time, time.Time, error)
}

type p3SegmentResult struct {
	JobID             string    `json:"jobId"`
	Segment           string    `json:"segment"`
	FaultKind         string    `json:"faultKind,omitempty"`
	StartedAtUTC      time.Time `json:"startedAtUtc"`
	FinishedAtUTC     time.Time `json:"finishedAtUtc"`
	WallMillis        int64     `json:"wallMillis"`
	WaitMaxRSSKiB     int64     `json:"waitMaxRssKiB"`
	SampledPeakRSSKiB int64     `json:"sampledPeakRssKiB"`
	BeforeRows        int64     `json:"beforeCommittedRows"`
	AfterRows         int64     `json:"afterCommittedRows"`
	AfterNextBatch    uint64    `json:"afterNextBatchId"`
	AfterCheckpoint   string    `json:"afterCheckpoint"`
	Generation        int64     `json:"generation"`
	FaultReceipt      any       `json:"faultReceipt,omitempty"`
}

func runP3WorkerSegment(
	t *testing.T,
	ctx context.Context,
	conn *pgx.Conn,
	a p3Neo4jAdmission,
	outDir string,
	segmentName string,
	jobPath string,
	jobID string,
	resume bool,
	ctrl p3SegmentControl,
) p3SegmentResult {
	t.Helper()
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	args := []string{"-test.v", "-test.run=^TestHorizonDBP3Neo4jMigrationWorker$"}
	child := exec.CommandContext(ctx, executable, args...)
	if ctrl.proxy != nil {
		child = ctrl.proxy.command(ctx, append([]string{executable}, args...))
	}
	child.Env = append(os.Environ(),
		p3Neo4jAdmissionEnv+"="+os.Getenv(p3Neo4jAdmissionEnv),
		p3Neo4jWorkerEnv+"="+jobPath,
		p3Neo4jWorkerJobIDEnv+"="+jobID,
		fmt.Sprintf("%s=%t", p3Neo4jWorkerResumeEnv, resume),
		p3Neo4jWorkerFaultEnv+"="+ctrl.faultKind,
		"SSL_CERT_FILE="+p3Neo4jCertPath,
		"AGEFREIGHTER_NEO4J_DISCOVERY_SNAPSHOT="+a.DiscoverySnapshotPath,
	)
	if ctrl.proxy != nil {
		child.Env = append(child.Env, "GODEBUG=netdns=go")
	}

	logFile, err := os.OpenFile(filepath.Join(outDir, segmentName+"-worker.log"), os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer logFile.Close()
	child.Stdout, child.Stderr = logFile, logFile

	progressFlags := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	if resume && segmentName == "segment1-target" {
		progressFlags = os.O_CREATE | os.O_WRONLY | os.O_APPEND
	}
	progressFile, err := os.OpenFile(filepath.Join(outDir, segmentName+"-progress.jsonl"), progressFlags, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer progressFile.Close()
	progressEnc := json.NewEncoder(progressFile)

	var before meta.Job
	if resume {
		before, err = app.Status(ctx, jobPath, jobID)
		if err != nil {
			p1DatabaseFailure(t, "read pre-resume checkpoint", err)
		}
	}
	reportedBeforeRows := before.CommittedRows
	if segmentName == "segment1-target" {
		reportedBeforeRows = 0
	}

	startedAt := time.Now().UTC()
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	waitCh := make(chan error, 1)
	go func() { waitCh <- child.Wait() }()

	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()

	lastProgress := time.Now()
	lastSample := time.Now()
	sampledAt := time.Now()
	sampledRows := before.CommittedRows
	sampledBytes := before.CommittedBytes
	previous := before
	tableExists := resume

	var peakRSS int64
	var interrupted bool
	var injectedAt time.Time
	var restoredAt time.Time
	var faultBefore meta.Job
	var closedSockets int
	var rebootArmed bool
	var workerPaused bool

	for {
		select {
		case waitErr := <-waitCh:
			finishedAt := time.Now().UTC()
			usage, ok := child.ProcessState.SysUsage().(*syscall.Rusage)
			if !ok || usage == nil {
				t.Fatal("missing worker rusage")
			}
			if usage.Maxrss > p3Neo4jMaxRSSKiB || peakRSS > p3Neo4jMaxRSSKiB {
				t.Fatalf("P3 worker exceeded 4 GiB peak RSS: waitMaxRss=%d KiB sampledPeak=%d KiB", usage.Maxrss, peakRSS)
			}
			stored, statusErr := app.Status(ctx, jobPath, jobID)
			if statusErr != nil {
				p1DatabaseFailure(t, "read post-segment status", statusErr)
			}

			var faultReceipt map[string]any
			if ctrl.faultKind != "" {
				ws, wsOK := child.ProcessState.Sys().(syscall.WaitStatus)
				if !interrupted || waitErr == nil || !wsOK {
					t.Fatalf("worker exited without expected %s fault (err=%v)", ctrl.faultKind, waitErr)
				}
				switch ctrl.faultKind {
				case "process":
					if ws.Signal() != syscall.SIGKILL {
						t.Fatalf("process fault exit signal = %v, want SIGKILL", ws.Signal())
					}
					if stored.Status != meta.JobRunning {
						t.Fatalf("process fault status = %s, want running", stored.Status)
					}
					faultReceipt = map[string]any{
						"jobId":                jobID,
						"faultKind":            "process",
						"signal":               "SIGKILL",
						"injectedAtUtc":        injectedAt,
						"committedBeforeKill":  faultBefore.CommittedRows,
						"durableCommittedRows": stored.CommittedRows,
						"durableNextBatch":     stored.NextBatchID,
						"durableCheckpoint":    stored.ResumeToken,
						"generation":           stored.GraphGenerationID,
					}
				case "target":
					if ws.ExitStatus() != p2CSVFaultExit || closedSockets <= 0 {
						t.Fatalf("target fault exit=%d closedSockets=%d, want %d and >0", ws.ExitStatus(), closedSockets, p2CSVFaultExit)
					}
					denied := ctrl.proxy.restore()
					restoredAt = time.Now().UTC()
					faultReceipt = map[string]any{
						"jobId":                       jobID,
						"faultKind":                   "target",
						"fault":                       p2TargetFaultName,
						"injectedAtUtc":               injectedAt,
						"restoredAtUtc":               restoredAt,
						"committedBeforeInterruption": faultBefore.CommittedRows,
						"closedConnections":           closedSockets,
						"rejectedConnections":         denied,
						"durableCommittedRows":        stored.CommittedRows,
						"durableNextBatch":            stored.NextBatchID,
						"durableCheckpoint":           stored.ResumeToken,
						"generation":                  stored.GraphGenerationID,
					}
				case "source":
					if ws.ExitStatus() != p2Neo4jSourceFaultExit {
						t.Fatalf("source fault exit=%d, want %d", ws.ExitStatus(), p2Neo4jSourceFaultExit)
					}
					faultReceipt = map[string]any{
						"jobId":                       jobID,
						"faultKind":                   "source",
						"fault":                       p2Neo4jSourceFaultName,
						"injectedAtUtc":               injectedAt,
						"restoredAtUtc":               restoredAt,
						"committedBeforeInterruption": faultBefore.CommittedRows,
						"durableCommittedRows":        stored.CommittedRows,
						"durableNextBatch":            stored.NextBatchID,
						"durableCheckpoint":           stored.ResumeToken,
						"generation":                  stored.GraphGenerationID,
					}
				}
				if stored.CommittedRows < ctrl.faultMinRows || stored.CommittedRows >= ctrl.faultMaxRows ||
					stored.ResumeToken == "" || stored.RejectedRows != 0 || stored.SourceRejectedRows != 0 {
					t.Fatalf("durable checkpoint %d outside fault window [%d, %d)",
						stored.CommittedRows, ctrl.faultMinRows, ctrl.faultMaxRows)
				}
				p2PostgresSyncJSON(t, filepath.Join(outDir, segmentName+"-fault.json"), faultReceipt)
			} else if waitErr != nil {
				t.Fatalf("P3 worker failed in segment %s: %v", segmentName, waitErr)
			}

			res := p3SegmentResult{
				JobID:             jobID,
				Segment:           segmentName,
				FaultKind:         ctrl.faultKind,
				StartedAtUTC:      startedAt,
				FinishedAtUTC:     finishedAt,
				WallMillis:        finishedAt.Sub(startedAt).Milliseconds(),
				WaitMaxRSSKiB:     usage.Maxrss,
				SampledPeakRSSKiB: peakRSS,
				BeforeRows:        reportedBeforeRows,
				AfterRows:         stored.CommittedRows,
				AfterNextBatch:    stored.NextBatchID,
				AfterCheckpoint:   stored.ResumeToken,
				Generation:        stored.GraphGenerationID,
				FaultReceipt:      faultReceipt,
			}
			p2PostgresSyncJSON(t, filepath.Join(outDir, segmentName+"-result.json"), res)
			return res

		case <-ticker.C:
			if interrupted {
				if time.Since(injectedAt) >= 10*time.Minute {
					t.Fatalf("worker did not exit within 10m of %s fault injection", ctrl.faultKind)
				}
				continue
			}
			rss, rssErr := readP2WorkerPeakRSS(child.Process.Pid)
			if rssErr != nil {
				t.Fatal(rssErr)
			}
			if rss > peakRSS {
				peakRSS = rss
			}
			if rss > p3Neo4jMaxRSSKiB {
				t.Fatalf("live P3 loader exceeded 4 GiB peak RSS: %d KiB", rss)
			}

			var current meta.Job
			queryCtx, stop := context.WithTimeout(ctx, 30*time.Second)
			var qErr error
			if !tableExists {
				qErr = conn.QueryRow(queryCtx, `SELECT to_regclass('agefreighter_meta.load_job') IS NOT NULL`).Scan(&tableExists)
			}
			if qErr == nil && tableExists {
				qErr = conn.QueryRow(queryCtx, `SELECT status,committed_rows,committed_bytes,next_batch_id,resume_token,rejected_rows,source_rejected_rows,
					config_fingerprint::text, COALESCE(graph_generation_id, 0)
					FROM agefreighter_meta.load_job WHERE job_id=$1::uuid`, jobID).
					Scan(&current.Status, &current.CommittedRows, &current.CommittedBytes, &current.NextBatchID, &current.ResumeToken,
						&current.RejectedRows, &current.SourceRejectedRows, &current.ConfigFingerprint, &current.GraphGenerationID)
			}
			stop()
			if qErr != nil && !errors.Is(qErr, pgx.ErrNoRows) {
				p1DatabaseFailure(t, "P3 progress query", qErr)
			}
			if current.CommittedRows < previous.CommittedRows || current.NextBatchID < previous.NextBatchID ||
				current.CommittedRows > p3Neo4jTotalRows || current.CommittedBytes < previous.CommittedBytes {
				t.Fatalf("P3 checkpoint regressed or exceeded bounds: %+v vs %+v", current, previous)
			}
			now := time.Now()
			if current.CommittedRows > previous.CommittedRows {
				lastProgress = now
			}
			previous = current
			if !workerPaused && now.Sub(lastProgress) >= 25*time.Minute {
				t.Fatal("P3 committed checkpoint did not advance for 25 minutes")
			}

			if now.Sub(lastSample) >= 15*time.Second {
				elapsed := now.Sub(sampledAt).Seconds()
				sample := map[string]any{
					"atUtc":              now.UTC(),
					"jobId":              jobID,
					"segment":            segmentName,
					"status":             current.Status,
					"committedRows":      current.CommittedRows,
					"nextBatchId":        current.NextBatchID,
					"checkpoint":         current.ResumeToken,
					"committedBytes":     current.CommittedBytes,
					"recordsPerSecond":   float64(current.CommittedRows-sampledRows) / elapsed,
					"bytesPerSecond":     float64(current.CommittedBytes-sampledBytes) / elapsed,
					"rejectedRows":       current.RejectedRows,
					"sourceRejectedRows": current.SourceRejectedRows,
					"sampledMaxRssKiB":   peakRSS,
				}
				if err := progressEnc.Encode(sample); err != nil {
					t.Fatal(err)
				}
				lastSample = now
				sampledAt = now
				sampledRows = current.CommittedRows
				sampledBytes = current.CommittedBytes
			}

			if ctrl.faultKind == "loader-reboot" && current.Status == meta.JobRunning &&
				current.CommittedRows >= ctrl.faultMinRows && current.ResumeToken != "" {
				if !rebootArmed {
					bootID := p2Neo4jLoaderBoot(t)
					armReceipt := map[string]any{
						"jobId":                 jobID,
						"bootId":                bootID,
						"armedAtUtc":            time.Now().UTC(),
						"committedBeforeReboot": current.CommittedRows,
						"durableNextBatch":      current.NextBatchID,
						"durableCheckpoint":     current.ResumeToken,
						"committedBytes":        current.CommittedBytes,
						"generation":            current.GraphGenerationID,
						"configFingerprint":     current.ConfigFingerprint,
					}
					p2PostgresSyncJSON(t, filepath.Join(outDir, "fault-2-pre-reboot.json"), armReceipt)
					p2PostgresSyncJSON(t, filepath.Join(outDir, "fault-2-pre-reboot-ready.json"), map[string]any{
						"jobId":  jobID,
						"bootId": bootID,
						"sha256": p1FileSHA(t, filepath.Join(outDir, "fault-2-pre-reboot.json")),
					})
					rebootArmed = true
				}
				// Guard against exceeding the 75%..80% window while Azure VM restart is in flight.
				if !workerPaused && current.CommittedRows >= ctrl.faultMinRows+(ctrl.faultMaxRows-ctrl.faultMinRows)/2 {
					_ = child.Process.Signal(syscall.SIGSTOP)
					workerPaused = true
				}
				continue
			}

			if ctrl.faultKind != "" && ctrl.faultKind != "loader-reboot" && !interrupted &&
				current.Status == meta.JobRunning && current.CommittedRows > before.CommittedRows &&
				current.CommittedRows >= ctrl.faultMinRows &&
				current.NextBatchID > 1 && current.ResumeToken != "" {
				if current.CommittedRows >= ctrl.faultMaxRows {
					t.Fatalf("missed %s fault window [%d, %d): observed %d",
						ctrl.faultKind, ctrl.faultMinRows, ctrl.faultMaxRows, current.CommittedRows)
				}
				faultBefore = current
				injectedAt = time.Now().UTC()
				switch ctrl.faultKind {
				case "process":
					if err := child.Process.Kill(); err != nil {
						t.Fatal(err)
					}
				case "target":
					closedSockets = ctrl.proxy.interrupt()
				case "source":
					if ctrl.sourceRestart == nil {
						t.Fatal("missing sourceRestart callback for source fault")
					}
					stopTime, startTime, restartErr := ctrl.sourceRestart(ctx, child.Process.Pid, current.CommittedRows)
					if restartErr != nil {
						t.Fatalf("source container stop/start failed: %v", restartErr)
					}
					injectedAt = stopTime
					restoredAt = startTime
				}
				interrupted = true
			}
		}
	}
}

func verifyP3CompletedTarget(
	t *testing.T,
	ctx context.Context,
	conn *pgx.Conn,
	a p3Neo4jAdmission,
	outDir string,
	modeName string,
	jobPath string,
	jobID string,
	targetDSN string,
	startedAt time.Time,
	sourceAfterPhase string,
) {
	t.Helper()
	stored, err := app.Verify(ctx, jobPath, jobID)
	if err != nil {
		if statusStored, statusErr := app.Status(ctx, jobPath, jobID); statusErr == nil &&
			statusStored.Status == meta.JobCommitted && statusStored.CommittedRows == p3Neo4jTotalRows {
			stored = statusStored
		} else {
			p1DatabaseFailure(t, "app.Verify P3 "+modeName, err)
		}
	}
	if stored.Status != meta.JobCommitted || stored.CommittedRows != p3Neo4jTotalRows ||
		stored.NextBatchID != p3Neo4jTotalBatches+1 || stored.RejectedRows != 0 ||
		stored.SourceRejectedRows != 0 || stored.GraphGenerationID <= 0 {
		t.Fatalf("unexpected completed P3 job metadata: %+v", stored)
	}

	c := p1Case{name: modeName, rows: p3Neo4jTotalRows, finalRows: p3Neo4jTotalRows}
	if _, err := os.Stat(filepath.Join(outDir, modeName+"-latency.json")); err != nil {
		measureP2CSVBatchLatency(t, ctx, conn, outDir, c, jobID)
	}

	var migReport report.Document
	if raw, err := os.ReadFile(filepath.Join(outDir, "report.json")); err == nil &&
		json.Unmarshal(raw, &migReport) == nil && migReport.Outcome != "" && migReport.Outcome != report.OutcomeFail {
		// Reuse completed migration report from disk.
	} else {
		migReport, err = app.MigrationReport(ctx, jobPath, jobID, app.ReportOptions{IncludeCounts: true})
		if err != nil {
			p1DatabaseFailure(t, "app.MigrationReport P3 "+modeName, err)
		}
		if migReport.Outcome == report.OutcomeFail {
			t.Fatalf("P3 migration report failed in %s: %+v", modeName, migReport)
		}
		p2PostgresSyncJSON(t, filepath.Join(outDir, "report.json"), migReport)
	}

	var verReport report.Document
	if raw, err := os.ReadFile(filepath.Join(outDir, "verify.json")); err == nil &&
		json.Unmarshal(raw, &verReport) == nil && verReport.Outcome != "" && verReport.Outcome != report.OutcomeFail {
		// Reuse completed verification report from disk.
	} else {
		verReport, err = app.VerificationReport(ctx, jobPath, jobID, app.VerifyOptions{Counts: true, Integrity: true, Limit: 1000})
		if err != nil {
			p1DatabaseFailure(t, "app.VerificationReport P3 "+modeName, err)
		}
		if verReport.Outcome == report.OutcomeFail {
			t.Fatalf("P3 verification report failed in %s: %+v", modeName, verReport)
		}
		p2PostgresSyncJSON(t, filepath.Join(outDir, "verify.json"), verReport)
	}

	var docReport report.Document
	if raw, err := os.ReadFile(filepath.Join(outDir, "doctor.json")); err == nil &&
		json.Unmarshal(raw, &docReport) == nil && docReport.Outcome != "" && docReport.Outcome != report.OutcomeFail {
		// Reuse completed doctor report from disk.
	} else {
		docReport, err = app.Doctor(ctx, jobPath, app.DoctorOptions{})
		if err != nil {
			p1DatabaseFailure(t, "app.Doctor P3 "+modeName, err)
		}
		if docReport.Outcome == report.OutcomeFail {
			t.Fatalf("P3 doctor report failed in %s: %+v", modeName, docReport)
		}
		p2PostgresSyncJSON(t, filepath.Join(outDir, "doctor.json"), docReport)
	}

	var optAfter report.Document
	if raw, err := os.ReadFile(filepath.Join(outDir, "optimize-after.json")); err == nil &&
		json.Unmarshal(raw, &optAfter) == nil && optAfter.Outcome != "" && optAfter.Outcome != report.OutcomeFail {
		// Reuse completed ANALYZE and optimization report from disk.
	} else {
		optBefore, err := app.OptimizationReport(ctx, jobPath, app.OptimizeOptions{})
		if err != nil {
			p1DatabaseFailure(t, "app.OptimizationReport before ANALYZE P3 "+modeName, err)
		}
		p2PostgresSyncJSON(t, filepath.Join(outDir, "optimize-before.json"), optBefore)

		analyzeCtx, cancelAnalyze := context.WithTimeout(ctx, 30*time.Minute)
		_, analyzeErr := conn.Exec(analyzeCtx, `ANALYZE`)
		cancelAnalyze()
		if analyzeErr != nil {
			p1DatabaseFailure(t, "ANALYZE P3 "+modeName, analyzeErr)
		}

		optAfter, err = app.OptimizationReport(ctx, jobPath, app.OptimizeOptions{})
		if err != nil {
			p1DatabaseFailure(t, "app.OptimizationReport after ANALYZE P3 "+modeName, err)
		}
		if optAfter.Outcome == report.OutcomeFail {
			t.Fatalf("P3 optimization report after ANALYZE failed in %s: %+v", modeName, optAfter)
		}
		p2PostgresSyncJSON(t, filepath.Join(outDir, "optimize-after.json"), optAfter)
	}

	rawDSN, err := os.ReadFile(targetDSN)
	if err != nil {
		t.Fatal(err)
	}
	var expected rangedigest.Manifest
	p1ReadJSON(t, a.OracleManifestPath, &expected)
	if expected.RecordCount != p3Neo4jTotalRows || expected.RootSHA256 != p3Neo4jCanonicalSHA256 ||
		len(expected.Leaves) != p3Neo4jRangeLeaves {
		t.Fatalf("invalid P3 oracle manifest: rows=%d leaves=%d root=%s",
			expected.RecordCount, len(expected.Leaves), expected.RootSHA256)
	}

	actual, err := rangedigest.TargetManifest(ctx, string(rawDSN), a.RawManifestPath, jobID, p3Neo4jRangeRows)
	if err != nil {
		p1DatabaseFailure(t, "rangedigest.TargetManifest P3 "+modeName, err)
	}
	_ = os.Remove(filepath.Join(outDir, "target-digest.json"))
	p2PostgresSyncJSON(t, filepath.Join(outDir, "target-digest.json"), actual)
	comparison, cmpErr := rangedigest.Compare(expected, actual)
	_ = os.Remove(filepath.Join(outDir, "digest-comparison.json"))
	p2PostgresSyncJSON(t, filepath.Join(outDir, "digest-comparison.json"), comparison)
	_ = os.Remove(filepath.Join(p3Neo4jEvidenceDir, "neo4j-source-"+sourceAfterPhase, "receipt.json"))
	afterSource := verifyP3Neo4jSource(t, ctx, a, sourceAfterPhase)

	summary := map[string]any{
		"wave":              a.Wave,
		"source":            a.Source,
		"postgresqlMajor":   a.Major,
		"mode":              modeName,
		"jobId":             jobID,
		"database":          stored.TargetGraph,
		"generation":        stored.GraphGenerationID,
		"startedAtUtc":      startedAt,
		"verifiedAtUtc":     time.Now().UTC(),
		"committedRows":     stored.CommittedRows,
		"committedBytes":    stored.CommittedBytes,
		"nextBatchId":       stored.NextBatchID,
		"rejectedRows":      stored.RejectedRows,
		"sourceRejected":    stored.SourceRejectedRows,
		"reportOutcome":     migReport.Outcome,
		"verifyOutcome":     verReport.Outcome,
		"doctorOutcome":     docReport.Outcome,
		"optimizeOutcome":   optAfter.Outcome,
		"expectedRoot":      expected.RootSHA256,
		"actualRoot":        actual.RootSHA256,
		"rangeLeaves":       len(actual.Leaves),
		"comparison":        comparison,
		"sourceAfterPhase":  sourceAfterPhase,
		"sourceAfterRows":   afterSource.Dataset.TotalRows,
		"sourceAfterDigest": p1FileSHA(t, filepath.Join(p3Neo4jEvidenceDir, "neo4j-source-"+sourceAfterPhase, "receipt.json")),
	}
	_ = os.Remove(filepath.Join(outDir, "p3-"+modeName+"-verification.json"))
	p2PostgresSyncJSON(t, filepath.Join(outDir, "p3-"+modeName+"-verification.json"), summary)
	if cmpErr != nil {
		t.Fatalf("P3 canonical range digest mismatch in %s: %v", modeName, cmpErr)
	}
}

func triggerP3SourceContainerRestart(ctx context.Context, a p3Neo4jAdmission, outDir string, jobID string, workerPID int, committed int64) (time.Time, time.Time, error) {
	cmdPath := os.Getenv("AGEFREIGHTER_HORIZON_P3_SOURCE_RESTART_CMD")
	if cmdPath == "" {
		return time.Time{}, time.Time{}, errors.New("missing AGEFREIGHTER_HORIZON_P3_SOURCE_RESTART_CMD")
	}
	stopSubmitted := time.Now().UTC()
	cmd := exec.CommandContext(ctx, cmdPath, jobID, strconv.Itoa(workerPID), strconv.FormatInt(committed, 10), outDir)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return stopSubmitted, time.Time{}, fmt.Errorf("%w: %s", err, strings.TrimSpace(string(output)))
	}
	startFinished := time.Now().UTC()
	return stopSubmitted, startFinished, nil
}

func TestHorizonDBP3Neo4jMigration(t *testing.T) {
	mode := os.Getenv(p3Neo4jModeEnv)
	if mode == "" || os.Getenv(p3Neo4jAdmissionEnv) == "" || os.Getenv(p3Neo4jWorkerEnv) != "" {
		t.Skip("explicit P3 Neo4j migration mode required")
	}
	a := readP3Neo4jAdmission(t)
	t.Setenv("SSL_CERT_FILE", p3Neo4jCertPath)
	t.Setenv("AGEFREIGHTER_NEO4J_DISCOVERY_SNAPSHOT", a.DiscoverySnapshotPath)
	ctx, cancel := context.WithDeadline(t.Context(), a.Deadline.Add(-15*time.Minute))
	defer cancel()

	switch mode {
	case "clean":
		outDir := filepath.Join(p3Neo4jEvidenceDir, "clean")
		dbName := a.database(false)
		jobPath := filepath.Join(outDir, "clean-job.json")
		var (
			targetDSN string
			jobID     string
			startedAt time.Time
			resumed   bool
		)
		var prevResult p3SegmentResult
		var prevIdentity struct {
			JobID string `json:"jobId"`
		}
		if resBytes, err := os.ReadFile(filepath.Join(outDir, "clean-result.json")); err == nil &&
			json.Unmarshal(resBytes, &prevResult) == nil &&
			prevResult.AfterRows == p3Neo4jTotalRows {
			if idBytes, err := os.ReadFile(filepath.Join(outDir, "clean-identity.json")); err == nil &&
				json.Unmarshal(idBytes, &prevIdentity) == nil && prevIdentity.JobID != "" {
				secretDir := p1SecretDir(t)
				targetDSN = filepath.Join(secretDir, "target.dsn")
				jobID = prevIdentity.JobID
				startedAt = prevResult.StartedAtUTC
				job := p3Neo4jBuildJob(a, "clean", false, targetDSN)
				_ = os.Remove(jobPath)
				_ = os.Remove(filepath.Join(outDir, "credential-validity.json"))
				p2PostgresSyncJSON(t, jobPath, job)
				resumed = true
			}
		}
		if !resumed {
			targetDSN = ensureP3FreshDatabase(t, ctx, a, dbName, outDir)
		}
		legacy := p1Admission{
			Host:                   a.WriterHost,
			Deadline:               a.Deadline,
			IdentityClientID:       a.IdentityClientID,
			WriterReadyAt:          a.WriterReadyAt,
			FixtureDir:             p3Neo4jFixtureDir,
			Output:                 outDir,
			TokenValidThroughLease: false,
		}
		defer startHorizonCredentials(t, ctx, cancel, legacy, dbName, a.worker(), targetDSN)()
		conn := connectP1(t, ctx, targetDSN, a.WriterHost)
		defer conn.Close(context.Background())
		if !resumed {
			if _, err := conn.Exec(ctx, `CREATE EXTENSION age`); err != nil {
				p1DatabaseFailure(t, "install AGE in P3 clean database", err)
			}

			job := p3Neo4jBuildJob(a, "clean", false, targetDSN)
			writeTinyJSON(t, jobPath, job)
			jobID = horizonModeJobID(t)
			writeTinyJSON(t, filepath.Join(outDir, "clean-identity.json"), map[string]string{"jobId": jobID, "mode": "clean"})

			startedAt = time.Now().UTC()
			runP3WorkerSegment(t, ctx, conn, a, outDir, "clean", jobPath, jobID, false, p3SegmentControl{})
		}
		verifyP3CompletedTarget(t, ctx, conn, a, outDir, "clean", jobPath, jobID, targetDSN, startedAt, "clean-after")

	case "recovery":
		if a.Source != "neo4j44" {
			t.Fatalf("single-session recovery mode is for neo4j44, got %s", a.Source)
		}
		outDir := filepath.Join(p3Neo4jEvidenceDir, "recovery")
		dbName := a.database(true)
		targetDSN := ensureP3FreshDatabase(t, ctx, a, dbName, outDir)
		legacy := p1Admission{
			Host:                   a.WriterHost,
			Deadline:               a.Deadline,
			IdentityClientID:       a.IdentityClientID,
			WriterReadyAt:          a.WriterReadyAt,
			FixtureDir:             p3Neo4jFixtureDir,
			Output:                 outDir,
			TokenValidThroughLease: false,
		}
		defer startHorizonCredentials(t, ctx, cancel, legacy, dbName, a.worker(), targetDSN)()
		conn := connectP1(t, ctx, targetDSN, a.WriterHost)
		defer conn.Close(context.Background())
		if _, err := conn.Exec(ctx, `CREATE EXTENSION age`); err != nil {
			p1DatabaseFailure(t, "install AGE in P3 recovery database", err)
		}

		faults, err := p3Neo4jRecoveryPlan(a.Source)
		if err != nil {
			t.Fatal(err)
		}
		job := p3Neo4jBuildJob(a, "recovery", true, targetDSN)
		jobPath := filepath.Join(outDir, "recovery-job.json")
		writeTinyJSON(t, jobPath, job)
		jobID := horizonModeJobID(t)
		writeTinyJSON(t, filepath.Join(outDir, "recovery-identity.json"), map[string]string{"jobId": jobID, "mode": "recovery"})

		startedAt := time.Now().UTC()
		// Segment 1: 0% -> 25% (process SIGKILL)
		runP3WorkerSegment(t, ctx, conn, a, outDir, "segment1-process", jobPath, jobID, false, p3SegmentControl{
			faultKind:    "process",
			faultMinRows: faults[0].MinRows,
			faultMaxRows: faults[0].MaxRows,
		})
		// Segment 2: 25% -> 40% (Neo4j 4.4.48 source container stop/start)
		runP3WorkerSegment(t, ctx, conn, a, outDir, "segment2-source", jobPath, jobID, true, p3SegmentControl{
			faultKind:    "source",
			faultMinRows: faults[1].MinRows,
			faultMaxRows: faults[1].MaxRows,
			sourceRestart: func(rCtx context.Context, workerPID int, committed int64) (time.Time, time.Time, error) {
				return triggerP3SourceContainerRestart(rCtx, a, outDir, jobID, workerPID, committed)
			},
		})
		// Segment 3: 40% -> 100% (resume to completion)
		runP3WorkerSegment(t, ctx, conn, a, outDir, "segment3-complete", jobPath, jobID, true, p3SegmentControl{})
		verifyP3CompletedTarget(t, ctx, conn, a, outDir, "recovery", jobPath, jobID, targetDSN, startedAt, "recovery-after")

	case "recovery-pre-reboot":
		if a.Source != "neo4j526" {
			t.Fatalf("recovery-pre-reboot mode is for neo4j526, got %s", a.Source)
		}
		outDir := filepath.Join(p3Neo4jEvidenceDir, "recovery")
		dbName := a.database(true)
		jobPath := filepath.Join(outDir, "recovery-job.json")
		faults, err := p3Neo4jRecoveryPlan(a.Source)
		if err != nil {
			t.Fatal(err)
		}

		var (
			targetDSN     string
			jobID         string
			resumeSeg1    bool
			seg1Completed bool
		)
		var existingIdentity struct {
			JobID        string    `json:"jobId"`
			Mode         string    `json:"mode"`
			StartedAtUTC time.Time `json:"startedAtUtc"`
		}
		if idRaw, err := os.ReadFile(filepath.Join(outDir, "recovery-identity.json")); err == nil &&
			json.Unmarshal(idRaw, &existingIdentity) == nil && existingIdentity.JobID != "" {
			if existingJob, err := config.Load(jobPath); err == nil && existingJob.Target.Connection.File != "" {
				targetDSN = existingJob.Target.Connection.File
				if err := os.MkdirAll(filepath.Dir(targetDSN), 0700); err != nil {
					t.Fatal(err)
				}
				_ = os.Remove(filepath.Join(outDir, "credential-validity.json"))
				jobID = existingIdentity.JobID
				resumeSeg1 = true
				var seg1Res p3SegmentResult
				if resRaw, err := os.ReadFile(filepath.Join(outDir, "segment1-target-result.json")); err == nil &&
					json.Unmarshal(resRaw, &seg1Res) == nil && seg1Res.AfterRows >= faults[0].MinRows {
					seg1Completed = true
				}
			}
		}
		if !resumeSeg1 {
			targetDSN = ensureP3FreshDatabase(t, ctx, a, dbName, outDir)
		}
		legacy := p1Admission{
			Host:                   a.WriterHost,
			Deadline:               a.Deadline,
			IdentityClientID:       a.IdentityClientID,
			WriterReadyAt:          a.WriterReadyAt,
			FixtureDir:             p3Neo4jFixtureDir,
			Output:                 outDir,
			TokenValidThroughLease: false,
		}
		defer startHorizonCredentials(t, ctx, cancel, legacy, dbName, a.worker(), targetDSN)()
		conn := connectP1(t, ctx, targetDSN, a.WriterHost)
		defer conn.Close(context.Background())
		if !resumeSeg1 {
			if _, err := conn.Exec(ctx, `CREATE EXTENSION age`); err != nil {
				p1DatabaseFailure(t, "install AGE in P3 recovery database", err)
			}

			job := p3Neo4jBuildJob(a, "recovery", true, targetDSN)
			writeTinyJSON(t, jobPath, job)
			jobID = horizonModeJobID(t)
			p2PostgresSyncJSON(t, filepath.Join(outDir, "recovery-identity.json"), map[string]any{
				"jobId":        jobID,
				"mode":         "recovery",
				"startedAtUtc": time.Now().UTC(),
			})
		}

		if !seg1Completed {
			proxy := newP2CSVProxy(t, ctx, a.WriterHost, outDir)
			// Segment 1: 0% -> 60%..70% (PostgreSQL target connectivity drop via lane-local proxy)
			runP3WorkerSegment(t, ctx, conn, a, outDir, "segment1-target", jobPath, jobID, resumeSeg1, p3SegmentControl{
				faultKind:    "target",
				faultMinRows: faults[0].MinRows,
				faultMaxRows: faults[0].MaxRows,
				proxy:        proxy,
			})
		}
		// Segment 2: 60%..70% -> 75%..80% (arms fault-2-pre-reboot.json and waits for host-initiated VM reboot)
		runP3WorkerSegment(t, ctx, conn, a, outDir, "segment2-reboot", jobPath, jobID, true, p3SegmentControl{
			faultKind:    "loader-reboot",
			faultMinRows: faults[1].MinRows,
			faultMaxRows: faults[1].MaxRows,
		})

	case "recovery-post-reboot":
		if a.Source != "neo4j526" {
			t.Fatalf("recovery-post-reboot mode is for neo4j526, got %s", a.Source)
		}
		outDir := filepath.Join(p3Neo4jEvidenceDir, "recovery")
		dbName := a.database(true)
		jobPath := filepath.Join(outDir, "recovery-job.json")
		existingJob, err := config.Load(jobPath)
		if err != nil {
			t.Fatalf("load pre-reboot recovery job config: %v", err)
		}
		targetDSN := existingJob.Target.Connection.File
		if err := os.MkdirAll(filepath.Dir(targetDSN), 0700); err != nil {
			t.Fatal(err)
		}
		_ = os.Remove(filepath.Join(outDir, "credential-validity.json"))
		legacy := p1Admission{
			Host:                   a.WriterHost,
			Deadline:               a.Deadline,
			IdentityClientID:       a.IdentityClientID,
			WriterReadyAt:          a.WriterReadyAt,
			FixtureDir:             p3Neo4jFixtureDir,
			Output:                 outDir,
			TokenValidThroughLease: false,
		}
		defer startHorizonCredentials(t, ctx, cancel, legacy, dbName, a.worker(), targetDSN)()
		conn := connectP1(t, ctx, targetDSN, a.WriterHost)
		defer conn.Close(context.Background())

		var preReboot struct {
			JobID                 string    `json:"jobId"`
			BootID                string    `json:"bootId"`
			ArmedAtUTC            time.Time `json:"armedAtUtc"`
			CommittedBeforeReboot int64     `json:"committedBeforeReboot"`
			DurableNextBatch      uint64    `json:"durableNextBatch"`
			DurableCheckpoint     string    `json:"durableCheckpoint"`
			CommittedBytes        int64     `json:"committedBytes"`
			Generation            int64     `json:"generation"`
			ConfigFingerprint     string    `json:"configFingerprint"`
		}
		p1ReadJSON(t, filepath.Join(outDir, "fault-2-pre-reboot.json"), &preReboot)
		currentBootID := p2Neo4jLoaderBoot(t)
		if currentBootID == preReboot.BootID {
			t.Fatalf("loader boot_id did not change across reboot: %s", currentBootID)
		}

		var seg3Res p3SegmentResult
		var fault2Res map[string]any
		resumedPost := false
		if raw, err := os.ReadFile(filepath.Join(outDir, "segment3-complete-result.json")); err == nil &&
			json.Unmarshal(raw, &seg3Res) == nil && seg3Res.AfterRows == p3Neo4jTotalRows && seg3Res.JobID == preReboot.JobID {
			if rawFault, err := os.ReadFile(filepath.Join(outDir, "segment2-reboot-fault.json")); err == nil &&
				json.Unmarshal(rawFault, &fault2Res) == nil && len(fault2Res) > 0 {
				resumedPost = true
			}
		}

		if !resumedPost {
			faults, err := p3Neo4jRecoveryPlan(a.Source)
			if err != nil {
				t.Fatal(err)
			}

			stored, err := app.Status(ctx, jobPath, preReboot.JobID)
			if err != nil {
				p1DatabaseFailure(t, "read post-reboot checkpoint", err)
			}
			if stored.CommittedRows < faults[1].MinRows || stored.CommittedRows >= faults[1].MaxRows ||
				stored.CommittedRows < preReboot.CommittedBeforeReboot || stored.ResumeToken == "" ||
				stored.RejectedRows != 0 || stored.SourceRejectedRows != 0 {
				t.Fatalf("post-reboot checkpoint %d outside [max(%d,%d), %d)",
					stored.CommittedRows, faults[1].MinRows, preReboot.CommittedBeforeReboot, faults[1].MaxRows)
			}

			_ = os.Remove(filepath.Join(outDir, "segment2-reboot-fault.json"))
			p2PostgresSyncJSON(t, filepath.Join(outDir, "segment2-reboot-fault.json"), map[string]any{
				"jobId":                 preReboot.JobID,
				"faultKind":             "loader-reboot",
				"previousBootId":        preReboot.BootID,
				"currentBootId":         currentBootID,
				"armedAtUtc":            preReboot.ArmedAtUTC,
				"verifiedPostBootAtUtc": time.Now().UTC(),
				"committedBeforeReboot": preReboot.CommittedBeforeReboot,
				"durableCommittedRows":  stored.CommittedRows,
				"durableNextBatch":      stored.NextBatchID,
				"durableCheckpoint":     stored.ResumeToken,
				"generation":            stored.GraphGenerationID,
			})

			// Segment 3: 75% -> 100% (resume to completion)
			runP3WorkerSegment(t, ctx, conn, a, outDir, "segment3-complete", jobPath, preReboot.JobID, true, p3SegmentControl{})
		}

		var identity struct {
			JobID        string    `json:"jobId"`
			Mode         string    `json:"mode"`
			StartedAtUTC time.Time `json:"startedAtUtc"`
		}
		p1ReadJSON(t, filepath.Join(outDir, "recovery-identity.json"), &identity)
		verifyP3CompletedTarget(t, ctx, conn, a, outDir, "recovery", jobPath, preReboot.JobID, targetDSN, identity.StartedAtUTC, "recovery-after")

	default:
		t.Fatalf("unsupported P3 Neo4j migration mode %q", mode)
	}
}

func TestHorizonDBP3Neo4jMigrationWorker(t *testing.T) {
	jobPath := os.Getenv(p3Neo4jWorkerEnv)
	if jobPath == "" || os.Getenv(p3Neo4jAdmissionEnv) == "" {
		t.Skip("explicit P3 Neo4j worker execution required")
	}
	if runtime.GOOS != "linux" {
		t.Fatal("P3 Neo4j worker requires Linux")
	}
	a := readP3Neo4jAdmission(t)
	jobID := os.Getenv(p3Neo4jWorkerJobIDEnv)
	resume := os.Getenv(p3Neo4jWorkerResumeEnv) == "true"
	faultKind := os.Getenv(p3Neo4jWorkerFaultEnv)

	job, err := config.Load(jobPath)
	if err != nil {
		t.Fatal(err)
	}
	rawDSN, err := os.ReadFile(job.Target.Connection.File)
	if err != nil {
		t.Fatal(err)
	}
	parsedDSN, err := url.Parse(strings.TrimSpace(string(rawDSN)))
	if err != nil || parsedDSN.Scheme != "postgresql" || parsedDSN.Host != a.WriterHost+":5432" ||
		parsedDSN.RawQuery != "sslmode=verify-full" {
		t.Fatal("worker target DSN does not match admitted HorizonDB writer")
	}

	ctx, cancel := context.WithDeadline(t.Context(), a.Deadline.Add(-15*time.Minute))
	defer cancel()
	if faultKind == "target" {
		requireP2TargetFaultRoute(t, ctx, a.WriterHost)
	}
	t.Setenv("SSL_CERT_FILE", p3Neo4jCertPath)
	t.Setenv("AGEFREIGHTER_NEO4J_DISCOVERY_SNAPSHOT", a.DiscoverySnapshotPath)

	loadFn := app.LoadWithID
	if resume {
		loadFn = app.Resume
	}
	result, loadErr := loadFn(ctx, jobPath, jobID)
	if loadErr != nil {
		if faultKind == "target" {
			t.Logf("worker observed target fault (%T): %v", loadErr, loadErr)
			os.Exit(p2CSVFaultExit)
		}
		if faultKind == "source" {
			if reason := p2Neo4jSourceProbeFailure(ctx, a.boltAddress(), loadErr); reason != "" {
				p2PostgresSyncJSON(t, filepath.Join(filepath.Dir(jobPath), "fault-2-source-exit.json"), map[string]any{
					"jobId":             jobID,
					"observedAtUtc":     time.Now().UTC(),
					"sourceProbeReason": reason,
					"loadError":         loadErr.Error(),
				})
				t.Logf("worker observed Neo4j source disconnect (%s): %v", reason, loadErr)
				os.Exit(p2Neo4jSourceFaultExit)
			}
		}
		p1DatabaseFailure(t, "P3 Neo4j worker load", loadErr)
	}
	writeTinyJSON(t, strings.TrimSuffix(jobPath, ".json")+"-load-result.json", result)
}
