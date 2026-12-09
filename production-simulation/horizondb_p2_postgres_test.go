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
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/rioriost/agefreighter/internal/config"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2PostgresReader           = "/run/agefreighter-p2-postgresql-client/source.dsn"
	p2PostgresTrustDir         = "/etc/agefreighter-p2-postgresql-client"
	p2PostgresStageDir         = p2CSVEvidenceDir + "/postgresql-staging"
	p2PostgresSourceBefore     = p2CSVEvidenceDir + "/postgresql-source-before/receipt.json"
	p2PostgresSourceAfter      = p2CSVEvidenceDir + "/postgresql-source-after/receipt.json"
	p2PostgresFirstWave        = "20261123-w01"
	p2PostgresRetirementMargin = 15 * time.Minute
	p2PostgresEvidenceMargin   = 15 * time.Minute
	p2PostgresSourceAfterLimit = 90 * time.Minute
)

var p2PostgresWavePattern = regexp.MustCompile(`^[0-9]{8}-w(0[1-9]|[1-9][0-9])$`)

type p2PostgresSourceAdmission struct {
	Major    int       `json:"postgresqlMajor"`
	Wave     string    `json:"waveId,omitempty"`
	Deadline time.Time `json:"deadlineUtc"`
	Guard    string    `json:"guardConfigSha256"`
	Bundle   string    `json:"bundleSha256"`
}

type p2PostgresSourceEvidence struct {
	Bundle      string                          `json:"bundleSha256"`
	ReaderDSN   string                          `json:"readerDsnSha256"`
	Certificate string                          `json:"certificateSha256"`
	Datasets    map[string]rangedigest.Manifest `json:"datasets"`
}

func (a p2PostgresSourceAdmission) waveID() string {
	if a.Wave == "" {
		return p2PostgresFirstWave
	}
	return a.Wave
}

func (a p2PostgresSourceAdmission) worker() string {
	return fmt.Sprintf("afhp2-%s-postgresql-pg%d", a.waveID(), a.Major)
}

func (a p2PostgresSourceAdmission) validate(host string, now time.Time) error {
	wave := a.waveID()
	if a.Major != 17 && a.Major != 18 ||
		!p2PostgresWavePattern.MatchString(wave) || host != a.worker() ||
		!p1SHA.MatchString(a.Guard) || !p1SHA.MatchString(a.Bundle) {
		return errors.New("require the independently admitted P2 PostgreSQL loader and sealed handoff")
	}
	if _, err := time.Parse("20060102", wave[:8]); err != nil {
		return errors.New("invalid P2 PostgreSQL wave date")
	}
	if left := a.Deadline.Sub(now); left > 16*time.Hour || left < p2PostgresRetirementMargin {
		return errors.New("require operation within the original short-lived P2 lease")
	}
	return nil
}

func (a p2PostgresSourceAdmission) verifyBundle(t *testing.T) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(p2PostgresStageDir, "bundle-receipt.json"))
	sum := sha256.Sum256(raw)
	if err != nil || hex.EncodeToString(sum[:]) != a.Bundle {
		t.Fatal("offline source bundle differs from the admitted handoff")
	}
	var bundle struct {
		Version int    `json:"version"`
		Wave    string `json:"wave"`
		Major   string `json:"destinationMajor"`
	}
	if err := json.Unmarshal(raw, &bundle); err != nil {
		t.Fatalf("decode sealed PostgreSQL handoff: %v", err)
	}
	if bundle.Version != 1 || bundle.Wave != a.waveID() || bundle.Major != strconv.Itoa(a.Major) {
		t.Fatal("sealed handoff belongs to a different PostgreSQL wave or destination major")
	}
}

func (a p2PostgresSourceAdmission) sourceIP() string {
	if a.Major == 17 {
		return "10.86.2.4"
	}
	return "10.86.2.20"
}

func (a p2PostgresSourceAdmission) readerDSN() string {
	return fmt.Sprintf("postgresql://p2_reader@%s:5432/source?sslmode=verify-full&sslrootcert=%s/source.crt&sslcert=%s/client.crt&sslkey=%s/client.key&connect_timeout=10",
		a.sourceIP(), p2PostgresTrustDir, p2PostgresTrustDir, filepath.Dir(p2PostgresReader))
}

func p2PostgresConnector(export portable.Manifest, dataset string, major int) config.PostgreSQLSource {
	job := tinyJob(export, "", "postgresql", major)
	source := *job.Source.PostgreSQL
	source.Connection = config.SecretRef{File: p2PostgresReader}
	source.FetchRows = 20_000
	schema := "hs_p2_pg_" + dataset
	for i := range source.Vertices {
		source.Vertices[i].Query = horizonPostgresQuery(schema, source.Vertices[i].Label)
	}
	for i := range source.Edges {
		source.Edges[i].Query = horizonPostgresQuery(schema, source.Edges[i].Label)
	}
	return source
}

func p2PostgresSourceAfterStartBy(leaseDeadline time.Time) time.Time {
	return leaseDeadline.Add(-p2PostgresRetirementMargin - p2PostgresEvidenceMargin - p2PostgresSourceAfterLimit)
}

func p2PostgresSourceAfterDeadline(now, leaseDeadline time.Time) (time.Time, error) {
	if now.After(p2PostgresSourceAfterStartBy(leaseDeadline)) {
		return time.Time{}, errors.New("insufficient lease for the PostgreSQL source-after scan and evidence")
	}
	return now.Add(p2PostgresSourceAfterLimit), nil
}

func TestHorizonDBP2PostgreSQLSource(t *testing.T) {
	permit := os.Getenv("AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_ADMISSION")
	if permit == "" {
		t.Skip("explicit P2 PostgreSQL source lease required")
	}
	phase := os.Getenv("AGEFREIGHTER_HORIZON_P2_POSTGRES_SOURCE_PHASE")
	if phase != "before" && phase != "after" && phase != "recovery-after" {
		t.Fatal("require a before, after, or recovery-after source verification phase")
	}
	var a p2PostgresSourceAdmission
	p1ReadJSON(t, permit, &a)
	host, err := os.Hostname()
	if err != nil || runtime.GOOS != "linux" || os.Geteuid() != 0 {
		t.Fatal("require the dedicated Linux PostgreSQL loader")
	}
	if err := a.validate(host, time.Now()); err != nil {
		t.Fatal(err)
	}
	deadline := a.Deadline.Add(-p2PostgresRetirementMargin)
	if phase != "before" {
		deadline, err = p2PostgresSourceAfterDeadline(time.Now(), a.Deadline)
		if err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	verifyP2PostgresSource(t, ctx, a, phase, "")
}

func verifyP2PostgresSource(t *testing.T, ctx context.Context, a p2PostgresSourceAdmission, phase, beforeSHA string) {
	t.Helper()
	a.verifyBundle(t)
	info, err := os.Lstat(p2PostgresReader)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 {
		t.Fatal("require the restored private PostgreSQL source DSN")
	}
	raw, err := os.ReadFile(p2PostgresReader)
	if err != nil || string(raw) != a.readerDSN() {
		t.Fatal("source credential escaped the admitted lane or disabled verify-full")
	}
	dsn := string(raw)
	parsed, err := pgx.ParseConfig(dsn)
	if err != nil || parsed.Host != a.sourceIP() || parsed.Port != 5432 || parsed.User != "p2_reader" ||
		parsed.Database != "source" || parsed.Password != "" || parsed.TLSConfig == nil ||
		parsed.TLSConfig.InsecureSkipVerify || parsed.TLSConfig.ServerName != a.sourceIP() ||
		len(parsed.TLSConfig.Certificates) != 1 || len(parsed.Fallbacks) != 0 {
		t.Fatal("effective source connection is not the pinned mutual-TLS reader")
	}
	pin, err := os.ReadFile(filepath.Join(p2PostgresTrustDir, "source-pin.txt"))
	fields := strings.Fields(string(pin))
	if err != nil || len(fields) != 3 || fields[0] != fmt.Sprintf("pg%d", a.Major) ||
		fields[1] != a.Bundle || !p1SHA.MatchString(fields[2]) {
		t.Fatal("source certificate pin does not match the admitted handoff")
	}

	output := filepath.Join(p2CSVEvidenceDir, "postgresql-source-"+phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	evidence := p2PostgresSourceEvidence{
		Bundle: a.Bundle, ReaderDSN: p1FileSHA(t, p2PostgresReader), Certificate: fields[2],
		Datasets: map[string]rangedigest.Manifest{},
	}
	var before p2PostgresSourceEvidence
	if phase != "before" {
		if beforeSHA != "" && p1FileSHA(t, p2PostgresSourceBefore) != beforeSHA {
			t.Fatal("source-before receipt differs from the migration admission")
		}
		p1ReadJSON(t, p2PostgresSourceBefore, &before)
		if evidence.Bundle != before.Bundle || evidence.ReaderDSN != before.ReaderDSN || evidence.Certificate != before.Certificate {
			t.Fatal("source bundle, certificate, or restored connection changed since first verification")
		}
	}
	conn, err := pgx.ConnectConfig(ctx, parsed)
	if err != nil {
		p1DatabaseFailure(t, "mutual-TLS PostgreSQL source login", err)
	}
	defer conn.Close(context.Background())
	encrypted, ok := conn.PgConn().Conn().(*tls.Conn)
	if !ok {
		t.Fatal("source connection did not negotiate TLS")
	}
	peers := encrypted.ConnectionState().PeerCertificates
	if len(peers) == 0 {
		t.Fatal("source connection has no server certificate")
	}
	presented := sha256.Sum256(peers[0].Raw)
	if hex.EncodeToString(presented[:]) != evidence.Certificate {
		t.Fatal("live source certificate differs from its boot diagnostics pin")
	}
	var restricted bool
	if err := conn.QueryRow(ctx, `
		SELECT current_setting('server_version_num') = '170006' AND current_user = 'p2_reader'
		    AND current_database() = 'source' AND host(inet_server_addr()) = $1
		    AND current_setting('transaction_read_only') = 'on'
		    AND r.rolcanlogin AND NOT (r.rolsuper OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication OR r.rolbypassrls)
		    AND NOT has_database_privilege(current_user, current_database(), 'CREATE,TEMP')
		    AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member = r.oid)
		    AND EXISTS (SELECT 1 FROM pg_stat_ssl WHERE pid = pg_backend_pid() AND ssl AND client_dn IS NOT NULL)
		FROM pg_roles r WHERE rolname = current_user`, a.sourceIP()).Scan(&restricted); err != nil {
		p1DatabaseFailure(t, "read-only PostgreSQL source contract", err)
	}
	if !restricted {
		t.Fatal("source did not establish authenticated PostgreSQL 17.6 with a restricted read-only role")
	}
	base := filepath.Join(p2CSVFixtureDir, "raw", "base", "manifest.json")
	for _, dataset := range p1FixtureOrder {
		dir := filepath.Join(p2CSVFixtureDir, "csv-"+dataset)
		var export portable.Manifest
		p1ReadJSON(t, filepath.Join(dir, portable.ManifestFilename), &export)
		root := p2CSVRoots[dataset]
		if export.Version != 1 || export.FixtureRoot != root.raw || export.Plan.Phase != "p2" || export.DocumentFormat != "" {
			t.Fatalf("unexpected portable PostgreSQL fixture: %s", dataset)
		}
		var expected rangedigest.Manifest
		if dataset == "base" {
			expected, err = rangedigest.FixtureManifest(ctx, base, 100_000)
		} else {
			delta := filepath.Join(p2CSVFixtureDir, "raw", dataset, "manifest.json")
			expected, err = rangedigest.DeltaFixtureManifest(ctx, base, delta, 100_000)
		}
		if err != nil {
			t.Fatalf("independent %s oracle: %v", dataset, err)
		}
		rows := int64(p2CSVDeltaRows)
		if dataset == "base" {
			rows = p2CSVBaseRows
		}
		if expected.FixtureRoot != root.raw || expected.RecordCount != rows ||
			(dataset == "base" && expected.RootSHA256 != root.canonical) {
			t.Fatalf("independent oracle is not the approved P2 %s", dataset)
		}
		schema := "hs_p2_pg_" + dataset
		for _, table := range export.Tables {
			name := pgx.Identifier{schema, table.Name}.Sanitize()
			var canRead bool
			if err := conn.QueryRow(ctx, `
				SELECT has_schema_privilege($1::text, 'USAGE') AND NOT has_schema_privilege($1::text, 'CREATE')
				    AND has_table_privilege($2::text, 'SELECT')
				    AND NOT has_table_privilege($2::text, 'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER,MAINTAIN')
				    AND NOT has_any_column_privilege($2::text, 'INSERT,UPDATE,REFERENCES')`, schema, name).Scan(&canRead); err != nil {
				p1DatabaseFailure(t, "PostgreSQL source table privilege proof", err)
			}
			if !canRead {
				t.Fatalf("source reader has unexpected privileges on %s", name)
			}
		}
		actual, err := rangedigest.PostgreSQLManifest(ctx, p2PostgresConnector(export, dataset, a.Major), dsn, root.raw, 100_000)
		if err != nil {
			p1DatabaseFailure(t, "ordered "+dataset+" PostgreSQL source COPY", err)
		}
		comparison, err := rangedigest.ComparePostgreSQL(expected, actual)
		writeTinyJSON(t, filepath.Join(output, dataset+"-comparison.json"), comparison)
		if err != nil {
			t.Fatal(err)
		}
		evidence.Datasets[dataset] = actual
	}
	if phase != "before" && !reflect.DeepEqual(before, evidence) {
		t.Fatal("PostgreSQL source counts or ordered canonical ranges changed")
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("PostgreSQL source proof did not finish within its verification window: %v", err)
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "receipt.json"), evidence)
}

func TestHorizonDBP2PostgreSQLSourceScope(t *testing.T) {
	now := time.Now()
	hash := strings.Repeat("a", 64)
	a := p2PostgresSourceAdmission{Major: 18, Deadline: now.Add(time.Hour), Guard: hash, Bundle: hash}
	if err := a.validate("afhp2-20261123-w01-postgresql-pg18", now); err != nil {
		t.Fatal(err)
	}
	for _, worker := range []string{"afhp2-20261123-w01-postgresql-pg17", "afhp2-20261123-w01-csv-pg18"} {
		if a.validate(worker, now) == nil {
			t.Fatal("admitted a different loader")
		}
	}
	a.Wave = "20261201-w02"
	if err := a.validate("afhp2-20261201-w02-postgresql-pg18", now); err != nil {
		t.Fatal(err)
	}
	if a.validate("afhp2-20261123-w01-postgresql-pg18", now) == nil {
		t.Fatal("a new lease admitted the prior wave's loader")
	}
	id := "00000000-0000-4000-8000-000000000001"
	migration := p2PostgresMigrationAdmission{
		p2PostgresSourceAdmission: a, Subscription: id, Lease: id, Identity: id,
		Host:        "afhp2-20261201-w02-postgresql-pg18.rw.sim.japaneast.horizondb.azure.com",
		WriterReady: now.Add(-time.Minute), Before: hash, Fixture: hash, DeltaTool: hash, Executable: hash,
	}
	if err := migration.validate("afhp2-20261201-w02-postgresql-pg18", now); err != nil {
		t.Fatal(err)
	}
	migration.Host = "afhp2-20261123-w01-postgresql-pg18.rw.sim.japaneast.horizondb.azure.com"
	if migration.validate("afhp2-20261201-w02-postgresql-pg18", now) == nil {
		t.Fatal("a new lease admitted the prior wave's writer")
	}
	for _, invalid := range []string{"20261201-w00", "20261131-w02", "20261201-w02/other"} {
		malformed := a
		malformed.Wave = invalid
		if malformed.validate(malformed.worker(), now) == nil {
			t.Fatalf("admitted invalid wave %q", invalid)
		}
	}
	a.Deadline = now.Add(14 * time.Minute)
	if a.validate("afhp2-20261201-w02-postgresql-pg18", now) == nil {
		t.Fatal("admitted a source check during the retirement margin")
	}
	export := portable.Manifest{Tables: []portable.Table{{Kind: "node", Name: "Publisher"}, {Kind: "edge", Name: "PUBLISHES"}}}
	pg := p2PostgresConnector(export, "upsert", 18)
	if pg.Connection.File != p2PostgresReader ||
		pg.Vertices[0].Query != `SELECT * FROM "hs_p2_pg_upsert"."Publisher" ORDER BY source_key` ||
		pg.Edges[0].Query != `SELECT * FROM "hs_p2_pg_upsert"."PUBLISHES" ORDER BY source_key` {
		t.Fatal("source proof did not target the sealed, ordered upsert schema")
	}
}
