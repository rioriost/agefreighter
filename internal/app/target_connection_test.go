package app

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/rioriost/agefreighter/internal/config"
)

func TestTargetCredentialRefresher(t *testing.T) {
	initial := "postgresql://loader:old-token@localhost:5432/fixture?sslmode=verify-full"
	connection, err := pgx.ParseConfig(initial)
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "target.dsn")
	refresh := targetCredentialRefresher(config.SecretRef{File: file})
	for _, password := range []string{"renewed-token", "next-token"} {
		dsn := strings.Replace(initial, "old-token", password, 1)
		if err := os.WriteFile(file, []byte(dsn+"\n"), 0600); err != nil {
			t.Fatal(err)
		}
		tlsConfig := connection.TLSConfig
		if err := refresh(t.Context(), connection); err != nil {
			t.Fatal(err)
		}
		if connection.Password != password || connection.TLSConfig != tlsConfig {
			t.Fatal("password was not refreshed or TLS configuration changed")
		}
	}
	if hook := targetCredentialRefresher(config.SecretRef{Env: "TARGET_DSN"}); hook != nil {
		t.Fatal("environment credentials must retain their existing behavior")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := refresh(ctx, connection); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled refresh: %v", err)
	}
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	if err := refresh(t.Context(), connection); err == nil {
		t.Fatal("missing credential file accepted")
	}
}

func TestTargetCredentialRefresherRejectsIdentityChangesAndMalformedSecrets(t *testing.T) {
	initial := "postgresql://loader:old-token@localhost:5432/fixture?sslmode=verify-full"
	file := filepath.Join(t.TempDir(), "target.dsn")
	refresh := targetCredentialRefresher(config.SecretRef{File: file})
	for _, dsn := range []string{
		strings.Replace(initial, "localhost", "different-host", 1),
		strings.Replace(initial, "5432", "5433", 1),
		strings.Replace(initial, "loader", "other-user", 1),
		strings.Replace(initial, "/fixture", "/different-database", 1),
		"postgresql://loader:DO-NOT-LOG-ME@%invalid",
	} {
		connection, err := pgx.ParseConfig(initial)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte(dsn), 0600); err != nil {
			t.Fatal(err)
		}
		err = refresh(t.Context(), connection)
		if err == nil || strings.Contains(err.Error(), "DO-NOT-LOG-ME") ||
			connection.Password != "old-token" {
			t.Fatalf("unsafe rotation outcome: %v", err)
		}
	}
}

func horizonRenewalTLS(conn net.Conn, host string) (uint16, error) {
	wire, ok := conn.(*tls.Conn)
	if !ok {
		return 0, errors.New("client connection is not TLS")
	}
	state := wire.ConnectionState()
	if !state.HandshakeComplete || state.ServerName != host || len(state.VerifiedChains) == 0 ||
		(state.Version != tls.VersionTLS12 && state.Version != tls.VersionTLS13) {
		return 0, errors.New("client TLS did not verify the admitted writer")
	}
	return state.Version, nil
}

type horizonRenewalTimeline struct {
	InitialSession  time.Time  `json:"initialSessionAtUtc"`
	InitialExpiry   time.Time  `json:"initialExpiryUtc"`
	TokenObserved   time.Time  `json:"replacementObservedAtUtc"`
	TokenExpiry     time.Time  `json:"replacementExpiryUtc"`
	RenewedSession  time.Time  `json:"renewedSessionAtUtc"`
	InitialTLS      uint16     `json:"initialTlsVersion"`
	RenewedTLS      uint16     `json:"renewedTlsVersion"`
	InitialBackend  int32      `json:"initialBackendPid"`
	RenewedBackend  int32      `json:"renewedBackendPid"`
	WriteVerifiedAt *time.Time `json:"temporaryWriteVerifiedAtUtc,omitempty"`
}

func (timeline horizonRenewalTimeline) validate(cutoff time.Time, requireWrite bool) error {
	if timeline.InitialSession.IsZero() || !timeline.InitialSession.Before(timeline.InitialExpiry) ||
		timeline.TokenObserved.Before(timeline.InitialExpiry) || timeline.RenewedSession.Before(timeline.TokenObserved) ||
		!timeline.RenewedSession.Before(timeline.TokenExpiry) || !timeline.RenewedSession.Before(cutoff) {
		return errors.New("require a verified reconnect after original expiry and before replacement expiry and cutoff")
	}
	if timeline.InitialBackend <= 0 || timeline.RenewedBackend <= 0 || timeline.InitialBackend == timeline.RenewedBackend {
		return errors.New("require distinct PostgreSQL backends before and after the original expiry")
	}
	if requireWrite != (timeline.WriteVerifiedAt != nil) || (requireWrite &&
		(timeline.WriteVerifiedAt.Before(timeline.RenewedSession) || !timeline.WriteVerifiedAt.Before(timeline.TokenExpiry) ||
			!timeline.WriteVerifiedAt.Before(cutoff))) {
		return errors.New("temporary write evidence must match the admitted mode and follow the verified reconnect within the lease")
	}
	return nil
}

func verifyHorizonRenewalTemporaryWrite(ctx context.Context, conn *pgx.Conn) error {
	tx, err := conn.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadWrite})
	if err != nil {
		return errors.New("renewed session could not begin the temporary write transaction")
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, `CREATE TEMP TABLE af_renewal_probe (value integer NOT NULL) ON COMMIT PRESERVE ROWS`); err != nil {
		return errors.New("renewed session could not create the session-local temporary table")
	}
	if tag, err := tx.Exec(ctx, `INSERT INTO pg_temp.af_renewal_probe (value) VALUES (47)`); err != nil || tag.RowsAffected() != 1 {
		return errors.New("renewed session did not write the temporary row")
	}
	if err := tx.Commit(ctx); err != nil {
		return errors.New("renewed session did not commit the temporary row")
	}
	var value int
	if err := conn.QueryRow(ctx, `SELECT value FROM pg_temp.af_renewal_probe`).Scan(&value); err != nil || value != 47 {
		return errors.New("renewed session did not read back the committed temporary row")
	}
	return nil
}

func TestHorizonDBRenewalRequiresVerifiedClientTLS(t *testing.T) {
	server := httptest.NewTLSServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	defer server.Close()
	host := server.Certificate().DNSNames[0]
	config := server.Client().Transport.(*http.Transport).TLSClientConfig.Clone()
	config.ServerName = host
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	conn, err := tls.DialWithDialer(dialer, "tcp", server.Listener.Addr().String(), config)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := horizonRenewalTLS(conn, host); err != nil {
		t.Fatal(err)
	}
	if _, err := horizonRenewalTLS(conn, "different.example"); err == nil {
		t.Fatal("a client connection to a different writer was accepted")
	}
	config = config.Clone()
	config.InsecureSkipVerify = true // An encrypted but unauthenticated session must fail the probe.
	unverified, err := tls.DialWithDialer(dialer, "tcp", server.Listener.Addr().String(), config)
	if err != nil {
		t.Fatal(err)
	}
	defer unverified.Close()
	if _, err := horizonRenewalTLS(unverified, host); err == nil {
		t.Fatal("an encrypted client connection without verified chains was accepted")
	}
}

func TestHorizonDBRenewalRequiresAnOrderedExpiryCrossing(t *testing.T) {
	expiry := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	cutoff := expiry.Add(10 * time.Minute)
	observed := horizonRenewalTimeline{
		InitialSession: expiry.Add(-time.Minute), InitialExpiry: expiry, TokenObserved: expiry,
		TokenExpiry: expiry.Add(time.Hour), RenewedSession: expiry.Add(time.Second),
		InitialBackend: 10, RenewedBackend: 11,
	}
	if err := observed.validate(cutoff, false); err != nil {
		t.Fatal(err)
	}
	for _, invalid := range []horizonRenewalTimeline{
		{InitialSession: expiry, InitialExpiry: expiry, TokenObserved: expiry,
			TokenExpiry: observed.TokenExpiry, RenewedSession: observed.RenewedSession},
		{InitialSession: observed.InitialSession, InitialExpiry: expiry, TokenObserved: expiry.Add(-time.Nanosecond),
			TokenExpiry: observed.TokenExpiry, RenewedSession: observed.RenewedSession},
		{InitialSession: observed.InitialSession, InitialExpiry: expiry, TokenObserved: expiry.Add(time.Second),
			TokenExpiry: observed.TokenExpiry, RenewedSession: expiry},
		{InitialSession: observed.InitialSession, InitialExpiry: expiry, TokenObserved: expiry,
			TokenExpiry: observed.TokenExpiry, RenewedSession: cutoff},
	} {
		invalid.InitialBackend, invalid.RenewedBackend = 10, 11
		if err := invalid.validate(cutoff, false); err == nil {
			t.Fatal("an initial, reordered or late observation passed as timed reconnection")
		}
	}
}

func TestHorizonDBRenewalRequiresTheAdmittedWriteAfterANewConnection(t *testing.T) {
	expiry := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	timeline := horizonRenewalTimeline{
		InitialSession: expiry.Add(-time.Minute), InitialExpiry: expiry, TokenObserved: expiry,
		TokenExpiry: expiry.Add(10 * time.Minute), RenewedSession: expiry.Add(time.Second),
		InitialBackend: 10, RenewedBackend: 11,
	}
	cutoff := expiry.Add(5 * time.Minute)
	if err := timeline.validate(cutoff, true); err == nil {
		t.Fatal("read-only proof passed a write-enabled run")
	}
	valid := expiry.Add(2 * time.Second)
	timeline.WriteVerifiedAt = &valid
	if err := timeline.validate(cutoff, true); err != nil {
		t.Fatal(err)
	}
	if err := timeline.validate(cutoff, false); err == nil {
		t.Fatal("unexpected write passed a read-only admission")
	}
	for _, invalid := range []time.Time{expiry, cutoff, timeline.TokenExpiry} {
		timeline.WriteVerifiedAt = &invalid
		if err := timeline.validate(cutoff, true); err == nil {
			t.Fatal("write outside the renewed session or lease passed")
		}
	}
	timeline.WriteVerifiedAt = &valid
	timeline.RenewedBackend = timeline.InitialBackend
	if err := timeline.validate(cutoff, true); err == nil {
		t.Fatal("reused PostgreSQL backend passed as a fresh connection")
	}
}

func TestHorizonDBRenewalTemporaryWriteIsSessionLocalIntegration(t *testing.T) {
	dsn := os.Getenv("AGEFREIGHTER_RENEWAL_LOCAL_PG_DSN")
	if dsn == "" {
		t.Skip("requires a disposable local PostgreSQL instance")
	}
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil || !filepath.IsAbs(cfg.Host) || len(cfg.Fallbacks) != 0 {
		t.Fatal("require a local Unix socket for the temporary write rehearsal")
	}
	cfg.RuntimeParams["default_transaction_read_only"] = "on"
	connect := func() *pgx.Conn {
		t.Helper()
		conn, err := pgx.ConnectConfig(t.Context(), cfg)
		if err != nil {
			t.Fatal("could not connect to the disposable PostgreSQL instance")
		}
		t.Cleanup(func() { conn.Close(context.Background()) })
		return conn
	}
	first := connect()
	if err := verifyHorizonRenewalTemporaryWrite(t.Context(), first); err != nil {
		t.Fatal(err)
	}
	var readOnly, absent bool
	if err := first.QueryRow(t.Context(), `SELECT current_setting('transaction_read_only') = 'on'`).Scan(&readOnly); err != nil || !readOnly {
		t.Fatal("the temporary write changed the session's default read-only mode")
	}
	if err := connect().QueryRow(t.Context(), `SELECT to_regclass('af_renewal_probe') IS NULL`).Scan(&absent); err != nil || !absent {
		t.Fatal("another PostgreSQL session can see the temporary probe table")
	}
}

func TestHorizonDBP1ManagedIdentityRenewalIntegration(t *testing.T) {
	if os.Getenv("AGEFREIGHTER_REQUIRE_HORIZON_P1_REFRESH") != "1" {
		t.Skip("requires an independently leased HorizonDB qualification writer and Azure runner identity")
	}
	host := os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_HOST")
	user := os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_USER")
	clientID := os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_CLIENT_ID")
	writeProbe := os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_TEMPORARY_WRITE")
	if writeProbe != "" && writeProbe != "1" {
		t.Fatal("temporary write requires explicit admission")
	}
	writer := regexp.MustCompile(`^afhs-20261118-pg17\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`)
	deadline, err := time.Parse(time.RFC3339, os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_DEADLINE_UTC"))
	if !writer.MatchString(host) || user != "afhs-20261118-p1-csv" ||
		!regexp.MustCompile(`^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$`).MatchString(clientID) || err != nil ||
		time.Until(deadline) <= 5*time.Minute || time.Until(deadline) > 2*time.Hour {
		t.Fatal("require the admitted qualification writer, runner identity and bounded deadline")
	}
	expectedExpiry, err := time.Parse(time.RFC3339, os.Getenv("AGEFREIGHTER_HORIZON_P1_REFRESH_INITIAL_EXPIRY_UTC"))
	if err != nil || time.Until(expectedExpiry) < 2*time.Minute || !expectedExpiry.Add(4*time.Minute).Before(deadline) {
		t.Fatal("the independently observed first expiry must be within the read-only window")
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline.Add(-time.Minute))
	defer cancel()
	identity, err := azidentity.NewManagedIdentityCredential(&azidentity.ManagedIdentityCredentialOptions{
		ID: azidentity.ClientID(clientID),
	})
	if err != nil {
		t.Fatal("Azure managed identity unavailable")
	}
	getToken := func() (azcore.AccessToken, error) {
		requestCtx, stop := context.WithTimeout(ctx, 30*time.Second)
		defer stop()
		return identity.GetToken(requestCtx, policy.TokenRequestOptions{
			Scopes: []string{"https://ossrdbms-aad.database.windows.net/.default"},
		})
	}
	initial, err := getToken()
	if err != nil || initial.Token == "" || !initial.ExpiresOn.Equal(expectedExpiry) {
		t.Fatal("managed identity did not return the credential with the independently observed first expiry")
	}
	mounts, mountsErr := os.ReadFile("/proc/mounts")
	swaps, swapsErr := os.ReadFile("/proc/swaps")
	if mountsErr != nil || swapsErr != nil || !strings.Contains("\n"+string(mounts), "\ntmpfs /dev/shm tmpfs ") ||
		strings.Contains(strings.TrimSpace(string(swaps)), "\n") {
		t.Fatal("require a tmpfs credential path with swap disabled")
	}
	dir, err := os.MkdirTemp("/dev/shm", "agefreighter-p1-renewal-")
	if err != nil {
		t.Fatal("could not create a private in-memory credential directory")
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			t.Error(err)
		}
	})
	path := filepath.Join(dir, "target.dsn")
	dsn := func(token azcore.AccessToken) string {
		u := url.URL{Scheme: "postgresql", Host: net.JoinHostPort(host, "5432"), Path: "/postgres",
			User: url.UserPassword(user, token.Token), RawQuery: "sslmode=verify-full&default_transaction_read_only=on"}
		return u.String()
	}
	cfg, err := pgxpool.ParseConfig(dsn(initial))
	if err != nil {
		t.Fatal("could not configure the verified-TLS pool")
	}
	if err := os.WriteFile(path, []byte(dsn(initial)), 0600); err != nil {
		t.Fatal("could not create the private connection file")
	}
	var renewedPassword atomic.Pointer[string]
	refresh := targetCredentialRefresher(config.SecretRef{File: path})
	cfg.MaxConns = 1
	cfg.BeforeConnect = func(ctx context.Context, conn *pgx.ConnConfig) error {
		if err := refresh(ctx, conn); err != nil {
			return err
		}
		if expected := renewedPassword.Load(); expected != nil && conn.Password != *expected {
			return errors.New("pool did not read the replacement password from the connection file")
		}
		return nil
	}
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal("could not open the HorizonDB connection pool")
	}
	defer pool.Close()
	type sampleResult struct {
		client     *pgx.Conn
		backendPID int32
		tlsVersion uint16
		at         time.Time
	}
	sample := func(stage string, withConnection func(context.Context, sampleResult)) sampleResult {
		queryCtx, stop := context.WithTimeout(ctx, 30*time.Second)
		defer stop()
		pooled, err := pool.Acquire(queryCtx)
		if err != nil {
			t.Fatalf("%s session could not open a client connection", stage)
		}
		defer pooled.Release()
		result := sampleResult{client: pooled.Conn()}
		result.tlsVersion, err = horizonRenewalTLS(result.client.PgConn().Conn(), host)
		if err != nil {
			t.Fatalf("%s session: %v", stage, err)
		}
		var major, role, database string
		var primary, readOnly bool
		err = result.client.QueryRow(queryCtx, `SELECT pg_backend_pid(),
					(current_setting('server_version_num')::integer / 10000)::text, current_user, current_database(),
					NOT pg_is_in_recovery(), current_setting('transaction_read_only') = 'on'`).
			Scan(&result.backendPID, &major, &role, &database, &primary, &readOnly)
		if err != nil || result.backendPID <= 0 || !primary || !readOnly || role != user || major != "17" || database != "postgres" {
			t.Fatalf("%s session did not establish the expected verified-TLS, read-only writer identity", stage)
		}
		result.at = time.Now().UTC()
		if withConnection != nil {
			withConnection(queryCtx, result)
		}
		return result
	}
	first := sample("initial", nil)
	if !first.at.Before(initial.ExpiresOn) {
		t.Fatal("initial read did not finish before the original credential expired")
	}
	t.Logf("initial PostgreSQL 17 session established; token expires %s UTC", initial.ExpiresOn.UTC().Format(time.RFC3339))

	timer := time.NewTimer(time.Until(initial.ExpiresOn))
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
		t.Fatal("lease ended before the initial credential expired")
	}
	var replacement azcore.AccessToken
	var observed time.Time
	for attempt := 0; attempt < 4; attempt++ {
		replacement, err = getToken()
		observed = time.Now().UTC()
		if err == nil && replacement.Token != "" && replacement.Token != initial.Token &&
			!observed.Before(initial.ExpiresOn) && replacement.ExpiresOn.After(initial.ExpiresOn) &&
			replacement.ExpiresOn.Sub(observed) >= time.Minute {
			break
		}
		if attempt == 3 {
			t.Fatal("managed identity did not return a distinct unexpired token after the original credential expired")
		}
		timer.Reset(15 * time.Second)
		select {
		case <-timer.C:
		case <-ctx.Done():
			t.Fatal("lease ended before a fresh credential was issued")
		}
	}
	next := filepath.Join(dir, "next.dsn")
	if err := os.WriteFile(next, []byte(dsn(replacement)), 0600); err != nil {
		t.Fatal("could not stage the rotated connection file")
	}
	if err := os.Rename(next, path); err != nil {
		t.Fatal("could not atomically rotate the private connection file")
	}
	renewedPassword.Store(&replacement.Token)
	pool.Reset()
	var written *time.Time
	renewed := sample("renewed", func(queryCtx context.Context, result sampleResult) {
		if result.client == first.client || result.backendPID == first.backendPID {
			t.Fatal("expected a new client connection and PostgreSQL backend after pool reset")
		}
		if writeProbe != "1" {
			return
		}
		writeCtx, stop := context.WithDeadline(queryCtx, replacement.ExpiresOn)
		defer stop()
		if err := verifyHorizonRenewalTemporaryWrite(writeCtx, result.client); err != nil {
			t.Fatal(err)
		}
		at := time.Now().UTC()
		written = &at
	})
	timeline := horizonRenewalTimeline{
		InitialSession: first.at, InitialExpiry: initial.ExpiresOn.UTC(), TokenObserved: observed,
		TokenExpiry: replacement.ExpiresOn.UTC(), RenewedSession: renewed.at,
		InitialTLS: first.tlsVersion, RenewedTLS: renewed.tlsVersion,
		InitialBackend: first.backendPID, RenewedBackend: renewed.backendPID, WriteVerifiedAt: written,
	}
	if err := timeline.validate(deadline.Add(-time.Minute), writeProbe == "1"); err != nil {
		t.Fatal(err)
	}
	proof, err := json.Marshal(timeline)
	if err != nil {
		t.Fatal("could not encode the secret-free renewal timeline")
	}
	t.Logf("P1_RENEWAL_TIMELINE %s", proof)
	t.Logf("fresh pooled connection verified after initial credential expiration; replacement expires %s",
		replacement.ExpiresOn.UTC().Format(time.RFC3339))
}
