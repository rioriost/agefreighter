// horizon-writer-probe checks a provisioned P2 writer without changing the database.
package main

import (
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"
	"github.com/jackc/pgx/v5"
)

const (
	audience       = "https://ossrdbms-aad.database.windows.net"
	minimumRunway  = 12*time.Hour + 17*time.Minute
	neo4j44Runway  = 9*time.Hour + 48*time.Minute
	neo4j44Wave    = "20261202-w01"
	credentialTail = 5 * time.Minute
)

var (
	wavePattern = regexp.MustCompile(`^[0-9]{8}-w(?:0[1-9]|[1-9][0-9])$`)
	uuidPattern = regexp.MustCompile(`^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$`)
	agePattern  = regexp.MustCompile(`^1\.8\.[0-9]+$`)
)

type admission struct {
	host, role, database, client, principal, tenant string
	major                                           int
	deadline                                        time.Time
	minimum                                         time.Duration
	privateIP                                       netip.Addr
}

func admit(args []string, wave, worker string, now time.Time) (admission, error) {
	return admitWriter(args, wave, worker, "postgresql", now, minimumRunway)
}

func admitNeo4j44(args []string, worker string, now time.Time) (admission, error) {
	if len(args) != 7 {
		return admission{}, errors.New("require the direct Neo4j clean writer private address")
	}
	a, err := admitWriter(args[:6], neo4j44Wave, worker, "neo4j44", now, neo4j44Runway)
	if err != nil {
		return admission{}, err
	}
	ip, err := netip.ParseAddr(args[6])
	if err != nil || !netip.MustParsePrefix("10.86.1.0/24").Contains(ip) || ip.As4()[3] < 4 || ip.As4()[3] == 255 {
		return admission{}, errors.New("writer must be in the exact private endpoint subnet")
	}
	a.privateIP = ip
	return a, nil
}

func admitWriter(args []string, wave, worker, source string, now time.Time, minimum time.Duration) (admission, error) {
	if len(args) != 6 || !wavePattern.MatchString(wave) {
		return admission{}, errors.New("require the exact writer host, major, Entra IDs and lease")
	}
	_, dateErr := time.Parse("20060102", wave[:8])
	host, major, client, principal, tenant := args[0], args[1], args[2], args[3], args[4]
	role := "afhp2-" + wave + "-" + source + "-pg" + major
	if dateErr != nil || (major != "17" && major != "18") || worker != role ||
		!regexp.MustCompile(`^`+regexp.QuoteMeta(role)+`\.rw\.[a-z0-9]+\.japaneast\.horizondb\.azure\.com$`).MatchString(host) ||
		!uuidPattern.MatchString(client) || !uuidPattern.MatchString(principal) || !uuidPattern.MatchString(tenant) {
		return admission{}, errors.New("writer or Entra identity escaped the lane")
	}
	cutoff, err := time.Parse(time.RFC3339, args[5])
	if left := cutoff.Sub(now); err != nil || left < minimum || left > 16*time.Hour {
		return admission{}, errors.New("writer probe cannot fit in the original clean lease")
	}
	n, _ := strconv.Atoi(major)
	return admission{
		host: host, major: n, client: client, principal: principal, tenant: tenant, role: role,
		database: "hs_p2_" + strings.ReplaceAll(wave, "-", "_") + "_" + source + "_pg" + major,
		deadline: cutoff, minimum: minimum,
	}, nil
}

func tokenExpiry(token azcore.AccessToken, a admission) (time.Time, error) {
	var claims struct {
		Expiry   int64  `json:"exp"`
		Client   string `json:"appid"`
		AZP      string `json:"azp"`
		ObjectID string `json:"oid"`
		Tenant   string `json:"tid"`
		Audience string `json:"aud"`
	}
	failure := errors.New("managed identity token does not match the admitted PostgreSQL principal, audience or lease")
	parts := strings.Split(token.Token, ".")
	if len(parts) != 3 {
		return time.Time{}, failure
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil || json.Unmarshal(raw, &claims) != nil ||
		(claims.Client != a.client && claims.AZP != a.client) || claims.ObjectID != a.principal ||
		claims.Tenant != a.tenant || strings.TrimSuffix(claims.Audience, "/") != audience {
		return time.Time{}, failure
	}
	expires := time.Unix(claims.Expiry, 0)
	if token.ExpiresOn.Before(expires) {
		expires = token.ExpiresOn
	}
	if expires.Before(a.deadline.Add(credentialTail)) {
		return time.Time{}, failure
	}
	return expires.UTC(), nil
}

func probe(a admission) error {
	ctx, cancel := context.WithTimeout(context.Background(), 35*time.Second)
	defer cancel()
	cred, err := azidentity.NewManagedIdentityCredential(&azidentity.ManagedIdentityCredentialOptions{
		ID: azidentity.ClientID(a.client),
	})
	if err != nil {
		return errors.New("cannot initialize admitted managed identity")
	}
	token, err := cred.GetToken(ctx, policy.TokenRequestOptions{Scopes: []string{audience + "/.default"}})
	if err != nil {
		return errors.New("cannot acquire the admitted managed identity credential")
	}
	expires, err := tokenExpiry(token, a)
	if err != nil {
		return err
	}

	dsn := url.URL{Scheme: "postgresql", Host: a.host + ":5432", Path: "/postgres",
		User: url.UserPassword(a.role, token.Token), RawQuery: "sslmode=verify-full&default_transaction_read_only=on"}
	connConfig, err := pgx.ParseConfig(dsn.String())
	if err != nil {
		return errors.New("cannot parse the admitted writer TLS configuration")
	}
	if a.privateIP.IsValid() {
		connConfig.LookupFunc = func(_ context.Context, host string) ([]string, error) {
			if host != a.host {
				return nil, errors.New("refusing to resolve a different writer")
			}
			return []string{a.privateIP.String()}, nil
		}
	}
	conn, err := pgx.ConnectConfig(ctx, connConfig)
	if err != nil {
		return errors.New("writer verify-full connection with managed identity failed")
	}
	defer conn.Close(ctx)
	wire, ok := conn.PgConn().Conn().(*tls.Conn)
	if !ok {
		return errors.New("writer connection was not TLS")
	}
	if a.privateIP.IsValid() {
		remote, _, err := net.SplitHostPort(wire.RemoteAddr().String())
		if err != nil || remote != a.privateIP.String() {
			return errors.New("writer TLS connection did not reach the admitted private endpoint")
		}
	}
	tlsState := wire.ConnectionState()
	if !tlsState.HandshakeComplete || tlsState.ServerName != a.host || len(tlsState.VerifiedChains) == 0 ||
		(tlsState.Version != tls.VersionTLS12 && tlsState.Version != tls.VersionTLS13) {
		return errors.New("writer hostname or certificate did not verify")
	}
	var version, age string
	var contract bool
	err = conn.QueryRow(ctx, `
		SELECT current_setting('server_version'), COALESCE((SELECT default_version
			FROM pg_available_extensions WHERE name = 'age'), ''),
			current_setting('server_version_num')::integer / 10000 = $1
			AND current_user = $2 AND current_database() = 'postgres' AND NOT pg_is_in_recovery()
			AND 'age' = ANY(string_to_array(replace(current_setting('azure.extensions'), ' ', ''), ','))
			AND 'age' = ANY(string_to_array(replace(setting, ' ', ''), ','))
			AND NOT pending_restart AND NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = $3)
		FROM pg_settings WHERE name = 'shared_preload_libraries'`,
		a.major, a.role, a.database).Scan(&version, &age, &contract)
	if err != nil || !contract || !agePattern.MatchString(age) {
		return errors.New("writer major, role, fresh target, AGE 1.8 or preload contract did not pass")
	}
	if time.Until(a.deadline) < a.minimum {
		return errors.New("writer proof arrived outside the clean-admission window")
	}
	marker := "P2_POSTGRESQL_WRITER_SQL "
	proof := map[string]any{
		"host": a.host, "version": version, "age": age, "identityClientId": a.client,
		"identityPrincipalId": a.principal, "tenantId": a.tenant, "tlsVersion": tlsState.Version,
		"tokenExpiresAtUtc": expires, "writerTlsVerified": true,
	}
	if a.privateIP.IsValid() {
		marker = "P2_NEO4J44_WRITER_SQL "
		proof["writerPrivateIPv4"] = a.privateIP.String()
	}
	data, err := json.Marshal(proof)
	if err != nil {
		return err
	}
	_, err = fmt.Println(marker + string(data))
	return err
}

func run() error {
	if os.Geteuid() != 0 {
		return errors.New("require the admitted root-run P2 loader")
	}
	host, err := os.Hostname()
	if err != nil {
		return err
	}
	args := os.Args[1:]
	var a admission
	if len(args) > 0 && args[0] == "--neo4j44-private" {
		a, err = admitNeo4j44(args[1:], host, time.Now())
	} else {
		a, err = admit(args, os.Getenv("P2_POSTGRESQL_WAVE_ID"), host, time.Now())
	}
	if err != nil {
		return err
	}
	return probe(a)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
