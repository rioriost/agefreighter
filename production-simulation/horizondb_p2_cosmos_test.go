//go:build linux || darwin

package simulation_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/cloud"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	azruntime "github.com/Azure/azure-sdk-for-go/sdk/azcore/runtime"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"
	"github.com/Azure/azure-sdk-for-go/sdk/data/azcosmos"
	"github.com/rioriost/agefreighter/internal/source/cosmos"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

const (
	p2CosmosAdmissionEnv       = "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_ADMISSION"
	p2CosmosCanaryAdmissionEnv = "AGEFREIGHTER_HORIZON_P2_COSMOS_CANARY_ADMISSION"
	p2CosmosPhaseEnv           = "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_PHASE"
	p2CosmosBeforeSHAEnv       = "AGEFREIGHTER_HORIZON_P2_COSMOS_SOURCE_BEFORE_SHA256"
	p2CosmosStagingDir         = p2CSVEvidenceDir + "/cosmos-staging"
	p2CosmosRangeRows          = 100_000
	p2CosmosAudience           = "https://cosmos.azure.com"
	p2CosmosAudienceAppID      = "a232010e-820c-4083-83bb-3ace5fc29d0b"
	p2CosmosCanaryPrefix       = "afhp2canary"
	p2CosmosCanaryRoot         = "bb39f90a72c6265b41886ccc467649708e1ea2ad7a1e201e1164b84730b920f7"
)

var (
	p2CosmosAccountName = regexp.MustCompile(`^afhp2[a-z0-9]{1,39}$`)
	p2CosmosVNet        = netip.MustParsePrefix("10.86.0.0/16")
)

type p2CosmosAdmission struct {
	Wave         string    `json:"waveId"`
	SourceWave   string    `json:"sourceWaveId,omitempty"`
	Source       string    `json:"source"`
	Major        int       `json:"postgresqlMajor"`
	Lease        string    `json:"leaseId"`
	Starts       time.Time `json:"startedAtUtc"`
	Deadline     time.Time `json:"deadlineUtc"`
	Subscription string    `json:"subscriptionId"`
	Tenant       string    `json:"tenantId"`
	Reader       string    `json:"readerPrincipalId"`
	Account      string    `json:"account"`
	PrivateIP    string    `json:"privateEndpointIPv4"`
	RegionalIP   string    `json:"japanEastPrivateEndpointIPv4"`
	Guard        string    `json:"guardConfigSha256"`
	Seed         string    `json:"seedReadbackSha256"`
	Executable   string    `json:"executableSha256"`
	MaxSeconds   int       `json:"maxScanSeconds"`
	MaxRU        float64   `json:"maxScanRequestUnits"`
}

func (a p2CosmosAdmission) lane() string {
	return fmt.Sprintf("%s-%s-pg%d", a.Wave, a.Source, a.Major)
}

func (a p2CosmosAdmission) sourceWave() string {
	if a.SourceWave != "" {
		return a.SourceWave
	}
	return a.Wave
}

func (a p2CosmosAdmission) accountResource() string {
	return "/subscriptions/" + a.Subscription + "/resourceGroups/rg-agefreighter-horizon-p2-" +
		a.sourceWave() + "-" + a.Source + "-source/providers/Microsoft.DocumentDB/databaseAccounts/" + a.Account
}

func (a p2CosmosAdmission) workerResource() string {
	return "/subscriptions/" + a.Subscription + "/resourceGroups/rg-agefreighter-horizon-p2-" +
		a.lane() + "/providers/Microsoft.Compute/virtualMachines/afhp2-" + a.lane()
}

func (a p2CosmosAdmission) dnsName() string { return a.Account + ".documents.azure.com" }

func (a p2CosmosAdmission) endpoints() map[string]string {
	return map[string]string{a.dnsName(): a.PrivateIP, a.Account + "-japaneast.documents.azure.com": a.RegionalIP}
}

func (a p2CosmosAdmission) cutoff() time.Time {
	return a.Deadline.Add(-p2PostgresEvidenceMargin - p2PostgresRetirementMargin)
}

func (a p2CosmosAdmission) validatePurpose(canary bool) error {
	if strings.HasPrefix(a.Account, p2CosmosCanaryPrefix) != canary {
		return errors.New("Cosmos account does not match the canary or full P2 purpose")
	}
	if canary && a.MaxSeconds > 4*60 {
		return errors.New("Cosmos canary must finish in at most four minutes")
	}
	return nil
}

func (a p2CosmosAdmission) scanDeadline(host string, now time.Time) (time.Time, error) {
	addr, err := netip.ParseAddr(a.PrivateIP)
	region, regionErr := netip.ParseAddr(a.RegionalIP)
	if !p1IsCosmos(a.Source) || (a.Major != 17 && a.Major != 18) ||
		!p2PostgresWavePattern.MatchString(a.Wave) || host != "afhp2-"+a.lane() ||
		!p1UUIDPattern.MatchString(a.Subscription) || !p1UUIDPattern.MatchString(a.Tenant) ||
		!p1UUIDPattern.MatchString(a.Reader) || !p1UUIDPattern.MatchString(a.Lease) ||
		!p1SHA.MatchString(a.Guard) || !p1SHA.MatchString(a.Seed) || !p1SHA.MatchString(a.Executable) ||
		!p2CosmosAccountName.MatchString(a.Account) || err != nil || !p2CosmosVNet.Contains(addr) ||
		regionErr != nil || !p2CosmosVNet.Contains(region) || region == addr {
		return time.Time{}, errors.New("require the independently admitted P2 Cosmos worker, source, and private endpoint")
	}
	if _, err := time.Parse("20060102", a.Wave[:8]); err != nil {
		return time.Time{}, errors.New("invalid P2 Cosmos wave date")
	}
	if a.SourceWave != "" {
		if !p2PostgresWavePattern.MatchString(a.SourceWave) {
			return time.Time{}, errors.New("invalid P2 Cosmos source wave")
		}
		if _, err := time.Parse("20060102", a.SourceWave[:8]); err != nil {
			return time.Time{}, errors.New("invalid P2 Cosmos source wave date")
		}
	}
	if a.MaxSeconds < 1 || a.MaxSeconds > 24*60*60 || a.MaxRU <= 0 || math.IsNaN(a.MaxRU) || math.IsInf(a.MaxRU, 0) {
		return time.Time{}, errors.New("require finite, positive P2 Cosmos scan limits")
	}
	stop := now.Add(time.Duration(a.MaxSeconds) * time.Second)
	if a.Starts.IsZero() || a.Deadline.After(a.Starts.Add(24*time.Hour)) || now.Before(a.Starts) || stop.After(a.cutoff()) {
		return time.Time{}, errors.New("P2 Cosmos scan window would consume the lease evidence or retirement reserve")
	}
	return stop, nil
}

type p2CosmosCollection struct {
	ResourceID string `json:"rid"`
	ETag       string `json:"etag"`
}

type p2CosmosSeedReadback struct {
	Lease          string                        `json:"leaseId"`
	Account        string                        `json:"accountResourceId"`
	DatabaseRID    string                        `json:"databaseRid"`
	Seeder         string                        `json:"seederPrincipalId"`
	Reader         string                        `json:"readerPrincipalId"`
	SeedReceipt    string                        `json:"seedReceiptSha256"`
	AccessReadback string                        `json:"accessReadbackSha256"`
	ReadOnlyAt     time.Time                     `json:"readOnlyVerifiedAtUtc"`
	Containers     map[string]p2CosmosCollection `json:"containers"`
}

func (r p2CosmosSeedReadback) validate(a p2CosmosAdmission, now time.Time) error {
	if r.Lease != a.Lease || r.Account != a.accountResource() || r.DatabaseRID == "" ||
		r.Reader != a.Reader || !p1UUIDPattern.MatchString(r.Seeder) || r.Seeder == r.Reader ||
		!p1SHA.MatchString(r.SeedReceipt) || !p1SHA.MatchString(r.AccessReadback) ||
		r.ReadOnlyAt.Before(a.Starts) || r.ReadOnlyAt.After(now) || len(r.Containers) != len(p1FixtureOrder) {
		return errors.New("Cosmos seed and read-only access evidence do not bind the same account, lease and distinct principals")
	}
	seen := map[string]bool{}
	for _, name := range p1FixtureOrder {
		c := r.Containers[name]
		if c.ResourceID == "" || c.ETag == "" || seen[c.ResourceID] {
			return errors.New("Cosmos seed readback lacks distinct container identities")
		}
		seen[c.ResourceID] = true
	}
	return nil
}

func p2CosmosVerifyCollection(name string, p *azcosmos.ContainerProperties, expected p2CosmosCollection) error {
	if p == nil || p.ID != name || p.ResourceID != expected.ResourceID || p.ETag == nil || string(*p.ETag) != expected.ETag ||
		p.DefaultTimeToLive != nil || p.PartitionKeyDefinition.Kind != azcosmos.PartitionKeyKindHash ||
		!slices.Equal(p.PartitionKeyDefinition.Paths, []string{"/partitionKey"}) {
		return fmt.Errorf("Cosmos %s container identity, TTL or partition key differs from the frozen source contract", name)
	}
	index := p.IndexingPolicy
	if index == nil || !index.Automatic || !strings.EqualFold(string(index.IndexingMode), string(azcosmos.IndexingModeConsistent)) ||
		len(index.IncludedPaths) != 1 || index.IncludedPaths[0].Path != "/*" {
		return fmt.Errorf("Cosmos %s container must use the automatic consistent default index", name)
	}
	for _, path := range index.ExcludedPaths {
		if path.Path != `/"_etag"/?` {
			return fmt.Errorf("Cosmos %s container has unexpected index exclusions", name)
		}
	}
	return nil
}

type p2CosmosCredential struct {
	identity azcore.TokenCredential
	a        p2CosmosAdmission
}

func (c p2CosmosCredential) GetToken(ctx context.Context, options policy.TokenRequestOptions) (azcore.AccessToken, error) {
	token, err := c.identity.GetToken(ctx, options)
	if err != nil {
		return azcore.AccessToken{}, errors.New("Cosmos reader could not authenticate using the VM system identity")
	}
	if err := p2CosmosTokenBinding(token, c.a, time.Now()); err != nil {
		return azcore.AccessToken{}, err
	}
	return token, nil
}

func p2CosmosTokenBinding(token azcore.AccessToken, a p2CosmosAdmission, now time.Time) error {
	mismatch := errors.New("Cosmos token does not identify the admitted VM reader, tenant and data plane")
	parts := strings.Split(token.Token, ".")
	if len(token.Token) > 32*1024 || len(parts) != 3 || !token.ExpiresOn.After(now) {
		return mismatch
	}
	body, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return mismatch
	}
	var claims struct {
		Reader string `json:"oid"`
		Tenant string `json:"tid"`
		VM     string `json:"xms_mirid"`
		Aud    string `json:"aud"`
	}
	// Cosmos validates the token; the harness checks only its routing claims.
	if err := json.Unmarshal(body, &claims); err != nil {
		return mismatch
	}
	aud := strings.TrimSuffix(claims.Aud, "/")
	if claims.Reader != a.Reader || claims.Tenant != a.Tenant ||
		!strings.EqualFold(claims.VM, a.workerResource()) ||
		(aud != p2CosmosAudience && !strings.EqualFold(aud, p2CosmosAudienceAppID)) {
		return mismatch
	}
	return nil
}

type p2CosmosThrottle struct{ count atomic.Int64 }

func (p *p2CosmosThrottle) Do(req *policy.Request) (*http.Response, error) {
	resp, err := req.Next()
	if resp != nil && resp.StatusCode == http.StatusTooManyRequests {
		p.count.Add(1)
	}
	return resp, err
}

type p2CosmosReader struct {
	db          *azcosmos.DatabaseClient
	throttle    *p2CosmosThrottle
	maxPageSize int32
}

func (r p2CosmosReader) ThrottledRequests() int64 { return r.throttle.count.Load() }

func (r p2CosmosReader) NewQueryPager(container, query string, params []cosmos.Parameter, opts cosmos.QueryOptions) (cosmos.Pager, error) {
	c, err := r.db.NewContainer(container)
	if err != nil {
		return nil, err
	}
	p := make([]azcosmos.QueryParameter, len(params))
	for i, param := range params {
		p[i] = azcosmos.QueryParameter{Name: param.Name, Value: param.Value}
	}
	if r.maxPageSize > 0 && (opts.PageSizeHint <= 0 || opts.PageSizeHint > r.maxPageSize) {
		opts.PageSizeHint = r.maxPageSize
	}
	q := &azcosmos.QueryOptions{QueryParameters: p, PageSizeHint: opts.PageSizeHint,
		ResponseContinuationTokenLimitInKB: opts.ContinuationTokenLimitKB}
	if opts.HasContinuationToken {
		q.ContinuationToken = &opts.ContinuationToken
	}
	return p2CosmosPager{c.NewQueryItemsPager(query, azcosmos.NewPartitionKey(), q)}, nil
}

type p2CosmosPager struct {
	*azruntime.Pager[azcosmos.QueryItemsResponse]
}

func (p p2CosmosPager) NextPage(ctx context.Context) (cosmos.Page, error) {
	page, err := p.Pager.NextPage(ctx)
	if err != nil {
		return cosmos.Page{}, err
	}
	result := cosmos.Page{Items: page.Items, RequestCharge: float64(page.RequestCharge),
		FailedRequestCount: page.Diagnostics.FailedRequestCount()}
	if page.ContinuationToken != nil {
		result.HasContinuation, result.ContinuationToken = true, *page.ContinuationToken
	}
	return result, nil
}

type p2CosmosTransport struct {
	endpoints map[string]string
	http      *http.Client
}

func (t p2CosmosTransport) Do(req *http.Request) (*http.Response, error) {
	if _, ok := t.endpoints[req.URL.Hostname()]; !ok || req.URL.Scheme != "https" || req.URL.User != nil ||
		(req.URL.Port() != "" && req.URL.Port() != "443") || (req.Host != "" && req.Host != req.URL.Host) {
		return nil, errors.New("Cosmos request escaped the admitted HTTPS endpoint")
	}
	if req.Method == http.MethodPost && req.Header.Get("Content-Type") == "application/query+json" &&
		strings.EqualFold(req.Header.Get("x-ms-documentdb-query"), "true") {
		for _, name := range p1FixtureOrder {
			if req.URL.Path == "/dbs/"+p1CosmosDatabase+"/colls/"+name+"/docs" {
				return t.http.Do(req)
			}
		}
	}
	if req.Method != http.MethodGet {
		return nil, errors.New("P2 Cosmos source transport permits only reads and queries on the fixture containers")
	}
	return t.http.Do(req)
}

func p2CosmosOpenReader(ctx context.Context, a p2CosmosAdmission) (p2CosmosReader, func(), error) {
	endpoints := a.endpoints()
	if err := p2CosmosResolvePrivate(ctx, endpoints); err != nil {
		return p2CosmosReader{}, nil, err
	}
	noRedirect := func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	dialer := &net.Dialer{Timeout: 20 * time.Second, KeepAlive: 30 * time.Second}
	transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		host, port, err := net.SplitHostPort(address)
		ip, ok := endpoints[host]
		if err != nil || port != "443" || !ok {
			return nil, errors.New("refused a dial outside the Cosmos source endpoint")
		}
		return dialer.DialContext(ctx, network, net.JoinHostPort(ip, "443"))
	}
	imds := http.DefaultTransport.(*http.Transport).Clone()
	imds.Proxy = nil
	identity, err := azidentity.NewManagedIdentityCredential(&azidentity.ManagedIdentityCredentialOptions{
		ClientOptions: azcore.ClientOptions{Transport: &http.Client{Transport: imds, CheckRedirect: noRedirect}},
	})
	if err != nil {
		imds.CloseIdleConnections()
		return p2CosmosReader{}, nil, errors.New("cannot initialize the Cosmos VM system identity")
	}
	r, closeClient, err := p2CosmosSDKReader(a, identity, p2CosmosTransport{endpoints: endpoints,
		http: &http.Client{Transport: transport, CheckRedirect: noRedirect}})
	if err != nil {
		imds.CloseIdleConnections()
		transport.CloseIdleConnections()
		return p2CosmosReader{}, nil, err
	}
	return r, func() {
		closeClient()
		transport.CloseIdleConnections()
		imds.CloseIdleConnections()
	}, nil
}

func p2CosmosResolvePrivate(ctx context.Context, endpoints map[string]string) error {
	for host, raw := range endpoints {
		addresses, err := net.DefaultResolver.LookupNetIP(ctx, "ip", host)
		expected := netip.MustParseAddr(raw)
		if err != nil || len(addresses) == 0 || slices.ContainsFunc(addresses, func(ip netip.Addr) bool { return ip.Unmap() != expected }) {
			return fmt.Errorf("Cosmos DNS for %s does not point exclusively to the admitted private endpoint", host)
		}
	}
	return nil
}

func p2CosmosSDKReader(a p2CosmosAdmission, identity azcore.TokenCredential, transport policy.Transporter) (p2CosmosReader, func(), error) {
	throttle := &p2CosmosThrottle{}
	client, err := azcosmos.NewClient("https://"+a.dnsName()+":443/", p2CosmosCredential{identity: identity, a: a}, &azcosmos.ClientOptions{
		PreferredRegions: []string{"Japan East"},
		ClientOptions: azcore.ClientOptions{
			Cloud: cloud.Configuration{Services: map[cloud.ServiceName]cloud.ServiceConfiguration{
				azcosmos.ServiceName: {Audience: p2CosmosAudience},
			}},
			Transport:        transport,
			PerRetryPolicies: []policy.Policy{throttle},
		},
	})
	if err != nil {
		return p2CosmosReader{}, nil, err
	}
	db, err := client.NewDatabase(p1CosmosDatabase)
	if err != nil {
		client.Close()
		return p2CosmosReader{}, nil, err
	}
	return p2CosmosReader{db: db, throttle: throttle}, client.Close, nil
}

func (r p2CosmosReader) verify(ctx context.Context, seed p2CosmosSeedReadback, remaining *float64) error {
	charge := func(ru float32) error {
		value := float64(ru)
		if value < 0 || math.IsNaN(value) || math.IsInf(value, 0) || value > *remaining {
			return errors.New("Cosmos metadata read exhausted the approved request-unit budget")
		}
		*remaining -= value
		return nil
	}
	if *remaining <= 0 {
		return errors.New("no budget for Cosmos metadata verification")
	}
	db, err := r.db.Read(ctx, nil)
	if err != nil || db.DatabaseProperties == nil || db.DatabaseProperties.ID != p1CosmosDatabase ||
		db.DatabaseProperties.ResourceID != seed.DatabaseRID {
		return fmt.Errorf("could not confirm the admitted Cosmos database source (read error %T)", err)
	}
	if err := charge(db.RequestCharge); err != nil {
		return err
	}
	for _, name := range p1FixtureOrder {
		if *remaining <= 0 {
			return errors.New("no budget for Cosmos container verification")
		}
		c, err := r.db.NewContainer(name)
		if err != nil {
			return err
		}
		response, err := c.Read(ctx, nil)
		if err != nil {
			return fmt.Errorf("Cosmos %s metadata read failed (%T)", name, err)
		}
		if err := p2CosmosVerifyCollection(name, response.ContainerProperties, seed.Containers[name]); err != nil {
			return err
		}
		if err := charge(response.RequestCharge); err != nil {
			return err
		}
	}
	return nil
}

type p2CosmosProof struct {
	Phase     string                                `json:"phase"`
	Admission string                                `json:"admissionSha256"`
	Seed      string                                `json:"seedReadbackSha256"`
	Before    string                                `json:"beforeReceiptSha256,omitempty"`
	Started   time.Time                             `json:"startedAtUtc"`
	Finished  time.Time                             `json:"finishedAtUtc"`
	Charge    float64                               `json:"requestCharge"`
	Datasets  map[string]rangedigest.CosmosSnapshot `json:"datasets"`
}

func p2CosmosDatasetMatches(name string, snapshot rangedigest.CosmosSnapshot) bool {
	root, ok := p2CSVRoots[name]
	rows, ranges := int64(p2CSVDeltaRows), 18
	if name == "base" {
		rows, ranges = p2CSVBaseRows, 561
	}
	m := snapshot.Identity
	return ok && snapshot.Container == name && m.FixtureRoot == root.raw && m.RecordCount == rows &&
		m.RangeRows == p2CosmosRangeRows && len(m.Leaves) == ranges && p1SHA.MatchString(m.RootSHA256)
}

func (p p2CosmosProof) validateBefore(a p2CosmosAdmission, seed p2CosmosSeedReadback, digest string, now time.Time) error {
	if p.Phase != "before" || p.Admission != digest || p.Seed != a.Seed || p.Before != "" ||
		p.Started.Before(seed.ReadOnlyAt) || !p.Finished.After(p.Started) || !p.Finished.Before(now) ||
		p.Finished.After(a.cutoff()) || p.Finished.Sub(p.Started) > time.Duration(a.MaxSeconds)*time.Second ||
		p.Charge <= 0 || p.Charge > a.MaxRU || math.IsNaN(p.Charge) || len(p.Datasets) != len(p1FixtureOrder) {
		return errors.New("before receipt does not prove this lease, source and admission")
	}
	for _, name := range p1FixtureOrder {
		if !p2CosmosDatasetMatches(name, p.Datasets[name]) {
			return fmt.Errorf("before receipt does not contain every pinned P2 %s range", name)
		}
	}
	return nil
}

func p2CosmosReadPinned(t *testing.T, path, digest string, value any) {
	t.Helper()
	if !filepath.IsAbs(path) || !p1SHA.MatchString(digest) {
		t.Fatal("require a pinned absolute Cosmos receipt path")
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 || stat.Uid != uint32(os.Geteuid()) {
		t.Fatal("Cosmos receipt must be an owner-only regular file")
	}
	const limit = 2 << 20
	raw, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(raw) > limit || fmt.Sprintf("%x", sha256.Sum256(raw)) != digest {
		t.Fatal("Cosmos receipt differs from the independently pinned file")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(value); err != nil || !errors.Is(decoder.Decode(new(any)), io.EOF) {
		t.Fatal("invalid pinned Cosmos JSON receipt")
	}
}

func TestHorizonDBP2CosmosSourceProof(t *testing.T) {
	if os.Getenv(p2CosmosAdmissionEnv) == "" {
		t.Skip("explicit P2 Cosmos source approval required")
	}
	a, digest := readP2CosmosAdmission(t, p2CosmosAdmissionEnv, false)
	phase := os.Getenv(p2CosmosPhaseEnv)
	if phase != "before" && phase != "after" {
		t.Fatal("require the before phase or after with a pinned before receipt")
	}
	runP2CosmosSourceProof(t, a, digest, phase, os.Getenv(p2CosmosBeforeSHAEnv))
}

func TestHorizonDBP2CosmosSourceCanary(t *testing.T) {
	if os.Getenv(p2CosmosCanaryAdmissionEnv) == "" {
		t.Skip("explicit tiny Cosmos source canary approval required")
	}
	a, digest := readP2CosmosAdmission(t, p2CosmosCanaryAdmissionEnv, false)
	start := time.Now().UTC()
	deadline, err := a.scanDeadline("afhp2-"+a.lane(), start)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	requireP2CosmosFixtureMount(t, ctx)
	seed := readP2CosmosSeed(t, a, start)
	output := filepath.Join(p2CSVEvidenceDir, "cosmos-source-canary")
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal("cannot claim the one-shot Cosmos source canary:", err)
	}
	reader, close, err := p2CosmosOpenReader(ctx, a)
	if err != nil {
		t.Fatal(err)
	}
	defer close()
	reader.maxPageSize = 16
	budget := a.MaxRU
	if err := reader.verify(ctx, seed, &budget); err != nil {
		t.Fatal(err)
	}
	snapshot, err := rangedigest.CosmosIdentitySnapshot(ctx, reader, rangedigest.CosmosSnapshotOptions{
		Container: "base", ManifestPath: filepath.Join(p2CSVFixtureDir, "raw", "base", "manifest.json"),
		FixtureRoot: p2CosmosCanaryRoot, RangeRows: p2CosmosRangeRows, Gremlin: a.Source == "gremlin", MaxCharge: budget,
	})
	if err != nil {
		t.Fatalf("Cosmos tiny source snapshot failed: %v", err)
	}
	if snapshot.Identity.RecordCount != 560 || snapshot.Pages <= len(snapshot.Identity.Leaves)+1 {
		t.Fatal("Cosmos canary did not read all tiny rows with live continuation")
	}
	budget -= snapshot.RequestCharge
	if err := reader.verify(ctx, seed, &budget); err != nil {
		t.Fatal(err)
	}
	finished := time.Now().UTC()
	if ctx.Err() != nil || finished.After(deadline) {
		t.Fatal("Cosmos canary exceeded the admitted scan window")
	}
	p2PostgresSyncJSON(t, filepath.Join(output, "receipt.json"), p2CosmosProof{
		Phase: "canary", Admission: digest, Seed: a.Seed, Started: start, Finished: finished,
		Charge: a.MaxRU - budget, Datasets: map[string]rangedigest.CosmosSnapshot{"base": snapshot},
	})
}

func readP2CosmosAdmission(t *testing.T, env string, production bool) (p2CosmosAdmission, string) {
	t.Helper()
	for _, env := range []string{"AZURE_CLIENT_ID", "IDENTITY_ENDPOINT", "MSI_ENDPOINT", "IMDS_ENDPOINT", "AZURE_POD_IDENTITY_AUTHORITY_HOST"} {
		if os.Getenv(env) != "" {
			t.Fatal("require the standard VM system identity without external identity configuration")
		}
	}
	if production {
		if os.Getenv("AZURE_TOKEN_CREDENTIALS") != "ManagedIdentityCredential" {
			t.Fatal("the production Cosmos connector must use only the VM system identity")
		}
		for _, name := range []string{"HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"} {
			if os.Getenv(name) != "" {
				t.Fatal("require the private Cosmos route without a proxy")
			}
		}
	}
	if runtime.GOOS != "linux" || os.Geteuid() != 0 {
		t.Fatal("require the exact P2 Linux loader")
	}
	digest := os.Getenv(env + "_SHA256")
	var a p2CosmosAdmission
	p2CosmosReadPinned(t, os.Getenv(env), digest, &a)
	if err := a.validatePurpose(env == p2CosmosCanaryAdmissionEnv); err != nil {
		t.Fatal(err)
	}
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.scanDeadline(host, time.Now()); err != nil {
		t.Fatal(err)
	}
	executable, err := os.Executable()
	if err != nil || p1FileSHA(t, executable) != a.Executable {
		t.Fatal("Cosmos qualification executable differs from its approval")
	}
	return a, digest
}

func requireP2CosmosFixtureMount(t *testing.T, ctx context.Context) {
	t.Helper()
	mount, err := exec.CommandContext(ctx, "findmnt", "--noheadings", "--output", "TARGET,VFS-OPTIONS", "--target", p2CSVFixtureDir).Output()
	fields := strings.Fields(string(mount))
	if err != nil || len(fields) != 2 || fields[0] != p2CSVFixtureDir || !slices.Contains(strings.Split(fields[1], ","), "ro") {
		t.Fatal("require the dedicated read-only P2 Cosmos fixture mount")
	}
}

func readP2CosmosSeed(t *testing.T, a p2CosmosAdmission, now time.Time) p2CosmosSeedReadback {
	t.Helper()
	var seed p2CosmosSeedReadback
	p2CosmosReadPinned(t, filepath.Join(p2CosmosStagingDir, "seed-readback.json"), a.Seed, &seed)
	if err := seed.validate(a, now); err != nil {
		t.Fatal(err)
	}
	return seed
}

func readP2CosmosBefore(t *testing.T, a p2CosmosAdmission, seed p2CosmosSeedReadback, digest, beforeSHA string, now time.Time) p2CosmosProof {
	t.Helper()
	var before p2CosmosProof
	p2CosmosReadPinned(t, filepath.Join(p2CSVEvidenceDir, "cosmos-source-before", "receipt.json"), beforeSHA, &before)
	if err := before.validateBefore(a, seed, digest, now); err != nil {
		t.Fatal(err)
	}
	return before
}

func runP2CosmosSourceProof(t *testing.T, a p2CosmosAdmission, admissionSHA, phase, beforeSHA string) string {
	t.Helper()
	beforePhase := phase == "before" && beforeSHA == ""
	afterPhase := (phase == "after" || strings.HasSuffix(phase, "-after")) && p1SHA.MatchString(beforeSHA)
	if !beforePhase && !afterPhase {
		t.Fatal("require the before phase or after with a pinned before receipt")
	}
	start := time.Now().UTC()
	deadline, err := a.scanDeadline("afhp2-"+a.lane(), start)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(t.Context(), deadline)
	defer cancel()
	requireP2CosmosFixtureMount(t, ctx)
	seed := readP2CosmosSeed(t, a, start)
	var before p2CosmosProof
	if afterPhase {
		before = readP2CosmosBefore(t, a, seed, admissionSHA, beforeSHA, start)
	}
	output := filepath.Join(p2CSVEvidenceDir, "cosmos-source-"+phase)
	if err := os.Mkdir(output, 0700); err != nil {
		t.Fatal("cannot claim the one-shot Cosmos source phase:", err)
	}
	reader, close, err := p2CosmosOpenReader(ctx, a)
	if err != nil {
		t.Fatal(err)
	}
	defer close()
	stopTelemetry := startP1CosmosTelemetry(t, ctx, cancel, a.accountResource(), output)
	monitoring := true
	defer func() {
		if monitoring {
			stopTelemetry(false)
		}
	}()
	budget := a.MaxRU
	if err := reader.verify(ctx, seed, &budget); err != nil {
		t.Fatal(err)
	}
	proof := p2CosmosProof{Phase: phase, Admission: admissionSHA, Before: beforeSHA, Seed: a.Seed, Started: start,
		Datasets: make(map[string]rangedigest.CosmosSnapshot, len(p1FixtureOrder))}
	for _, name := range p1FixtureOrder {
		options := rangedigest.CosmosSnapshotOptions{
			Container: name, ManifestPath: filepath.Join(p2CSVFixtureDir, "raw", name, "manifest.json"),
			FixtureRoot: p2CSVRoots[name].raw, RangeRows: p2CosmosRangeRows, Gremlin: a.Source == "gremlin", MaxCharge: budget,
		}
		snapshot, err := rangedigest.CosmosIdentitySnapshot(ctx, reader, options)
		if err != nil {
			t.Fatalf("Cosmos %s snapshot failed: %v", name, err)
		}
		if !p2CosmosDatasetMatches(name, snapshot) {
			t.Fatalf("Cosmos %s snapshot does not contain every pinned P2 range", name)
		}
		if afterPhase {
			if _, err := rangedigest.CompareCosmosSnapshots(before.Datasets[name], snapshot); err != nil {
				t.Fatalf("Cosmos %s source changed: %v", name, err)
			}
		}
		proof.Datasets[name] = snapshot
		budget -= snapshot.RequestCharge
	}
	if err := reader.verify(ctx, seed, &budget); err != nil {
		t.Fatal(err)
	}
	monitoring = false
	stopTelemetry(true)
	proof.Finished, proof.Charge = time.Now().UTC(), a.MaxRU-budget
	if ctx.Err() != nil || proof.Finished.After(deadline) {
		t.Fatal("Cosmos source proof exceeded the admitted scan window")
	}
	if t.Failed() {
		t.FailNow()
	}
	path := filepath.Join(output, "receipt.json")
	p2PostgresSyncJSON(t, path, proof)
	return path
}

func testP2CosmosAdmission() p2CosmosAdmission {
	return p2CosmosAdmission{
		Wave: "20261127-w05", Source: "gremlin", Major: 18, Lease: "00000000-0000-0000-0000-000000000001",
		Subscription: "00000000-0000-0000-0000-000000000002", Tenant: "00000000-0000-0000-0000-000000000003",
		Reader: "00000000-0000-0000-0000-000000000004", Account: "afhp2mockgremlin", PrivateIP: "10.86.2.4", RegionalIP: "10.86.2.5",
		Guard: strings.Repeat("a", 64), Seed: strings.Repeat("b", 64), Executable: strings.Repeat("c", 64),
		Starts: time.Date(2026, 11, 27, 11, 0, 0, 0, time.UTC), MaxSeconds: 1800, MaxRU: 100,
		Deadline: time.Date(2026, 11, 27, 15, 0, 0, 0, time.UTC),
	}
}

func testP2CosmosSeed(a p2CosmosAdmission) p2CosmosSeedReadback {
	return p2CosmosSeedReadback{
		Lease: a.Lease, Account: a.accountResource(), DatabaseRID: "db-rid", Reader: a.Reader,
		Seeder: "00000000-0000-0000-0000-000000000005", ReadOnlyAt: a.Starts,
		SeedReceipt: strings.Repeat("d", 64), AccessReadback: strings.Repeat("e", 64),
		Containers: map[string]p2CosmosCollection{
			"base": {"base-rid", `"base-etag"`}, "append": {"append-rid", `"append-etag"`}, "upsert": {"upsert-rid", `"upsert-etag"`},
		},
	}
}

func TestHorizonDBP2CosmosAdmissionPinsLeaseAndIdentity(t *testing.T) {
	a := testP2CosmosAdmission()
	host := "afhp2-" + a.lane()
	now := a.cutoff().Add(-30 * time.Minute)
	deadline, err := a.scanDeadline(host, now)
	if err != nil || deadline != a.cutoff() {
		t.Fatal("an exactly fitting source scan must be admitted", deadline, err)
	}
	if _, err := a.scanDeadline(host, now.Add(time.Nanosecond)); err == nil {
		t.Fatal("scan crossed the hard reserve boundary")
	}
	if _, err := a.scanDeadline(strings.Replace(host, "pg18", "pg17", 1), now); err == nil {
		t.Fatal("another PostgreSQL lane was admitted")
	}
	seed := testP2CosmosSeed(a)
	if err := seed.validate(a, now); err != nil {
		t.Fatal(err)
	}
	proof := p2CosmosProof{Phase: "before", Admission: "sealed", Seed: a.Seed, Started: a.Starts,
		Finished: a.Starts.Add(5 * time.Minute), Charge: 95, Datasets: make(map[string]rangedigest.CosmosSnapshot)}
	for name, shape := range map[string]struct {
		rows   int64
		ranges int
	}{"base": {56_000_000, 561}, "append": {560_000, 18}, "upsert": {560_000, 18}} {
		proof.Datasets[name] = rangedigest.CosmosSnapshot{Container: name, Identity: rangedigest.Manifest{
			FixtureRoot: p2CSVRoots[name].raw, RecordCount: shape.rows, RootSHA256: a.Guard,
			RangeRows: 100_000, Leaves: make([]rangedigest.Leaf, shape.ranges),
		}}
	}
	if err := proof.validateBefore(a, seed, "sealed", now); err != nil {
		t.Fatal(err)
	}
	if err := proof.validateBefore(a, seed, "another-admission", now); err == nil {
		t.Fatal("a different before admission was accepted")
	}
	proof.Datasets["append"] = proof.Datasets["upsert"]
	if err := proof.validateBefore(a, seed, "sealed", now); err == nil {
		t.Fatal("a substituted before dataset was accepted")
	}
	seed.Seeder = seed.Reader
	if err := seed.validate(a, now); err == nil {
		t.Fatal("the data writer and reader must be different managed identities")
	}
}

func TestHorizonDBP2CosmosCanaryScope(t *testing.T) {
	a := testP2CosmosAdmission()
	if a.validatePurpose(false) != nil || a.validatePurpose(true) == nil {
		t.Fatal("a full P2 account must not admit the canary")
	}
	a.Account, a.MaxSeconds = p2CosmosCanaryPrefix+"gremlin", 4*60
	if a.validatePurpose(true) != nil || a.validatePurpose(false) == nil {
		t.Fatal("a tiny canary account must not admit a full P2 proof")
	}
	a.MaxSeconds++
	if a.validatePurpose(true) == nil {
		t.Fatal("canary window exceeded four minutes")
	}
}

type p2CosmosTokenFunc func(context.Context, policy.TokenRequestOptions) (azcore.AccessToken, error)

func (f p2CosmosTokenFunc) GetToken(ctx context.Context, options policy.TokenRequestOptions) (azcore.AccessToken, error) {
	return f(ctx, options)
}

type p2CosmosRoundTripFunc func(*http.Request) (*http.Response, error)

func (f p2CosmosRoundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestHorizonDBP2CosmosSDKReadsPinnedMetadataAndContinuation(t *testing.T) {
	a := testP2CosmosAdmission()
	seed := testP2CosmosSeed(a)
	claims := map[string]string{"oid": a.Reader, "tid": a.Tenant, "xms_mirid": a.workerResource(), "aud": p2CosmosAudience}
	token := func() azcore.AccessToken {
		raw, err := json.Marshal(claims)
		if err != nil {
			t.Fatal(err)
		}
		return azcore.AccessToken{Token: "test." + base64.RawURLEncoding.EncodeToString(raw) + ".test", ExpiresOn: time.Now().Add(time.Hour)}
	}
	snapshotToken := token()
	claims["aud"] = p2CosmosAudienceAppID
	if err := p2CosmosTokenBinding(token(), a, time.Now()); err != nil {
		t.Fatal("the Microsoft Entra Cosmos DB resource appId audience was rejected:", err)
	}
	claims["aud"] = "https://management.azure.com"
	if err := p2CosmosTokenBinding(token(), a, time.Now()); err == nil {
		t.Fatal("a non-Cosmos audience was accepted for reads")
	}
	claims["aud"] = p2CosmosAudience
	claims["oid"] = seed.Seeder
	if err := p2CosmosTokenBinding(token(), a, time.Now()); err == nil {
		t.Fatal("the seeder identity was accepted for reads")
	}
	credential := p2CosmosTokenFunc(func(_ context.Context, opts policy.TokenRequestOptions) (azcore.AccessToken, error) {
		if !slices.Equal(opts.Scopes, []string{p2CosmosAudience + "/.default"}) {
			return azcore.AccessToken{}, fmt.Errorf("invalid SDK OAuth scope %v", opts.Scopes)
		}
		return snapshotToken, nil
	})
	region := a.Account + "-japaneast.documents.azure.com"
	requestCalls, queryCalls, minRequestBudget := 0, 0, 4.0
	baseChanged := false
	transport := p2CosmosTransport{endpoints: a.endpoints(), http: &http.Client{Transport: p2CosmosRoundTripFunc(func(req *http.Request) (*http.Response, error) {
		requestCalls++
		headers := make(http.Header)
		headers.Set("Content-Type", "application/json")
		headers.Set("x-ms-request-charge", "1")
		var payload string
		switch {
		case req.Method == "GET" && req.URL.Path == "/":
			loc := fmt.Sprintf(`[{"name":"Japan East","databaseAccountEndpoint":"https://%s:443/"}]`, region)
			payload = `{"id":"` + a.Account + `","writableLocations":` + loc + `,"readableLocations":` + loc + `}`
		case req.Method == "GET" && req.URL.Path == "/dbs/agefreighter":
			payload = `{"id":"agefreighter","_rid":"db-rid"}`
		case req.Method == "GET" && strings.HasPrefix(req.URL.Path, "/dbs/agefreighter/colls/"):
			name := filepath.Base(req.URL.Path)
			c, ok := seed.Containers[name]
			if !ok {
				return nil, errors.New("unexpected fixture container")
			}
			ttl := ""
			if name == "base" && baseChanged {
				ttl = `"defaultTtl":3600,`
			}
			payload = fmt.Sprintf(`{"id":%q,"_rid":%q,"_etag":%q,%s"partitionKey":{"kind":"Hash","paths":["/partitionKey"]},"indexingPolicy":{"automatic":true,"indexingMode":"consistent","includedPaths":[{"path":"/*"}],"excludedPaths":[{"path":"/\"_etag\"/?"}]}}`,
				name, c.ResourceID, c.ETag, ttl)
		case req.Method == "POST" && req.URL.Path == "/dbs/agefreighter/colls/base/docs":
			if req.URL.Hostname() != region {
				return nil, errors.New("Cosmos cross-partition SDK did not use the pinned regional endpoint")
			}
			if req.Header.Get("x-ms-max-item-count") != "16" {
				return nil, errors.New("Cosmos canary page bound did not reach the SDK request")
			}
			queryCalls++
			if queryCalls == 1 {
				payload = `{"Documents":[]}`
				headers.Set("x-ms-continuation", "next-page")
			} else if req.Header.Get("x-ms-continuation") == "next-page" && queryCalls == 2 {
				payload = `{"Documents":[1]}`
			} else {
				return nil, errors.New("Cosmos SDK query did not propagate the expected continuation")
			}
		default:
			return nil, fmt.Errorf("unexpected SDK request %s %s", req.Method, req.URL.Path)
		}
		return &http.Response{StatusCode: 200, Header: headers, Body: io.NopCloser(strings.NewReader(payload)), Request: req}, nil
	})}}
	ctx := t.Context()
	reader, close, err := p2CosmosSDKReader(a, credential, transport)
	if err != nil {
		t.Fatal(err)
	}
	defer close()
	if err := reader.verify(ctx, seed, &minRequestBudget); err != nil || minRequestBudget != 0 {
		t.Fatal("the exact metadata read budget was not consumed", minRequestBudget, err)
	}
	reader.maxPageSize = 16
	pager, err := reader.NewQueryPager("base", "SELECT VALUE 1 FROM c", nil, cosmos.QueryOptions{PageSizeHint: 1000})
	if err != nil {
		t.Fatal(err)
	}
	first, err := pager.NextPage(ctx)
	if err != nil || !pager.More() || len(first.Items) != 0 || !first.HasContinuation {
		t.Fatal("SDK did not keep paging after an empty continuation page", first, err)
	}
	last, err := pager.NextPage(ctx)
	if err != nil || pager.More() || len(last.Items) != 1 || string(last.Items[0]) != "1" || last.RequestCharge != 1 {
		t.Fatal("SDK did not surface the final page or charge", last, err)
	}
	baseChanged, minRequestBudget = true, 4
	if err := reader.verify(ctx, seed, &minRequestBudget); err == nil || !strings.Contains(err.Error(), "TTL") {
		t.Fatal("a source container with TTL enabled was accepted", err)
	}
	for method, endpoint := range map[string]string{
		"GET": "https://another-account.documents.azure.com/", "POST": "https://" + region + "/dbs/agefreighter/colls/base/docs",
	} {
		req, err := http.NewRequestWithContext(ctx, method, endpoint, nil)
		if err != nil {
			t.Fatal(err)
		}
		calls := requestCalls
		if _, err := transport.Do(req); err == nil || requestCalls != calls {
			t.Fatalf("out-of-scope %s request escaped the source transport", method)
		}
	}
}
