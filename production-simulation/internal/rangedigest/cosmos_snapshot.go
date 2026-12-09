package rangedigest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"

	"github.com/rioriost/agefreighter/internal/source/cosmos"
	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
)

const (
	cosmosSnapshotVersion   = "agefreighter-production-simulation-cosmos-etag-v1"
	cosmosSnapshotMaxRows   = 10_000_000
	cosmosSnapshotMaxLeaves = 10_000
	cosmosNoSQLETag         = "cosmos-nosql-etag"
	cosmosGremlinETag       = "cosmos-gremlin-etag"
)

type CosmosSnapshotOptions struct {
	Container    string
	ManifestPath string
	FixtureRoot  string
	RangeRows    int64
	Gremlin      bool
	MaxCharge    float64
}

type CosmosSnapshot struct {
	Identity       Manifest `json:"identity"`
	Container      string   `json:"container"`
	RequestCharge  float64  `json:"requestCharge"`
	Pages          int      `json:"pages"`
	ThrottledReads int64    `json:"throttledReads"`
}

// CosmosIdentitySnapshot proves the fixture's document IDs and partitions and
// hashes the live ETags. It does not replace content or target canonical parity.
// The caller binds the client to the admitted immutable account and collection.
func CosmosIdentitySnapshot(ctx context.Context, client cosmos.QueryClient, opts CosmosSnapshotOptions) (CosmosSnapshot, error) {
	if ctx == nil || client == nil || opts.MaxCharge <= 0 || math.IsNaN(opts.MaxCharge) || math.IsInf(opts.MaxCharge, 0) {
		return CosmosSnapshot{}, errors.New("require a Cosmos client, context and finite source RU ceiling")
	}
	if err := ctx.Err(); err != nil {
		return CosmosSnapshot{}, err
	}
	builder, err := newRangeBuilder(opts.RangeRows)
	if err != nil {
		return CosmosSnapshot{}, err
	}
	input, err := fixture.Verify(opts.ManifestPath)
	if err != nil {
		return CosmosSnapshot{}, err
	}
	if input.RootSHA256 != opts.FixtureRoot {
		return CosmosSnapshot{}, errors.New("Cosmos source fixture root differs from its admission")
	}
	if err := ctx.Err(); err != nil {
		return CosmosSnapshot{}, err
	}
	dataset := "base"
	if input.Delta != nil {
		dataset = string(input.Delta.Kind)
	}
	if opts.Container != dataset {
		return CosmosSnapshot{}, errors.New("Cosmos container does not match the fixture dataset")
	}
	endpoints, err := input.EndpointPlan()
	if err != nil {
		return CosmosSnapshot{}, err
	}
	vertices, added := map[string]fixture.VertexSpec{}, map[string]fixture.VertexSpec{}
	for _, spec := range endpoints.VertexSpecs {
		vertices[spec.Label] = spec
	}
	if input.Delta != nil && input.Delta.Kind == fixture.DeltaAppend {
		for _, spec := range input.Plan.VertexSpecs {
			added[spec.Label] = spec
		}
	}

	type mapping struct {
		kind, name, start string
		first, count      int64
		offset            int64
	}
	var maps []mapping
	var largest, leaves int64
	for _, v := range input.Plan.VertexSpecs {
		maps = append(maps, mapping{kind: "node", name: v.Label, first: v.FirstKey, count: v.Count, offset: v.IDOffset})
		largest = max(largest, v.Count)
		leaves += (v.Count + opts.RangeRows - 1) / opts.RangeRows
	}
	for _, e := range input.Plan.EdgeSpecs {
		maps = append(maps, mapping{kind: "edge", name: e.Type, start: e.Start, first: e.FirstKey, count: e.Count})
		largest = max(largest, e.Count)
		leaves += (e.Count + opts.RangeRows - 1) / opts.RangeRows
	}
	if largest <= 0 || largest > cosmosSnapshotMaxRows || leaves > cosmosSnapshotMaxLeaves {
		return CosmosSnapshot{}, errors.New("Cosmos source table or digest exceeds the P2 identity verification window")
	}
	snapshot := CosmosSnapshot{Container: opts.Container}
	observer, observesThrottles := client.(cosmos.ThrottleObserver)
	var initialThrottles int64
	if observesThrottles {
		initialThrottles = observer.ThrottledRequests()
	}
	scan := func(query string, params []cosmos.Parameter, size int32, item func([]byte) error) error {
		pager, err := client.NewQueryPager(opts.Container, query, params, cosmos.QueryOptions{PageSizeHint: size})
		if err != nil {
			return err
		}
		type pageResult struct {
			page cosmos.Page
			err  error
		}
		var prefetched chan pageResult
		defer func() {
			if prefetched != nil {
				<-prefetched
			}
		}()
		for prefetched != nil || pager.More() {
			if err := ctx.Err(); err != nil {
				return err
			}
			if snapshot.RequestCharge >= opts.MaxCharge {
				return errors.New("Cosmos snapshot RU ceiling exhausted")
			}
			var page cosmos.Page
			var err error
			if prefetched != nil {
				res := <-prefetched
				prefetched = nil
				page, err = res.page, res.err
			} else {
				page, err = pager.NextPage(ctx)
			}
			if err != nil {
				return fmt.Errorf("read Cosmos snapshot page: %w", err)
			}
			snapshot.Pages++
			snapshot.RequestCharge += page.RequestCharge
			if page.RequestCharge <= 0 || math.IsNaN(page.RequestCharge) || math.IsInf(page.RequestCharge, 0) {
				return errors.New("Cosmos snapshot observed invalid page RU charge")
			}
			if snapshot.RequestCharge > opts.MaxCharge {
				return fmt.Errorf("Cosmos snapshot exceeded its RU ceiling after page %d: %.2f > %.2f",
					snapshot.Pages, snapshot.RequestCharge, opts.MaxCharge)
			}
			if pager.More() && snapshot.RequestCharge < opts.MaxCharge && len(page.Items) > 0 {
				ch := make(chan pageResult, 1)
				prefetched = ch
				go func() {
					p, e := pager.NextPage(ctx)
					ch <- pageResult{page: p, err: e}
				}()
			}
			for _, raw := range page.Items {
				if err := item(raw); err != nil {
					return err
				}
			}
		}
		return ctx.Err()
	}
	// Reuse one digest per row of the largest table, not a document-sized sort
	// or a full-graph map. Replace expected identity hashes with ETag hashes.
	slots := make([][sha256.Size]byte, largest)
	seen := make([]uint64, (largest+63)/64)
	root := filepath.Dir(opts.ManifestPath)
	var version [128]byte
	for _, m := range maps {
		keys := slots[:m.count]
		observed := seen[:(m.count+63)/64]
		clear(observed)
		paths := fixturePaths(input, m.kind, m.name)
		var rows int64
		_, err := visitFixtureFiles(ctx, root, paths, func(row []string) error {
			if len(row) < 4 || rows >= m.count {
				return errors.New("invalid Cosmos fixture identity row count or shape")
			}
			key, err := strconv.ParseInt(row[0], 10, 64)
			if err != nil || key != m.first+rows || row[1] == "" {
				return errors.New("Cosmos fixture source keys must cover the exact table range")
			}
			label, offset := m.name, rows
			if opts.Gremlin {
				offset += m.offset
				if m.kind == "edge" {
					start, err := strconv.ParseInt(row[2], 10, 64)
					spec := fixtureEndpointSpec(vertices, added, m.start, start)
					if err != nil || start < spec.FirstKey || start >= spec.FirstKey+spec.Count {
						return errors.New("Cosmos Gremlin edge starts outside the fixture endpoint ranges")
					}
					label, offset = spec.Label, start-spec.FirstKey+spec.IDOffset
				}
			}
			keys[rows] = cosmosDocumentIdentity(row[1], label+"-"+strconv.FormatInt(offset%64, 10))
			rows++
			return nil
		})
		if err != nil {
			return CosmosSnapshot{}, err
		}
		if rows != m.count {
			return CosmosSnapshot{}, fmt.Errorf("Cosmos fixture table %q row count differs", m.name)
		}
		keyPath := "c.source_key"
		if opts.Gremlin && m.kind == "node" {
			keyPath = "c.source_key[0]._value"
		}
		query := "SELECT c.id,c.partitionKey,c._etag," + keyPath + " AS sourceKey FROM c WHERE c.label = @label"
		var count int64
		err = scan(query, []cosmos.Parameter{{Name: "@label", Value: m.name}}, 10000, func(raw []byte) error {
			var doc struct {
				ID   string `json:"id"`
				Key  string `json:"partitionKey"`
				ETag string `json:"_etag"`
				Row  *int64 `json:"sourceKey"`
			}
			if err := json.Unmarshal(raw, &doc); err != nil || doc.Row == nil || doc.ID == "" || doc.Key == "" || doc.ETag == "" ||
				*doc.Row < m.first || *doc.Row-m.first >= m.count {
				return fmt.Errorf("Cosmos %q identity, ETag or source key is invalid", m.name)
			}
			i := *doc.Row - m.first
			bit := uint64(1) << (uint64(i) % 64)
			if observed[i/64]&bit != 0 {
				return fmt.Errorf("duplicate Cosmos %q source key", m.name)
			}
			if keys[i] != cosmosDocumentIdentity(doc.ID, doc.Key) {
				return fmt.Errorf("Cosmos %q document ID or partition differs from the fixture", m.name)
			}
			copy(version[:], keys[i][:])
			keys[i] = sha256.Sum256(append(version[:sha256.Size], doc.ETag...))
			observed[i/64] |= bit
			count++
			return nil
		})
		if err != nil {
			return CosmosSnapshot{}, err
		}
		if count != m.count {
			return CosmosSnapshot{}, fmt.Errorf("Cosmos %q snapshot is missing source keys", m.name)
		}
		kind := "v"
		if m.kind == "edge" {
			kind = "e"
		}
		if err := builder.begin(kind, m.name); err != nil {
			return CosmosSnapshot{}, err
		}
		for i := range keys {
			if i&0x3fff == 0 {
				if err := ctx.Err(); err != nil {
					return CosmosSnapshot{}, err
				}
			}
			if err := builder.add(m.first+int64(i), keys[i][:]); err != nil {
				return CosmosSnapshot{}, err
			}
		}
		if err := builder.end(); err != nil {
			return CosmosSnapshot{}, err
		}
	}

	// The Cosmos gateway cannot COUNT across partitions. Drain a narrow
	// projection so an unrecognized label cannot hide outside the table scans.
	var total int64
	if err := scan("SELECT VALUE 1 FROM c", nil, 10000, func(raw []byte) error {
		total++
		if total > builder.total || !bytes.Equal(bytes.TrimSpace(raw), []byte("1")) {
			return errors.New("Cosmos container has unexpected documents")
		}
		return nil
	}); err != nil {
		return CosmosSnapshot{}, err
	}
	if total != builder.total {
		return CosmosSnapshot{}, errors.New("Cosmos container count changed during snapshot")
	}
	if observesThrottles {
		snapshot.ThrottledReads = observer.ThrottledRequests() - initialThrottles
	}
	role := cosmosNoSQLETag
	if opts.Gremlin {
		role = cosmosGremlinETag
	}
	snapshot.Identity = builder.result(role, input.RootSHA256, "", "")
	snapshot.Identity.CanonicalVersion = cosmosSnapshotVersion
	return snapshot, nil
}

// CompareCosmosSnapshots checks before/after document membership and versions
// without comparing request telemetry. The caller must pin both to the same
// account, container resource ID and lease.
func CompareCosmosSnapshots(before, after CosmosSnapshot) (Comparison, error) {
	if before.Container == "" || before.Container != after.Container {
		return Comparison{Status: "fail", Mismatch: "container"}, errors.New("Cosmos source snapshot container differs")
	}
	role := before.Identity.Source
	if role != cosmosNoSQLETag && role != cosmosGremlinETag {
		return Comparison{Status: "fail", Mismatch: "role"}, errors.New("invalid Cosmos source snapshot role")
	}
	return compareManifestRoles(before.Identity, after.Identity, cosmosSnapshotVersion, role, role)
}

func cosmosDocumentIdentity(id, partition string) [sha256.Size]byte {
	var scratch [128]byte
	value := strconv.AppendQuote(scratch[:0], id)
	value = strconv.AppendQuote(append(value, 0), partition)
	return sha256.Sum256(value)
}
