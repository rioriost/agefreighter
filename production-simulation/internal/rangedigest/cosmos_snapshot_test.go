package rangedigest

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/rioriost/agefreighter/internal/source/cosmos"
	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
)

type cosmosIdentityProjection struct {
	ID        string `json:"id"`
	Partition string `json:"partitionKey"`
	ETag      string `json:"_etag"`
	Key       int64  `json:"sourceKey"`
}

type snapshotTestClient struct {
	container string
	tables    map[string][]cosmosIdentityProjection
	keyPaths  map[string]string
	mutate    string
	reverse   bool
	total     int
	requests  int
}

func snapshotClient(t *testing.T, container, directory string, export portable.Manifest) *snapshotTestClient {
	t.Helper()
	client := &snapshotTestClient{container: container, tables: map[string][]cosmosIdentityProjection{}, keyPaths: map[string]string{}}
	for _, table := range export.Tables {
		var rows []cosmosIdentityProjection
		f, err := os.Open(filepath.Join(directory, table.Documents))
		if err != nil {
			t.Fatal(err)
		}
		scanner := bufio.NewScanner(f)
		path := "c.source_key"
		gremlinVertex := export.DocumentFormat == portable.GremlinDocumentFormat && table.Kind == "node"
		if gremlinVertex {
			path = "c.source_key[0]._value"
		}
		client.keyPaths[table.Name] = path
		for scanner.Scan() {
			var body struct {
				ID        string          `json:"id"`
				Partition string          `json:"partitionKey"`
				Key       json.RawMessage `json:"source_key"`
			}
			if err := json.Unmarshal(scanner.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			row := cosmosIdentityProjection{ID: body.ID, Partition: body.Partition, ETag: "seed-1"}
			if gremlinVertex {
				var wrapped []struct {
					Value int64 `json:"_value"`
				}
				if err := json.Unmarshal(body.Key, &wrapped); err != nil || len(wrapped) != 1 {
					t.Fatal("invalid Gremlin source key", err)
				}
				row.Key = wrapped[0].Value
			} else if err := json.Unmarshal(body.Key, &row.Key); err != nil {
				t.Fatal(err)
			}
			rows = append(rows, row)
		}
		if err := scanner.Err(); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		client.tables[table.Name] = rows
		client.total += len(rows)
	}
	return client
}

func (c *snapshotTestClient) NewQueryPager(container, query string, params []cosmos.Parameter, opts cosmos.QueryOptions) (cosmos.Pager, error) {
	if container != c.container || opts.PageSizeHint <= 0 {
		return nil, fmt.Errorf("wrong test container or page size")
	}
	if query == "SELECT VALUE 1 FROM c" && len(params) == 0 {
		total := c.total
		if c.mutate == "extra-label" {
			total++
		} else if c.mutate == "short-count" {
			total--
		}
		items := make([][]byte, total)
		for i := range items {
			items[i] = []byte("1")
		}
		return &snapshotTestPager{items: items, requests: &c.requests}, nil
	}
	if len(params) != 1 || params[0].Name != "@label" {
		return nil, fmt.Errorf("missing test label query parameter")
	}
	label, ok := params[0].Value.(string)
	if !ok || c.keyPaths[label] == "" || !strings.Contains(query, c.keyPaths[label]+" AS sourceKey") {
		return nil, fmt.Errorf("wrong key projection for %s", label)
	}
	rows := slices.Clone(c.tables[label])
	if label == "Supplier" && len(rows) >= 2 {
		switch c.mutate {
		case "partition":
			rows[0].Partition += "-wrong"
		case "id":
			rows[0].ID = rows[1].ID
		case "duplicate":
			rows[1] = rows[0]
			rows[1].ETag = "seed-2"
		case "missing":
			rows = rows[1:]
		case "etag":
			rows[0].ETag = "seed-2"
		case "no-etag":
			rows[0].ETag = ""
		}
	}
	if c.reverse {
		slices.Reverse(rows)
	}
	items := make([][]byte, 0, len(rows))
	for _, row := range rows {
		raw, err := json.Marshal(row)
		if err != nil {
			return nil, err
		}
		items = append(items, raw)
	}
	return &snapshotTestPager{items: items, requests: &c.requests}, nil
}

type snapshotTestPager struct {
	items    [][]byte
	requests *int
	called   bool
}

func (p *snapshotTestPager) More() bool { return !p.called || len(p.items) > 0 }

func (p *snapshotTestPager) NextPage(ctx context.Context) (cosmos.Page, error) {
	if err := ctx.Err(); err != nil {
		return cosmos.Page{}, err
	}
	*p.requests = *p.requests + 1
	if !p.called {
		p.called = true
		return cosmos.Page{RequestCharge: 2, HasContinuation: len(p.items) > 0}, nil
	}
	size := min(len(p.items), 13)
	page := cosmos.Page{Items: p.items[:size], RequestCharge: 2, HasContinuation: size < len(p.items)}
	p.items = p.items[size:]
	return page, nil
}

func TestCosmosSnapshotDetectsMembershipAndVersionChanges(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	raw := filepath.Join(dir, "raw")
	f, err := fixture.Generate(ctx, fixture.GenerateConfig{
		Phase: fixture.PhaseTiny, Output: raw, Seed: 20260829, Shards: 4, Workers: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(raw, "manifest.json")
	for _, layout := range []string{"nosql", "gremlin"} {
		t.Run(layout, func(t *testing.T) {
			gremlin := layout == "gremlin"
			export := portable.Export
			if gremlin {
				export = portable.ExportGremlin
			}
			out := filepath.Join(dir, layout)
			m, err := export(ctx, manifest, out)
			if err != nil {
				t.Fatal(err)
			}
			client := snapshotClient(t, "base", out, m)
			opts := CosmosSnapshotOptions{Container: "base", ManifestPath: manifest, FixtureRoot: f.RootSHA256,
				RangeRows: 7, Gremlin: gremlin, MaxCharge: 1000}
			scan := func() (CosmosSnapshot, error) {
				return CosmosIdentitySnapshot(ctx, client, opts)
			}
			first, err := scan()
			if err != nil || first.Identity.RecordCount != 560 || len(first.Identity.Leaves) <= len(m.Tables) {
				t.Fatal("snapshot did not cover every fixture row across ranges", err)
			}
			client.reverse = true
			reversed, err := scan()
			if err != nil {
				t.Fatal("unordered paging changed the identity proof", err)
			}
			if check, err := CompareCosmosSnapshots(first, reversed); err != nil || check.Status != "pass" {
				t.Fatal("unordered paging changed the identity proof", err)
			}
			client.mutate = "etag"
			changed, err := scan()
			if err != nil {
				t.Fatal(err)
			}
			if check, err := CompareCosmosSnapshots(first, changed); err == nil || !strings.Contains(check.Mismatch, "v/Supplier") {
				t.Fatal("ETag change was not detected", err)
			}
			for mutation, want := range map[string]string{
				"duplicate": "duplicate", "missing": "missing", "extra-label": "unexpected documents",
				"short-count": "count changed", "partition": "ID or partition",
				"id": "ID or partition", "no-etag": "ETag or source key",
			} {
				client.mutate = mutation
				if _, err := scan(); err == nil || !strings.Contains(err.Error(), want) {
					t.Errorf("%s: snapshot did not reject mutation: %v", mutation, err)
				}
			}
			requests := client.requests
			opts.FixtureRoot = "incorrect-root"
			if _, err := scan(); err == nil || !strings.Contains(err.Error(), "root differs") || client.requests != requests {
				t.Fatal("non-admitted fixture was not rejected before a query", err)
			}
			opts.FixtureRoot = f.RootSHA256
			opts.MaxCharge = 1
			if _, err := scan(); err == nil || !strings.Contains(err.Error(), "exceeded its RU ceiling") || client.requests != requests+1 {
				t.Fatal("snapshot did not stop at the RU ceiling", err)
			}
		})
	}
}

func TestCosmosGremlinAppendSnapshotPreservesMixedEndpointPartitions(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	base := filepath.Join(dir, "raw")
	if _, err := fixture.Generate(ctx, fixture.GenerateConfig{
		Phase: fixture.PhaseP0, Output: base, Seed: 20260829, Shards: 4, Workers: 2,
	}); err != nil {
		t.Fatal(err)
	}
	raw := filepath.Join(dir, "append")
	if _, err := fixture.GenerateDelta(ctx, filepath.Join(base, "manifest.json"), raw, fixture.DeltaAppend); err != nil {
		t.Fatal(err)
	}
	input := filepath.Join(raw, "manifest.json")
	out := filepath.Join(dir, "export")
	export, err := portable.ExportGremlin(ctx, input, out)
	if err != nil {
		t.Fatal(err)
	}
	client := snapshotClient(t, "append", out, export)
	snapshot, err := CosmosIdentitySnapshot(ctx, client, CosmosSnapshotOptions{
		Container: "append", ManifestPath: input, FixtureRoot: export.FixtureRoot, RangeRows: 100, Gremlin: true, MaxCharge: 10_000,
	})
	if err != nil || snapshot.Identity.RecordCount != export.Plan.VertexTotal+export.Plan.EdgeTotal {
		t.Fatal("did not match Gremlin append edge partitions", err)
	}
}
