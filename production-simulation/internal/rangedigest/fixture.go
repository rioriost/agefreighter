package rangedigest

import (
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/rioriost/agefreighter/pkg/model"
	fixturemodel "github.com/rioriost/agefreighter/production-simulation/internal/fixture"
)

func FixtureManifest(ctx context.Context, manifestPath string, rangeRows int64) (Manifest, error) {
	return fixtureManifest(ctx, manifestPath, rangeRows, false)
}

func GremlinFixtureManifest(ctx context.Context, manifestPath string, rangeRows int64) (Manifest, error) {
	return fixtureManifest(ctx, manifestPath, rangeRows, true)
}

// DeltaFixtureManifest digests only the input delta for connector parity.
// ScenarioManifest is the oracle for the complete graph after applying it.
func DeltaFixtureManifest(ctx context.Context, basePath, deltaPath string, rangeRows int64) (Manifest, error) {
	return deltaFixtureManifest(ctx, basePath, deltaPath, rangeRows, false)
}

// GremlinDeltaFixtureManifest uses the base and delta key ranges to derive
// partition-qualified identities for standalone connector input.
func GremlinDeltaFixtureManifest(ctx context.Context, basePath, deltaPath string, rangeRows int64) (Manifest, error) {
	return deltaFixtureManifest(ctx, basePath, deltaPath, rangeRows, true)
}

func deltaFixtureManifest(ctx context.Context, basePath, deltaPath string, rangeRows int64, gremlin bool) (Manifest, error) {
	if ctx == nil {
		return Manifest{}, errors.New("context is required")
	}
	base, err := fixturemodel.Verify(basePath)
	if err != nil {
		return Manifest{}, err
	}
	delta, err := fixturemodel.Verify(deltaPath)
	if err != nil {
		return Manifest{}, err
	}
	if base.Delta != nil || delta.Delta == nil || delta.Delta.BaseRoot != base.RootSHA256 ||
		delta.Seed != base.Seed || delta.Plan.Phase != base.Plan.Phase {
		return Manifest{}, errors.New("delta does not match the pinned original base fixture")
	}
	return digestFixtureManifest(ctx, deltaPath, delta, base.Plan.VertexSpecs, rangeRows, gremlin)
}

func fixtureManifest(ctx context.Context, manifestPath string, rangeRows int64, gremlin bool) (Manifest, error) {
	if ctx == nil {
		return Manifest{}, errors.New("context is required")
	}
	fixtureManifest, err := fixturemodel.Verify(manifestPath)
	if err != nil {
		return Manifest{}, err
	}
	if fixtureManifest.Delta != nil {
		return Manifest{}, errors.New("delta digests require their base scenario")
	}
	return digestFixtureManifest(ctx, manifestPath, fixtureManifest, fixtureManifest.Plan.VertexSpecs, rangeRows, gremlin)
}

func digestFixtureManifest(ctx context.Context, manifestPath string, fixtureManifest fixturemodel.Manifest,
	endpointSpecs []fixturemodel.VertexSpec, rangeRows int64, gremlin bool,
) (Manifest, error) {
	builder, err := newRangeBuilder(rangeRows)
	if err != nil {
		return Manifest{}, err
	}
	root := filepath.Dir(manifestPath)
	for _, spec := range fixtureManifest.Plan.VertexSpecs {
		if err := builder.begin("v", spec.Label); err != nil {
			return Manifest{}, err
		}
		paths := fixturePaths(fixtureManifest, "node", spec.Label)
		rows, err := digestFixtureFiles(ctx, root, paths, func(row []string) (int64, []byte, error) {
			if gremlin {
				return gremlinFixtureVertex(spec, row)
			}
			return fixtureVertex(spec.Label, row)
		}, builder)
		if err != nil {
			return Manifest{}, err
		}
		if rows != spec.Count {
			return Manifest{}, fmt.Errorf("vertex %q rows=%d expected=%d", spec.Label, rows, spec.Count)
		}
		if err := builder.end(); err != nil {
			return Manifest{}, err
		}
	}
	vertices := make(map[string]fixturemodel.VertexSpec, len(fixtureManifest.Plan.VertexSpecs))
	for _, spec := range endpointSpecs {
		vertices[spec.Label] = spec
	}
	added := make(map[string]fixturemodel.VertexSpec)
	if fixtureManifest.Delta != nil && fixtureManifest.Delta.Kind == fixturemodel.DeltaAppend {
		for _, spec := range fixtureManifest.Plan.VertexSpecs {
			added[spec.Label] = spec
		}
	}
	for _, spec := range fixtureManifest.Plan.EdgeSpecs {
		if err := builder.begin("e", spec.Type); err != nil {
			return Manifest{}, err
		}
		paths := fixturePaths(fixtureManifest, "edge", spec.Type)
		rows, err := digestFixtureFiles(ctx, root, paths, func(row []string) (int64, []byte, error) {
			if gremlin {
				return gremlinFixtureEdgeWithAppend(spec, vertices, added, row)
			}
			return fixtureEdgeWithAppend(spec, vertices, added, row)
		}, builder)
		if err != nil {
			return Manifest{}, err
		}
		if rows != spec.Count {
			return Manifest{}, fmt.Errorf("edge %q rows=%d expected=%d", spec.Type, rows, spec.Count)
		}
		if err := builder.end(); err != nil {
			return Manifest{}, err
		}
	}
	result := builder.result("fixture", fixtureManifest.RootSHA256, "", "")
	if gremlin {
		result.CanonicalVersion = GremlinCanonicalVersion
	}
	return result, nil
}

func fixturePaths(manifest fixturemodel.Manifest, kind, name string) []string {
	var paths []string
	for _, entry := range manifest.Files {
		if entry.Kind == kind && entry.Name == name {
			paths = append(paths, entry.Path)
		}
	}
	slices.Sort(paths)
	return paths
}

func digestFixtureFiles(
	ctx context.Context,
	root string,
	paths []string,
	convert func([]string) (int64, []byte, error),
	builder *rangeBuilder,
) (int64, error) {
	return visitFixtureFiles(ctx, root, paths, func(row []string) error {
		key, canonical, err := convert(row)
		if err != nil {
			return err
		}
		return builder.add(key, canonical)
	})
}

func visitFixtureFiles(ctx context.Context, root string, paths []string, visit func([]string) error) (int64, error) {
	var rows int64
	for _, relative := range paths {
		file, err := os.Open(filepath.Join(root, filepath.FromSlash(relative)))
		if err != nil {
			return rows, fmt.Errorf("open %s: %w", relative, err)
		}
		reader := csv.NewReader(file)
		for {
			if err := ctx.Err(); err != nil {
				_ = file.Close()
				return rows, err
			}
			row, readErr := reader.Read()
			if errors.Is(readErr, io.EOF) {
				break
			}
			if readErr != nil {
				_ = file.Close()
				return rows, fmt.Errorf("read %s: %w", relative, readErr)
			}
			if err := visit(row); err != nil {
				_ = file.Close()
				return rows, fmt.Errorf("convert %s row %d: %w", relative, rows+1, err)
			}
			rows++
		}
		if err := file.Close(); err != nil {
			return rows, fmt.Errorf("close %s: %w", relative, err)
		}
	}
	return rows, nil
}

func fixtureVertex(label string, row []string) (int64, []byte, error) {
	if len(row) != 11 {
		return 0, nil, fmt.Errorf("vertex has %d columns", len(row))
	}
	key, err := strconv.ParseInt(row[0], 10, 64)
	if err != nil {
		return 0, nil, err
	}
	score, err := strconv.ParseFloat(row[6], 64)
	if err != nil {
		return 0, nil, err
	}
	active, err := strconv.ParseBool(row[7])
	if err != nil {
		return 0, nil, err
	}
	created, err := canonicalTimestamp(row[4])
	if err != nil {
		return 0, nil, err
	}
	quantities, err := integerList(row[9])
	if err != nil {
		return 0, nil, err
	}
	properties := model.Properties{
		"source_key":  {Kind: model.ValueInteger, Integer: key},
		"external_id": {Kind: model.ValueString, String: row[1]},
		"name":        {Kind: model.ValueString, String: row[2]},
		"region":      {Kind: model.ValueString, String: row[3]},
		"created_at":  {Kind: model.ValueString, String: created},
		"status":      {Kind: model.ValueString, String: row[5]},
		"score":       {Kind: model.ValueFloat, Float: score},
		"active":      {Kind: model.ValueBoolean, Boolean: active},
		"tags":        {Kind: model.ValueList, List: stringList(row[8])},
		"quantities":  {Kind: model.ValueList, List: quantities},
		"description": {Kind: model.ValueString, String: row[10]},
	}
	// Neo4j's bulk importer preserves the declared field with a null value when
	// the CSV status is empty. Mirror the imported source graph, rather than
	// treating the CSV transport's empty field as an empty string.
	if row[5] != "" {
		properties["status"] = model.Value{Kind: model.ValueString, String: row[5]}
	} else {
		properties["status"] = model.Value{Kind: model.ValueNull}
	}
	encoded, err := model.EncodeProperties(properties)
	if err != nil {
		return 0, nil, err
	}
	return key, vertexLine(label, key, row[1], encoded), nil
}

func fixtureEdge(
	spec fixturemodel.EdgeSpec,
	vertices map[string]fixturemodel.VertexSpec,
	row []string,
) (int64, []byte, error) {
	return fixtureEdgeWithAppend(spec, vertices, nil, row)
}

func fixtureEdgeWithAppend(
	spec fixturemodel.EdgeSpec,
	vertices, added map[string]fixturemodel.VertexSpec,
	row []string,
) (int64, []byte, error) {
	if len(row) != 9 {
		return 0, nil, fmt.Errorf("edge has %d columns", len(row))
	}
	key, err := strconv.ParseInt(row[0], 10, 64)
	if err != nil {
		return 0, nil, err
	}
	startKey, err := strconv.ParseInt(row[2], 10, 64)
	if err != nil {
		return 0, nil, err
	}
	endKey, err := strconv.ParseInt(row[3], 10, 64)
	if err != nil {
		return 0, nil, err
	}
	quantity, err := strconv.ParseInt(row[5], 10, 64)
	if err != nil {
		return 0, nil, err
	}
	distance, err := strconv.ParseFloat(row[7], 64)
	if err != nil {
		return 0, nil, err
	}
	occurred, err := canonicalTimestamp(row[4])
	if err != nil {
		return 0, nil, err
	}
	startID, err := fixtureExternalID(fixtureEndpointSpec(vertices, added, spec.Start, startKey), startKey)
	if err != nil {
		return 0, nil, err
	}
	endID, err := fixtureExternalID(fixtureEndpointSpec(vertices, added, spec.End, endKey), endKey)
	if err != nil {
		return 0, nil, err
	}
	properties := model.Properties{
		"source_key":      {Kind: model.ValueInteger, Integer: key},
		"relationship_id": {Kind: model.ValueString, String: row[1]},
		"occurred_at":     {Kind: model.ValueString, String: occurred},
		"quantity":        {Kind: model.ValueInteger, Integer: quantity},
		"status":          {Kind: model.ValueString, String: row[6]},
		"distance_km":     {Kind: model.ValueFloat, Float: distance},
		"notes":           {Kind: model.ValueString, String: row[8]},
	}
	encoded, err := model.EncodeProperties(properties)
	if err != nil {
		return 0, nil, err
	}
	return key, edgeLine(spec.Type, key, row[1], startID, endID, encoded), nil
}

func fixtureEndpointSpec(vertices, added map[string]fixturemodel.VertexSpec, label string, key int64) fixturemodel.VertexSpec {
	if v, ok := added[label]; ok && key >= v.FirstKey && key < v.FirstKey+v.Count {
		return v
	}
	return vertices[label]
}

func canonicalTimestamp(value string) (string, error) {
	parsed, err := time.Parse(time.RFC3339Nano, value)
	if err != nil {
		return "", fmt.Errorf("parse timestamp: %w", err)
	}
	return parsed.Format(time.RFC3339Nano), nil
}

func stringList(value string) []model.Value {
	if value == "" {
		return []model.Value{}
	}
	parts := strings.Split(value, ";")
	result := make([]model.Value, len(parts))
	for index, item := range parts {
		result[index] = model.Value{Kind: model.ValueString, String: item}
	}
	return result
}

func integerList(value string) ([]model.Value, error) {
	if value == "" {
		return []model.Value{}, nil
	}
	parts := strings.Split(value, ";")
	result := make([]model.Value, len(parts))
	for index, item := range parts {
		parsed, err := strconv.ParseInt(item, 10, 64)
		if err != nil {
			return nil, err
		}
		result[index] = model.Value{Kind: model.ValueInteger, Integer: parsed}
	}
	return result, nil
}

func fixtureExternalID(spec fixturemodel.VertexSpec, key int64) (string, error) {
	local := key - spec.FirstKey
	if local < 0 || local >= spec.Count {
		return "", fmt.Errorf("endpoint key %d is outside %s", key, spec.Label)
	}
	return strings.ToLower(spec.Label) + "-" + fmt.Sprintf("%012d", spec.IDOffset+local+1), nil
}
