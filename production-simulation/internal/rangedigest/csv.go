package rangedigest

import (
	"context"
	"errors"
	"io"

	"github.com/rioriost/agefreighter/internal/config"
	sourcecontract "github.com/rioriost/agefreighter/internal/source"
	csvsource "github.com/rioriost/agefreighter/internal/source/csv"
	neosource "github.com/rioriost/agefreighter/internal/source/neo4j"
	pgsource "github.com/rioriost/agefreighter/internal/source/postgres"
	"github.com/rioriost/agefreighter/pkg/model"
)

// CSVManifest reads the exported data through the actual AGEFreighter connector,
// independently of the fixture's expected digest implementation.
func CSVManifest(ctx context.Context, source config.CSVSource, fixtureRoot string, rangeRows int64) (Manifest, error) {
	iterator, err := csvsource.NewIterator(ctx, csvsource.IteratorOptions{Namespace: "p1", Source: source})
	if err != nil {
		return Manifest{}, err
	}
	return connectorManifest(ctx, iterator, "csv", fixtureRoot, rangeRows)
}

// PostgreSQLManifest reads the ordered source through AGEFreighter's COPY connector.
func PostgreSQLManifest(ctx context.Context, source config.PostgreSQLSource, dsn, fixtureRoot string, rangeRows int64) (Manifest, error) {
	iterator, err := pgsource.NewIterator(ctx, pgsource.IteratorOptions{Namespace: "p2", Source: source, DSN: dsn})
	if err != nil {
		return Manifest{}, err
	}
	return connectorManifest(ctx, iterator, "postgresql", fixtureRoot, rangeRows)
}

// Neo4jManifest reads the source through the production Bolt keyset iterator.
func Neo4jManifest(ctx context.Context, source config.Neo4jSource, password, namespace, fixtureRoot string, rangeRows int64) (Manifest, error) {
	client, err := neosource.NewSDKClient(ctx, source.URI, source.Database, source.Username, password, source.FetchRows)
	if err != nil {
		return Manifest{}, err
	}
	iterator, err := neosource.NewIterator(ctx, neosource.IteratorOptions{Namespace: namespace, Source: source, Client: client})
	if err != nil {
		return Manifest{}, errors.Join(err, client.Close())
	}
	return connectorManifest(ctx, iterator, "neo4j", fixtureRoot, rangeRows)
}

func connectorManifest(ctx context.Context, iterator sourcecontract.Iterator, role, fixtureRoot string, rangeRows int64) (_ Manifest, err error) {
	defer func() { err = errors.Join(err, iterator.Close()) }()
	builder, err := newRangeBuilder(rangeRows)
	if err != nil {
		return Manifest{}, err
	}
	kind, name := "", ""
	for {
		item, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return Manifest{}, err
		}
		record := item.Record
		var nextKind, nextName string
		var props model.Properties
		var id, start, end string
		if record.Vertex != nil {
			nextKind, nextName = "v", string(record.Vertex.Label)
			props = record.Vertex.Properties
			id = string(record.Vertex.ExternalID)
		} else {
			nextKind, nextName = "e", string(record.Edge.Label)
			props = record.Edge.Properties
			id = string(record.Edge.ExternalID)
			start = string(record.Edge.Start.ExternalID)
			end = string(record.Edge.End.ExternalID)
		}
		if kind != nextKind || name != nextName {
			if kind != "" {
				if err := builder.end(); err != nil {
					return Manifest{}, err
				}
			}
			kind, name = nextKind, nextName
			if err := builder.begin(kind, name); err != nil {
				return Manifest{}, err
			}
		}
		key := props["source_key"]
		if key.Kind != model.ValueInteger {
			return Manifest{}, errors.New("source key lost its integer type")
		}
		encoded, err := model.EncodeProperties(props)
		if err != nil {
			return Manifest{}, err
		}
		line := vertexLine(name, key.Integer, id, encoded)
		if kind == "e" {
			line = edgeLine(name, key.Integer, id, start, end, encoded)
		}
		if err := builder.add(key.Integer, line); err != nil {
			return Manifest{}, err
		}
	}
	if kind == "" {
		return Manifest{}, errors.New("source fixture is empty")
	}
	if err := builder.end(); err != nil {
		return Manifest{}, err
	}
	return builder.result(role, fixtureRoot, "", ""), nil
}
