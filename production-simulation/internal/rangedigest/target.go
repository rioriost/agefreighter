package rangedigest

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/jackc/pgx/v5"
	fixturemodel "github.com/rioriost/agefreighter/production-simulation/internal/fixture"
)

func TargetManifest(
	ctx context.Context,
	dsn string,
	manifestPath string,
	jobID string,
	rangeRows int64,
) (Manifest, error) {
	return targetManifest(ctx, dsn, manifestPath, jobID, rangeRows, "")
}

// P1TargetManifest compares the bounded P1 fixture independently of ingestion
// order. P3 deliberately keeps its existing streaming memory profile.
func P1TargetManifest(ctx context.Context, dsn, manifestPath, jobID string, rangeRows int64) (Manifest, error) {
	return targetManifest(ctx, dsn, manifestPath, jobID, rangeRows, fixturemodel.PhaseP1)
}

// TinyTargetManifest admits unordered cross-partition reads only at the
// separately approved tiny bound, without widening the P1 or P3 entry points.
func TinyTargetManifest(ctx context.Context, dsn, manifestPath, jobID string, rangeRows int64) (Manifest, error) {
	return targetManifest(ctx, dsn, manifestPath, jobID, rangeRows, fixturemodel.PhaseTiny)
}

func validateTargetOrdering(plan fixturemodel.Plan, phase fixturemodel.Phase) error {
	if phase == fixturemodel.PhaseP1 && (plan.Phase != phase || plan.VertexTotal != 1_600_000 || plan.EdgeTotal != 4_000_000) {
		return errors.New("unordered target digest is restricted to the bounded P1 fixture")
	}
	if phase == fixturemodel.PhaseTiny && (plan.Phase != phase || plan.VertexTotal != 160 || plan.EdgeTotal != 400) {
		return errors.New("unordered target digest is restricted to the approved tiny fixture")
	}
	if phase != "" && phase != fixturemodel.PhaseP1 && phase != fixturemodel.PhaseTiny {
		return errors.New("unsupported unordered target fixture")
	}
	return nil
}

func targetManifest(ctx context.Context, dsn, manifestPath, jobID string, rangeRows int64, unorderedPhase fixturemodel.Phase) (Manifest, error) {
	if ctx == nil {
		return Manifest{}, errors.New("context is required")
	}
	if dsn == "" || jobID == "" {
		return Manifest{}, errors.New("target DSN and job ID are required")
	}
	fixtureManifest, err := fixturemodel.Verify(manifestPath)
	if err != nil {
		return Manifest{}, err
	}
	if err := validateTargetOrdering(fixtureManifest.Plan, unorderedPhase); err != nil {
		return Manifest{}, err
	}
	builder, err := newRangeBuilder(rangeRows)
	if err != nil {
		return Manifest{}, err
	}
	connection, err := pgx.Connect(ctx, dsn)
	if err != nil {
		return Manifest{}, fmt.Errorf("connect to target: %w", err)
	}
	defer connection.Close(context.Background())
	if _, err := connection.Exec(ctx, `
		SET search_path = ag_catalog, "$user", public;
		SET max_parallel_workers_per_gather = 0;
		SET enable_hashjoin = off;
		SET enable_mergejoin = off;
		SET enable_sort = off`); err != nil {
		return Manifest{}, fmt.Errorf("initialize AGE session: %w", err)
	}

	var status, graph string
	var generationID int64
	err = connection.QueryRow(ctx, `
		SELECT job.status, generation.graph_generation_id, generation.graph_name
		FROM agefreighter_meta.load_job job
		JOIN agefreighter_meta.graph_generation generation
		  ON generation.graph_generation_id = job.graph_generation_id
		WHERE job.job_id = $1::uuid`, jobID).Scan(&status, &generationID, &graph)
	if err != nil {
		return Manifest{}, fmt.Errorf("resolve committed target generation: %w", err)
	}
	if status != "committed" {
		return Manifest{}, fmt.Errorf("target job status is %q, expected committed", status)
	}

	endpoints := newTargetEndpointIndex()
	vertices := make(map[string]fixturemodel.VertexSpec, len(fixtureManifest.Plan.VertexSpecs))
	for _, spec := range fixtureManifest.Plan.VertexSpecs {
		vertices[spec.Label] = spec
	}

	if unorderedPhase == "" {
		workerCount := len(fixtureManifest.Plan.VertexSpecs)
		if len(fixtureManifest.Plan.EdgeSpecs) > workerCount {
			workerCount = len(fixtureManifest.Plan.EdgeSpecs)
		}
		conns := make([]*pgx.Conn, workerCount)
		conns[0] = connection
		for i := 1; i < workerCount; i++ {
			c, err := pgx.Connect(ctx, dsn)
			if err != nil {
				return Manifest{}, fmt.Errorf("connect target worker %d: %w", i, err)
			}
			defer c.Close(context.Background())
			if _, err := c.Exec(ctx, `
				SET search_path = ag_catalog, "$user", public;
				SET max_parallel_workers_per_gather = 0;
				SET enable_hashjoin = off;
				SET enable_mergejoin = off;
				SET enable_sort = off`); err != nil {
				return Manifest{}, fmt.Errorf("initialize AGE session %d: %w", i, err)
			}
			conns[i] = c
		}

		vCount := len(fixtureManifest.Plan.VertexSpecs)
		vBuilders := make([]*rangeBuilder, vCount)
		vEndpoints := make([]*targetEndpointIndex, vCount)
		vErrs := make([]error, vCount)
		vCtx, cancelV := context.WithCancel(ctx)
		var vWG sync.WaitGroup
		for i, spec := range fixtureManifest.Plan.VertexSpecs {
			vWG.Add(1)
			go func(idx int, spec fixturemodel.VertexSpec, conn *pgx.Conn) {
				defer vWG.Done()
				subBuilder, err := newRangeBuilder(rangeRows)
				if err != nil {
					vErrs[idx] = err
					cancelV()
					return
				}
				subEndpoints := newTargetEndpointIndex()
				labelGeneration, err := resolveLabelGeneration(vCtx, conn, generationID, spec.Label, "v")
				if err != nil {
					vErrs[idx] = err
					cancelV()
					return
				}
				if err := subBuilder.begin("v", spec.Label); err != nil {
					vErrs[idx] = err
					cancelV()
					return
				}
				rows, err := conn.Query(vCtx, fmt.Sprintf(`
					SELECT identity.graph_id, physical.properties::text
					FROM agefreighter_meta.vertex_identity identity
					JOIN %s physical
					  ON physical.id = identity.graph_id::text::ag_catalog.graphid
					WHERE identity.graph_generation_id = $1
					  AND identity.label_generation_id = $2
					ORDER BY identity.graph_id`,
					pgx.Identifier{graph, spec.Label}.Sanitize(),
				), generationID, labelGeneration)
				if err != nil {
					vErrs[idx] = fmt.Errorf("query target vertex %q: %w", spec.Label, err)
					cancelV()
					return
				}
				count, err := digestTargetVertices(vCtx, rows, spec.Label, subBuilder, subEndpoints)
				if err != nil {
					vErrs[idx] = err
					cancelV()
					return
				}
				if count != spec.Count {
					vErrs[idx] = fmt.Errorf("target vertex %q rows=%d expected=%d", spec.Label, count, spec.Count)
					cancelV()
					return
				}
				if err := subBuilder.end(); err != nil {
					vErrs[idx] = err
					cancelV()
					return
				}
				vBuilders[idx] = subBuilder
				vEndpoints[idx] = subEndpoints
			}(i, spec, conns[i])
		}
		vWG.Wait()
		cancelV()
		for _, err := range vErrs {
			if err != nil {
				return Manifest{}, err
			}
		}
		for i, spec := range fixtureManifest.Plan.VertexSpecs {
			builder.appendBuilder(vBuilders[i])
			if entry := vEndpoints[i].labels[spec.Label]; entry != nil {
				endpoints.labels[spec.Label] = entry
			}
		}

		eCount := len(fixtureManifest.Plan.EdgeSpecs)
		eBuilders := make([]*rangeBuilder, eCount)
		eErrs := make([]error, eCount)
		eCtx, cancelE := context.WithCancel(ctx)
		var eWG sync.WaitGroup
		for i, spec := range fixtureManifest.Plan.EdgeSpecs {
			eWG.Add(1)
			go func(idx int, spec fixturemodel.EdgeSpec, conn *pgx.Conn) {
				defer eWG.Done()
				subBuilder, err := newRangeBuilder(rangeRows)
				if err != nil {
					eErrs[idx] = err
					cancelE()
					return
				}
				labelGeneration, err := resolveLabelGeneration(eCtx, conn, generationID, spec.Type, "e")
				if err != nil {
					eErrs[idx] = err
					cancelE()
					return
				}
				if err := subBuilder.begin("e", spec.Type); err != nil {
					eErrs[idx] = err
					cancelE()
					return
				}
				rows, err := conn.Query(eCtx, fmt.Sprintf(`
					SELECT physical.properties::text,
					       identity.start_graph_id,
					       identity.end_graph_id
					FROM agefreighter_meta.edge_identity identity
					JOIN %s physical
					  ON physical.id = identity.graph_id::text::ag_catalog.graphid
					WHERE identity.graph_generation_id = $1
					  AND identity.label_generation_id = $2
					ORDER BY identity.graph_id`,
					pgx.Identifier{graph, spec.Type}.Sanitize(),
				), generationID, labelGeneration)
				if err != nil {
					eErrs[idx] = fmt.Errorf("query target edge %q: %w", spec.Type, err)
					cancelE()
					return
				}
				count, err := digestTargetEdges(
					eCtx, rows, spec, vertices, subBuilder, endpoints,
				)
				if err != nil {
					eErrs[idx] = err
					cancelE()
					return
				}
				if count != spec.Count {
					eErrs[idx] = fmt.Errorf("target edge %q rows=%d expected=%d", spec.Type, count, spec.Count)
					cancelE()
					return
				}
				if err := subBuilder.end(); err != nil {
					eErrs[idx] = err
					cancelE()
					return
				}
				eBuilders[idx] = subBuilder
			}(i, spec, conns[i])
		}
		eWG.Wait()
		cancelE()
		for _, err := range eErrs {
			if err != nil {
				return Manifest{}, err
			}
		}
		for i := range fixtureManifest.Plan.EdgeSpecs {
			builder.appendBuilder(eBuilders[i])
		}
		return builder.result("apache-age", fixtureManifest.RootSHA256, graph, jobID), nil
	}

	for _, spec := range fixtureManifest.Plan.VertexSpecs {
		labelGeneration, err := resolveLabelGeneration(ctx, connection, generationID, spec.Label, "v")
		if err != nil {
			return Manifest{}, err
		}
		if err := builder.begin("v", spec.Label); err != nil {
			return Manifest{}, err
		}
		// P3 may use Neo4j internal IDs for migration-time correlation. Canonical
		// fixture identity is the visible external_id property, so the independent
		// digest must not substitute vertex_identity.external_id for graph content.
		rows, err := connection.Query(ctx, fmt.Sprintf(`
			SELECT identity.graph_id, physical.properties::text
			FROM agefreighter_meta.vertex_identity identity
			JOIN %s physical
			  ON physical.id = identity.graph_id::text::ag_catalog.graphid
			WHERE identity.graph_generation_id = $1
			  AND identity.label_generation_id = $2
			ORDER BY identity.graph_id`,
			pgx.Identifier{graph, spec.Label}.Sanitize(),
		), generationID, labelGeneration)
		if err != nil {
			return Manifest{}, fmt.Errorf("query target vertex %q: %w", spec.Label, err)
		}
		sink := targetSink(builder, unorderedPhase != "", spec.Count)
		count, err := digestTargetVertices(ctx, rows, spec.Label, sink, endpoints)
		if err != nil {
			return Manifest{}, err
		}
		if count != spec.Count {
			return Manifest{}, fmt.Errorf("target vertex %q rows=%d expected=%d", spec.Label, count, spec.Count)
		}
		if err := finishTargetSink(ctx, sink); err != nil {
			return Manifest{}, err
		}
		if err := builder.end(); err != nil {
			return Manifest{}, err
		}
	}

	for _, spec := range fixtureManifest.Plan.EdgeSpecs {
		labelGeneration, err := resolveLabelGeneration(ctx, connection, generationID, spec.Type, "e")
		if err != nil {
			return Manifest{}, err
		}
		if err := builder.begin("e", spec.Type); err != nil {
			return Manifest{}, err
		}
		// Resolve endpoint GraphIDs through the bounded source-key index built while
		// digesting visible vertices. This avoids trusting operational Neo4j IDs or
		// issuing two target-side endpoint joins for every relationship.
		rows, err := connection.Query(ctx, fmt.Sprintf(`
			SELECT physical.properties::text,
			       identity.start_graph_id,
			       identity.end_graph_id
			FROM agefreighter_meta.edge_identity identity
			JOIN %s physical
			  ON physical.id = identity.graph_id::text::ag_catalog.graphid
			WHERE identity.graph_generation_id = $1
			  AND identity.label_generation_id = $2
			ORDER BY identity.graph_id`,
			pgx.Identifier{graph, spec.Type}.Sanitize(),
		), generationID, labelGeneration)
		if err != nil {
			return Manifest{}, fmt.Errorf("query target edge %q: %w", spec.Type, err)
		}
		sink := targetSink(builder, unorderedPhase != "", spec.Count)
		count, err := digestTargetEdges(
			ctx, rows, spec, vertices, sink, endpoints,
		)
		if err != nil {
			return Manifest{}, err
		}
		if count != spec.Count {
			return Manifest{}, fmt.Errorf("target edge %q rows=%d expected=%d", spec.Type, count, spec.Count)
		}
		if err := finishTargetSink(ctx, sink); err != nil {
			return Manifest{}, err
		}
		if err := builder.end(); err != nil {
			return Manifest{}, err
		}
	}

	return builder.result("apache-age", fixtureManifest.RootSHA256, graph, jobID), nil
}

func resolveLabelGeneration(
	ctx context.Context,
	connection interface {
		Query(context.Context, string, ...any) (pgx.Rows, error)
	},
	graphGeneration int64,
	name string,
	kind string,
) (int64, error) {
	rows, err := connection.Query(ctx, `
		SELECT label_generation_id
		FROM agefreighter_meta.label_generation
		WHERE graph_generation_id = $1
		  AND label_name = $2
		  AND kind = $3
		ORDER BY mapping_generation`, graphGeneration, name, kind)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var values []int64
	for rows.Next() {
		var value int64
		if err := rows.Scan(&value); err != nil {
			return 0, err
		}
		values = append(values, value)
	}
	if err := rows.Err(); err != nil {
		return 0, err
	}
	if len(values) != 1 {
		return 0, fmt.Errorf("target label %q/%s has %d generations, expected one", name, kind, len(values))
	}
	return values[0], nil
}

func digestTargetVertices(
	ctx context.Context,
	rows pgx.Rows,
	label string,
	builder canonicalSink,
	endpoints *targetEndpointIndex,
) (int64, error) {
	defer rows.Close()
	var count int64
	for rows.Next() {
		if err := ctx.Err(); err != nil {
			return count, err
		}
		var graphID int64
		var rawProperties string
		if err := rows.Scan(&graphID, &rawProperties); err != nil {
			return count, err
		}
		key, canonical, err := canonicalTargetVertex(label, rawProperties)
		if err != nil {
			return count, fmt.Errorf("target vertex %q row %d: %w", label, count+1, err)
		}
		if err := builder.add(key, canonical); err != nil {
			return count, err
		}
		if err := endpoints.add(label, graphID, key); err != nil {
			return count, fmt.Errorf("target vertex %q row %d: %w", label, count+1, err)
		}
		count++
	}
	return count, rows.Err()
}

func digestTargetEdges(
	ctx context.Context,
	rows pgx.Rows,
	spec fixturemodel.EdgeSpec,
	vertices map[string]fixturemodel.VertexSpec,
	builder canonicalSink,
	endpoints *targetEndpointIndex,
) (int64, error) {
	defer rows.Close()
	var count int64
	for rows.Next() {
		if err := ctx.Err(); err != nil {
			return count, err
		}
		var rawProperties string
		var startGraphID, endGraphID int64
		if err := rows.Scan(&rawProperties, &startGraphID, &endGraphID); err != nil {
			return count, err
		}
		startKey, err := endpoints.lookup(spec.Start, startGraphID)
		if err != nil {
			return count, fmt.Errorf("target edge %q row %d start: %w", spec.Type, count+1, err)
		}
		endKey, err := endpoints.lookup(spec.End, endGraphID)
		if err != nil {
			return count, fmt.Errorf("target edge %q row %d end: %w", spec.Type, count+1, err)
		}
		startExternalID, err := fixtureExternalID(vertices[spec.Start], startKey)
		if err != nil {
			return count, fmt.Errorf("target edge %q row %d start: %w", spec.Type, count+1, err)
		}
		endExternalID, err := fixtureExternalID(vertices[spec.End], endKey)
		if err != nil {
			return count, fmt.Errorf("target edge %q row %d end: %w", spec.Type, count+1, err)
		}
		key, canonical, err := canonicalTargetEdge(
			spec.Type, rawProperties, startExternalID, endExternalID,
		)
		if err != nil {
			return count, fmt.Errorf("target edge %q row %d: %w", spec.Type, count+1, err)
		}
		if err := builder.add(key, canonical); err != nil {
			return count, err
		}
		count++
	}
	return count, rows.Err()
}

func canonicalTargetVertex(label, rawProperties string) (int64, []byte, error) {
	properties, encoded, err := canonicalJSONProperties(rawProperties)
	if err != nil {
		return 0, nil, err
	}
	key, err := integerProperty(properties, "source_key")
	if err != nil {
		return 0, nil, err
	}
	externalID, err := stringProperty(properties, "external_id")
	if err != nil {
		return 0, nil, err
	}
	return key, vertexLine(label, key, externalID, encoded), nil
}

func canonicalTargetEdge(
	label string,
	rawProperties string,
	startExternalID string,
	endExternalID string,
) (int64, []byte, error) {
	properties, encoded, err := canonicalJSONProperties(rawProperties)
	if err != nil {
		return 0, nil, err
	}
	key, err := integerProperty(properties, "source_key")
	if err != nil {
		return 0, nil, err
	}
	externalID, err := stringProperty(properties, "relationship_id")
	if err != nil {
		return 0, nil, err
	}
	return key, edgeLine(
		label, key, externalID, startExternalID, endExternalID, encoded,
	), nil
}
