package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"syscall"

	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

func main() {
	manifest := flag.String("manifest", "", "verified production-simulation fixture manifest")
	base := flag.String("base-manifest", "", "original manifest for standalone append or upsert connector parity")
	output := flag.String("output", "", "new portable fixture directory")
	format := flag.String("cosmos-format", "explicit", "explicit or gremlin (offline round-trip verification)")
	flag.Parse()
	if flag.NArg() != 0 || *manifest == "" || *output == "" || (*format != "explicit" && *format != "gremlin") {
		flag.Usage()
		os.Exit(2)
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	export := portable.Export
	if *format == "gremlin" {
		export = portable.ExportGremlin
	}
	result, err := export(ctx, *manifest, *output)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := verify(ctx, *base, *manifest, *output, result); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if *format == "gremlin" {
		if err := verifyGremlin(ctx, *base, *manifest, *output, result); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func verifyGremlin(ctx context.Context, base, input, output string, result portable.Manifest) error {
	var expected, actual rangedigest.Manifest
	var err error
	if base == "" {
		expected, err = rangedigest.GremlinFixtureManifest(ctx, input, 100_000)
	} else {
		expected, err = rangedigest.GremlinDeltaFixtureManifest(ctx, base, input, 100_000)
	}
	if err != nil {
		return err
	}
	if base == "" {
		actual, err = rangedigest.GremlinDocumentsManifest(ctx, output, result, 100_000)
	} else {
		actual, err = rangedigest.GremlinDeltaDocumentsManifest(ctx, output, input, result, 100_000)
	}
	if err != nil {
		return err
	}
	comparison, err := rangedigest.CompareOfflineGremlin(expected, actual)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(output, "gremlin-canonical-verification.json"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	err = json.NewEncoder(f).Encode(map[string]any{"scope": "offline-source-decoder-only", "comparison": comparison, "expected": expected, "actual": actual})
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}

func verify(ctx context.Context, base, input, output string, result portable.Manifest) error {
	var expected rangedigest.Manifest
	var err error
	if base == "" {
		expected, err = rangedigest.FixtureManifest(ctx, input, 100_000)
	} else {
		expected, err = rangedigest.DeltaFixtureManifest(ctx, base, input, 100_000)
	}
	if err != nil {
		return err
	}
	source := result.CSVSource()
	for i := range source.Vertices {
		source.Vertices[i].Path = filepath.Join(output, source.Vertices[i].Path)
	}
	for i := range source.Edges {
		source.Edges[i].Path = filepath.Join(output, source.Edges[i].Path)
	}
	actual, err := rangedigest.CSVManifest(ctx, source, result.FixtureRoot, 100_000)
	if err != nil {
		return err
	}
	if expected.RootSHA256 != actual.RootSHA256 || expected.RecordCount != actual.RecordCount || !slices.Equal(expected.Leaves, actual.Leaves) {
		return fmt.Errorf("portable CSV canonical mismatch")
	}
	f, err := os.OpenFile(filepath.Join(output, "canonical-verification.json"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	err = json.NewEncoder(f).Encode(map[string]any{"outcome": "pass", "expected": expected, "actual": actual})
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}
