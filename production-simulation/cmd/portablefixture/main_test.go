package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/portable"
)

func TestVerifyAppendAndUpsertAgainstPinnedBase(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	base := filepath.Join(root, "base")
	if _, err := fixture.Generate(ctx, fixture.GenerateConfig{
		Phase: fixture.PhaseP0, Seed: 20260829, Shards: 1, Workers: 2, Output: base,
	}); err != nil {
		t.Fatal(err)
	}
	base = filepath.Join(base, "manifest.json")
	for _, kind := range []fixture.DeltaKind{fixture.DeltaAppend, fixture.DeltaUpsert} {
		t.Run(string(kind), func(t *testing.T) {
			raw := filepath.Join(root, string(kind))
			if _, err := fixture.GenerateDelta(ctx, base, raw, kind); err != nil {
				t.Fatal(err)
			}
			delta, output := filepath.Join(raw, "manifest.json"), raw+"-portable"
			exported, err := portable.Export(ctx, delta, output)
			if err != nil {
				t.Fatal(err)
			}
			if err := verify(ctx, "", delta, output, exported); err == nil {
				t.Fatal("delta parity must not silently skip its original base")
			}
			if err := verify(ctx, delta, delta, output, exported); err == nil {
				t.Fatal("accepted a delta as the original base")
			}
			if err := verify(ctx, base, delta, output, exported); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Join(output, "canonical-verification.json")); err != nil {
				t.Fatal(err)
			}
		})
	}
}
