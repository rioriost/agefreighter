package main

import (
	"bytes"
	"context"
	"path/filepath"
	"testing"

	fixturemodel "github.com/rioriost/agefreighter/production-simulation/internal/fixture"
	"github.com/rioriost/agefreighter/production-simulation/internal/rangedigest"
)

func TestFixtureAndCompareCommands(t *testing.T) {
	t.Parallel()

	root := filepath.Join(t.TempDir(), "fixture")
	_, err := fixturemodel.Generate(context.Background(), fixturemodel.GenerateConfig{
		Phase: fixturemodel.PhaseTiny, Output: root, Shards: 2, Workers: 2, Seed: 7,
	})
	if err != nil {
		t.Fatal(err)
	}
	expected := filepath.Join(t.TempDir(), "expected.json")
	var stdout, stderr bytes.Buffer
	if exitCode := run(context.Background(), []string{
		"fixture", "--manifest", filepath.Join(root, "manifest.json"),
		"--range-rows", "50", "--output", expected,
	}, &stdout, &stderr); exitCode != 0 {
		t.Fatalf("fixture exit=%d stderr=%s", exitCode, stderr.String())
	}
	if stdout.Len() == 0 {
		t.Fatal("fixture command omitted its summary")
	}

	stdout.Reset()
	stderr.Reset()
	if exitCode := run(context.Background(), []string{
		"compare", "--expected", expected, "--actual", expected,
	}, &stdout, &stderr); exitCode == 0 {
		t.Fatal("compare accepted a fixture manifest in the target role")
	}
}

func TestRunRejectsUnknownCommand(t *testing.T) {
	t.Parallel()

	var stdout, stderr bytes.Buffer
	if exitCode := run(context.Background(), []string{"unknown"}, &stdout, &stderr); exitCode != 1 {
		t.Fatalf("exit = %d, stderr=%s", exitCode, stderr.String())
	}
}

func TestCompareGremlinManifests(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	root := filepath.Join(dir, "fixture")
	if _, err := fixturemodel.Generate(t.Context(), fixturemodel.GenerateConfig{
		Phase: fixturemodel.PhaseTiny, Output: root, Shards: 2, Workers: 2, Seed: 7,
	}); err != nil {
		t.Fatal(err)
	}
	expected, actual := filepath.Join(dir, "expected.json"), filepath.Join(dir, "actual.json")
	var stdout, stderr bytes.Buffer
	if code := run(t.Context(), []string{
		"fixture", "--gremlin", "--manifest", filepath.Join(root, "manifest.json"), "--output", expected,
	}, &stdout, &stderr); code != 0 {
		t.Fatalf("fixture exit=%d stderr=%s", code, stderr.String())
	}
	var target rangedigest.Manifest
	if err := readJSON(expected, &target); err != nil {
		t.Fatal(err)
	}
	target.Source = "apache-age"
	if err := writeNewJSON(actual, target); err != nil {
		t.Fatal(err)
	}
	args := []string{"compare", "--expected", expected, "--actual", actual}
	if code := run(t.Context(), args, &stdout, &stderr); code != 1 {
		t.Fatalf("ordinary comparison accepted partition-qualified manifests; exit=%d", code)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run(t.Context(), append(args, "--gremlin"), &stdout, &stderr); code != 0 {
		t.Fatalf("Gremlin comparison exit=%d stderr=%s", code, stderr.String())
	}
}
