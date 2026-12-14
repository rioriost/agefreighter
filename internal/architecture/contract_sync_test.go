package architecture_test

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rioriost/agefreighter/internal/report"
	"github.com/rioriost/agefreighter/internal/runner"
)

func TestRunnerProtocolAndExtensionActionContractSync(t *testing.T) {
	root := findModuleRoot(t)

	protocolBytes, err := os.ReadFile(filepath.Join(root, "internal", "runner", "protocol.go"))
	if err != nil {
		t.Fatalf("read protocol.go: %v", err)
	}
	guestBytes, err := os.ReadFile(filepath.Join(root, "extensions", "vscode", "src", "core", "runnerGuest.ts"))
	if err != nil {
		t.Fatalf("read runnerGuest.ts: %v", err)
	}

	goCaseRe := regexp.MustCompile(`switch request\.Action \{\s*case ([^\n:]+):`)
	goMatch := goCaseRe.FindSubmatch(protocolBytes)
	if goMatch == nil {
		t.Fatal("failed to locate switch request.Action case list in internal/runner/protocol.go")
	}
	goActions := extractQuotedLiterals(string(goMatch[1]))

	tsUnionRe := regexp.MustCompile(`action:\s*([^\n;]+);`)
	tsMatch := tsUnionRe.FindSubmatch(guestBytes)
	if tsMatch == nil {
		t.Fatal("failed to locate GuestCommand.action union in extensions/vscode/src/core/runnerGuest.ts")
	}
	tsUnionActions := extractQuotedLiterals(string(tsMatch[1]))

	tsDispatchRe := regexp.MustCompile(`!\[([^\]]+)\]\.includes\(request\.action\)`)
	tsDispatchMatch := tsDispatchRe.FindSubmatch(guestBytes)
	if tsDispatchMatch == nil {
		t.Fatal("failed to locate dispatchGuest request.action allowlist in extensions/vscode/src/core/runnerGuest.ts")
	}
	tsDispatchActions := extractQuotedLiterals(string(tsDispatchMatch[1]))

	slices.Sort(goActions)
	slices.Sort(tsUnionActions)
	slices.Sort(tsDispatchActions)

	if !slices.Equal(goActions, tsUnionActions) {
		t.Fatalf("runner actions mismatch between Go protocol.go (%v) and TS GuestCommand union (%v)", goActions, tsUnionActions)
	}
	if !slices.Equal(goActions, tsDispatchActions) {
		t.Fatalf("runner actions mismatch between Go protocol.go (%v) and TS dispatchGuest allowlist (%v)", goActions, tsDispatchActions)
	}
}

func TestReadinessCapabilitiesMatchExtensionExpectations(t *testing.T) {
	root := findModuleRoot(t)

	readinessBytes, err := os.ReadFile(filepath.Join(root, "internal", "runner", "readiness.go"))
	if err != nil {
		t.Fatalf("read readiness.go: %v", err)
	}
	capBlockRe := regexp.MustCompile(`Capabilities:\s*\[\]string\{([^}]+)\}`)
	capMatch := capBlockRe.FindSubmatch(readinessBytes)
	if capMatch == nil {
		t.Fatal("failed to locate Capabilities slice in internal/runner/readiness.go")
	}
	advertised := extractQuotedLiterals(string(capMatch[1]))

	requiredByExtension := []string{
		"csv-inventory-v1",
		"csv-migration-v1",
		"neo4j-inventory-v1",
		"neo4j-migration-v1",
		"postgresql-inventory-v1",
		"postgresql-migration-v1",
		"postgresql-catalog-v1",
		"cosmos-nosql-inventory-v1",
		"cosmos-nosql-migration-v1",
		"postgresql-native-floats-v1",
		"cosmos-explicit-property-types-v1",
		"resume-inspection-v1",
		"explicit-resume-v1",
	}

	for _, capName := range requiredByExtension {
		if !slices.Contains(advertised, capName) {
			t.Errorf("capability %q required by VS Code extension is missing from internal/runner/readiness.go", capName)
		}
	}
}

func TestContractDecodeFailClosedBoundaries(t *testing.T) {
	now := time.Date(2026, 4, 21, 0, 0, 0, 0, time.UTC).Format(time.RFC3339)

	invalidReports := []struct {
		name    string
		payload string
	}{
		{
			name:    "unsupported schemaVersion",
			payload: `{"schemaVersion":2,"command":"validate","agefreighterVersion":"2.4.2","generatedAt":"` + now + `","outcome":"pass","checks":[],"warnings":[],"errors":[],"incompleteChecks":[],"sections":[]}`,
		},
		{
			name:    "unknown field rejected",
			payload: `{"schemaVersion":1,"command":"validate","agefreighterVersion":"2.4.2","generatedAt":"` + now + `","outcome":"pass","checks":[],"warnings":[],"errors":[],"incompleteChecks":[],"sections":[],"unexpected":true}`,
		},
		{
			name:    "invalid outcome value",
			payload: `{"schemaVersion":1,"command":"validate","agefreighterVersion":"2.4.2","generatedAt":"` + now + `","outcome":"unknown-outcome","checks":[],"warnings":[],"errors":[],"incompleteChecks":[],"sections":[]}`,
		},
		{
			name:    "trailing json token rejected",
			payload: `{"schemaVersion":1,"command":"validate","agefreighterVersion":"2.4.2","generatedAt":"` + now + `","outcome":"pass","checks":[],"warnings":[],"errors":[],"incompleteChecks":[],"sections":[]}{"extra":1}`,
		},
	}

	for _, tc := range invalidReports {
		t.Run("report_"+tc.name, func(t *testing.T) {
			if _, err := report.Decode([]byte(tc.payload)); err == nil {
				t.Fatalf("expected report.Decode to reject %s, but it succeeded", tc.name)
			}
		})
	}

	invalidRunnerRequests := []struct {
		name    string
		payload string
	}{
		{
			name:    "unsupported version",
			payload: `{"version":2,"workflow":"11111111-1111-4111-8111-111111111111","operation":"22222222-2222-4222-8222-222222222222","action":"ready"}`,
		},
		{
			name:    "non-uuid workflow",
			payload: `{"version":1,"workflow":"../traversal","operation":"22222222-2222-4222-8222-222222222222","action":"ready"}`,
		},
		{
			name:    "disallowed action",
			payload: `{"version":1,"workflow":"11111111-1111-4111-8111-111111111111","operation":"22222222-2222-4222-8222-222222222222","action":"exec-shell"}`,
		},
		{
			name:    "unknown field",
			payload: `{"version":1,"workflow":"11111111-1111-4111-8111-111111111111","operation":"22222222-2222-4222-8222-222222222222","action":"ready","injected":true}`,
		},
		{
			name:    "read-only action with secrets",
			payload: `{"version":1,"workflow":"11111111-1111-4111-8111-111111111111","operation":"22222222-2222-4222-8222-222222222222","action":"status","secrets":{"AGEFREIGHTER_TARGET_DSN":"secret"}}`,
		},
	}

	for _, tc := range invalidRunnerRequests {
		t.Run("runner_"+tc.name, func(t *testing.T) {
			if _, err := runner.Decode(bytes.NewReader([]byte(tc.payload))); err == nil {
				t.Fatalf("expected runner.Decode to reject %s, but it succeeded", tc.name)
			}
		})
	}
}

func extractQuotedLiterals(input string) []string {
	re := regexp.MustCompile(`"([^"]+)"`)
	matches := re.FindAllStringSubmatch(input, -1)
	out := make([]string, 0, len(matches))
	for _, m := range matches {
		val := strings.TrimSpace(m[1])
		if val != "" && !slices.Contains(out, val) {
			out = append(out, val)
		}
	}
	return out
}
