package architecture_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type implRef struct {
	File   string `json:"file"`
	Symbol string `json:"symbol"`
}

type actionMapping struct {
	TLAAction   string   `json:"tlaAction"`
	Description string   `json:"description"`
	GoImpl      *implRef `json:"goImpl,omitempty"`
	TSImpl      *implRef `json:"tsImpl,omitempty"`
	Test        *implRef `json:"test,omitempty"`
}

type invariantMapping struct {
	TLAInvariant string   `json:"tlaInvariant"`
	Description  string   `json:"description"`
	GoImpl       *implRef `json:"goImpl,omitempty"`
	TSImpl       *implRef `json:"tsImpl,omitempty"`
}

type transitionMap struct {
	Spec       string             `json:"spec"`
	Config     string             `json:"config"`
	Actions    []actionMapping    `json:"actions"`
	Invariants []invariantMapping `json:"invariants"`
}

// TestTLASpecToCodeTraceability verifies that every TLA+ action and invariant
// in formal/tla/Runner.tla and formal/tla/Runner.cfg is mapped in
// quality/transition-map.json and resolves to real Go/TypeScript symbols and tests.
func TestTLASpecToCodeTraceability(t *testing.T) {
	root := findModuleRoot(t)

	rawMap, err := os.ReadFile(filepath.Join(root, "quality", "transition-map.json"))
	if err != nil {
		t.Fatalf("read transition-map.json: %v", err)
	}
	var tm transitionMap
	if err := json.Unmarshal(rawMap, &tm); err != nil {
		t.Fatalf("unmarshal transition-map.json: %v", err)
	}

	specBytes, err := os.ReadFile(filepath.Join(root, tm.Spec))
	if err != nil {
		t.Fatalf("read TLA spec %s: %v", tm.Spec, err)
	}
	specText := string(specBytes)

	cfgBytes, err := os.ReadFile(filepath.Join(root, tm.Config))
	if err != nil {
		t.Fatalf("read TLA config %s: %v", tm.Config, err)
	}
	cfgText := string(cfgBytes)

	mappedActions := make(map[string]bool, len(tm.Actions))
	for _, a := range tm.Actions {
		if a.TLAAction == "" {
			t.Fatal("empty tlaAction in transition-map.json")
		}
		mappedActions[a.TLAAction] = true
		if !strings.Contains(specText, a.TLAAction) {
			t.Errorf("TLA action %q not found in %s", a.TLAAction, tm.Spec)
		}
		if a.GoImpl == nil && a.TSImpl == nil {
			t.Errorf("TLA action %q must reference at least one Go or TS implementation", a.TLAAction)
		}
		verifyImplRef(t, root, a.TLAAction+" goImpl", a.GoImpl)
		verifyImplRef(t, root, a.TLAAction+" tsImpl", a.TSImpl)
		verifyImplRef(t, root, a.TLAAction+" test", a.Test)
	}

	mappedInvariants := make(map[string]bool, len(tm.Invariants))
	for _, inv := range tm.Invariants {
		if inv.TLAInvariant == "" {
			t.Fatal("empty tlaInvariant in transition-map.json")
		}
		mappedInvariants[inv.TLAInvariant] = true
		if !strings.Contains(specText, inv.TLAInvariant+" ==") {
			t.Errorf("TLA invariant %q definition not found in %s", inv.TLAInvariant, tm.Spec)
		}
		if !strings.Contains(cfgText, inv.TLAInvariant) {
			t.Errorf("TLA invariant %q not enabled in %s", inv.TLAInvariant, tm.Config)
		}
		verifyImplRef(t, root, inv.TLAInvariant+" goImpl", inv.GoImpl)
		verifyImplRef(t, root, inv.TLAInvariant+" tsImpl", inv.TSImpl)
	}

	// Ensure every invariant listed under INVARIANTS in Runner.cfg is covered in transition-map.json.
	inInvariantsSection := false
	for _, line := range strings.Split(cfgText, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "\\*") {
			continue
		}
		if trimmed == "INVARIANTS" {
			inInvariantsSection = true
			continue
		}
		if strings.HasPrefix(trimmed, "SPECIFICATION ") || strings.HasPrefix(trimmed, "CONSTANTS") {
			inInvariantsSection = false
			continue
		}
		if strings.HasPrefix(trimmed, "INVARIANT ") {
			invName := strings.TrimSpace(strings.TrimPrefix(trimmed, "INVARIANT "))
			if !mappedInvariants[invName] {
				t.Errorf("Runner.cfg invariant %q is missing from quality/transition-map.json", invName)
			}
		} else if inInvariantsSection {
			if !mappedInvariants[trimmed] {
				t.Errorf("Runner.cfg invariant %q is missing from quality/transition-map.json", trimmed)
			}
		}
	}
}

func verifyImplRef(t *testing.T, root, label string, ref *implRef) {
	t.Helper()
	if ref == nil {
		return
	}
	content, err := os.ReadFile(filepath.Join(root, ref.File))
	if err != nil {
		t.Errorf("%s: cannot read %s: %v", label, ref.File, err)
		return
	}
	if !strings.Contains(string(content), ref.Symbol) {
		t.Errorf("%s: symbol %q not found in %s", label, ref.Symbol, ref.File)
	}
}
