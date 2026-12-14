package architecture_test

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strings"
	"testing"
)

func TestProductionGoASTQualityInvariants(t *testing.T) {
	root := findModuleRoot(t)
	fset := token.NewFileSet()

	criticalAssignedCalls := map[string]bool{
		"replaceJSON":  true,
		"writeNew":     true,
		"writeNewJSON": true,
		"Rename":       true,
		"Commit":       true,
		"Sync":         true,
	}

	forbiddenImports := map[string]string{
		"testing":           "production code must not import testing",
		"testing/quick":     "production code must not import testing/quick",
		"net/http/httptest": "production code must not import net/http/httptest",
	}

	for _, dir := range []string{"cmd", "internal", "pkg"} {
		base := filepath.Join(root, dir)
		err := filepath.WalkDir(base, func(path string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if entry.IsDir() {
				if entry.Name() == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)

			file, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
			if err != nil {
				t.Fatalf("parse %s: %v", rel, err)
			}

			for _, imp := range file.Imports {
				importPath := strings.Trim(imp.Path.Value, `"`)
				if reason, bad := forbiddenImports[importPath]; bad {
					pos := fset.Position(imp.Pos())
					t.Errorf("%s:%d: %s (%s)", rel, pos.Line, reason, importPath)
				}
			}

			ast.Inspect(file, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.IfStmt:
					if isErrCheckCondition(typed.Cond) && len(typed.Body.List) == 0 {
						pos := fset.Position(typed.Pos())
						t.Errorf("%s:%d: empty error-handling branch (if err != nil {}) is forbidden", rel, pos.Line)
					}
				case *ast.AssignStmt:
					if len(typed.Lhs) == 1 && len(typed.Rhs) == 1 {
						if ident, ok := typed.Lhs[0].(*ast.Ident); ok && ident.Name == "_" {
							if call, ok := typed.Rhs[0].(*ast.CallExpr); ok {
								name := callName(call)
								if criticalAssignedCalls[name] {
									pos := fset.Position(typed.Pos())
									t.Errorf("%s:%d: critical operation %s result must not be discarded to _", rel, pos.Line, name)
								}
							}
						}
					}
				case *ast.CallExpr:
					if ident, ok := typed.Fun.(*ast.Ident); ok && ident.Name == "panic" {
						pos := fset.Position(typed.Pos())
						t.Errorf("%s:%d: direct panic() call is forbidden in production packages", rel, pos.Line)
					}
				}
				return true
			})
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", dir, err)
		}
	}
}

func isErrCheckCondition(expr ast.Expr) bool {
	binary, ok := expr.(*ast.BinaryExpr)
	if !ok || (binary.Op != token.NEQ && binary.Op != token.EQL) {
		return false
	}
	leftIdent, leftOK := binary.X.(*ast.Ident)
	rightIdent, rightOK := binary.Y.(*ast.Ident)
	if leftOK && rightOK {
		return (leftIdent.Name == "err" && rightIdent.Name == "nil") ||
			(leftIdent.Name == "nil" && rightIdent.Name == "err")
	}
	return false
}

func callName(call *ast.CallExpr) string {
	switch fun := call.Fun.(type) {
	case *ast.Ident:
		return fun.Name
	case *ast.SelectorExpr:
		return fun.Sel.Name
	default:
		return ""
	}
}
