package rangedigest

import "fmt"

func Compare(expected, actual Manifest) (Comparison, error) {
	return compareManifests(expected, actual, CanonicalVersion, "apache-age")
}

func CompareCSV(expected, actual Manifest) (Comparison, error) {
	return compareManifests(expected, actual, CanonicalVersion, "csv")
}

func ComparePostgreSQL(expected, actual Manifest) (Comparison, error) {
	return compareManifests(expected, actual, CanonicalVersion, "postgresql")
}

func CompareNeo4j(expected, actual Manifest) (Comparison, error) {
	return compareManifests(expected, actual, CanonicalVersion, "neo4j")
}

func compareManifests(expected, actual Manifest, canonicalVersion, actualRole string) (Comparison, error) {
	return compareManifestRoles(expected, actual, canonicalVersion, "fixture", actualRole)
}

func compareManifestRoles(expected, actual Manifest, canonicalVersion, expectedRole, actualRole string) (Comparison, error) {
	result := Comparison{
		Status: "fail", FixtureRoot: expected.FixtureRoot,
		ExpectedRoot: expected.RootSHA256, ActualRoot: actual.RootSHA256,
		ExpectedRows: expected.RecordCount, ActualRows: actual.RecordCount,
		Leaves: len(expected.Leaves),
	}
	fail := func(message string) (Comparison, error) {
		result.Mismatch = message
		return result, fmt.Errorf("canonical digest mismatch: %s", message)
	}
	if expected.Version != ManifestVersion || actual.Version != ManifestVersion ||
		expected.CanonicalVersion != canonicalVersion || actual.CanonicalVersion != canonicalVersion {
		return fail("manifest version")
	}
	if expected.Source != expectedRole || actual.Source != actualRole {
		return fail("manifest source roles")
	}
	if expected.FixtureRoot != actual.FixtureRoot {
		return fail("fixture root")
	}
	if expected.RangeRows != actual.RangeRows {
		return fail("range size")
	}
	if expected.RecordCount != actual.RecordCount {
		return fail("record count")
	}
	if len(expected.Leaves) != len(actual.Leaves) {
		return fail("leaf count")
	}
	for index := range expected.Leaves {
		if expected.Leaves[index] != actual.Leaves[index] {
			return fail(fmt.Sprintf(
				"leaf %d (%s/%s range %d)",
				index,
				expected.Leaves[index].Kind,
				expected.Leaves[index].Name,
				expected.Leaves[index].RangeIndex,
			))
		}
	}
	if expected.RootSHA256 != actual.RootSHA256 {
		return fail("root")
	}
	result.Status = "pass"
	return result, nil
}
