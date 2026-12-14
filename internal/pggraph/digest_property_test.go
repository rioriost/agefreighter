package pggraph

import (
	"fmt"
	"testing"
	"testing/quick"
)

func TestLogicalRecordDigestBoundaryCollisionResistanceProperty(t *testing.T) {
	prop := func(a, b, c string, sep rune) bool {
		if sep == 0 {
			sep = '|'
		}
		d := string(sep)
		// Shifting a delimiter across (label, namespace, externalID) boundaries
		// must never produce an identical vertex record digest.
		_, dig1, err1 := vertexRecordDigest(a+d+b, c, "id", []byte(`{}`))
		_, dig2, err2 := vertexRecordDigest(a, b+d+c, "id", []byte(`{}`))
		_, dig3, err3 := vertexRecordDigest(a, b, c+d+"id", []byte(`{}`))
		if err1 != nil || err2 != nil || err3 != nil {
			return false
		}
		return dig1 != dig2 && dig2 != dig3 && dig1 != dig3
	}

	if err := quick.Check(prop, &quick.Config{MaxCount: 200}); err != nil {
		t.Fatalf("vertex identity boundary collision resistance failed: %v", err)
	}
}

func TestEdgeDigestEndpointBoundaryCollisionResistanceProperty(t *testing.T) {
	prop := func(a, b, c string) bool {
		_, dig1, err1 := edgeRecordDigest("KNOWS", "ns", "e1", a+"|"+b, c, "s1", "Person", "ns", "t1", []byte(`{}`))
		_, dig2, err2 := edgeRecordDigest("KNOWS", "ns", "e1", a, b+"|"+c, "s1", "Person", "ns", "t1", []byte(`{}`))
		if err1 != nil || err2 != nil {
			return false
		}
		return dig1 != dig2
	}

	if err := quick.Check(prop, &quick.Config{MaxCount: 200}); err != nil {
		t.Fatalf("edge endpoint boundary collision resistance failed: %v", err)
	}
}

func TestCanonicalJSONMetamorphicKeyOrderAndWhitespaceInvariance(t *testing.T) {
	prop := func(v1, v2 int64, flag bool) bool {
		jsonA := fmt.Sprintf(`{"alpha":%d,"beta":{"nestedFlag":%t,"omega":%d}}`, v1, flag, v2)
		jsonB := fmt.Sprintf("{\n  \"beta\" : { \"omega\" : %d , \"nestedFlag\" : %t },\n  \"alpha\" : %d\n}", v2, flag, v1)

		b1, d1, err1 := vertexRecordDigest("Node", "ns", "1", []byte(jsonA))
		b2, d2, err2 := vertexRecordDigest("Node", "ns", "1", []byte(jsonB))
		if err1 != nil || err2 != nil {
			return false
		}
		return b1 == b2 && d1 == d2
	}

	if err := quick.Check(prop, &quick.Config{MaxCount: 200}); err != nil {
		t.Fatalf("canonicalJSON metamorphic key-order/whitespace invariance failed: %v", err)
	}
}
