package model

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
	"testing/quick"
)

func TestEncodePropertiesKeyOrderInvarianceProperty(t *testing.T) {
	prop := func(seed int64, pairs map[string]int64) bool {
		keys := make([]string, 0, len(pairs))
		for k := range pairs {
			keys = append(keys, k)
		}

		forward := make(Properties, len(keys))
		for _, k := range keys {
			forward[k] = Value{Kind: ValueInteger, Integer: pairs[k]}
		}

		rng := rand.New(rand.NewSource(seed))
		shuffled := make([]string, len(keys))
		copy(shuffled, keys)
		rng.Shuffle(len(shuffled), func(i, j int) {
			shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
		})

		reverse := make(Properties, len(shuffled))
		for _, k := range shuffled {
			reverse[k] = Value{Kind: ValueInteger, Integer: pairs[k]}
		}

		enc1, err1 := EncodeProperties(forward)
		enc2, err2 := EncodeProperties(reverse)
		if (err1 == nil) != (err2 == nil) {
			return false
		}
		if err1 != nil {
			return true
		}
		return bytes.Equal(enc1, enc2)
	}

	if err := quick.Check(prop, &quick.Config{MaxCount: 200}); err != nil {
		t.Fatalf("key-order invariance property failed: %v", err)
	}
}

func TestEncodePropertiesMetamorphicFloatAndUTF8Boundaries(t *testing.T) {
	posZero, err := EncodeProperties(Properties{
		"v": {Kind: ValueFloat, Float: 0.0},
	})
	if err != nil || string(posZero) != `{"v":0.0}` {
		t.Fatalf("positive zero encode = %s, %v; want {\"v\":0.0}", posZero, err)
	}
	negZero, err := EncodeProperties(Properties{
		"v": {Kind: ValueFloat, Float: math.Copysign(0.0, -1.0)},
	})
	if err != nil || string(negZero) != `{"v":-0.0}` {
		t.Fatalf("negative zero encode = %s, %v; want {\"v\":-0.0}", negZero, err)
	}
	intZero, err := EncodeProperties(Properties{
		"v": {Kind: ValueInteger, Integer: 0},
	})
	if err != nil || string(intZero) != `{"v":0}` {
		t.Fatalf("integer zero encode = %s, %v; want {\"v\":0}", intZero, err)
	}
	if bytes.Equal(posZero, intZero) {
		t.Fatalf("float 0.0 and integer 0 must remain distinct in agtype encoding: %s", posZero)
	}

	for _, badFloat := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := EncodeProperties(Properties{
			"v": {Kind: ValueFloat, Float: badFloat},
		}); err == nil {
			t.Fatalf("expected non-finite float %v to be rejected", badFloat)
		}
	}

	if _, err := EncodeProperties(Properties{
		"v": {Kind: ValueString, String: string([]byte{0xff, 0xfe})},
	}); err == nil {
		t.Fatal("expected invalid UTF-8 property value to be rejected")
	}
}
