package main

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
)

const (
	clientID    = "00000000-0000-0000-0000-000000000001"
	principalID = "00000000-0000-0000-0000-000000000002"
	tenantID    = "00000000-0000-0000-0000-000000000003"
)

func TestAdmitWriter(t *testing.T) {
	now := time.Date(2026, 12, 1, 3, 0, 0, 0, time.UTC)
	wave := "20261201-w01"
	worker := "afhp2-" + wave + "-postgresql-pg18"
	args := []string{worker + ".rw.scope.japaneast.horizondb.azure.com", "18", clientID,
		principalID, tenantID, now.Add(13 * time.Hour).Format(time.RFC3339)}
	a, err := admit(args, wave, worker, now)
	if err != nil || a.database != "hs_p2_20261201_w01_postgresql_pg18" || a.major != 18 {
		t.Fatalf("admit writer: %+v, %v", a, err)
	}
	if _, err := admit(args, wave, worker[:len(worker)-2]+"17", now); err == nil {
		t.Fatal("accepted the other lane's loader")
	}
	if _, err := admit(args, wave, worker, now.Add(time.Hour)); err == nil {
		t.Fatal("accepted a lease too short for the clean suite")
	}
}

func TestAdmitPrivateNeo4jWriter(t *testing.T) {
	now := time.Date(2026, 12, 2, 1, 0, 0, 0, time.UTC)
	worker := "afhp2-" + neo4j44Wave + "-neo4j44-pg18"
	args := []string{worker + ".rw.scope.japaneast.horizondb.azure.com", "18", clientID,
		principalID, tenantID, now.Add(neo4j44Runway).Format(time.RFC3339), "10.86.1.17"}
	a, err := admitNeo4j44(args, worker, now)
	if err != nil || a.database != "hs_p2_"+strings.ReplaceAll(neo4j44Wave, "-", "_")+"_neo4j44_pg18" ||
		a.privateIP.String() != args[6] {
		t.Fatalf("admit private Neo4j writer: %+v, %v", a, err)
	}
	if _, err := admitNeo4j44(args, worker, now.Add(time.Second)); err == nil {
		t.Fatal("accepted a lease too short for the clean suite")
	}
	if _, err := admitNeo4j44(args, worker+"-source", now); err == nil {
		t.Fatal("accepted the source VM as a loader")
	}
	foreign := append([]string(nil), args...)
	foreign[0] = strings.Replace(foreign[0], neo4j44Wave, "20261203-w99", 1)
	if _, err := admitNeo4j44(foreign, "afhp2-20261203-w99-neo4j44-pg18", now); err == nil {
		t.Fatal("accepted a private writer from another wave")
	}
	for _, invalid := range []string{"52.253.108.80", "10.86.2.52", "10.86.1.3", "10.86.1.255", "::ffff:10.86.1.17"} {
		args[6] = invalid
		if _, err := admitNeo4j44(args, worker, now); err == nil {
			t.Errorf("accepted unapproved endpoint %s", invalid)
		}
	}
}

func TestTokenExpiryRequiresOriginalIdentityAndRemainingLease(t *testing.T) {
	deadline := time.Date(2026, 12, 1, 16, 0, 0, 0, time.UTC)
	a := admission{client: clientID, principal: principalID, tenant: tenantID, deadline: deadline}
	limit := deadline.Add(5 * time.Minute)
	makeToken := func(principal, aud string, exp, sdkExpiry time.Time) azcore.AccessToken {
		t.Helper()
		data, err := json.Marshal(map[string]any{"appid": clientID, "oid": principal, "tid": tenantID, "aud": aud, "exp": exp.Unix()})
		if err != nil {
			t.Fatal(err)
		}
		return azcore.AccessToken{Token: "a." + base64.RawURLEncoding.EncodeToString(data) + ".c", ExpiresOn: sdkExpiry}
	}
	good := makeToken(principalID, audience, limit, limit.Add(time.Minute))
	if expiry, err := tokenExpiry(good, a); err != nil || !expiry.Equal(limit) {
		t.Fatalf("exact admitted token expiry: %v, %v", expiry, err)
	}
	for _, tt := range []struct {
		name  string
		token azcore.AccessToken
	}{
		{"other principal", makeToken(clientID, audience, limit, limit)},
		{"other audience", makeToken(principalID, "https://management.azure.com", limit, limit)},
		{"SDK expiry before margin", makeToken(principalID, audience, limit, limit.Add(-time.Second))},
		{"claim expiry before margin", makeToken(principalID, audience, limit.Add(-time.Second), limit)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := tokenExpiry(tt.token, a); err == nil {
				t.Fatal("accepted mismatched token")
			}
		})
	}
}
