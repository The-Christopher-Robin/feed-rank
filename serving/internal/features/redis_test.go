package features

import (
	"encoding/json"
	"testing"
)

func TestProfileRoundTrip(t *testing.T) {
	p := &Profile{
		UserID:       "u42",
		Embedding:    []float32{0.1, -0.2, 0.3},
		RecentItems:  []string{"v1", "v2"},
		WatchedCats:  []string{"sports", "cooking"},
		UpdatedAtUnx: 1_700_000_000,
	}
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var got Profile
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.UserID != p.UserID || len(got.Embedding) != 3 || got.WatchedCats[1] != "cooking" {
		t.Fatalf("round trip mismatch: %+v", got)
	}
}

func TestKeyLayout(t *testing.T) {
	if profileKey("abc") != "fr:profile:abc" {
		t.Fatalf("profile key layout changed")
	}
	if poolKey("abc") != "fr:pool:abc" {
		t.Fatalf("pool key layout changed")
	}
}
