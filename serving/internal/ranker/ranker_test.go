package ranker

import (
	"fmt"
	"testing"

	"github.com/The-Christopher-Robin/feed-rank/serving/internal/features"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/model"
)

func smallWeights(t *testing.T) *model.Weights {
	t.Helper()
	dim := 4
	items := map[string][]float32{
		"v1": {1, 0, 0, 0},
		"v2": {0, 1, 0, 0},
		"v3": {0, 0, 1, 0},
		"v4": {0.5, 0.5, 0, 0},
	}
	pop := map[string]float32{"v1": 0.9, "v2": 0.2, "v3": 0.1, "v4": 0.5}
	return &model.Weights{
		Version: "test",
		Dim:     dim,
		UserEmb: map[string][]float32{"u1": {1, 0, 0, 0}},
		ItemEmb: items,
		ItemPop: pop,
	}
}

func TestRankPrefersAlignedItems(t *testing.T) {
	w := smallWeights(t)
	r := New(w, Config{TopK: 2, ShortlistSize: 4, DiversityLambda: 0, Workers: 2})
	defer r.Shutdown()

	p := &features.Profile{UserID: "u1", Embedding: []float32{1, 0, 0, 0}}
	got := r.Rank(p, []string{"v1", "v2", "v3", "v4"}, 2)

	if len(got) != 2 {
		t.Fatalf("want 2 results, got %d", len(got))
	}
	if got[0].VideoID != "v1" {
		t.Fatalf("expected v1 on top, got %s", got[0].VideoID)
	}
}

func TestRankColdUserFallsBackToPopularity(t *testing.T) {
	w := smallWeights(t)
	r := New(w, Config{TopK: 1, ShortlistSize: 4, DiversityLambda: 0, Workers: 2})
	defer r.Shutdown()

	got := r.Rank(nil, nil, 1)
	if len(got) == 0 {
		t.Fatalf("cold user returned nothing")
	}
	if got[0].VideoID != "v1" && got[0].VideoID != "v4" {
		t.Fatalf("cold user should get a popular item, got %+v", got[0])
	}
}

func TestDot(t *testing.T) {
	if d := dot([]float32{1, 2, 3, 4, 5}, []float32{1, 1, 1, 1, 1}); d != 15 {
		t.Fatalf("dot = %v, want 15", d)
	}
	if d := dot([]float32{1, 2}, []float32{1, 2, 3}); d != 0 {
		t.Fatalf("length mismatch should return 0, got %v", d)
	}
}

func BenchmarkRank_1000Items(b *testing.B) {
	dim := 64
	items := map[string][]float32{}
	pop := map[string]float32{}
	for i := 0; i < 1000; i++ {
		e := make([]float32, dim)
		for j := range e {
			e[j] = float32((i*j)%17) / 17.0
		}
		id := fmt.Sprintf("v%04d", i)
		items[id] = e
		pop[id] = float32(i%10) / 10.0
	}
	w := &model.Weights{Version: "bench", Dim: dim, ItemEmb: items, ItemPop: pop}
	r := New(w, Config{TopK: 50, ShortlistSize: 1000, DiversityLambda: 0.1, Workers: 8})
	defer r.Shutdown()

	emb := make([]float32, dim)
	for i := range emb {
		emb[i] = 0.1
	}
	p := &features.Profile{UserID: "bench", Embedding: emb}
	pool := make([]string, 0, 1000)
	for id := range items {
		pool = append(pool, id)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r.Rank(p, pool, 50)
	}
}
