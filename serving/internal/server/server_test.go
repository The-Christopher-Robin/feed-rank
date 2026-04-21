package server

import (
	"context"
	"testing"
	"time"

	"github.com/The-Christopher-Robin/feed-rank/serving/internal/features"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/model"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/ranker"

	pb "github.com/The-Christopher-Robin/feed-rank/serving/gen/feedrankpb"
)

type fakeStore struct {
	profile *features.Profile
	pool    []string
}

func (f *fakeStore) GetProfile(ctx context.Context, u string) (*features.Profile, error) {
	return f.profile, nil
}
func (f *fakeStore) SetProfile(ctx context.Context, p *features.Profile, ttl time.Duration) error {
	return nil
}
func (f *fakeStore) CandidatePool(ctx context.Context, u string, n int) ([]string, error) {
	return f.pool, nil
}

func newTestServer(t *testing.T) *Server {
	t.Helper()
	w := &model.Weights{
		Version: "t1",
		Dim:     4,
		ItemEmb: map[string][]float32{
			"v1": {1, 0, 0, 0},
			"v2": {0, 1, 0, 0},
			"v3": {0, 0, 1, 0},
		},
		ItemPop: map[string]float32{"v1": 0.5, "v2": 0.2, "v3": 0.1},
	}
	r := ranker.New(w, ranker.Config{TopK: 2, ShortlistSize: 3, Workers: 2})
	store := &fakeStore{
		profile: &features.Profile{UserID: "u1", Embedding: []float32{1, 0, 0, 0}},
		pool:    []string{"v1", "v2", "v3"},
	}
	return New(r, store, "t1")
}

func TestGetCandidatesReturnsTopK(t *testing.T) {
	s := newTestServer(t)
	resp, err := s.GetCandidates(context.Background(), &pb.GetCandidatesRequest{
		UserId: "u1",
		Limit:  2,
	})
	if err != nil {
		t.Fatalf("GetCandidates: %v", err)
	}
	if len(resp.Candidates) != 2 {
		t.Fatalf("want 2 candidates, got %d", len(resp.Candidates))
	}
	if resp.ModelVersion != "t1" {
		t.Fatalf("wrong model version: %s", resp.ModelVersion)
	}
	if resp.Variant != "control" {
		t.Fatalf("expected control variant at 0%% canary, got %s", resp.Variant)
	}
}

func TestCanaryRoutingIsSticky(t *testing.T) {
	s := newTestServer(t)
	s.SetCanaryFraction(1.0)
	resp, err := s.GetCandidates(context.Background(), &pb.GetCandidatesRequest{UserId: "u1", Limit: 1})
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if resp.Variant != "canary" {
		t.Fatalf("100%% canary should route to canary, got %s", resp.Variant)
	}

	// Second call with same user id must still be canary (sticky bucketing).
	resp2, _ := s.GetCandidates(context.Background(), &pb.GetCandidatesRequest{UserId: "u1", Limit: 1})
	if resp2.Variant != resp.Variant {
		t.Fatalf("variant not sticky across calls: %s vs %s", resp.Variant, resp2.Variant)
	}
}

func TestEmptyUserIdRejected(t *testing.T) {
	s := newTestServer(t)
	_, err := s.GetCandidates(context.Background(), &pb.GetCandidatesRequest{UserId: ""})
	if err == nil {
		t.Fatalf("expected error on empty user_id")
	}
}
