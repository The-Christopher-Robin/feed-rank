package server

import (
	"context"
	"errors"
	"hash/fnv"
	"log"
	"sync/atomic"
	"time"

	pb "github.com/The-Christopher-Robin/feed-rank/serving/gen/feedrankpb"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/features"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/ranker"
)

// Server implements pb.CandidateServiceServer. Two variants ("control" and
// "canary") can be routed to by sticky user-id hashing; the canary routing
// fraction is controlled by SetCanaryFraction at runtime so the release
// safeguards can dial traffic up or down.
type Server struct {
	pb.UnimplementedCandidateServiceServer

	rank  *ranker.Ranker
	store features.Store
	mv    string

	canaryBps atomic.Int32 // 0..10000 basis points of canary traffic
}

func New(r *ranker.Ranker, s features.Store, modelVersion string) *Server {
	return &Server{rank: r, store: s, mv: modelVersion}
}

// SetCanaryFraction is called by safeguards/canary.py via an admin channel
// (omitted here) or a local flag toggle for demos. 0.0 = no canary, 1.0 = all.
func (s *Server) SetCanaryFraction(f float64) {
	if f < 0 {
		f = 0
	}
	if f > 1 {
		f = 1
	}
	s.canaryBps.Store(int32(f * 10000))
}

func (s *Server) GetCandidates(ctx context.Context, req *pb.GetCandidatesRequest) (*pb.GetCandidatesResponse, error) {
	if req == nil || req.UserId == "" {
		return nil, errors.New("user_id required")
	}
	start := time.Now()
	variant := s.resolveVariant(req)

	// Tight deadline so a slow Redis or ranker stays inside the SLO budget.
	lookupCtx, cancel := context.WithTimeout(ctx, 25*time.Millisecond)
	defer cancel()

	profile, err := s.store.GetProfile(lookupCtx, req.UserId)
	if err != nil {
		log.Printf("profile lookup err user=%s: %v", req.UserId, err)
	}
	pool, err := s.store.CandidatePool(lookupCtx, req.UserId, 2000)
	if err != nil {
		log.Printf("pool lookup err user=%s: %v", req.UserId, err)
	}

	k := int(req.Limit)
	if k <= 0 {
		k = 50
	}
	scored := s.rank.Rank(profile, pool, k)

	out := &pb.GetCandidatesResponse{
		Candidates:     make([]*pb.Candidate, 0, len(scored)),
		ModelVersion:   s.mv,
		Variant:        variant,
		ServedAtUnixMs: time.Now().UnixMilli(),
	}
	for _, c := range scored {
		out.Candidates = append(out.Candidates, &pb.Candidate{
			VideoId:  c.VideoID,
			Score:    c.Score,
			Features: c.Features,
		})
	}

	// Keep hot-path observability cheap: just a tail-latency log line.
	if d := time.Since(start); d > 40*time.Millisecond {
		log.Printf("slow request user=%s variant=%s took=%s", req.UserId, variant, d)
	}
	return out, nil
}

func (s *Server) Health(ctx context.Context, _ *pb.HealthRequest) (*pb.HealthResponse, error) {
	return &pb.HealthResponse{Status: "ok", ModelVersion: s.mv}, nil
}

func (s *Server) resolveVariant(req *pb.GetCandidatesRequest) string {
	if req.Variant != "" {
		return req.Variant
	}
	bps := s.canaryBps.Load()
	if bps <= 0 {
		return "control"
	}
	h := fnv.New32a()
	h.Write([]byte(req.UserId))
	if int32(h.Sum32()%10000) < bps {
		return "canary"
	}
	return "control"
}
