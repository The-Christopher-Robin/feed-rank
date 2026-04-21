package main

import (
	"context"
	"flag"
	"log"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
	"google.golang.org/grpc"

	pb "github.com/The-Christopher-Robin/feed-rank/serving/gen/feedrankpb"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/features"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/model"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/ranker"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/server"
)

func main() {
	var (
		addr       = flag.String("addr", ":50051", "gRPC listen address")
		redisAddr  = flag.String("redis", "localhost:6379", "Redis address")
		modelPath  = flag.String("model", "../data/checkpoints/latest.json", "model weights path")
		poolSize   = flag.Int("redis-pool", 256, "Redis connection pool size")
		numWorkers = flag.Int("workers", 0, "ranker worker goroutines (0 = GOMAXPROCS*4)")
	)
	flag.Parse()

	rdb := redis.NewClient(&redis.Options{
		Addr:         *redisAddr,
		PoolSize:     *poolSize,
		MinIdleConns: *poolSize / 8,
		DialTimeout:  500 * time.Millisecond,
		ReadTimeout:  50 * time.Millisecond,
		WriteTimeout: 50 * time.Millisecond,
	})
	defer rdb.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	if err := rdb.Ping(ctx).Err(); err != nil {
		log.Printf("warning: redis ping failed (%v); serving will fall back to cold path", err)
	}
	cancel()

	store := features.NewRedisStore(rdb)

	weights, err := model.Load(*modelPath)
	if err != nil {
		log.Printf("warning: could not load model weights from %s (%v); using zero-init", *modelPath, err)
		weights = model.Zero(64, 10000)
	}
	log.Printf("loaded model version=%s dim=%d items=%d", weights.Version, weights.Dim, len(weights.ItemEmb))

	r := ranker.New(weights, ranker.Config{
		TopK:            500,
		ShortlistSize:   2000,
		DiversityLambda: 0.15,
		Workers:         *numWorkers,
	})

	srv := server.New(r, store, weights.Version)

	lis, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Fatalf("listen %s: %v", *addr, err)
	}

	gs := grpc.NewServer(
		grpc.NumStreamWorkers(uint32(*numWorkers)),
	)
	pb.RegisterCandidateServiceServer(gs, srv)

	go func() {
		log.Printf("feedrank-serve listening on %s (model=%s)", *addr, weights.Version)
		if err := gs.Serve(lis); err != nil {
			log.Fatalf("grpc serve: %v", err)
		}
	}()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	<-sig

	log.Println("draining connections")
	done := make(chan struct{})
	go func() {
		gs.GracefulStop()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		gs.Stop()
	}
}
