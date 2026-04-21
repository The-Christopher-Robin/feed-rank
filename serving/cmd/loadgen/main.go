package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	pb "github.com/The-Christopher-Robin/feed-rank/serving/gen/feedrankpb"
)

// Small closed-loop load generator. Each worker holds its own gRPC connection
// and hammers GetCandidates as fast as it can until the duration elapses, then
// we aggregate a latency histogram and report p50/p95/p99 and achieved QPS.
func main() {
	var (
		addr     = flag.String("addr", "localhost:50051", "serving address")
		qps      = flag.Int("qps", 5000, "target RPS (workers*qps-per-worker)")
		workers  = flag.Int("workers", 128, "parallel client connections")
		duration = flag.Duration("duration", 30*time.Second, "bench duration")
		users    = flag.Int("users", 50000, "user-id pool size")
		limit    = flag.Int("limit", 50, "candidates per request")
	)
	flag.Parse()

	var (
		total   atomic.Int64
		errs    atomic.Int64
		latsMu  sync.Mutex
		lats    = make([]time.Duration, 0, *qps**workers)
	)

	perWorker := *qps / *workers
	if perWorker <= 0 {
		perWorker = 1
	}
	interval := time.Second / time.Duration(perWorker)

	var wg sync.WaitGroup
	stop := time.After(*duration)

	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			conn, err := grpc.Dial(*addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
			if err != nil {
				log.Printf("worker %d dial: %v", id, err)
				return
			}
			defer conn.Close()
			cli := pb.NewCandidateServiceClient(conn)

			rng := rand.New(rand.NewSource(int64(id) + time.Now().UnixNano()))
			local := make([]time.Duration, 0, 4096)
			t := time.NewTicker(interval)
			defer t.Stop()

			for {
				select {
				case <-stop:
					latsMu.Lock()
					lats = append(lats, local...)
					latsMu.Unlock()
					return
				case <-t.C:
				}
				uid := fmt.Sprintf("u%d", rng.Intn(*users))
				ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
				start := time.Now()
				_, err := cli.GetCandidates(ctx, &pb.GetCandidatesRequest{UserId: uid, Limit: int32(*limit)})
				elapsed := time.Since(start)
				cancel()
				total.Add(1)
				if err != nil {
					errs.Add(1)
					continue
				}
				local = append(local, elapsed)
			}
		}(w)
	}

	wg.Wait()

	sort.Slice(lats, func(i, j int) bool { return lats[i] < lats[j] })
	if len(lats) == 0 {
		log.Fatalf("no successful requests (errors=%d)", errs.Load())
	}
	p := func(q float64) time.Duration {
		i := int(float64(len(lats)) * q)
		if i >= len(lats) {
			i = len(lats) - 1
		}
		return lats[i]
	}
	achieved := float64(total.Load()) / duration.Seconds()
	fmt.Fprintf(os.Stdout, "requests=%d errors=%d duration=%s achieved_qps=%.0f p50=%s p95=%s p99=%s\n",
		total.Load(), errs.Load(), *duration, achieved, p(0.50), p(0.95), p(0.99))
}
