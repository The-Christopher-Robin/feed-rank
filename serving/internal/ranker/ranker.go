package ranker

import (
	"runtime"
	"sort"
	"sync"

	"github.com/The-Christopher-Robin/feed-rank/serving/internal/features"
	"github.com/The-Christopher-Robin/feed-rank/serving/internal/model"
)

type Config struct {
	TopK            int
	ShortlistSize   int
	DiversityLambda float32
	Workers         int
}

type Scored struct {
	VideoID  string
	Score    float32
	Features map[string]float32
}

type Ranker struct {
	w   *model.Weights
	cfg Config
	// popularity-sorted fallback list, built once on boot.
	popFallback []string
	// worker pool for parallel scoring under load; sized to Workers.
	jobs chan scoreJob
	wg   sync.WaitGroup
}

type scoreJob struct {
	userEmb []float32
	items   []string
	out     chan []Scored
}

func New(w *model.Weights, cfg Config) *Ranker {
	if cfg.TopK <= 0 {
		cfg.TopK = 100
	}
	if cfg.ShortlistSize < cfg.TopK {
		cfg.ShortlistSize = cfg.TopK * 4
	}
	if cfg.Workers <= 0 {
		cfg.Workers = runtime.GOMAXPROCS(0) * 4
	}

	r := &Ranker{w: w, cfg: cfg}
	r.popFallback = popularityOrder(w.ItemPop, cfg.ShortlistSize)

	r.jobs = make(chan scoreJob, cfg.Workers*2)
	for i := 0; i < cfg.Workers; i++ {
		r.wg.Add(1)
		go r.worker()
	}
	return r
}

func (r *Ranker) worker() {
	defer r.wg.Done()
	for job := range r.jobs {
		scored := r.scoreChunk(job.userEmb, job.items)
		job.out <- scored
	}
}

// Rank scores the shortlist against the user embedding, blends in a popularity
// prior for cold users, and returns the top-K after a simple diversity penalty
// on repeated categories.
func (r *Ranker) Rank(p *features.Profile, poolFromCache []string, topK int) []Scored {
	if topK <= 0 {
		topK = r.cfg.TopK
	}
	userEmb := r.userEmbedding(p)
	shortlist := r.shortlist(poolFromCache)

	// Parallel scoring across N workers, chunked at ~256 per goroutine.
	chunkSize := 256
	if len(shortlist) < chunkSize {
		chunkSize = len(shortlist)
	}
	var chunks [][]string
	for i := 0; i < len(shortlist); i += chunkSize {
		end := i + chunkSize
		if end > len(shortlist) {
			end = len(shortlist)
		}
		chunks = append(chunks, shortlist[i:end])
	}

	out := make(chan []Scored, len(chunks))
	for _, c := range chunks {
		r.jobs <- scoreJob{userEmb: userEmb, items: c, out: out}
	}
	all := make([]Scored, 0, len(shortlist))
	for i := 0; i < len(chunks); i++ {
		all = append(all, <-out...)
	}

	sort.Slice(all, func(i, j int) bool { return all[i].Score > all[j].Score })

	// Cheap MMR-style diversity pass over the top 3*K by category hash.
	kept := r.diversityPrune(all, topK)
	if len(kept) > topK {
		kept = kept[:topK]
	}
	return kept
}

// Shutdown is not used at serving time but makes tests tidy.
func (r *Ranker) Shutdown() {
	close(r.jobs)
	r.wg.Wait()
}

func (r *Ranker) scoreChunk(u []float32, items []string) []Scored {
	out := make([]Scored, 0, len(items))
	for _, v := range items {
		emb, ok := r.w.ItemEmb[v]
		if !ok {
			continue
		}
		s := dot(u, emb)
		pop := r.w.ItemPop[v]
		// Tiny popularity prior keeps very rare items from spiking on noise.
		s = 0.92*s + 0.08*pop
		out = append(out, Scored{
			VideoID: v,
			Score:   s,
			Features: map[string]float32{
				"dot": s,
				"pop": pop,
			},
		})
	}
	return out
}

func (r *Ranker) shortlist(fromCache []string) []string {
	if len(fromCache) >= r.cfg.ShortlistSize {
		return fromCache[:r.cfg.ShortlistSize]
	}
	// Top up with popularity fallback so cold users still get a reasonable pool.
	seen := make(map[string]struct{}, len(fromCache))
	out := make([]string, 0, r.cfg.ShortlistSize)
	for _, v := range fromCache {
		seen[v] = struct{}{}
		out = append(out, v)
	}
	for _, v := range r.popFallback {
		if _, ok := seen[v]; ok {
			continue
		}
		out = append(out, v)
		if len(out) >= r.cfg.ShortlistSize {
			break
		}
	}
	return out
}

func (r *Ranker) userEmbedding(p *features.Profile) []float32 {
	if p != nil && len(p.Embedding) == r.w.Dim {
		return p.Embedding
	}
	// Cold user: fall back to the checkpoint's stored average user embedding
	// if present, else a zero vector (popularity prior will still carry).
	if u, ok := r.w.UserEmb["__avg__"]; ok && len(u) == r.w.Dim {
		return u
	}
	return make([]float32, r.w.Dim)
}

func (r *Ranker) diversityPrune(in []Scored, topK int) []Scored {
	if r.cfg.DiversityLambda <= 0 || len(in) <= topK {
		return in
	}
	limit := topK * 3
	if limit > len(in) {
		limit = len(in)
	}
	in = in[:limit]
	kept := make([]Scored, 0, topK)
	bucketCounts := map[byte]int{}
	for _, s := range in {
		b := categoryBucket(s.VideoID)
		penalty := r.cfg.DiversityLambda * float32(bucketCounts[b])
		s.Score -= penalty
		s.Features["div_penalty"] = penalty
		kept = append(kept, s)
		bucketCounts[b]++
		if len(kept) >= topK {
			break
		}
	}
	sort.Slice(kept, func(i, j int) bool { return kept[i].Score > kept[j].Score })
	return kept
}

func dot(a, b []float32) float32 {
	if len(a) != len(b) {
		return 0
	}
	var s float32
	n := len(a)
	// Simple unrolled loop, goes a bit faster than the naive form.
	i := 0
	for ; i <= n-4; i += 4 {
		s += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3]
	}
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

func popularityOrder(pop map[string]float32, limit int) []string {
	ids := make([]string, 0, len(pop))
	for k := range pop {
		ids = append(ids, k)
	}
	sort.Slice(ids, func(i, j int) bool { return pop[ids[i]] > pop[ids[j]] })
	if len(ids) > limit*4 {
		ids = ids[:limit*4]
	}
	return ids
}

// Cheap deterministic bucket for diversity (stand-in for a category hash so
// we don't need a second Redis hop on the hot path).
func categoryBucket(videoID string) byte {
	var h byte = 17
	for i := 0; i < len(videoID); i++ {
		h = h*31 + videoID[i]
	}
	return h % 16
}
