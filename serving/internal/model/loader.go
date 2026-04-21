package model

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// Weights holds the tiny artifacts the Go serving layer needs. The Python
// training side dumps these after each checkpoint so we can hot-swap them.
type Weights struct {
	Version   string               `json:"version"`
	TrainedAt int64                `json:"trained_at_unix"`
	Dim       int                  `json:"dim"`
	UserEmb   map[string][]float32 `json:"user_emb"`
	ItemEmb   map[string][]float32 `json:"item_emb"`
	ItemPop   map[string]float32   `json:"item_pop"`
}

func Load(path string) (*Weights, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var w Weights
	if err := json.NewDecoder(f).Decode(&w); err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	if w.Dim <= 0 || len(w.ItemEmb) == 0 {
		return nil, fmt.Errorf("weights look empty (dim=%d, items=%d)", w.Dim, len(w.ItemEmb))
	}
	return &w, nil
}

// Zero returns an empty-but-usable weights object so the serving path can
// still answer requests when a trained checkpoint is missing.
func Zero(dim, numItems int) *Weights {
	items := make(map[string][]float32, numItems)
	pop := make(map[string]float32, numItems)
	for i := 0; i < numItems; i++ {
		id := fmt.Sprintf("v%06d", i)
		items[id] = make([]float32, dim)
		pop[id] = 0
	}
	return &Weights{
		Version:   fmt.Sprintf("zero-%d", time.Now().Unix()),
		TrainedAt: time.Now().Unix(),
		Dim:       dim,
		UserEmb:   map[string][]float32{},
		ItemEmb:   items,
		ItemPop:   pop,
	}
}
