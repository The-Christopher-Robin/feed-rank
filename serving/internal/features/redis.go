package features

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/redis/go-redis/v9"
)

// Profile is the feature blob the Python profile-builder writes to Redis for
// each user. Kept small on purpose so one HGET / MGET stays under ~1 ms.
type Profile struct {
	UserID       string    `json:"user_id"`
	Embedding    []float32 `json:"embedding"`
	RecentItems  []string  `json:"recent_items"`
	WatchedCats  []string  `json:"watched_cats"`
	UpdatedAtUnx int64     `json:"updated_at"`
}

type Store interface {
	GetProfile(ctx context.Context, userID string) (*Profile, error)
	SetProfile(ctx context.Context, p *Profile, ttl time.Duration) error
	CandidatePool(ctx context.Context, userID string, size int) ([]string, error)
}

type RedisStore struct {
	r redis.UniversalClient
}

func NewRedisStore(r redis.UniversalClient) *RedisStore {
	return &RedisStore{r: r}
}

func profileKey(userID string) string { return "fr:profile:" + userID }
func poolKey(userID string) string    { return "fr:pool:" + userID }

// GetProfile pulls one user's profile blob. Callers should treat a nil profile
// as the cold-start path (fall back to popularity / category defaults).
func (s *RedisStore) GetProfile(ctx context.Context, userID string) (*Profile, error) {
	cmd := s.r.Get(ctx, profileKey(userID))
	raw, err := cmd.Bytes()
	if err == redis.Nil {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("redis get profile: %w", err)
	}
	var p Profile
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, fmt.Errorf("unmarshal profile: %w", err)
	}
	return &p, nil
}

func (s *RedisStore) SetProfile(ctx context.Context, p *Profile, ttl time.Duration) error {
	b, err := json.Marshal(p)
	if err != nil {
		return err
	}
	return s.r.Set(ctx, profileKey(p.UserID), b, ttl).Err()
}

// CandidatePool returns a pre-computed shortlist for the user, usually built
// by the streaming profile builder (co-watched items, followed creators,
// category-trending). Returns nil when Redis is empty so the ranker can fall
// back to a global popularity tail.
func (s *RedisStore) CandidatePool(ctx context.Context, userID string, size int) ([]string, error) {
	items, err := s.r.LRange(ctx, poolKey(userID), 0, int64(size-1)).Result()
	if err == redis.Nil || len(items) == 0 {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("redis lrange pool: %w", err)
	}
	return items, nil
}
