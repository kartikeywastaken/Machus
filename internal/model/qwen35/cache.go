package qwen35

import (
	"fmt"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
)

// Cache contains generation state for one batch. Arrays stored here are
// cache-owned: replacing or freeing a cache releases their handles.
type Cache struct {
	batch  int
	offset int
	layers []layerCache

	// padCounts records the left-padding prefix in the initial prefill.
	padCounts []int
	freed     bool
}

type layerCache struct {
	key, value *mlx.Array // full attention: [B, Hkv, T, D]
	conv       *mlx.Array // linear attention: [B, K-1, C]
	state      *mlx.Array // linear attention: [B, Hv, Dv, Dk], float32
}

// Offset reports how many tokens have been processed by the cache.
func (c *Cache) Offset() int {
	if c == nil || c.freed {
		return 0
	}
	return c.offset
}

// Free releases every array owned by this cache. The cache may not be reused
// after Free.
func (c *Cache) Free() {
	if c == nil || c.freed {
		return
	}
	for i := range c.layers {
		c.layers[i].release()
	}
	c.layers = nil
	c.padCounts = nil
	c.offset = 0
	c.freed = true
}

func (l *layerCache) release() {
	if l == nil {
		return
	}
	l.key.Free()
	l.value.Free()
	l.conv.Free()
	l.state.Free()
	*l = layerCache{}
}

func (l *layerCache) replaceKV(key, value *mlx.Array) {
	l.key.Free()
	l.value.Free()
	l.key, l.value = key.Persist(), value.Persist()
}

func (l *layerCache) replaceLinear(conv, state *mlx.Array) {
	l.conv.Free()
	l.state.Free()
	l.conv, l.state = conv.Persist(), state.Persist()
}

func (m *Model) NewCache(batch int) model.Cache {
	if batch <= 0 {
		panic("qwen3_5: cache batch must be positive")
	}
	return &Cache{batch: batch, layers: make([]layerCache, m.cfg.numLayers)}
}

func asCache(c model.Cache) *Cache {
	if c == nil {
		return nil
	}
	qc, ok := c.(*Cache)
	if !ok {
		panic(fmt.Sprintf("qwen3_5: cache has type %T, want *qwen35.Cache", c))
	}
	if qc.freed {
		panic("qwen3_5: use of freed cache")
	}
	return qc
}

func (c *Cache) advance(seq int, initialPads []int) {
	if c.offset == 0 {
		c.padCounts = append([]int(nil), initialPads...)
	}
	c.offset += seq
}
