package model

import (
	"fmt"

	"github.com/kartikeywastaken/machus/internal/mlx"
)

// PadCounts reads a left-padding mask (bool [batch, seq], true = real token)
// and returns the number of padding tokens at the start of each sequence.
// nil means no padding. It rejects masks that are not left padding.
func PadCounts(pad *mlx.Array) ([]int, error) {
	if pad == nil {
		return nil, nil
	}
	s := pad.Shape()
	if len(s) != 2 {
		return nil, fmt.Errorf("pad mask must be [batch, seq], got %v", s)
	}
	data := pad.AsType(mlx.Int32)
	defer data.Free()
	v := data.DataInt32()
	counts := make([]int, s[0])
	for b := 0; b < s[0]; b++ {
		row := v[b*s[1] : (b+1)*s[1]]
		n := 0
		for n < len(row) && row[n] == 0 {
			n++
		}
		for _, x := range row[n:] {
			if x == 0 {
				return nil, fmt.Errorf("pad mask row %d is not left padding (a false after a true)", b)
			}
		}
		if n == len(row) {
			return nil, fmt.Errorf("pad mask row %d has no real tokens", b)
		}
		counts[b] = n
	}
	return counts, nil
}

// Positions holds what an attention layer needs for one chunk of tokens.
type Positions struct {
	// RopeOffsets is int32 [batch]: the RoPE position of each sequence's first
	// token in this chunk (absolute index minus that sequence's padding).
	RopeOffsets *mlx.Array
	// Causal means "use the fused causal mask" (no padding involved).
	Causal bool
	// Mask, when non-nil, is bool [batch, 1, chunk, keys]: true = may attend.
	Mask *mlx.Array
}

// NewPositions computes RoPE offsets and the attention mask for a chunk of
// `chunk` tokens per sequence, starting at absolute index `offset` (tokens
// already in the cache), given per-sequence left-padding counts (nil = none).
//
// Padded keys are masked out. A padding query may only see itself; its output
// is meaningless but finite, which keeps NaNs out of the batch.
func NewPositions(batch, chunk, offset int, pads []int) *Positions {
	p := &Positions{}
	offs := make([]int32, batch)
	anyPad := false
	for b := range offs {
		offs[b] = int32(offset)
		if pads != nil {
			offs[b] -= int32(pads[b])
			anyPad = anyPad || pads[b] > 0
		}
	}
	p.RopeOffsets = mlx.FromInt32(offs, []int{batch})
	if !anyPad {
		p.Causal = chunk > 1
		return p
	}

	keys := offset + chunk
	out := mlx.Scoped(func() []*mlx.Array {
		q := mlx.Arange(offset, keys).Reshape(1, 1, chunk, 1) // absolute query index
		k := mlx.Arange(0, keys).Reshape(1, 1, 1, keys)       // absolute key index
		pc := make([]int32, batch)
		for b := range pc {
			pc[b] = int32(pads[b])
		}
		valid := k.GreaterEqual(mlx.FromInt32(pc, []int{batch, 1, 1, 1})) // key is not padding
		allowed := k.LessEqual(q).And(valid).Or(k.Equal(q))
		return []*mlx.Array{allowed}
	})
	p.Mask = out[0]
	return p
}

// Free releases the arrays.
func (p *Positions) Free() {
	p.RopeOffsets.Free()
	p.Mask.Free()
}

// KVCache holds one attention layer's keys and values, [batch, kvHeads, seq, headDim].
type KVCache struct {
	K, V *mlx.Array
}

// Len is the number of cached positions.
func (c *KVCache) Len() int {
	if c.K == nil {
		return 0
	}
	return c.K.Shape()[2]
}

// Append adds this chunk's keys and values and returns the full K and V.
// The stored arrays are Persisted so they survive Scoped blocks.
func (c *KVCache) Append(k, v *mlx.Array) (*mlx.Array, *mlx.Array) {
	if c.K == nil {
		c.K, c.V = k, v
	} else {
		nk, nv := mlx.Concatenate([]*mlx.Array{c.K, k}, 2), mlx.Concatenate([]*mlx.Array{c.V, v}, 2)
		c.K.Free()
		c.V.Free()
		c.K, c.V = nk, nv
	}
	c.K.Persist()
	c.V.Persist()
	return c.K, c.V
}

// Free releases the cached arrays.
func (c *KVCache) Free() {
	c.K.Free()
	c.V.Free()
	c.K, c.V = nil, nil
}
