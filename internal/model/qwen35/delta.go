package qwen35

import (
	"math"

	"github.com/kartikeywastaken/machus/internal/mlx"
)

// SetDifferentiable selects the package-ops reference recurrence. It exposes
// the token-by-token state updates directly to MLX autodiff.
func (m *Model) SetDifferentiable(enabled bool) { m.differentiable = enabled }

// Differentiable reports whether Gated DeltaNet uses the package-ops
// reference recurrence rather than MLX's fused fast update.
func (m *Model) Differentiable() bool { return m.differentiable }

func normalizeQK(q, k *mlx.Array, headDim int) (*mlx.Array, *mlx.Array) {
	inv := float32(1 / math.Sqrt(float64(headDim)))
	eps := float32(1e-6) * inv * inv
	q = mlx.RMSNorm(q, nil, eps).MulScalar(inv * inv)
	k = mlx.RMSNorm(k, nil, eps).MulScalar(inv)
	return q, k
}

func rmsNormGated(y, z, weight *mlx.Array, eps float32) *mlx.Array {
	z32 := z.AsType(mlx.Float32)
	norm := mlx.RMSNorm(y, weight, eps)
	out := z32.SiLU().Mul(norm.AsType(mlx.Float32))
	return out.AsType(y.DType())
}

// gatedDeltaReference is the differentiable token-by-token recurrence from
// mlx-lm's gated_delta_ops. State and gate math remain float32; outputs return
// to the activation dtype after each token, matching the reference.
func gatedDeltaReference(q, k, v, g, beta, state, pad *mlx.Array) (y, finalState *mlx.Array) {
	qs := q.Shape()
	vs := v.Shape()
	batch, seq := qs[0], qs[1]
	keyHeads, keyDim := qs[2], qs[3]
	valueHeads, valueDim := vs[2], vs[3]
	if valueHeads%keyHeads != 0 {
		panic("qwen3_5: value-head count must be divisible by key-head count")
	}
	repeats := valueHeads / keyHeads
	if repeats > 1 {
		q = mlx.RepeatInterleave(q, repeats, 2)
		k = mlx.RepeatInterleave(k, repeats, 2)
	}

	state = state.AsType(mlx.Float32)
	ownsState := false
	steps := make([]*mlx.Array, 0, seq)
	for t := 0; t < seq; t++ {
		step := mlx.Scoped(func() []*mlx.Array {
			qt := q.Slice([]int{0, t, 0, 0}, []int{batch, t + 1, valueHeads, keyDim}).Squeeze(1)
			kt := k.Slice([]int{0, t, 0, 0}, []int{batch, t + 1, valueHeads, keyDim}).Squeeze(1)
			vt := v.Slice([]int{0, t, 0, 0}, []int{batch, t + 1, valueHeads, valueDim}).Squeeze(1)
			gt := g.Slice([]int{0, t, 0}, []int{batch, t + 1, valueHeads}).Squeeze(1)
			bt := beta.Slice([]int{0, t, 0}, []int{batch, t + 1, valueHeads}).Squeeze(1)
			decay := gt.ExpandDims(2).ExpandDims(3)
			decayed := state.Mul(decay)
			kvMem := decayed.Mul(kt.ExpandDims(2)).SumAxes([]int{3}, false)
			delta := vt.AsType(mlx.Float32).Sub(kvMem).Mul(bt.ExpandDims(2))
			candidate := decayed.Add(kt.AsType(mlx.Float32).ExpandDims(2).Mul(delta.ExpandDims(3)))
			yt := candidate.Mul(qt.AsType(mlx.Float32).ExpandDims(2)).SumAxes([]int{3}, false).AsType(q.DType())
			next := candidate
			if pad != nil {
				mask := pad.Slice([]int{0, t}, []int{batch, t + 1}).Squeeze(1)
				mask = mask.ExpandDims(1).ExpandDims(2).ExpandDims(3)
				next = mlx.Where(mask, candidate, state)
			}
			return []*mlx.Array{yt, next}
		})
		steps = append(steps, step[0].ExpandDims(1))
		step[0].Free()
		if ownsState {
			state.Free()
		}
		state = step[1]
		ownsState = true
	}
	if seq == 0 {
		return mlx.Zeros([]int{batch, 0, valueHeads, valueDim}).AsType(q.DType()), state
	}
	y = mlx.Concatenate(steps, 1)
	for _, step := range steps {
		step.Free()
	}
	return y, state
}
