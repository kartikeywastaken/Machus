package qwen35

import (
	"fmt"
	"math"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// Forward runs the complete decoder and returns [batch, sequence, vocab]
// logits. A supplied cache is advanced once the final layer has completed.
func (m *Model) Forward(tokens, pad *mlx.Array, cache model.Cache, hooks *model.Hooks) *mlx.Array {
	return mlx.Scoped(func() []*mlx.Array {
		ctx := m.newForwardContext(tokens, pad, asCache(cache))
		defer ctx.positions.Free()
		h := m.Embed(tokens)
		if hooks != nil && hooks.Residual != nil {
			if replacement := hooks.Residual(-1, h); replacement != nil {
				h = replacement
			}
		}
		for i := 0; i < m.cfg.numLayers; i++ {
			h = m.runLayer(i, h, pad, asCache(cache), hooks, ctx.positions, ctx.padCounts)
		}
		return []*mlx.Array{m.Head(h)}
	})[0]
}

// Embed performs the tied token embedding lookup.
func (m *Model) Embed(tokens *mlx.Array) *mlx.Array {
	return m.weight("embed_tokens.weight").Take(tokens, 0)
}

// Layer runs one decoder block. Layer-local temporaries are released as soon
// as the returned residual and any replacement cache arrays are retained.
func (m *Model) Layer(i int, h, pad *mlx.Array, cache model.Cache, hooks *model.Hooks) *mlx.Array {
	qc := asCache(cache)
	b, s, _ := shape3(h, "layer input")
	return mlx.Scoped(func() []*mlx.Array {
		positions, padCounts := m.makePositions(b, s, pad, qc)
		defer positions.Free()
		return []*mlx.Array{m.runLayer(i, h, pad, qc, hooks, positions, padCounts)}
	})[0]
}

func (m *Model) runLayer(i int, h, pad *mlx.Array, qc *Cache, hooks *model.Hooks, positions *model.Positions, padCounts []int) *mlx.Array {
	if i < 0 || i >= m.cfg.numLayers {
		panic(fmt.Sprintf("qwen3_5: layer index %d out of range", i))
	}
	b, s, hidden := shape3(h, "layer input")
	if hidden != m.cfg.hiddenSize {
		panic(fmt.Sprintf("qwen3_5: hidden size %d, config says %d", hidden, m.cfg.hiddenSize))
	}
	if qc != nil && qc.batch != b {
		panic(fmt.Sprintf("qwen3_5: cache batch %d, input batch %d", qc.batch, b))
	}
	m.prefetchLayer(i)

	parts := mlx.Scoped(func() []*mlx.Array {
		prefix := fmt.Sprintf("layers.%d.", i)
		norm := mlx.RMSNorm(h, m.weight(prefix+"input_layernorm.weight"), m.cfg.rmsNormEps)
		var mixed *mlx.Array
		var cacheUpdates []*mlx.Array
		if m.isLinear(i) {
			var conv, state *mlx.Array
			mixed, conv, state = m.linearAttention(i, norm, pad, qc)
			if qc != nil {
				cacheUpdates = []*mlx.Array{conv, state}
			}
		} else {
			var key, value *mlx.Array
			mixed, key, value = m.fullAttention(i, norm, positions, qc)
			if qc != nil {
				cacheUpdates = []*mlx.Array{key, value}
			}
		}
		if hooks != nil && hooks.WriterOutput != nil {
			if replacement := hooks.WriterOutput(i, m.writerKind(i), mixed); replacement != nil {
				mixed = replacement
			}
		}
		residual := h.Add(mixed)
		post := mlx.RMSNorm(residual, m.weight(prefix+"post_attention_layernorm.weight"), m.cfg.rmsNormEps)
		gate := m.project(post, prefix+"mlp.gate_proj.weight")
		up := m.project(post, prefix+"mlp.up_proj.weight")
		activated := gate.SiLU().Mul(up)
		mlp := m.project(activated, prefix+"mlp.down_proj.weight")
		if hooks != nil && hooks.WriterOutput != nil {
			if replacement := hooks.WriterOutput(i, modelio.WriterMLP, mlp); replacement != nil {
				mlp = replacement
			}
		}
		out := residual.Add(mlp)
		if hooks != nil && hooks.Residual != nil {
			if replacement := hooks.Residual(i, out); replacement != nil {
				out = replacement
			}
		}
		return append([]*mlx.Array{out}, cacheUpdates...)
	})

	if qc != nil {
		if m.isLinear(i) {
			qc.layers[i].replaceLinear(parts[1], parts[2])
		} else {
			qc.layers[i].replaceKV(parts[1], parts[2])
		}
		if i == m.cfg.numLayers-1 {
			qc.advance(s, padCounts)
		}
	}
	return parts[0]
}

// Head applies the final RMSNorm and the configured output projection.
func (m *Model) Head(h *mlx.Array) *mlx.Array {
	return mlx.Scoped(func() []*mlx.Array {
		norm := mlx.RMSNorm(h, m.weight("norm.weight"), m.cfg.rmsNormEps)
		if m.cfg.tieWordEmbeddings {
			return []*mlx.Array{norm.Matmul(m.weight("embed_tokens.weight").T())}
		}
		return []*mlx.Array{m.project(norm, "lm_head.weight")}
	})[0]
}

func (m *Model) fullAttention(i int, x *mlx.Array, positions *model.Positions, cache *Cache) (out, nextKey, nextValue *mlx.Array) {
	b, s, _ := shape3(x, "full attention input")
	prefix := fmt.Sprintf("layers.%d.self_attn.", i)
	qPacked := m.project(x, prefix+"q_proj.weight")
	qPacked = qPacked.Reshape(b, s, m.cfg.numHeads, 2*m.cfg.headDim)
	q := qPacked.Slice([]int{0, 0, 0, 0}, []int{b, s, m.cfg.numHeads, m.cfg.headDim})
	gate := qPacked.Slice([]int{0, 0, 0, m.cfg.headDim}, []int{b, s, m.cfg.numHeads, 2 * m.cfg.headDim})
	gate = gate.Reshape(b, s, m.cfg.numHeads*m.cfg.headDim)
	key := m.project(x, prefix+"k_proj.weight").Reshape(b, s, m.cfg.numKVHeads, m.cfg.headDim)
	value := m.project(x, prefix+"v_proj.weight").Reshape(b, s, m.cfg.numKVHeads, m.cfg.headDim)
	q = mlx.RMSNorm(q, m.weight(prefix+"q_norm.weight"), m.cfg.rmsNormEps)
	key = mlx.RMSNorm(key, m.weight(prefix+"k_norm.weight"), m.cfg.rmsNormEps)
	q = q.Transpose(0, 2, 1, 3)
	key = key.Transpose(0, 2, 1, 3)
	value = value.Transpose(0, 2, 1, 3)
	q = mlx.RoPEOffsets(q, m.cfg.rotaryDim, false, m.cfg.ropeTheta, 1, positions.RopeOffsets, nil)
	key = mlx.RoPEOffsets(key, m.cfg.rotaryDim, false, m.cfg.ropeTheta, 1, positions.RopeOffsets, nil)
	if cache != nil && cache.layers[i].key != nil {
		key = mlx.Concatenate([]*mlx.Array{cache.layers[i].key, key}, 2)
		value = mlx.Concatenate([]*mlx.Array{cache.layers[i].value, value}, 2)
	}
	nextKey, nextValue = key, value

	attn := mlx.SDPA(q, key, value, float32(1/math.Sqrt(float64(m.cfg.headDim))), positions.Causal, positions.Mask)
	attn = attn.Transpose(0, 2, 1, 3).Reshape(b, s, m.cfg.numHeads*m.cfg.headDim)
	attn = attn.Mul(gate.Sigmoid())
	out = m.project(attn, prefix+"o_proj.weight")
	return out, nextKey, nextValue
}

func (m *Model) linearAttention(i int, x, pad *mlx.Array, cache *Cache) (out, nextConv, nextState *mlx.Array) {
	b, s, _ := shape3(x, "linear attention input")
	prefix := fmt.Sprintf("layers.%d.linear_attn.", i)
	keyDim := m.cfg.numKeyHeads * m.cfg.keyHeadDim
	valueDim := m.cfg.numValueHeads * m.cfg.valueHeadDim
	convDim := 2*keyDim + valueDim
	qkv := m.project(x, prefix+"in_proj_qkv.weight")
	if pad != nil {
		qkv = mlx.Where(pad.ExpandDims(2), qkv, qkv.MulScalar(0))
	}
	z := m.project(x, prefix+"in_proj_z.weight").Reshape(b, s, m.cfg.numValueHeads, m.cfg.valueHeadDim)
	betaRaw := m.project(x, prefix+"in_proj_b.weight")
	aRaw := m.project(x, prefix+"in_proj_a.weight")

	var convState *mlx.Array
	if cache != nil && cache.layers[i].conv != nil {
		convState = cache.layers[i].conv
	} else {
		convState = mlx.Zeros([]int{b, m.cfg.convKernelSize - 1, convDim}).AsType(x.DType())
	}
	convInput := mlx.Concatenate([]*mlx.Array{convState, qkv}, 1)
	nextConv = convInput.Slice([]int{0, convInput.Shape()[1] - (m.cfg.convKernelSize - 1), 0}, []int{b, convInput.Shape()[1], convDim})
	conv := mlx.Qwen35DepthwiseConv1D(convInput, m.weight(prefix+"conv1d.weight"))
	conv = conv.SiLU()
	q := conv.Slice([]int{0, 0, 0}, []int{b, s, keyDim}).Reshape(b, s, m.cfg.numKeyHeads, m.cfg.keyHeadDim)
	k := conv.Slice([]int{0, 0, keyDim}, []int{b, s, 2 * keyDim}).Reshape(b, s, m.cfg.numKeyHeads, m.cfg.keyHeadDim)
	v := conv.Slice([]int{0, 0, 2 * keyDim}, []int{b, s, convDim}).Reshape(b, s, m.cfg.numValueHeads, m.cfg.valueHeadDim)
	q, k = normalizeQK(q, k, m.cfg.keyHeadDim)

	state := (*mlx.Array)(nil)
	if cache != nil && cache.layers[i].state != nil {
		state = cache.layers[i].state
	} else {
		state = mlx.Zeros([]int{b, m.cfg.numValueHeads, m.cfg.valueHeadDim, m.cfg.keyHeadDim})
	}
	dtBias := m.weight(prefix + "dt_bias")
	logA := m.weight(prefix + "A_log").AsType(mlx.Float32)
	g := mlx.Qwen35ComputeG(logA, aRaw, dtBias)
	// The upstream model applies sigmoid in the projection dtype (normally
	// bf16); the fast kernel then consumes a float32 copy of beta.
	beta := betaRaw.Sigmoid()
	var y *mlx.Array
	if m.Differentiable() {
		y, nextState = gatedDeltaReference(q, k, v, g, beta, state, pad)
	} else {
		// mlx-lm's own kernel (not MLX's fast::gated_delta_update), so the
		// results are bit-identical to mlx-lm.
		y, nextState = mlx.Qwen35GatedDeltaKernel(q, k, v, g, beta, state, pad)
	}
	if pad != nil {
		y = mlx.Where(pad.ExpandDims(2).ExpandDims(3), y, y.MulScalar(0))
	}
	y = rmsNormGated(y, z, m.weight(prefix+"norm.weight"), m.cfg.rmsNormEps)
	y = y.Reshape(b, s, valueDim)
	out = m.project(y, prefix+"out_proj.weight")
	return out, nextConv, nextState
}

func (m *Model) project(x *mlx.Array, canonical string) *mlx.Array {
	return x.Matmul(m.weight(canonical).T())
}

func (m *Model) isLinear(i int) bool {
	return m.cfg.layerTypes[i] == "linear_attention"
}

func (m *Model) writerKind(i int) modelio.WriterKind {
	if m.isLinear(i) {
		return modelio.WriterLinearAttention
	}
	return modelio.WriterAttention
}

func shape3(x *mlx.Array, what string) (int, int, int) {
	s := x.Shape()
	if len(s) != 3 {
		panic(fmt.Sprintf("qwen3_5: %s shape %v, want rank 3", what, s))
	}
	return s[0], s[1], s[2]
}

type forwardContext struct {
	positions *model.Positions
	padCounts []int
}

func (m *Model) newForwardContext(tokens, pad *mlx.Array, cache *Cache) *forwardContext {
	tokenShape := tokens.Shape()
	if len(tokenShape) != 2 {
		panic(fmt.Sprintf("qwen3_5: token shape %v, want [batch sequence]", tokenShape))
	}
	b, s := tokenShape[0], tokenShape[1]
	positions, pads := m.makePositions(b, s, pad, cache)
	return &forwardContext{padCounts: pads, positions: positions}
}

func (m *Model) makePositions(batch, seq int, pad *mlx.Array, cache *Cache) (*model.Positions, []int) {
	pads := readPadCounts(pad, batch, seq)
	if cache != nil {
		if cache.batch != batch {
			panic(fmt.Sprintf("qwen3_5: cache batch %d, input batch %d", cache.batch, batch))
		}
		if cache.offset > 0 {
			for _, n := range pads {
				if n > 0 {
					panic("qwen3_5: padding is supported only on the initial cached prefill")
				}
			}
			pads = cache.padCounts
		}
	}
	offset := 0
	if cache != nil {
		offset = cache.offset
	}
	return model.NewPositions(batch, seq, offset, pads), pads
}

func readPadCounts(pad *mlx.Array, batch, seq int) []int {
	if pad == nil {
		return nil
	}
	shape := pad.Shape()
	if len(shape) != 2 || shape[0] != batch || shape[1] != seq {
		panic(fmt.Sprintf("qwen3_5: pad shape %v, want [%d %d]", shape, batch, seq))
	}
	pads, err := model.PadCounts(pad)
	if err != nil {
		panic("qwen3_5: " + err.Error())
	}
	return pads
}
