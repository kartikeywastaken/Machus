// Package llama implements the standard decoder-only transformer shared by
// Qwen3-era models: Llama 3.x, Mistral Small 3+ and Qwen3 (model_type llama, mistral, qwen3).
//
// Each layer: h = x + Attn(RMSNorm(x)); out = h + MLP(RMSNorm(h)), with
// grouped-query attention, RoPE, and a SwiGLU MLP. Family differences are
// detected from the tensors present: optional biases (attention_bias / mlp_bias), per-head q/k norms
// (Qwen3), tied or separate output head. Reference: mlx_lm/models/{llama,qwen3}.py.
package llama

import (
	"fmt"
	"math"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

func init() {
	model.Register([]string{"llama", "mistral", "qwen3"}, Load)
}

type params struct {
	hidden, layers, heads, kvHeads, headDim, vocab int
	eps                                            float32
	ropeTheta, ropeScale                           float32
	ropeTraditional                                bool
	ropeFreqs                                      []float32 // Llama 3 scaling; nil otherwise
	tied                                           bool
}

// Model is a loaded standard transformer.
type Model struct {
	ck    *modelio.Checkpoint
	p     params
	w     *model.Weights
	freqs *mlx.Array // nil unless the RoPE uses precomputed frequencies
}

// Load builds a Model. Weights are read lazily on first use.
func Load(ck *modelio.Checkpoint, _ model.LoadOptions) (model.Model, error) {
	c := ck.Config
	p := params{
		hidden: c.HiddenSize, layers: c.NumHiddenLayers, heads: c.NumAttentionHeads,
		kvHeads: c.NumKeyValueHeads, headDim: c.HeadDim, vocab: c.VocabSize,
		eps: float32(c.RMSNormEps), tied: c.TieWordEmbeddings,
	}
	if p.eps == 0 {
		p.eps = 1e-6
	}
	if err := parseRope(c, &p); err != nil {
		return nil, err
	}
	if lt := c.LayerTypes; len(lt) > 0 {
		for i, t := range lt {
			if t != "full_attention" {
				return nil, fmt.Errorf("layer %d is %q; only full attention is supported for %s", i, t, c.ModelType)
			}
		}
	}

	w := model.NewWeights(ck)
	m := &Model{ck: ck, p: p, w: w}
	// If the config says tied but the file has a separate head (or vice versa), trust the file.
	m.p.tied = !w.Has("lm_head.weight")

	required := []string{"embed_tokens.weight", "norm.weight"}
	for i := 0; i < p.layers; i++ {
		for _, n := range []string{"input_layernorm.weight", "post_attention_layernorm.weight",
			"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
			"self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"} {
			required = append(required, layerName(i, n))
		}
	}
	for _, n := range required {
		if !w.Has(n) {
			return nil, fmt.Errorf("%s: missing tensor %q (is this really a %s checkpoint?)", ck.Dir, n, c.ModelType)
		}
	}
	if len(ck.Layers) != p.layers {
		return nil, fmt.Errorf("%s: config says %d layers, found %d", ck.Dir, p.layers, len(ck.Layers))
	}
	if p.ropeFreqs != nil {
		m.freqs = mlx.FromFloat32(p.ropeFreqs, []int{len(p.ropeFreqs)}).Persist()
	}
	return m, nil
}

// parseRope reads rope_theta and rope_scaling (or the newer rope_parameters).
func parseRope(c *modelio.Config, p *params) error {
	p.ropeTheta, p.ropeScale = float32(c.RopeTheta), 1
	if b, ok := c.Raw["rope_traditional"].(bool); ok {
		p.ropeTraditional = b
	}
	scaling, _ := c.Raw["rope_scaling"].(map[string]any)
	if rp, ok := c.Raw["rope_parameters"].(map[string]any); ok && scaling == nil {
		scaling = rp
	}
	if scaling != nil {
		if th, ok := scaling["rope_theta"].(float64); ok && p.ropeTheta == 0 {
			p.ropeTheta = float32(th)
		}
	}
	if p.ropeTheta == 0 {
		p.ropeTheta = 10000
	}
	if scaling == nil {
		return nil
	}
	kind, _ := scaling["rope_type"].(string)
	if kind == "" {
		kind, _ = scaling["type"].(string)
	}
	num := func(key string, def float64) float64 {
		if v, ok := scaling[key].(float64); ok {
			return v
		}
		return def
	}
	switch kind {
	case "", "default":
	case "linear":
		p.ropeScale = float32(1 / num("factor", 1))
	case "llama3":
		p.ropeFreqs = llama3Freqs(p.headDim, float64(p.ropeTheta), num("factor", 8),
			num("low_freq_factor", 1), num("high_freq_factor", 4), num("original_max_position_embeddings", 8192))
	default:
		return fmt.Errorf("RoPE scaling %q is not supported yet", kind)
	}
	return nil
}

// llama3Freqs reproduces mlx_lm's Llama3RoPE frequency table: long wavelengths
// are stretched by `factor`, short ones kept, and the band between blended.
func llama3Freqs(dims int, base, factor, lowFF, highFF, oldCtx float64) []float32 {
	lowWave, highWave := oldCtx/lowFF, oldCtx/highFF
	out := make([]float32, dims/2)
	for i := range out {
		f := math.Pow(base, float64(2*i)/float64(dims))
		wave := 2 * math.Pi * f
		if wave > lowWave {
			f *= factor
		}
		if wave > highWave && wave < lowWave {
			smooth := (oldCtx/wave - lowFF) / (highFF - lowFF)
			f = f / ((1-smooth)/factor + smooth)
		}
		out[i] = float32(f)
	}
	return out
}

func layerName(i int, rest string) string { return fmt.Sprintf("layers.%d.%s", i, rest) }

// ---------------------------------------------------------------------------
// model.Model
// ---------------------------------------------------------------------------

func (m *Model) Checkpoint() *modelio.Checkpoint { return m.ck }
func (m *Model) NumLayers() int                  { return m.p.layers }

// Cache is the generation state: one KV cache per layer, plus the padding
// counts fixed by the first (prefill) call.
type Cache struct {
	layers []model.KVCache
	pads   []int
	batch  int
}

func (c *Cache) Offset() int { return c.layers[len(c.layers)-1].Len() }

func (c *Cache) Free() {
	for i := range c.layers {
		c.layers[i].Free()
	}
}

func (m *Model) NewCache(batch int) model.Cache {
	return &Cache{layers: make([]model.KVCache, m.p.layers), batch: batch}
}

func (m *Model) Embed(tokens *mlx.Array) *mlx.Array {
	return m.w.Get("embed_tokens.weight").Take(tokens, 0)
}

func (m *Model) Head(h *mlx.Array) *mlx.Array {
	return mlx.Scoped(func() []*mlx.Array {
		n := mlx.RMSNorm(h, m.w.Get("norm.weight"), m.p.eps)
		head := m.w.Get("embed_tokens.weight")
		if !m.p.tied {
			head = m.w.Get("lm_head.weight")
		}
		return []*mlx.Array{n.Matmul(head.T())}
	})[0]
}

func (m *Model) Forward(tokens, pad *mlx.Array, cache model.Cache, hooks *model.Hooks) *mlx.Array {
	c := m.cacheOf(cache)
	s := tokens.Shape()
	pads := m.resolvePads(pad, c, s[0])
	offset := 0
	if c != nil {
		offset = c.Offset()
	}
	pos := model.NewPositions(s[0], s[1], offset, pads)
	defer pos.Free()

	return mlx.Scoped(func() []*mlx.Array {
		h := m.Embed(tokens)
		if hooks != nil && hooks.Residual != nil {
			if r := hooks.Residual(-1, h); r != nil {
				h = r
			}
		}
		for i := 0; i < m.p.layers; i++ {
			h = m.layer(i, h, pos, c, hooks)
		}
		return []*mlx.Array{m.Head(h)}
	})[0]
}

func (m *Model) Layer(i int, h, pad *mlx.Array, cache model.Cache, hooks *model.Hooks) *mlx.Array {
	if i < 0 || i >= m.p.layers {
		panic(&mlx.Error{Msg: fmt.Sprintf("layer %d out of range [0, %d)", i, m.p.layers)})
	}
	c := m.cacheOf(cache)
	s := h.Shape()
	pads := m.resolvePads(pad, c, s[0])
	offset := 0
	if c != nil {
		offset = c.layers[i].Len()
	}
	pos := model.NewPositions(s[0], s[1], offset, pads)
	defer pos.Free()
	return mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{m.layer(i, h, pos, c, hooks)} })[0]
}

func (m *Model) cacheOf(cache model.Cache) *Cache {
	if cache == nil {
		return nil
	}
	c, ok := cache.(*Cache)
	if !ok {
		panic(&mlx.Error{Msg: fmt.Sprintf("cache of type %T does not belong to a llama model", cache)})
	}
	return c
}

// resolvePads returns the padding counts for this call. The first call on a
// cache fixes them; later calls (decode steps) must not add padding.
func (m *Model) resolvePads(pad *mlx.Array, c *Cache, batch int) []int {
	pads, err := model.PadCounts(pad)
	if err != nil {
		panic(&mlx.Error{Msg: err.Error()})
	}
	if c == nil {
		return pads
	}
	if c.batch != batch {
		panic(&mlx.Error{Msg: fmt.Sprintf("cache is for batch %d, got %d", c.batch, batch)})
	}
	if c.Offset() == 0 {
		if pads != nil {
			c.pads = pads
		}
		return c.pads
	}
	for _, n := range pads {
		if n != 0 {
			panic(&mlx.Error{Msg: "padding is only allowed in the first call on a cache"})
		}
	}
	return c.pads
}

func (m *Model) layer(i int, x *mlx.Array, pos *model.Positions, c *Cache, hooks *model.Hooks) *mlx.Array {
	p := m.p
	w := func(n string) *mlx.Array { return m.w.Get(layerName(i, n)) }
	opt := func(n string) *mlx.Array { return m.w.Opt(layerName(i, n)) }
	s := x.Shape()
	B, L := s[0], s[1]

	// Attention.
	n := mlx.RMSNorm(x, w("input_layernorm.weight"), p.eps)
	q := linear(n, w("self_attn.q_proj.weight"), opt("self_attn.q_proj.bias")).Reshape(B, L, p.heads, p.headDim)
	k := linear(n, w("self_attn.k_proj.weight"), opt("self_attn.k_proj.bias")).Reshape(B, L, p.kvHeads, p.headDim)
	v := linear(n, w("self_attn.v_proj.weight"), opt("self_attn.v_proj.bias")).Reshape(B, L, p.kvHeads, p.headDim)
	if qn := opt("self_attn.q_norm.weight"); qn != nil { // Qwen3
		q = mlx.RMSNorm(q, qn, p.eps)
		k = mlx.RMSNorm(k, w("self_attn.k_norm.weight"), p.eps)
	}
	q, k, v = q.Transpose(0, 2, 1, 3), k.Transpose(0, 2, 1, 3), v.Transpose(0, 2, 1, 3)
	q = mlx.RoPEOffsets(q, p.headDim, p.ropeTraditional, p.ropeTheta, p.ropeScale, pos.RopeOffsets, m.freqs)
	k = mlx.RoPEOffsets(k, p.headDim, p.ropeTraditional, p.ropeTheta, p.ropeScale, pos.RopeOffsets, m.freqs)
	if c != nil {
		k, v = c.layers[i].Append(k, v)
	}
	o := mlx.SDPA(q, k, v, float32(1/math.Sqrt(float64(p.headDim))), pos.Causal, pos.Mask)
	o = o.Transpose(0, 2, 1, 3).Reshape(B, L, p.heads*p.headDim)
	a := linear(o, w("self_attn.o_proj.weight"), opt("self_attn.o_proj.bias"))
	a = writerHook(hooks, i, modelio.WriterAttention, a)
	h := x.Add(a)

	// MLP (SwiGLU).
	n2 := mlx.RMSNorm(h, w("post_attention_layernorm.weight"), p.eps)
	g := linear(n2, w("mlp.gate_proj.weight"), opt("mlp.gate_proj.bias"))
	u := linear(n2, w("mlp.up_proj.weight"), opt("mlp.up_proj.bias"))
	d := linear(g.SiLU().Mul(u), w("mlp.down_proj.weight"), opt("mlp.down_proj.bias"))
	d = writerHook(hooks, i, modelio.WriterMLP, d)
	out := h.Add(d)

	if hooks != nil && hooks.Residual != nil {
		if r := hooks.Residual(i, out); r != nil {
			out = r
		}
	}
	return out
}

// linear computes x Wᵀ + b (W is [out, in], as stored by HuggingFace).
func linear(x, wt, b *mlx.Array) *mlx.Array {
	y := x.Matmul(wt.T())
	if b != nil {
		y = y.Add(b)
	}
	return y
}

func writerHook(h *model.Hooks, layer int, kind modelio.WriterKind, y *mlx.Array) *mlx.Array {
	if h != nil && h.WriterOutput != nil {
		if r := h.WriterOutput(layer, kind, y); r != nil {
			return r
		}
	}
	return y
}

// layerTensors lists layer i's canonical tensor names present in the file.
func (m *Model) layerTensors(i int) []string {
	var out []string
	for _, n := range []string{"input_layernorm.weight", "post_attention_layernorm.weight",
		"self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.weight", "self_attn.k_proj.bias",
		"self_attn.v_proj.weight", "self_attn.v_proj.bias", "self_attn.o_proj.weight", "self_attn.o_proj.bias",
		"self_attn.q_norm.weight", "self_attn.k_norm.weight",
		"mlp.gate_proj.weight", "mlp.gate_proj.bias", "mlp.up_proj.weight", "mlp.up_proj.bias",
		"mlp.down_proj.weight", "mlp.down_proj.bias"} {
		if name := layerName(i, n); m.w.Has(name) {
			out = append(out, name)
		}
	}
	return out
}

func (m *Model) ReleaseLayer(i int) { m.w.Release(m.layerTensors(i)...) }

func (m *Model) Weight(canonical string) (*mlx.Array, bool) {
	if !m.w.Has(canonical) {
		return nil, false
	}
	return m.w.Get(canonical), true
}

func (m *Model) SetWeight(canonical string, a *mlx.Array) error { return m.w.Set(canonical, a) }

func (m *Model) Free() {
	m.w.Free()
	m.freqs.Free()
}
