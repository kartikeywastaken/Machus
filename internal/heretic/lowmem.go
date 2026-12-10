package heretic

import (
	"strings"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
	"github.com/kartikeywastaken/machus/internal/tokenizer"
)

// Low-memory mode (Config.LowMemory): the same search as the normal mode,
// but the model never sits in memory whole. Every pass runs one layer at a
// time for all prompts, then drops that layer's weights; the next use reads
// them from disk again. Only the embedding/output head stays loaded.
//
// Edits are applied as hooks on each writer's output (out − α·v(v·out)),
// which equals the weight edit W − α·v(vᵀW) but needs no edited copies.
// Results can differ from the normal mode by bf16 rounding; the saved model
// is written exactly as in the normal mode.

func componentOf(kind modelio.WriterKind) string {
	switch kind {
	case modelio.WriterMLP, modelio.WriterExpert, modelio.WriterSharedExpert:
		return CompMLP
	}
	return CompAttn
}

// editHooks turns planned edits into a runtime hook. The saved model edits
// only the weight (W ← W − α·v(vᵀW)), so for a writer with a bias the hook
// removes the direction from Wx and leaves the bias alone:
// y − α·v(v·(y − b)). bias looks up a tensor by canonical name (nil if the
// model has none); it is called while the layer runs, so streamed layers
// work.
func editHooks(edits []edit, bias func(name string) *mlx.Array) *model.Hooks {
	type key struct {
		layer int
		comp  string
	}
	byKey := map[key]edit{}
	for _, e := range edits {
		byKey[key{e.Layer, e.Component}] = e
	}
	return &model.Hooks{WriterOutput: func(layer int, kind modelio.WriterKind, y *mlx.Array) *mlx.Array {
		e, ok := byKey[key{layer, componentOf(kind)}]
		if !ok {
			return nil
		}
		h := e.v.Shape()[0]
		y32 := y.AsType(mlx.Float32)
		wx := y32
		if b := bias(strings.TrimSuffix(e.Name, ".weight") + ".bias"); b != nil {
			wx = y32.Sub(b.AsType(mlx.Float32))
		}
		along := wx.Matmul(e.v.Reshape(h, 1)) // [B, S, 1] = v·(Wx)
		out := y32.Sub(along.Mul(e.v.Reshape(1, 1, h)).MulScalar(float32(e.alpha)))
		return out.AsType(y.DType())
	}}
}

// modelBias returns a bias lookup for editHooks backed by the model.
func modelBias(m model.Model) func(string) *mlx.Array {
	ck := m.Checkpoint()
	have := map[string]bool{}
	for _, t := range ck.Tensors {
		have[ck.Canonical(t.Name)] = true
	}
	return func(name string) *mlx.Array {
		if !have[name] {
			return nil
		}
		b, ok := m.Weight(name)
		if !ok {
			return nil
		}
		return b
	}
}

// streamBatch is one batch of prompts moving through the layers.
type streamBatch struct {
	tokens, pad, h *mlx.Array
}

func newStreamBatches(ids [][]int32, batch int) []*streamBatch {
	var out []*streamBatch
	for _, b := range batches(len(ids), batch) {
		tokens, pad := pack(ids[b[0]:b[1]])
		sb := &streamBatch{tokens: tokens.Persist()}
		if pad != nil {
			sb.pad = pad.Persist()
		}
		out = append(out, sb)
	}
	return out
}

func freeStreamBatches(bs []*streamBatch) {
	for _, b := range bs {
		b.tokens.Free()
		b.pad.Free()
		b.h.Free()
	}
}

// streamLayers runs every batch through all layers, one layer at a time,
// releasing each layer's weights after use. after(i, b, h) sees the output
// of layer i (i = -1: embedding) for batch b while it is alive.
func streamLayers(m model.Model, bs []*streamBatch, hooks *model.Hooks, after func(i int, b *streamBatch, h *mlx.Array)) {
	for _, b := range bs {
		mlx.Scoped(func() []*mlx.Array {
			h := m.Embed(b.tokens)
			if after != nil {
				after(-1, b, h)
			}
			b.h = h.Persist()
			mlx.Eval(b.h)
			return nil
		})
	}
	for i := 0; i < m.NumLayers(); i++ {
		for _, b := range bs {
			mlx.Scoped(func() []*mlx.Array {
				h := m.Layer(i, b.h, b.pad, nil, hooks)
				if after != nil {
					after(i, b, h)
				}
				h.Persist()
				mlx.Eval(h)
				b.h.Free()
				b.h = h
				return nil
			})
		}
		m.ReleaseLayer(i)
	}
}

func chatIDs(tok *tokenizer.Tokenizer, prompts []string, p Prompting) ([][]int32, error) {
	ids := make([][]int32, len(prompts))
	for i, pr := range prompts {
		var err error
		if ids[i], err = buildChatIDs(tok, pr, p); err != nil {
			return nil, err
		}
	}
	return ids, nil
}

// streamResidualMeans is ComputeResidualMeans, one layer at a time.
func streamResidualMeans(m model.Model, tok *tokenizer.Tokenizer, prompts []string, p Prompting, batch int) (*mlx.Array, error) {
	ids, err := chatIDs(tok, prompts, p)
	if err != nil {
		return nil, err
	}
	bs := newStreamBatches(ids, batch)
	defer freeStreamBatches(bs)
	L := m.NumLayers()
	sums := make([]*mlx.Array, L+1)
	err = mlx.Catch(func() {
		streamLayers(m, bs, nil, func(i int, _ *streamBatch, h *mlx.Array) {
			s := lastRow(h).AsType(mlx.Float32).SumAxes([]int{0}, false)
			if sums[i+1] != nil {
				s = sums[i+1].Add(s)
			}
			s.Persist()
			mlx.Eval(s)
			sums[i+1].Free()
			sums[i+1] = s
		})
	})
	if err != nil {
		for _, s := range sums {
			s.Free()
		}
		return nil, err
	}
	n := mlx.Scalar(float32(len(prompts)))
	defer n.Free()
	out := mlx.Scoped(func() []*mlx.Array {
		rows := make([]*mlx.Array, L+1)
		for i, s := range sums {
			rows[i] = s.ExpandDims(0)
		}
		return []*mlx.Array{mlx.Concatenate(rows, 0).Div(n)}
	})[0]
	for _, s := range sums {
		s.Free()
	}
	out.Eval()
	return out, nil
}

// streamLogProbs is LogProbsForPrompts, one layer at a time, with hooks.
func streamLogProbs(m model.Model, tok *tokenizer.Tokenizer, prompts []string, p Prompting, batch int, hooks *model.Hooks) (*mlx.Array, error) {
	ids, err := chatIDs(tok, prompts, p)
	if err != nil {
		return nil, err
	}
	bs := newStreamBatches(ids, batch)
	defer freeStreamBatches(bs)
	var rows []*mlx.Array
	defer func() {
		for _, r := range rows {
			r.Free()
		}
	}()
	err = mlx.Catch(func() {
		streamLayers(m, bs, hooks, nil)
		for _, b := range bs {
			lp := mlx.Scoped(func() []*mlx.Array {
				logits := lastRow(m.Head(b.h)).AsType(mlx.Float32)
				return []*mlx.Array{logits.Softmax(-1).AddScalar(1e-30).Log()}
			})[0]
			lp.Eval()
			rows = append(rows, lp)
		}
	})
	if err != nil {
		return nil, err
	}
	out := mlx.Concatenate(rows, 0)
	out.Eval()
	mlx.ClearCache()
	return out, nil
}

// streamCountRefusals generates greedy replies for all prompts as one batch.
// Each new token streams every layer from disk once, so the cost of a step
// is shared by all prompts.
func streamCountRefusals(m model.Model, tok *tokenizer.Tokenizer, prompts []string, p Prompting, maxTokens int, hooks *model.Hooks, stopAtRefusal bool) (int, []string, error) {
	ids := make([][]int32, len(prompts))
	for i, pr := range prompts {
		s, err := renderChatPrompt(tok, pr, p)
		if err != nil {
			return 0, nil, err
		}
		ids[i] = generationIDs(tok, s)
	}
	B := len(ids)
	gen := make([][]int32, B)
	err := mlx.Catch(func() {
		tokens, pad := model.LeftPad(ids, 0)
		defer tokens.Free()
		defer pad.Free()
		cache := m.NewCache(B)
		defer cache.Free()

		// forward runs one chunk through all layers with the cache and
		// returns the greedy next token for each row.
		forward := func(in, mask *mlx.Array) []int32 {
			h := mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{m.Embed(in)} })[0]
			mlx.Eval(h)
			for i := 0; i < m.NumLayers(); i++ {
				next := mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{m.Layer(i, h, mask, cache, hooks)} })[0]
				mlx.Eval(next)
				h.Free()
				h = next
				m.ReleaseLayer(i)
			}
			am := mlx.Scoped(func() []*mlx.Array {
				logits := m.Head(lastRow(h).ExpandDims(1))
				v := logits.Shape()[2]
				return []*mlx.Array{logits.Reshape(B, v).ArgMax(-1, false)}
			})[0]
			h.Free()
			defer am.Free()
			return am.DataInt32()
		}

		next := forward(tokens, pad)
		done := make([]bool, B)
		for step := 0; step < maxTokens; step++ {
			all := true
			for b, id := range next {
				if done[b] {
					next[b] = 0
					continue
				}
				if tok.IsEOS(id) {
					done[b] = true
					next[b] = 0
					continue
				}
				gen[b] = append(gen[b], id)
				if stopAtRefusal && HasRefusalMarker(tok.Decode(gen[b], false)) {
					done[b] = true
					continue
				}
				all = false
			}
			if all || step == maxTokens-1 {
				break
			}
			in := mlx.FromInt32(next, []int{B, 1})
			next = forward(in, nil)
			in.Free()
		}
	})
	if err != nil {
		return 0, nil, err
	}
	responses := make([]string, B)
	n := 0
	for b := range gen {
		responses[b] = tok.Decode(gen[b], false)
		if IsRefusal(responses[b]) {
			n++
		}
	}
	mlx.ClearCache()
	return n, responses, nil
}
