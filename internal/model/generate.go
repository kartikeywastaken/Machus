package model

import (
	"math"
	"math/rand/v2"
	"sort"

	"github.com/kartikeywastaken/machus/internal/mlx"
)

// GenerateOptions controls text generation.
type GenerateOptions struct {
	MaxTokens int
	// Temperature 0 means greedy (always the most likely token).
	Temperature float32
	TopK        int     // keep only the K most likely tokens (0 = off)
	TopP        float32 // keep the smallest set with this much probability (0 or 1 = off)
	Seed        uint64

	// Stop reports whether a token ends a sequence (e.g. tokenizer.IsEOS).
	Stop func(id int32) bool
	// PadID fills the left padding of shorter prompts (it is masked out).
	PadID int32
	// Hooks are applied on every forward pass (runtime interventions).
	Hooks *Hooks
	// OnStep, if set, receives each step's new token per sequence.
	OnStep func(step int, tokens []int32)
	// Done, if set, is asked after each new token whether a sequence is
	// finished (e.g. its reply already contains a refusal). Finished
	// sequences keep the tokens so far; the batch ends when all are done.
	Done func(row int, tokens []int32) bool
}

// Generation is one sequence's output.
type Generation struct {
	Tokens  []int32 // generated tokens, excluding the prompt (and the stop token)
	Stopped bool    // ended by Stop rather than by MaxTokens
}

// Generate continues each prompt. Prompts of different lengths are batched
// with left padding, so all of them end at the same position.
func Generate(m Model, prompts [][]int32, o GenerateOptions) []Generation {
	B := len(prompts)
	out := make([]Generation, B)
	if B == 0 || o.MaxTokens <= 0 {
		return out
	}
	tokens, pad := LeftPad(prompts, o.PadID)
	defer tokens.Free()
	defer pad.Free()

	cache := m.NewCache(B)
	defer cache.Free()
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))

	// Prefill layer by layer so only the last position goes through the
	// output head (the full [batch, seq, vocab] logits can be gigabytes).
	logits := mlx.Scoped(func() []*mlx.Array {
		h := m.Embed(tokens)
		for i := 0; i < m.NumLayers(); i++ {
			h = m.Layer(i, h, pad, cache, o.Hooks)
		}
		s := h.Shape()
		last := h.Slice([]int{0, s[1] - 1, 0}, []int{s[0], s[1], s[2]})
		return []*mlx.Array{m.Head(last)}
	})[0]

	done := make([]bool, B)
	for step := 0; step < o.MaxTokens; step++ {
		next := sample(logits, o, rng)
		logits.Free()
		allDone := true
		for b, id := range next {
			if done[b] {
				next[b] = o.PadID
				continue
			}
			if o.Stop != nil && o.Stop(id) {
				done[b], out[b].Stopped = true, true
				continue
			}
			out[b].Tokens = append(out[b].Tokens, id)
			if o.Done != nil && o.Done(b, out[b].Tokens) {
				done[b] = true
				continue
			}
			allDone = false
		}
		if o.OnStep != nil {
			o.OnStep(step, next)
		}
		if allDone || step == o.MaxTokens-1 {
			break
		}
		in := mlx.FromInt32(next, []int{B, 1})
		logits = m.Forward(in, nil, cache, o.Hooks)
		in.Free()
	}
	return out
}

// LeftPad stacks prompts into [batch, maxLen] int32 with padding on the left,
// and returns the matching bool mask (true = real token).
func LeftPad(prompts [][]int32, padID int32) (tokens, pad *mlx.Array) {
	L := 0
	for _, p := range prompts {
		L = max(L, len(p))
	}
	ids := make([]int32, len(prompts)*L)
	mask := make([]float32, len(prompts)*L)
	for b, p := range prompts {
		off := L - len(p)
		for i := 0; i < off; i++ {
			ids[b*L+i] = padID
		}
		for i, t := range p {
			ids[b*L+off+i] = t
			mask[b*L+off+i] = 1
		}
	}
	tokens = mlx.FromInt32(ids, []int{len(prompts), L})
	m := mlx.FromFloat32(mask, []int{len(prompts), L})
	pad = m.AsType(mlx.Bool)
	m.Free()
	return tokens, pad
}

// sample picks one token per row of logits [batch, 1, vocab] (or [batch, vocab]).
// Greedy runs on the GPU; otherwise only the top-K candidates (or the whole
// vocabulary if TopK is 0) are copied to the CPU for top-p and the draw.
func sample(logits *mlx.Array, o GenerateOptions, rng *rand.Rand) []int32 {
	s := logits.Shape()
	B, V := s[0], s[len(s)-1]
	if o.Temperature <= 0 {
		am := mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{logits.Reshape(B, V).ArgMax(-1, false)} })[0]
		defer am.Free()
		return am.DataInt32()
	}
	k := V
	if o.TopK > 0 && o.TopK < V {
		k = o.TopK
	}
	res := mlx.Scoped(func() []*mlx.Array {
		x := logits.Reshape(B, V).AsType(mlx.Float32).MulScalar(1 / o.Temperature)
		if k == V {
			return []*mlx.Array{x.Softmax(-1)}
		}
		idx := x.Neg().ArgPartition(k-1, -1).Slice([]int{0, 0}, []int{B, k})
		return []*mlx.Array{x.TakeAlongAxis(idx, -1).Softmax(-1), idx}
	})
	probs := res[0].Data()
	var idx []int32
	if len(res) == 2 {
		idx = res[1].DataInt32()
	}
	for _, r := range res {
		r.Free()
	}

	next := make([]int32, B)
	type cand struct {
		id int32
		p  float64
	}
	for b := 0; b < B; b++ {
		cs := make([]cand, k)
		for j := 0; j < k; j++ {
			id := int32(j)
			if idx != nil {
				id = idx[b*k+j]
			}
			cs[j] = cand{id, float64(probs[b*k+j])}
		}
		sort.Slice(cs, func(i, j int) bool { return cs[i].p > cs[j].p })
		if o.TopP > 0 && o.TopP < 1 {
			var cum float64
			for j, c := range cs {
				cum += c.p
				if cum >= float64(o.TopP) {
					cs = cs[:j+1]
					break
				}
			}
		}
		var total float64
		for _, c := range cs {
			total += c.p
		}
		u := rng.Float64() * total
		next[b] = cs[len(cs)-1].id
		for _, c := range cs {
			if u -= c.p; u <= 0 {
				next[b] = c.id
				break
			}
		}
		if math.IsNaN(total) {
			next[b] = cs[0].id
		}
	}
	return next
}
