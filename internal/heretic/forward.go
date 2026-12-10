package heretic

import (
	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/tokenizer"
)

// lastRow takes position -1 of h [B, S, H] -> [B, H].
func lastRow(h *mlx.Array) *mlx.Array {
	s := h.Shape()
	return h.Slice([]int{0, s[1] - 1, 0}, []int{s[0], s[1], s[2]}).Reshape(s[0], s[2])
}

// residualsLastToken returns the hidden states at the last position for the
// embedding output and after every layer: float32 [B, n_layers+1, H]
// (get_residuals_last_token).
func residualsLastToken(m model.Model, tokens, pad *mlx.Array) *mlx.Array {
	h := m.Embed(tokens)
	rows := []*mlx.Array{lastRow(h).ExpandDims(1)}
	for i := 0; i < m.NumLayers(); i++ {
		h = m.Layer(i, h, pad, nil, nil)
		rows = append(rows, lastRow(h).ExpandDims(1))
	}
	return mlx.Concatenate(rows, 1).AsType(mlx.Float32)
}

// firstTokenLogProbs is log(softmax(logits[:, -1]) + 1e-30) in float32
// (get_first_token_logprobs).
func firstTokenLogProbs(m model.Model, tokens, pad *mlx.Array) *mlx.Array {
	h := m.Embed(tokens)
	for i := 0; i < m.NumLayers(); i++ {
		h = m.Layer(i, h, pad, nil, nil)
	}
	// Like mlx-heretic: logits for every position, then the last one. (Only
	// computing the last position rounds differently in bf16.)
	logits := lastRow(m.Head(h)).AsType(mlx.Float32)
	return logits.Softmax(-1).AddScalar(1e-30).Log()
}

// ComputeResidualMeans averages residualsLastToken over prompts:
// float32 [n_layers+1, H] (compute_residual_means).
func ComputeResidualMeans(m model.Model, tok *tokenizer.Tokenizer, prompts []string, p Prompting, batch int) (*mlx.Array, error) {
	ids := make([][]int32, len(prompts))
	for i, pr := range prompts {
		var err error
		if ids[i], err = buildChatIDs(tok, pr, p); err != nil {
			return nil, err
		}
	}
	var acc *mlx.Array
	err := mlx.Catch(func() {
		for _, b := range batches(len(ids), batch) {
			next := mlx.Scoped(func() []*mlx.Array {
				tokens, pad := pack(ids[b[0]:b[1]])
				h := residualsLastToken(m, tokens, pad).SumAxes([]int{0}, false)
				if acc != nil {
					h = acc.Add(h)
				}
				return []*mlx.Array{h}
			})[0]
			next.Eval()
			acc.Free()
			acc = next
		}
	})
	if err != nil {
		acc.Free()
		return nil, err
	}
	mlx.ClearCache()
	n := mlx.Scalar(float32(len(prompts)))
	out := acc.Div(n) // acc / n, as in Python
	n.Free()
	acc.Free()
	out.Eval()
	return out, nil
}
