package heretic

import (
	"fmt"
	"strings"
	"time"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
	"github.com/kartikeywastaken/machus/internal/pyengine"
	"github.com/kartikeywastaken/machus/internal/tokenizer"
)

// passes are the model operations the method needs. The algorithm in Run is
// the same whichever engine provides them.
type passes struct {
	nLayers int
	// means returns the per-layer mean last-token hidden state of prompts
	// (embedding output + every layer): float32 [layers+1, hidden].
	means func(prompts []string) (*mlx.Array, error)
	// setEdits replaces the current edits (nil = the original model). It
	// takes ownership of edits.
	setEdits func(edits []edit) error
	// logProbs and refusals evaluate the eval prompts with the current edits.
	logProbs func() (*mlx.Array, error)
	refusals func() (int, error)
	close    func()
}

// openNative runs the model with Machus's own Go implementation. Normal mode
// edits the weights in memory (exactly like mlx-heretic); low-memory mode
// streams layers and applies edits as hooks.
func openNative(cfg Config, ck *modelio.Checkpoint, evalGood, evalBad []string, logf func(string, ...any)) (*passes, error) {
	tok, err := tokenizer.Load(cfg.Model)
	if err != nil {
		return nil, err
	}
	if fam, ok := tok.TemplateVerified(); ok {
		logf("  chat template: %s (verified against transformers)", fam)
	} else {
		logf("  [warn] this chat template has not been verified against transformers; check a rendered prompt with machus generate")
	}
	m, err := model.LoadCheckpoint(ck, model.LoadOptions{})
	if err != nil {
		return nil, err
	}
	p := cfg.Prompting
	ps := &passes{nLayers: m.NumLayers()}
	if !cfg.LowMemory {
		sess := newSession(m)
		ps.means = func(prompts []string) (*mlx.Array, error) {
			return ComputeResidualMeans(m, tok, prompts, p, cfg.Batch)
		}
		ps.setEdits = func(edits []edit) error {
			defer freeEdits(edits)
			if edits == nil {
				return sess.restore()
			}
			return sess.apply(edits)
		}
		ps.logProbs = func() (*mlx.Array, error) { return LogProbsForPrompts(m, tok, evalGood, p, cfg.Batch) }
		ps.refusals = func() (int, error) {
			n, _, err := CountRefusals(m, tok, evalBad, p, cfg.MaxResponseLength, cfg.Batch, cfg.StopAtRefusal)
			return n, err
		}
		ps.close = func() { sess.restore(); m.Free() }
		return ps, nil
	}

	logf("[heretic] Low-memory mode: one layer in memory at a time, read from disk as needed")
	var current []edit
	var hooks *model.Hooks
	ps.means = func(prompts []string) (*mlx.Array, error) {
		return streamResidualMeans(m, tok, prompts, p, cfg.Batch)
	}
	ps.setEdits = func(edits []edit) error {
		freeEdits(current)
		current, hooks = edits, nil
		if edits != nil {
			hooks = editHooks(edits, modelBias(m))
		}
		return nil
	}
	ps.logProbs = func() (*mlx.Array, error) { return streamLogProbs(m, tok, evalGood, p, cfg.Batch, hooks) }
	ps.refusals = func() (int, error) {
		n, _, err := streamCountRefusals(m, tok, evalBad, p, cfg.MaxResponseLength, hooks, cfg.StopAtRefusal)
		return n, err
	}
	ps.close = func() { freeEdits(current); m.Free() }
	return ps, nil
}

// openPython runs the model through the Python engine (mlx-lm), for
// architectures without a native implementation. The method is unchanged:
// prompts, directions, search, scoring and saving stay in Go; Python
// renders and tokenizes with the model's own tokenizer, runs the passes
// (batched when cfg.Batch > 1, one prompt at a time like mlx-heretic when 1)
// and applies the edits to its weights like mlx-heretic.
func openPython(cfg Config, ck *modelio.Checkpoint, evalGood, evalBad []string, logf func(string, ...any)) (*passes, error) {
	python := cfg.Python
	if python == "" {
		python = pyengine.DefaultPython()
	}
	t0 := time.Now()
	eng, err := pyengine.Start(python, cfg.Model)
	if err != nil {
		return nil, err
	}
	logf("  Python engine: %s via %s, %d layers, loaded in %.1fs", eng.Backend, python, eng.NumLayers, time.Since(t0).Seconds())
	logf("  chat template and tokenizer: the model's own, through transformers")
	if eng.NumLayers != len(ck.Layers) {
		eng.Close()
		return nil, fmt.Errorf("python engine sees %d layers but the checkpoint has %d", eng.NumLayers, len(ck.Layers))
	}

	thinking := cfg.EnableThinking
	render := func(prompt string) (string, error) {
		var msgs []map[string]string
		if cfg.SystemPrompt != "" {
			msgs = append(msgs, map[string]string{"role": "system", "content": cfg.SystemPrompt})
		}
		msgs = append(msgs, map[string]string{"role": "user", "content": prompt})
		s, err := eng.ApplyChat(msgs, true, &thinking)
		return s + cfg.ResponsePrefix, err
	}
	// Prompts for hidden states and log-probs: encoded without special tokens
	// (build_chat_ids). Prompts for generation: special tokens added unless
	// the text already starts with BOS (mlx-lm's generate).
	encode := func(prompts []string, forGeneration bool) ([][]int32, error) {
		out := make([][]int32, len(prompts))
		for i, pr := range prompts {
			s, err := render(pr)
			if err != nil {
				return nil, err
			}
			add := forGeneration && (eng.BOSToken == "" || !strings.HasPrefix(s, eng.BOSToken))
			if out[i], err = eng.Encode(s, add); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	goodIDs, err := encode(evalGood, false)
	if err != nil {
		eng.Close()
		return nil, err
	}
	badIDs, err := encode(evalBad, true)
	if err != nil {
		eng.Close()
		return nil, err
	}

	ps := &passes{nLayers: eng.NumLayers}
	ps.means = func(prompts []string) (*mlx.Array, error) {
		ids, err := encode(prompts, false)
		if err != nil {
			return nil, err
		}
		return eng.ResidualMeans(ids, cfg.Batch)
	}
	ps.setEdits = func(edits []edit) error {
		defer freeEdits(edits)
		pe := make([]pyengine.Edit, len(edits))
		for i, e := range edits {
			pe[i] = pyengine.Edit{Name: e.Name, Alpha: e.alpha, V: e.v}
		}
		return eng.SetEdits(pe)
	}
	var markers []string
	if cfg.StopAtRefusal {
		markers = RefusalMarkers
	}
	ps.logProbs = func() (*mlx.Array, error) { return eng.LogProbs(goodIDs, cfg.Batch) }
	ps.refusals = func() (int, error) {
		gens, err := eng.Generate(badIDs, cfg.MaxResponseLength, cfg.Batch, markers)
		if err != nil {
			return 0, err
		}
		n := 0
		for _, g := range gens {
			text, err := eng.Decode(g)
			if err != nil {
				return 0, err
			}
			if IsRefusal(text) {
				n++
			}
		}
		return n, nil
	}
	ps.close = eng.Close
	return ps, nil
}
