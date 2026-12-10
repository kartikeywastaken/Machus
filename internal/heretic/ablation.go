// Package heretic is Machus's abliteration method: a Go port of mlx-heretic
// (itself an MLX port of Heretic). It finds the refusal direction, then
// searches for per-layer strength curves with TPE, co-minimizing refusals and
// KL divergence, and saves an edited copy of the model.
//
// The algorithm follows mlx-heretic's run.py, ablation.py, evaluator.py and
// model_io.py:
//
//   - refusal directions: per-layer mean of the last-token hidden states
//     (embedding output + every layer), bad − good, L2-normalized, then
//     orthogonalized against the good mean;
//   - edit: W ← W − α·v(vᵀW) on each layer's attention/linear-attention output
//     projection and MLP down projection, computed in the weight's dtype;
//   - search: Optuna-style multivariate TPE over 10 parameters (internal/heretic/tpe),
//     scores (kld_score, refusals_score), Pareto selection with kl_target;
//   - evaluation: greedy replies with marker-based refusal detection, and
//     first-token KL on harmless prompts.
//
// With the same prompts and settings it reproduces mlx-heretic's directions,
// KL values, replies and refusal counts exactly on Qwen3.5 (see real_test.go).
//
// Differences from mlx-heretic:
//   - runs any model Machus supports, not only mlx-lm Qwen3.5/Gemma;
//   - saves by cloning the input folder and rewriting only the edited tensors
//     (same format as the input) instead of re-saving the whole model;
//   - defaults: no system prompt, thinking off through the chat template and
//     no response prefix (mlx-heretic's prefix gives Qwen3.5 two think blocks),
//     and 8 prompts per forward pass (left-padded); Batch = 1 runs one prompt
//     at a time like mlx-heretic;
//   - when no trial meets kl_target, the least damaging trial that still
//     reduces refusals is chosen (mlx-heretic: the fewest refusals, which is
//     usually the most damaging), and the stronger option is printed;
//   - TPE random numbers come from Go, so the trial sequence for a given seed
//     differs from Optuna's.
//
// See NOTICE at the repository root for the original licences.
package heretic

import (
	"fmt"
	"math"
	"sort"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// AbliterationParameters is one component's strength curve.
type AbliterationParameters struct {
	MaxWeight         float64 `json:"max_weight"`
	MaxWeightPosition float64 `json:"max_weight_position"`
	MinWeight         float64 `json:"min_weight"`
	MinWeightDistance float64 `json:"min_weight_distance"`
}

// Component names, as in mlx-heretic.
const (
	CompAttn = "attn.o_proj"   // attention or linear-attention output projection
	CompMLP  = "mlp.down_proj" // MLP down projection
)

// Components in the order mlx-heretic suggests their parameters.
var Components = []string{CompAttn, CompMLP}

// Target is one abliterable weight.
type Target struct {
	Layer     int
	Component string
	Name      string // canonical tensor name
}

// TargetModules lists (layer, component, tensor) for each layer's output
// projections: attention first, then MLP (get_target_modules).
func TargetModules(ck *modelio.Checkpoint) []Target {
	var out []Target
	for _, l := range ck.Layers {
		var ts []Target
		for _, w := range l.Writers {
			ts = append(ts, Target{Layer: l.Index, Component: componentOf(w.Kind), Name: ck.Canonical(w.Tensor)})
		}
		sort.SliceStable(ts, func(i, j int) bool { return ts[i].Component == CompAttn && ts[j].Component != CompAttn })
		out = append(out, ts...)
	}
	return out
}

// AlphaForLayer is the strength at a layer: MaxWeight at MaxWeightPosition,
// linear to MinWeight at MinWeightDistance, 0 beyond.
func AlphaForLayer(layer int, p AbliterationParameters) float64 {
	distance := math.Abs(float64(layer) - p.MaxWeightPosition)
	if distance > p.MinWeightDistance {
		return 0.0
	}
	if p.MinWeightDistance == 0 { // only reachable at distance 0 (Python would divide by zero)
		return p.MaxWeight
	}
	return p.MaxWeight + (distance/p.MinWeightDistance)*(p.MinWeight-p.MaxWeight)
}

// ComputeRefusalDirections returns normalize(bad − good) per row
// ([n_layers+1, hidden] float32), optionally orthogonalized against the
// normalized good mean and renormalized.
func ComputeRefusalDirections(goodMean, badMean *mlx.Array, orthogonalize bool) *mlx.Array {
	return mlx.Scoped(func() []*mlx.Array {
		unit := func(x *mlx.Array) *mlx.Array {
			n := x.Square().SumAxes([]int{-1}, true).Sqrt().AddScalar(1e-12)
			return x.Div(n)
		}
		d := unit(badMean.Sub(goodMean))
		if orthogonalize {
			g := unit(goodMean)
			proj := d.Mul(g).SumAxes([]int{-1}, true)
			d = unit(d.Sub(proj.Mul(g)))
		}
		return []*mlx.Array{d}
	})[0]
}

// edit is one weight change: W − alpha·v(vᵀW).
type edit struct {
	Target
	alpha float64
	v     *mlx.Array // float32 [hidden]
}

func row(dirs *mlx.Array, i int) *mlx.Array {
	s := dirs.Shape()
	return dirs.Slice([]int{i, 0}, []int{i + 1, s[1]}).Reshape(s[1])
}

// planEdits mirrors abliterate(): directionIndex nil = per-layer directions
// (row layer+1, since row 0 is the embedding output); otherwise one global
// direction interpolated between rows floor(idx+1) and floor(idx+1)+1.
func planEdits(targets []Target, dirs *mlx.Array, nLayers int, directionIndex *float64, params map[string]AbliterationParameters) []edit {
	var global *mlx.Array
	if directionIndex != nil {
		intPart, frac := math.Modf(*directionIndex + 1)
		idx := max(0, min(nLayers-1, int(intPart)))
		global = mlx.Scoped(func() []*mlx.Array {
			d0 := row(dirs, idx)
			d1 := row(dirs, min(idx+1, nLayers))
			d := d0.MulScalar(float32(1 - frac)).Add(d1.MulScalar(float32(frac)))
			n := d.Square().Sum().Sqrt().AddScalar(1e-12)
			return []*mlx.Array{d.Div(n)}
		})[0].Persist()
	}
	var edits []edit
	for _, t := range targets {
		alpha := AlphaForLayer(t.Layer, params[t.Component])
		if alpha == 0.0 {
			continue
		}
		var v *mlx.Array
		if global != nil {
			v = mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{global.Reshape(global.Shape()...)} })[0]
		} else {
			v = mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{row(dirs, t.Layer+1)} })[0]
		}
		edits = append(edits, edit{Target: t, alpha: alpha, v: v.Persist()})
	}
	global.Free()
	return edits
}

func freeEdits(es []edit) {
	for _, e := range es {
		e.v.Free()
	}
}

// ablate computes W − alpha·outer(v, v@W) in W's dtype, like mlx-heretic
// (v is cast to the weight dtype first).
func ablate(W, v *mlx.Array, alpha float64) *mlx.Array {
	return mlx.Scoped(func() []*mlx.Array {
		vv := v.AsType(W.DType())
		h := vv.Shape()[0]
		vW := vv.Reshape(1, h).Matmul(W)
		vW = vW.Reshape(vW.Shape()[1])
		update := vv.Outer(vW).MulScalar(float32(alpha))
		return []*mlx.Array{W.Sub(update)}
	})[0]
}

// session applies edits to a loaded model and restores the originals
// (snapshot_weights / restore_weights, without copying the originals).
type session struct {
	m         model.Model
	originals map[string]*mlx.Array
	current   map[string]*mlx.Array
}

func newSession(m model.Model) *session {
	return &session{m: m, originals: map[string]*mlx.Array{}, current: map[string]*mlx.Array{}}
}

func (s *session) restore() error {
	for name, ed := range s.current {
		if err := s.m.SetWeight(name, s.originals[name]); err != nil {
			return err
		}
		ed.Free()
		delete(s.current, name)
	}
	return nil
}

func (s *session) apply(edits []edit) error {
	if err := s.restore(); err != nil {
		return err
	}
	return mlx.Catch(func() {
		for _, e := range edits {
			orig, ok := s.originals[e.Name]
			if !ok {
				w, found := s.m.Weight(e.Name)
				if !found {
					panic(&mlx.Error{Msg: fmt.Sprintf("model has no tensor %q", e.Name)})
				}
				orig = w
				s.originals[e.Name] = orig
			}
			ed := ablate(orig, e.v, e.alpha).Persist()
			ed.Eval()
			if err := s.m.SetWeight(e.Name, ed); err != nil {
				panic(&mlx.Error{Msg: err.Error()})
			}
			s.current[e.Name] = ed
		}
	})
}
