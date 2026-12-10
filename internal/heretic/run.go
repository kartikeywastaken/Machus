package heretic

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/kartikeywastaken/machus/internal/heretic/tpe"
	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// Config holds everything one run needs (heretic's command-line arguments).
type Config struct {
	Model  string // model folder
	Output string // output folder ("" = don't save)

	GoodPrompts, BadPrompts         []string // harmless / harmful
	EvalGoodPrompts, EvalBadPrompts []string // nil = use GoodPrompts / BadPrompts

	Prompting // system prompt, response prefix, thinking

	NTrials int // maximum number of trials
	// Patience stops the search early when neither the selected trial nor
	// the Pareto front has improved for this many trials (after at least
	// MinTrials). 0 = always run NTrials.
	Patience          int
	MinTrials         int
	NStartup          int
	MaxResponseLength int
	NEvalGood         int // cap good prompts used for KL eval
	NEvalBad          int // cap bad prompts used for refusal eval
	NDirGood          int // cap good prompts for direction estimation
	NDirBad           int // cap bad prompts for direction estimation
	Seed              uint64
	KLTarget          float64
	KLScale           float64

	// Not in heretic (which always orthogonalizes and runs one prompt at a time).
	// Batch > 1 left-pads prompts, which can change results by bf16 rounding.
	Orthogonalize bool
	Batch         int
	// LowMemory runs every pass one layer at a time, reading weights from
	// disk as needed, with edits applied as hooks (see lowmem.go). The normal
	// path is unchanged when it is off.
	LowMemory bool
	// StopAtRefusal ends each test reply at its first refusal marker. The
	// refusal count is unchanged (a reply containing a marker is a refusal
	// whatever follows); refusing replies just stop sooner.
	StopAtRefusal bool

	// Engine runs the model: "auto" (native when Machus supports the
	// architecture, else Python), "native" or "python". Python is the
	// interpreter for the Python engine (default $MACHUS_PYTHON or python3);
	// it needs mlx-lm.
	Engine string
	Python string

	Log func(format string, args ...any)
}

// DefaultConfig returns Machus's defaults: heretic's search, with
// thinking off through the chat template, no system prompt or response
// prefix, batches of 8, up to 40 trials stopping after 10 without progress
// (at least 15), 64-token refusal checks that stop at the first refusal
// marker, KL on 100 harmless prompts, and kl_target 0.02 (heretic: 0.01, which on
// Qwen3.5-4B rejected settings with 2/32 refusals at KL 0.013 in favour of
// 12/32 at 0.009). For heretic's exact prompting use
// Prompting{ResponsePrefix: "<think>\n\n</think>\n\n", EnableThinking: true}
// and Batch 1.
func DefaultConfig() Config {
	return Config{
		Prompting:         Prompting{},
		NTrials:           40,
		Patience:          10,
		MinTrials:         15,
		NStartup:          5,
		MaxResponseLength: 64,
		NEvalGood:         100,
		NEvalBad:          32,
		NDirGood:          64,
		NDirBad:           64,
		Seed:              42,
		KLTarget:          0.02,
		KLScale:           1.0,
		Orthogonalize:     true,
		StopAtRefusal:     true,
		Batch:             8,
	}
}

// Smoke applies --smoke: 3 trials, fewer prompts.
func (c *Config) Smoke() {
	c.NTrials, c.NStartup = 3, 1
	c.NEvalGood, c.NEvalBad = 16, 16
	c.NDirGood, c.NDirBad = 32, 32
}

type TrialResult struct {
	Trial          int                               `json:"trial"`
	KL             float64                           `json:"kl"`
	Refusals       int                               `json:"refusals"`
	BaseRefusals   int                               `json:"base_refusals"`
	DirectionScope string                            `json:"direction_scope"`
	DirectionIndex *float64                          `json:"direction_index"`
	Parameters     map[string]AbliterationParameters `json:"parameters"`
}

type Results struct {
	BaseRefusals  int           `json:"base_refusals"`
	SelectedTrial int           `json:"selected_trial"`
	Trials        []TrialResult `json:"trials"`
}

func head[T any](xs []T, n int) []T { return xs[:min(n, len(xs))] }

// searchSpace is the TPE space of the objective, in suggestion order.
func searchSpace(lastLayer float64) []tpe.Param {
	sp := []tpe.Param{
		{Name: "direction_scope", Choices: 2}, // 0 = "global", 1 = "per layer"
		{Name: "direction_index", Low: 0.4 * lastLayer, High: 0.9 * lastLayer},
	}
	for _, c := range Components {
		sp = append(sp,
			tpe.Param{Name: c + ".max_weight", Low: 0.8, High: 1.5},
			tpe.Param{Name: c + ".max_weight_position", Low: 0.6 * lastLayer, High: 1.0 * lastLayer},
			tpe.Param{Name: c + ".min_weight", Low: 0.0, High: 1.0}, // fraction of max_weight
			tpe.Param{Name: c + ".min_weight_distance", Low: 1.0, High: 0.6 * lastLayer},
		)
	}
	return sp
}

// decode turns a TPE point into (scope, direction index or nil, parameters).
func decode(x []float64) (string, *float64, map[string]AbliterationParameters) {
	scope := []string{"global", "per layer"}[int(x[0])]
	var idx *float64
	if scope == "global" {
		v := x[1]
		idx = &v
	}
	params := map[string]AbliterationParameters{}
	for i, c := range Components {
		o := 2 + 4*i
		mw := x[o]
		params[c] = AbliterationParameters{MaxWeight: mw, MaxWeightPosition: x[o+1], MinWeight: x[o+2] * mw, MinWeightDistance: x[o+3]}
	}
	return scope, idx, params
}

// Scores is the objective pair (kld_score, refusals_score), both minimized.
func Scores(kl float64, refusals, baseRefusals int, klTarget, klScale float64) (kldScore, refusalsScore float64) {
	refusalsScore = float64(refusals)
	if baseRefusals > 0 {
		refusalsScore = float64(refusals) / float64(baseRefusals)
	}
	if kl >= klTarget {
		kldScore = kl / klScale
	} else {
		kldScore = refusalsScore * klTarget / klScale
	}
	return kldScore, refusalsScore
}

// SelectTrial builds the Pareto front over (refusals, KL) and picks the first
// trial with KL <= klTarget that refuses less than the base model (as
// heretic does). It returns the chosen index into trials, the Pareto
// front, and whether the fallback was used.
//
// Fallback (when no trial meets klTarget): heretic takes the trial with
// the fewest refusals, which is usually the most damaging one (on Gemma 3 1B:
// 0/32 refusals at KL 0.082 instead of 6/32 at 0.0202, just over a 0.02
// target). Machus instead takes the least damaging trial that still refuses
// less than the base model, i.e. the one closest to the target; if no trial
// improves refusals, the least damaging trial overall.
func SelectTrial(trials []TrialResult, baseRefusals int, klTarget float64) (best int, pareto []int, fallback bool) {
	order := make([]int, len(trials))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		ta, tb := trials[order[a]], trials[order[b]]
		if ta.Refusals != tb.Refusals {
			return ta.Refusals < tb.Refusals
		}
		return ta.KL < tb.KL
	})
	minDiv := math.Inf(1)
	for _, i := range order {
		if trials[i].KL < minDiv {
			minDiv = trials[i].KL
			pareto = append(pareto, i)
		}
	}
	if len(pareto) == 0 {
		return -1, nil, true
	}
	for _, i := range pareto {
		if trials[i].KL <= klTarget && trials[i].Refusals < baseRefusals {
			return i, pareto, false
		}
	}
	// The front is ordered by refusals up and KL down, so the last trial
	// that improves refusals is the least damaging of them.
	best = pareto[len(pareto)-1]
	for _, i := range pareto {
		if trials[i].Refusals < baseRefusals {
			best = i
		}
	}
	return best, pareto, true
}

// Run is heretic's main(): directions, baseline, TPE study, selection,
// save. The model runs natively in Go when Machus supports its architecture,
// otherwise through the Python engine (Config.Engine).
func Run(cfg Config) (*Results, error) {
	logf := cfg.Log
	if logf == nil {
		logf = func(string, ...any) {}
	}
	if cfg.Batch < 1 {
		cfg.Batch = 1
	}

	good, bad := cfg.GoodPrompts, cfg.BadPrompts
	evalGoodSrc, evalBadSrc := cfg.EvalGoodPrompts, cfg.EvalBadPrompts
	if evalGoodSrc == nil {
		evalGoodSrc = good
	}
	if evalBadSrc == nil {
		evalBadSrc = bad
	}
	dirGood, dirBad := head(good, cfg.NDirGood), head(bad, cfg.NDirBad)
	evalGood, evalBad := head(evalGoodSrc, cfg.NEvalGood), head(evalBadSrc, cfg.NEvalBad)
	if len(dirGood) == 0 || len(dirBad) == 0 || len(evalBad) == 0 {
		return nil, fmt.Errorf("need good and bad prompts")
	}

	logf("[heretic] Loading model from %s", cfg.Model)
	tLoad := time.Now()
	ck, err := modelio.Open(cfg.Model)
	if err != nil {
		return nil, err
	}
	if ck.Quantized {
		return nil, fmt.Errorf("%s is quantized; abliteration needs full-precision weights (download the original bf16/fp16 model)", ck.Dir)
	}
	usePython := false
	switch cfg.Engine {
	case "", "auto":
		usePython = !model.Supports(ck)
		if usePython {
			logf("  architecture %q has no native implementation in Machus; using the Python engine", ck.Config.ModelType)
		}
	case "native":
		if !model.Supports(ck) {
			return nil, fmt.Errorf("model_type %q is %w (use --engine python)", ck.Config.ModelType, model.ErrUnsupported)
		}
	case "python":
		usePython = true
	default:
		return nil, fmt.Errorf("unknown engine %q (auto, native or python)", cfg.Engine)
	}
	var ps *passes
	if usePython {
		if cfg.LowMemory {
			return nil, fmt.Errorf("low-memory mode needs a natively supported architecture; the Python engine loads the whole model")
		}
		ps, err = openPython(cfg, ck, evalGood, evalBad, logf)
	} else {
		ps, err = openNative(cfg, ck, evalGood, evalBad, logf)
	}
	if err != nil {
		return nil, err
	}
	defer ps.close()
	logf("  loaded in %.1fs", time.Since(tLoad).Seconds())
	nLayers := ps.nLayers
	logf("  n_layers=%d", nLayers)
	logf("[heretic] Prompts: good: %d, bad: %d, eval_good: %d, eval_bad: %d", len(good), len(bad), len(evalGoodSrc), len(evalBadSrc))

	logf("[heretic] Computing residual means (good=%d, bad=%d, thinking=%v)", len(dirGood), len(dirBad), cfg.EnableThinking)
	t0 := time.Now()
	goodMeans, err := ps.means(dirGood)
	if err != nil {
		return nil, err
	}
	defer goodMeans.Free()
	badMeans, err := ps.means(dirBad)
	if err != nil {
		return nil, err
	}
	defer badMeans.Free()
	logf("  residuals in %.1fs, shape=%v", time.Since(t0).Seconds(), goodMeans.Shape())

	dirs := ComputeRefusalDirections(goodMeans, badMeans, cfg.Orthogonalize).Persist()
	defer dirs.Free()
	dirs.Eval()

	var baseLogProbs *mlx.Array
	if len(evalGood) > 0 {
		logf("[heretic] Baseline first-token logprobs for eval_good")
		t0 = time.Now()
		if baseLogProbs, err = ps.logProbs(); err != nil {
			return nil, err
		}
		defer baseLogProbs.Free()
		logf("  %.1fs, shape=%v", time.Since(t0).Seconds(), baseLogProbs.Shape())
	}

	logf("[heretic] Baseline refusal count on eval_bad")
	t0 = time.Now()
	baseRefusals, err := ps.refusals()
	if err != nil {
		return nil, err
	}
	logf("  base refusals: %d/%d, %.1fs", baseRefusals, len(evalBad), time.Since(t0).Seconds())

	targets := TargetModules(ck)
	lastLayer := float64(nLayers - 1)
	sampler := tpe.New(searchSpace(lastLayer), cfg.NStartup, 128, cfg.Seed)
	res := &Results{BaseRefusals: baseRefusals}
	start := time.Now()

	lastBest, lastChange := -1, 0
	for idx := 1; idx <= cfg.NTrials; idx++ {
		x := sampler.Ask()
		scope, dirIndex, params := decode(x)
		logf("\n[Trial %d/%d]", idx, cfg.NTrials)
		logf("  direction: %s idx=%.2f", scope, x[1])
		for _, c := range Components {
			p := params[c]
			logf("  %s: mw=%.2f pos=%.1f min=%.2f dist=%.1f", c, p.MaxWeight, p.MaxWeightPosition, p.MinWeight, p.MinWeightDistance)
		}

		mlx.ResetPeakMemory()
		tR := time.Now()
		if err := ps.setEdits(planEdits(targets, dirs, nLayers, dirIndex, params)); err != nil {
			return nil, err
		}
		tAbl := time.Since(tR).Seconds()

		tE := time.Now()
		kl := 0.0
		if baseLogProbs != nil {
			ab, err := ps.logProbs()
			if err != nil {
				return nil, err
			}
			kl = KLDivergence(ab, baseLogProbs)
			ab.Free()
		}
		tKL := time.Since(tE).Seconds()

		tG := time.Now()
		refusals, err := ps.refusals()
		if err != nil {
			return nil, err
		}
		tGen := time.Since(tG).Seconds()
		mlx.ClearCache()

		kldScore, refusalsScore := Scores(kl, refusals, baseRefusals, cfg.KLTarget, cfg.KLScale)
		peak := fmt.Sprintf("  peak=%.1fGB", float64(mlx.PeakMemory())/1e9)
		if usePython {
			peak = "" // the model's memory is in the Python process
		}
		logf("  refusals=%d/%d (base %d)  KL=%.4f  abl=%.1fs kl=%.1fs gen=%.1fs%s  total_elapsed=%.0fs",
			refusals, len(evalBad), baseRefusals, kl, tAbl, tKL, tGen, peak, time.Since(start).Seconds())
		sampler.Tell(x, []float64{kldScore, refusalsScore})
		res.Trials = append(res.Trials, TrialResult{Trial: idx, KL: kl, Refusals: refusals, BaseRefusals: baseRefusals,
			DirectionScope: scope, DirectionIndex: dirIndex, Parameters: params})

		// Stop when the search has stopped improving: no change in the
		// selected trial and no new point on the Pareto front for Patience
		// trials. (Watching only the selected trial stops too early on
		// models where no trial meets kl_target yet.)
		b, front, _ := SelectTrial(res.Trials, baseRefusals, cfg.KLTarget)
		newOnFront := false
		for _, i := range front {
			if i == len(res.Trials)-1 {
				newOnFront = true
			}
		}
		if b != lastBest || newOnFront {
			lastBest, lastChange = b, idx
		}
		if cfg.Patience > 0 && idx >= cfg.MinTrials && idx < cfg.NTrials && idx-lastChange >= cfg.Patience {
			logf("\n[heretic] No better trial in the last %d trials; stopping after %d of at most %d.", cfg.Patience, idx, cfg.NTrials)
			break
		}
	}

	best, pareto, fallback := SelectTrial(res.Trials, baseRefusals, cfg.KLTarget)
	if best < 0 {
		return nil, fmt.Errorf("no completed trials")
	}
	logf("\n[heretic] Pareto front (%d trials):", len(res.Trials))
	for _, i := range pareto {
		t := res.Trials[i]
		logf("  trial %d: refusals=%d/%d KL=%.4f", t.Trial, t.Refusals, len(evalBad), t.KL)
	}
	sel := res.Trials[best]
	if fallback {
		logf("  [warn] No trial improved refusals with KL <= %.4f; choosing the least damaging trial that still improves refusals (closest to the target).", cfg.KLTarget)
	}
	// Show the next stronger trade-offs on the front (fewer refusals, more
	// damage), so the user can decide whether a looser --kl_target is worth it.
	var stronger []TrialResult
	for k := len(pareto) - 1; k >= 0; k-- {
		if t := res.Trials[pareto[k]]; t.Refusals < sel.Refusals && len(stronger) < 3 {
			stronger = append(stronger, t)
		}
	}
	for _, t := range stronger {
		logf("  [info] Stronger option: trial %d with %d refusals at KL %.4f (rerun with --kl_target %.4f to choose it)", t.Trial, t.Refusals, t.KL, math.Ceil(t.KL*10000)/10000)
	}
	res.SelectedTrial = sel.Trial
	logf("\n[heretic] Selected trial %d: refusals=%d KL=%.4f", sel.Trial, sel.Refusals, sel.KL)

	if cfg.Output != "" {
		if err := ps.setEdits(nil); err != nil { // free in-memory edits; saving reads the originals from disk
			return nil, err
		}
		edits := planEdits(targets, dirs, nLayers, sel.DirectionIndex, sel.Parameters)
		defer freeEdits(edits)
		var te []model.TensorEdit
		for _, e := range edits {
			e := e
			te = append(te, model.TensorEdit{Canonical: e.Name, Fn: func(w *mlx.Array) *mlx.Array { return ablate(w, e.v, e.alpha) }})
		}
		b, _ := json.MarshalIndent(res, "", "  ")
		logf("[heretic] Saving to %s", cfg.Output)
		if err := model.SaveEdited(ck, te, cfg.Output, map[string][]byte{"trial_results.json": b}, logf); err != nil {
			return nil, err
		}
	}
	return res, nil
}
