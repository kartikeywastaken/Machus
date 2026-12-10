// Package tpe is a Go port of Optuna's TPESampler (Tree-structured Parzen
// Estimator) as used by mlx-heretic: multivariate, single- or
// multi-objective (all objectives minimized), random sampling for the first
// NStartup trials, then the best of NEICandidates draws from the "good"
// model l(x) by the ratio l(x)/g(x).
//
// Ported from Optuna 5.1 (MIT licence; see NOTICE at the repository root):
// samplers/_tpe/sampler.py, parzen_estimator.py, probability_distributions.py,
// _truncnorm.py, _hypervolume/hssp.py and study/_multi_objective.py.
// The algorithm and its defaults (prior weight 1, magic clip on, endpoints
// off, default gamma and weights) follow Optuna; random numbers come from Go,
// so the exact sequence of suggestions differs from Optuna's for a given seed.
package tpe

import (
	"math"
	"math/rand/v2"
	"sort"
)

const eps = 1e-12

// Param is one search dimension: a float in [Low, High], or, if Choices > 0,
// a categorical choice 0..Choices-1.
type Param struct {
	Name      string
	Low, High float64
	Choices   int
}

func (p Param) categorical() bool { return p.Choices > 0 }

// Sampler suggests points and learns from their results.
type Sampler struct {
	Space         []Param
	NStartup      int // random trials before TPE starts (Optuna default 10)
	NEICandidates int // candidates drawn per suggestion (Optuna default 24)
	PriorWeight   float64
	rng           *rand.Rand
	trials        []trial
}

type trial struct {
	x      []float64 // internal representation: floats, or choice index
	values []float64 // objective values, all minimized
}

// New creates a sampler.
func New(space []Param, nStartup, nEICandidates int, seed uint64) *Sampler {
	return &Sampler{Space: space, NStartup: nStartup, NEICandidates: nEICandidates, PriorWeight: 1.0,
		rng: rand.New(rand.NewPCG(seed, seed^0x5851f42d4c957f2d))}
}

// Ask returns the next point to evaluate (one value per Space entry;
// categorical values are choice indices).
func (s *Sampler) Ask() []float64 {
	if len(s.trials) < s.NStartup {
		x := make([]float64, len(s.Space))
		for i, p := range s.Space {
			if p.categorical() {
				x[i] = float64(s.rng.IntN(p.Choices))
			} else {
				x[i] = p.Low + s.rng.Float64()*(p.High-p.Low)
			}
		}
		return x
	}
	return s.sample()
}

// Tell records the objective values of a point returned by Ask.
func (s *Sampler) Tell(x, values []float64) {
	s.trials = append(s.trials, trial{x: append([]float64(nil), x...), values: append([]float64(nil), values...)})
}

func (s *Sampler) multiObjective() bool { return len(s.trials) > 0 && len(s.trials[0].values) > 1 }

func (s *Sampler) sample() []float64 {
	n := len(s.trials)
	var nBelow int
	if s.multiObjective() {
		nBelow = int(math.Ceil(0.1 * float64(n)))
	} else {
		nBelow = min(int(math.Ceil(0.1*float64(n))), 25)
	}
	below, above := s.split(nBelow)

	obs := func(idx []int) [][]float64 {
		o := make([][]float64, len(idx))
		for i, t := range idx {
			o[i] = s.trials[t].x
		}
		return o
	}
	var wBelow []float64
	if s.multiObjective() {
		wBelow = ones(len(below))
	} else {
		wBelow = defaultWeights(len(below))
	}
	l := s.parzen(obs(below), wBelow)
	g := s.parzen(obs(above), defaultWeights(len(above)))

	cands := l.sample(s.rng, s.NEICandidates)
	best, bestVal := 0, math.Inf(-1)
	for i, c := range cands {
		v := l.logPdf(c) - g.logPdf(c)
		if v > bestVal || i == 0 {
			best, bestVal = i, v
		}
	}
	return cands[best]
}

// split divides trials (by index, in trial order) into "below" (good) and
// "above".
func (s *Sampler) split(nBelow int) (below, above []int) {
	n := len(s.trials)
	nBelow = min(nBelow, n)
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	if !s.multiObjective() {
		sort.SliceStable(idx, func(a, b int) bool { return s.trials[idx[a]].values[0] < s.trials[idx[b]].values[0] })
		below, above = append([]int(nil), idx[:nBelow]...), append([]int(nil), idx[nBelow:]...)
		sort.Ints(below)
		sort.Ints(above)
		return below, above
	}
	if nBelow == 0 {
		return nil, idx
	}
	if nBelow == n {
		return idx, nil
	}
	lvals := make([][]float64, n)
	for i, t := range s.trials {
		lvals[i] = t.values
	}
	ranks := nondominationRank(lvals, nBelow)
	maxRank := 0
	for _, r := range ranks {
		maxRank = max(maxRank, r)
	}
	counts := make([]int, maxRank+1)
	for _, r := range ranks {
		counts[r]++
	}
	last, cum := -1, 0
	for r, c := range counts {
		cum += c
		if c > 0 && cum <= nBelow {
			last = r
		}
	}
	inBelow := map[int]bool{}
	for i, r := range ranks {
		if r <= last {
			inBelow[i] = true
		}
	}
	if len(inBelow) < nBelow {
		var tieIdx []int
		var tieVals [][]float64
		for i, r := range ranks {
			if r == last+1 {
				tieIdx = append(tieIdx, i)
				tieVals = append(tieVals, lvals[i])
			}
		}
		for _, i := range solveHSSP(tieVals, tieIdx, nBelow-len(inBelow), referencePoint(tieVals)) {
			inBelow[i] = true
		}
	}
	for i := 0; i < n; i++ {
		if inBelow[i] {
			below = append(below, i)
		} else {
			above = append(above, i)
		}
	}
	return below, above
}

func ones(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 1
	}
	return w
}

// defaultWeights is Optuna's default_weights: flat below 25 observations,
// otherwise a ramp favouring recent trials plus 25 flat.
func defaultWeights(n int) []float64 {
	if n < 25 {
		return ones(n)
	}
	w := make([]float64, 0, n)
	m := n - 25
	for i := 0; i < m; i++ {
		lo := 1.0 / float64(n)
		if m == 1 {
			w = append(w, lo)
		} else {
			w = append(w, lo+(1-lo)*float64(i)/float64(m-1))
		}
	}
	return append(w, ones(25)...)
}

func referencePoint(lvals [][]float64) []float64 {
	d := len(lvals[0])
	ref := make([]float64, d)
	for j := 0; j < d; j++ {
		w := math.Inf(-1)
		for _, v := range lvals {
			w = math.Max(w, v[j])
		}
		ref[j] = math.Max(1.1*w, 0.9*w)
		if ref[j] == 0 {
			ref[j] = eps
		}
	}
	return ref
}

// ---- non-domination rank (study/_multi_objective.py) ----

func lexLess(a, b []float64) bool {
	for i := range a {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return false
}

func rowsEqual(a, b []float64) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// uniqueRows returns the lexicographically sorted unique rows, for each
// original row its unique index, and for each unique row the index of its
// first occurrence (np.unique(axis=0, return_index, return_inverse)).
func uniqueRows(rows [][]float64) (uniq [][]float64, inv []int, first []int) {
	order := make([]int, len(rows))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return lexLess(rows[order[a]], rows[order[b]]) })
	inv = make([]int, len(rows))
	for k, i := range order {
		if k == 0 || !rowsEqual(rows[i], rows[order[k-1]]) {
			uniq = append(uniq, rows[i])
			first = append(first, i)
		}
		inv[i] = len(uniq) - 1
	}
	return uniq, inv, first
}

// paretoFront marks non-dominated rows among unique, lexsorted rows.
func paretoFront(rows [][]float64) []bool {
	on := make([]bool, len(rows))
	if len(rows) == 0 {
		return on
	}
	if len(rows[0]) == 2 {
		cummin := math.Inf(1)
		for i, r := range rows {
			if i == 0 || r[1] < cummin {
				on[i] = true
			}
			cummin = math.Min(cummin, r[1])
		}
		return on
	}
	remaining := make([]int, len(rows))
	for i := range remaining {
		remaining[i] = i
	}
	for len(remaining) > 0 {
		top := remaining[0]
		on[top] = true
		var next []int
		for _, i := range remaining {
			for j := 1; j < len(rows[i]); j++ {
				if rows[i][j] < rows[top][j] {
					next = append(next, i)
					break
				}
			}
		}
		remaining = next
	}
	return on
}

func nondominationRank(lvals [][]float64, nBelow int) []int {
	uniq, inv, _ := uniqueRows(lvals)
	nU := len(uniq)
	nBelow = min(nBelow, nU)
	ranks := make([]int, nU)
	indices := make([]int, nU)
	for i := range indices {
		indices[i] = i
	}
	rows := uniq
	rank := 0
	for nU-len(indices) < nBelow {
		on := paretoFront(rows)
		var keepIdx []int
		var keepRows [][]float64
		for k, i := range indices {
			if on[k] {
				ranks[i] = rank
			} else {
				keepIdx = append(keepIdx, i)
				keepRows = append(keepRows, rows[k])
			}
		}
		indices, rows = keepIdx, keepRows
		rank++
	}
	for _, i := range indices {
		ranks[i] = rank
	}
	out := make([]int, len(lvals))
	for i := range out {
		out[i] = ranks[inv[i]]
	}
	return out
}

// ---- hypervolume subset selection (_hypervolume/hssp.py) ----

func solveHSSP(lvals [][]float64, indices []int, subset int, ref []float64) []int {
	if subset == len(indices) {
		return indices
	}
	uniq, _, first := uniqueRows(lvals)
	if len(uniq) < subset {
		chosen := make([]bool, len(indices))
		for _, f := range first {
			chosen[f] = true
		}
		need := subset - len(uniq)
		for i := range chosen {
			if !chosen[i] && need > 0 {
				chosen[i] = true
				need--
			}
		}
		var out []int
		for i, c := range chosen {
			if c {
				out = append(out, indices[i])
			}
		}
		return out
	}
	sel := solveHSSPUnique(uniq, first, subset, ref)
	out := make([]int, len(sel))
	for i, s := range sel {
		out[i] = indices[s]
	}
	return out
}

func solveHSSPUnique(lvals [][]float64, indices []int, subset int, ref []float64) []int {
	for _, r := range ref {
		if math.IsInf(r, 0) || math.IsNaN(r) {
			return indices[:subset]
		}
	}
	if len(indices) == subset {
		return indices
	}
	if len(ref) != 2 {
		// Optuna uses a lazy greedy hypervolume search for 3+ objectives;
		// mlx-heretic has two objectives, so this simple fallback is unused.
		return indices[:subset]
	}
	n := len(lvals)
	sorted := make([]int, n)
	vals := make([][]float64, n)
	diags := make([][]float64, n)
	for i := range sorted {
		sorted[i] = i
		vals[i] = lvals[i]
		diags[i] = []float64{ref[0], ref[1]}
	}
	selected := make([]int, subset)
	for i := 0; i < subset; i++ {
		maxIdx, maxC := 0, math.Inf(-1)
		for k := range vals {
			c := (diags[k][0] - vals[k][0]) * (diags[k][1] - vals[k][1])
			if c > maxC {
				maxIdx, maxC = k, c
			}
		}
		selected[i] = indices[sorted[maxIdx]]
		lv := vals[maxIdx]
		sorted = append(sorted[:maxIdx:maxIdx], sorted[maxIdx+1:]...)
		vals = append(vals[:maxIdx:maxIdx], vals[maxIdx+1:]...)
		diags = append(diags[:maxIdx:maxIdx], diags[maxIdx+1:]...)
		for k := 0; k < maxIdx; k++ {
			diags[k][0] = math.Min(lv[0], diags[k][0])
		}
		for k := maxIdx; k < len(diags); k++ {
			diags[k][1] = math.Min(lv[1], diags[k][1])
		}
	}
	return selected
}

// ---- Parzen estimator (parzen_estimator.py, probability_distributions.py) ----

type mixture struct {
	weights []float64 // per kernel (observations, then the prior)
	space   []Param
	mu      [][]float64   // [param][kernel] for floats
	sigma   [][]float64   // [param][kernel]
	catW    [][][]float64 // [param][kernel][choice] for categoricals
}

func (s *Sampler) parzen(obs [][]float64, w []float64) *mixture {
	n := len(obs)
	m := &mixture{space: s.Space, mu: make([][]float64, len(s.Space)), sigma: make([][]float64, len(s.Space)), catW: make([][][]float64, len(s.Space))}
	if n == 0 {
		m.weights = []float64{1}
	} else {
		m.weights = append(append([]float64(nil), w...), s.PriorWeight)
	}
	var total float64
	for _, x := range m.weights {
		total += x
	}
	for i := range m.weights {
		m.weights[i] /= total
	}
	for d, p := range s.Space {
		col := make([]float64, n)
		for i, o := range obs {
			col[i] = o[d]
		}
		if p.categorical() {
			if n == 0 {
				row := make([]float64, p.Choices)
				for c := range row {
					row[c] = 1.0 / float64(p.Choices)
				}
				m.catW[d] = [][]float64{row}
				continue
			}
			kernels := n + 1
			rows := make([][]float64, kernels)
			for k := range rows {
				rows[k] = make([]float64, p.Choices)
				for c := range rows[k] {
					rows[k][c] = s.PriorWeight / float64(kernels)
				}
				if k < n {
					rows[k][int(col[k])] += 1
				}
				var sum float64
				for _, v := range rows[k] {
					sum += v
				}
				if sum != 0 {
					for c := range rows[k] {
						rows[k][c] /= sum
					}
				}
			}
			m.catW[d] = rows
			continue
		}
		low, high := p.Low, p.High
		sig := computeSigmas(col, low, high)
		m.mu[d] = append(col, 0.5*(low+high))
		m.sigma[d] = append(sig, high-low)
	}
	return m
}

// computeSigmas: distance to the farther neighbour (endpoints included),
// endpoints not considered for the extreme observations, clipped to
// [(high-low)/min(100, 1+kernels), high-low] (magic clip).
func computeSigmas(mus []float64, low, high float64) []float64 {
	n := len(mus)
	if n == 0 {
		return nil
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return mus[order[a]] < mus[order[b]] })
	ends := make([]float64, n+2)
	ends[0], ends[n+1] = low, high
	for k, i := range order {
		ends[k+1] = mus[i]
	}
	sorted := make([]float64, n)
	for k := 0; k < n; k++ {
		sorted[k] = math.Max(ends[k+1]-ends[k], ends[k+2]-ends[k+1])
	}
	if len(ends) >= 4 {
		sorted[0] = ends[2] - ends[1]
		sorted[n-1] = ends[n] - ends[n-1]
	}
	maxSigma := high - low
	minSigma := (high - low) / math.Min(100.0, 1.0+float64(n+1))
	out := make([]float64, n)
	for k, i := range order {
		out[i] = math.Min(math.Max(sorted[k], minSigma), maxSigma)
	}
	return out
}

func (m *mixture) sample(rng *rand.Rand, size int) [][]float64 {
	out := make([][]float64, size)
	for s := range out {
		u := rng.Float64()
		k, cum := len(m.weights)-1, 0.0
		for i, w := range m.weights {
			cum += w
			if u < cum {
				k = i
				break
			}
		}
		x := make([]float64, len(m.space))
		for d, p := range m.space {
			if p.categorical() {
				row := m.catW[d][min(k, len(m.catW[d])-1)]
				q, c, acc := rng.Float64(), 0, 0.0
				for j, w := range row {
					acc += w
					if j == len(row)-1 {
						acc = 1
					}
					if acc < q {
						c = j + 1
					}
				}
				x[d] = float64(min(c, p.Choices-1))
				continue
			}
			mu, sg := m.mu[d][k], m.sigma[d][k]
			a, b := (p.Low-mu)/sg, (p.High-mu)/sg
			x[d] = ppf(rng.Float64(), a, b)*sg + mu
		}
		out[s] = x
	}
	return out
}

func (m *mixture) logPdf(x []float64) float64 {
	K := len(m.weights)
	terms := make([]float64, K)
	for k := 0; k < K; k++ {
		t := math.Log(m.weights[k])
		for d, p := range m.space {
			if p.categorical() {
				t += math.Log(m.catW[d][min(k, len(m.catW[d])-1)][int(x[d])])
				continue
			}
			mu, sg := m.mu[d][k], m.sigma[d][k]
			t += truncLogPdf(x[d], (p.Low-mu)/sg, (p.High-mu)/sg, mu, sg)
		}
		terms[k] = t
	}
	mx := math.Inf(-1)
	for _, t := range terms {
		mx = math.Max(mx, t)
	}
	if math.IsInf(mx, -1) {
		mx = 0
	}
	var sum float64
	for _, t := range terms {
		sum += math.Exp(t - mx)
	}
	return math.Log(sum) + mx
}
