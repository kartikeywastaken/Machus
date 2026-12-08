package mlx

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// f(x) = sum(x²)  →  gradient 2x.
func TestGradSquare(t *testing.T) {
	x := FromFloat32([]float32{1, -2, 3}, []int{3})
	defer x.Free()

	vg := ValueAndGrad(func(xs []*Array) []*Array {
		return []*Array{xs[0].Square().Sum()}
	})
	vals, grads := vg([]*Array{x})
	if got := vals[0].Item(); got != 14 {
		t.Fatalf("value %v, want 14", got)
	}
	approxEqual(t, "grad", grads[0].Data(), []float32{2, -4, 6}, 1e-6)
}

// Gradients only for the requested inputs; captured arrays act as frozen
// constants (this is how frozen model weights will work).
func TestGradArgnumsAndFrozenCapture(t *testing.T) {
	W := FromFloat32([]float32{1, 2, 3, 4}, []int{2, 2}) // frozen, captured
	a := FromFloat32([]float32{1, 1}, []int{2})
	b := FromFloat32([]float32{2, 0}, []int{2})
	defer W.Free()
	defer a.Free()
	defer b.Free()

	// L = sum(W @ (a*b))
	f := func(xs []*Array) []*Array {
		ab := xs[0].Mul(xs[1]).Reshape(2, 1)
		return []*Array{W.Matmul(ab).Sum()}
	}
	_, grads := ValueAndGrad(f, 0, 1)([]*Array{a, b})
	if len(grads) != 2 {
		t.Fatalf("got %d grads, want 2", len(grads))
	}
	// dL/d(ab) = column sums of W = [4, 6]; dL/da = [4,6]*b, dL/db = [4,6]*a
	approxEqual(t, "dL/da", grads[0].Data(), []float32{8, 0}, 1e-6)
	approxEqual(t, "dL/db", grads[1].Data(), []float32{4, 6}, 1e-6)

	// The captured weight must still be usable after the call.
	approxEqual(t, "W intact", W.Data(), []float32{1, 2, 3, 4}, 0)
}

// projectionLoss is the core of the research method in miniature:
// y' = y − α v(vᵀy) with v = q/‖q‖, loss L = Σ t·y'.
func projectionLoss(y, target *Array, alpha float32) Func {
	return func(xs []*Array) []*Array {
		v := xs[0].Normalize()
		vy := v.Mul(y).Sum()
		yp := y.Sub(v.Mul(vy).MulScalar(alpha))
		return []*Array{yp.Mul(target).Sum()}
	}
}

// MLX's gradient must equal the hand-derived formula in Arch.md §8.5:
//
//	∇v L = −α[g(vᵀy) + y(vᵀg)],  ∇q L = (I − vvᵀ)/‖q‖ · ∇v L,  with g = target.
func TestGradMatchesAnalyticFormula(t *testing.T) {
	qd := []float32{0.5, -1, 2, 0.3}
	yd := []float32{1, 2, -1, 0.5}
	gd := []float32{0.2, -0.7, 1.1, 0.4}
	const alpha = 0.8

	q, y, g := FromFloat32(qd, []int{4}), FromFloat32(yd, []int{4}), FromFloat32(gd, []int{4})
	defer q.Free()
	defer y.Free()
	defer g.Free()

	_, grads := ValueAndGrad(projectionLoss(y, g, alpha))([]*Array{q})

	// Analytic, in float64.
	var qn float64
	for _, x := range qd {
		qn += float64(x) * float64(x)
	}
	qn = math.Sqrt(qn)
	v := make([]float64, 4)
	var vy, vg float64
	for i := range v {
		v[i] = float64(qd[i]) / qn
		vy += v[i] * float64(yd[i])
		vg += v[i] * float64(gd[i])
	}
	gv := make([]float64, 4)
	var vgv float64
	for i := range gv {
		gv[i] = -alpha * (float64(gd[i])*vy + float64(yd[i])*vg)
		vgv += v[i] * gv[i]
	}
	want := make([]float32, 4)
	for i := range want {
		want[i] = float32((gv[i] - v[i]*vgv) / qn)
	}
	approxEqual(t, "∇q", grads[0].Data(), want, 1e-5)
}

// Independent check: nudge each number of q a little and see how the loss
// moves (finite differences). Must agree with the autodiff gradient.
func TestGradFiniteDifference(t *testing.T) {
	qd := []float32{0.5, -1, 2, 0.3}
	y := FromFloat32([]float32{1, 2, -1, 0.5}, []int{4})
	g := FromFloat32([]float32{0.2, -0.7, 1.1, 0.4}, []int{4})
	defer y.Free()
	defer g.Free()
	f := projectionLoss(y, g, 0.8)

	q := FromFloat32(qd, []int{4})
	_, grads := ValueAndGrad(f)([]*Array{q})
	auto := grads[0].Data()

	loss := func(qv []float32) float64 {
		out := Scoped(func() []*Array {
			return f([]*Array{FromFloat32(qv, []int{4})})
		})
		defer out[0].Free()
		return float64(out[0].Item())
	}
	const eps = 1e-2
	for i := range qd {
		plus := append([]float32(nil), qd...)
		minus := append([]float32(nil), qd...)
		plus[i] += eps
		minus[i] -= eps
		fd := (loss(plus) - loss(minus)) / (2 * eps)
		if math.Abs(fd-float64(auto[i])) > 2e-3 {
			t.Fatalf("index %d: finite difference %.5f vs autodiff %.5f", i, fd, auto[i])
		}
	}
}

// A Go panic inside the differentiated function must come back as an error,
// not crash the process (it has to cross C++ frames to get out).
func TestGradPanicInsideIsAnError(t *testing.T) {
	x := Ones([]int{2})
	defer x.Free()

	cases := map[string]Func{
		"mlx error": func(xs []*Array) []*Array {
			return []*Array{xs[0].Matmul(Ones([]int{3, 3})).Sum()} // shape mismatch
		},
		"go panic": func(xs []*Array) []*Array {
			var s []int
			_ = s[5] // index out of range
			return nil
		},
		"non-scalar loss": func(xs []*Array) []*Array {
			return []*Array{xs[0].Square()}
		},
	}
	for name, f := range cases {
		err := Catch(func() { ValueAndGrad(f)([]*Array{x}) })
		if err == nil {
			t.Fatalf("%s: expected error", name)
		}
		t.Logf("%s → %v", name, err)
	}
	if err := Catch(func() { ValueAndGrad(cases["go panic"])([]*Array{x}) }); !strings.Contains(err.Error(), "index out of range") {
		t.Fatalf("panic message lost: %v", err)
	}
}

// Arrays created inside the function are freed when it returns.
func TestGradFreesIntermediates(t *testing.T) {
	x := Ones([]int{4})
	defer x.Free()
	var leaked *Array
	ValueAndGrad(func(xs []*Array) []*Array {
		leaked = xs[0].MulScalar(3)
		return []*Array{leaked.Sum()}
	})([]*Array{x})
	if err := Catch(func() { leaked.Size() }); err == nil {
		t.Fatal("intermediate created inside the function should have been freed")
	}
}

func TestScoped(t *testing.T) {
	outer := Ones([]int{2})
	defer outer.Free()
	var tmp *Array
	res := Scoped(func() []*Array {
		tmp = outer.MulScalar(2)
		return []*Array{tmp.AddScalar(1)}
	})
	if tmp.ptr != nil {
		t.Fatal("temporary not freed")
	}
	if outer.ptr == nil {
		t.Fatal("pre-existing array was freed")
	}
	approxEqual(t, "result", res[0].Data(), []float32{3, 3}, 0)
	res[0].Free()
}

// The research method in miniature: learn ONE direction v such that removing
// it from the data loses as much as possible. The data has a hidden direction
// `hidden` plus noise; gradient descent must discover it from a random start.
func TestLearnDirectionByGradientDescent(t *testing.T) {
	const n, d = 64, 16
	rng := rand.New(rand.NewPCG(1, 2))

	hidden := make([]float32, d)
	for i := range hidden {
		hidden[i] = float32(rng.NormFloat64())
	}
	hv := FromFloat32(hidden, []int{d})
	hu := hv.Normalize()
	hiddenUnit := hu.Data()
	hv.Free()
	hu.Free()

	data := make([]float32, n*d)
	for i := 0; i < n; i++ {
		a := float32(rng.NormFloat64() * 3) // strength along the hidden direction
		for j := 0; j < d; j++ {
			data[i*d+j] = a*hiddenUnit[j] + float32(rng.NormFloat64()*0.1)
		}
	}
	Y := FromFloat32(data, []int{n, d}) // frozen "activations"
	defer Y.Free()

	// loss(q) = −mean((Y v)²): how much of the data lies along v (negated, to minimize).
	vg := ValueAndGrad(func(xs []*Array) []*Array {
		v := xs[0].Normalize().Reshape(d, 1)
		return []*Array{Y.Matmul(v).Square().Mean().Neg()}
	})

	qInit := make([]float32, d)
	for i := range qInit {
		qInit[i] = float32(rng.NormFloat64())
	}
	q := FromFloat32(qInit, []int{d})

	cosine := func(q *Array) float64 {
		out := Scoped(func() []*Array {
			return []*Array{q.Normalize().Mul(FromFloat32(hiddenUnit, []int{d})).Sum()}
		})
		defer out[0].Free()
		return math.Abs(float64(out[0].Item()))
	}
	start := cosine(q)

	var memAfterWarmup uint64
	const lr = 0.5
	for step := 0; step < 200; step++ {
		next := Scoped(func() []*Array {
			_, grads := vg([]*Array{q})
			return []*Array{q.Sub(grads[0].MulScalar(lr))}
		})[0]
		next.Eval()
		q.Free()
		q = next
		if step == 10 {
			Synchronize()
			memAfterWarmup = ActiveMemory()
		}
	}
	defer q.Free()

	end := cosine(q)
	t.Logf("|cos(learned, hidden)|: start %.3f → end %.4f", start, end)
	if end < 0.999 {
		t.Fatalf("did not find the hidden direction: |cos| = %.4f", end)
	}
	// No leak: 190 more steps must not have grown live memory.
	Synchronize()
	if grow := int64(ActiveMemory()) - int64(memAfterWarmup); grow > 64<<10 {
		t.Fatalf("active memory grew by %d bytes over the loop (leak?)", grow)
	}
}
