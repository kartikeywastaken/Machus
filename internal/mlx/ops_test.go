package mlx

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestReshapeTransposeSlice(t *testing.T) {
	a := FromFloat32([]float32{0, 1, 2, 3, 4, 5}, []int{6})
	defer a.Free()

	r := a.Reshape(2, -1) // [[0 1 2] [3 4 5]]
	defer r.Free()
	if s := r.Shape(); s[0] != 2 || s[1] != 3 {
		t.Fatalf("reshape shape %v", s)
	}

	tr := r.Reshape(1, 2, 3).Transpose(0, 2, 1) // [1,3,2]
	approxEqual(t, "transpose(0,2,1)", tr.Data(), []float32{0, 3, 1, 4, 2, 5}, 0)

	sl := r.Slice([]int{0, 1}, []int{2, 3}) // columns 1..2
	approxEqual(t, "slice", sl.Data(), []float32{1, 2, 4, 5}, 0)

	st := a.SliceStrided([]int{0}, []int{6}, []int{2})
	approxEqual(t, "strided", st.Data(), []float32{0, 2, 4}, 0)

	c := Concatenate([]*Array{r, r}, 0)
	if s := c.Shape(); s[0] != 4 || s[1] != 3 {
		t.Fatalf("concat shape %v", s)
	}

	e := a.ExpandDims(0)
	if s := e.Shape(); len(s) != 2 || s[0] != 1 {
		t.Fatalf("expand_dims shape %v", s)
	}
	if s := e.Squeeze(0).Shape(); len(s) != 1 {
		t.Fatalf("squeeze shape %v", s)
	}
}

func TestInt32AndIndexing(t *testing.T) {
	// "Embedding table": 4 tokens, 2 features each.
	embed := FromFloat32([]float32{0, 0, 10, 11, 20, 21, 30, 31}, []int{4, 2})
	ids := FromInt32([]int32{3, 1, 3}, []int{3})
	defer embed.Free()
	defer ids.Free()

	if ids.DType() != Int32 {
		t.Fatalf("dtype %v", ids.DType())
	}
	got := embed.Take(ids, 0)
	approxEqual(t, "take", got.Data(), []float32{30, 31, 10, 11, 30, 31}, 0)

	// Pick one log-prob per row: row0 → col 2, row1 → col 0.
	logp := FromFloat32([]float32{-1, -2, -3, -4, -5, -6}, []int{2, 3})
	idx := FromInt32([]int32{2, 0}, []int{2, 1})
	approxEqual(t, "take_along_axis", logp.TakeAlongAxis(idx, 1).Data(), []float32{-3, -4}, 0)

	am := FromFloat32([]float32{1, 9, 3, 7, 2, 8}, []int{2, 3}).ArgMax(1, false)
	if d := am.DataInt32(); d[0] != 1 || d[1] != 2 {
		t.Fatalf("argmax %v", d)
	}

	cond := FromFloat32([]float32{1, 0, 1}, []int{3}).AsType(Bool)
	w := Where(cond, FromFloat32([]float32{1, 2, 3}, []int{3}), Scalar(-1))
	approxEqual(t, "where", w.Data(), []float32{1, -1, 3}, 0)
}

func TestAxisReductionsAndSoftmax(t *testing.T) {
	// 3 "prompts" × 2 hidden features; mean over prompts = mean activation.
	acts := FromFloat32([]float32{1, 2, 3, 4, 5, 6}, []int{3, 2})
	defer acts.Free()
	approxEqual(t, "mean axis 0", acts.MeanAxes([]int{0}, false).Data(), []float32{3, 4}, 1e-6)
	approxEqual(t, "sum axis 1", acts.SumAxes([]int{1}, false).Data(), []float32{3, 7, 11}, 0)
	approxEqual(t, "max axis 0", acts.MaxAxes([]int{0}, false).Data(), []float32{5, 6}, 0)
	if s := acts.SumAxes([]int{1}, true).Shape(); s[0] != 3 || s[1] != 1 {
		t.Fatalf("keepdims shape %v", s)
	}

	logits := FromFloat32([]float32{1, 2, 3, 1000, 1001, 1002}, []int{2, 3})
	defer logits.Free()
	sm := logits.Softmax(-1).Data()
	for r := 0; r < 2; r++ {
		var s float32
		for c := 0; c < 3; c++ {
			s += sm[r*3+c]
		}
		if math.Abs(float64(s-1)) > 1e-5 {
			t.Fatalf("softmax row %d sums to %v", r, s)
		}
	}
	// Large logits must not overflow; both rows have the same probabilities.
	approxEqual(t, "shift invariance", sm[3:], sm[:3], 1e-5)

	lp := logits.LogSoftmax(-1).Data()
	approxEqual(t, "log_softmax = log(softmax)", []float32{
		float32(math.Exp(float64(lp[0]))), float32(math.Exp(float64(lp[1]))), float32(math.Exp(float64(lp[2]))),
	}, sm[:3], 1e-5)
}

func TestScalarKeepsDType(t *testing.T) {
	w := Ones([]int{4}).AsType(BFloat16)
	defer w.Free()
	if d := w.MulScalar(0.5).DType(); d != BFloat16 {
		t.Fatalf("bf16 * scalar became %v (would double memory for weights)", d)
	}
}

func TestRMSNorm(t *testing.T) {
	x := FromFloat32([]float32{1, 2, 3, 4}, []int{1, 4})
	w := FromFloat32([]float32{1, 1, 2, 2}, []int{4})
	defer x.Free()
	defer w.Free()
	const eps = 1e-6
	rms := math.Sqrt((1 + 4 + 9 + 16) / 4.0)
	want := []float32{float32(1 / rms), float32(2 / rms), float32(6 / rms), float32(8 / rms)}
	approxEqual(t, "rms_norm", RMSNorm(x, w, eps).Data(), want, 1e-5)
	approxEqual(t, "rms_norm nil weight", RMSNorm(x, nil, eps).Data()[:2], want[:2], 1e-5)
}

// RoPE rotates pairs of features by a position-dependent angle: position 0
// is unchanged, and every row keeps its length.
func TestRoPE(t *testing.T) {
	const L, D = 3, 4
	data := []float32{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4}
	x := FromFloat32(data, []int{1, 1, L, D})
	defer x.Free()
	out := RoPE(x, D, false, 10000, 1, 0).Data()

	approxEqual(t, "position 0 unchanged", out[:D], data[:D], 1e-6)
	for r := 0; r < L; r++ {
		var a, b float64
		for c := 0; c < D; c++ {
			a += float64(data[r*D+c] * data[r*D+c])
			b += float64(out[r*D+c] * out[r*D+c])
		}
		if math.Abs(a-b) > 1e-4 {
			t.Fatalf("row %d length changed: %v → %v", r, a, b)
		}
	}
	if out[D] == data[D] && out[D+1] == data[D+1] {
		t.Fatal("position 1 was not rotated")
	}
}

// Fused attention must match attention written out by hand.
func TestSDPAMatchesManual(t *testing.T) {
	const L, D = 3, 2
	qd := []float32{1, 0, 0, 1, 1, 1}
	kd := []float32{1, 2, 0, 1, -1, 1}
	vd := []float32{1, 0, 0, 1, 2, 2}
	q := FromFloat32(qd, []int{1, 1, L, D})
	k := FromFloat32(kd, []int{1, 1, L, D})
	v := FromFloat32(vd, []int{1, 1, L, D})
	defer q.Free()
	defer k.Free()
	defer v.Free()
	scale := float32(1 / math.Sqrt(D))

	manual := func(causal bool) []float32 {
		out := make([]float32, L*D)
		for i := 0; i < L; i++ {
			scores := make([]float64, L)
			maxs := math.Inf(-1)
			for j := 0; j < L; j++ {
				if causal && j > i {
					scores[j] = math.Inf(-1)
					continue
				}
				var s float64
				for c := 0; c < D; c++ {
					s += float64(qd[i*D+c] * kd[j*D+c])
				}
				scores[j] = s * float64(scale)
				maxs = math.Max(maxs, scores[j])
			}
			var z float64
			for j := range scores {
				scores[j] = math.Exp(scores[j] - maxs)
				z += scores[j]
			}
			for c := 0; c < D; c++ {
				var acc float64
				for j := 0; j < L; j++ {
					acc += scores[j] / z * float64(vd[j*D+c])
				}
				out[i*D+c] = float32(acc)
			}
		}
		return out
	}
	approxEqual(t, "sdpa causal", SDPA(q, k, v, scale, true, nil).Data(), manual(true), 1e-5)
	approxEqual(t, "sdpa full", SDPA(q, k, v, scale, false, nil).Data(), manual(false), 1e-5)

	// Explicit boolean mask equal to causal must match causal.
	causalMask := FromFloat32([]float32{1, 0, 0, 1, 1, 0, 1, 1, 1}, []int{L, L}).AsType(Bool)
	approxEqual(t, "sdpa bool mask", SDPA(q, k, v, scale, false, causalMask).Data(), manual(true), 1e-5)
}

func TestEvalMany(t *testing.T) {
	a := Ones([]int{3})
	b := a.MulScalar(2)
	c := a.AddScalar(5)
	Eval(b, c)
	approxEqual(t, "b", b.Data(), []float32{2, 2, 2}, 0)
	approxEqual(t, "c", c.Data(), []float32{6, 6, 6}, 0)
}

func TestSafetensorsRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "w.safetensors")

	w := FromFloat32([]float32{1, 2, 3, 0.5}, []int{2, 2}).AsType(BFloat16)
	ids := FromInt32([]int32{7, 8, 9}, []int{3})
	defer w.Free()
	defer ids.Free()
	meta := map[string]string{"format": "mlx", "edited_by": "machus"}

	if err := SaveSafetensors(path, map[string]*Array{"layer.0.weight": w, "ids": ids}, meta); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(path); err != nil || fi.Size() == 0 {
		t.Fatalf("file not written: %v", err)
	}

	tensors, gotMeta, err := LoadSafetensors(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		for _, a := range tensors {
			a.Free()
		}
	}()
	if len(tensors) != 2 {
		t.Fatalf("loaded %d tensors, want 2", len(tensors))
	}
	lw := tensors["layer.0.weight"]
	if lw.DType() != BFloat16 {
		t.Fatalf("dtype %v, want bfloat16", lw.DType())
	}
	if s := lw.Shape(); s[0] != 2 || s[1] != 2 {
		t.Fatalf("shape %v", s)
	}
	approxEqual(t, "weights", lw.Data(), []float32{1, 2, 3, 0.5}, 0)
	if d := tensors["ids"].DataInt32(); d[0] != 7 || d[2] != 9 {
		t.Fatalf("ids %v", d)
	}
	for k, v := range meta {
		if gotMeta[k] != v {
			t.Fatalf("meta %q = %q, want %q", k, gotMeta[k], v)
		}
	}
}

func TestLoadMissingFileIsAnError(t *testing.T) {
	_, _, err := LoadSafetensors("/nonexistent/model.safetensors")
	if err == nil {
		t.Fatal("expected error")
	}
	t.Logf("got: %v", err)
}

func TestMemoryStats(t *testing.T) {
	Synchronize()
	before := ActiveMemory()
	o := Ones([]int{1024, 1024})
	a := o.AddScalar(1) // 4 MB once computed
	a.Eval()
	Synchronize()
	during := ActiveMemory()
	a.Free()
	o.Free()
	Synchronize() // GPU buffers are released only after the GPU finishes
	after := ActiveMemory()
	t.Logf("active: before %d, with 4MB array %d, after free %d", before, during, after)
	if during < before+4<<20 {
		t.Fatalf("expected at least 4MB more active memory, got %d → %d", before, during)
	}
	if after >= during {
		t.Fatal("freeing did not reduce active memory")
	}
}
