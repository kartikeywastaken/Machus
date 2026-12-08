package mlx

import (
	"errors"
	"runtime"
	"testing"
)

func approxEqual(t *testing.T, what string, got, want []float32, tol float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d, want %d (got %v)", what, len(got), len(want), got)
	}
	for i := range want {
		if abs32(got[i]-want[i]) > tol {
			t.Fatalf("%s: index %d got %v want %v\n got:  %v\n want: %v", what, i, got[i], want[i], got, want)
		}
	}
}

func TestZeros(t *testing.T) {
	UseGPU()
	a := Zeros([]int{3, 4})
	defer a.Free()

	if a.NDim() != 2 {
		t.Fatalf("expected ndim=2, got %d", a.NDim())
	}
	if s := a.Shape(); s[0] != 3 || s[1] != 4 {
		t.Fatalf("expected shape [3 4], got %v", s)
	}
	if a.Size() != 12 {
		t.Fatalf("expected size=12, got %d", a.Size())
	}
	// Zeros may be stored as one broadcast value; Data must still give 12 values.
	approxEqual(t, "zeros data", a.Data(), make([]float32, 12), 0)
}

func TestFromData(t *testing.T) {
	UseGPU()
	data := []float32{1, 2, 3, 4, 5, 6}
	a := FromFloat32(data, []int{2, 3})
	defer a.Free()
	approxEqual(t, "roundtrip", a.Data(), data, 0)
}

func TestFromDataWrongLength(t *testing.T) {
	err := Catch(func() { FromFloat32([]float32{1, 2}, []int{3, 3}) })
	if err == nil {
		t.Fatal("expected error for 2 values into shape [3 3]")
	}
}

func TestMatmul(t *testing.T) {
	UseGPU()
	id := FromFloat32([]float32{1, 0, 0, 1}, []int{2, 2})
	m := FromFloat32([]float32{2, 3, 4, 5}, []int{2, 2})
	defer id.Free()
	defer m.Free()

	r := id.Matmul(m)
	defer r.Free()
	approxEqual(t, "matmul", r.Data(), []float32{2, 3, 4, 5}, 0)
}

// Old bridge: a C++ exception here aborted the whole process (SIGABRT).
func TestMatmulShapeMismatchIsAnError(t *testing.T) {
	a, b := Zeros([]int{2, 3}), Zeros([]int{2, 3})
	defer a.Free()
	defer b.Free()

	err := Catch(func() { a.Matmul(b) })
	var me *Error
	if !errors.As(err, &me) {
		t.Fatalf("expected *mlx.Error, got %v", err)
	}
	t.Logf("caught: %v", err)
}

// Old bridge: Shape() on a scalar panicked with index out of range.
func TestScalar(t *testing.T) {
	v := FromFloat32([]float32{1, 2, 3}, []int{3})
	defer v.Free()
	s := v.Sum()
	defer s.Free()

	if got := s.Shape(); len(got) != 0 {
		t.Fatalf("scalar shape = %v, want []", got)
	}
	if got := s.Item(); got != 6 {
		t.Fatalf("sum = %v, want 6", got)
	}
}

// Old bridge: returned the raw buffer, i.e. the un-transposed order.
func TestTransposeData(t *testing.T) {
	a := FromFloat32([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3})
	defer a.Free()
	at := a.T()
	defer at.Free()

	if s := at.Shape(); s[0] != 3 || s[1] != 2 {
		t.Fatalf("transpose shape %v, want [3 2]", s)
	}
	approxEqual(t, "transpose", at.Data(), []float32{1, 4, 2, 5, 3, 6}, 0)
}

// Old bridge: read bf16 bytes as if they were float32 → garbage.
func TestBFloat16Data(t *testing.T) {
	a := FromFloat32([]float32{1, 2, 3, 0.5}, []int{4})
	defer a.Free()
	b := a.AsType(BFloat16)
	defer b.Free()

	if b.DType() != BFloat16 {
		t.Fatalf("dtype %v, want bfloat16", b.DType())
	}
	approxEqual(t, "bf16", b.Data(), []float32{1, 2, 3, 0.5}, 0)
}

func TestNormalize(t *testing.T) {
	UseGPU()
	v := FromFloat32([]float32{3, 4}, []int{2})
	defer v.Free()
	n := v.Normalize()
	defer n.Free()
	approxEqual(t, "normalize", n.Data(), []float32{0.6, 0.8}, 1e-5)
}

// Checks the numbers, not just the shapes: U @ diag(S) @ Vt must rebuild A.
func TestSVDReconstructs(t *testing.T) {
	UseGPU()
	data := []float32{1, 2, 3, 4, 5, 6}
	a := FromFloat32(data, []int{3, 2})
	defer a.Free()

	U, S, Vt := SVD(a)
	defer U.Free()
	defer S.Free()
	defer Vt.Free()

	u, s, vt := U.Data(), S.Data(), Vt.Data()
	us, vs := U.Shape(), Vt.Shape() // U is [3,3], Vt is [2,2], S is [2]
	k := len(s)
	rec := make([]float32, 6)
	for i := 0; i < 3; i++ {
		for j := 0; j < 2; j++ {
			var sum float32
			for r := 0; r < k; r++ {
				sum += u[i*us[1]+r] * s[r] * vt[r*vs[1]+j]
			}
			rec[i*2+j] = sum
		}
	}
	approxEqual(t, "svd reconstruction", rec, data, 1e-4)
}

// The core abliteration move: W' = W − r(rᵀW).
// After it, W' can no longer write anything along r: rᵀW' == 0.
func TestProjectOutDirection(t *testing.T) {
	UseGPU()
	// W maps a 2-dim input to a 3-dim "residual stream".
	W := FromFloat32([]float32{1, 2, 3, 4, 5, 6}, []int{3, 2})
	r := FromFloat32([]float32{1, 1, 0}, []int{3}).Normalize()
	defer W.Free()
	defer r.Free()

	P := r.Outer(r) // r rᵀ, [3,3]
	Wp := W.Sub(P.Matmul(W))
	defer P.Free()
	defer Wp.Free()

	rRow := FromFloat32(r.Data(), []int{1, 3})
	leak := rRow.Matmul(Wp) // rᵀW', should be [0 0]
	defer rRow.Free()
	defer leak.Free()
	approxEqual(t, "rᵀW'", leak.Data(), []float32{0, 0}, 1e-5)
}

func TestDoubleFreeAndUseAfterFree(t *testing.T) {
	a := Zeros([]int{2})
	a.Free()
	a.Free() // must be a no-op
	if err := Catch(func() { a.Size() }); err == nil {
		t.Fatal("expected error using a freed Array")
	}
}

// Go moves goroutines between OS threads; MLX streams are per-thread by
// default. Build on one pinned thread, evaluate (and differentiate) on another.
func TestCrossThreadUse(t *testing.T) {
	// Thread A builds the array and then stays pinned (busy) until thread B
	// is finished, so the Go scheduler cannot run B on the same OS thread.
	built := make(chan *Array)
	release := make(chan struct{})
	tidA := make(chan uint64, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		tidA <- osThreadID()
		a := FromFloat32([]float32{1, 2, 3}, []int{3})
		built <- a.MulScalar(2) // lazy: not evaluated on this thread
		<-release
	}()
	lazy := <-built
	defer lazy.Free()
	defer close(release)

	done := make(chan error)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if osThreadID() == <-tidA {
			done <- errors.New("test setup: both goroutines on the same OS thread")
			return
		}
		done <- Catch(func() {
			approxEqual(t, "cross-thread eval", lazy.Data(), []float32{2, 4, 6}, 0)
			_, g := ValueAndGrad(func(xs []*Array) []*Array {
				return []*Array{xs[0].Mul(lazy).Sum()}
			})([]*Array{Ones([]int{3})})
			approxEqual(t, "cross-thread grad", g[0].Data(), []float32{2, 4, 6}, 0)
		})
	}()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
