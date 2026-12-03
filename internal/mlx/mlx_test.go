package mlx

import (
	"testing"
)

func TestZeros(t *testing.T) {
	UseGPU()
	a := Zeros([]int{3, 4})
	defer a.Free()

	if a.NDim() != 2 {
		t.Fatalf("expected ndim=2, got %d", a.NDim())
	}
	shape := a.Shape()
	if shape[0] != 3 || shape[1] != 4 {
		t.Fatalf("expected shape [3 4], got %v", shape)
	}
	if a.Size() != 12 {
		t.Fatalf("expected size=12, got %d", a.Size())
	}
}

func TestFromData(t *testing.T) {
	UseGPU()
	data := []float32{1, 2, 3, 4, 5, 6}
	a := FromFloat32(data, []int{2, 3})
	defer a.Free()

	got := a.Data()
	for i, v := range data {
		if got[i] != v {
			t.Fatalf("data mismatch at %d: want %f got %f", i, v, got[i])
		}
	}
}

func TestMatmul(t *testing.T) {
	UseGPU()
	// [1,0; 0,1] @ [2,3; 4,5] = [2,3; 4,5]
	id := FromFloat32([]float32{1, 0, 0, 1}, []int{2, 2})
	m := FromFloat32([]float32{2, 3, 4, 5}, []int{2, 2})
	defer id.Free()
	defer m.Free()

	r := id.Matmul(m)
	defer r.Free()

	got := r.Data()
	want := []float32{2, 3, 4, 5}
	for i, v := range want {
		if got[i] != v {
			t.Fatalf("matmul mismatch at %d: want %f got %f", i, v, got[i])
		}
	}
}

func TestNormalize(t *testing.T) {
	UseGPU()
	// vector [3, 4] has L2 norm 5, normalized = [0.6, 0.8]
	v := FromFloat32([]float32{3, 4}, []int{2})
	defer v.Free()

	n := v.Normalize()
	defer n.Free()

	got := n.Data()
	if abs32(got[0]-0.6) > 1e-5 || abs32(got[1]-0.8) > 1e-5 {
		t.Fatalf("normalize wrong: got %v", got)
	}
}

func TestSVD(t *testing.T) {
	UseGPU()
	// simple 2x2 matrix
	a := FromFloat32([]float32{1, 2, 3, 4}, []int{2, 2})
	defer a.Free()

	U, S, Vt := SVD(a)
	defer U.Free()
	defer S.Free()
	defer Vt.Free()

	if U.NDim() != 2 || Vt.NDim() != 2 {
		t.Fatal("U and Vt should be 2D")
	}
	if S.NDim() != 1 {
		t.Fatal("S should be 1D")
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
