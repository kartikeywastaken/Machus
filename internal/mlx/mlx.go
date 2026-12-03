package mlx

/*
#cgo CPPFLAGS: -I/Users/kartik/.venvs/mlx/lib/python3.13/site-packages/mlx/include
#cgo CXXFLAGS: -std=c++20
#cgo LDFLAGS: -L/Users/kartik/.venvs/mlx/lib/python3.13/site-packages/mlx/lib -lmlx -Wl,-rpath,/Users/kartik/.venvs/mlx/lib/python3.13/site-packages/mlx/lib

#include "bridge.h"
#include <stdlib.h>
*/
import "C"
import "unsafe"

// Array is a handle to an MLX array living on the GPU/CPU.
// Always call Free() when done to avoid memory leaks.
type Array struct {
	ptr C.mlx_array
}

// --- Device ---

func UseGPU() { C.mlx_use_gpu() }
func UseCPU() { C.mlx_use_cpu() }

// --- Creation ---

func Zeros(shape []int) *Array {
	cs, cn := cShape(shape)
	return &Array{ptr: C.mlx_zeros(cs, cn)}
}

func Ones(shape []int) *Array {
	cs, cn := cShape(shape)
	return &Array{ptr: C.mlx_ones(cs, cn)}
}

// FromFloat32 wraps a Go float slice into an MLX array with the given shape.
func FromFloat32(data []float32, shape []int) *Array {
	cs, cn := cShape(shape)
	return &Array{
		ptr: C.mlx_from_data((*C.float)(unsafe.Pointer(&data[0])), cs, cn),
	}
}

// --- Basic ops ---

func (a *Array) Add(b *Array) *Array      { return &Array{ptr: C.mlx_add(a.ptr, b.ptr)} }
func (a *Array) Sub(b *Array) *Array      { return &Array{ptr: C.mlx_subtract(a.ptr, b.ptr)} }
func (a *Array) Mul(b *Array) *Array      { return &Array{ptr: C.mlx_multiply(a.ptr, b.ptr)} }
func (a *Array) Matmul(b *Array) *Array   { return &Array{ptr: C.mlx_matmul(a.ptr, b.ptr)} }
func (a *Array) Outer(b *Array) *Array    { return &Array{ptr: C.mlx_outer(a.ptr, b.ptr)} }

// --- Reduction / normalization ---

func (a *Array) Sum() *Array       { return &Array{ptr: C.mlx_sum(a.ptr)} }
func (a *Array) Mean() *Array      { return &Array{ptr: C.mlx_mean(a.ptr)} }
func (a *Array) NormL2() *Array    { return &Array{ptr: C.mlx_norm_l2(a.ptr)} }
func (a *Array) Normalize() *Array { return &Array{ptr: C.mlx_normalize(a.ptr)} }

// --- Linear algebra ---

// SVD decomposes a into U, S, Vt such that a ≈ U @ diag(S) @ Vt.
func SVD(a *Array) (U, S, Vt *Array) {
	var cu, cs, cvt C.mlx_array
	C.mlx_svd(a.ptr, &cu, &cs, &cvt)
	return &Array{ptr: cu}, &Array{ptr: cs}, &Array{ptr: cvt}
}

// --- Shape / metadata ---

func (a *Array) NDim() int {
	return int(C.mlx_ndim(a.ptr))
}

func (a *Array) Shape() []int {
	ndim := a.NDim()
	out := make([]C.int, ndim)
	C.mlx_shape(a.ptr, &out[0])
	shape := make([]int, ndim)
	for i, v := range out {
		shape[i] = int(v)
	}
	return shape
}

func (a *Array) Size() int {
	return int(C.mlx_size(a.ptr))
}

// --- Data extraction ---

// Data forces evaluation and returns a copy of the array data as []float32.
func (a *Array) Data() []float32 {
	n := a.Size()
	out := make([]float32, n)
	C.mlx_copy_data(a.ptr, (*C.float)(unsafe.Pointer(&out[0])))
	return out
}

// --- Lifecycle ---

func (a *Array) Eval() { C.mlx_eval(a.ptr) }

func (a *Array) Free() {
	if a.ptr != nil {
		C.mlx_free(a.ptr)
		a.ptr = nil
	}
}

// --- helpers ---

func cShape(shape []int) (*C.int, C.int) {
	cs := make([]C.int, len(shape))
	for i, v := range shape {
		cs[i] = C.int(v)
	}
	return &cs[0], C.int(len(shape))
}
