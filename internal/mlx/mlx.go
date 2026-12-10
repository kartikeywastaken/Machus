// Package mlx is Machus's Go binding to Apple's MLX (C++), via a small C bridge.
//
// Errors: MLX failures (shape mismatch, unsupported op, ...) panic with *Error,
// the same way Go panics on an out-of-range index. Use Catch at a boundary
// (e.g. the CLI) to turn that panic back into an ordinary error. File I/O
// returns errors normally.
//
// Memory: arrays live outside Go's heap. Free them explicitly, or create them
// inside Scoped, which frees everything made inside it except what it returns.
// A GC cleanup is attached as a last-resort safety net, but the GC cannot see
// GPU memory pressure, so do not rely on it in loops.
//
// Laziness: ops only build a graph. Work happens on Eval, Data, or Item.
//
// Concurrency: not safe for concurrent use from multiple goroutines.
//
// Building needs the MLX headers and library: set CGO_CPPFLAGS and
// CGO_LDFLAGS (the Makefile does this from an installed mlx Python package).
package mlx

/*
#cgo CXXFLAGS: -std=c++20
#cgo LDFLAGS: -lmlx

#include "bridge.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

// Error is an error reported by MLX or by misuse of this package.
type Error struct{ Msg string }

func (e *Error) Error() string { return "mlx: " + e.Msg }

func fail(format string, args ...any) { panic(&Error{Msg: fmt.Sprintf(format, args...)}) }

// check turns a bridge error string into a Go panic, freeing the C string.
func check(err *C.char) {
	if e := takeErr(err); e != nil {
		panic(e)
	}
}

// takeErr converts a bridge error string to *Error (or nil) and frees it.
func takeErr(err *C.char) *Error {
	if err == nil {
		return nil
	}
	msg := C.GoString(err)
	C.free(unsafe.Pointer(err))
	return &Error{Msg: msg}
}

// Catch runs fn and returns any MLX panic as an error. Other panics propagate.
func Catch(fn func()) (err error) {
	defer func() {
		if r := recover(); r != nil {
			if e, ok := r.(*Error); ok {
				err = e
				return
			}
			panic(r)
		}
	}()
	fn()
	return nil
}

// ---------------------------------------------------------------------------
// Array
// ---------------------------------------------------------------------------

// Array is a handle to an MLX array.
type Array struct {
	ptr       C.mlx_array
	cleanup   runtime.Cleanup
	persisted bool
}

// Persist exempts the array from Scoped cleanup: it lives until Free is called
// explicitly. Use it for long-lived state created inside a scope, such as
// lazily loaded weights or a generation cache. Returns a for chaining.
func (a *Array) Persist() *Array {
	a.persisted = true
	return a
}

// wrap takes ownership of a bridge handle, attaches the GC safety net, and
// registers the array with the innermost active scope.
func wrap(p C.mlx_array) *Array {
	a := &Array{ptr: p}
	a.cleanup = runtime.AddCleanup(a, func(p C.mlx_array) { C.mlx_free(p) }, p)
	if n := len(scopes); n > 0 {
		scopes[n-1] = append(scopes[n-1], a)
	}
	return a
}

// handle returns the C pointer, refusing to hand out a freed one.
func (a *Array) handle() C.mlx_array {
	if a == nil || a.ptr == nil {
		fail("use of nil or freed Array")
	}
	return a.ptr
}

// call runs a bridge function that returns a new array, then checks errors.
// The `keep` arrays are kept alive until the C call has finished; without
// that, the GC could free an input while C++ is still reading it.
func call(f func(err **C.char) C.mlx_array, keep ...*Array) *Array {
	var err *C.char
	p := f(&err)
	runtime.KeepAlive(keep)
	for _, k := range keep {
		runtime.KeepAlive(k)
	}
	check(err)
	return wrap(p)
}

// Free releases the array now. Safe to call more than once.
func (a *Array) Free() {
	if a == nil || a.ptr == nil {
		return
	}
	a.cleanup.Stop()
	C.mlx_free(a.ptr)
	a.ptr = nil
}

// ---------------------------------------------------------------------------
// Scopes
// ---------------------------------------------------------------------------

// scopes is a stack: each entry lists the arrays created while it was on top.
var scopes [][]*Array

// Scoped runs fn and then frees every Array created while it ran, except the
// ones fn returns. Those survive and belong to the enclosing scope (if any).
// Arrays that existed before Scoped was called, and arrays marked with
// Persist, are never touched.
//
// Use it around each step of a loop so temporaries are freed immediately:
//
//	for step := range steps {
//	    loss := mlx.Scoped(func() []*mlx.Array { return []*mlx.Array{compute()} })[0]
//	    ...
//	}
func Scoped(fn func() []*Array) (out []*Array) {
	scopes = append(scopes, nil)
	defer func() {
		created := scopes[len(scopes)-1]
		scopes = scopes[:len(scopes)-1]

		keep := make(map[*Array]bool, len(out))
		for _, a := range out {
			keep[a] = true
		}
		for _, a := range created {
			if a.persisted {
				continue
			}
			if keep[a] {
				if n := len(scopes); n > 0 {
					scopes[n-1] = append(scopes[n-1], a)
				}
			} else {
				a.Free()
			}
		}
	}()
	return fn()
}

// ---------------------------------------------------------------------------
// Dtypes
// ---------------------------------------------------------------------------

type DType int

const (
	Float32  DType = C.MLX_FLOAT32
	Float16  DType = C.MLX_FLOAT16
	BFloat16 DType = C.MLX_BFLOAT16
	Int32    DType = C.MLX_INT32
	Int64    DType = C.MLX_INT64
	Uint32   DType = C.MLX_UINT32
	Uint8    DType = C.MLX_UINT8
	Bool     DType = C.MLX_BOOL
	// Unknown is reported for MLX dtypes this package does not map.
	Unknown DType = -1
)

func (d DType) String() string {
	switch d {
	case Float32:
		return "float32"
	case Float16:
		return "float16"
	case BFloat16:
		return "bfloat16"
	case Int32:
		return "int32"
	case Int64:
		return "int64"
	case Uint32:
		return "uint32"
	case Uint8:
		return "uint8"
	case Bool:
		return "bool"
	}
	return "unknown"
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

func UseGPU() { C.mlx_use_gpu() }
func UseCPU() { C.mlx_use_cpu() }

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

func Zeros(shape []int) *Array {
	cs, cn := cInts(shape, true)
	return call(func(e **C.char) C.mlx_array { return C.mlx_zeros(cs, cn, e) })
}

func Ones(shape []int) *Array {
	cs, cn := cInts(shape, true)
	return call(func(e **C.char) C.mlx_array { return C.mlx_ones(cs, cn, e) })
}

// FromFloat32 copies data into a new float32 MLX array of the given shape.
func FromFloat32(data []float32, shape []int) *Array {
	if n := numel(shape); n != len(data) {
		fail("FromFloat32: shape %v needs %d values, got %d", shape, n, len(data))
	}
	var dp *C.float
	if len(data) > 0 {
		dp = (*C.float)(unsafe.Pointer(&data[0]))
	}
	cs, cn := cInts(shape, true)
	return call(func(e **C.char) C.mlx_array { return C.mlx_from_data(dp, cs, cn, e) })
}

// FromInt32 copies data into a new int32 MLX array (e.g. token IDs).
func FromInt32(data []int32, shape []int) *Array {
	if n := numel(shape); n != len(data) {
		fail("FromInt32: shape %v needs %d values, got %d", shape, n, len(data))
	}
	var dp *C.int32_t
	if len(data) > 0 {
		dp = (*C.int32_t)(unsafe.Pointer(&data[0]))
	}
	cs, cn := cInts(shape, true)
	return call(func(e **C.char) C.mlx_array { return C.mlx_from_int32(dp, cs, cn, e) })
}

// Scalar makes a 0-dimensional float32 array.
func Scalar(v float32) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_scalar(C.float(v), e) })
}

// ---------------------------------------------------------------------------
// Elementwise binary (broadcasting) / matmul
// ---------------------------------------------------------------------------

func (a *Array) Add(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_add(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Sub(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_subtract(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Mul(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_multiply(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Div(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_divide(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Maximum(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_maximum(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Minimum(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_minimum(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Matmul(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_matmul(a.handle(), b.handle(), e) }, a, b)
}

func (a *Array) Outer(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_outer(a.handle(), b.handle(), e) }, a, b)
}

// scalarLike makes a scalar with a's dtype, so e.g. bf16 weights times a
// scalar stay bf16 instead of being promoted to float32 (double the memory).
func scalarLike(v float32, a *Array) *Array {
	s := Scalar(v)
	if d := a.DType(); d != Float32 && d != Unknown {
		t := s.AsType(d)
		s.Free()
		return t
	}
	return s
}

func (a *Array) AddScalar(v float32) *Array { s := scalarLike(v, a); defer s.Free(); return a.Add(s) }
func (a *Array) MulScalar(v float32) *Array { s := scalarLike(v, a); defer s.Free(); return a.Mul(s) }

// ---------------------------------------------------------------------------
// Reductions over all elements
// ---------------------------------------------------------------------------

func (a *Array) Sum() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_sum(a.handle(), e) }, a)
}

func (a *Array) Mean() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_mean(a.handle(), e) }, a)
}

func (a *Array) NormL2() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_norm_l2(a.handle(), e) }, a)
}

// Normalize returns a / ||a||. A zero vector gives NaNs.
func (a *Array) Normalize() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_normalize(a.handle(), e) }, a)
}

// ---------------------------------------------------------------------------
// Layout / dtype
// ---------------------------------------------------------------------------

// T reverses all axes (matrix transpose for 2-D). It is a view, not a copy.
func (a *Array) T() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_transpose(a.handle(), e) }, a)
}

func (a *Array) AsType(d DType) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_astype(a.handle(), C.int(d), e) }, a)
}

func (a *Array) DType() DType {
	d := DType(C.mlx_dtype(a.handle()))
	runtime.KeepAlive(a)
	return d
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

// SVD decomposes a into U, S, Vt such that a ≈ U @ diag(S) @ Vt.
// Runs on CPU (MLX has no GPU SVD).
func SVD(a *Array) (U, S, Vt *Array) {
	var cu, cs, cvt C.mlx_array
	var err *C.char
	C.mlx_svd(a.handle(), &cu, &cs, &cvt, &err)
	runtime.KeepAlive(a)
	check(err)
	return wrap(cu), wrap(cs), wrap(cvt)
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

func (a *Array) NDim() int {
	n := int(C.mlx_ndim(a.handle()))
	runtime.KeepAlive(a)
	return n
}

// Shape returns the dimensions. A scalar has shape [] (empty, not nil).
func (a *Array) Shape() []int {
	ndim := a.NDim()
	shape := make([]int, ndim)
	if ndim == 0 {
		return shape
	}
	out := make([]C.int, ndim)
	C.mlx_shape(a.handle(), &out[0])
	runtime.KeepAlive(a)
	for i, v := range out {
		shape[i] = int(v)
	}
	return shape
}

func (a *Array) Size() int {
	n := int(C.mlx_size(a.handle()))
	runtime.KeepAlive(a)
	return n
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

// Data evaluates the array and returns its values as float32 in row-major
// order, whatever the array's dtype or memory layout.
func (a *Array) Data() []float32 {
	n := a.Size()
	out := make([]float32, n)
	if n == 0 {
		return out
	}
	var err *C.char
	C.mlx_copy_data(a.handle(), (*C.float)(unsafe.Pointer(&out[0])), &err)
	runtime.KeepAlive(a)
	check(err)
	return out
}

// DataInt32 is Data for integer arrays (token IDs, argmax results).
func (a *Array) DataInt32() []int32 {
	n := a.Size()
	out := make([]int32, n)
	if n == 0 {
		return out
	}
	var err *C.char
	C.mlx_copy_int32(a.handle(), (*C.int32_t)(unsafe.Pointer(&out[0])), &err)
	runtime.KeepAlive(a)
	check(err)
	return out
}

// RawBytes returns the array's data in its own dtype, row-major: exactly the
// bytes a .safetensors file stores for it (bf16 stays 2 bytes per value).
func (a *Array) RawBytes() []byte {
	n := int64(C.mlx_nbytes(a.handle()))
	out := make([]byte, n)
	if n == 0 {
		return out
	}
	var err *C.char
	C.mlx_copy_raw(a.handle(), unsafe.Pointer(&out[0]), C.int64_t(n), &err)
	runtime.KeepAlive(a)
	check(err)
	return out
}

// Item returns the single value of a 1-element array (e.g. the result of Sum).
func (a *Array) Item() float32 {
	if n := a.Size(); n != 1 {
		fail("Item: array has %d elements, want 1", n)
	}
	return a.Data()[0]
}

// Eval forces computation of the lazy graph behind a.
func (a *Array) Eval() {
	var err *C.char
	C.mlx_eval(a.handle(), &err)
	runtime.KeepAlive(a)
	check(err)
}

// Eval computes several arrays in one pass, sharing work between them
// (e.g. a loss and its gradients).
func Eval(arrays ...*Array) {
	if len(arrays) == 0 {
		return
	}
	hs := handles(arrays)
	var err *C.char
	C.mlx_eval_many(&hs[0], C.int(len(hs)), &err)
	runtime.KeepAlive(arrays)
	check(err)
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

// cInts converts Go ints to a C int array. Shapes must be non-negative;
// axes may be negative (counted from the end). Empty input gives (nil, 0).
func cInts(xs []int, nonNegative bool) (*C.int, C.int) {
	if len(xs) == 0 {
		return nil, 0
	}
	cs := make([]C.int, len(xs))
	for i, v := range xs {
		if v > 1<<31-1 || v < -(1<<31) || (nonNegative && v < 0) {
			fail("invalid value %d in %v", v, xs)
		}
		cs[i] = C.int(v)
	}
	return &cs[0], C.int(len(xs))
}

func handles(arrays []*Array) []C.mlx_array {
	hs := make([]C.mlx_array, len(arrays))
	for i, a := range arrays {
		hs[i] = a.handle()
	}
	return hs
}

func numel(shape []int) int {
	n := 1
	for _, v := range shape {
		n *= v
	}
	return n
}

func cBool(b bool) C.int {
	if b {
		return 1
	}
	return 0
}
