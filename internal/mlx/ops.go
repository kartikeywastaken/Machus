package mlx

/*
#include "bridge.h"
#include <stdlib.h>
*/
import "C"

import (
	"runtime"
	"unsafe"
)

// ---------------------------------------------------------------------------
// Unary elementwise
// ---------------------------------------------------------------------------

func (a *Array) Neg() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_negative(a.handle(), e) }, a)
}
func (a *Array) Exp() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_exp(a.handle(), e) }, a)
}
func (a *Array) Log() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_log(a.handle(), e) }, a)
}
func (a *Array) Sqrt() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_sqrt(a.handle(), e) }, a)
}
func (a *Array) Rsqrt() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_rsqrt(a.handle(), e) }, a)
}
func (a *Array) Square() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_square(a.handle(), e) }, a)
}
func (a *Array) Abs() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_abs(a.handle(), e) }, a)
}
func (a *Array) Sigmoid() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_sigmoid(a.handle(), e) }, a)
}

// StopGradient returns a copy that autodiff treats as a constant.
// Use it for frozen targets (e.g. the original model's log-probabilities).
func (a *Array) StopGradient() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_stop_gradient(a.handle(), e) }, a)
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

// Reshape changes the shape without changing the data. One dim may be -1
// ("whatever makes the sizes match").
func (a *Array) Reshape(shape ...int) *Array {
	cs, cn := cInts(shape, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_reshape(a.handle(), cs, cn, e) }, a)
}

// Transpose permutes axes, e.g. Transpose(0, 2, 1, 3).
// With no arguments it reverses all axes, like T.
func (a *Array) Transpose(axes ...int) *Array {
	if len(axes) == 0 {
		return a.T()
	}
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_transpose_axes(a.handle(), cs, cn, e) }, a)
}

func (a *Array) ExpandDims(axis int) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_expand_dims(a.handle(), C.int(axis), e) }, a)
}

func (a *Array) Squeeze(axis int) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_squeeze(a.handle(), C.int(axis), e) }, a)
}

// Slice takes a[start[0]:stop[0], start[1]:stop[1], ...] with step 1.
// start and stop must have one entry per dimension.
func (a *Array) Slice(start, stop []int) *Array {
	strides := make([]int, len(start))
	for i := range strides {
		strides[i] = 1
	}
	return a.SliceStrided(start, stop, strides)
}

// SliceStrided is Slice with an explicit step per dimension.
func (a *Array) SliceStrided(start, stop, strides []int) *Array {
	if len(start) != len(stop) || len(start) != len(strides) {
		fail("Slice: start %v, stop %v, strides %v must have equal length", start, stop, strides)
	}
	cs, cn := cInts(start, true)
	ce, _ := cInts(stop, true)
	cst, _ := cInts(strides, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_slice(a.handle(), cs, ce, cst, cn, e) }, a)
}

// Concatenate joins arrays along an existing axis.
func Concatenate(arrays []*Array, axis int) *Array {
	if len(arrays) == 0 {
		fail("Concatenate: no arrays")
	}
	hs := handles(arrays)
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_concatenate(&hs[0], C.int(len(hs)), C.int(axis), e)
	}, arrays...)
}

// ---------------------------------------------------------------------------
// Indexing
// ---------------------------------------------------------------------------

// Take selects entries along axis by integer indices, e.g. embedding lookup:
// embed.Take(tokenIDs, 0).
func (a *Array) Take(indices *Array, axis int) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_take(a.handle(), indices.handle(), C.int(axis), e)
	}, a, indices)
}

// TakeAlongAxis picks one entry per position, e.g. the log-probability of
// each target token: logp.TakeAlongAxis(targets[..., None], -1).
func (a *Array) TakeAlongAxis(indices *Array, axis int) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_take_along_axis(a.handle(), indices.handle(), C.int(axis), e)
	}, a, indices)
}

// Where picks x where cond is true, else y (elementwise, broadcasting).
func Where(cond, x, y *Array) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_where(cond.handle(), x.handle(), y.handle(), e)
	}, cond, x, y)
}

// ---------------------------------------------------------------------------
// Reductions along axes
// ---------------------------------------------------------------------------

// SumAxes sums over the given axes. keepDims keeps them as size-1 dims.
func (a *Array) SumAxes(axes []int, keepDims bool) *Array {
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_sum_axes(a.handle(), cs, cn, cBool(keepDims), e) }, a)
}

// MeanAxes averages over the given axes. For activations shaped
// [prompts, hidden], MeanAxes([]int{0}, false) is the mean activation, the
// building block of the refusal direction.
func (a *Array) MeanAxes(axes []int, keepDims bool) *Array {
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_mean_axes(a.handle(), cs, cn, cBool(keepDims), e) }, a)
}

func (a *Array) MaxAxes(axes []int, keepDims bool) *Array {
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_max_axes(a.handle(), cs, cn, cBool(keepDims), e) }, a)
}

// LogSumExp computes log(sum(exp(a))) over axes without overflow. Subtracting
// it from logits gives log-probabilities.
func (a *Array) LogSumExp(axes []int, keepDims bool) *Array {
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_logsumexp_axes(a.handle(), cs, cn, cBool(keepDims), e) }, a)
}

// ArgMax returns the index of the largest entry along axis (int32/uint32).
func (a *Array) ArgMax(axis int, keepDims bool) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_argmax_axis(a.handle(), C.int(axis), cBool(keepDims), e) }, a)
}

// Softmax over axes, computed in float32 internally for bf16/fp16 inputs.
func (a *Array) Softmax(axes ...int) *Array {
	if len(axes) == 0 {
		axes = []int{-1}
	}
	cs, cn := cInts(axes, false)
	return call(func(e **C.char) C.mlx_array { return C.mlx_softmax_axes(a.handle(), cs, cn, 1, e) }, a)
}

// LogSoftmax returns a - logsumexp(a) along axis: log-probabilities.
func (a *Array) LogSoftmax(axis int) *Array {
	lse := a.LogSumExp([]int{axis}, true)
	defer lse.Free()
	return a.Sub(lse)
}

// ---------------------------------------------------------------------------
// Fused transformer ops
// ---------------------------------------------------------------------------

// RMSNorm normalizes the last axis: x / sqrt(mean(x²) + eps) * weight.
// weight may be nil.
func RMSNorm(x, weight *Array, eps float32) *Array {
	var w C.mlx_array
	if weight != nil {
		w = weight.handle()
	}
	return call(func(e **C.char) C.mlx_array { return C.mlx_rms_norm(x.handle(), w, C.float(eps), e) }, x, weight)
}

// RoPE applies rotary position embeddings to the first `dims` features of
// the last axis. x is [..., seq, headDim]; offset is the first position.
func RoPE(x *Array, dims int, traditional bool, base, scale float32, offset int) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_rope(x.handle(), C.int(dims), cBool(traditional), C.float(base), C.float(scale), C.int(offset), e)
	}, x)
}

// RoPEOffsets is RoPE with per-sequence start positions: offsets is int32, a
// scalar or [batch] (x is [batch, heads, seq, headDim]). If freqs is non-nil
// (precomputed per-pair frequencies, e.g. Llama 3 scaling) base is ignored.
func RoPEOffsets(x *Array, dims int, traditional bool, base, scale float32, offsets, freqs *Array) *Array {
	var f C.mlx_array
	if freqs != nil {
		f = freqs.handle()
	}
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_rope_ex(x.handle(), C.int(dims), cBool(traditional), C.float(base), C.float(scale), offsets.handle(), f, e)
	}, x, offsets, freqs)
}

// ---------------------------------------------------------------------------
// Comparisons and logic (bool results, broadcasting)
// ---------------------------------------------------------------------------

func (a *Array) Equal(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_equal(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) Less(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_less(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) LessEqual(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_less_equal(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) Greater(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_greater(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) GreaterEqual(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_greater_equal(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) And(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_logical_and(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) Or(b *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_logical_or(a.handle(), b.handle(), e) }, a, b)
}
func (a *Array) Not() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_logical_not(a.handle(), e) }, a)
}

// Arange returns int32 [start, start+1, ..., stop-1].
func Arange(start, stop int) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_arange(C.int(start), C.int(stop), e) })
}

// ArgPartition returns indices that partially sort a along axis: the first
// kth+1 indices point at the kth+1 smallest values (in no particular order).
func (a *Array) ArgPartition(kth, axis int) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_argpartition(a.handle(), C.int(kth), C.int(axis), e) }, a)
}

// SiLU is x·sigmoid(x), the activation in SwiGLU MLPs.
func (a *Array) SiLU() *Array {
	s := a.Sigmoid()
	defer s.Free()
	return a.Mul(s)
}

// SDPA is fused attention: softmax(q kᵀ · scale + mask) v.
// q is [batch, heads, qLen, headDim]; k, v are [batch, kvHeads, kLen, headDim].
// causal applies the standard causal mask; otherwise mask (additive, or bool
// where true = attend) may be given, or nil for no mask.
func SDPA(q, k, v *Array, scale float32, causal bool, mask *Array) *Array {
	mode := ""
	var m C.mlx_array
	switch {
	case causal && mask != nil:
		fail("SDPA: use either causal or an explicit mask, not both")
	case causal:
		mode = "causal"
	case mask != nil:
		mode = "array"
		m = mask.handle()
	}
	cm := C.CString(mode)
	defer C.free(unsafe.Pointer(cm))
	out := call(func(e **C.char) C.mlx_array {
		return C.mlx_sdpa(q.handle(), k.handle(), v.handle(), C.float(scale), cm, m, e)
	}, q, k, v, mask)
	runtime.KeepAlive(mask)
	return out
}
