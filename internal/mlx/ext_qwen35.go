package mlx

/*
#include "ext_qwen35.h"
#include <stdlib.h>
*/
import "C"

import "runtime"

// Softplus applies log(1+exp(x)) through MLX's stable logaddexp operation.
func Softplus(x *Array) *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_qwen35_softplus(x.handle(), e) }, x)
}

// Qwen35ComputeG computes exp(-exp(A_log.float32) * softplus(a + dtBias))
// through MLX's shapeless compiler, matching mlx-lm's gated-delta path.
func Qwen35ComputeG(aLog, a, dtBias *Array) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_qwen35_compute_g(aLog.handle(), a.handle(), dtBias.handle(), e)
	}, aLog, a, dtBias)
}

// RepeatInterleave repeats each element along axis consecutively. For example,
// [a,b] with repeats=2 becomes [a,a,b,b].
func RepeatInterleave(x *Array, repeats, axis int) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_qwen35_repeat_interleave(x.handle(), C.int(repeats), C.int(axis), e)
	}, x)
}

// Qwen35DepthwiseConv1D applies the Qwen3.5 causal depthwise convolution.
// x must be [batch, sequence, channels] with the K-1 history values already
// prepended. weight can be [channels, kernel, 1] (MLX layout) or
// [channels, 1, kernel] (Hugging Face layout). The valid convolution returns
// one output for each unpadded token.
func Qwen35DepthwiseConv1D(x, weight *Array) *Array {
	return call(func(e **C.char) C.mlx_array {
		return C.mlx_qwen35_depthwise_conv1d(x.handle(), weight.handle(), e)
	}, x, weight)
}

// Qwen35GatedDeltaUpdate runs MLX's native fast gated-delta recurrence.
// q/k are [B,S,Hk,Dk], v is [B,S,Hv,Dv], g and beta are [B,S,Hv], state
// is optionally [B,Hv,Dv,Dk], and mask is optionally bool [B,S]. The returned
// output is [B,S,Hv,Dv] and the returned recurrent state is float32.
func Qwen35GatedDeltaUpdate(q, k, v, g, beta, state, mask *Array) (out, finalState *Array) {
	var stateHandle, maskHandle C.mlx_array
	if state != nil {
		stateHandle = state.handle()
	}
	if mask != nil {
		maskHandle = mask.handle()
	}
	var cOut, cState C.mlx_array
	var err *C.char
	C.mlx_qwen35_gated_delta_update(q.handle(), k.handle(), v.handle(), g.handle(), beta.handle(),
		stateHandle, maskHandle, &cOut, &cState, &err)
	runtime.KeepAlive(q)
	runtime.KeepAlive(k)
	runtime.KeepAlive(v)
	runtime.KeepAlive(g)
	runtime.KeepAlive(beta)
	runtime.KeepAlive(state)
	runtime.KeepAlive(mask)
	check(err)
	return wrap(cOut), wrap(cState)
}

// Retain returns another owning handle to the same MLX array. This is useful
// when a value created inside mlx.Scoped must also be stored in a longer-lived
// Qwen35GatedDeltaKernel runs mlx-lm's gated-delta Metal kernels (ported from
// mlx_lm/models/gated_delta.py), so results round exactly like mlx-lm. q, k
// [B,T,Hk,Dk]; v [B,T,Hv,Dv]; g, beta [B,T,Hv]; state float32 [B,Hv,Dv,Dk]
// (required); mask nil or bool [B,T]. Returns y in q's dtype and the final
// state. GPU only.
func Qwen35GatedDeltaKernel(q, k, v, g, beta, state, mask *Array) (out, finalState *Array) {
	var maskHandle C.mlx_array
	if mask != nil {
		maskHandle = mask.handle()
	}
	var cOut, cState C.mlx_array
	var err *C.char
	C.mlx_qwen35_gated_delta_kernel(q.handle(), k.handle(), v.handle(), g.handle(), beta.handle(),
		state.handle(), maskHandle, &cOut, &cState, &err)
	runtime.KeepAlive(q)
	runtime.KeepAlive(k)
	runtime.KeepAlive(v)
	runtime.KeepAlive(g)
	runtime.KeepAlive(beta)
	runtime.KeepAlive(state)
	runtime.KeepAlive(mask)
	check(err)
	return wrap(cOut), wrap(cState)
}

// model or cache: retain it before the scope exits.
func (a *Array) Retain() *Array {
	return call(func(e **C.char) C.mlx_array { return C.mlx_qwen35_retain(a.handle(), e) }, a).Persist()
}
