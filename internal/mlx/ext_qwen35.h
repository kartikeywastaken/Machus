#pragma once

#include "bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Qwen3.5 extension operations. These keep Qwen-specific pieces out of the
// shared bridge ABI while still using the same opaque array handles/errors.
mlx_array mlx_qwen35_softplus(mlx_array x, char** err);
mlx_array mlx_qwen35_compute_g(mlx_array a_log, mlx_array a, mlx_array dt_bias, char** err);
mlx_array mlx_qwen35_repeat_interleave(mlx_array x, int repeats, int axis, char** err);

// x is [batch, sequence, channels], with any causal history already prepended.
// weight may be MLX [channels, kernel, 1] or HF [channels, 1, kernel].
mlx_array mlx_qwen35_depthwise_conv1d(mlx_array x, mlx_array weight, char** err);

// q/k [B,S,Hk,Dk], v [B,S,Hv,Dv], g/beta [B,S,Hv], state [B,Hv,Dv,Dk]
// (optional), mask [B,S] bool (optional). Returns output and final state.
void mlx_qwen35_gated_delta_update(mlx_array q, mlx_array k, mlx_array v,
                                   mlx_array g, mlx_array beta,
                                   mlx_array state, mlx_array mask,
                                   mlx_array* out, mlx_array* final_state,
                                   char** err);

// mlx-lm's own gated-delta Metal kernels (bit-identical to mlx-lm).
void mlx_qwen35_gated_delta_kernel(mlx_array q, mlx_array k, mlx_array v,
                                   mlx_array g, mlx_array beta,
                                   mlx_array state, mlx_array mask,
                                   mlx_array* out, mlx_array* final_state,
                                   char** err);

// Make a second owning handle to the same reference-counted MLX array.
mlx_array mlx_qwen35_retain(mlx_array x, char** err);

#ifdef __cplusplus
}
#endif
