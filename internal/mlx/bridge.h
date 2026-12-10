#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to an mlx::core::array living on the C++ heap.
typedef void* mlx_array;
// Opaque handle to a bridge-owned list of arrays (results of autodiff, etc.).
typedef void* mlx_vector;
// Opaque handle to a loaded .safetensors file (names, arrays, metadata).
typedef void* mlx_tensor_map;

// Error convention:
//   Every function that can fail takes a trailing `char** err`.
//   On success *err is left untouched (NULL). On failure the bridge
//   catches the C++ exception and sets *err to a malloc'd message that the
//   caller must free(). C++ exceptions must NEVER cross into Go: an uncaught
//   one aborts the whole process.

// --- Dtypes (bridge-local codes, not MLX's internal enum) ---
enum {
    MLX_FLOAT32  = 0,
    MLX_FLOAT16  = 1,
    MLX_BFLOAT16 = 2,
    MLX_INT32    = 3,
    MLX_INT64    = 4,
    MLX_UINT32   = 5,
    MLX_UINT8    = 6,
    MLX_BOOL     = 7,
};

// ===========================================================================
// bridge.cpp: core
// ===========================================================================

// --- Device ---
void mlx_use_gpu(void);
void mlx_use_cpu(void);

// --- Creation ---
mlx_array mlx_zeros(const int* shape, int ndim, char** err);
mlx_array mlx_ones(const int* shape, int ndim, char** err);
mlx_array mlx_from_data(const float* data, const int* shape, int ndim, char** err);
mlx_array mlx_from_int32(const int32_t* data, const int* shape, int ndim, char** err);
mlx_array mlx_scalar(float v, char** err);

// --- Elementwise binary (with broadcasting) / matmul ---
mlx_array mlx_add(mlx_array a, mlx_array b, char** err);
mlx_array mlx_subtract(mlx_array a, mlx_array b, char** err);
mlx_array mlx_multiply(mlx_array a, mlx_array b, char** err);
mlx_array mlx_divide(mlx_array a, mlx_array b, char** err);
mlx_array mlx_maximum(mlx_array a, mlx_array b, char** err);
mlx_array mlx_minimum(mlx_array a, mlx_array b, char** err);
mlx_array mlx_matmul(mlx_array a, mlx_array b, char** err);

// --- Reductions over all elements ---
mlx_array mlx_sum(mlx_array a, char** err);
mlx_array mlx_mean(mlx_array a, char** err);
mlx_array mlx_norm_l2(mlx_array a, char** err);    // scalar L2 norm of flattened array
mlx_array mlx_normalize(mlx_array a, char** err);  // a / ||a||_2

// --- Layout / dtype ---
mlx_array mlx_transpose(mlx_array a, char** err);  // reverse all axes (a view, no copy)
mlx_array mlx_astype(mlx_array a, int dtype, char** err);
int       mlx_dtype(mlx_array a);                  // one of MLX_* above, or -1

// --- Linear algebra ---
// SVD (runs on CPU; MLX has no GPU kernel). Caller owns all three outputs.
void mlx_svd(mlx_array a, mlx_array* u_out, mlx_array* s_out, mlx_array* vt_out, char** err);
// outer product: a (N,) x b (M,) -> (N, M)
mlx_array mlx_outer(mlx_array a, mlx_array b, char** err);

// --- Metadata (never fail) ---
int     mlx_ndim(mlx_array a);
void    mlx_shape(mlx_array a, int* out);  // caller allocates out[ndim]
int64_t mlx_size(mlx_array a);             // total element count

// --- Data extraction ---
// Evaluate, convert, make row-major contiguous, copy mlx_size(a) elements.
void mlx_copy_data(mlx_array a, float* out, char** err);
void mlx_copy_int32(mlx_array a, int32_t* out, char** err);
// Bytes of the array in its own dtype, row-major (what a .safetensors file stores).
int64_t mlx_nbytes(mlx_array a);
void mlx_copy_raw(mlx_array a, void* out, int64_t nbytes, char** err);

// --- Lifecycle ---
void mlx_eval(mlx_array a, char** err);
void mlx_eval_many(const mlx_array* arrays, int n, char** err);
void mlx_free(mlx_array a);

// ===========================================================================
// ops.cpp: shape, indexing, axis reductions, nonlinearities, fast ops
// ===========================================================================

// --- Unary elementwise ---
mlx_array mlx_negative(mlx_array a, char** err);
mlx_array mlx_exp(mlx_array a, char** err);
mlx_array mlx_log(mlx_array a, char** err);
mlx_array mlx_sqrt(mlx_array a, char** err);
mlx_array mlx_rsqrt(mlx_array a, char** err);
mlx_array mlx_square(mlx_array a, char** err);
mlx_array mlx_abs(mlx_array a, char** err);
mlx_array mlx_sigmoid(mlx_array a, char** err);
mlx_array mlx_stop_gradient(mlx_array a, char** err);

// --- Shape ---
mlx_array mlx_reshape(mlx_array a, const int* shape, int ndim, char** err);
mlx_array mlx_transpose_axes(mlx_array a, const int* axes, int n, char** err);
mlx_array mlx_expand_dims(mlx_array a, int axis, char** err);
mlx_array mlx_squeeze(mlx_array a, int axis, char** err);
mlx_array mlx_slice(mlx_array a, const int* start, const int* stop, const int* strides, int ndim, char** err);
mlx_array mlx_concatenate(const mlx_array* arrays, int n, int axis, char** err);

// --- Indexing ---
mlx_array mlx_take(mlx_array a, mlx_array indices, int axis, char** err);
mlx_array mlx_take_along_axis(mlx_array a, mlx_array indices, int axis, char** err);
mlx_array mlx_where(mlx_array cond, mlx_array x, mlx_array y, char** err);

// --- Reductions along axes ---
mlx_array mlx_sum_axes(mlx_array a, const int* axes, int n, int keepdims, char** err);
mlx_array mlx_mean_axes(mlx_array a, const int* axes, int n, int keepdims, char** err);
mlx_array mlx_max_axes(mlx_array a, const int* axes, int n, int keepdims, char** err);
mlx_array mlx_logsumexp_axes(mlx_array a, const int* axes, int n, int keepdims, char** err);
mlx_array mlx_argmax_axis(mlx_array a, int axis, int keepdims, char** err);
mlx_array mlx_softmax_axes(mlx_array a, const int* axes, int n, int precise, char** err);

// --- Fused transformer ops (mlx::core::fast) ---
// weight may be NULL.
mlx_array mlx_rms_norm(mlx_array x, mlx_array weight, float eps, char** err);
mlx_array mlx_rope(mlx_array x, int dims, int traditional, float base, float scale, int offset, char** err);
// mask_mode: "" or "causal". mask may be NULL.
mlx_array mlx_sdpa(mlx_array q, mlx_array k, mlx_array v, float scale,
                   const char* mask_mode, mlx_array mask, char** err);
// RoPE with an int32 offset array (scalar, or [batch] for per-sequence positions) and
// optional precomputed frequencies (freqs != NULL means base is ignored).
mlx_array mlx_rope_ex(mlx_array x, int dims, int traditional, float base, float scale,
                      mlx_array offsets, mlx_array freqs, char** err);

// --- Comparisons / logic (elementwise, broadcasting; results are bool) ---
mlx_array mlx_equal(mlx_array a, mlx_array b, char** err);
mlx_array mlx_less(mlx_array a, mlx_array b, char** err);
mlx_array mlx_less_equal(mlx_array a, mlx_array b, char** err);
mlx_array mlx_greater(mlx_array a, mlx_array b, char** err);
mlx_array mlx_greater_equal(mlx_array a, mlx_array b, char** err);
mlx_array mlx_logical_and(mlx_array a, mlx_array b, char** err);
mlx_array mlx_logical_or(mlx_array a, mlx_array b, char** err);
mlx_array mlx_logical_not(mlx_array a, char** err);

// int32 [start, stop) with step 1.
mlx_array mlx_arange(int start, int stop, char** err);

// Indices that partially sort `a` along axis: everything before position kth
// is <= the element at kth (unordered). Used for top-k selection.
mlx_array mlx_argpartition(mlx_array a, int kth, int axis, char** err);

// ===========================================================================
// grad.cpp: autodiff through Go functions
// ===========================================================================

// --- Array lists ---
mlx_vector mlx_vector_new(void);
int        mlx_vector_size(mlx_vector v);
mlx_array  mlx_vector_get(mlx_vector v, int i);    // new handle; caller frees
void       mlx_vector_push(mlx_vector v, mlx_array a);
void       mlx_vector_free(mlx_vector v);

// Implemented in Go (grad.go, //export). Called by the bridge whenever MLX
// needs to run a Go-defined function. `inputs` are new handles owned by Go.
// The Go side pushes its outputs onto `out`. Returns 0 on success, non-zero
// with *err set (malloc'd) on failure.
extern int machusCallGoFunc(uintptr_t fn, mlx_array* inputs, int n_inputs,
                            mlx_vector out, char** err);

// Compute the outputs of Go function `fn` and the gradients of its FIRST
// output (must be a scalar) with respect to inputs[argnums[i]].
void mlx_value_and_grad(uintptr_t fn, const mlx_array* inputs, int n_inputs,
                        const int* argnums, int n_argnums,
                        mlx_vector* values_out, mlx_vector* grads_out, char** err);

// ===========================================================================
// io.cpp: safetensors, memory
// ===========================================================================

// Load a .safetensors file. Arrays are lazy: bytes are read on first eval.
mlx_tensor_map mlx_load_safetensors(const char* path, char** err);
int         mlx_tensor_map_size(mlx_tensor_map m);
const char* mlx_tensor_map_name(mlx_tensor_map m, int i);   // valid until free
mlx_array   mlx_tensor_map_array(mlx_tensor_map m, int i);  // new handle
int         mlx_tensor_map_meta_size(mlx_tensor_map m);
const char* mlx_tensor_map_meta_key(mlx_tensor_map m, int i);
const char* mlx_tensor_map_meta_value(mlx_tensor_map m, int i);
void        mlx_tensor_map_free(mlx_tensor_map m);

void mlx_save_safetensors(const char* path,
                          const char** names, const mlx_array* arrays, int n,
                          const char** meta_keys, const char** meta_values, int n_meta,
                          char** err);

// Wait until all queued GPU work has finished. Buffers used by GPU work are
// released only after that work completes, so call this before measuring.
void mlx_synchronize(char** err);

// Memory (bytes). Unified memory: these count MLX buffers, CPU and GPU alike.
uint64_t mlx_active_memory(void);
uint64_t mlx_peak_memory(void);
void     mlx_reset_peak_memory(void);
uint64_t mlx_cache_memory(void);
void     mlx_clear_cache(void);
uint64_t mlx_set_memory_limit(uint64_t bytes);

#ifdef __cplusplus
}
#endif
