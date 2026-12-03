#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to an mlx::array on the heap
typedef void* mlx_array;

// --- Device ---
void mlx_use_gpu(void);
void mlx_use_cpu(void);

// --- Creation ---
mlx_array mlx_zeros(const int* shape, int ndim);
mlx_array mlx_ones(const int* shape, int ndim);
mlx_array mlx_from_data(const float* data, const int* shape, int ndim);

// --- Basic ops ---
mlx_array mlx_add(mlx_array a, mlx_array b);
mlx_array mlx_subtract(mlx_array a, mlx_array b);
mlx_array mlx_multiply(mlx_array a, mlx_array b);
mlx_array mlx_matmul(mlx_array a, mlx_array b);

// --- Reduction / normalization ---
mlx_array mlx_sum(mlx_array a);
mlx_array mlx_mean(mlx_array a);
mlx_array mlx_norm_l2(mlx_array a);       // scalar L2 norm of flattened array
mlx_array mlx_normalize(mlx_array a);     // divide vector by its L2 norm

// --- Linear algebra (needed for refusal direction) ---
// SVD: returns U, S, Vt packed into 3-slot array; caller owns all three
void mlx_svd(mlx_array a, mlx_array* u_out, mlx_array* s_out, mlx_array* vt_out);

// outer product: a (N,) x b (M,) -> (N, M)
mlx_array mlx_outer(mlx_array a, mlx_array b);

// --- Shape ---
int  mlx_ndim(mlx_array a);
void mlx_shape(mlx_array a, int* out);   // caller allocates out[ndim]
int  mlx_size(mlx_array a);              // total elements

// --- Data extraction ---
// Forces evaluation then copies data into caller-provided buffer of size mlx_size(a)
void mlx_copy_data(mlx_array a, float* out);

// --- Lifecycle ---
void mlx_eval(mlx_array a);
void mlx_free(mlx_array a);

#ifdef __cplusplus
}
#endif
