#include "bridge.h"

#include <mlx/mlx.h>
#include <algorithm>

namespace mx  = mlx::core;
namespace mxl = mlx::core::linalg;

static inline mlx_array box(mx::array arr) {
    return new mx::array(std::move(arr));
}

static inline mx::array& unbox(mlx_array a) {
    return *static_cast<mx::array*>(a);
}

// Build an mx::Shape from a plain C int array
static mx::Shape toShape(const int* shape, int ndim) {
    mx::Shape s;
    for (int i = 0; i < ndim; i++) s.push_back(shape[i]);
    return s;
}

// --- Device ---

void mlx_use_gpu(void) {
    mx::set_default_device(mx::Device::gpu);
}

void mlx_use_cpu(void) {
    mx::set_default_device(mx::Device::cpu);
}

// --- Creation ---

mlx_array mlx_zeros(const int* shape, int ndim) {
    return box(mx::zeros(toShape(shape, ndim), mx::float32));
}

mlx_array mlx_ones(const int* shape, int ndim) {
    return box(mx::ones(toShape(shape, ndim), mx::float32));
}

mlx_array mlx_from_data(const float* data, const int* shape, int ndim) {
    auto s = toShape(shape, ndim);
    int total = 1;
    for (int i = 0; i < ndim; i++) total *= shape[i];

    // Copy into heap buffer; pass a deleter so MLX owns the memory
    float* buf = new float[total];
    std::copy(data, data + total, buf);
    return box(mx::array(
        buf, s, mx::float32,
        [](void* ptr) { delete[] static_cast<float*>(ptr); }
    ));
}

// --- Basic ops ---

mlx_array mlx_add(mlx_array a, mlx_array b) {
    return box(mx::add(unbox(a), unbox(b)));
}

mlx_array mlx_subtract(mlx_array a, mlx_array b) {
    return box(mx::subtract(unbox(a), unbox(b)));
}

mlx_array mlx_multiply(mlx_array a, mlx_array b) {
    return box(mx::multiply(unbox(a), unbox(b)));
}

mlx_array mlx_matmul(mlx_array a, mlx_array b) {
    return box(mx::matmul(unbox(a), unbox(b)));
}

// --- Reduction / normalization ---

mlx_array mlx_sum(mlx_array a) {
    return box(mx::sum(unbox(a)));
}

mlx_array mlx_mean(mlx_array a) {
    return box(mx::mean(unbox(a)));
}

mlx_array mlx_norm_l2(mlx_array a) {
    // ||x||_2 = sqrt(sum(x^2))
    auto sq = mx::multiply(unbox(a), unbox(a));
    auto s  = mx::sum(sq);
    return box(mx::sqrt(s));
}

mlx_array mlx_normalize(mlx_array a) {
    // x / ||x||_2
    auto sq   = mx::multiply(unbox(a), unbox(a));
    auto s    = mx::sum(sq);
    auto norm = mx::sqrt(s);
    return box(mx::divide(unbox(a), norm));
}

// --- Linear algebra ---

void mlx_svd(mlx_array a, mlx_array* u_out, mlx_array* s_out, mlx_array* vt_out) {
    // SVD is CPU-only in MLX; pass the CPU device explicitly
    auto result = mxl::svd(unbox(a), /*compute_uv=*/true, mx::Device::cpu);
    *u_out  = box(result[0]);
    *s_out  = box(result[1]);
    *vt_out = box(result[2]);
}

mlx_array mlx_outer(mlx_array a, mlx_array b) {
    // outer(a, b) = a.reshape(-1,1) @ b.reshape(1,-1)
    auto& av = unbox(a);
    auto& bv = unbox(b);
    int n = av.size();
    int m = bv.size();
    auto ar = mx::reshape(av, {n, 1});
    auto br = mx::reshape(bv, {1, m});
    return box(mx::matmul(ar, br));
}

// --- Shape ---

int mlx_ndim(mlx_array a) {
    return static_cast<int>(unbox(a).ndim());
}

void mlx_shape(mlx_array a, int* out) {
    const auto& s = unbox(a).shape();
    for (size_t i = 0; i < s.size(); i++) {
        out[i] = s[i];
    }
}

int mlx_size(mlx_array a) {
    return static_cast<int>(unbox(a).size());
}

// --- Data extraction ---

void mlx_copy_data(mlx_array a, float* out) {
    mx::eval(unbox(a));
    const float* src = unbox(a).data<float>();
    int n = static_cast<int>(unbox(a).size());
    for (int i = 0; i < n; i++) {
        out[i] = src[i];
    }
}

// --- Lifecycle ---

void mlx_eval(mlx_array a) {
    mx::eval(unbox(a));
}

void mlx_free(mlx_array a) {
    if (a) delete static_cast<mx::array*>(a);
}
