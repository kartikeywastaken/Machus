// Shape, indexing, axis reductions, nonlinearities and fused transformer ops.
#include "internal.hpp"

#include <string>

// ---------------------------------------------------------------------------
// Unary elementwise
// ---------------------------------------------------------------------------

#define UNARY(name, op)                                  \
    mlx_array name(mlx_array a, char** err) {            \
        GUARD(return box(op(unbox(a)));)                 \
        return nullptr;                                  \
    }

UNARY(mlx_negative, mx::negative)
UNARY(mlx_exp, mx::exp)
UNARY(mlx_log, mx::log)
UNARY(mlx_sqrt, mx::sqrt)
UNARY(mlx_rsqrt, mx::rsqrt)
UNARY(mlx_square, mx::square)
UNARY(mlx_abs, mx::abs)
UNARY(mlx_sigmoid, mx::sigmoid)
// Treat the input as a constant during autodiff (no gradient flows through).
UNARY(mlx_stop_gradient, mx::stop_gradient)

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

mlx_array mlx_reshape(mlx_array a, const int* shape, int ndim, char** err) {
    GUARD(return box(mx::reshape(unbox(a), toShape(shape, ndim)));)
    return nullptr;
}

mlx_array mlx_transpose_axes(mlx_array a, const int* axes, int n, char** err) {
    GUARD(return box(mx::transpose(unbox(a), toInts(axes, n)));)
    return nullptr;
}

mlx_array mlx_expand_dims(mlx_array a, int axis, char** err) {
    GUARD(return box(mx::expand_dims(unbox(a), axis));)
    return nullptr;
}

mlx_array mlx_squeeze(mlx_array a, int axis, char** err) {
    GUARD(return box(mx::squeeze(unbox(a), axis));)
    return nullptr;
}

mlx_array mlx_slice(mlx_array a, const int* start, const int* stop, const int* strides,
                    int ndim, char** err) {
    GUARD(return box(mx::slice(unbox(a), toShape(start, ndim), toShape(stop, ndim),
                               toShape(strides, ndim)));)
    return nullptr;
}

mlx_array mlx_concatenate(const mlx_array* arrays, int n, int axis, char** err) {
    GUARD(
        std::vector<mx::array> xs;
        xs.reserve(n);
        for (int i = 0; i < n; i++) xs.push_back(unbox(arrays[i]));
        return box(mx::concatenate(xs, axis));
    )
    return nullptr;
}

// ---------------------------------------------------------------------------
// Indexing
// ---------------------------------------------------------------------------

mlx_array mlx_take(mlx_array a, mlx_array indices, int axis, char** err) {
    GUARD(return box(mx::take(unbox(a), unbox(indices), axis));)
    return nullptr;
}

mlx_array mlx_take_along_axis(mlx_array a, mlx_array indices, int axis, char** err) {
    GUARD(return box(mx::take_along_axis(unbox(a), unbox(indices), axis));)
    return nullptr;
}

mlx_array mlx_where(mlx_array cond, mlx_array x, mlx_array y, char** err) {
    GUARD(return box(mx::where(unbox(cond), unbox(x), unbox(y)));)
    return nullptr;
}

// ---------------------------------------------------------------------------
// Reductions along axes
// ---------------------------------------------------------------------------

#define REDUCE_AXES(name, op)                                                       \
    mlx_array name(mlx_array a, const int* axes, int n, int keepdims, char** err) { \
        GUARD(return box(op(unbox(a), toInts(axes, n), keepdims != 0));)            \
        return nullptr;                                                             \
    }

REDUCE_AXES(mlx_sum_axes, mx::sum)
REDUCE_AXES(mlx_mean_axes, mx::mean)
REDUCE_AXES(mlx_max_axes, mx::max)
REDUCE_AXES(mlx_logsumexp_axes, mx::logsumexp)

mlx_array mlx_argmax_axis(mlx_array a, int axis, int keepdims, char** err) {
    GUARD(return box(mx::argmax(unbox(a), axis, keepdims != 0));)
    return nullptr;
}

mlx_array mlx_softmax_axes(mlx_array a, const int* axes, int n, int precise, char** err) {
    GUARD(return box(mx::softmax(unbox(a), toInts(axes, n), precise != 0));)
    return nullptr;
}

// ---------------------------------------------------------------------------
// Fused transformer ops
// ---------------------------------------------------------------------------

mlx_array mlx_rms_norm(mlx_array x, mlx_array weight, float eps, char** err) {
    GUARD(return box(mx::fast::rms_norm(unbox(x), unboxOpt(weight), eps));)
    return nullptr;
}

mlx_array mlx_rope(mlx_array x, int dims, int traditional, float base, float scale,
                   int offset, char** err) {
    GUARD(return box(mx::fast::rope(unbox(x), dims, traditional != 0, base, scale, offset));)
    return nullptr;
}

mlx_array mlx_rope_ex(mlx_array x, int dims, int traditional, float base, float scale,
                      mlx_array offsets, mlx_array freqs, char** err) {
    GUARD(
        std::optional<float> b = std::nullopt;
        if (!freqs) b = base;
        return box(mx::fast::rope(unbox(x), dims, traditional != 0, b, scale,
                                  unbox(offsets), unboxOpt(freqs)));
    )
    return nullptr;
}

#define CMP(name, op)                                            \
    mlx_array name(mlx_array a, mlx_array b, char** err) {       \
        GUARD(return box(op(unbox(a), unbox(b)));)               \
        return nullptr;                                          \
    }

CMP(mlx_equal, mx::equal)
CMP(mlx_less, mx::less)
CMP(mlx_less_equal, mx::less_equal)
CMP(mlx_greater, mx::greater)
CMP(mlx_greater_equal, mx::greater_equal)
CMP(mlx_logical_and, mx::logical_and)
CMP(mlx_logical_or, mx::logical_or)

mlx_array mlx_logical_not(mlx_array a, char** err) {
    GUARD(return box(mx::logical_not(unbox(a)));)
    return nullptr;
}

mlx_array mlx_argpartition(mlx_array a, int kth, int axis, char** err) {
    GUARD(return box(mx::argpartition(unbox(a), kth, axis));)
    return nullptr;
}

mlx_array mlx_arange(int start, int stop, char** err) {
    GUARD(return box(mx::arange(start, stop, 1, mx::int32));)
    return nullptr;
}

mlx_array mlx_sdpa(mlx_array q, mlx_array k, mlx_array v, float scale,
                   const char* mask_mode, mlx_array mask, char** err) {
    GUARD(
        return box(mx::fast::scaled_dot_product_attention(
            unbox(q), unbox(k), unbox(v), scale,
            std::string(mask_mode ? mask_mode : ""), unboxOpt(mask)));
    )
    return nullptr;
}
