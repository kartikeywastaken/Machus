// Core bridge: dtypes, creation, basic math, data extraction, lifecycle.
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>

namespace mxl = mlx::core::linalg;

// ---------------------------------------------------------------------------
// Dtypes
// ---------------------------------------------------------------------------

mx::Dtype toDtype(int code) {
    switch (code) {
        case MLX_FLOAT32:  return mx::float32;
        case MLX_FLOAT16:  return mx::float16;
        case MLX_BFLOAT16: return mx::bfloat16;
        case MLX_INT32:    return mx::int32;
        case MLX_INT64:    return mx::int64;
        case MLX_UINT32:   return mx::uint32;
        case MLX_UINT8:    return mx::uint8;
        case MLX_BOOL:     return mx::bool_;
    }
    throw std::invalid_argument("unsupported dtype code");
}

int fromDtype(mx::Dtype d) {
    if (d == mx::float32)  return MLX_FLOAT32;
    if (d == mx::float16)  return MLX_FLOAT16;
    if (d == mx::bfloat16) return MLX_BFLOAT16;
    if (d == mx::int32)    return MLX_INT32;
    if (d == mx::int64)    return MLX_INT64;
    if (d == mx::uint32)   return MLX_UINT32;
    if (d == mx::uint8)    return MLX_UINT8;
    if (d == mx::bool_)    return MLX_BOOL;
    return -1;
}

int mlx_dtype(mlx_array a) { return fromDtype(unbox(a).dtype()); }

// ---------------------------------------------------------------------------
// Threads, streams and device
// ---------------------------------------------------------------------------
//
// By default an MLX stream belongs to the OS thread that created it, and an
// array records the stream it was made on. Go goroutines hop between OS
// threads, so an array built on thread A and evaluated on thread B fails with
// "There is no Stream(gpu, 0) in current thread".
//
// Fix: create ONE GPU stream and ONE CPU stream usable from any thread, and
// make every thread that enters the bridge use them as its defaults. They are
// "thread unsafe" only in the sense of not being locked internally; the Go
// package is single-goroutine, so they are never used concurrently.

namespace {
std::once_flag g_streams_once;
std::optional<mx::Stream> g_gpu_stream, g_cpu_stream;
std::atomic<bool> g_use_cpu{false};
std::atomic<int> g_generation{0};  // bumped when the device choice changes
thread_local int t_generation = -1;
}  // namespace

void ensureThread() {
    std::call_once(g_streams_once, [] {
        g_gpu_stream = mx::new_thread_unsafe_stream(mx::Device::gpu);
        g_cpu_stream = mx::new_thread_unsafe_stream(mx::Device::cpu);
    });
    int gen = g_generation.load();
    if (t_generation == gen) return;  // this thread is already set up
    mx::set_default_stream(*g_gpu_stream);
    mx::set_default_stream(*g_cpu_stream);
    mx::set_default_device(g_use_cpu.load() ? mx::Device::cpu : mx::Device::gpu);
    t_generation = gen;
}

static void chooseDevice(bool cpu) {
    g_use_cpu = cpu;
    g_generation++;
    ensureThread();
}

void mlx_use_gpu(void) { chooseDevice(false); }
void mlx_use_cpu(void) { chooseDevice(true); }

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

mlx_array mlx_zeros(const int* shape, int ndim, char** err) {
    GUARD(return box(mx::zeros(toShape(shape, ndim), mx::float32));)
    return nullptr;
}

mlx_array mlx_ones(const int* shape, int ndim, char** err) {
    GUARD(return box(mx::ones(toShape(shape, ndim), mx::float32));)
    return nullptr;
}

// Copy n elements of T out of Go memory into a buffer MLX owns. Go may move
// or free its slice after we return, so MLX must not point at it.
template <typename T>
static mx::array ownedCopy(const T* data, const int* shape, int ndim, mx::Dtype dt) {
    int64_t total = 1;
    for (int i = 0; i < ndim; i++) total *= shape[i];
    T* buf = new T[std::max<int64_t>(total, 1)];
    if (total > 0) std::memcpy(buf, data, total * sizeof(T));
    return mx::array(buf, toShape(shape, ndim), dt,
                     [](void* p) { delete[] static_cast<T*>(p); });
}

mlx_array mlx_from_data(const float* data, const int* shape, int ndim, char** err) {
    GUARD(return box(ownedCopy<float>(data, shape, ndim, mx::float32));)
    return nullptr;
}

mlx_array mlx_from_int32(const int32_t* data, const int* shape, int ndim, char** err) {
    GUARD(return box(ownedCopy<int32_t>(data, shape, ndim, mx::int32));)
    return nullptr;
}

mlx_array mlx_scalar(float v, char** err) {
    GUARD(return box(mx::array(v));)
    return nullptr;
}

// ---------------------------------------------------------------------------
// Elementwise binary / matmul
// ---------------------------------------------------------------------------

#define BINARY(name, op)                                         \
    mlx_array name(mlx_array a, mlx_array b, char** err) {       \
        GUARD(return box(op(unbox(a), unbox(b)));)               \
        return nullptr;                                          \
    }

BINARY(mlx_add, mx::add)
BINARY(mlx_subtract, mx::subtract)
BINARY(mlx_multiply, mx::multiply)
BINARY(mlx_divide, mx::divide)
BINARY(mlx_maximum, mx::maximum)
BINARY(mlx_minimum, mx::minimum)
BINARY(mlx_matmul, mx::matmul)

// ---------------------------------------------------------------------------
// Reductions over all elements
// ---------------------------------------------------------------------------

mlx_array mlx_sum(mlx_array a, char** err) {
    GUARD(return box(mx::sum(unbox(a)));)
    return nullptr;
}

mlx_array mlx_mean(mlx_array a, char** err) {
    GUARD(return box(mx::mean(unbox(a)));)
    return nullptr;
}

mlx_array mlx_norm_l2(mlx_array a, char** err) {
    GUARD(
        auto& x = unbox(a);
        return box(mx::sqrt(mx::sum(mx::square(x))));
    )
    return nullptr;
}

mlx_array mlx_normalize(mlx_array a, char** err) {
    GUARD(
        auto& x = unbox(a);
        return box(mx::divide(x, mx::sqrt(mx::sum(mx::square(x)))));
    )
    return nullptr;
}

// ---------------------------------------------------------------------------
// Layout / dtype
// ---------------------------------------------------------------------------

mlx_array mlx_transpose(mlx_array a, char** err) {
    GUARD(return box(mx::transpose(unbox(a)));)
    return nullptr;
}

mlx_array mlx_astype(mlx_array a, int dtype, char** err) {
    GUARD(return box(mx::astype(unbox(a), toDtype(dtype)));)
    return nullptr;
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

void mlx_svd(mlx_array a, mlx_array* u_out, mlx_array* s_out, mlx_array* vt_out, char** err) {
    *u_out = *s_out = *vt_out = nullptr;
    GUARD(
        // MLX only implements SVD on CPU; asking the GPU throws.
        auto r = mxl::svd(unbox(a), /*compute_uv=*/true, mx::Device::cpu);
        *u_out  = box(r[0]);
        *s_out  = box(r[1]);
        *vt_out = box(r[2]);
    )
}

mlx_array mlx_outer(mlx_array a, mlx_array b, char** err) {
    GUARD(
        auto ar = mx::reshape(unbox(a), {-1, 1});
        auto br = mx::reshape(unbox(b), {1, -1});
        return box(mx::matmul(ar, br));
    )
    return nullptr;
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

int mlx_ndim(mlx_array a) { return static_cast<int>(unbox(a).ndim()); }

void mlx_shape(mlx_array a, int* out) {
    const auto& s = unbox(a).shape();
    for (size_t i = 0; i < s.size(); i++) out[i] = s[i];
}

int64_t mlx_size(mlx_array a) { return static_cast<int64_t>(unbox(a).size()); }

// ---------------------------------------------------------------------------
// Data extraction
// ---------------------------------------------------------------------------

// An MLX array's raw buffer is NOT always "the numbers in order":
//  - transposes/slices are views with strides over someone else's buffer
//  - zeros/ones may be one value broadcast to the full shape
//  - weights are usually bf16, token ids int32/uint32
// So: cast, force a fresh row-major copy, then read.
template <typename T>
static void copyOut(mlx_array a, T* out, mx::Dtype dt) {
    auto c = mx::contiguous(mx::astype(unbox(a), dt));
    mx::eval(c);
    if (c.size() > 0) std::memcpy(out, c.data<T>(), c.size() * sizeof(T));
}

void mlx_copy_data(mlx_array a, float* out, char** err) {
    GUARD(copyOut<float>(a, out, mx::float32);)
}

void mlx_copy_int32(mlx_array a, int32_t* out, char** err) {
    GUARD(copyOut<int32_t>(a, out, mx::int32);)
}

int64_t mlx_nbytes(mlx_array a) {
    auto& x = unbox(a);
    return static_cast<int64_t>(x.size() * x.itemsize());
}

void mlx_copy_raw(mlx_array a, void* out, int64_t nbytes, char** err) {
    GUARD(
        auto c = mx::contiguous(unbox(a));
        mx::eval(c);
        int64_t have = static_cast<int64_t>(c.size() * c.itemsize());
        if (have != nbytes) throw std::invalid_argument("copy_raw: byte count mismatch");
        if (nbytes > 0) std::memcpy(out, c.data<uint8_t>(), nbytes);
    )
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

void mlx_eval(mlx_array a, char** err) {
    GUARD(mx::eval(unbox(a));)
}

// Evaluating several outputs together lets MLX share work between them
// (e.g. a loss and its gradients come from one graph).
void mlx_eval_many(const mlx_array* arrays, int n, char** err) {
    GUARD(
        std::vector<mx::array> xs;
        xs.reserve(n);
        for (int i = 0; i < n; i++) xs.push_back(unbox(arrays[i]));
        mx::eval(xs);
    )
}

void mlx_free(mlx_array a) { delete static_cast<mx::array*>(a); }
