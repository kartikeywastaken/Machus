// Private C++ helpers shared by the bridge .cpp files. Never included from Go.
#pragma once

#include "bridge.h"

#include <mlx/mlx.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

// A heap-allocated mx::array behind an opaque C pointer.
inline mlx_array box(mx::array arr) { return new mx::array(std::move(arr)); }
inline mx::array& unbox(mlx_array a) { return *static_cast<mx::array*>(a); }

// Nullable handle -> optional array (for optional arguments like masks).
inline std::optional<mx::array> unboxOpt(mlx_array a) {
    if (!a) return std::nullopt;
    return unbox(a);
}

// The bridge-owned list of arrays behind an mlx_vector.
using ArrayVec = std::vector<mx::array>;
inline ArrayVec& unboxVec(mlx_vector v) { return *static_cast<ArrayVec*>(v); }

inline mx::Shape toShape(const int* shape, int n) {
    mx::Shape s;
    for (int i = 0; i < n; i++) s.push_back(shape[i]);
    return s;
}

inline std::vector<int> toInts(const int* xs, int n) {
    return std::vector<int>(xs, xs + n);
}

inline void setErr(char** err, const char* msg) {
    if (err) *err = strdup(msg);
}

// MLX streams (GPU/CPU work queues) belong to OS threads by default, but Go
// moves goroutines between OS threads freely. ensureThread makes the calling
// thread use Machus's process-wide streams. Defined in bridge.cpp.
void ensureThread();

// Run a block, turning any C++ exception into an error string for Go.
// C++ exceptions must never unwind into Go frames: that aborts the process.
#define GUARD(...)                                \
    try {                                         \
        ensureThread();                           \
        __VA_ARGS__                               \
    } catch (const std::exception& e) {           \
        setErr(err, e.what());                    \
    } catch (...) {                               \
        setErr(err, "unknown MLX error");         \
    }

mx::Dtype toDtype(int code);
int fromDtype(mx::Dtype d);
