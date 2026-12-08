// Autodiff through Go-defined functions.
//
// MLX's value_and_grad wants a C++ function. We hand it a small C++ lambda
// that, when MLX calls it, calls back into Go (machusCallGoFunc) with the
// handle of the Go function to run. Go runs ordinary bridge ops on the inputs;
// MLX records those ops into a graph and differentiates it.
#include "internal.hpp"

#include <string>

// ---------------------------------------------------------------------------
// Array lists
// ---------------------------------------------------------------------------

mlx_vector mlx_vector_new(void) { return new ArrayVec(); }
int mlx_vector_size(mlx_vector v) { return static_cast<int>(unboxVec(v).size()); }
mlx_array mlx_vector_get(mlx_vector v, int i) { return box(unboxVec(v).at(i)); }
void mlx_vector_push(mlx_vector v, mlx_array a) { unboxVec(v).push_back(unbox(a)); }
void mlx_vector_free(mlx_vector v) { delete static_cast<ArrayVec*>(v); }

// ---------------------------------------------------------------------------
// Calling Go from C++
// ---------------------------------------------------------------------------

// Wrap Go function handle `fn` as the C++ function type MLX transforms expect.
static std::function<ArrayVec(const ArrayVec&)> goFunc(uintptr_t fn) {
    return [fn](const ArrayVec& xs) -> ArrayVec {
        std::vector<mlx_array> in;
        in.reserve(xs.size());
        for (const auto& x : xs) in.push_back(box(x));  // Go takes ownership

        ArrayVec out;
        char* cerr = nullptr;
        int rc = machusCallGoFunc(fn, in.data(), static_cast<int>(in.size()), &out, &cerr);
        if (rc != 0) {
            // Safe to throw here: the Go call has fully returned, so this
            // exception only travels through C++ frames up to our GUARD.
            std::string msg = cerr ? cerr : "Go function failed";
            std::free(cerr);
            throw std::runtime_error(msg);
        }
        return out;
    };
}

// ---------------------------------------------------------------------------
// value_and_grad
// ---------------------------------------------------------------------------

void mlx_value_and_grad(uintptr_t fn, const mlx_array* inputs, int n_inputs,
                        const int* argnums, int n_argnums,
                        mlx_vector* values_out, mlx_vector* grads_out, char** err) {
    *values_out = *grads_out = nullptr;
    GUARD(
        ArrayVec in;
        in.reserve(n_inputs);
        for (int i = 0; i < n_inputs; i++) in.push_back(unbox(inputs[i]));

        auto vg = mx::value_and_grad(goFunc(fn), toInts(argnums, n_argnums));
        auto [values, grads] = vg(in);

        *values_out = new ArrayVec(std::move(values));
        *grads_out  = new ArrayVec(std::move(grads));
    )
}
