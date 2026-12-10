#include "internal.hpp"
#include "ext_qwen35.h"

#include <mlx/compile.h>
#include <mlx/fast.h>

#include <cstdlib>
#include <string>

mlx_array mlx_qwen35_softplus(mlx_array x, char** err) {
    GUARD(
        const auto& a = unbox(x);
        return box(mx::logaddexp(a, mx::array(0.0f, a.dtype())));
    )
    return nullptr;
}

static const std::function<std::vector<mx::array>(const std::vector<mx::array>&)>&
qwen35ComputeGFunction() {
    static const auto fn = mx::compile(
        [](const std::vector<mx::array>& xs) {
            auto a = xs[1] + xs[2];
            auto zero = mx::array(0.0f, a.dtype());
            auto decay = mx::exp(-mx::exp(mx::astype(xs[0], mx::float32)) *
                                 mx::logaddexp(a, zero));
            return std::vector<mx::array>{decay};
        },
        /*shapeless=*/true);
    return fn;
}

mlx_array mlx_qwen35_compute_g(mlx_array a_log, mlx_array a, mlx_array dt_bias, char** err) {
    GUARD(
        auto result = qwen35ComputeGFunction()({unbox(a_log), unbox(a), unbox(dt_bias)});
        if (result.size() != 1)
            throw std::runtime_error("compiled Qwen3.5 compute_g returned an unexpected result count");
        return box(result[0]);
    )
    return nullptr;
}

mlx_array mlx_qwen35_repeat_interleave(mlx_array x, int repeats, int axis, char** err) {
    GUARD(
        const auto& a = unbox(x);
        if (repeats < 1) throw std::invalid_argument("repeat count must be positive");
        if (axis < 0) axis += static_cast<int>(a.ndim());
        if (axis < 0 || axis >= static_cast<int>(a.ndim()))
            throw std::invalid_argument("repeat axis out of range");
        return box(mx::repeat(a, repeats, axis));
    )
    return nullptr;
}

mlx_array mlx_qwen35_depthwise_conv1d(mlx_array x, mlx_array weight, char** err) {
    GUARD(
        const auto& input = unbox(x);
        const auto& stored_weight = unbox(weight);
        if (input.ndim() != 3 || stored_weight.ndim() != 3)
            throw std::invalid_argument("Qwen3.5 depthwise conv expects x [B,S,C] and weight [C,K,1] or [C,1,K]");

        const auto& xs = input.shape();
        const auto& ws = stored_weight.shape();
        const int channels = xs[2];
        if (ws[0] != channels)
            throw std::invalid_argument("Qwen3.5 depthwise conv weight channels do not match input");

        std::optional<mx::array> conv_weight;
        if (ws[2] == 1) {
            conv_weight = stored_weight;
        } else if (ws[1] == 1) {
            conv_weight = mx::transpose(stored_weight, {0, 2, 1});
        } else {
            throw std::invalid_argument("Qwen3.5 depthwise conv weight must have a singleton input-channel axis");
        }
        if (xs[1] < conv_weight->shape()[1])
            throw std::invalid_argument("Qwen3.5 depthwise conv input is shorter than its kernel");

        return box(mx::conv1d(input, *conv_weight, /*stride=*/1, /*padding=*/0,
                              /*dilation=*/1, /*groups=*/channels));
    )
    return nullptr;
}

void mlx_qwen35_gated_delta_update(mlx_array q, mlx_array k, mlx_array v,
                                   mlx_array g, mlx_array beta,
                                   mlx_array state, mlx_array mask,
                                   mlx_array* out, mlx_array* final_state,
                                   char** err) {
    *out = nullptr;
    *final_state = nullptr;
    GUARD(
        const auto output_dtype = unbox(q).dtype();
        auto q32 = mx::astype(unbox(q), mx::float32);
        auto k32 = mx::astype(unbox(k), mx::float32);
        auto v32 = mx::astype(unbox(v), mx::float32);
        auto g32 = mx::astype(unbox(g), mx::float32);
        auto beta32 = mx::astype(unbox(beta), mx::float32);
        auto state32 = unboxOpt(state);
        if (state32 && state32->dtype() != mx::float32)
            state32 = mx::astype(*state32, mx::float32);
        auto result = mx::fast::gated_delta_update(
            q32, k32, v32, g32, beta32, state32, unboxOpt(mask));
        if (result.size() != 2)
            throw std::runtime_error("MLX gated_delta_update returned an unexpected result count");
        *out = box(mx::astype(result[0], output_dtype));
        *final_state = box(result[1]);
    )
}

mlx_array mlx_qwen35_retain(mlx_array x, char** err) {
    GUARD(return box(unbox(x));)
    return nullptr;
}

// ---------------------------------------------------------------------------
// mlx-lm's gated-delta Metal kernels (mlx_lm/models/gated_delta.py, MIT,
// Copyright © 2023 Apple Inc.), ported verbatim so Machus's Qwen3.5 rounds
// exactly like mlx-lm. MLX's built-in fast::gated_delta_update computes the
// same recurrence but sums in a different order, which changes bf16 results
// by one step at some positions.
//
// One GPU thread group handles one (batch, value head); each SIMD group of 32
// lanes owns one row of the [Dv, Dk] state (generic kernel) or eight rows with
// 4 lanes each (packed kernel, Dk = 128). Per token: decay the state by g,
// read the memory for k, write the beta-scaled correction, read out with q.
// ---------------------------------------------------------------------------

static std::string gdnGenericSource(bool hasMask) {
    std::string s = R"(
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        // g: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          if (MASK_SOURCE) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * g_[hv_idx];
              kv_mem += state[i] * k_[s_idx];
            }
            kv_mem = simd_sum(kv_mem);

            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {
              y[dv_idx] = static_cast<InT>(out);
            }
          } else {
            y[dv_idx] = static_cast<InT>(0);
          }
          // Increment data pointers to next time step
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    )";
    const std::string key = "MASK_SOURCE";
    s.replace(s.find(key), key.size(), hasMask ? "mask[b_idx * T + t]" : "true");
    return s;
}

static const char* gdnPackedSource = R"(
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          // Partials mirror the generic kernel: each 4-element chain is one
          // original lane's sequential accumulation.
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          // Butterfly levels xor 1,2,4 stay inside this lane (commutative
          // pairwise tree); levels xor 8,16 become the row-group shuffles.
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
)";

static mx::fast::CustomKernelFunction& gdnKernel(int which) {
    static const std::vector<std::string> outs = {"y", "state_out"};
    static auto generic = mx::fast::metal_kernel(
        "gated_delta_step", {"q", "k", "v", "g", "beta", "state_in", "T"}, outs, gdnGenericSource(false));
    static auto masked = mx::fast::metal_kernel(
        "gated_delta_step_mask", {"q", "k", "v", "g", "beta", "state_in", "T", "mask"}, outs, gdnGenericSource(true));
    static auto packed = mx::fast::metal_kernel(
        "gated_delta_step_packed_btree", {"q", "k", "v", "g", "beta", "state_in", "T"}, outs, gdnPackedSource);
    return which == 0 ? generic : which == 1 ? masked : packed;
}

// mlx_qwen35_gated_delta_kernel is mlx-lm's gated_delta_kernel: q, k
// [B,T,Hk,Dk], v [B,T,Hv,Dv], g and beta [B,T,Hv], state [B,Hv,Dv,Dk]
// (float32), optional bool mask [B,T]. Returns y [B,T,Hv,Dv] in q's dtype and
// the final state. Same kernel choice as mlx-lm, including MLX_GDN_PACKED=0.
void mlx_qwen35_gated_delta_kernel(mlx_array q, mlx_array k, mlx_array v,
                                   mlx_array g, mlx_array beta,
                                   mlx_array state, mlx_array mask,
                                   mlx_array* out, mlx_array* final_state,
                                   char** err) {
    *out = nullptr;
    *final_state = nullptr;
    GUARD(
        const auto& qa = unbox(q);
        const auto& ka = unbox(k);
        const auto& va = unbox(v);
        const auto& ga = unbox(g);
        const auto& sa = unbox(state);
        if (ka.ndim() != 4 || va.ndim() != 4 || ga.ndim() != 3 || sa.ndim() != 4)
            throw std::invalid_argument("gated delta kernel: want q,k,v rank 4, g rank 3 (scalar gate), state rank 4");
        const int B = ka.shape(0), T = ka.shape(1), Hk = ka.shape(2), Dk = ka.shape(3);
        const int Hv = va.shape(2), Dv = va.shape(3);
        if (Dk < 32 || Dk % 32 != 0)
            throw std::invalid_argument("gated delta kernel: key head size must be a multiple of 32");
        auto maskOpt = unboxOpt(mask);
        const char* env = std::getenv("MLX_GDN_PACKED");
        bool packedOK = !(env && std::string(env) == "0");
        bool packed = !maskOpt && Dk == 128 && Dv % 8 == 0 &&
                      ga.dtype() == mx::float32 && sa.dtype() == mx::float32 && packedOK;
        std::vector<mx::array> inputs = {qa, ka, va, ga, unbox(beta), sa, mx::array(T)};
        int which = 0;
        std::tuple<int, int, int> grid{32, Dv, B * Hv}, group{32, 4, 1};
        if (packed) {
            which = 2;
            grid = {32, Dv / 8, B * Hv};
            group = {32, 2, 1};
        } else if (maskOpt) {
            which = 1;
            inputs.push_back(*maskOpt);
        }
        auto res = gdnKernel(which)(
            inputs,
            {mx::Shape{B, T, Hv, Dv}, sa.shape()},
            {qa.dtype(), sa.dtype()},
            grid, group,
            {{"InT", qa.dtype()}, {"StT", sa.dtype()}, {"Dk", Dk}, {"Dv", Dv}, {"Hk", Hk}, {"Hv", Hv}},
            std::nullopt, false, {});
        *out = box(res[0]);
        *final_state = box(res[1]);
    )
}
