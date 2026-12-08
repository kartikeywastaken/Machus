// Safetensors load/save and memory statistics.
#include "internal.hpp"

#include <string>
#include <unordered_map>
#include <utility>

// A loaded file, flattened into parallel vectors so C can index it.
struct TensorMap {
    std::vector<std::string> names;
    ArrayVec arrays;
    std::vector<std::pair<std::string, std::string>> meta;
};

static TensorMap& unboxMap(mlx_tensor_map m) { return *static_cast<TensorMap*>(m); }

mlx_tensor_map mlx_load_safetensors(const char* path, char** err) {
    GUARD(
        // Loading is a CPU operation in MLX; the arrays it returns are lazy
        // and can be used on the GPU afterwards (unified memory, no copy).
        auto [tensors, metadata] = mx::load_safetensors(std::string(path), mx::Device::cpu);
        auto* m = new TensorMap();
        m->names.reserve(tensors.size());
        m->arrays.reserve(tensors.size());
        for (auto& [name, arr] : tensors) {
            m->names.push_back(name);
            m->arrays.push_back(arr);
        }
        for (auto& [k, v] : metadata) m->meta.emplace_back(k, v);
        return m;
    )
    return nullptr;
}

int mlx_tensor_map_size(mlx_tensor_map m) { return static_cast<int>(unboxMap(m).names.size()); }
const char* mlx_tensor_map_name(mlx_tensor_map m, int i) { return unboxMap(m).names.at(i).c_str(); }
mlx_array mlx_tensor_map_array(mlx_tensor_map m, int i) { return box(unboxMap(m).arrays.at(i)); }
int mlx_tensor_map_meta_size(mlx_tensor_map m) { return static_cast<int>(unboxMap(m).meta.size()); }
const char* mlx_tensor_map_meta_key(mlx_tensor_map m, int i) { return unboxMap(m).meta.at(i).first.c_str(); }
const char* mlx_tensor_map_meta_value(mlx_tensor_map m, int i) { return unboxMap(m).meta.at(i).second.c_str(); }
void mlx_tensor_map_free(mlx_tensor_map m) { delete static_cast<TensorMap*>(m); }

void mlx_save_safetensors(const char* path,
                          const char** names, const mlx_array* arrays, int n,
                          const char** meta_keys, const char** meta_values, int n_meta,
                          char** err) {
    GUARD(
        std::unordered_map<std::string, mx::array> tensors;
        for (int i = 0; i < n; i++) tensors.insert_or_assign(names[i], unbox(arrays[i]));
        std::unordered_map<std::string, std::string> meta;
        for (int i = 0; i < n_meta; i++) meta[meta_keys[i]] = meta_values[i];
        mx::save_safetensors(std::string(path), std::move(tensors), std::move(meta));
    )
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

void mlx_synchronize(char** err) {
    GUARD(mx::synchronize();)
}

uint64_t mlx_active_memory(void) { return mx::get_active_memory(); }
uint64_t mlx_peak_memory(void) { return mx::get_peak_memory(); }
void mlx_reset_peak_memory(void) { mx::reset_peak_memory(); }
uint64_t mlx_cache_memory(void) { return mx::get_cache_memory(); }
void mlx_clear_cache(void) { mx::clear_cache(); }
uint64_t mlx_set_memory_limit(uint64_t bytes) { return mx::set_memory_limit(bytes); }
