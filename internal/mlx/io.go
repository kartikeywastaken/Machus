package mlx

/*
#include "bridge.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"sort"
	"unsafe"
)

// LoadSafetensors opens a .safetensors file (the format HuggingFace uses for
// model weights). It returns every tensor by name plus the file's metadata.
//
// Loading is lazy: the file is indexed now, but bytes are only read when a
// tensor is first evaluated. The caller owns the returned arrays.
func LoadSafetensors(path string) (map[string]*Array, map[string]string, error) {
	cp := C.CString(path)
	defer C.free(unsafe.Pointer(cp))

	var err *C.char
	m := C.mlx_load_safetensors(cp, &err)
	if e := takeErr(err); e != nil {
		return nil, nil, fmt.Errorf("load %s: %w", path, e)
	}
	defer C.mlx_tensor_map_free(m)

	n := int(C.mlx_tensor_map_size(m))
	tensors := make(map[string]*Array, n)
	for i := 0; i < n; i++ {
		name := C.GoString(C.mlx_tensor_map_name(m, C.int(i)))
		tensors[name] = wrap(C.mlx_tensor_map_array(m, C.int(i)))
	}
	nm := int(C.mlx_tensor_map_meta_size(m))
	meta := make(map[string]string, nm)
	for i := 0; i < nm; i++ {
		k := C.GoString(C.mlx_tensor_map_meta_key(m, C.int(i)))
		meta[k] = C.GoString(C.mlx_tensor_map_meta_value(m, C.int(i)))
	}
	return tensors, meta, nil
}

// SaveSafetensors writes tensors (evaluating them first) and string metadata.
func SaveSafetensors(path string, tensors map[string]*Array, meta map[string]string) error {
	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	sort.Strings(names) // deterministic order

	cNames := make([]*C.char, len(names))
	arrs := make([]C.mlx_array, len(names))
	for i, k := range names {
		cNames[i] = C.CString(k)
		arrs[i] = tensors[k].handle()
	}
	keys := make([]*C.char, 0, len(meta))
	vals := make([]*C.char, 0, len(meta))
	for k, v := range meta {
		keys = append(keys, C.CString(k))
		vals = append(vals, C.CString(v))
	}
	defer func() {
		for _, p := range append(append(cNames, keys...), vals...) {
			C.free(unsafe.Pointer(p))
		}
	}()

	cp := C.CString(path)
	defer C.free(unsafe.Pointer(cp))

	// These are Go slices holding C pointers (no Go pointers inside), so
	// passing &slice[0] to C is allowed by the cgo pointer rules.
	var err *C.char
	C.mlx_save_safetensors(cp,
		ptrOrNil(cNames), ptrOrNilArr(arrs), C.int(len(arrs)),
		ptrOrNil(keys), ptrOrNil(vals), C.int(len(keys)), &err)
	runtime.KeepAlive(tensors)
	if e := takeErr(err); e != nil {
		return fmt.Errorf("save %s: %w", path, e)
	}
	return nil
}

func ptrOrNil(xs []*C.char) **C.char {
	if len(xs) == 0 {
		return nil
	}
	return &xs[0]
}

func ptrOrNilArr(xs []C.mlx_array) *C.mlx_array {
	if len(xs) == 0 {
		return nil
	}
	return &xs[0]
}

// ---------------------------------------------------------------------------
// Memory (bytes). On Apple Silicon CPU and GPU share one pool, so these
// count all MLX buffers.
// ---------------------------------------------------------------------------

// Synchronize waits for all queued GPU work to finish. GPU buffers are only
// released once the work using them completes, so memory numbers taken right
// after Free can lag; call Synchronize first for an accurate reading.
func Synchronize() {
	var err *C.char
	C.mlx_synchronize(&err)
	check(err)
}

// ActiveMemory is memory held by live arrays right now (see Synchronize).
func ActiveMemory() uint64 { return uint64(C.mlx_active_memory()) }

// PeakMemory is the highest ActiveMemory since start or the last reset.
func PeakMemory() uint64 { return uint64(C.mlx_peak_memory()) }

func ResetPeakMemory() { C.mlx_reset_peak_memory() }

// CacheMemory is freed memory MLX keeps around for reuse.
func CacheMemory() uint64 { return uint64(C.mlx_cache_memory()) }

// ClearCache returns cached memory to the system.
func ClearCache() { C.mlx_clear_cache() }

// SetMemoryLimit caps MLX's memory use and returns the previous limit.
func SetMemoryLimit(bytes uint64) uint64 { return uint64(C.mlx_set_memory_limit(C.uint64_t(bytes))) }
