package model

import (
	"fmt"
	"path/filepath"
	"sort"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// Weights loads a checkpoint's tensors lazily, addressed by canonical name
// (modelio.Checkpoint.Canonical), so family code never deals with layout-
// specific prefixes or shard files.
//
// Loaded arrays are Persisted (they survive Scoped blocks) and are only read
// from disk when first evaluated. Release drops them again; edited weights
// (Set) are never released, since the disk copy no longer matches.
type Weights struct {
	ck     *modelio.Checkpoint
	info   map[string]modelio.TensorInfo
	loaded map[string]*mlx.Array
	edited map[string]bool
}

// NewWeights indexes a checkpoint's tensors by canonical name.
func NewWeights(ck *modelio.Checkpoint) *Weights {
	w := &Weights{
		ck:     ck,
		info:   make(map[string]modelio.TensorInfo, len(ck.Tensors)),
		loaded: map[string]*mlx.Array{},
		edited: map[string]bool{},
	}
	for _, t := range ck.Tensors {
		w.info[ck.Canonical(t.Name)] = t
	}
	return w
}

// Has reports whether the checkpoint contains the tensor.
func (w *Weights) Has(canon string) bool {
	_, ok := w.info[canon]
	return ok
}

// Info returns the tensor's metadata (shape, dtype, file).
func (w *Weights) Info(canon string) (modelio.TensorInfo, bool) {
	t, ok := w.info[canon]
	return t, ok
}

// Load makes the named tensors available, opening each shard file once.
func (w *Weights) Load(canons ...string) error {
	byFile := map[string][]string{}
	for _, c := range canons {
		if _, ok := w.loaded[c]; ok {
			continue
		}
		t, ok := w.info[c]
		if !ok {
			return fmt.Errorf("checkpoint %s has no tensor %q", w.ck.Dir, c)
		}
		byFile[t.File] = append(byFile[t.File], c)
	}
	files := make([]string, 0, len(byFile))
	for f := range byFile {
		files = append(files, f)
	}
	sort.Strings(files)
	for _, f := range files {
		arrays, _, err := mlx.LoadSafetensors(filepath.Join(w.ck.Dir, f))
		if err != nil {
			return err
		}
		want := map[string]string{} // file tensor name -> canonical
		for _, c := range byFile[f] {
			want[w.info[c].Name] = c
		}
		for name, a := range arrays {
			if c, ok := want[name]; ok {
				w.loaded[c] = a.Persist()
			} else {
				a.Free() // lazy handle we don't need; nothing was read
			}
		}
		for name, c := range want {
			if _, ok := w.loaded[c]; !ok {
				return fmt.Errorf("%s: tensor %q missing from %s", w.ck.Dir, name, f)
			}
		}
	}
	return nil
}

// Get returns a loaded tensor, loading it if needed. Panics (*mlx.Error) if
// the checkpoint lacks it; families should check names with Has at load time.
func (w *Weights) Get(canon string) *mlx.Array {
	if a, ok := w.loaded[canon]; ok {
		return a
	}
	if err := w.Load(canon); err != nil {
		panic(&mlx.Error{Msg: err.Error()})
	}
	return w.loaded[canon]
}

// Opt is Get for optional tensors (e.g. biases): nil if absent.
func (w *Weights) Opt(canon string) *mlx.Array {
	if !w.Has(canon) && !w.edited[canon] {
		return nil
	}
	return w.Get(canon)
}

// Set replaces a tensor (same shape and dtype) and pins it in memory.
// The previous array is NOT freed: whoever obtained it (e.g. through
// Model.Weight, to keep the original for undo) still owns it.
func (w *Weights) Set(canon string, a *mlx.Array) error {
	t, ok := w.info[canon]
	if !ok {
		return fmt.Errorf("no tensor %q to replace", canon)
	}
	if got := a.Shape(); !sameInts(got, t.Shape) {
		return fmt.Errorf("SetWeight %s: shape %v, want %v", canon, got, t.Shape)
	}
	if old, ok := w.loaded[canon]; ok && old != a {
		if od, nd := old.DType(), a.DType(); od != nd {
			return fmt.Errorf("SetWeight %s: dtype %v, want %v", canon, nd, od)
		}
	}
	w.loaded[canon] = a.Persist()
	w.edited[canon] = true
	return nil
}

// Release frees the named tensors unless they were edited. They are re-read
// lazily from disk on next use.
func (w *Weights) Release(canons ...string) {
	for _, c := range canons {
		if w.edited[c] {
			continue
		}
		if a, ok := w.loaded[c]; ok {
			a.Free()
			delete(w.loaded, c)
		}
	}
}

// Free releases everything, including edited tensors.
func (w *Weights) Free() {
	for c, a := range w.loaded {
		a.Free()
		delete(w.loaded, c)
	}
	w.edited = map[string]bool{}
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
