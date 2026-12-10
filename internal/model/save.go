package model

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"

	"golang.org/x/sys/unix"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// TensorEdit replaces one tensor when saving: Fn receives the original tensor
// read from disk and returns the new one (same shape and dtype).
type TensorEdit struct {
	Canonical string
	Fn        func(orig *mlx.Array) *mlx.Array
}

// fileDType maps safetensors dtype names to MLX dtypes.
var fileDType = map[string]mlx.DType{"BF16": mlx.BFloat16, "F16": mlx.Float16, "F32": mlx.Float32}

// SaveEdited writes a copy of the checkpoint to outDir with some tensors
// replaced, plus extra files (e.g. a JSON report).
//
// Every file is cloned (APFS copy-on-write: instant, no extra space until
// written) or copied. Then only the edited tensors' bytes are overwritten in
// place: they keep their dtype and shape, so headers and offsets are unchanged
// and every other tensor, including vision and MTP weights, stays byte-for-byte
// identical. Edits are computed from the original weights on disk, one tensor
// at a time, so memory use stays around the size of the largest edited tensor.
//
// The result is written to outDir+".partial" and renamed when complete.
func SaveEdited(ck *modelio.Checkpoint, edits []TensorEdit, outDir string, files map[string][]byte, log func(string, ...any)) error {
	if log == nil {
		log = func(string, ...any) {}
	}
	if abs, _ := filepath.Abs(outDir); abs == mustAbs(ck.Dir) {
		return fmt.Errorf("output folder is the input folder; refusing to overwrite the original")
	}
	if _, err := os.Stat(outDir); err == nil {
		return fmt.Errorf("%s already exists", outDir)
	}
	tmp := outDir + ".partial"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return err
	}

	entries, err := os.ReadDir(ck.Dir)
	if err != nil {
		return err
	}
	for _, e := range entries {
		if !e.Type().IsRegular() {
			continue
		}
		if err := cloneOrCopy(filepath.Join(ck.Dir, e.Name()), filepath.Join(tmp, e.Name())); err != nil {
			return err
		}
	}
	log("copied %d files", len(entries))

	byCanon := map[string]modelio.TensorInfo{}
	for _, t := range ck.Tensors {
		byCanon[ck.Canonical(t.Name)] = t
	}
	byFile := map[string][]TensorEdit{}
	for _, e := range edits {
		t, ok := byCanon[e.Canonical]
		if !ok {
			return fmt.Errorf("tensor %s not in checkpoint", e.Canonical)
		}
		byFile[t.File] = append(byFile[t.File], e)
	}
	shards := make([]string, 0, len(byFile))
	for f := range byFile {
		shards = append(shards, f)
	}
	sort.Strings(shards)

	n := 0
	for _, f := range shards {
		if err := rewriteShard(ck, byCanon, f, byFile[f], tmp); err != nil {
			return err
		}
		n += len(byFile[f])
		log("edited %d tensors in %s", len(byFile[f]), f)
	}

	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(tmp, name), files[name], 0o644); err != nil {
			return err
		}
	}
	if err := os.Rename(tmp, outDir); err != nil {
		return err
	}
	log("saved %s (%d tensors rewritten)", outDir, n)
	return nil
}

func rewriteShard(ck *modelio.Checkpoint, byCanon map[string]modelio.TensorInfo, f string, edits []TensorEdit, tmp string) error {
	h, err := modelio.ReadSafetensorsHeader(filepath.Join(ck.Dir, f))
	if err != nil {
		return err
	}
	src, _, err := mlx.LoadSafetensors(filepath.Join(ck.Dir, f))
	if err != nil {
		return err
	}
	defer func() {
		for _, a := range src {
			a.Free()
		}
	}()
	out, err := os.OpenFile(filepath.Join(tmp, f), os.O_WRONLY, 0)
	if err != nil {
		return err
	}
	for _, e := range edits {
		t := byCanon[e.Canonical]
		orig := src[t.Name]
		want, ok := fileDType[t.DType]
		if orig == nil || !ok || orig.DType() != want {
			out.Close()
			return fmt.Errorf("%s: dtype %s not supported for editing", t.Name, t.DType)
		}
		var b []byte
		if err := mlx.Catch(func() {
			edited := e.Fn(orig)
			b = edited.RawBytes()
			edited.Free()
		}); err != nil {
			out.Close()
			return err
		}
		if int64(len(b)) != t.Bytes() {
			out.Close()
			return fmt.Errorf("%s: edited tensor is %d bytes, slot is %d", t.Name, len(b), t.Bytes())
		}
		if _, err := out.WriteAt(b, h.DataStart+t.Begin); err != nil {
			out.Close()
			return err
		}
		// Free the evaluated original now; the next tensor reads its own bytes.
		orig.Free()
		delete(src, t.Name)
		mlx.ClearCache()
	}
	return out.Close()
}

func mustAbs(p string) string {
	a, _ := filepath.Abs(p)
	return a
}

// cloneOrCopy clones a file (APFS copy-on-write) or falls back to copying.
func cloneOrCopy(src, dst string) error {
	if err := unix.Clonefile(src, dst, 0); err == nil {
		return nil
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}
