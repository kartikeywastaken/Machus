package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// runDiff compares two checkpoints of the same model tensor by tensor and
// reports which ones changed. Use it to verify an abliteration touched only
// the matrices it should (and to see what other tools changed).
func runDiff(args []string) error {
	fs := flag.NewFlagSet("diff", flag.ContinueOnError)
	all := fs.Bool("all", false, "list every changed tensor instead of a per-kind summary")
	fs.Usage = func() { fmt.Fprintln(os.Stderr, "usage: machus diff [-all] <model-A> <model-B>") }
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("expected two model folders")
	}
	a, err := modelio.Open(fs.Arg(0))
	if err != nil {
		return err
	}
	b, err := modelio.Open(fs.Arg(1))
	if err != nil {
		return err
	}

	// Match tensors by layout-independent name.
	bByCanon := map[string]modelio.TensorInfo{}
	for _, t := range b.Tensors {
		bByCanon[b.Canonical(t.Name)] = t
	}
	writerKind := map[string]modelio.WriterKind{}
	for _, w := range a.Writers() {
		writerKind[a.Canonical(w.Tensor)] = w.Kind
	}

	ld := newLazyLoader()
	defer ld.close()

	type result struct {
		canon   string
		kind    string
		relDiff float64 // ‖A−B‖ / ‖A‖
		maxDiff float32
		note    string
		changed bool
	}
	var results []result
	var onlyA []string
	for _, ta := range a.Tensors {
		canon := a.Canonical(ta.Name)
		tb, ok := bByCanon[canon]
		if !ok {
			onlyA = append(onlyA, canon)
			continue
		}
		delete(bByCanon, canon)
		kind := string(writerKind[canon])
		if kind == "" {
			kind = "other"
		}
		r := result{canon: canon, kind: kind}
		switch {
		case !sameShape(ta.Shape, tb.Shape):
			r.note = fmt.Sprintf("layout differs %v vs %v (format convention), not compared", ta.Shape, tb.Shape)
		default:
			r.relDiff, r.maxDiff, err = ld.compare(a, ta, b, tb)
			if err != nil {
				return err
			}
			r.changed = r.maxDiff > 0
		}
		results = append(results, r)
	}
	var onlyB []string
	for canon := range bByCanon {
		onlyB = append(onlyB, canon)
	}
	sort.Strings(onlyB)

	// Report.
	fmt.Printf("A: %s (%s layout)\nB: %s (%s layout)\n\n", a.Dir, a.Format, b.Dir, b.Format)
	type agg struct {
		total, changed int
		maxRel         float64
	}
	byKind := map[string]*agg{}
	var kinds []string
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	if *all {
		fmt.Fprintln(w, "tensor\tkind\t‖A−B‖/‖A‖\tmax |A−B|")
	}
	var notes []string
	for _, r := range results {
		g := byKind[r.kind]
		if g == nil {
			g = &agg{}
			byKind[r.kind] = g
			kinds = append(kinds, r.kind)
		}
		g.total++
		if r.note != "" {
			notes = append(notes, r.canon+": "+r.note)
			continue
		}
		if r.changed {
			g.changed++
			g.maxRel = math.Max(g.maxRel, r.relDiff)
			if *all {
				fmt.Fprintf(w, "%s\t%s\t%.2e\t%.3g\n", r.canon, r.kind, r.relDiff, r.maxDiff)
			}
		}
	}
	w.Flush()
	if *all {
		fmt.Println()
	}

	sort.Strings(kinds)
	fmt.Println("Changed tensors by kind")
	w = tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "  kind\tchanged\tlargest ‖A−B‖/‖A‖")
	for _, k := range kinds {
		g := byKind[k]
		fmt.Fprintf(w, "  %s\t%d of %d\t%.2e\n", k, g.changed, g.total, g.maxRel)
	}
	w.Flush()

	if len(notes) > 0 {
		fmt.Printf("\nNot compared (%d):\n", len(notes))
		for _, n := range notes {
			fmt.Println("  " + n)
		}
	}
	if len(onlyA) > 0 {
		fmt.Printf("\nOnly in A: %d tensors (%s)\n", len(onlyA), summarize(onlyA))
	}
	if len(onlyB) > 0 {
		fmt.Printf("\nOnly in B: %d tensors (%s)\n", len(onlyB), summarize(onlyB))
	}
	return nil
}

func sameShape(a, b []int) bool {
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

// summarize shows the distinct first name components, e.g. "mtp, model.visual".
func summarize(names []string) string {
	set := map[string]bool{}
	for _, n := range names {
		parts := strings.SplitN(n, ".", 3)
		key := parts[0]
		if len(parts) > 1 && (parts[0] == "model" || parts[0] == "language_model") {
			key += "." + parts[1]
		}
		set[key] = true
	}
	keys := make([]string, 0, len(set))
	for k := range set {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

// lazyLoader opens each shard once (MLX loads lazily: bytes are only read
// for tensors we actually evaluate).
type lazyLoader struct {
	shards map[string]map[string]*mlx.Array
}

func newLazyLoader() *lazyLoader { return &lazyLoader{shards: map[string]map[string]*mlx.Array{}} }

func (l *lazyLoader) get(ck *modelio.Checkpoint, t modelio.TensorInfo) (*mlx.Array, error) {
	path := ck.Dir + "/" + t.File
	m, ok := l.shards[path]
	if !ok {
		var err error
		m, _, err = mlx.LoadSafetensors(path)
		if err != nil {
			return nil, err
		}
		l.shards[path] = m
	}
	arr, ok := m[t.Name]
	if !ok {
		return nil, fmt.Errorf("%s not found in %s", t.Name, path)
	}
	return arr, nil
}

// compare returns ‖A−B‖/‖A‖ and max|A−B|, computed in float32 one tensor at
// a time so peak memory stays around the size of the largest tensor.
func (l *lazyLoader) compare(a *modelio.Checkpoint, ta modelio.TensorInfo, b *modelio.Checkpoint, tb modelio.TensorInfo) (float64, float32, error) {
	xa, err := l.get(a, ta)
	if err != nil {
		return 0, 0, err
	}
	xb, err := l.get(b, tb)
	if err != nil {
		return 0, 0, err
	}
	var rel float64
	var maxd float32
	err = mlx.Catch(func() {
		out := mlx.Scoped(func() []*mlx.Array {
			fa, fb := xa.AsType(mlx.Float32), xb.AsType(mlx.Float32)
			d := fa.Sub(fb)
			return []*mlx.Array{d.Square().Sum(), fa.Square().Sum(), d.Abs().Reshape(-1).MaxAxes([]int{0}, false)}
		})
		mlx.Eval(out...)
		dn, an := float64(out[0].Item()), float64(out[1].Item())
		maxd = out[2].Item()
		if an > 0 {
			rel = math.Sqrt(dn / an)
		}
		for _, o := range out {
			o.Free()
		}
	})
	mlx.ClearCache()
	return rel, maxd, err
}

func (l *lazyLoader) close() {
	for _, m := range l.shards {
		for _, a := range m {
			a.Free()
		}
	}
}
