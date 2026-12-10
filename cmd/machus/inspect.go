package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/kartikeywastaken/machus/internal/modelio"
)

func runInspect(args []string) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(os.Stderr, "usage: machus inspect <model-folder>") }
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("expected one model folder")
	}

	ck, err := modelio.Open(fs.Arg(0))
	if err != nil {
		return err
	}
	printInspect(ck)
	return nil
}

func printInspect(ck *modelio.Checkpoint) {
	c := ck.Config
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)

	family := c.ModelType
	if c.TextModelType != "" {
		family += " (text model: " + c.TextModelType + ")"
	}
	fmt.Fprintf(w, "Model\t%s\n", ck.Dir)
	fmt.Fprintf(w, "Family\t%s\n", family)
	if len(c.Architectures) > 0 {
		fmt.Fprintf(w, "Class\t%s\n", strings.Join(c.Architectures, ", "))
	}
	fmt.Fprintf(w, "Saved as\t%s layout, %s, quantized: %v\n", ck.Format, dtypes(ck), ck.Quantized)
	fmt.Fprintf(w, "Size\t%s on disk, %s parameters\n", human(ck.Bytes(), "B"), human(ck.Params(""), ""))
	fmt.Fprintf(w, "Width\thidden %d, %d heads (%d kv), head dim %d, mlp %d, vocab %d\n",
		c.HiddenSize, c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim, c.IntermediateSize, c.VocabSize)
	if e := c.Experts(); e > 0 {
		fmt.Fprintf(w, "Experts\t%d (%d active per token)\n", e, c.NumExpertsPerTok)
	}
	w.Flush()

	// Where the parameters are.
	fmt.Println("\nParts")
	w = tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	for _, s := range []modelio.Section{
		modelio.SectionEmbedding, modelio.SectionLayers, modelio.SectionFinalNorm, modelio.SectionLMHead,
		modelio.SectionVision, modelio.SectionMTP, modelio.SectionOther,
	} {
		if ts := ck.Sections[s]; len(ts) > 0 {
			fmt.Fprintf(w, "  %s\t%d tensors\t%s params\n", s, len(ts), human(ck.Params(s), ""))
		}
	}
	if c.TieWordEmbeddings {
		fmt.Fprintf(w, "  output head\tshares the token embedding (tied)\t\n")
	}
	w.Flush()

	// Layer pattern.
	kinds := map[string]int{}
	var pattern strings.Builder
	for _, l := range ck.Layers {
		kinds[l.Kind]++
		pattern.WriteString(layerLetter(l.Kind))
	}
	fmt.Printf("\nLayers  %d under %q: %s\n", len(ck.Layers), ck.LayerPrefix, countList(kinds))
	fmt.Printf("  pattern  %s\n", spaced(pattern.String(), 4))
	fmt.Println("           F = full attention, L = linear attention, S = ssm, ? = unknown")

	// What abliteration would edit.
	writers := ck.Writers()
	fmt.Printf("\nAbliteration targets: %d matrices that write into the residual stream\n", len(writers))
	type group struct {
		n     int
		shape string
	}
	groups := map[modelio.WriterKind]*group{}
	var order []modelio.WriterKind
	for _, wr := range writers {
		g := groups[wr.Kind]
		if g == nil {
			t, _ := ck.Tensor(wr.Tensor)
			g = &group{shape: shapeStr(t.Shape)}
			groups[wr.Kind] = g
			order = append(order, wr.Kind)
		}
		g.n++
	}
	w = tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	for _, k := range order {
		fmt.Fprintf(w, "  %s\t×%d\t%s\n", k, groups[k].n, groups[k].shape)
	}
	w.Flush()
	if len(writers) == 0 {
		fmt.Println("  (none recognized: this architecture needs a writer pattern added)")
	}
	var missing []int
	for _, l := range ck.Layers {
		if len(l.Writers) == 0 {
			missing = append(missing, l.Index)
		}
	}
	if len(missing) > 0 && len(writers) > 0 {
		fmt.Printf("  warning: no writers recognized in layers %v\n", missing)
	}

	var untouched []string
	for _, s := range []modelio.Section{modelio.SectionVision, modelio.SectionMTP} {
		if len(ck.Sections[s]) > 0 {
			untouched = append(untouched, string(s))
		}
	}
	if len(untouched) > 0 {
		fmt.Printf("\nCopied through unchanged: %s\n", strings.Join(untouched, ", "))
	}
}

func layerLetter(kind string) string {
	switch kind {
	case "full_attention", "attention", "sliding_attention":
		return "F"
	case "linear_attention":
		return "L"
	case "ssm", "mamba":
		return "S"
	}
	return "?"
}

func dtypes(ck *modelio.Checkpoint) string {
	n := map[string]int64{}
	for _, t := range ck.Tensors {
		n[t.DType] += t.Bytes()
	}
	keys := make([]string, 0, len(n))
	for k := range n {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return n[keys[i]] > n[keys[j]] })
	return strings.Join(keys, "+")
}

func countList(m map[string]int) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return m[keys[i]] > m[keys[j]] })
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = fmt.Sprintf("%d %s", m[k], k)
	}
	return strings.Join(parts, ", ")
}

func shapeStr(s []int) string {
	parts := make([]string, len(s))
	for i, d := range s {
		parts[i] = fmt.Sprint(d)
	}
	return "[" + strings.Join(parts, " × ") + "]"
}

func spaced(s string, every int) string {
	var b strings.Builder
	for i, r := range s {
		if i > 0 && i%every == 0 {
			b.WriteByte(' ')
		}
		b.WriteRune(r)
	}
	return b.String()
}

func human(n int64, unit string) string {
	f := float64(n)
	switch {
	case f >= 1e9:
		return fmt.Sprintf("%.2f G%s", f/1e9, unit)
	case f >= 1e6:
		return fmt.Sprintf("%.1f M%s", f/1e6, unit)
	case f >= 1e3:
		return fmt.Sprintf("%.1f K%s", f/1e3, unit)
	}
	return fmt.Sprintf("%d %s", n, unit)
}
