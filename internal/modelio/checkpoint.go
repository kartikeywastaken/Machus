package modelio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Format is the naming/layout convention a checkpoint was saved with.
type Format string

const (
	// FormatHF is HuggingFace transformers' layout (the usual download).
	FormatHF Format = "huggingface"
	// FormatMLX is the layout written by mlx-lm (and mlx-heretic): different
	// tensor names for some families, conv weights transposed, may be quantized.
	FormatMLX Format = "mlx"
)

// Section groups tensors by which part of the model they belong to.
type Section string

const (
	SectionLayers    Section = "decoder layers"
	SectionEmbedding Section = "token embedding"
	SectionLMHead    Section = "output head"
	SectionFinalNorm Section = "final norm"
	SectionVision    Section = "vision tower"
	SectionMTP       Section = "multi-token prediction head"
	SectionOther     Section = "other"
)

// WriterKind says which sub-block a residual-writing matrix belongs to.
type WriterKind string

const (
	WriterAttention       WriterKind = "attention out"
	WriterLinearAttention WriterKind = "linear-attention out"
	WriterSSM             WriterKind = "ssm out"
	WriterMLP             WriterKind = "mlp out"
	WriterExpert          WriterKind = "expert mlp out"
	WriterSharedExpert    WriterKind = "shared-expert mlp out"
)

// Writer is a matrix whose output is ADDED to the residual stream. Abliteration
// edits exactly these: W ← W − r(rᵀW) removes direction r from what they write.
type Writer struct {
	Tensor string
	Kind   WriterKind
}

// Layer is one decoder layer.
type Layer struct {
	Index   int
	Kind    string // "full_attention", "linear_attention", "ssm", "unknown", ...
	Writers []Writer
}

// Checkpoint is an opened model folder: config, every tensor's metadata, and
// the structure Machus derived from the tensor names.
type Checkpoint struct {
	Dir    string
	Config *Config
	Format Format
	// Quantized is true if weights are stored quantized (MLX-style
	// .scales/.biases, or a quantization block in config.json).
	Quantized bool

	Tensors  []TensorInfo // all tensors, sorted by name
	Sections map[Section][]TensorInfo

	// LayerPrefix is the name prefix of the decoder layers, e.g.
	// "model.layers" or "model.language_model.layers".
	LayerPrefix string
	Layers      []Layer
}

// Open reads a model folder's config and every shard header.
func Open(dir string) (*Checkpoint, error) {
	cfg, err := ReadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}

	files, indexMap, err := shardFiles(dir)
	if err != nil {
		return nil, err
	}

	ck := &Checkpoint{Dir: dir, Config: cfg, Format: FormatHF, Sections: map[Section][]TensorInfo{}}
	seen := map[string]string{}
	for _, f := range files {
		h, err := ReadSafetensorsHeader(filepath.Join(dir, f))
		if err != nil {
			return nil, err
		}
		if h.Metadata["format"] == "mlx" {
			ck.Format = FormatMLX
		}
		for _, t := range h.Tensors {
			if prev, dup := seen[t.Name]; dup {
				return nil, fmt.Errorf("tensor %q appears in both %s and %s", t.Name, prev, f)
			}
			seen[t.Name] = f
			t.File = f
			ck.Tensors = append(ck.Tensors, t)
		}
	}
	// The index must agree with what is actually in the shards.
	for name, f := range indexMap {
		if got, ok := seen[name]; !ok {
			return nil, fmt.Errorf("index lists %q in %s, but no shard contains it", name, f)
		} else if got != f {
			return nil, fmt.Errorf("index puts %q in %s, but it is in %s", name, f, got)
		}
	}
	sort.Slice(ck.Tensors, func(i, j int) bool { return ck.Tensors[i].Name < ck.Tensors[j].Name })

	ck.analyze()
	return ck, nil
}

// shardFiles finds the weight files: from the index if present, else every
// *.safetensors file in the folder.
func shardFiles(dir string) ([]string, map[string]string, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if data, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(data, &idx); err != nil {
			return nil, nil, fmt.Errorf("%s: %w", idxPath, err)
		}
		set := map[string]bool{}
		for _, f := range idx.WeightMap {
			set[f] = true
		}
		files := make([]string, 0, len(set))
		for f := range set {
			files = append(files, f)
		}
		sort.Strings(files)
		return files, idx.WeightMap, nil
	}
	// No index: prefer the standard single file, then standard shard names, and
	// only then any .safetensors. Repos often keep other weight files next to
	// the model (consolidated.safetensors, adapters, reference outputs).
	var matches []string
	for _, pattern := range []string{"model.safetensors", "model-*.safetensors", "*.safetensors"} {
		m, err := filepath.Glob(filepath.Join(dir, pattern))
		if err != nil {
			return nil, nil, err
		}
		if len(m) > 0 {
			matches = m
			break
		}
	}
	if len(matches) == 0 {
		return nil, nil, fmt.Errorf("%s: no .safetensors files found", dir)
	}
	files := make([]string, len(matches))
	for i, m := range matches {
		files[i] = filepath.Base(m)
	}
	sort.Strings(files)
	return files, nil, nil
}

// layerRe matches "<prefix>.layers.<n>.<rest>".
var layerRe = regexp.MustCompile(`^(.*\blayers)\.(\d+)\.(.+)$`)

// writerPatterns map the part of a tensor name after "layers.<n>." to the
// kind of residual writer it is. Covers the common HF families; unknown
// architectures simply report no writers until a pattern is added.
var writerPatterns = []struct {
	re   *regexp.Regexp
	kind WriterKind
}{
	{regexp.MustCompile(`^self_attn\.o_proj\.weight$`), WriterAttention},               // llama, qwen, mistral, gemma
	{regexp.MustCompile(`^self_attn\.dense\.weight$`), WriterAttention},                // phi
	{regexp.MustCompile(`^attn\.c_proj\.weight$`), WriterAttention},                    // gpt2-style
	{regexp.MustCompile(`^linear_attn\.out_proj\.weight$`), WriterLinearAttention},     // qwen3.5, qwen3-next
	{regexp.MustCompile(`^mixer\.out_proj\.weight$`), WriterSSM},                       // mamba-style
	{regexp.MustCompile(`^mlp\.down_proj\.weight$`), WriterMLP},                        // llama, qwen, mistral, gemma
	{regexp.MustCompile(`^mlp\.fc2\.weight$`), WriterMLP},                              // phi
	{regexp.MustCompile(`^mlp\.c_proj\.weight$`), WriterMLP},                           // gpt2-style
	{regexp.MustCompile(`^mlp\.experts\.\d+\.down_proj\.weight$`), WriterExpert},       // qwen-moe (HF)
	{regexp.MustCompile(`^mlp\.switch_mlp\.down_proj\.weight$`), WriterExpert},         // MoE (MLX, stacked)
	{regexp.MustCompile(`^block_sparse_moe\.experts\.\d+\.w2\.weight$`), WriterExpert}, // mixtral
	{regexp.MustCompile(`^mlp\.shared_expert\.down_proj\.weight$`), WriterSharedExpert},
}

func (ck *Checkpoint) analyze() {
	// 1. Find the decoder-layer prefix: the "...layers" prefix with the most
	//    tensors, ignoring vision towers and extra prediction heads.
	counts := map[string]int{}
	for _, t := range ck.Tensors {
		if m := layerRe.FindStringSubmatch(t.Name); m != nil && !isAuxiliary(t.Name) {
			counts[m[1]]++
		}
	}
	for p, n := range counts {
		if n > counts[ck.LayerPrefix] || (n == counts[ck.LayerPrefix] && p < ck.LayerPrefix) {
			ck.LayerPrefix = p
		}
	}

	// 2. Sort every tensor into a section, and collect per-layer facts.
	type layerFacts struct {
		linear, full, ssm bool
		writers           []Writer
	}
	facts := map[int]*layerFacts{}
	for _, t := range ck.Tensors {
		if strings.HasSuffix(t.Name, ".scales") || t.DType == "U32" {
			ck.Quantized = true
		}
		if ck.Format == FormatHF && strings.HasSuffix(t.Name, "conv1d.weight") && len(t.Shape) == 3 && t.Shape[2] == 1 && t.Shape[1] > 1 {
			ck.Format = FormatMLX // MLX stores depthwise conv kernels as [C, K, 1]
		}

		m := layerRe.FindStringSubmatch(t.Name)
		if m != nil && m[1] == ck.LayerPrefix {
			ck.Sections[SectionLayers] = append(ck.Sections[SectionLayers], t)
			idx, _ := strconv.Atoi(m[2])
			lf := facts[idx]
			if lf == nil {
				lf = &layerFacts{}
				facts[idx] = lf
			}
			rest := m[3]
			switch {
			case strings.HasPrefix(rest, "linear_attn."):
				lf.linear = true
			case strings.HasPrefix(rest, "self_attn.") || strings.HasPrefix(rest, "attn."):
				lf.full = true
			case strings.HasPrefix(rest, "mixer."):
				lf.ssm = true
			}
			for _, p := range writerPatterns {
				if p.re.MatchString(rest) {
					lf.writers = append(lf.writers, Writer{Tensor: t.Name, Kind: p.kind})
					break
				}
			}
			continue
		}
		ck.Sections[classify(t.Name)] = append(ck.Sections[classify(t.Name)], t)
	}
	if ck.Config.Quantization != nil {
		ck.Quantized = true
	}

	// 3. Build the ordered layer list. Prefer config.layer_types when it
	//    matches; otherwise infer the kind from the tensors present.
	idxs := make([]int, 0, len(facts))
	for i := range facts {
		idxs = append(idxs, i)
	}
	sort.Ints(idxs)
	for _, i := range idxs {
		lf := facts[i]
		kind := "unknown"
		switch {
		case lf.linear:
			kind = "linear_attention"
		case lf.ssm:
			kind = "ssm"
		case lf.full:
			kind = "full_attention"
		}
		if lt := ck.Config.LayerTypes; len(lt) == len(idxs) && i < len(lt) {
			kind = lt[i]
		}
		sort.Slice(lf.writers, func(a, b int) bool { return lf.writers[a].Tensor < lf.writers[b].Tensor })
		ck.Layers = append(ck.Layers, Layer{Index: i, Kind: kind, Writers: lf.writers})
	}
}

// isAuxiliary reports tensors outside the main text decoder.
func isAuxiliary(name string) bool {
	return strings.HasPrefix(name, "mtp.") || strings.Contains(name, "visual") ||
		strings.Contains(name, "vision") || strings.Contains(name, "audio")
}

func classify(name string) Section {
	switch {
	case strings.HasPrefix(name, "mtp."):
		return SectionMTP
	case strings.Contains(name, "visual") || strings.Contains(name, "vision"):
		return SectionVision
	case strings.Contains(name, "embed_tokens") || strings.Contains(name, "wte."):
		return SectionEmbedding
	case strings.Contains(name, "lm_head"):
		return SectionLMHead
	case strings.HasSuffix(name, "norm.weight") && !strings.Contains(name, "layers."):
		return SectionFinalNorm
	}
	return SectionOther
}

// Params counts the elements in a section (or in all tensors if section is "").
func (ck *Checkpoint) Params(section Section) int64 {
	list := ck.Tensors
	if section != "" {
		list = ck.Sections[section]
	}
	var n int64
	for _, t := range list {
		n += t.NumElements()
	}
	return n
}

// Bytes is the total on-disk size of all tensor data.
func (ck *Checkpoint) Bytes() int64 {
	var n int64
	for _, t := range ck.Tensors {
		n += t.Bytes()
	}
	return n
}

// Writers lists every residual-writing matrix in layer order.
func (ck *Checkpoint) Writers() []Writer {
	var out []Writer
	for _, l := range ck.Layers {
		out = append(out, l.Writers...)
	}
	return out
}

// Canonical returns a layout-independent name, so the same tensor can be
// matched across checkpoints saved in different formats:
// "model.language_model.layers.3.mlp.down_proj.weight" (HF) and
// "language_model.model.layers.3.mlp.down_proj.weight" (MLX) both become
// "layers.3.mlp.down_proj.weight".
func (ck *Checkpoint) Canonical(name string) string {
	if m := layerRe.FindStringSubmatch(name); m != nil && m[1] == ck.LayerPrefix {
		return "layers." + m[2] + "." + m[3]
	}
	switch classify(name) {
	case SectionEmbedding:
		return "embed_tokens.weight"
	case SectionFinalNorm:
		return "norm.weight"
	case SectionLMHead:
		return "lm_head.weight"
	}
	return name
}

// Tensor looks up a tensor by name.
func (ck *Checkpoint) Tensor(name string) (TensorInfo, bool) {
	i := sort.Search(len(ck.Tensors), func(i int) bool { return ck.Tensors[i].Name >= name })
	if i < len(ck.Tensors) && ck.Tensors[i].Name == name {
		return ck.Tensors[i], true
	}
	return TensorInfo{}, false
}
