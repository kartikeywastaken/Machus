package modelio

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeTensor is a tensor header entry; data is zero bytes of the right size.
type fakeTensor struct {
	name  string
	dtype string
	shape []int
}

func dtypeSize(d string) int {
	switch d {
	case "F32", "U32", "I32":
		return 4
	}
	return 2 // BF16, F16
}

// writeShard writes a valid .safetensors file with zeroed data.
func writeShard(t *testing.T, path string, tensors []fakeTensor, meta map[string]string) {
	t.Helper()
	header := map[string]any{}
	if meta != nil {
		header["__metadata__"] = meta
	}
	var off int64
	for _, ft := range tensors {
		n := int64(dtypeSize(ft.dtype))
		for _, d := range ft.shape {
			n *= int64(d)
		}
		header[ft.name] = map[string]any{"dtype": ft.dtype, "shape": ft.shape, "data_offsets": []int64{off, off + n}}
		off += n
	}
	hb, _ := json.Marshal(header)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	binary.Write(f, binary.LittleEndian, uint64(len(hb)))
	f.Write(hb)
	f.Write(make([]byte, off))
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, _ := json.MarshalIndent(v, "", " ")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// llamaLayer returns the tensors of one standard transformer layer.
func llamaLayer(prefix string, i, d, ff int) []fakeTensor {
	p := fmt.Sprintf("%s.%d.", prefix, i)
	return []fakeTensor{
		{p + "input_layernorm.weight", "BF16", []int{d}},
		{p + "self_attn.q_proj.weight", "BF16", []int{d, d}},
		{p + "self_attn.k_proj.weight", "BF16", []int{d / 2, d}},
		{p + "self_attn.v_proj.weight", "BF16", []int{d / 2, d}},
		{p + "self_attn.o_proj.weight", "BF16", []int{d, d}},
		{p + "post_attention_layernorm.weight", "BF16", []int{d}},
		{p + "mlp.gate_proj.weight", "BF16", []int{ff, d}},
		{p + "mlp.up_proj.weight", "BF16", []int{ff, d}},
		{p + "mlp.down_proj.weight", "BF16", []int{d, ff}},
	}
}

// A plain Llama-style model in one unsharded file.
func TestOpenLlamaSingleFile(t *testing.T) {
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "config.json"), map[string]any{
		"model_type": "llama", "architectures": []string{"LlamaForCausalLM"},
		"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10,
	})
	ts := []fakeTensor{
		{"model.embed_tokens.weight", "BF16", []int{10, 8}},
		{"model.norm.weight", "BF16", []int{8}},
		{"lm_head.weight", "BF16", []int{10, 8}},
	}
	ts = append(ts, llamaLayer("model.layers", 0, 8, 16)...)
	ts = append(ts, llamaLayer("model.layers", 1, 8, 16)...)
	writeShard(t, filepath.Join(dir, "model.safetensors"), ts, nil)

	ck, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if ck.Format != FormatHF || ck.Quantized {
		t.Fatalf("format %v quantized %v", ck.Format, ck.Quantized)
	}
	if ck.LayerPrefix != "model.layers" {
		t.Fatalf("layer prefix %q", ck.LayerPrefix)
	}
	if len(ck.Layers) != 2 || ck.Layers[0].Kind != "full_attention" {
		t.Fatalf("layers %+v", ck.Layers)
	}
	ws := ck.Writers()
	if len(ws) != 4 {
		t.Fatalf("want 4 writers (o_proj + down_proj per layer), got %d: %+v", len(ws), ws)
	}
	if ws[0].Tensor != "model.layers.0.mlp.down_proj.weight" || ws[0].Kind != WriterMLP {
		t.Fatalf("first writer %+v", ws[0])
	}
	if ck.Config.HeadDim != 4 || ck.Config.NumKeyValueHeads != 2 {
		t.Fatalf("derived config: head_dim %d kv %d", ck.Config.HeadDim, ck.Config.NumKeyValueHeads)
	}
	for _, s := range []Section{SectionEmbedding, SectionFinalNorm, SectionLMHead} {
		if len(ck.Sections[s]) != 1 {
			t.Fatalf("section %s has %d tensors", s, len(ck.Sections[s]))
		}
	}
	if got := ck.Canonical("model.layers.1.mlp.down_proj.weight"); got != "layers.1.mlp.down_proj.weight" {
		t.Fatalf("canonical %q", got)
	}
}

// qwen35Files builds a 4-layer Qwen3.5-like hybrid (LLLF) with a vision tower
// and MTP head, sharded with an index, in HF or MLX naming.
func qwen35Files(t *testing.T, mlxLayout bool) string {
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "config.json"), map[string]any{
		"model_type": "qwen3_5", "architectures": []string{"Qwen3_5ForConditionalGeneration"},
		"tie_word_embeddings": true,
		"text_config": map[string]any{
			"model_type": "qwen3_5_text", "hidden_size": 8, "num_hidden_layers": 4,
			"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
			"intermediate_size": 16, "vocab_size": 10,
			"layer_types": []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		},
	})
	prefix, embed, conv := "model.language_model.layers", "model.language_model.embed_tokens.weight", []int{24, 1, 4}
	var meta map[string]string
	if mlxLayout {
		prefix, embed, conv = "language_model.model.layers", "language_model.model.embed_tokens.weight", []int{24, 4, 1}
		meta = map[string]string{"format": "mlx"}
	}
	var shard1, shard2 []fakeTensor
	shard1 = append(shard1, fakeTensor{embed, "BF16", []int{10, 8}})
	for i := 0; i < 4; i++ {
		p := fmt.Sprintf("%s.%d.", prefix, i)
		layer := []fakeTensor{
			{p + "input_layernorm.weight", "BF16", []int{8}},
			{p + "post_attention_layernorm.weight", "BF16", []int{8}},
			{p + "mlp.down_proj.weight", "BF16", []int{8, 16}},
			{p + "mlp.up_proj.weight", "BF16", []int{16, 8}},
		}
		if i < 3 {
			layer = append(layer,
				fakeTensor{p + "linear_attn.in_proj_qkv.weight", "BF16", []int{24, 8}},
				fakeTensor{p + "linear_attn.conv1d.weight", "BF16", conv},
				fakeTensor{p + "linear_attn.A_log", "F32", []int{2}},
				fakeTensor{p + "linear_attn.out_proj.weight", "BF16", []int{8, 16}},
			)
		} else {
			layer = append(layer,
				fakeTensor{p + "self_attn.q_proj.weight", "BF16", []int{16, 8}},
				fakeTensor{p + "self_attn.o_proj.weight", "BF16", []int{8, 8}},
			)
		}
		if i < 2 {
			shard1 = append(shard1, layer...)
		} else {
			shard2 = append(shard2, layer...)
		}
	}
	if !mlxLayout {
		shard2 = append(shard2,
			fakeTensor{"model.visual.blocks.0.attn.qkv.weight", "BF16", []int{12, 4}},
			fakeTensor{"model.visual.blocks.0.mlp.linear_fc2.weight", "BF16", []int{4, 8}},
			fakeTensor{"mtp.layers.0.mlp.down_proj.weight", "BF16", []int{8, 16}},
			fakeTensor{"mtp.norm.weight", "BF16", []int{8}},
		)
	}
	shard2 = append(shard2, fakeTensor{strings.Replace(prefix, ".layers", ".norm.weight", 1), "BF16", []int{8}})

	writeShard(t, filepath.Join(dir, "a.safetensors"), shard1, meta)
	writeShard(t, filepath.Join(dir, "b.safetensors"), shard2, meta)
	wm := map[string]string{}
	for _, ft := range shard1 {
		wm[ft.name] = "a.safetensors"
	}
	for _, ft := range shard2 {
		wm[ft.name] = "b.safetensors"
	}
	writeJSON(t, filepath.Join(dir, "model.safetensors.index.json"), map[string]any{"weight_map": wm})
	return dir
}

func TestOpenQwen35Hybrid(t *testing.T) {
	for _, mlxLayout := range []bool{false, true} {
		ck, err := Open(qwen35Files(t, mlxLayout))
		if err != nil {
			t.Fatal(err)
		}
		wantFormat, wantPrefix := FormatHF, "model.language_model.layers"
		if mlxLayout {
			wantFormat, wantPrefix = FormatMLX, "language_model.model.layers"
		}
		if ck.Format != wantFormat || ck.LayerPrefix != wantPrefix {
			t.Fatalf("mlx=%v: format %v prefix %q", mlxLayout, ck.Format, ck.LayerPrefix)
		}
		// text_config is merged; top-level model_type is kept as the family.
		if ck.Config.ModelType != "qwen3_5" || ck.Config.TextModelType != "qwen3_5_text" || ck.Config.HiddenSize != 8 {
			t.Fatalf("config %+v", ck.Config)
		}
		var kinds []string
		for _, l := range ck.Layers {
			kinds = append(kinds, l.Kind)
		}
		if strings.Join(kinds, ",") != "linear_attention,linear_attention,linear_attention,full_attention" {
			t.Fatalf("kinds %v", kinds)
		}
		counts := map[WriterKind]int{}
		for _, w := range ck.Writers() {
			counts[w.Kind]++
		}
		if counts[WriterLinearAttention] != 3 || counts[WriterAttention] != 1 || counts[WriterMLP] != 4 {
			t.Fatalf("writers %v", counts)
		}
		// The MTP head's down_proj must NOT be treated as a decoder writer.
		for _, w := range ck.Writers() {
			if strings.HasPrefix(w.Tensor, "mtp.") {
				t.Fatalf("mtp tensor counted as writer: %s", w.Tensor)
			}
		}
		if !mlxLayout && (len(ck.Sections[SectionVision]) != 2 || len(ck.Sections[SectionMTP]) != 2) {
			t.Fatalf("vision %d mtp %d", len(ck.Sections[SectionVision]), len(ck.Sections[SectionMTP]))
		}
		if len(ck.Sections[SectionFinalNorm]) != 1 {
			t.Fatalf("final norm %v", ck.Sections[SectionFinalNorm])
		}
	}
}

// The same tensor gets the same canonical name in both layouts.
func TestCanonicalAcrossLayouts(t *testing.T) {
	hf, _ := Open(qwen35Files(t, false))
	ml, _ := Open(qwen35Files(t, true))
	for _, pair := range [][2]string{
		{"model.language_model.layers.3.self_attn.o_proj.weight", "language_model.model.layers.3.self_attn.o_proj.weight"},
		{"model.language_model.embed_tokens.weight", "language_model.model.embed_tokens.weight"},
		{"model.language_model.norm.weight", "language_model.model.norm.weight"},
	} {
		if a, b := hf.Canonical(pair[0]), ml.Canonical(pair[1]); a != b {
			t.Fatalf("%q → %q but %q → %q", pair[0], a, pair[1], b)
		}
	}
}

func TestOpenErrors(t *testing.T) {
	// Index refers to a tensor no shard contains.
	dir := qwen35Files(t, false)
	idx := filepath.Join(dir, "model.safetensors.index.json")
	writeJSON(t, idx, map[string]any{"weight_map": map[string]string{
		"model.language_model.embed_tokens.weight": "a.safetensors",
		"ghost.weight": "a.safetensors",
	}})
	if _, err := Open(dir); err == nil || !strings.Contains(err.Error(), "ghost.weight") {
		t.Fatalf("want missing-tensor error, got %v", err)
	}

	// Corrupt header length.
	dir2 := t.TempDir()
	writeJSON(t, filepath.Join(dir2, "config.json"), map[string]any{"model_type": "llama"})
	os.WriteFile(filepath.Join(dir2, "model.safetensors"), []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f}, 0o644)
	if _, err := Open(dir2); err == nil || !strings.Contains(err.Error(), "implausible header length") {
		t.Fatalf("want header error, got %v", err)
	}

	// No weights at all.
	dir3 := t.TempDir()
	writeJSON(t, filepath.Join(dir3, "config.json"), map[string]any{"model_type": "llama"})
	if _, err := Open(dir3); err == nil {
		t.Fatal("want no-weights error")
	}
}

// Against a real model folder, if one is configured:
//
//	MACHUS_TEST_MODEL=/path/to/Qwen3.5-4B go test ./internal/modelio/
func TestRealModel(t *testing.T) {
	dir := os.Getenv("MACHUS_TEST_MODEL")
	if dir == "" {
		t.Skip("set MACHUS_TEST_MODEL to a model folder to run")
	}
	ck, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(ck.Layers) != ck.Config.NumHiddenLayers {
		t.Fatalf("found %d layers, config says %d", len(ck.Layers), ck.Config.NumHiddenLayers)
	}
	for _, l := range ck.Layers {
		if len(l.Writers) == 0 {
			t.Fatalf("layer %d has no recognized residual writers", l.Index)
		}
	}
	t.Logf("%s: %d layers, %d writers, %d tensors", ck.Config.ModelType, len(ck.Layers), len(ck.Writers()), len(ck.Tensors))
}
