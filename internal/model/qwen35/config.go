// Package qwen35 implements the text-only Qwen3.5 dense decoder.
package qwen35

import (
	"fmt"
	"math"
	"sort"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// config contains the architecture values used by the Qwen3.5 text model.
// Values are read from config.json, including family-specific values in Raw.
type config struct {
	hiddenSize          int
	numLayers           int
	vocabSize           int
	intermediateSize    int
	numHeads            int
	numKVHeads          int
	headDim             int
	rmsNormEps          float32
	ropeTheta           float32
	partialRotaryFactor float32
	rotaryDim           int
	attnOutputGate      bool
	tieWordEmbeddings   bool
	layerTypes          []string

	numKeyHeads    int
	numValueHeads  int
	keyHeadDim     int
	valueHeadDim   int
	convKernelSize int
	attentionBias  bool
}

// Model owns the loaded checkpoint and the lazily materialized runtime weights.
// Forward and cache methods are implemented in the other Qwen3.5 source files.
type Model struct {
	ck  *modelio.Checkpoint
	cfg config

	weights           *model.Weights
	tensorByCanonical map[string]modelio.TensorInfo
	layerTensors      [][]string
	layerLoaded       []bool
	runtimeWeights    map[string]*mlx.Array
	overrides         map[string]*mlx.Array
	freed             bool

	// Differentiable selects the reference gated-delta implementation. Inference
	// defaults to the fast MLX kernel; delta.go exposes the public accessors.
	differentiable bool
}

func init() {
	model.Register([]string{"qwen3_5", "qwen3_5_text"}, Load)
}

// Load constructs a model after checking the text architecture and tensor
// headers. Safetensors payloads remain lazy until a tensor is first requested.
func Load(ck *modelio.Checkpoint, opts model.LoadOptions) (model.Model, error) {
	_ = opts
	if ck == nil || ck.Config == nil {
		return nil, fmt.Errorf("qwen3.5: nil checkpoint or config")
	}
	if ck.Config.ModelType != "qwen3_5" && ck.Config.ModelType != "qwen3_5_text" {
		return nil, fmt.Errorf("qwen3.5: expected model_type qwen3_5 or qwen3_5_text, got %q", ck.Config.ModelType)
	}
	if ck.Config.ModelType == "qwen3_5" && ck.Config.TextModelType != "qwen3_5_text" {
		return nil, fmt.Errorf("qwen3.5: expected text_config.model_type qwen3_5_text, got %q", ck.Config.TextModelType)
	}
	cfg, err := readConfig(ck.Config)
	if err != nil {
		return nil, err
	}
	if ck.Quantized {
		return nil, fmt.Errorf("qwen3.5: quantized checkpoints are not supported")
	}
	if ck.Config.Experts() > 0 {
		return nil, fmt.Errorf("qwen3.5: mixture-of-experts checkpoints are not supported")
	}
	if cfg.attentionBias {
		return nil, fmt.Errorf("qwen3.5: attention_bias=true is not supported")
	}
	if !cfg.attnOutputGate {
		return nil, fmt.Errorf("qwen3.5: attn_output_gate=false is not supported")
	}

	m := &Model{
		ck: ck, cfg: cfg,
		weights:           model.NewWeights(ck),
		tensorByCanonical: make(map[string]modelio.TensorInfo),
		layerTensors:      make([][]string, cfg.numLayers),
		layerLoaded:       make([]bool, cfg.numLayers),
		runtimeWeights:    make(map[string]*mlx.Array),
		overrides:         make(map[string]*mlx.Array),
	}
	for _, info := range ck.Tensors {
		canonical := ck.Canonical(info.Name)
		if !isModelTensor(canonical) {
			continue
		}
		if canonical == "lm_head.weight" && cfg.tieWordEmbeddings {
			continue
		}
		if _, exists := m.tensorByCanonical[canonical]; exists {
			return nil, fmt.Errorf("qwen3.5: multiple tensors map to canonical name %q", canonical)
		}
		m.tensorByCanonical[canonical] = info
		if layer, ok := canonicalLayer(canonical); ok && layer < cfg.numLayers {
			m.layerTensors[layer] = append(m.layerTensors[layer], canonical)
		}
	}
	for i := range m.layerTensors {
		sort.Strings(m.layerTensors[i])
	}
	if err := m.validateRequiredTensors(); err != nil {
		return nil, err
	}
	return m, nil
}

func readConfig(c *modelio.Config) (config, error) {
	var out config
	if c == nil {
		return out, fmt.Errorf("qwen3.5: missing config")
	}
	out.hiddenSize = c.HiddenSize
	out.numLayers = c.NumHiddenLayers
	out.vocabSize = c.VocabSize
	out.intermediateSize = c.IntermediateSize
	out.numHeads = c.NumAttentionHeads
	out.numKVHeads = c.NumKeyValueHeads
	out.headDim = c.HeadDim
	out.rmsNormEps = float32(c.RMSNormEps)
	out.tieWordEmbeddings = c.TieWordEmbeddings
	out.layerTypes = append([]string(nil), c.LayerTypes...)

	rawInt := func(key string) (int, bool) {
		v, ok := c.Raw[key]
		if !ok {
			return 0, false
		}
		switch n := v.(type) {
		case float64:
			if math.Trunc(n) != n || n >= 9223372036854775808 || n < -9223372036854775808 {
				return 0, false
			}
			return int(n), true
		case int:
			return n, true
		default:
			return 0, false
		}
	}
	rawBool := func(key string) (bool, bool) {
		v, ok := c.Raw[key]
		if !ok {
			return false, false
		}
		b, ok := v.(bool)
		return b, ok
	}
	requiredInt := func(key string) (int, error) {
		v, ok := rawInt(key)
		if !ok || v <= 0 {
			return 0, fmt.Errorf("qwen3.5: config field %q must be a positive integer", key)
		}
		return v, nil
	}

	var err error
	if out.hiddenSize, err = positive("hidden_size", out.hiddenSize); err != nil {
		return out, err
	}
	if out.numLayers, err = positive("num_hidden_layers", out.numLayers); err != nil {
		return out, err
	}
	if out.vocabSize, err = positive("vocab_size", out.vocabSize); err != nil {
		return out, err
	}
	if out.intermediateSize, err = positive("intermediate_size", out.intermediateSize); err != nil {
		return out, err
	}
	if out.numHeads, err = positive("num_attention_heads", out.numHeads); err != nil {
		return out, err
	}
	if out.numKVHeads, err = positive("num_key_value_heads", out.numKVHeads); err != nil {
		return out, err
	}
	if out.headDim, err = positive("head_dim", out.headDim); err != nil {
		return out, err
	}
	if out.rmsNormEps <= 0 || math.IsNaN(float64(out.rmsNormEps)) || math.IsInf(float64(out.rmsNormEps), 0) {
		return out, fmt.Errorf("qwen3.5: config field %q must be positive", "rms_norm_eps")
	}
	if out.hiddenSize%out.numHeads != 0 && c.HeadDim == 0 {
		return out, fmt.Errorf("qwen3.5: hidden_size %d is not divisible by num_attention_heads %d", out.hiddenSize, out.numHeads)
	}
	if out.numHeads%out.numKVHeads != 0 {
		return out, fmt.Errorf("qwen3.5: num_attention_heads %d must be divisible by num_key_value_heads %d", out.numHeads, out.numKVHeads)
	}

	linearFields := []struct {
		name string
		dst  *int
	}{
		{"linear_num_key_heads", &out.numKeyHeads},
		{"linear_num_value_heads", &out.numValueHeads},
		{"linear_key_head_dim", &out.keyHeadDim},
		{"linear_value_head_dim", &out.valueHeadDim},
		{"linear_conv_kernel_dim", &out.convKernelSize},
	}
	for _, f := range linearFields {
		v, e := requiredInt(f.name)
		if e != nil {
			return out, e
		}
		*f.dst = v
	}
	if out.numValueHeads%out.numKeyHeads != 0 {
		return out, fmt.Errorf("qwen3.5: linear_num_value_heads %d must be divisible by linear_num_key_heads %d", out.numValueHeads, out.numKeyHeads)
	}

	var gatePresent bool
	out.attnOutputGate, gatePresent = rawBool("attn_output_gate")
	if !gatePresent {
		if _, exists := c.Raw["attn_output_gate"]; exists {
			return out, fmt.Errorf("qwen3.5: config field %q must be boolean", "attn_output_gate")
		}
		out.attnOutputGate = true
	}
	out.attentionBias, _ = rawBool("attention_bias")

	rope, ok := c.Raw["rope_parameters"].(map[string]any)
	if !ok {
		return out, fmt.Errorf("qwen3.5: config field %q must be an object", "rope_parameters")
	}
	theta, ok := rope["rope_theta"].(float64)
	if !ok || theta <= 0 || math.IsInf(theta, 0) || math.IsNaN(theta) {
		return out, fmt.Errorf("qwen3.5: rope_parameters.rope_theta must be positive")
	}
	partial, ok := rope["partial_rotary_factor"].(float64)
	if !ok || partial <= 0 || partial > 1 || math.IsNaN(partial) || math.IsInf(partial, 0) {
		return out, fmt.Errorf("qwen3.5: rope_parameters.partial_rotary_factor must be in (0, 1]")
	}
	ropeType, _ := rope["rope_type"].(string)
	if ropeType == "" {
		ropeType, _ = rope["type"].(string)
	}
	if ropeType != "default" && ropeType != "" {
		return out, fmt.Errorf("qwen3.5: rope type %q is not supported", ropeType)
	}
	out.ropeTheta = float32(theta)
	out.partialRotaryFactor = float32(partial)
	out.rotaryDim = int(float64(out.headDim) * partial)
	if out.rotaryDim <= 0 || out.rotaryDim > out.headDim || out.rotaryDim%2 != 0 {
		return out, fmt.Errorf("qwen3.5: partial rotary dimension %d is invalid for head_dim %d", out.rotaryDim, out.headDim)
	}

	if len(out.layerTypes) == 0 {
		interval, ok := rawInt("full_attention_interval")
		if !ok || interval <= 0 {
			return out, fmt.Errorf("qwen3.5: layer_types is missing and full_attention_interval must be positive")
		}
		out.layerTypes = make([]string, out.numLayers)
		for i := range out.layerTypes {
			out.layerTypes[i] = "linear_attention"
			if (i+1)%interval == 0 {
				out.layerTypes[i] = "full_attention"
			}
		}
	}
	if len(out.layerTypes) != out.numLayers {
		return out, fmt.Errorf("qwen3.5: layer_types has %d entries for %d layers", len(out.layerTypes), out.numLayers)
	}
	for i, kind := range out.layerTypes {
		if kind != "linear_attention" && kind != "full_attention" {
			return out, fmt.Errorf("qwen3.5: layer_types[%d]=%q is unsupported", i, kind)
		}
	}
	return out, nil
}

func positive(name string, value int) (int, error) {
	if value <= 0 {
		return 0, fmt.Errorf("qwen3.5: config field %q must be positive", name)
	}
	return value, nil
}
