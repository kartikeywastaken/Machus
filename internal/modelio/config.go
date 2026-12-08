package modelio

import (
	"encoding/json"
	"fmt"
	"os"
)

// Config holds the config.json fields Machus uses. Different model families
// spell things differently; anything not listed here is kept in Raw.
//
// Multimodal checkpoints (e.g. Qwen3.5) nest the language model's settings
// under "text_config"; those values take precedence over top-level ones.
type Config struct {
	ModelType     string   `json:"model_type"`
	Architectures []string `json:"architectures"`

	HiddenSize        int     `json:"hidden_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKeyValueHeads  int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	IntermediateSize  int     `json:"intermediate_size"`
	VocabSize         int     `json:"vocab_size"`
	RMSNormEps        float64 `json:"rms_norm_eps"`
	RopeTheta         float64 `json:"rope_theta"`
	TieWordEmbeddings bool    `json:"tie_word_embeddings"`
	TorchDType        string  `json:"torch_dtype"`
	DType             string  `json:"dtype"`

	// Hybrid models: which kind each layer is ("full_attention",
	// "linear_attention", "sliding_attention", ...).
	LayerTypes            []string `json:"layer_types"`
	FullAttentionInterval int      `json:"full_attention_interval"`

	// Mixture-of-experts.
	NumExperts        int `json:"num_experts"`
	NumLocalExperts   int `json:"num_local_experts"`
	NumExpertsPerTok  int `json:"num_experts_per_tok"`
	MoEIntermediate   int `json:"moe_intermediate_size"`
	SharedExpertInter int `json:"shared_expert_intermediate_size"`

	// Quantization written by MLX or other tools (nil if not quantized).
	Quantization map[string]any `json:"quantization"`

	// TextModelType is text_config.model_type when present (e.g. "qwen3_5_text").
	TextModelType string `json:"-"`
	// Raw is the whole merged config, for family-specific fields.
	Raw map[string]any `json:"-"`
}

// ReadConfig parses config.json, merging text_config over the top level.
func ReadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var top map[string]any
	if err := json.Unmarshal(data, &top); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}

	merged := map[string]any{}
	for k, v := range top {
		merged[k] = v
	}
	textType := ""
	if tc, ok := top["text_config"].(map[string]any); ok {
		for k, v := range tc {
			if k == "model_type" {
				if s, ok := v.(string); ok {
					textType = s
				}
				continue // keep the top-level model_type as the family name
			}
			merged[k] = v
		}
	}

	// Round-trip through JSON to fill the typed fields from the merged map.
	mb, _ := json.Marshal(merged)
	var c Config
	if err := json.Unmarshal(mb, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	c.TextModelType = textType
	c.Raw = merged

	if c.HeadDim == 0 && c.NumAttentionHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.NumKeyValueHeads == 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	return &c, nil
}

// Experts returns the number of experts (0 for a dense model).
func (c *Config) Experts() int {
	if c.NumExperts > 0 {
		return c.NumExperts
	}
	return c.NumLocalExperts
}
