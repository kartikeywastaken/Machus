package qwen35

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// Checkpoint returns the opened model folder and its tensor metadata.
func (m *Model) Checkpoint() *modelio.Checkpoint { return m.ck }

// NumLayers returns the number of decoder layers.
func (m *Model) NumLayers() int { return m.cfg.numLayers }

// Weight returns an owning handle to the normalized parameter. The caller
// can keep it across SetWeight and ReleaseLayer and should Free it when done.
func (m *Model) Weight(canonical string) (*mlx.Array, bool) {
	if m == nil || m.freed {
		return nil, false
	}
	if _, ok := m.tensorByCanonical[canonical]; !ok {
		return nil, false
	}
	return m.weight(canonical).Retain(), true
}

// SetWeight replaces a parameter after checking its runtime shape and dtype.
// The model retains its own alias, so the caller remains free to release w.
func (m *Model) SetWeight(canonical string, w *mlx.Array) error {
	if m == nil || m.freed {
		return fmt.Errorf("qwen3.5: model has been freed")
	}
	if w == nil {
		return fmt.Errorf("qwen3.5: replacement weight %q is nil", canonical)
	}
	if _, ok := m.tensorByCanonical[canonical]; !ok {
		return fmt.Errorf("qwen3.5: no parameter named %q", canonical)
	}
	current := m.weight(canonical)
	if !sameShape(w.Shape(), current.Shape()) {
		return fmt.Errorf("qwen3.5: replacement weight %q has shape %v, want %v", canonical, w.Shape(), current.Shape())
	}
	if w.DType() != current.DType() {
		return fmt.Errorf("qwen3.5: replacement weight %q has dtype %s, want %s", canonical, w.DType(), current.DType())
	}
	if w == current {
		return nil
	}

	// Keep edits separately from source tensors. This also permits the runtime
	// transposed HF convolution tensor, whose shape differs from its file shape.
	owned := w.Retain()
	if old := m.runtimeWeights[canonical]; old != nil {
		old.Free()
		delete(m.runtimeWeights, canonical)
	}
	if old := m.overrides[canonical]; old != nil {
		old.Free()
	}
	m.overrides[canonical] = owned
	return nil
}

// ReleaseLayer drops all source and runtime handles for layer i. Other tensors
// in the same shard remain available; the released weights reopen lazily.
func (m *Model) ReleaseLayer(i int) {
	if m == nil || m.freed || i < 0 || i >= m.cfg.numLayers {
		return
	}
	canons := m.layerTensors[i]
	for _, canonical := range canons {
		if runtimeWeight := m.runtimeWeights[canonical]; runtimeWeight != nil {
			runtimeWeight.Free()
			delete(m.runtimeWeights, canonical)
		}
	}
	m.weights.Release(canons...)
	m.layerLoaded[i] = false
}

// Free releases every loaded source array and runtime replacement.
func (m *Model) Free() {
	if m == nil || m.freed {
		return
	}
	m.weights.Free()
	freeArrays := func(arrays map[string]*mlx.Array) {
		for _, a := range arrays {
			if a == nil {
				continue
			}
			a.Free()
		}
	}
	freeArrays(m.runtimeWeights)
	freeArrays(m.overrides)
	m.runtimeWeights = nil
	m.overrides = nil
	m.layerLoaded = nil
	m.layerTensors = nil
	m.freed = true
}

// weight fetches a canonical tensor, opening its shard the first time that
// shard is needed and applying the HF-to-MLX representation fixes.
func (m *Model) weight(canonical string) *mlx.Array {
	if m == nil || m.freed {
		panic(&mlx.Error{Msg: "qwen3.5: use of freed model"})
	}
	if a := m.overrides[canonical]; a != nil {
		return a
	}
	if a := m.runtimeWeights[canonical]; a != nil {
		return a
	}
	_, ok := m.tensorByCanonical[canonical]
	if !ok {
		panic(&mlx.Error{Msg: fmt.Sprintf("qwen3.5: missing tensor %q", canonical)})
	}
	source := m.weights.Get(canonical)
	if m.ck.Format == modelio.FormatHF && isZeroCenteredNorm(canonical) {
		tmp := source.AddScalar(1)
		runtimeWeight := tmp.Persist()
		m.runtimeWeights[canonical] = runtimeWeight
		return runtimeWeight
	}
	if m.ck.Format == modelio.FormatHF && strings.HasPrefix(canonical, "layers.") && strings.HasSuffix(canonical, ".linear_attn.conv1d.weight") {
		if shape := source.Shape(); len(shape) == 3 && shape[1] == 1 && shape[2] > 1 {
			tmp := source.Transpose(0, 2, 1)
			runtimeWeight := tmp.Persist()
			m.runtimeWeights[canonical] = runtimeWeight
			return runtimeWeight
		}
	}
	return source
}

// prefetchLayer asks the shared weight cache to load all tensors for the layer
// together, opening each shard at most once before Scoped execution.
func (m *Model) prefetchLayer(i int) {
	if i < 0 || i >= m.cfg.numLayers {
		panic(fmt.Sprintf("qwen3.5: layer index %d out of range", i))
	}
	if m.layerLoaded[i] {
		return
	}
	canons := make([]string, 0, len(m.layerTensors[i]))
	for _, canonical := range m.layerTensors[i] {
		if m.overrides[canonical] == nil {
			canons = append(canons, canonical)
		}
	}
	if err := m.weights.Load(canons...); err != nil {
		panic(&mlx.Error{Msg: err.Error()})
	}
	m.layerLoaded[i] = true
}

func canonicalLayer(canonical string) (int, bool) {
	if !strings.HasPrefix(canonical, "layers.") {
		return 0, false
	}
	name := strings.TrimPrefix(canonical, "layers.")
	idx, _, ok := strings.Cut(name, ".")
	if !ok {
		return 0, false
	}
	layer, err := strconv.Atoi(idx)
	return layer, err == nil && layer >= 0
}

func (m *Model) validateRequiredTensors() error {
	type expectedWeight struct {
		name  string
		shape []int
	}
	add := func(name string, shape ...int) error {
		info, ok := m.tensorByCanonical[name]
		if !ok {
			return fmt.Errorf("qwen3.5: required tensor %q is missing", name)
		}
		if shape != nil && !sameShape(info.Shape, shape) {
			return fmt.Errorf("qwen3.5: tensor %q has shape %v, want %v", name, info.Shape, shape)
		}
		return nil
	}
	if err := add("embed_tokens.weight", m.cfg.vocabSize, m.cfg.hiddenSize); err != nil {
		return err
	}
	if err := add("norm.weight", m.cfg.hiddenSize); err != nil {
		return err
	}
	if !m.cfg.tieWordEmbeddings {
		if err := add("lm_head.weight", m.cfg.vocabSize, m.cfg.hiddenSize); err != nil {
			return err
		}
	}
	for i, kind := range m.cfg.layerTypes {
		base := fmt.Sprintf("layers.%d.", i)
		required := []expectedWeight{
			{"input_layernorm.weight", []int{m.cfg.hiddenSize}},
			{"post_attention_layernorm.weight", []int{m.cfg.hiddenSize}},
			{"mlp.gate_proj.weight", []int{m.cfg.intermediateSize, m.cfg.hiddenSize}},
			{"mlp.up_proj.weight", []int{m.cfg.intermediateSize, m.cfg.hiddenSize}},
			{"mlp.down_proj.weight", []int{m.cfg.hiddenSize, m.cfg.intermediateSize}},
		}
		if kind == "full_attention" {
			required = append(required,
				expectedWeight{"self_attn.q_proj.weight", []int{2 * m.cfg.numHeads * m.cfg.headDim, m.cfg.hiddenSize}},
				expectedWeight{"self_attn.k_proj.weight", []int{m.cfg.numKVHeads * m.cfg.headDim, m.cfg.hiddenSize}},
				expectedWeight{"self_attn.v_proj.weight", []int{m.cfg.numKVHeads * m.cfg.headDim, m.cfg.hiddenSize}},
				expectedWeight{"self_attn.o_proj.weight", []int{m.cfg.hiddenSize, m.cfg.numHeads * m.cfg.headDim}},
				expectedWeight{"self_attn.q_norm.weight", []int{m.cfg.headDim}},
				expectedWeight{"self_attn.k_norm.weight", []int{m.cfg.headDim}},
			)
		} else {
			keySize := m.cfg.numKeyHeads * m.cfg.keyHeadDim
			valueSize := m.cfg.numValueHeads * m.cfg.valueHeadDim
			convSize := 2*keySize + valueSize
			required = append(required,
				expectedWeight{"linear_attn.in_proj_qkv.weight", []int{2*keySize + valueSize, m.cfg.hiddenSize}},
				expectedWeight{"linear_attn.in_proj_z.weight", []int{valueSize, m.cfg.hiddenSize}},
				expectedWeight{"linear_attn.in_proj_b.weight", []int{m.cfg.numValueHeads, m.cfg.hiddenSize}},
				expectedWeight{"linear_attn.in_proj_a.weight", []int{m.cfg.numValueHeads, m.cfg.hiddenSize}},
				expectedWeight{"linear_attn.dt_bias", []int{m.cfg.numValueHeads}},
				expectedWeight{"linear_attn.A_log", []int{m.cfg.numValueHeads}},
				expectedWeight{"linear_attn.norm.weight", []int{m.cfg.valueHeadDim}},
				expectedWeight{"linear_attn.out_proj.weight", []int{m.cfg.hiddenSize, valueSize}},
			)
			convName := base + "linear_attn.conv1d.weight"
			info, ok := m.tensorByCanonical[convName]
			if !ok {
				return fmt.Errorf("qwen3.5: required tensor %q is missing", convName)
			}
			hfShape := []int{convSize, 1, m.cfg.convKernelSize}
			mlxShape := []int{convSize, m.cfg.convKernelSize, 1}
			if !sameShape(info.Shape, hfShape) && !sameShape(info.Shape, mlxShape) {
				return fmt.Errorf("qwen3.5: tensor %q has shape %v, want %v or %v", convName, info.Shape, hfShape, mlxShape)
			}
		}
		for _, req := range required {
			if err := add(base+req.name, req.shape...); err != nil {
				return err
			}
		}
	}
	return nil
}

func isModelTensor(canonical string) bool {
	return canonical == "embed_tokens.weight" || canonical == "norm.weight" ||
		canonical == "lm_head.weight" || strings.HasPrefix(canonical, "layers.")
}

func isZeroCenteredNorm(canonical string) bool {
	return canonical == "norm.weight" ||
		strings.HasSuffix(canonical, ".input_layernorm.weight") ||
		strings.HasSuffix(canonical, ".post_attention_layernorm.weight") ||
		strings.HasSuffix(canonical, ".self_attn.q_norm.weight") ||
		strings.HasSuffix(canonical, ".self_attn.k_norm.weight")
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
