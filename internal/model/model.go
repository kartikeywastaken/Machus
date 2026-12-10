// Package model defines what every supported model family provides (the
// shared contract) and a registry that picks the family
// for a model folder from config.json's model_type.
package model

import (
	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/modelio"
)

// Model is a loaded language model Machus can run, observe and edit.
type Model interface {
	// Checkpoint is the opened model folder (config, tensors, layers, writers).
	Checkpoint() *modelio.Checkpoint

	// NumLayers is the number of decoder layers.
	NumLayers() int

	// NewCache makes empty generation state for `batch` sequences.
	NewCache(batch int) Cache

	// Forward runs tokens [batch, seq] int32 and returns logits [batch, seq, vocab].
	// pad: nil, or bool [batch, seq] with true = real token. Batches are LEFT-padded,
	//      so pad is false only at the start of shorter sequences.
	// cache: nil for a one-off pass, or a cache from NewCache; tokens then continue the
	//      cached sequences and the cache is updated (prefill, then one token at a time).
	// hooks: nil, or callbacks to observe/modify the residual stream.
	// Must equal Head(Layer(n-1, ... Layer(0, Embed(tokens)) ...)).
	Forward(tokens, pad *mlx.Array, cache Cache, hooks *Hooks) *mlx.Array

	// Layer-by-layer execution, used by the low-memory profile (one layer's weights
	// in memory at a time). h is the residual stream [batch, seq, hidden].
	Embed(tokens *mlx.Array) *mlx.Array
	Layer(i int, h, pad *mlx.Array, cache Cache, hooks *Hooks) *mlx.Array
	Head(h *mlx.Array) *mlx.Array // final norm + output projection -> logits

	// ReleaseLayer drops layer i's weight buffers. They are re-read lazily from disk the
	// next time the layer runs. No-op if already released.
	ReleaseLayer(i int)

	// Weight returns a parameter by canonical name (modelio.Checkpoint.Canonical), in
	// runtime form. SetWeight replaces it (same shape and dtype); bake-in uses this to
	// evaluate an edited model without writing files.
	Weight(canonical string) (*mlx.Array, bool)
	SetWeight(canonical string, w *mlx.Array) error

	// Free releases all weights.
	Free()
}

// Cache is per-sequence generation state (KV for attention layers, conv + recurrent
// state for linear-attention layers, ...).
type Cache interface {
	Offset() int // tokens processed so far
	Free()
}

// Hooks let callers observe and modify the residual stream during Forward/Layer.
// A callback returns nil to leave the value unchanged, or a replacement array of the
// same shape and dtype.
type Hooks struct {
	// Residual is called with the residual stream AFTER layer i (layer -1 = embedding
	// output). Shape [batch, seq, hidden]. Direction finding reads it here.
	Residual func(layer int, h *mlx.Array) *mlx.Array

	// WriterOutput is called with the output of each residual-writing matrix, just
	// before it is added to the residual stream. Shape [batch, seq, hidden].
	// kind is modelio.WriterAttention / WriterLinearAttention / WriterMLP / ...
	// Projecting r out here is a runtime abliteration, mathematically identical to
	// baking W <- W - r(r^T W) into that matrix.
	WriterOutput func(layer int, kind modelio.WriterKind, y *mlx.Array) *mlx.Array
}

// Loader builds a Model from an opened checkpoint. Families register one in init().
type Loader func(ck *modelio.Checkpoint, opts LoadOptions) (Model, error)

// LoadOptions is reserved for later (quantization, device). Empty for now.
type LoadOptions struct{}
