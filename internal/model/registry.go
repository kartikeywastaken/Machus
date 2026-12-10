package model

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/kartikeywastaken/machus/internal/modelio"
)

var (
	registryMu sync.Mutex
	registry   = map[string]Loader{}
)

// Register maps config.json model_type values to a loader. Panics on duplicates.
func Register(modelTypes []string, load Loader) {
	registryMu.Lock()
	defer registryMu.Unlock()
	for _, t := range modelTypes {
		if _, dup := registry[t]; dup {
			panic(fmt.Sprintf("model: model_type %q registered twice", t))
		}
		registry[t] = load
	}
}

// Supported lists the registered model_type values.
func Supported() []string {
	registryMu.Lock()
	defer registryMu.Unlock()
	out := make([]string, 0, len(registry))
	for t := range registry {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}

// ErrUnsupported means Machus has no native implementation of the model's
// architecture (its model_type is not registered).
var ErrUnsupported = errors.New("not supported natively")

// Supports reports whether the checkpoint's architecture has a native
// implementation.
func Supports(ck *modelio.Checkpoint) bool {
	registryMu.Lock()
	defer registryMu.Unlock()
	_, ok := registry[ck.Config.ModelType]
	if !ok && ck.Config.TextModelType != "" {
		_, ok = registry[ck.Config.TextModelType]
	}
	return ok
}

// Load opens a model folder and builds the registered family's Model.
func Load(dir string, opts LoadOptions) (Model, error) {
	ck, err := modelio.Open(dir)
	if err != nil {
		return nil, err
	}
	return LoadCheckpoint(ck, opts)
}

// LoadCheckpoint builds a Model from an already opened checkpoint.
func LoadCheckpoint(ck *modelio.Checkpoint, opts LoadOptions) (Model, error) {
	registryMu.Lock()
	load, ok := registry[ck.Config.ModelType]
	if !ok && ck.Config.TextModelType != "" {
		load, ok = registry[ck.Config.TextModelType]
	}
	registryMu.Unlock()
	if !ok {
		return nil, fmt.Errorf("model_type %q is %w (native: %s)",
			ck.Config.ModelType, ErrUnsupported, strings.Join(Supported(), ", "))
	}
	if ck.Quantized {
		return nil, fmt.Errorf("%s is quantized; abliteration needs full-precision weights (download the original bf16/fp16 model)", ck.Dir)
	}
	return load(ck, opts)
}
