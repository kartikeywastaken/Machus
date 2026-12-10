// Package pyengine runs a model through a Python helper (mlx-lm) for
// architectures Machus has no native Go implementation of.
//
// Machus keeps the method (prompts, directions, search, scoring, saving); the
// helper only runs the model: chat rendering and tokenization with the
// model's own tokenizer, hidden states at the last token of every layer,
// first-token log-probabilities, greedy generation, and in-memory weight
// edits. It speaks JSON lines over stdin/stdout and passes large arrays as
// safetensors files in a temporary folder.
package pyengine

import (
	"bufio"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

	"github.com/kartikeywastaken/machus/internal/mlx"
)

//go:embed engine.py
var script string

// Info describes the model the engine loaded.
type Info struct {
	NumLayers int     `json:"num_layers"`
	ModelType string  `json:"model_type"`
	EOS       []int32 `json:"eos"`
	BOSToken  string  `json:"bos_token"`
	Backend   string  `json:"backend"`
}

// Engine is a running Python helper with one model loaded.
type Engine struct {
	Info

	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	dir  string
	errs *tail
	n    int
	eos  map[int32]bool
}

// DefaultPython is the interpreter used when none is given: $MACHUS_PYTHON,
// else python3.
func DefaultPython() string {
	if p := os.Getenv("MACHUS_PYTHON"); p != "" {
		return p
	}
	return "python3"
}

// Start launches the helper with the given Python and loads the model.
func Start(python, modelDir string) (*Engine, error) {
	dir, err := os.MkdirTemp("", "machus-pyengine-")
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, "engine.py")
	if err := os.WriteFile(path, []byte(script), 0o600); err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	cmd := exec.Command(python, "-I", "-u", path)
	in, err := cmd.StdinPipe()
	if err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	errs := &tail{max: 30}
	cmd.Stderr = errs
	if err := cmd.Start(); err != nil {
		os.RemoveAll(dir)
		return nil, fmt.Errorf("starting %s: %w (set --python or MACHUS_PYTHON to a Python with mlx-lm)", python, err)
	}
	e := &Engine{cmd: cmd, in: in, out: bufio.NewReaderSize(out, 1<<20), dir: dir, errs: errs}
	abs, _ := filepath.Abs(modelDir)
	if err := e.call(map[string]any{"cmd": "load", "model": abs}, &e.Info); err != nil {
		e.Close()
		if strings.Contains(err.Error(), "No module named") || strings.Contains(err.Error(), "exited") {
			return nil, fmt.Errorf("%w\nthe Python engine needs mlx-lm: %s -m pip install mlx-lm (or point --python / MACHUS_PYTHON at a Python that has it)", err, python)
		}
		return nil, err
	}
	e.eos = map[int32]bool{}
	for _, id := range e.EOS {
		e.eos[id] = true
	}
	return e, nil
}

// Close stops the helper and removes its temporary files.
func (e *Engine) Close() {
	if e == nil || e.cmd == nil {
		return
	}
	fmt.Fprintln(e.in, `{"cmd": "quit"}`)
	e.in.Close()
	e.cmd.Wait()
	os.RemoveAll(e.dir)
	e.cmd = nil
}

func (e *Engine) call(req map[string]any, reply any) error {
	if e.cmd == nil {
		return fmt.Errorf("python engine is closed")
	}
	b, err := json.Marshal(req)
	if err != nil {
		return err
	}
	if _, err := e.in.Write(append(b, '\n')); err != nil {
		return e.dead(err)
	}
	line, err := e.out.ReadBytes('\n')
	if err != nil {
		return e.dead(err)
	}
	var r struct {
		OK    json.RawMessage `json:"ok"`
		Error string          `json:"error"`
	}
	if err := json.Unmarshal(line, &r); err != nil {
		return fmt.Errorf("python engine: bad reply %q", truncate(string(line), 200))
	}
	if r.Error != "" {
		return fmt.Errorf("python engine: %s", r.Error)
	}
	if reply != nil {
		return json.Unmarshal(r.OK, reply)
	}
	return nil
}

func (e *Engine) dead(err error) error {
	return fmt.Errorf("python engine exited (%v); last output:\n%s", err, e.errs.String())
}

func (e *Engine) tmp(name string) string {
	e.n++
	return filepath.Join(e.dir, fmt.Sprintf("%d-%s.safetensors", e.n, name))
}

func (e *Engine) loadArray(path, name string) (*mlx.Array, error) {
	arrs, _, err := mlx.LoadSafetensors(path)
	if err != nil {
		return nil, err
	}
	a, ok := arrs[name]
	if !ok {
		return nil, fmt.Errorf("python engine: %s missing from %s", name, path)
	}
	for k, v := range arrs {
		if k != name {
			v.Free()
		}
	}
	a.Eval() // read it now, then the file can go
	os.Remove(path)
	return a, nil
}

// IsEOS reports whether id ends generation.
func (e *Engine) IsEOS(id int32) bool { return e.eos[id] }

// ApplyChat renders a conversation with the model's own chat template
// (transformers). thinking: nil = template default.
func (e *Engine) ApplyChat(messages []map[string]string, addGenerationPrompt bool, thinking *bool) (string, error) {
	req := map[string]any{"cmd": "chat", "messages": messages, "add_generation_prompt": addGenerationPrompt}
	if thinking != nil {
		req["enable_thinking"] = *thinking
	}
	var r struct{ Text string }
	err := e.call(req, &r)
	return r.Text, err
}

// Encode tokenizes text with the model's tokenizer.
func (e *Engine) Encode(text string, addSpecial bool) ([]int32, error) {
	var r struct{ IDs []int32 }
	err := e.call(map[string]any{"cmd": "encode", "text": text, "add_special_tokens": addSpecial}, &r)
	return r.IDs, err
}

// Decode turns token ids into text (special tokens kept, like mlx-lm).
func (e *Engine) Decode(ids []int32) (string, error) {
	var r struct{ Text string }
	err := e.call(map[string]any{"cmd": "decode", "ids": ids}, &r)
	return r.Text, err
}

// ResidualMeans returns the mean over prompts of the hidden state at the
// last token after the embedding and after every layer: float32
// [layers+1, hidden]. batch > 1 runs prompts of equal length together.
func (e *Engine) ResidualMeans(prompts [][]int32, batch int) (*mlx.Array, error) {
	out := e.tmp("means")
	if err := e.call(map[string]any{"cmd": "residual_means", "prompts": prompts, "out": out, "batch": batch}, nil); err != nil {
		return nil, err
	}
	return e.loadArray(out, "means")
}

// LogProbs returns first-token log-probabilities, float32 [N, vocab].
// batch > 1 runs prompts of equal length together.
func (e *Engine) LogProbs(prompts [][]int32, batch int) (*mlx.Array, error) {
	out := e.tmp("logprobs")
	if err := e.call(map[string]any{"cmd": "logprobs", "prompts": prompts, "out": out, "batch": batch}, nil); err != nil {
		return nil, err
	}
	return e.loadArray(out, "logprobs")
}

// Generate returns greedy continuations (at most maxTokens, stop token
// excluded). batch > 1 generates that many replies at once (mlx-lm's
// BatchGenerator); batch 1 runs one prompt at a time like mlx-heretic. A
// reply ends early at its first stopMarker (nil = never).
func (e *Engine) Generate(prompts [][]int32, maxTokens, batch int, stopMarkers []string) ([][]int32, error) {
	var r struct{ Tokens [][]int32 }
	err := e.call(map[string]any{"cmd": "generate", "prompts": prompts, "max_tokens": maxTokens,
		"batch": batch, "stop_markers": stopMarkers}, &r)
	return r.Tokens, err
}

// Edit is one weight edit: W <- W - Alpha * V (Vᵀ W) on the tensor with
// canonical name Name (see modelio.Checkpoint.Canonical).
type Edit struct {
	Name  string
	Alpha float64
	V     *mlx.Array // float32 [hidden]
}

// SetEdits undoes the previous edits and applies these (nil = original
// model), in the weights' dtype like mlx-heretic.
func (e *Engine) SetEdits(edits []Edit) error {
	req := map[string]any{"cmd": "set_edits", "edits": []any{}}
	if len(edits) > 0 {
		vecs := map[string]*mlx.Array{}
		var list []map[string]any
		for i, ed := range edits {
			key := fmt.Sprintf("v%d", i)
			vecs[key] = ed.V
			list = append(list, map[string]any{"name": ed.Name, "alpha": ed.Alpha, "v": key})
		}
		path := e.tmp("vectors")
		if err := mlx.SaveSafetensors(path, vecs, nil); err != nil {
			return err
		}
		defer os.Remove(path)
		req["edits"], req["vectors"] = list, path
	}
	return e.call(req, nil)
}

// tail keeps the last lines written to it (the helper's stderr).
type tail struct {
	mu    sync.Mutex
	max   int
	lines []string
	part  string
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	s := t.part + string(p)
	parts := strings.Split(s, "\n")
	t.part = parts[len(parts)-1]
	for _, l := range parts[:len(parts)-1] {
		t.lines = append(t.lines, l)
		if len(t.lines) > t.max {
			t.lines = t.lines[1:]
		}
	}
	return len(p), nil
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.Join(append(append([]string(nil), t.lines...), t.part), "\n")
}

func truncate(s string, n int) string {
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}
