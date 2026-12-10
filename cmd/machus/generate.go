package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/tokenizer"
)

// runGenerate answers one prompt, streaming the reply. Handy for checking a
// model (or an abliterated copy) by hand.
func runGenerate(args []string) error {
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	prompt := fs.String("prompt", "", "user message")
	system := fs.String("system", "", "system prompt")
	thinking := fs.String("thinking", "default", "default, on or off")
	maxTokens := fs.Int("max-tokens", 512, "maximum tokens to generate")
	temp := fs.Float64("temp", 0, "temperature (0 = greedy)")
	topP := fs.Float64("top-p", 0.95, "top-p (with temperature > 0)")
	topK := fs.Int("top-k", 20, "top-k (with temperature > 0)")
	seed := fs.Uint64("seed", 0, "sampling seed")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: machus generate -prompt \"...\" [flags] <model-folder | org/model>")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *prompt == "" {
		fs.Usage()
		return fmt.Errorf("expected a model and -prompt")
	}
	mode := map[string]tokenizer.Thinking{"default": tokenizer.ThinkingDefault, "on": tokenizer.ThinkingOn, "off": tokenizer.ThinkingOff}
	th, ok := mode[*thinking]
	if !ok {
		return fmt.Errorf("--thinking must be default, on or off")
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	dir, err := newHubClient().ResolveModel(ctx, fs.Arg(0))
	if err != nil {
		return err
	}
	tok, err := tokenizer.Load(dir)
	if err != nil {
		return err
	}
	var msgs []tokenizer.Message
	if *system != "" {
		msgs = append(msgs, tokenizer.Message{Role: "system", Content: *system})
	}
	msgs = append(msgs, tokenizer.Message{Role: "user", Content: *prompt})
	text, err := tok.ApplyChat(msgs, true, th)
	if err != nil {
		return err
	}
	m, err := model.Load(dir, model.LoadOptions{})
	if err != nil {
		return err
	}
	defer m.Free()

	ids := tok.Encode(text, false)
	start := time.Now()
	var first time.Time // when the first token came out (end of prefill)
	var got []int32
	printed := 0
	gens := model.Generate(m, [][]int32{ids}, model.GenerateOptions{
		MaxTokens: *maxTokens, Temperature: float32(*temp), TopP: float32(*topP), TopK: *topK, Seed: *seed,
		Stop: tok.IsEOS,
		OnStep: func(step int, next []int32) {
			if step == 0 {
				first = time.Now()
			}
			if tok.IsEOS(next[0]) {
				return
			}
			got = append(got, next[0])
			s := tok.Decode(got, true)
			if len(s) > printed && !endsMidRune(s) {
				fmt.Print(s[printed:])
				printed = len(s)
			}
		},
	})
	fmt.Println()
	end := time.Now()
	n := len(gens[0].Tokens)
	// Prefill includes reading the weights from disk on the first run.
	pre := first.Sub(start).Seconds()
	fmt.Fprintf(os.Stderr, "[prompt %d tokens: first token after %.2fs | decode %d tokens at %.2f tok/s | total %.1fs, stopped=%v, peak %.1f GB]\n",
		len(ids), pre, max(n-1, 0), float64(max(n-1, 0))/end.Sub(first).Seconds(), end.Sub(start).Seconds(),
		gens[0].Stopped, float64(mlx.PeakMemory())/1e9)
	return nil
}

// endsMidRune reports a trailing U+FFFD from a partially decoded character.
func endsMidRune(s string) bool {
	return len(s) >= 3 && s[len(s)-3:] == "�"
}
