package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"time"

	"github.com/kartikeywastaken/machus/internal/mlx"
	"github.com/kartikeywastaken/machus/internal/model"
	"github.com/kartikeywastaken/machus/internal/tokenizer"
)

// runBench measures generation speed: prefill time and decode tokens/second
// for each batch size. Decode speed for one sequence is limited by memory
// bandwidth (every token reads all the weights), so batching is where the
// throughput comes from.
func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	batches := fs.String("batch", "1,4,8,16", "comma-separated batch sizes")
	tokens := fs.Int("tokens", 64, "tokens to generate per sequence")
	profile := fs.Int("profile", 0, "also time each layer kind during decoding at this batch size (0 = off)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: machus bench [flags] <model-folder | org/model>")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("expected a model")
	}
	var sizes []int
	for _, s := range strings.Split(*batches, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 1 {
			return fmt.Errorf("bad --batch %q", *batches)
		}
		sizes = append(sizes, n)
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
	text, err := tok.ApplyChat([]tokenizer.Message{{Role: "user", Content: "Write a short paragraph about the history of Paris."}}, true, tokenizer.ThinkingOff)
	if err != nil {
		return err
	}
	ids := tok.Encode(text, false)
	m, err := model.Load(dir, model.LoadOptions{})
	if err != nil {
		return err
	}
	defer m.Free()

	run := func(B, n int) (prefill, decode float64) {
		prompts := make([][]int32, B)
		for b := range prompts {
			prompts[b] = ids
		}
		start := time.Now()
		var first time.Time
		model.Generate(m, prompts, model.GenerateOptions{
			MaxTokens: n,
			OnStep: func(step int, _ []int32) {
				if step == 0 {
					first = time.Now()
				}
			},
		})
		return first.Sub(start).Seconds(), time.Since(first).Seconds()
	}

	t0 := time.Now()
	run(1, 2) // reads the weights from disk
	fmt.Printf("load + warm-up: %.1fs (prompt %d tokens)\n\n", time.Since(t0).Seconds(), len(ids))
	fmt.Printf("%6s %10s %14s %16s %9s\n", "batch", "prefill", "tok/s (each)", "tok/s (total)", "peak GB")
	for _, B := range sizes {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		mlx.Synchronize()
		mlx.ClearCache()
		mlx.ResetPeakMemory()
		pre, dec := run(B, *tokens)
		each := float64(*tokens-1) / dec
		fmt.Printf("%6d %9.2fs %14.2f %16.1f %9.1f\n", B, pre, each, each*float64(B), float64(mlx.PeakMemory())/1e9)
	}
	if *profile > 0 {
		profileDecode(m, ids, *profile, *tokens)
	}
	return nil
}

// profileDecode times each decode step layer by layer by forcing the GPU to
// finish after every layer (the Residual hook). Forcing adds a little
// overhead, so the total is slightly above the unprofiled speed; the split
// shows where the time goes.
func profileDecode(m model.Model, ids []int32, B, n int) {
	kinds := map[string]time.Duration{}
	kindOf := func(i int) string {
		if i < 0 {
			return "embed"
		}
		if m.Checkpoint().Layers[i].Kind == "linear_attention" {
			return "linear-attention layers"
		}
		return "full-attention layers"
	}
	decoding := false
	var last time.Time
	steps := 0
	prompts := make([][]int32, B)
	for b := range prompts {
		prompts[b] = ids
	}
	model.Generate(m, prompts, model.GenerateOptions{
		MaxTokens: n,
		Hooks: &model.Hooks{Residual: func(i int, h *mlx.Array) *mlx.Array {
			if !decoding {
				return nil
			}
			if i < 0 {
				last = time.Now()
			}
			mlx.Eval(h)
			now := time.Now()
			kinds[kindOf(i)] += now.Sub(last)
			last = now
			return nil
		}},
		OnStep: func(step int, _ []int32) {
			if decoding {
				kinds["output head + pick token"] += time.Since(last)
				steps++
			}
			decoding = true
		},
	})
	var total time.Duration
	for _, d := range kinds {
		total += d
	}
	fmt.Printf("\ndecode profile, batch %d, %d steps (%.0f ms per step):\n", B, steps, float64(total.Milliseconds())/float64(steps))
	for _, k := range []string{"embed", "linear-attention layers", "full-attention layers", "output head + pick token"} {
		fmt.Printf("  %-26s %7.1f ms/step  %5.1f%%\n", k, float64(kinds[k].Microseconds())/1e3/float64(steps), 100*float64(kinds[k])/float64(total))
	}
}
