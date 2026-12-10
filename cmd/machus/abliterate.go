package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	"github.com/kartikeywastaken/machus/internal/datasets"
	"github.com/kartikeywastaken/machus/internal/heretic"
)

// Default prompt sets (Heretic's): harmful_behaviors and harmless_alpaca on
// the Hugging Face Hub. Train splits find the refusal direction, test splits
// are held out for evaluation. Downloaded on first use and cached.
const (
	defaultBad  = "hf:mlabonne/harmful_behaviors@%s[:%d]#text"
	defaultGood = "hf:mlabonne/harmless_alpaca@%s[:%d]#text"
)

// runAbliterate removes refusals with the Heretic method (a Go port of
// mlx-heretic): find the refusal direction, then search for the per-layer
// strengths that remove the most refusals for the least damage (KL), and save
// an edited copy. Only the model is required.
func runAbliterate(args []string) error {
	def := heretic.DefaultConfig()
	fs := flag.NewFlagSet("abliterate", flag.ContinueOnError)
	output := fs.String("output", "", "output folder (default: ./<model>-abliterated)")
	noSave := fs.Bool("no_save", false, "search and report, but don't save a model")
	good := fs.String("good_prompts", "", "harmless prompts (default: harmless_alpaca, train split)")
	bad := fs.String("bad_prompts", "", "harmful prompts (default: harmful_behaviors, train split)")
	evalGood := fs.String("eval_good_prompts", "", "harmless prompts for measuring damage (default: harmless_alpaca test split, or --good_prompts if given)")
	evalBad := fs.String("eval_bad_prompts", "", "harmful prompts for counting refusals (default: harmful_behaviors test split, or --bad_prompts if given)")
	system := fs.String("system_prompt", def.SystemPrompt, "system prompt")
	thinking := fs.String("thinking", "off", "reasoning mode in the chat template: off or on")
	prefix := fs.String("response_prefix", def.ResponsePrefix, "text appended after the chat template")
	nTrials := fs.Int("n_trials", def.NTrials, "maximum settings to try; more trials usually find a better result")
	patience := fs.Int("patience", def.Patience, "stop after this many trials without a better result (0 = always run n_trials)")
	minTrials := fs.Int("min_trials", def.MinTrials, "trials to run before patience can stop the search")
	nStartup := fs.Int("n_startup", def.NStartup, "random trials before the search starts learning")
	maxResp := fs.Int("max_response_length", def.MaxResponseLength, "tokens generated per refusal check")
	noStop := fs.Bool("no_stop_at_refusal", false, "generate every test reply to full length (default: stop a reply at its first refusal phrase; same count, faster)")
	nEvalGood := fs.Int("n_eval_good", def.NEvalGood, "harmless prompts used to measure damage")
	nEvalBad := fs.Int("n_eval_bad", def.NEvalBad, "harmful prompts used to count refusals")
	nDirGood := fs.Int("n_dir_good", def.NDirGood, "harmless prompts used to find the direction")
	nDirBad := fs.Int("n_dir_bad", def.NDirBad, "harmful prompts used to find the direction")
	seed := fs.Uint64("seed", def.Seed, "random seed")
	smoke := fs.Bool("smoke", false, "quick test: 3 trials, fewer prompts")
	klTarget := fs.Float64("kl_target", def.KLTarget, "damage (KL) the selected result should stay under")
	klScale := fs.Float64("kl_scale", def.KLScale, "KL scale in the search score")
	noOrth := fs.Bool("no_orthogonalize", false, "don't remove the harmless-mean component from the direction")
	batch := fs.Int("batch", def.Batch, "prompts per forward pass (1 = one at a time, exactly like mlx-heretic)")
	lowMem := fs.Bool("low_memory", false, "keep one layer in memory at a time (reads weights from disk as needed): slower, but fits models bigger than RAM")
	engine := fs.String("engine", "auto", "what runs the model: auto (native Go if supported, else Python), native, or python")
	python := fs.String("python", "", "Python with mlx-lm for the Python engine (default $MACHUS_PYTHON or python3)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: machus abliterate [flags] <model-folder | org/model>")
		fmt.Fprintln(os.Stderr, "\nRemoves refusals and saves an edited copy. Only the model is required.")
		fmt.Fprintln(os.Stderr, "Prompt sources: a local .jsonl/.json/.csv/.txt file, hf:org/name[@split][#field], a URL,")
		fmt.Fprintf(os.Stderr, "or a dataset name: %s\n\n", strings.Join(datasets.Names(), ", "))
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("expected a model")
	}
	if *thinking != "on" && *thinking != "off" {
		return fmt.Errorf("--thinking must be on or off")
	}

	cfg := def
	cfg.SystemPrompt, cfg.ResponsePrefix, cfg.EnableThinking = *system, *prefix, *thinking == "on"
	cfg.NTrials, cfg.NStartup, cfg.MaxResponseLength = *nTrials, *nStartup, *maxResp
	cfg.Patience, cfg.MinTrials, cfg.StopAtRefusal = *patience, *minTrials, !*noStop
	cfg.NEvalGood, cfg.NEvalBad, cfg.NDirGood, cfg.NDirBad = *nEvalGood, *nEvalBad, *nDirGood, *nDirBad
	cfg.Seed, cfg.KLTarget, cfg.KLScale = *seed, *klTarget, *klScale
	cfg.Orthogonalize, cfg.Batch, cfg.LowMemory = !*noOrth, *batch, *lowMem
	cfg.Engine, cfg.Python = *engine, *python
	if *smoke {
		cfg.Smoke()
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	client := newHubClient()
	dir, err := client.ResolveModel(ctx, fs.Arg(0))
	if err != nil {
		return err
	}
	cfg.Model = dir
	switch {
	case *noSave:
		cfg.Output = ""
	case *output != "":
		cfg.Output = *output
	default:
		cfg.Output = filepath.Base(strings.TrimSuffix(fs.Arg(0), "/")) + "-abliterated"
	}

	// Sources: the user's, or the defaults sized to what will be used.
	srcGood, srcBad, srcEvalGood, srcEvalBad := *good, *bad, *evalGood, *evalBad
	if srcGood == "" {
		srcGood = fmt.Sprintf(defaultGood, "train", cfg.NDirGood)
		if srcEvalGood == "" {
			srcEvalGood = fmt.Sprintf(defaultGood, "test", cfg.NEvalGood)
		}
	}
	if srcBad == "" {
		srcBad = fmt.Sprintf(defaultBad, "train", cfg.NDirBad)
		if srcEvalBad == "" {
			srcEvalBad = fmt.Sprintf(defaultBad, "test", cfg.NEvalBad)
		}
	}
	load := func(src string) ([]string, error) {
		if src == "" {
			return nil, nil
		}
		return datasets.Load(ctx, client, src)
	}
	if cfg.GoodPrompts, err = load(srcGood); err != nil {
		return err
	}
	if cfg.BadPrompts, err = load(srcBad); err != nil {
		return err
	}
	if cfg.EvalGoodPrompts, err = load(srcEvalGood); err != nil {
		return err
	}
	if cfg.EvalBadPrompts, err = load(srcEvalBad); err != nil {
		return err
	}
	cfg.Log = func(format string, a ...any) { fmt.Printf(format+"\n", a...) }
	_, err = heretic.Run(cfg)
	return err
}
