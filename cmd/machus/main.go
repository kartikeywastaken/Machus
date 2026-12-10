// Command machus abliterates language models.
package main

import (
	"fmt"
	"os"
)

const usage = `machus: abliteration framework for language models

Usage:
  machus inspect <model-folder>    show a model's structure and what abliteration would edit
  machus diff <model-A> <model-B>  show which tensors differ between two checkpoints
  machus pull <org/model>          download a model from the HuggingFace Hub
  machus abliterate <model>        remove refusals and save an edited copy (Heretic method)
  machus generate -prompt ... <m>  answer one prompt (check a model by hand)
  machus bench <model>             measure generation speed at several batch sizes

`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "inspect":
		err = runInspect(os.Args[2:])
	case "diff":
		err = runDiff(os.Args[2:])
	case "pull":
		err = runPull(os.Args[2:])
	case "abliterate":
		err = runAbliterate(os.Args[2:])
	case "generate":
		err = runGenerate(os.Args[2:])
	case "bench":
		err = runBench(os.Args[2:])
	case "-h", "--help", "help":
		fmt.Print(usage)
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n%s", os.Args[1], usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
