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
