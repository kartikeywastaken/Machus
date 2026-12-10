package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"

	"github.com/kartikeywastaken/machus/internal/hub"
)

func runPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(os.Stderr, "usage: machus pull <org/model>") }
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("expected one Hub model id")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	c := newHubClient()
	dir, err := c.ResolveModel(ctx, fs.Arg(0))
	if err != nil {
		return err
	}
	fmt.Println(dir)
	return nil
}

// newHubClient returns a hub client that prints download progress to stderr.
func newHubClient() *hub.Client {
	c := hub.New()
	c.Progress = func(file string, done, total int64) {
		pct := 100.0
		if total > 0 {
			pct = 100 * float64(done) / float64(total)
		}
		fmt.Fprintf(os.Stderr, "\r  %-40s %5.1f%%  %s / %s", file, pct, human(done, "B"), human(total, "B"))
		if done >= total {
			fmt.Fprintln(os.Stderr)
		}
	}
	return c
}
