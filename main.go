package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"
)

type cli struct {
	in        io.Reader
	out, diag io.Writer
	transport http.RoundTripper
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	context.AfterFunc(ctx, func() { os.Stdin.Close() })
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = time.Minute
	transport.MaxConnsPerHost = 4
	app := cli{os.Stdin, os.Stdout, os.Stderr, transport}
	code := app.run(ctx, os.Args[1:])
	stop()
	os.Exit(code)
}

func (c cli) run(ctx context.Context, args []string) int {
	root := &cobra.Command{Use: "hf_downloader", Short: "Download Hugging Face artifacts", SilenceUsage: true, SilenceErrors: true}
	root.SetIn(c.in)
	root.SetOut(c.out)
	root.SetErr(c.diag)
	root.SetArgs(args)
	var path string
	root.PersistentFlags().StringVar(&path, "db", "downloads.db", "SQLite database path")
	code := 2
	var spec specification
	var old legacy
	var maintenance maintenanceOptions
	run := func(cmd *cobra.Command, args []string) (err error) {
		if path == "" {
			return errors.New("missing database path")
		}
		if cmd.Name() == "fetch" {
			spec, err = parse(c.in)
			if err != nil {
				return err
			}
		}
		if maintenance.age < 0 || (cmd.Flags().Changed("model") && maintenance.model == "") {
			return errors.New("provide a nonnegative age and nonempty model filter")
		}
		code = 1
		var db *store
		switch cmd.Name() {
		case "inventory":
			db, err = connect(path, "ro", false)
		case "purge-partials":
			mode := "ro"
			if maintenance.yes {
				mode = "rw"
			}
			db, err = connect(path, mode, true)
		default:
			db, err = openStore(path)
		}
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, db.Close()) }()
		switch cmd.Name() {
		case "fetch":
			return c.fetch(ctx, db, spec)
		case "history":
			return db.history(c.out)
		case "inventory", "purge-partials":
			return maintenance.run(cmd, db)
		case "load":
			return old.load(db, args)
		case "list":
			return db.list(c.out, old.downloaded)
		case "download":
			return old.download(ctx, db, c)
		default:
			return errors.New("unknown command")
		}
	}
	fetch := &cobra.Command{Use: "fetch", Short: "Fetch verified artifacts from JSON on stdin", Args: cobra.NoArgs, RunE: run}
	history := &cobra.Command{Use: "history", Short: "Show latest verified-engine events as JSON lines", Args: cobra.NoArgs, RunE: run}
	root.AddCommand(fetch, history)
	old.commands(root, run)
	maintenance.commands(root, run)
	if err := root.ExecuteContext(ctx); err != nil {
		if spec.Token != "" {
			fmt.Fprintln(c.diag, "fetch failed")
		} else {
			fmt.Fprintln(c.diag, err)
		}
		return code
	}
	if ctx.Err() != nil {
		return 1
	}
	return 0
}

func (c cli) fetch(ctx context.Context, db *store, spec specification) error {
	enc := json.NewEncoder(c.out)
	var failed bool
	for _, a := range spec.Artifacts {
		if err := ctx.Err(); err != nil {
			return err
		}
		e, err := db.next(a)
		if err != nil {
			return err
		}
		record := func() error {
			e.Duration = time.Since(e.Start).Nanoseconds()
			if spec.Token != "" {
				e.Leftover = strings.ReplaceAll(e.Leftover, spec.Token, "[redacted]")
				e.Error = strings.ReplaceAll(e.Error, spec.Token, "[redacted]")
			}
			if err := db.append(e); err != nil {
				return errors.New("cannot record event")
			}
			if err := enc.Encode(e); err != nil {
				return errors.New("cannot write event")
			}
			return nil
		}
		if err = record(); err != nil {
			return err
		}
		token := ""
		if a.Gated {
			token = spec.Token
		}
		d := transfer{client: c.client(token), url: a.source(), progress: e, record: record}
		err = d.fetch(ctx, a)
		end := time.Now().UTC()
		e.End = &end
		if err != nil {
			failed = true
			if e.Event != "mismatch" {
				e.Event = "failed"
			}
			e.Error = err.Error()
		}
		if err = record(); err != nil {
			return err
		}
	}
	if failed {
		return errors.New("one or more artifacts failed")
	}
	return nil
}
