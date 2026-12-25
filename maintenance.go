package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"
)

type maintenanceOptions struct {
	root, model string
	age         time.Duration
	yes, json   bool
}

func (m *maintenanceOptions) commands(root *cobra.Command, run func(*cobra.Command, []string) error) {
	inv := &cobra.Command{Use: "inventory", Short: "Inspect artifacts and leftover files", Args: cobra.NoArgs, RunE: run}
	inv.Flags().StringVar(&m.root, "root", "", "Additional directory to scan")
	purge := &cobra.Command{Use: "purge-partials", Short: "Preview or remove incomplete downloads", Args: cobra.NoArgs, RunE: run}
	purge.Flags().StringVar(&m.model, "model", "", "Exact model ID")
	purge.Flags().DurationVar(&m.age, "older-than", 0, "Minimum time since last modification (e.g. 24h)")
	purge.Flags().BoolVar(&m.yes, "yes", false, "Delete listed partials instead of previewing")
	for _, cmd := range []*cobra.Command{inv, purge} {
		cmd.Flags().BoolVar(&m.json, "json", false, "Emit JSON lines")
		root.AddCommand(cmd)
	}
}

func (m maintenanceOptions) run(cmd *cobra.Command, db *store) error {
	now := time.Now().UTC()
	ctx := cmd.Context()
	items, err := db.catalog(ctx, now)
	if err != nil {
		return err
	}
	out := cmd.OutOrStdout()
	if cmd.Name() == "inventory" {
		items, err = discover(ctx, items, m.root)
	} else {
		items, err = m.purge(ctx, db, items)
	}
	if m.json {
		enc := json.NewEncoder(out)
		for _, item := range items {
			if writeErr := enc.Encode(item); writeErr != nil {
				return errors.Join(err, writeErr)
			}
		}
		return err
	}
	return errors.Join(err, printInventory(out, items))
}

func printInventory(out io.Writer, items []entry) error {
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	fmt.Fprintln(w, "STATE\tMODEL\tBYTES\tSIZE\tAGE\tATTEMPT\tOUTCOME\tATTEMPT_TIME\tCOMPLETED_AT\tREPO\tREVISION\tSHA256\tPATH")
	for _, i := range items {
		size, age := "-", "-"
		if i.Size != nil {
			size = fmt.Sprint(*i.Size)
		}
		if i.Age != nil {
			age = (time.Duration(*i.Age) * time.Second).String()
		}
		fmt.Fprintf(w, "%s\t%s\t%d\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			i.State, i.ModelID, i.Present, size, age, i.Attempt, i.Outcome, i.AttemptTime, i.Completed, i.Repo, i.Revision, i.SHA256, i.Path)
	}
	return w.Flush()
}
