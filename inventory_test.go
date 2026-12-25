package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func (f *fixture) command(want int, args ...string) string {
	f.t.Helper()
	var out, diag bytes.Buffer
	app := cli{out: &out, diag: &diag}
	if got := app.run(f.t.Context(), append(args, "--db", f.db)); got != want {
		f.t.Fatalf("%v: exit %d want %d: %s %s", args, got, want, out.String(), diag.String())
	}
	return out.String()
}

func interrupted(t *testing.T) *fixture {
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "11")
		fmt.Fprint(w, "model")
	})
	f.run(t.Context(), 1, "fetch")
	old := time.Unix(100, 0)
	if err := os.Chtimes(f.partial, old, old); err != nil {
		t.Fatal(err)
	}
	return f
}

func TestInventory(t *testing.T) {
	f := interrupted(t)
	extra := t.TempDir()
	put(t, filepath.Join(extra, "unknown"), "x")
	put(t, filepath.Join(f.dir, "sub", ".download.old"), "old")
	before := contents(t, f.db)
	if err := os.Remove(f.db + ".lock"); err != nil {
		t.Fatal(err)
	}
	out := f.command(0, "inventory", "--json", "--root", extra)
	var states []string
	for line := range strings.Lines(out) {
		var row struct {
			State   string
			Path    string
			Size    int
			Present int `json:"bytes_present"`
			Attempt int
			Outcome string
			Time    time.Time `json:"attempt_time"`
			Age     int64     `json:"age_seconds"`
		}
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			t.Fatal(err)
		}
		states = append(states, row.State)
		if row.State == "partial" && (row.Path != f.partial || row.Size != 11 || row.Present != 5 || row.Attempt != 1 || row.Outcome != "failed" || row.Time.IsZero() || row.Age < 86400) {
			t.Fatal(line)
		}
	}
	if strings.Join(states, ",") != "partial,leftover,leftover" || !strings.Contains(out, "unknown") || !strings.Contains(out, ".download.old") {
		t.Fatal(out)
	}
	if _, err := os.Stat(f.db + ".lock"); !os.IsNotExist(err) || before != contents(t, f.db) {
		t.Fatal("inventory modified the store")
	}
	if err := os.Remove(f.partial); err != nil {
		t.Fatal(err)
	}
	if out = f.command(0, "inventory", "--root", f.dir); !strings.Contains(out, "missing") || strings.Count(out, ".download.old") != 1 {
		t.Fatal(out)
	}
	put(t, f.dest, payload)
	f.run(t.Context(), 0, "fetch")
	out = f.command(0, "inventory", "--json")
	for _, field := range []string{`"state":"complete"`, `"size":11`, f.spec.Artifacts[0].SHA256, `"repo":"org/repo"`, strings.Repeat("a", 40), `"completed_at":"`} {
		if !strings.Contains(out, field) {
			t.Fatal(out)
		}
	}
}
