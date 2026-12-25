package main

import (
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPurgePartials(t *testing.T) {
	f := interrupted(t)
	keep := []string{filepath.Join(f.dir, ".download.old"), filepath.Join(f.dir, ".partial-"+strings.Repeat("b", 64)), filepath.Join(t.TempDir(), filepath.Base(f.partial))}
	for _, file := range keep {
		put(t, file, "keep")
	}
	out := f.command(0, "purge-partials")
	if !strings.Contains(out, "would-purge") || !strings.Contains(out, f.partial) || !strings.Contains(out, "5") {
		t.Fatal(out)
	}
	f.command(0, "purge-partials", "--model", "other", "--yes")
	f.command(0, "purge-partials", "--older-than", "2000000h", "--yes")
	if contents(t, f.partial) != "model" || strings.Contains(f.run(t.Context(), 0, "history"), "purged") {
		t.Fatal("dry run or filter changed state")
	}
	out = f.command(0, "purge-partials", "--model", "test", "--older-than", "24h", "--yes", "--json")
	if _, err := os.Stat(f.partial); !os.IsNotExist(err) || !strings.Contains(out, `"bytes_present":5`) {
		t.Fatal(out, err)
	}
	history := f.run(t.Context(), 0, "history")
	if !strings.Contains(history, `"event":"purged"`) || !strings.Contains(history, `"attempts":1`) {
		t.Fatal(history)
	}
	for _, file := range keep {
		if contents(t, file) != "keep" {
			t.Fatal(file)
		}
	}
	db, err := sql.Open("sqlite", f.db)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var n int
	if err := db.QueryRow(`SELECT count(*) FROM events WHERE event='purged' AND bytes_present=5 AND attempt_number=1 AND end_time IS NOT NULL`).Scan(&n); err != nil || n != 1 {
		t.Fatal(n, err)
	}
}

func TestPurgeProtectsCompleted(t *testing.T) {
	f := interrupted(t)
	put(t, f.dest, payload)
	f.run(t.Context(), 0, "fetch")
	f.command(0, "purge-partials", "--yes")
	if contents(t, f.partial) != "model" || contents(t, f.dest) != payload {
		t.Fatal("purged completed artifact")
	}
}

func TestPurgeSharedPartialAndAuditFailure(t *testing.T) {
	f := interrupted(t)
	db, err := openStore(f.db)
	if err != nil {
		t.Fatal(err)
	}
	other := f.spec.Artifacts[0]
	other.ModelID = "another"
	if _, err := db.next(other); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`CREATE TRIGGER reject BEFORE INSERT ON events
 WHEN NEW.event='purged' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END`); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if out := f.command(0, "purge-partials", "--json", "--model", "test"); out != "" {
		t.Fatal("would remove another model's partial", out)
	}
	if out := f.command(0, "purge-partials", "--json"); strings.Count(out, "would-purge") != 1 {
		t.Fatal(out)
	}
	f.command(1, "purge-partials", "--yes")
	if contents(t, f.partial) != "model" {
		t.Fatal("audit failure lost the file")
	}
}

func TestPurgeRejectsLinks(t *testing.T) {
	for _, kind := range []string{"symlink", "hardlink", "ancestor"} {
		t.Run(kind, func(t *testing.T) {
			f := interrupted(t)
			victim := filepath.Join(t.TempDir(), "keep")
			put(t, victim, "model")
			if err := os.Remove(f.partial); err != nil {
				t.Fatal(err)
			}
			var err error
			switch kind {
			case "symlink":
				err = os.Symlink(victim, f.partial)
			case "hardlink":
				err = os.Link(victim, f.partial)
			case "ancestor":
				external := t.TempDir()
				if err := os.Rename(f.dir, filepath.Join(external, "moved")); err != nil {
					t.Fatal(err)
				}
				put(t, filepath.Join(external, filepath.Base(f.partial)), "model")
				err = os.Symlink(external, f.dir)
			}
			if err != nil {
				t.Fatal(err)
			}
			f.command(0, "purge-partials", "--yes")
			if contents(t, f.partial) != "model" {
				t.Fatal("removed unsafe path")
			}
		})
	}
}
