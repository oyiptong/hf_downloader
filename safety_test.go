package main

import (
	"database/sql"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
)

func TestRejectUnsafeFiles(t *testing.T) {
	for _, kind := range []string{"existing", "symlink", "hardlink", "subdirectory"} {
		t.Run(kind, func(t *testing.T) {
			f := setup(t, func(http.ResponseWriter, *http.Request) { t.Error("unexpected download") })
			victim := filepath.Join(t.TempDir(), "keep")
			put(t, victim, "original")
			var err error
			switch kind {
			case "existing":
				err = os.Mkdir(filepath.Dir(f.dest), 0o700)
				if err == nil {
					put(t, f.dest, "original")
					victim = f.dest
				}
			case "symlink":
				err = os.Symlink(victim, f.partial)
			case "hardlink":
				err = os.Link(victim, f.partial)
			case "subdirectory":
				err = os.Symlink(filepath.Dir(victim), filepath.Dir(f.dest))
			}
			if err != nil {
				t.Fatal(err)
			}
			f.run(t.Context(), 1, "fetch")
			if contents(t, victim) != "original" {
				t.Fatal("foreign file changed")
			}
		})
	}
}

func TestRacingDestination(t *testing.T) {
	var dest string
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) {
		if err := os.WriteFile(dest, []byte("other"), 0o600); err != nil {
			t.Error(err)
		}
		fmt.Fprint(w, payload)
	})
	dest = f.dest
	f.run(t.Context(), 1, "fetch")
	if contents(t, dest) != "other" || contents(t, f.partial) != payload {
		t.Fatal("clobbered a file")
	}
}

func TestWrongRangePreservesPrefix(t *testing.T) {
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Range", "bytes 4-10/11")
		w.WriteHeader(http.StatusPartialContent)
		fmt.Fprint(w, "l bytes")
	})
	put(t, f.partial, "model")
	f.run(t.Context(), 1, "fetch")
	if contents(t, f.partial) != "model" {
		t.Fatal("appended invalid range")
	}
}

func TestMigrationAndProvenance(t *testing.T) {
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Range", "bytes 5-10/11")
		w.WriteHeader(http.StatusPartialContent)
		fmt.Fprint(w, " bytes")
	})
	db, err := sql.Open("sqlite", f.db)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	_, err = db.Exec(`CREATE TABLE downloads(id INTEGER PRIMARY KEY AUTOINCREMENT,url TEXT UNIQUE NOT NULL,downloaded BOOLEAN DEFAULT 0 NOT NULL,date_added TEXT NOT NULL,destination_path TEXT NOT NULL);
 CREATE TABLE download_runs(id INTEGER PRIMARY KEY AUTOINCREMENT,download_id INTEGER NOT NULL,attempt_number INTEGER NOT NULL,start_time TEXT NOT NULL,end_time TEXT NOT NULL,success BOOLEAN NOT NULL,details TEXT,FOREIGN KEY(download_id) REFERENCES downloads(id) ON DELETE CASCADE);
 INSERT INTO downloads VALUES(42,'old',1,'then','path');
 INSERT INTO download_runs VALUES(1,42,1,'then','later',1,'kept');`)
	if err != nil {
		t.Fatal(err)
	}
	put(t, f.partial, "model")
	f.run(t.Context(), 0, "fetch")
	var old, actual string
	var n int
	if err = db.QueryRow(`SELECT details FROM download_runs JOIN downloads ON downloads.id=download_id WHERE url='old'`).Scan(&old); err != nil || old != "kept" {
		t.Fatal(old, err)
	}
	err = db.QueryRow(`SELECT actual_sha256,bytes_transferred FROM events JOIN artifacts ON artifact_id=artifacts.id
 WHERE event='completed' AND bytes_present=5 AND artifacts.size=11 AND start_time LIKE '%Z' AND end_time LIKE '%Z' AND duration_ns>=0`).Scan(&actual, &n)
	if err != nil || n != 6 || actual != f.spec.Artifacts[0].SHA256 {
		t.Fatal(err, n, actual)
	}
}
