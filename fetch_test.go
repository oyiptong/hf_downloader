package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const payload = "model bytes"

// Route production URLs to loopback without changing redirect decisions.
type loopback struct{ server *httptest.Server }

func (l loopback) RoundTrip(r *http.Request) (*http.Response, error) {
	u, err := url.Parse(l.server.URL)
	if err != nil {
		return nil, err
	}
	local := r.Clone(r.Context())
	local.Host = r.URL.Host
	local.URL.Host = u.Host
	local.URL.Scheme = u.Scheme
	return l.server.Client().Transport.RoundTrip(local)
}

type fixture struct {
	t                      *testing.T
	app                    cli
	db, dir, partial, dest string
	spec                   specification
	out, diag              bytes.Buffer
}

func setup(t *testing.T, h http.HandlerFunc) *fixture {
	s := httptest.NewServer(h)
	t.Cleanup(s.Close)
	dir := t.TempDir()
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(payload)))
	f := &fixture{t: t, dir: dir, db: filepath.Join(t.TempDir(), "test.db"), partial: filepath.Join(dir, ".partial-"+digest), dest: filepath.Join(dir, "sub", "file")}
	f.spec.Artifacts = []artifact{{ModelID: "test", Repo: "org/repo", Revision: strings.Repeat("a", 40), TargetDir: dir, Filename: "sub/file", SHA256: digest}}
	f.app = cli{out: &f.out, diag: &f.diag, transport: loopback{s}}
	return f
}

func (f *fixture) run(ctx context.Context, want int, command string) string {
	f.t.Helper()
	f.out.Reset()
	data, err := json.Marshal(f.spec)
	if err != nil {
		f.t.Fatal(err)
	}
	f.app.in = bytes.NewReader(data)
	if got := f.app.run(ctx, []string{command, "--db", f.db}); got != want {
		f.t.Fatalf("exit %d want %d: %s %s", got, want, f.out.String(), f.diag.String())
	}
	for line := range strings.Lines(f.out.String()) {
		if !json.Valid([]byte(line)) {
			f.t.Fatal("invalid JSON line")
		}
	}
	return f.out.String()
}

func put(t *testing.T, path, data string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
}

func contents(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestTransfer(t *testing.T) {
	for _, tc := range []struct {
		status                    int
		prefix, body, span, event string
	}{
		{200, "", payload, "", "completed"},
		{206, "model", " bytes", "bytes 5-10/11", "resumed"},
		{200, "old", payload, "", "restarted"},
		{416, payload, "", "bytes */11", "completed"},
	} {
		t.Run(fmt.Sprint(tc.status, tc.prefix), func(t *testing.T) {
			f := setup(t, func(w http.ResponseWriter, r *http.Request) {
				want := ""
				if tc.prefix != "" {
					want = fmt.Sprintf("bytes=%d-", len(tc.prefix))
				}
				if r.Header.Get("Range") != want || r.Header.Get("Authorization") != "" || r.URL.Path != "/org/repo/resolve/"+strings.Repeat("a", 40)+"/sub/file" {
					t.Error("wrong request")
				}
				if tc.span != "" {
					w.Header().Set("Content-Range", tc.span)
				}
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			})
			if tc.prefix != "" {
				put(t, f.partial, tc.prefix)
			}
			out := f.run(t.Context(), 0, "fetch")
			if !strings.Contains(out, `"event":"`+tc.event+`"`) || contents(t, f.dest) != payload {
				t.Fatal(out)
			}
			if _, err := os.Stat(f.partial); !os.IsNotExist(err) {
				t.Fatal("partial not moved")
			}
			f.app.transport.(loopback).server.Close()
			if !strings.Contains(f.run(t.Context(), 0, "fetch"), `"event":"verified"`) {
				t.Fatal("missed cache")
			}
			history := f.run(t.Context(), 0, "history")
			if !strings.Contains(history, `"attempts":2`) || !strings.Contains(history, "verified") {
				t.Fatal(history)
			}
		})
	}
}

func TestMismatchAndLeftovers(t *testing.T) {
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, "incorrect") })
	old := filepath.Join(f.dir, ".download.123")
	put(t, old, "keep")
	out := f.run(t.Context(), 1, "fetch")
	if !strings.Contains(out, "mismatch") || !strings.Contains(out, ".download.123") || contents(t, old) != "keep" {
		t.Fatal(out)
	}
	for _, path := range []string{f.partial, f.dest} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatal(path)
		}
	}
}

func TestInterruptedTransfer(t *testing.T) {
	f := setup(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "11")
		fmt.Fprint(w, "model")
	})
	f.run(t.Context(), 1, "fetch")
	if contents(t, f.partial) != "model" {
		t.Fatal("lost partial")
	}
}

func TestRedirectPrivacy(t *testing.T) {
	const token = "synthetic-secret"
	f := setup(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Host == "huggingface.co" {
			if r.Header.Get("Authorization") != "Bearer "+token {
				t.Error("missing bearer")
			}
			http.Redirect(w, r, "https://cdn.huggingface.co/file?signature="+token, http.StatusFound)
			return
		}
		if r.Header.Get("Authorization") != "" {
			t.Error("forwarded bearer")
		}
		http.Error(w, token, http.StatusForbidden)
	})
	f.spec.Token = token
	f.spec.Artifacts[0].Gated = true
	out := f.run(t.Context(), 1, "fetch")
	if !strings.Contains(out, "403") || strings.Contains(out+f.diag.String()+contents(t, f.db), token) {
		t.Fatal("unsafe error reporting")
	}
}

func TestInvalidPaths(t *testing.T) {
	f := setup(t, func(http.ResponseWriter, *http.Request) { t.Error("unexpected request") })
	for _, name := range []string{"", "..", "../x", "a/..", "a/./b", "/file", "a//b", "x/y/z", "a/", "a\\b", ".partial-x", ".download.old"} {
		f.spec.Artifacts[0].Filename = name
		f.run(t.Context(), 2, "fetch")
	}
	if _, err := os.Stat(f.db); !os.IsNotExist(err) {
		t.Fatal("invalid batch opened database")
	}
}

func TestLockAndCancel(t *testing.T) {
	started := make(chan struct{})
	f := setup(t, func(_ http.ResponseWriter, r *http.Request) { close(started); <-r.Context().Done() })
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan int, 1)
	data, err := json.Marshal(f.spec)
	if err != nil {
		t.Fatal(err)
	}
	app := cli{in: bytes.NewReader(data), out: &bytes.Buffer{}, diag: &bytes.Buffer{}, transport: f.app.transport}
	other := &fixture{t: t, db: filepath.Join(t.TempDir(), "other.db")}
	db, err := openStore(other.db)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.next(f.spec.Artifacts[0]); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	go func() { done <- app.run(ctx, []string{"fetch", "--db", f.db}) }()
	select {
	case <-started:
	case code := <-done:
		t.Fatalf("early exit %d", code)
	}
	f.run(t.Context(), 1, "fetch")
	f.command(1, "purge-partials", "--yes")
	other.command(1, "purge-partials", "--yes")
	cancel()
	if code := <-done; code != 1 {
		t.Fatal(code)
	}
	if _, err := os.Stat(f.partial); err != nil {
		t.Fatal(err)
	}
}
