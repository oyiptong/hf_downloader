package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rodaine/table"
	"github.com/spf13/cobra"
)

type legacy struct {
	file, dir         string
	force, downloaded bool
	retries           int
}

func (l *legacy) commands(root *cobra.Command, run func(*cobra.Command, []string) error) {
	load := &cobra.Command{Use: "load [URL...]", Short: "Queue legacy URLs", RunE: run}
	list := &cobra.Command{Use: "list", Short: "List legacy URLs", Args: cobra.NoArgs, RunE: run}
	download := &cobra.Command{Use: "download", Short: "Fetch pending legacy URLs without checksum verification", Args: cobra.NoArgs, RunE: run}
	load.Flags().StringVarP(&l.file, "file", "f", "", "URL file")
	load.Flags().StringVarP(&l.dir, "output-dir", "o", "", "Destination directory (required)")
	load.Flags().BoolVar(&l.force, "force", false, "Reset duplicate entries")
	list.Flags().BoolVar(&l.downloaded, "downloaded", false, "List completed downloads")
	download.Flags().IntVar(&l.retries, "retries", 3, "Maximum attempts per file")
	root.AddCommand(load, list, download)
}

func legacyPath(raw string) (string, error) {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Host != hub || u.User != nil || u.Fragment != "" || (u.RawQuery != "" && u.RawQuery != "download=true") {
		return "", errors.New("invalid Hugging Face URL")
	}
	parts := strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	name := parts[len(parts)-1]
	if !validName(name) {
		return "", errors.New("unsafe filename")
	}
	owner := "_"
	for i, p := range parts[:len(parts)-1] {
		if !validName(p) {
			return "", errors.New("unsafe URL path")
		}
		if p == "resolve" || p == "blob" || p == "tree" || p == "raw" {
			break
		}
		owner = filepath.Join(parts[:i+1]...)
	}
	return filepath.Join(owner, name), nil
}

func (l legacy) load(db *store, args []string) error {
	if l.dir == "" || (l.file == "") == (len(args) == 0) {
		return errors.New("provide --output-dir and either URLs or --file")
	}
	dir, err := filepath.Abs(l.dir)
	if err != nil {
		return err
	}
	if l.file != "" {
		f, err := os.Open(l.file)
		if err != nil {
			return err
		}
		defer f.Close()
		scan := bufio.NewScanner(f)
		for scan.Scan() {
			line := strings.TrimSpace(scan.Text())
			if line != "" && !strings.HasPrefix(line, "#") {
				args = append(args, line)
			}
		}
		if err = scan.Err(); err != nil {
			return err
		}
	}
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	query := `INSERT INTO downloads(url,date_added,destination_path) VALUES(?,?,?) ON CONFLICT(url) DO NOTHING`
	if l.force {
		query = `INSERT INTO downloads(url,date_added,destination_path) VALUES(?,?,?) ON CONFLICT(url)
 DO UPDATE SET downloaded=0,date_added=excluded.date_added,destination_path=excluded.destination_path`
	}
	for _, raw := range args {
		path, err := legacyPath(raw)
		if err != nil {
			return err
		}
		if _, err = tx.Exec(query, raw, time.Now().UTC().Format(time.RFC3339), filepath.Join(dir, path)); err != nil {
			return err
		}
	}
	return tx.Commit()
}

func (s *store) list(out io.Writer, downloaded bool) error {
	rows, err := s.Query("SELECT id,date_added,url,destination_path FROM downloads WHERE downloaded=? ORDER BY date_added", downloaded)
	if err != nil {
		return err
	}
	defer rows.Close()
	tbl := table.New("ID", "Date Added", "URL", "Destination Path").WithWriter(out)
	for rows.Next() {
		var id int64
		var date, raw, target string
		if err := rows.Scan(&id, &date, &raw, &target); err != nil {
			return err
		}
		tbl.AddRow(id, date, raw, target)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	tbl.Print()
	return nil
}

type pending struct {
	id        int64
	raw, path string
}

func (s *store) pending() ([]pending, error) {
	rows, err := s.Query("SELECT id,url,destination_path FROM downloads WHERE downloaded=0 ORDER BY date_added")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var jobs []pending
	for rows.Next() {
		var job pending
		if err = rows.Scan(&job.id, &job.raw, &job.path); err != nil {
			return nil, err
		}
		jobs = append(jobs, job)
	}
	return jobs, rows.Err()
}

func (l legacy) download(ctx context.Context, db *store, c cli) error {
	if l.retries < 1 {
		return errors.New("retries must be positive")
	}
	jobs, err := db.pending()
	if err != nil {
		return err
	}
	var failures error
	for _, job := range jobs {
		if _, err := legacyPath(job.raw); err != nil {
			return err
		}
		a := artifact{TargetDir: filepath.Dir(job.path), Filename: filepath.Base(job.path)}
		if !validName(a.Filename) {
			return errors.New("unsafe destination")
		}
		var failure error
		for n := 1; n <= l.retries; n++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			start := time.Now().UTC()
			e := &event{}
			d := transfer{client: c.client(""), url: job.raw, progress: e, record: func() error {
				_, err := fmt.Fprintln(c.out, e.Event, e.Leftover)
				return err
			}}
			failure = d.fetch(ctx, a)
			details := ""
			if failure != nil {
				details = failure.Error()
			}
			if _, err := db.Exec(`INSERT INTO download_runs(download_id,attempt_number,start_time,end_time,success,details)
 VALUES(?,?,?,?,?,?)`, job.id, n, start.Format(time.RFC3339Nano), time.Now().UTC().Format(time.RFC3339Nano), failure == nil, details); err != nil {
				return err
			}
			if failure == nil {
				if _, err := db.Exec("UPDATE downloads SET downloaded=1 WHERE id=?", job.id); err != nil {
					return err
				}
				break
			}
		}
		failures = errors.Join(failures, failure)
	}
	return failures
}
