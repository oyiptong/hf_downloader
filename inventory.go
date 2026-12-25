package main

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

type entry struct {
	id          int64
	dir         string
	info        os.FileInfo
	modifiedAgo time.Duration
	State       string `json:"state"`
	Path        string `json:"path"`
	Target      string `json:"target_path,omitempty"`
	ModelID     string `json:"model_id,omitempty"`
	Repo        string `json:"repo,omitempty"`
	Revision    string `json:"revision,omitempty"`
	SHA256      string `json:"sha256,omitempty"`
	Size        *int64 `json:"size,omitempty"`
	Completed   string `json:"completed_at,omitempty"`
	Present     int64  `json:"bytes_present"`
	Attempt     int    `json:"attempt,omitempty"`
	Outcome     string `json:"outcome,omitempty"`
	AttemptTime string `json:"attempt_time,omitempty"`
	Age         *int64 `json:"age_seconds,omitempty"`
}

const catalogSQL = `SELECT a.id,a.model_id,a.repo,a.revision,a.filename,a.target_path,a.expected_sha256,a.size,
 coalesce(e.attempt_number,0),coalesce(e.event,''),coalesce(e.end_time,e.start_time,''),
 coalesce((SELECT end_time FROM events WHERE artifact_id=a.id AND event IN ('completed','verified')
 ORDER BY id DESC LIMIT 1),'')
 FROM artifacts a LEFT JOIN events e ON e.id=(
 SELECT max(id) FROM events WHERE artifact_id=a.id AND event!='purged') ORDER BY a.id`

func (s *store) catalog(ctx context.Context, now time.Time) ([]entry, error) {
	rows, err := s.QueryContext(ctx, catalogSQL)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var items []entry
	for rows.Next() {
		var i entry
		var name string
		if err := rows.Scan(&i.id, &i.ModelID, &i.Repo, &i.Revision, &name, &i.Target, &i.SHA256, &i.Size,
			&i.Attempt, &i.Outcome, &i.AttemptTime, &i.Completed); err != nil {
			return nil, err
		}
		// A nested filename still stages directly in the original target directory.
		base, ok := strings.CutSuffix(i.Target, "/"+name)
		if !ok || !validName(name) || !filepath.IsAbs(i.Target) || filepath.Clean(i.Target) != i.Target ||
			!digestID.MatchString(i.SHA256) || strings.ToLower(i.SHA256) != i.SHA256 {
			return nil, errors.New("invalid artifact path or hash in database")
		}
		i.dir = filepath.Clean(base + "/")
		if err := i.inspect(now); err != nil {
			return nil, err
		}
		items = append(items, i)
	}
	return items, rows.Err()
}

func (i entry) partial() string { return filepath.Join(i.dir, ".partial-"+i.SHA256) }

func (i *entry) inspect(now time.Time) error {
	i.State, i.Path = "missing", i.Target
	dest, err := os.Lstat(i.Target)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if err == nil && dest.Mode().IsRegular() && i.Completed != "" && (i.Size == nil || dest.Size() == *i.Size) {
		i.State, i.Present = "complete", dest.Size()
		return nil
	}
	i.Completed = ""
	info, err := os.Lstat(i.partial())
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !ownedPartial(info) {
		return nil
	}
	i.State, i.Path, i.info = "partial", i.partial(), info
	i.Present = info.Size()
	i.modifiedAgo = max(0, now.Sub(info.ModTime()))
	seconds := int64(i.modifiedAgo / time.Second)
	i.Age = &seconds
	return nil
}

func ownedPartial(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && info.Mode().IsRegular() && st.Nlink == 1 && int(st.Uid) == os.Geteuid()
}

func discover(ctx context.Context, items []entry, extra string) ([]entry, error) {
	var roots []string
	seen := make(map[string]bool)
	for _, i := range items {
		if !seen[i.dir] {
			roots = append(roots, i.dir)
			seen[i.dir] = true
		}
		if i.State != "missing" {
			seen[i.Path] = true
		}
	}
	if extra != "" {
		root, err := filepath.Abs(extra)
		if err != nil {
			return nil, err
		}
		info, err := os.Lstat(root)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			return nil, errors.New("--root must name a directory")
		}
		roots = append(roots, root)
	}
	visited := make(map[string]bool)
	for _, root := range roots {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			if err != nil {
				return err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if d.IsDir() {
				if visited[path] {
					return filepath.SkipDir
				}
				visited[path] = true
				return nil
			}
			if seen[path] {
				return nil
			}
			info, err := d.Info()
			if err != nil {
				return err
			}
			items = append(items, entry{State: "leftover", Path: path, Present: info.Size()})
			seen[path] = true
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	return items, nil
}
