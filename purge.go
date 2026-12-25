package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

func (m maintenanceOptions) purge(ctx context.Context, db *store, items []entry) ([]entry, error) {
	// The staging name is shared by every model with the same directory and hash.
	blocked := make(map[string]bool)
	for _, i := range items {
		if i.State != "partial" || (m.model != "" && i.ModelID != m.model) || i.modifiedAgo < m.age {
			blocked[i.partial()] = true
			continue
		}
		if _, err := os.Lstat(i.Target); !errors.Is(err, fs.ErrNotExist) {
			blocked[i.Path] = true
		}
	}
	var results []entry
	for _, i := range items {
		if blocked[i.partial()] {
			continue
		}
		if err := ctx.Err(); err != nil {
			return results, err
		}
		blocked[i.Path] = true
		if !safeDirectory(i.dir) {
			continue
		}
		i.State = "would-purge"
		if m.yes {
			if err := db.removePartial(ctx, i); err != nil {
				return results, fmt.Errorf("purge %s: %w", i.Path, err)
			}
			i.State = "purged"
		}
		results = append(results, i)
	}
	return results, nil
}

// Refuse aliases in any component, except the system temp aliases on macOS.
func safeDirectory(dir string) bool {
	resolved, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return false
	}
	if runtime.GOOS == "darwin" && (strings.HasPrefix(dir, "/var/") || strings.HasPrefix(dir, "/tmp/")) {
		return resolved == "/private"+dir
	}
	return resolved == dir
}

func (s *store) removePartial(ctx context.Context, i entry) error {
	root, err := os.OpenFile(i.dir, unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
	if err != nil {
		return err
	}
	defer root.Close()
	name := ".partial-" + i.SHA256
	f, err := openAt(root, name, unix.O_RDWR)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		return fmt.Errorf("cannot lock partial: %w", err)
	}
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if !ownedPartial(info) || !os.SameFile(i.info, info) || info.Size() != i.Present || !info.ModTime().Equal(i.info.ModTime()) {
		return errors.New("partial changed since inspection")
	}
	dbInfo, err := os.Stat(strings.TrimSuffix(s.lock.Name(), ".lock"))
	if err != nil {
		return err
	}
	if os.SameFile(dbInfo, info) {
		return errors.New("partial aliases database")
	}

	// Stage the audit row first so a rejected insert cannot lose a file.
	// Once unlinked, cancellation must not roll back the audit record.
	tx, err := s.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	stamp := time.Now().UTC().Format(time.RFC3339Nano)
	_, err = tx.ExecContext(ctx, `INSERT INTO events(artifact_id,attempt_number,event,start_time,end_time,
 bytes_present,bytes_transferred,duration_ns) VALUES(?,?,'purged',?,?,?,0,0)`, i.id, i.Attempt, stamp, stamp, i.Present)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(i.Target); !errors.Is(err, fs.ErrNotExist) {
		return errors.New("destination no longer absent")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	var current, held unix.Stat_t
	if err := unix.Fstat(int(f.Fd()), &held); err != nil {
		return err
	}
	if err := unix.Fstatat(int(root.Fd()), name, &current, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return err
	}
	if current.Dev != held.Dev || current.Ino != held.Ino || current.Nlink != 1 {
		return errors.New("partial replaced before purge")
	}
	if err := unix.Unlinkat(int(root.Fd()), name, 0); err != nil {
		return err
	}
	return errors.Join(tx.Commit(), root.Sync())
}
