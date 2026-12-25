package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

type paths struct {
	root, dir     *os.File
	partial, name string
}

func openAt(dir *os.File, name string, flags int) (*os.File, error) {
	fd, err := unix.Openat(int(dir.Fd()), name, flags|unix.O_CLOEXEC|unix.O_NOFOLLOW|unix.O_NONBLOCK, 0o600)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(fd), name), nil
}

func (p paths) existing(ctx context.Context, a artifact, e *event) (bool, error) {
	f, err := openAt(p.dir, p.name, unix.O_RDONLY)
	if errors.Is(err, unix.ENOENT) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, errors.New("non-regular destination")
	}
	if a.SHA256 == "" {
		return false, errors.New("destination exists")
	}
	h := sha256.New()
	n, err := io.Copy(h, cancellable{ctx, f})
	if err != nil {
		return false, err
	}
	e.Actual = fmt.Sprintf("%x", h.Sum(nil))
	if e.Actual != a.SHA256 {
		return false, errors.New("destination differs; refusing overwrite")
	}
	e.Size = &n
	e.Event = "verified"
	return true, nil
}

func (d transfer) fetch(ctx context.Context, a artifact) error {
	if err := os.MkdirAll(a.TargetDir, 0o755); err != nil {
		return err
	}
	root, err := os.OpenFile(a.TargetDir, unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
	if err != nil {
		return err
	}
	defer root.Close()
	p := paths{root: root, dir: root, name: filepath.Base(a.Filename), partial: ".partial-" + a.SHA256}
	if a.SHA256 == "" {
		p.partial = fmt.Sprintf(".partial-legacy-%x", sha256.Sum256([]byte(d.url)))
	}
	if sub := filepath.Dir(a.Filename); sub != "." {
		if err := unix.Mkdirat(int(root.Fd()), sub, 0o755); err != nil && !errors.Is(err, unix.EEXIST) {
			return err
		}
		p.dir, err = openAt(root, sub, unix.O_DIRECTORY)
		if err != nil {
			return err
		}
		defer p.dir.Close()
	}
	if err := d.leftovers(p); err != nil {
		return err
	}
	if hit, err := p.existing(ctx, a, d.progress); err != nil || hit {
		return err
	}
	if a.Gated && d.client.Transport.(hubTransport).token == "" {
		return errors.New("gated artifact requires hf_token")
	}
	f, err := openAt(root, p.partial, unix.O_CREAT|unix.O_RDWR)
	if err != nil {
		return err
	}
	defer f.Close()
	var st unix.Stat_t
	if err = unix.Fstat(int(f.Fd()), &st); err != nil {
		return err
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG || st.Nlink != 1 || int(st.Uid) != os.Geteuid() {
		return errors.New("unsafe partial")
	}
	if err = unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		return err
	}
	if err = d.stream(ctx, f); err != nil {
		return err
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	// A different file may have appeared at the partial name during a long GET.
	var current unix.Stat_t
	if err = unix.Fstatat(int(root.Fd()), p.partial, &current, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return err
	}
	if current.Dev != st.Dev || current.Ino != st.Ino || current.Nlink != 1 {
		return errors.New("partial replaced during download")
	}
	e := d.progress
	if (e.Size != nil && *e.Size != e.total) || (a.SHA256 != "" && e.Actual != a.SHA256) {
		e.Event = "mismatch"
		return errors.Join(errors.New("size or SHA-256 mismatch"), unix.Unlinkat(int(root.Fd()), p.partial, 0))
	}
	e.Size = &e.total
	if err = f.Sync(); err != nil {
		return err
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	if err = p.publish(); err != nil {
		return err
	}
	if err = p.dir.Sync(); err != nil {
		return err
	}
	if p.dir != root {
		if err = root.Sync(); err != nil {
			return err
		}
	}
	e.Event = "completed"
	return nil
}

func (d transfer) leftovers(p paths) error {
	dirs := []*os.File{p.root}
	if p.dir != p.root {
		dirs = append(dirs, p.dir)
	}
	for _, dir := range dirs {
		names, err := dir.Readdirnames(-1)
		if err != nil {
			return err
		}
		for _, name := range names {
			if strings.HasPrefix(name, ".download.") {
				d.progress.Event = "leftover"
				base := p.root.Name()
				if dir != p.root {
					base = filepath.Join(base, dir.Name())
				}
				d.progress.Leftover = filepath.Join(base, name)
				if err := d.record(); err != nil {
					return err
				}
				d.progress.Leftover = ""
			}
		}
	}
	return nil
}
