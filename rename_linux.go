package main

import "golang.org/x/sys/unix"

func (p paths) publish() error {
	return unix.Renameat2(int(p.root.Fd()), p.partial, int(p.dir.Fd()), p.name, unix.RENAME_NOREPLACE)
}
