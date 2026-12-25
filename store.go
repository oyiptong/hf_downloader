package main

import (
	"database/sql"
	"errors"
	"net/url"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"
	_ "modernc.org/sqlite"
)

const schema = `
PRAGMA foreign_keys=ON;
BEGIN;
CREATE TABLE IF NOT EXISTS downloads(
 id INTEGER PRIMARY KEY AUTOINCREMENT,url TEXT UNIQUE NOT NULL,
 downloaded BOOLEAN NOT NULL DEFAULT 0,date_added TEXT NOT NULL,destination_path TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS download_runs(
 id INTEGER PRIMARY KEY AUTOINCREMENT,download_id INTEGER NOT NULL REFERENCES downloads(id) ON DELETE CASCADE,
 attempt_number INTEGER NOT NULL,start_time TEXT NOT NULL,end_time TEXT NOT NULL,success BOOLEAN NOT NULL,details TEXT);
CREATE TABLE IF NOT EXISTS artifacts(
 id INTEGER PRIMARY KEY,model_id TEXT NOT NULL,repo TEXT NOT NULL,revision TEXT NOT NULL,
 filename TEXT NOT NULL,url TEXT NOT NULL,target_path TEXT NOT NULL,expected_sha256 TEXT NOT NULL,size INTEGER,
 UNIQUE(model_id,url,target_path,expected_sha256));
CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY,artifact_id INTEGER NOT NULL REFERENCES artifacts(id),attempt_number INTEGER NOT NULL,
 event TEXT NOT NULL,start_time TEXT NOT NULL,end_time TEXT,bytes_present INTEGER NOT NULL,
 bytes_transferred INTEGER NOT NULL,actual_sha256 TEXT,size INTEGER,duration_ns INTEGER NOT NULL,error TEXT,leftover TEXT);
CREATE INDEX IF NOT EXISTS artifact_events ON events(artifact_id,id);
COMMIT;`

type store struct {
	*sql.DB
	lock *os.File
}

func openStore(path string) (*store, error) {
	return connect(path, "rwc", true)
}

func connect(path, mode string, exclusive bool) (*store, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	var lock *os.File
	if exclusive {
		lock, err = os.OpenFile(abs+".lock", unix.O_NOFOLLOW|os.O_CREATE|os.O_RDWR, 0o600)
		if err != nil {
			return nil, err
		}
		if err = unix.Flock(int(lock.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
			return nil, errors.Join(errors.New("cannot lock database"), lock.Close())
		}
	}
	u := url.URL{Scheme: "file", Path: abs, RawQuery: "mode=" + mode}
	db, err := sql.Open("sqlite", u.String())
	if err != nil {
		if lock != nil {
			err = errors.Join(err, lock.Close())
		}
		return nil, err
	}
	db.SetMaxOpenConns(1)
	s := &store{db, lock}
	if mode == "rwc" {
		if _, err = db.Exec(schema); err != nil {
			return nil, errors.Join(err, s.Close())
		}
	}
	return s, nil
}

func (s *store) Close() error {
	err := s.DB.Close()
	if s.lock != nil {
		err = errors.Join(err, s.lock.Close())
	}
	return err
}

type event struct {
	id       int64
	total    int64
	ModelID  string     `json:"model_id"`
	Target   string     `json:"target_path"`
	Attempt  int        `json:"attempt"`
	Event    string     `json:"event"`
	Start    time.Time  `json:"start_time"`
	End      *time.Time `json:"end_time,omitempty"`
	Present  int64      `json:"bytes_present"`
	Bytes    int64      `json:"bytes_transferred"`
	Actual   string     `json:"actual_sha256,omitempty"`
	Size     *int64     `json:"size,omitempty"`
	Duration int64      `json:"duration_ns"`
	Error    string     `json:"error,omitempty"`
	Leftover string     `json:"leftover,omitempty"`
}

func (s *store) next(a artifact) (*event, error) {
	e := &event{ModelID: a.ModelID, Target: a.target(), Event: "started", Start: time.Now().UTC()}
	err := s.QueryRow(`INSERT INTO artifacts(model_id,repo,revision,filename,url,target_path,expected_sha256)
 VALUES(?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET model_id=excluded.model_id RETURNING id`,
		a.ModelID, a.Repo, a.Revision, a.Filename, a.source(), a.target(), a.SHA256).Scan(&e.id)
	if err != nil {
		return nil, err
	}
	err = s.QueryRow(`SELECT coalesce(max(attempt_number),0)+1 FROM events WHERE artifact_id=?`, e.id).Scan(&e.Attempt)
	return e, err
}

func (s *store) append(e *event) error {
	tx, err := s.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var end *string
	if e.End != nil {
		stamp := e.End.Format(time.RFC3339Nano)
		end = &stamp
	}
	_, err = tx.Exec(`INSERT INTO events(artifact_id,attempt_number,event,start_time,end_time,bytes_present,
 bytes_transferred,actual_sha256,size,duration_ns,error,leftover) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)`,
		e.id, e.Attempt, e.Event, e.Start.Format(time.RFC3339Nano), end, e.Present, e.Bytes, e.Actual, e.Size, e.Duration, e.Error, e.Leftover)
	if err != nil {
		return err
	}
	if e.Size != nil {
		if _, err = tx.Exec("UPDATE artifacts SET size=? WHERE id=?", e.Size, e.id); err != nil {
			return err
		}
	}
	return tx.Commit()
}
