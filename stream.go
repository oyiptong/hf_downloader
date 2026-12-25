package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
)

type cancellable struct {
	ctx    context.Context
	reader io.Reader
}

func (c cancellable) Read(b []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.reader.Read(b)
}

func (d transfer) stream(ctx context.Context, f *os.File) error {
	h := sha256.New()
	offset, err := io.Copy(h, cancellable{ctx, f})
	if err != nil {
		return err
	}
	e := d.progress
	e.Present = offset
	resp, err := d.request(ctx, offset)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusRequestedRangeNotSatisfiable:
		if offset == 0 || resp.Header.Get("Content-Range") != fmt.Sprintf("bytes */%d", offset) {
			return errors.New("HTTP 416: partial size not confirmed")
		}
		e.total = offset
		e.Size = &e.total
		e.Actual = fmt.Sprintf("%x", h.Sum(nil))
		return nil
	case http.StatusPartialContent:
		size, err := rangeSize(resp, offset)
		if err != nil {
			return err
		}
		e.Size = &size
		e.Event = "resumed"
		if err = d.record(); err != nil {
			return err
		}
	case http.StatusOK:
		if resp.ContentLength >= 0 {
			e.Size = &resp.ContentLength
		}
		if offset > 0 {
			e.Event = "restarted"
			if err = d.record(); err != nil {
				return err
			}
			if _, err = f.Seek(0, io.SeekStart); err != nil {
				return err
			}
			if err = f.Truncate(0); err != nil {
				return err
			}
			offset = 0
			h.Reset()
		}
	default:
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	e.Bytes, err = io.Copy(io.MultiWriter(f, h), resp.Body)
	e.total = offset + e.Bytes
	e.Actual = fmt.Sprintf("%x", h.Sum(nil))
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return errors.New("transfer interrupted or write failed")
	}
	return nil
}
