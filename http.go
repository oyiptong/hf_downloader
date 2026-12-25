package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"time"
)

type hubTransport struct {
	base  http.RoundTripper
	token string
}

// Attach credentials after redirect handling. The client's original request
// never carries a bearer header for it to copy to a sibling host.
func (h hubTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Scheme != "https" || req.URL.User != nil {
		return nil, errors.New("unsafe redirect")
	}
	r := req.Clone(req.Context())
	r.Header.Del("Referer")
	r.Header.Del("Authorization")
	if r.URL.Host == hub && h.token != "" {
		r.Header.Set("Authorization", "Bearer "+h.token)
	}
	return h.base.RoundTrip(r)
}

func (c cli) client(token string) *http.Client {
	return &http.Client{Transport: hubTransport{c.transport, token}, Timeout: 24 * time.Hour}
}

type transfer struct {
	client   *http.Client
	url      string
	progress *event
	record   func() error
}

func (d transfer) request(ctx context.Context, offset int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, d.url, nil)
	if err != nil {
		return nil, errors.New("invalid request")
	}
	req.Header.Set("Accept-Encoding", "identity")
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	resp, err := d.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		// Transport errors can contain signed URLs or arbitrary response text.
		return nil, errors.New("HTTP request failed")
	}
	return resp, nil
}

var span = regexp.MustCompile(`^bytes ([0-9]+)-([0-9]+)/([0-9]+|\*)$`)

func rangeSize(resp *http.Response, offset int64) (int64, error) {
	bad := errors.New("invalid Content-Range")
	parts := span.FindStringSubmatch(resp.Header.Get("Content-Range"))
	if parts == nil || offset == 0 {
		return 0, bad
	}
	start, e1 := strconv.ParseInt(parts[1], 10, 64)
	end, e2 := strconv.ParseInt(parts[2], 10, 64)
	if e1 != nil || e2 != nil || start != offset || end < start || end+1 <= 0 {
		return 0, bad
	}
	if parts[3] != "*" && parts[3] != strconv.FormatInt(end+1, 10) {
		return 0, bad
	}
	if resp.ContentLength >= 0 && resp.ContentLength != end-start+1 {
		return 0, bad
	}
	return end + 1, nil
}
