package main

import (
	"encoding/json"
	"errors"
	"io"
	"net/url"
	"path/filepath"
	"regexp"
	"strings"
)

type specification struct {
	Artifacts []artifact `json:"artifacts"`
	Token     string     `json:"hf_token,omitempty"`
}

type artifact struct {
	ModelID   string `json:"model_id"`
	Repo      string `json:"repo"`
	Revision  string `json:"revision"`
	TargetDir string `json:"target_dir"`
	Filename  string `json:"filename"`
	SHA256    string `json:"sha256"`
	Gated     bool   `json:"gated"`
}

const hub = "huggingface.co"

func (a artifact) source() string {
	u := url.URL{Scheme: "https", Host: hub, Path: "/" + a.Repo + "/resolve/" + a.Revision + "/" + a.Filename}
	return u.String()
}

func (a artifact) target() string { return filepath.Join(a.TargetDir, a.Filename) }

var (
	errInvalidSpec = errors.New("invalid fetch specification")
	commitID       = regexp.MustCompile(`^[a-fA-F0-9]{40}$`)
	digestID       = regexp.MustCompile(`^[a-fA-F0-9]{64}$`)
	repoID         = regexp.MustCompile(`^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*(/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)?$`)
)

func validName(name string) bool {
	if strings.Count(name, "/") > 1 || strings.ContainsAny(name, "\\\x00\r\n") {
		return false
	}
	for _, p := range strings.Split(name, "/") {
		if p == "" || p == "." || p == ".." || strings.HasPrefix(p, ".partial-") || strings.HasPrefix(p, ".download.") {
			return false
		}
	}
	return true
}

func parse(in io.Reader) (specification, error) {
	var spec specification
	dec := json.NewDecoder(in)
	dec.DisallowUnknownFields()
	if dec.Decode(&spec) != nil || dec.Decode(new(json.RawMessage)) != io.EOF || len(spec.Artifacts) == 0 || strings.ContainsAny(spec.Token, " \r\n\t\x00") {
		return specification{}, errInvalidSpec
	}
	for i := range spec.Artifacts {
		a := &spec.Artifacts[i]
		if strings.TrimSpace(a.ModelID) == "" || !repoID.MatchString(a.Repo) || !commitID.MatchString(a.Revision) || !digestID.MatchString(a.SHA256) || !filepath.IsAbs(a.TargetDir) || strings.ContainsRune(a.TargetDir, 0) || !validName(a.Filename) {
			return specification{}, errInvalidSpec
		}
		a.Revision = strings.ToLower(a.Revision)
		a.SHA256 = strings.ToLower(a.SHA256)
		a.TargetDir = filepath.Clean(a.TargetDir)
		if spec.Token != "" && (strings.Contains(a.ModelID, spec.Token) || strings.Contains(a.source(), spec.Token) || strings.Contains(a.target(), spec.Token) || strings.Contains(a.SHA256, spec.Token)) {
			return specification{}, errInvalidSpec
		}
	}
	return spec, nil
}
