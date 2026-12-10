// Package hub downloads models and datasets from the HuggingFace Hub.
//
// Files land in a plain folder per repo (default ~/.cache/machus/<kind>/<org>--<name>),
// so the result can be opened by modelio like any local model folder. Downloads
// resume after interruption and LFS files are checked against their SHA-256.
package hub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"
)

// Kind is the kind of Hub repository.
type Kind string

const (
	Model   Kind = "models"
	Dataset Kind = "datasets"
)

// Client talks to the Hub. The zero value is not usable; call New.
type Client struct {
	Endpoint string // https://huggingface.co
	RowsAPI  string // https://datasets-server.huggingface.co
	Token    string // optional; needed for gated repos
	CacheDir string // root for downloaded repos
	HTTP     *http.Client
	// Progress, if set, is called while downloading: bytes done / total for one file.
	Progress func(file string, done, total int64)
}

// New returns a client using HF_TOKEN (or the token saved by `huggingface-cli
// login`) and ~/.cache/machus. MACHUS_CACHE overrides the cache root.
func New() *Client {
	home, _ := os.UserHomeDir()
	cache := os.Getenv("MACHUS_CACHE")
	if cache == "" {
		cache = filepath.Join(home, ".cache", "machus")
	}
	return &Client{
		Endpoint: "https://huggingface.co",
		RowsAPI:  "https://datasets-server.huggingface.co",
		Token:    findToken(home),
		CacheDir: cache,
		HTTP:     &http.Client{Timeout: 0}, // large files: no overall timeout
	}
}

func findToken(home string) string {
	for _, env := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		if t := strings.TrimSpace(os.Getenv(env)); t != "" {
			return t
		}
	}
	if b, err := os.ReadFile(filepath.Join(home, ".cache", "huggingface", "token")); err == nil {
		return strings.TrimSpace(string(b))
	}
	return ""
}

// File is one file in a repo.
type File struct {
	Path   string
	Size   int64
	SHA256 string // set for LFS files (weights); empty for small text files
}

// ErrGated means the repo needs a token and/or accepting its terms on the website.
var ErrGated = errors.New("access denied")

func (c *Client) newRequest(ctx context.Context, method, rawURL string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, rawURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "machus")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	return req, nil
}

func (c *Client) checkStatus(resp *http.Response, kind Kind, repo string) error {
	switch {
	case resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusPartialContent:
		return nil
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		hint := "set HF_TOKEN"
		if c.Token != "" {
			hint = "accept the terms on the repo page with the account that owns your token"
		}
		return fmt.Errorf("%w: %s/%s/%s (%s)", ErrGated, c.Endpoint, kindPath(kind), repo, hint)
	case resp.StatusCode == http.StatusNotFound:
		return fmt.Errorf("%s %q not found on the Hub", strings.TrimSuffix(string(kind), "s"), repo)
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return fmt.Errorf("hub: %s: %s %s", resp.Request.URL, resp.Status, strings.TrimSpace(string(body)))
}

func kindPath(k Kind) string {
	if k == Dataset {
		return "datasets"
	}
	return "" // model pages live at the root
}

// ListFiles lists a repo's files at a revision ("" = main).
func (c *Client) ListFiles(ctx context.Context, kind Kind, repo, revision string) ([]File, error) {
	if revision == "" {
		revision = "main"
	}
	u := fmt.Sprintf("%s/api/%s/%s/revision/%s?blobs=true", c.Endpoint, kind, repo, url.PathEscape(revision))
	req, err := c.newRequest(ctx, http.MethodGet, u)
	if err != nil {
		return nil, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if err := c.checkStatus(resp, kind, repo); err != nil {
		return nil, err
	}
	var info struct {
		Siblings []struct {
			RFilename string `json:"rfilename"`
			Size      int64  `json:"size"`
			LFS       *struct {
				SHA256 string `json:"sha256"`
				Size   int64  `json:"size"`
			} `json:"lfs"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return nil, fmt.Errorf("hub: listing %s: %w", repo, err)
	}
	files := make([]File, 0, len(info.Siblings))
	for _, s := range info.Siblings {
		f := File{Path: s.RFilename, Size: s.Size}
		if s.LFS != nil {
			f.SHA256 = s.LFS.SHA256
			f.Size = s.LFS.Size
		}
		files = append(files, f)
	}
	return files, nil
}

// ModelFiles reports whether a model-repo file is needed to run and abliterate:
// root-level config, tokenizer, template and safetensors files. It skips ONNX,
// PyTorch .bin, GGUF, training logs and anything in subfolders.
func ModelFiles(p string) bool {
	if strings.Contains(p, "/") {
		return false
	}
	switch {
	case strings.HasSuffix(p, ".safetensors"), strings.HasSuffix(p, ".json"),
		strings.HasSuffix(p, ".jinja"), p == "merges.txt", p == "tokenizer.model",
		strings.HasSuffix(p, ".tiktoken"):
		return true
	}
	return false
}

// LocalDir is where a repo is stored in the cache.
func (c *Client) LocalDir(kind Kind, repo string) string {
	return filepath.Join(c.CacheDir, string(kind), strings.ReplaceAll(repo, "/", "--"))
}

// Download fetches the files of a repo selected by keep (nil = all) and
// returns the local folder. Files already present with the right size (and
// hash, for LFS files) are skipped; partial downloads are resumed.
func (c *Client) Download(ctx context.Context, kind Kind, repo, revision string, keep func(string) bool) (string, error) {
	files, err := c.ListFiles(ctx, kind, repo, revision)
	if err != nil {
		return "", err
	}
	dir := c.LocalDir(kind, repo)
	n := 0
	for _, f := range files {
		if keep != nil && !keep(f.Path) {
			continue
		}
		n++
		if err := c.fetch(ctx, kind, repo, revision, f, filepath.Join(dir, filepath.FromSlash(f.Path))); err != nil {
			return "", err
		}
	}
	if n == 0 {
		return "", fmt.Errorf("hub: %s has no matching files", repo)
	}
	return dir, nil
}

// DownloadFile fetches one file from a repo and returns its local path.
func (c *Client) DownloadFile(ctx context.Context, kind Kind, repo, revision, file string) (string, error) {
	files, err := c.ListFiles(ctx, kind, repo, revision)
	if err != nil {
		return "", err
	}
	for _, f := range files {
		if f.Path == file {
			dst := filepath.Join(c.LocalDir(kind, repo), filepath.FromSlash(f.Path))
			return dst, c.fetch(ctx, kind, repo, revision, f, dst)
		}
	}
	return "", fmt.Errorf("hub: %s has no file %q", repo, file)
}

func (c *Client) fileURL(kind Kind, repo, revision, file string) string {
	if revision == "" {
		revision = "main"
	}
	prefix := c.Endpoint
	if kind == Dataset {
		prefix += "/datasets"
	}
	return fmt.Sprintf("%s/%s/resolve/%s/%s", prefix, repo, url.PathEscape(revision), escapePath(file))
}

func escapePath(p string) string {
	parts := strings.Split(p, "/")
	for i, s := range parts {
		parts[i] = url.PathEscape(s)
	}
	return path.Join(parts...)
}

// fetch downloads one file to dst, resuming from dst+".part" if present.
func (c *Client) fetch(ctx context.Context, kind Kind, repo, revision string, f File, dst string) error {
	if st, err := os.Stat(dst); err == nil && st.Size() == f.Size {
		if f.SHA256 == "" {
			return nil
		}
		if ok, err := fileHasHash(dst, f.SHA256); err != nil {
			return err
		} else if ok {
			return nil
		}
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	part := dst + ".part"

	var h hash.Hash = sha256.New()
	var have int64
	if st, err := os.Stat(part); err == nil && st.Size() < f.Size {
		// Resume: hash what we already have, then ask for the rest.
		pf, err := os.Open(part)
		if err != nil {
			return err
		}
		have, err = io.Copy(h, pf)
		pf.Close()
		if err != nil {
			return err
		}
	} else {
		os.Remove(part)
	}

	req, err := c.newRequest(ctx, http.MethodGet, c.fileURL(kind, repo, revision, f.Path))
	if err != nil {
		return err
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if err := c.checkStatus(resp, kind, repo); err != nil {
		return err
	}
	if have > 0 && resp.StatusCode != http.StatusPartialContent {
		// Server ignored the range: start over.
		have = 0
		h.Reset()
	}

	flags := os.O_CREATE | os.O_WRONLY
	if have > 0 {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	out, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}
	w := io.MultiWriter(out, h)
	done := have
	buf := make([]byte, 1<<20)
	last := time.Now()
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				out.Close()
				return werr
			}
			done += int64(n)
			if c.Progress != nil && time.Since(last) > 200*time.Millisecond {
				c.Progress(f.Path, done, f.Size)
				last = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			out.Close()
			return fmt.Errorf("hub: downloading %s: %w (run again to resume)", f.Path, rerr)
		}
	}
	if err := out.Close(); err != nil {
		return err
	}
	if c.Progress != nil {
		c.Progress(f.Path, done, f.Size)
	}
	if f.Size > 0 && done != f.Size {
		return fmt.Errorf("hub: %s: got %d bytes, want %d (run again to resume)", f.Path, done, f.Size)
	}
	if f.SHA256 != "" {
		if got := hex.EncodeToString(h.Sum(nil)); got != f.SHA256 {
			os.Remove(part)
			return fmt.Errorf("hub: %s: checksum mismatch (got %s, want %s); deleted, run again", f.Path, got, f.SHA256)
		}
	}
	return os.Rename(part, dst)
}

func fileHasHash(p, want string) (bool, error) {
	fh, err := os.Open(p)
	if err != nil {
		return false, err
	}
	defer fh.Close()
	h := sha256.New()
	if _, err := io.Copy(h, fh); err != nil {
		return false, err
	}
	return hex.EncodeToString(h.Sum(nil)) == want, nil
}

// ResolveModel returns a local folder for arg: arg itself if it is an existing
// directory, otherwise arg is treated as a Hub repo id ("org/name") and the
// model's files are downloaded (or reused from the cache).
func (c *Client) ResolveModel(ctx context.Context, arg string) (string, error) {
	if st, err := os.Stat(arg); err == nil && st.IsDir() {
		return arg, nil
	}
	if strings.Count(arg, "/") != 1 || strings.HasPrefix(arg, "/") || strings.HasPrefix(arg, ".") {
		return "", fmt.Errorf("%q is neither a folder nor a Hub id like org/name", arg)
	}
	return c.Download(ctx, Model, arg, "", ModelFiles)
}
