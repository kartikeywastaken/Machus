package hub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
)

// FetchURL downloads a small file (dataset CSV, JSON, ...) once and returns
// its cached path (~/.cache/machus/urls/<hash>-<name>).
func (c *Client) FetchURL(ctx context.Context, rawURL string) (string, error) {
	sum := sha256.Sum256([]byte(rawURL))
	dst := filepath.Join(c.CacheDir, "urls", hex.EncodeToString(sum[:8])+"-"+path.Base(rawURL))
	if _, err := os.Stat(dst); err == nil {
		return dst, nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "machus")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: %s", rawURL, resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 512<<20))
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	tmp := dst + ".part"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return "", err
	}
	return dst, os.Rename(tmp, dst)
}

// Rows fetches dataset rows through the Hub's datasets-server API, which serves
// any dataset as JSON (no Parquet reader needed). It pages 100 rows at a time.
// limit <= 0 fetches every row.
func (c *Client) Rows(ctx context.Context, repo, config, split string, limit int) ([]map[string]any, error) {
	if config == "" {
		config = "default"
	}
	var out []map[string]any
	for offset := 0; ; {
		n := 100
		if limit > 0 && limit-len(out) < n {
			n = limit - len(out)
		}
		if n <= 0 {
			break
		}
		q := url.Values{
			"dataset": {repo}, "config": {config}, "split": {split},
			"offset": {fmt.Sprint(offset)}, "length": {fmt.Sprint(n)},
		}
		req, err := c.newRequest(ctx, http.MethodGet, c.RowsAPI+"/rows?"+q.Encode())
		if err != nil {
			return nil, err
		}
		resp, err := c.HTTP.Do(req)
		if err != nil {
			return nil, err
		}
		var page struct {
			Rows []struct {
				Row map[string]any `json:"row"`
			} `json:"rows"`
			NumRowsTotal int `json:"num_rows_total"`
		}
		if err := c.checkStatus(resp, Dataset, repo); err != nil {
			resp.Body.Close()
			return nil, err
		}
		err = json.NewDecoder(resp.Body).Decode(&page)
		resp.Body.Close()
		if err != nil {
			return nil, fmt.Errorf("hub: rows of %s: %w", repo, err)
		}
		for _, r := range page.Rows {
			out = append(out, r.Row)
		}
		offset += len(page.Rows)
		if len(page.Rows) == 0 || offset >= page.NumRowsTotal {
			break
		}
	}
	return out, nil
}
