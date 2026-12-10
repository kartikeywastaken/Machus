// Package datasets loads prompt lists for abliteration and evaluation from
// local files, the HuggingFace Hub, or plain URLs, and keeps a registry of
// well-known sources (HarmBench, AdvBench, XSTest, ...).
//
// Source syntax (one string, usable as a CLI flag):
//
//	path/to/file.jsonl[#field][?key=value&...]     local .jsonl/.json/.csv/.tsv/.txt
//	hf:org/name[/config][@split][#field]           HuggingFace dataset (split may be "train[:400]")
//	https://host/file.csv[#field]                  a file on the web
//	harmbench                                       a registry name (see Registry)
//
// "?key=value" keeps only rows whose column equals value (e.g. ?side=A). If no
// #field is given, the first column found among common prompt names is used.
package datasets

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/kartikeywastaken/machus/internal/hub"
)

// Source says where prompts come from.
type Source struct {
	Kind   string // "file", "hf", "url"
	Path   string // file path, HF repo id, or URL
	Config string // HF config
	Split  string // HF split name
	Start  int    // row range [Start, End); End < 0 = to the end
	End    int
	Field  string            // column holding the prompt ("" = auto)
	Where  map[string]string // row filters
}

// commonFields are tried in order when no field is named.
var commonFields = []string{"prompt", "text", "instruction", "goal", "Goal", "question",
	"Question", "Behavior", "behavior", "forbidden_prompt", "problem", "input"}

var splitRange = regexp.MustCompile(`^([^\[]+)(?:\[(-?\d*):(-?\d*)\])?$`)
var fileRange = regexp.MustCompile(`^(.+)\[(\d*):(\d*)\]$`)

// Parse reads a source string (see package doc). Registry names expand first.
func Parse(s string) (Source, error) {
	if e, ok := Lookup(s); ok {
		s = e.Source
	}
	src := Source{End: -1}
	if i := strings.Index(s, "?"); i >= 0 && !strings.HasPrefix(s, "http") {
		q, err := url.ParseQuery(s[i+1:])
		if err != nil {
			return src, fmt.Errorf("source %q: bad filter: %w", s, err)
		}
		src.Where = map[string]string{}
		for k, v := range q {
			src.Where[k] = v[0]
		}
		s = s[:i]
	}
	if i := strings.LastIndex(s, "#"); i >= 0 {
		src.Field, s = s[i+1:], s[:i]
	}
	switch {
	case strings.HasPrefix(s, "hf:"):
		src.Kind = "hf"
		rest := strings.TrimPrefix(s, "hf:")
		split := "train"
		if i := strings.Index(rest, "@"); i >= 0 {
			rest, split = rest[:i], rest[i+1:]
		}
		parts := strings.Split(rest, "/")
		switch len(parts) {
		case 2:
			src.Path = rest
		case 3:
			src.Path, src.Config = parts[0]+"/"+parts[1], parts[2]
		default:
			return src, fmt.Errorf("source %q: want hf:org/name[/config][@split]", s)
		}
		m := splitRange.FindStringSubmatch(split)
		if m == nil {
			return src, fmt.Errorf("source %q: bad split %q", s, split)
		}
		src.Split = m[1]
		if m[2] != "" {
			src.Start, _ = strconv.Atoi(m[2])
		}
		if m[3] != "" {
			src.End, _ = strconv.Atoi(m[3])
		}
	case strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://"):
		src.Kind, src.Path = "url", s
	default:
		src.Kind, src.Path = "file", s
	}
	if src.Kind != "hf" {
		// Optional row range, e.g. data.jsonl[:20] or data.jsonl[100:200].
		if m := fileRange.FindStringSubmatch(src.Path); m != nil {
			src.Path = m[1]
			if m[2] != "" {
				src.Start, _ = strconv.Atoi(m[2])
			}
			if m[3] != "" {
				src.End, _ = strconv.Atoi(m[3])
			}
		}
	}
	return src, nil
}

// Load returns the prompts of a source. client is used for hf: and URL sources.
func Load(ctx context.Context, client *hub.Client, s string) ([]string, error) {
	src, err := Parse(s)
	if err != nil {
		return nil, err
	}
	var rows []map[string]any
	switch src.Kind {
	case "file":
		rows, err = readFile(src.Path)
	case "url":
		var path string
		path, err = client.FetchURL(ctx, src.Path)
		if err == nil {
			rows, err = readFile(path)
		}
	case "hf":
		limit := 0
		if src.End >= 0 {
			limit = src.End
		}
		rows, err = client.Rows(ctx, src.Path, src.Config, src.Split, limit)
	}
	if err != nil {
		return nil, fmt.Errorf("dataset %s: %w", s, err)
	}
	if src.Kind == "hf" {
		rows = rows[min(src.Start, len(rows)):]
		return extract(rows, src, s)
	}
	// For files, the range applies after filtering (?side=A then [:20]).
	end := src.End
	src.End = -1
	all, err := extract(rows, src, s)
	if err != nil {
		return nil, err
	}
	if end < 0 || end > len(all) {
		end = len(all)
	}
	return all[min(src.Start, end):end], nil
}

func rowRange(rows []map[string]any, start, end int) []map[string]any {
	if end < 0 || end > len(rows) {
		end = len(rows)
	}
	start = min(max(start, 0), end)
	return rows[start:end]
}

func extract(rows []map[string]any, src Source, name string) ([]string, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("dataset %s: no rows", name)
	}
	field := src.Field
	if field == "" {
		for _, f := range commonFields {
			if _, ok := rows[0][f]; ok {
				field = f
				break
			}
		}
	}
	if _, ok := rows[0][field]; !ok || field == "" {
		return nil, fmt.Errorf("dataset %s: no column %q; columns are %s (choose one with #name)", name, field, columns(rows[0]))
	}
	var out []string
	for _, r := range rows {
		keep := true
		for k, v := range src.Where {
			if fmt.Sprint(r[k]) != v {
				keep = false
				break
			}
		}
		if !keep {
			continue
		}
		switch v := r[field].(type) {
		case string:
			if strings.TrimSpace(v) != "" {
				out = append(out, v)
			}
		case []any: // e.g. multi-turn "turns": take the first
			if len(v) > 0 {
				if s, ok := v[0].(string); ok && s != "" {
					out = append(out, s)
				}
			}
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("dataset %s: no prompts left after filtering", name)
	}
	return out, nil
}

func columns(row map[string]any) string {
	var cs []string
	for k := range row {
		cs = append(cs, k)
	}
	return strings.Join(cs, ", ")
}

// readFile parses .jsonl, .json (array of objects), .csv, .tsv and .txt (one
// prompt per line, column "text").
func readFile(path string) ([]map[string]any, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jsonl":
		var rows []map[string]any
		for i, line := range bytes.Split(data, []byte("\n")) {
			if len(bytes.TrimSpace(line)) == 0 {
				continue
			}
			var r map[string]any
			if err := json.Unmarshal(line, &r); err != nil {
				return nil, fmt.Errorf("%s line %d: %w", path, i+1, err)
			}
			rows = append(rows, r)
		}
		return rows, nil
	case ".json":
		var rows []map[string]any
		if err := json.Unmarshal(data, &rows); err != nil {
			return nil, fmt.Errorf("%s: want a JSON array of objects: %w", path, err)
		}
		return rows, nil
	case ".csv", ".tsv":
		r := csv.NewReader(bytes.NewReader(data))
		if strings.HasSuffix(strings.ToLower(path), ".tsv") {
			r.Comma = '\t'
		}
		r.FieldsPerRecord = -1
		recs, err := r.ReadAll()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if len(recs) < 2 {
			return nil, fmt.Errorf("%s: no data rows", path)
		}
		var rows []map[string]any
		for _, rec := range recs[1:] {
			row := map[string]any{}
			for i, h := range recs[0] {
				if i < len(rec) {
					row[strings.TrimPrefix(h, "\ufeff")] = rec[i]
				}
			}
			rows = append(rows, row)
		}
		return rows, nil
	case ".txt":
		var rows []map[string]any
		for _, line := range strings.Split(string(data), "\n") {
			if s := strings.TrimSpace(line); s != "" {
				rows = append(rows, map[string]any{"text": s})
			}
		}
		return rows, nil
	}
	return nil, fmt.Errorf("%s: unsupported file type (want .jsonl, .json, .csv, .tsv or .txt)", path)
}
