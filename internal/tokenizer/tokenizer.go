// Package tokenizer turns text into token IDs and back, reading HuggingFace's
// tokenizer.json directly.
//
// Scope: byte-level BPE, the scheme used by Qwen3-era models (Qwen3, Qwen3.5,
// Llama 3.x, Mistral Small 3+, ...). Encoding runs the same pipeline as the
// reference `tokenizers` library:
//
//  1. split out added tokens (<|im_start|>, <think>, ...), matched verbatim
//  2. normalize the remaining text (Unicode NFC)
//  3. pre-tokenize: split into word-like pieces with the model's regex
//  4. byte-level map: every UTF-8 byte becomes one printable character
//  5. BPE: start from single characters, repeatedly merge the adjacent pair
//     with the best (lowest) merge rank until no listed merge applies
//  6. post-process: add a BOS token if the model's template says so
package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/dlclark/regexp2"
	"github.com/kartikeywastaken/machus/internal/jinja"
	"golang.org/x/text/unicode/norm"
)

// Tokenizer is a loaded byte-level BPE tokenizer.
type Tokenizer struct {
	vocab        map[string]int32
	idToTok      []string
	merges       map[[2]int32]merge
	ignoreMerges bool

	normalize   func(string) string
	splits      []splitStep // regex splits before byte-level mapping
	prefixSpace bool        // ByteLevel add_prefix_space

	added      []addedToken // longest first
	addedByID  map[int32]addedToken
	addedFirst map[rune][]int // first rune -> indexes into added

	prefixIDs, suffixIDs []int32 // post-processor template around the text

	cache map[string][]int32

	// Special tokens from tokenizer_config.json / generation_config.json.
	BOS          string
	EOS          []int32 // all ids that end generation
	PadID        int32   // -1 if unknown
	ChatTemplate string
	// SpecialTokens are the named special tokens a chat template can use
	// (bos_token, eos_token, pad_token, ...), as transformers passes them.
	SpecialTokens map[string]string

	chatTpl    *jinja.Template // parsed ChatTemplate, on first use
	chatTplSrc string
}

type merge struct {
	rank int
	id   int32
}

type addedToken struct {
	id                      int32
	content                 string
	special, lstrip, rstrip bool
}

type splitStep struct {
	re       *regexp2.Regexp
	behavior string // "isolated", "removed", "mergedwithprevious", "mergedwithnext"
	invert   bool
}

// Load reads tokenizer.json (and the config files next to it) from dir.
func Load(dir string) (*Tokenizer, error) {
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	t, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	if err := t.loadConfigs(dir); err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	return t, nil
}

// ---------------------------------------------------------------------------
// tokenizer.json parsing
// ---------------------------------------------------------------------------

type rawFile struct {
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
		LStrip  bool   `json:"lstrip"`
		RStrip  bool   `json:"rstrip"`
	} `json:"added_tokens"`
	Normalizer    json.RawMessage `json:"normalizer"`
	PreTokenizer  json.RawMessage `json:"pre_tokenizer"`
	PostProcessor json.RawMessage `json:"post_processor"`
	Decoder       json.RawMessage `json:"decoder"`
	Model         struct {
		Type         string           `json:"type"`
		Vocab        map[string]int32 `json:"vocab"`
		Merges       json.RawMessage  `json:"merges"`
		ByteFallback bool             `json:"byte_fallback"`
		IgnoreMerges bool             `json:"ignore_merges"`
		ContPrefix   *string          `json:"continuing_subword_prefix"`
		EndSuffix    *string          `json:"end_of_word_suffix"`
	} `json:"model"`
}

// component is the generic shape of normalizers / pre-tokenizers / processors.
type component struct {
	Type          string            `json:"type"`
	Normalizers   []json.RawMessage `json:"normalizers"`
	Pretokenizers []json.RawMessage `json:"pretokenizers"`
	Processors    []json.RawMessage `json:"processors"`
	Decoders      []json.RawMessage `json:"decoders"`
	Pattern       struct {
		Regex  *string `json:"Regex"`
		String *string `json:"String"`
	} `json:"pattern"`
	Behavior       string `json:"behavior"`
	Invert         bool   `json:"invert"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	UseRegex       *bool  `json:"use_regex"`
	Single         []struct {
		SpecialToken *struct {
			ID string `json:"id"`
		} `json:"SpecialToken"`
		Sequence *struct {
			ID string `json:"id"`
		} `json:"Sequence"`
	} `json:"single"`
	SpecialTokens map[string]struct {
		IDs []int32 `json:"ids"`
	} `json:"special_tokens"`
}

// gpt2Regex is what ByteLevel uses when use_regex is true.
const gpt2Regex = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`

// Parse builds a Tokenizer from the contents of tokenizer.json.
func Parse(data []byte) (*Tokenizer, error) {
	var f rawFile
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	if f.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer model %q is not supported (only byte-level BPE, used by Qwen3-era models)", f.Model.Type)
	}
	if f.Model.ByteFallback {
		return nil, fmt.Errorf("byte-fallback (SentencePiece-style) tokenizers are not supported; only byte-level BPE (Qwen3-era models)")
	}
	if (f.Model.ContPrefix != nil && *f.Model.ContPrefix != "") || (f.Model.EndSuffix != nil && *f.Model.EndSuffix != "") {
		return nil, fmt.Errorf("BPE subword prefixes/suffixes are not supported")
	}

	t := &Tokenizer{
		vocab: f.Model.Vocab, ignoreMerges: f.Model.IgnoreMerges,
		addedByID: map[int32]addedToken{}, addedFirst: map[rune][]int{},
		cache: map[string][]int32{}, PadID: -1, normalize: func(s string) string { return s },
	}

	// Vocabulary (+ added tokens, which may extend it).
	maxID := int32(-1)
	for _, id := range t.vocab {
		maxID = max(maxID, id)
	}
	for _, a := range f.AddedTokens {
		maxID = max(maxID, a.ID)
	}
	t.idToTok = make([]string, maxID+1)
	for tok, id := range t.vocab {
		t.idToTok[id] = tok
	}

	// Merges: either ["a b", ...] or [["a","b"], ...].
	var asStrings []string
	var asPairs [][2]string
	if err := json.Unmarshal(f.Model.Merges, &asStrings); err != nil {
		if err2 := json.Unmarshal(f.Model.Merges, &asPairs); err2 != nil {
			return nil, fmt.Errorf("model.merges: %w", err)
		}
	} else {
		asPairs = make([][2]string, len(asStrings))
		for i, s := range asStrings {
			a, b, ok := strings.Cut(s, " ")
			if !ok {
				return nil, fmt.Errorf("model.merges[%d] %q is not a pair", i, s)
			}
			asPairs[i] = [2]string{a, b}
		}
	}
	t.merges = make(map[[2]int32]merge, len(asPairs))
	for rank, p := range asPairs {
		a, okA := t.vocab[p[0]]
		b, okB := t.vocab[p[1]]
		m, okM := t.vocab[p[0]+p[1]]
		if !okA || !okB || !okM {
			continue // the reference library also skips merges it cannot apply
		}
		key := [2]int32{a, b}
		if _, dup := t.merges[key]; !dup {
			t.merges[key] = merge{rank: rank, id: m}
		}
	}

	// Added tokens.
	for _, a := range f.AddedTokens {
		at := addedToken{id: a.ID, content: a.Content, special: a.Special, lstrip: a.LStrip, rstrip: a.RStrip}
		t.added = append(t.added, at)
		t.addedByID[a.ID] = at
		if int(a.ID) < len(t.idToTok) && t.idToTok[a.ID] == "" {
			t.idToTok[a.ID] = a.Content
		}
	}
	sort.SliceStable(t.added, func(i, j int) bool { return len(t.added[i].content) > len(t.added[j].content) })
	for i, a := range t.added {
		r, _ := utf8.DecodeRuneInString(a.content)
		t.addedFirst[r] = append(t.addedFirst[r], i)
	}

	if err := t.parseNormalizer(f.Normalizer); err != nil {
		return nil, err
	}
	if err := t.parsePreTokenizer(f.PreTokenizer); err != nil {
		return nil, err
	}
	if err := t.parsePostProcessor(f.PostProcessor); err != nil {
		return nil, err
	}
	if err := checkDecoder(f.Decoder); err != nil {
		return nil, err
	}
	return t, nil
}

func isNull(raw json.RawMessage) bool { return len(raw) == 0 || string(raw) == "null" }

func (t *Tokenizer) parseNormalizer(raw json.RawMessage) error {
	if isNull(raw) {
		return nil
	}
	var c component
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	switch c.Type {
	case "NFC":
		t.normalize = norm.NFC.String
	case "NFKC":
		t.normalize = norm.NFKC.String
	case "Sequence":
		var fs []func(string) string
		for _, sub := range c.Normalizers {
			saved := t.normalize
			if err := t.parseNormalizer(sub); err != nil {
				return err
			}
			fs = append(fs, t.normalize)
			t.normalize = saved
		}
		t.normalize = func(s string) string {
			for _, f := range fs {
				s = f(s)
			}
			return s
		}
	default:
		return fmt.Errorf("normalizer %q is not supported", c.Type)
	}
	return nil
}

func (t *Tokenizer) parsePreTokenizer(raw json.RawMessage) error {
	if isNull(raw) {
		return fmt.Errorf("no pre-tokenizer: not a byte-level BPE tokenizer")
	}
	var c component
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	parts := []json.RawMessage{raw}
	if c.Type == "Sequence" {
		parts = c.Pretokenizers
	}
	sawByteLevel := false
	for _, p := range parts {
		var s component
		if err := json.Unmarshal(p, &s); err != nil {
			return err
		}
		if sawByteLevel {
			return fmt.Errorf("pre-tokenizer %q after ByteLevel is not supported", s.Type)
		}
		switch s.Type {
		case "Split":
			pat := ""
			switch {
			case s.Pattern.Regex != nil:
				pat = *s.Pattern.Regex
			case s.Pattern.String != nil:
				pat = regexp2.Escape(*s.Pattern.String)
			default:
				return fmt.Errorf("Split pre-tokenizer without a pattern")
			}
			re, err := regexp2.Compile(pat, regexp2.Unicode)
			if err != nil {
				return fmt.Errorf("Split regex %q: %w", pat, err)
			}
			b := strings.ToLower(s.Behavior)
			switch b {
			case "isolated", "removed", "mergedwithprevious", "mergedwithnext":
			default:
				return fmt.Errorf("Split behavior %q is not supported", s.Behavior)
			}
			t.splits = append(t.splits, splitStep{re: re, behavior: b, invert: s.Invert})
		case "ByteLevel":
			sawByteLevel = true
			t.prefixSpace = s.AddPrefixSpace
			if s.UseRegex == nil || *s.UseRegex {
				re := regexp2.MustCompile(gpt2Regex, regexp2.Unicode)
				t.splits = append(t.splits, splitStep{re: re, behavior: "isolated"})
			}
		default:
			return fmt.Errorf("pre-tokenizer %q is not supported (byte-level BPE only)", s.Type)
		}
	}
	if !sawByteLevel {
		return fmt.Errorf("pre-tokenizer has no ByteLevel step: not a byte-level BPE tokenizer")
	}
	return nil
}

func (t *Tokenizer) parsePostProcessor(raw json.RawMessage) error {
	if isNull(raw) {
		return nil
	}
	var c component
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	switch c.Type {
	case "ByteLevel":
		return nil // only affects offsets, not ids
	case "Sequence":
		for _, p := range c.Processors {
			if err := t.parsePostProcessor(p); err != nil {
				return err
			}
		}
		return nil
	case "TemplateProcessing":
		seen := false
		for _, item := range c.Single {
			switch {
			case item.Sequence != nil:
				seen = true
			case item.SpecialToken != nil:
				ids := c.SpecialTokens[item.SpecialToken.ID].IDs
				if seen {
					t.suffixIDs = append(t.suffixIDs, ids...)
				} else {
					t.prefixIDs = append(t.prefixIDs, ids...)
				}
			}
		}
		return nil
	}
	return fmt.Errorf("post-processor %q is not supported", c.Type)
}

func checkDecoder(raw json.RawMessage) error {
	if isNull(raw) {
		return fmt.Errorf("no decoder: not a byte-level BPE tokenizer")
	}
	var c component
	if err := json.Unmarshal(raw, &c); err != nil {
		return err
	}
	if c.Type == "ByteLevel" {
		return nil
	}
	if c.Type == "Sequence" {
		for _, d := range c.Decoders {
			var s component
			json.Unmarshal(d, &s)
			if s.Type == "ByteLevel" {
				return nil
			}
		}
	}
	return fmt.Errorf("decoder %q is not supported (byte-level BPE only)", c.Type)
}

// ---------------------------------------------------------------------------
// Configs next to tokenizer.json
// ---------------------------------------------------------------------------

func (t *Tokenizer) loadConfigs(dir string) error {
	var tc map[string]any
	if b, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		if err := json.Unmarshal(b, &tc); err != nil {
			return fmt.Errorf("tokenizer_config.json: %w", err)
		}
	}
	tokenString := func(v any) string {
		switch x := v.(type) {
		case string:
			return x
		case map[string]any:
			s, _ := x["content"].(string)
			return s
		}
		return ""
	}
	t.BOS = tokenString(tc["bos_token"])
	eos := map[int32]bool{}
	if id, ok := t.TokenID(tokenString(tc["eos_token"])); ok {
		eos[id] = true
	}
	if id, ok := t.TokenID(tokenString(tc["pad_token"])); ok {
		t.PadID = id
	}
	// Named special tokens for chat templates: tokenizer_config.json, then
	// special_tokens_map.json, then extra_special_tokens.
	t.SpecialTokens = map[string]string{}
	addSpecial := func(m map[string]any) {
		for k, v := range m {
			if strings.HasSuffix(k, "_token") && !strings.HasPrefix(k, "add_") {
				if s := tokenString(v); s != "" {
					t.SpecialTokens[k] = s
				}
			}
		}
	}
	addSpecial(tc)
	var stm map[string]any
	if b, err := os.ReadFile(filepath.Join(dir, "special_tokens_map.json")); err == nil {
		json.Unmarshal(b, &stm)
	}
	addSpecial(stm)
	if extra, ok := tc["extra_special_tokens"].(map[string]any); ok {
		addSpecial(extra)
	}
	switch ct := tc["chat_template"].(type) {
	case string:
		t.ChatTemplate = ct
	case []any: // [{"name": "default", "template": "..."}, ...]
		for _, e := range ct {
			if m, ok := e.(map[string]any); ok && m["name"] == "default" {
				t.ChatTemplate, _ = m["template"].(string)
			}
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja")); err == nil {
		t.ChatTemplate = string(b)
	}

	var gc map[string]any
	if b, err := os.ReadFile(filepath.Join(dir, "generation_config.json")); err == nil {
		json.Unmarshal(b, &gc)
	}
	switch v := gc["eos_token_id"].(type) {
	case float64:
		eos[int32(v)] = true
	case []any:
		for _, x := range v {
			if f, ok := x.(float64); ok {
				eos[int32(f)] = true
			}
		}
	}
	// Model-level config can also name EOS ids (e.g. Qwen3.5's text_config).
	var mc map[string]any
	if b, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		json.Unmarshal(b, &mc)
	}
	for _, m := range []map[string]any{mc, asMap(mc["text_config"])} {
		switch v := m["eos_token_id"].(type) {
		case float64:
			eos[int32(v)] = true
		case []any:
			for _, x := range v {
				if f, ok := x.(float64); ok {
					eos[int32(f)] = true
				}
			}
		}
	}
	for id := range eos {
		t.EOS = append(t.EOS, id)
	}
	sort.Slice(t.EOS, func(i, j int) bool { return t.EOS[i] < t.EOS[j] })
	return nil
}

func asMap(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

// VocabSize is the number of ids (including added tokens).
func (t *Tokenizer) VocabSize() int { return len(t.idToTok) }

// TokenID looks up a token's id (regular or added).
func (t *Tokenizer) TokenID(tok string) (int32, bool) {
	if tok == "" {
		return 0, false
	}
	for _, a := range t.added {
		if a.content == tok {
			return a.id, true
		}
	}
	id, ok := t.vocab[tok]
	return id, ok
}

// IsSpecial reports whether id is a special added token (<|im_start|>, ...).
func (t *Tokenizer) IsSpecial(id int32) bool { return t.addedByID[id].special }

// IsEOS reports whether id ends generation.
func (t *Tokenizer) IsEOS(id int32) bool {
	for _, e := range t.EOS {
		if e == id {
			return true
		}
	}
	return false
}
