package tokenizer

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// byteToRune / runeToByte: GPT-2's reversible byte→printable-character map.
// Printable Latin-1 bytes map to themselves; the rest (space, control bytes,
// ...) are shifted to code points 256+n so every byte has a visible character
// (that is why a space shows up as "Ġ" in these vocabularies).
var byteToRune [256]rune
var runeToByte = map[rune]byte{}

func init() {
	n := 0
	for b := 0; b < 256; b++ {
		printable := (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
		if printable {
			byteToRune[b] = rune(b)
		} else {
			byteToRune[b] = rune(256 + n)
			n++
		}
		runeToByte[byteToRune[b]] = byte(b)
	}
}

// Encode turns text into token ids. addSpecial adds the model's template
// tokens (e.g. Llama 3's <|begin_of_text|>); chat prompts built from a chat
// template usually contain them already, so pass false there.
func (t *Tokenizer) Encode(text string, addSpecial bool) []int32 {
	var ids []int32
	if addSpecial {
		ids = append(ids, t.prefixIDs...)
	}
	for _, seg := range t.splitAdded(text) {
		if seg.added {
			ids = append(ids, seg.id)
			continue
		}
		for _, piece := range t.preTokenize(t.normalize(seg.text)) {
			ids = append(ids, t.bpe(piece)...)
		}
	}
	if addSpecial {
		ids = append(ids, t.suffixIDs...)
	}
	return ids
}

type segment struct {
	text  string
	added bool
	id    int32
}

// splitAdded cuts text at added tokens (longest match first), honouring their
// lstrip/rstrip flags (swallow whitespace on that side).
func (t *Tokenizer) splitAdded(text string) []segment {
	if len(t.added) == 0 {
		return []segment{{text: text}}
	}
	var out []segment
	start := 0 // start of the pending plain-text segment
	for i := 0; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		var hit *addedToken
		for _, k := range t.addedFirst[r] {
			if strings.HasPrefix(text[i:], t.added[k].content) {
				hit = &t.added[k]
				break // candidates are longest first
			}
		}
		if hit == nil {
			i += size
			continue
		}
		plain := text[start:i]
		if hit.lstrip {
			plain = strings.TrimRightFunc(plain, unicode.IsSpace)
		}
		if plain != "" {
			out = append(out, segment{text: plain})
		}
		out = append(out, segment{added: true, id: hit.id})
		i += len(hit.content)
		if hit.rstrip {
			for i < len(text) {
				r, size := utf8.DecodeRuneInString(text[i:])
				if !unicode.IsSpace(r) {
					break
				}
				i += size
			}
		}
		start = i
	}
	if start < len(text) {
		out = append(out, segment{text: text[start:]})
	}
	return out
}

// preTokenize splits normalized text into pieces and byte-level maps them.
func (t *Tokenizer) preTokenize(text string) []string {
	if text == "" {
		return nil
	}
	if t.prefixSpace && !strings.HasPrefix(text, " ") {
		text = " " + text
	}
	pieces := []string{text}
	for _, st := range t.splits {
		var next []string
		for _, p := range pieces {
			next = append(next, st.apply(p)...)
		}
		pieces = next
	}
	out := make([]string, 0, len(pieces))
	for _, p := range pieces {
		var b strings.Builder
		for i := 0; i < len(p); i++ {
			b.WriteRune(byteToRune[p[i]])
		}
		out = append(out, b.String())
	}
	return out
}

// apply runs one regex split. regexp2 reports positions in runes.
func (st splitStep) apply(s string) []string {
	runes := []rune(s)
	type span struct{ start, end int }
	var matches []span
	m, _ := st.re.FindRunesMatch(runes)
	for m != nil {
		if m.Length > 0 {
			matches = append(matches, span{m.Index, m.Index + m.Length})
		}
		m, _ = st.re.FindNextMatch(m)
	}

	// Pieces as (text, isMatch). invert swaps which parts count as matches.
	type piece struct {
		s       string
		isMatch bool
	}
	var ps []piece
	prev := 0
	for _, sp := range matches {
		if sp.start > prev {
			ps = append(ps, piece{string(runes[prev:sp.start]), st.invert})
		}
		ps = append(ps, piece{string(runes[sp.start:sp.end]), !st.invert})
		prev = sp.end
	}
	if prev < len(runes) {
		ps = append(ps, piece{string(runes[prev:]), st.invert})
	}

	var out []string
	switch st.behavior {
	case "isolated":
		for _, p := range ps {
			out = append(out, p.s)
		}
	case "removed":
		for _, p := range ps {
			if !p.isMatch {
				out = append(out, p.s)
			}
		}
	case "mergedwithprevious":
		for _, p := range ps {
			if p.isMatch && len(out) > 0 {
				out[len(out)-1] += p.s
			} else {
				out = append(out, p.s)
			}
		}
	case "mergedwithnext":
		pending := ""
		for _, p := range ps {
			if p.isMatch {
				pending += p.s
				continue
			}
			out = append(out, pending+p.s)
			pending = ""
		}
		if pending != "" {
			out = append(out, pending)
		}
	}
	return out
}

// bpe encodes one byte-level-mapped piece.
func (t *Tokenizer) bpe(piece string) []int32 {
	if ids, ok := t.cache[piece]; ok {
		return ids
	}
	if t.ignoreMerges {
		if id, ok := t.vocab[piece]; ok {
			return t.remember(piece, []int32{id})
		}
	}
	syms := make([]int32, 0, len(piece))
	for _, r := range piece {
		id, ok := t.vocab[string(r)]
		if !ok {
			continue // cannot happen with a complete byte alphabet; the reference drops it too
		}
		syms = append(syms, id)
	}
	for len(syms) > 1 {
		best, bestRank := -1, int(^uint(0)>>1)
		var bestID int32
		for i := 0; i+1 < len(syms); i++ {
			if m, ok := t.merges[[2]int32{syms[i], syms[i+1]}]; ok && m.rank < bestRank {
				best, bestRank, bestID = i, m.rank, m.id
			}
		}
		if best < 0 {
			break
		}
		syms[best] = bestID
		syms = append(syms[:best+1], syms[best+2:]...)
	}
	return t.remember(piece, syms)
}

func (t *Tokenizer) remember(piece string, ids []int32) []int32 {
	if len(t.cache) < 1<<16 {
		t.cache[piece] = ids
	}
	return ids
}

// Decode turns ids back into text. skipSpecial drops special added tokens
// (<|im_end|>, ...); non-special added tokens such as Qwen's <think> stay.
// Invalid UTF-8 (e.g. half an emoji at the end of a stream) becomes U+FFFD.
func (t *Tokenizer) Decode(ids []int32, skipSpecial bool) string {
	var out strings.Builder
	var pending []byte
	flush := func() {
		out.WriteString(strings.ToValidUTF8(string(pending), "�"))
		pending = pending[:0]
	}
	for _, id := range ids {
		if a, ok := t.addedByID[id]; ok {
			if a.special && skipSpecial {
				continue
			}
			flush()
			out.WriteString(a.content)
			continue
		}
		if id < 0 || int(id) >= len(t.idToTok) {
			continue
		}
		for _, r := range t.idToTok[id] {
			if b, ok := runeToByte[r]; ok {
				pending = append(pending, b)
			} else {
				pending = utf8.AppendRune(pending, r)
			}
		}
	}
	flush()
	return out.String()
}
