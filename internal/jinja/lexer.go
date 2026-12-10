// Package jinja renders Jinja2 templates as Hugging Face transformers does
// for chat templates: Jinja2 semantics with trim_blocks and lstrip_blocks,
// the loopcontrols extension (break/continue), the {% generation %} tag, and
// the globals raise_exception, strftime_now, namespace and dict.
//
// It implements the subset of Jinja2 that chat templates use (statements:
// if, for, set, macro, break, continue, generation, filter; Python-style
// expressions, string and dict methods, common filters and tests). Anything
// else is reported as an error rather than rendered approximately.
package jinja

import (
	"fmt"
	"strings"
	"unicode"
)

type segKind int

const (
	segText segKind = iota
	segVar
	segBlock
)

// segment is a piece of template source: literal text, a {{ }} expression,
// or a {% %} statement (comments are dropped).
type segment struct {
	kind segKind
	src  string
	line int
}

func isSpace(r rune) bool { return unicode.IsSpace(r) }

// split cuts the template into segments, applying Jinja2's whitespace rules:
// "-" strips all whitespace on that side, lstrip_blocks removes indentation
// before a block or comment tag that starts a line ("+" disables it), and
// trim_blocks removes the first newline after a block or comment tag.
func split(src string) ([]segment, error) {
	var segs []segment
	line := 1
	lineStarting := true
	pos := 0
	for pos < len(src) {
		start := nextTag(src, pos)
		if start < 0 {
			segs = append(segs, segment{kind: segText, src: src[pos:], line: line})
			break
		}
		text := src[pos:start]
		open := src[start : start+2]
		kind := map[string]segKind{"{{": segVar, "{%": segBlock, "{#": -1}[open]
		leftMod := byte(0)
		if start+2 < len(src) && (src[start+2] == '-' || src[start+2] == '+') {
			leftMod = src[start+2]
		}
		switch {
		case leftMod == '-':
			text = strings.TrimRightFunc(text, isSpace)
		case leftMod != '+' && kind != segVar:
			// lstrip_blocks: indentation between the last newline (or the
			// start of a line) and the tag is removed.
			lpos := strings.LastIndexByte(text, '\n') + 1
			if lpos > 0 || lineStarting {
				rest := text[lpos:]
				if rest != "" && strings.TrimLeftFunc(rest, isSpace) == "" {
					text = text[:lpos]
				}
			}
		}
		if text != "" {
			segs = append(segs, segment{kind: segText, src: text, line: line})
		}
		line += strings.Count(src[pos:start], "\n")

		// Find the end of the tag, skipping string literals in expressions.
		bodyStart := start + 2
		if leftMod != 0 {
			bodyStart++
		}
		var end, bodyEnd int
		closeTok := map[string]string{"{{": "}}", "{%": "%}", "{#": "#}"}[open]
		if kind == -1 {
			i := strings.Index(src[bodyStart:], "#}")
			if i < 0 {
				return nil, fmt.Errorf("line %d: unclosed comment", line)
			}
			bodyEnd, end = bodyStart+i, bodyStart+i+2
		} else {
			i, err := findClose(src, bodyStart, closeTok)
			if err != nil {
				return nil, fmt.Errorf("line %d: %v", line, err)
			}
			bodyEnd, end = i, i+2
		}
		rightMod := byte(0)
		if bodyEnd > bodyStart && (src[bodyEnd-1] == '-' || src[bodyEnd-1] == '+') {
			rightMod = src[bodyEnd-1]
			bodyEnd--
		}
		body := src[bodyStart:bodyEnd]
		line += strings.Count(src[start:end], "\n")

		// {% raw %}...{% endraw %} is copied verbatim.
		if kind == segBlock && strings.TrimSpace(body) == "raw" {
			re, rawEnd, err := findEndRaw(src, end)
			if err != nil {
				return nil, fmt.Errorf("line %d: %v", line, err)
			}
			segs = append(segs, segment{kind: segText, src: src[end:re], line: line})
			line += strings.Count(src[end:rawEnd], "\n")
			pos = rawEnd
			lineStarting = false
			continue
		}

		switch kind {
		case segVar:
			segs = append(segs, segment{kind: segVar, src: body, line: line})
		case segBlock:
			segs = append(segs, segment{kind: segBlock, src: body, line: line})
		}

		// Whitespace after the tag.
		after := end
		switch {
		case rightMod == '-':
			for after < len(src) {
				r := rune(src[after])
				if r >= 0x80 || !isSpace(r) {
					break
				}
				after++
			}
		case rightMod != '+' && kind != segVar:
			if after < len(src) && src[after] == '\n' {
				after++
			}
		}
		lineStarting = after > end && src[after-1] == '\n'
		line += strings.Count(src[end:after], "\n")
		pos = after
	}
	return segs, nil
}

func nextTag(src string, from int) int {
	for i := from; i+1 < len(src); i++ {
		if src[i] == '{' && (src[i+1] == '{' || src[i+1] == '%' || src[i+1] == '#') {
			return i
		}
	}
	return -1
}

// findClose finds closeTok ("}}" or "%}") after from, ignoring quoted strings.
func findClose(src string, from int, closeTok string) (int, error) {
	var quote byte
	for i := from; i < len(src); i++ {
		c := src[i]
		if quote != 0 {
			if c == '\\' {
				i++
			} else if c == quote {
				quote = 0
			}
			continue
		}
		if c == '\'' || c == '"' {
			quote = c
			continue
		}
		if strings.HasPrefix(src[i:], closeTok) {
			return i, nil
		}
	}
	return 0, fmt.Errorf("unclosed %q", closeTok)
}

func findEndRaw(src string, from int) (textEnd, after int, err error) {
	for i := from; ; {
		j := strings.Index(src[i:], "{%")
		if j < 0 {
			return 0, 0, fmt.Errorf("unclosed raw block")
		}
		k := i + j
		e, err := findClose(src, k+2, "%}")
		if err != nil {
			return 0, 0, err
		}
		if strings.Trim(src[k+2:e], " \t\n-+") == "endraw" {
			return k, e + 2, nil
		}
		i = e + 2
	}
}

// ---- expression tokens ----

type tokKind int

const (
	tkEOF tokKind = iota
	tkName
	tkInt
	tkFloat
	tkString
	tkOp
)

type token struct {
	kind tokKind
	val  string
	num  float64
	n    int64
}

var ops3 = []string{"//", "**", "==", "!=", "<=", ">="}

func tokenize(src string) ([]token, error) {
	var toks []token
	rs := []rune(src)
	for i := 0; i < len(rs); {
		c := rs[i]
		switch {
		case isSpace(c):
			i++
		case c == '_' || unicode.IsLetter(c):
			j := i
			for j < len(rs) && (rs[j] == '_' || unicode.IsLetter(rs[j]) || unicode.IsDigit(rs[j])) {
				j++
			}
			toks = append(toks, token{kind: tkName, val: string(rs[i:j])})
			i = j
		case unicode.IsDigit(c):
			j := i
			isFloat := false
			for j < len(rs) && (unicode.IsDigit(rs[j]) || rs[j] == '_') {
				j++
			}
			if j+1 < len(rs) && rs[j] == '.' && unicode.IsDigit(rs[j+1]) {
				isFloat = true
				j++
				for j < len(rs) && (unicode.IsDigit(rs[j]) || rs[j] == '_') {
					j++
				}
			}
			if j < len(rs) && (rs[j] == 'e' || rs[j] == 'E') {
				k := j + 1
				if k < len(rs) && (rs[k] == '+' || rs[k] == '-') {
					k++
				}
				if k < len(rs) && unicode.IsDigit(rs[k]) {
					isFloat = true
					j = k
					for j < len(rs) && unicode.IsDigit(rs[j]) {
						j++
					}
				}
			}
			lit := strings.ReplaceAll(string(rs[i:j]), "_", "")
			if isFloat {
				var f float64
				fmt.Sscan(lit, &f)
				toks = append(toks, token{kind: tkFloat, val: lit, num: f})
			} else {
				var n int64
				fmt.Sscan(lit, &n)
				toks = append(toks, token{kind: tkInt, val: lit, n: n})
			}
			i = j
		case c == '\'' || c == '"':
			s, n, err := unquote(rs[i:])
			if err != nil {
				return nil, err
			}
			toks = append(toks, token{kind: tkString, val: s})
			i += n
		default:
			op := string(c)
			if i+1 < len(rs) {
				two := string(rs[i : i+2])
				for _, o := range ops3 {
					if two == o {
						op = two
					}
				}
			}
			if !strings.Contains("+-*/%~|.,:()[]{}<>=!", string(c)) {
				return nil, fmt.Errorf("unexpected character %q", c)
			}
			toks = append(toks, token{kind: tkOp, val: op})
			i += len([]rune(op))
		}
	}
	return append(toks, token{kind: tkEOF}), nil
}

// unquote decodes a Python string literal at the start of rs; it returns the
// value and the number of runes consumed.
func unquote(rs []rune) (string, int, error) {
	q := rs[0]
	var b strings.Builder
	for i := 1; i < len(rs); i++ {
		c := rs[i]
		if c == q {
			return b.String(), i + 1, nil
		}
		if c != '\\' || i+1 >= len(rs) {
			b.WriteRune(c)
			continue
		}
		i++
		switch e := rs[i]; e {
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
			b.WriteByte('\r')
		case '0':
			b.WriteByte(0)
		case 'a':
			b.WriteByte('\a')
		case 'b':
			b.WriteByte('\b')
		case 'f':
			b.WriteByte('\f')
		case 'v':
			b.WriteByte('\v')
		case '\\', '\'', '"':
			b.WriteRune(e)
		case '\n':
			// line continuation
		case 'x', 'u', 'U':
			n := map[rune]int{'x': 2, 'u': 4, 'U': 8}[e]
			if i+n >= len(rs) {
				return "", 0, fmt.Errorf("bad \\%c escape", e)
			}
			var v int
			if _, err := fmt.Sscanf(string(rs[i+1:i+1+n]), "%x", &v); err != nil {
				return "", 0, fmt.Errorf("bad \\%c escape", e)
			}
			b.WriteRune(rune(v))
			i += n
		default:
			b.WriteByte('\\')
			b.WriteRune(e)
		}
	}
	return "", 0, fmt.Errorf("unterminated string")
}
