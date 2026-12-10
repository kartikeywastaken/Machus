package jinja

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Values are: nil (None), Undefined, bool, int64, float64, string, *List,
// *Dict, *Namespace, *Macro and Func.

// Undefined is a missing variable or attribute.
type Undefined struct{ Name string }

// List is a Python list, or a tuple when Tuple is set.
type List struct {
	Items []any
	Tuple bool
}

// Dict is an insertion-ordered Python dict with string keys.
type Dict struct {
	keys []string
	m    map[string]any
}

// NewDict builds a Dict from alternating keys and values.
func NewDict(kv ...any) *Dict {
	d := &Dict{m: map[string]any{}}
	for i := 0; i+1 < len(kv); i += 2 {
		d.Set(kv[i].(string), kv[i+1])
	}
	return d
}

func (d *Dict) Set(k string, v any) {
	if _, ok := d.m[k]; !ok {
		d.keys = append(d.keys, k)
	}
	d.m[k] = v
}

func (d *Dict) Get(k string) (any, bool) {
	v, ok := d.m[k]
	return v, ok
}

func (d *Dict) Keys() []string { return d.keys }
func (d *Dict) Len() int       { return len(d.keys) }

// Namespace is the mutable object returned by namespace().
type Namespace struct{ attrs *Dict }

// Func is a callable: a global, a bound method or a loop.cycle.
type Func func(args []any, kw *Dict) (any, error)

// Macro is a {% macro %} closure.
type Macro struct {
	node *macroNode
	r    *renderer
}

// fromGo converts Go values passed to Render.
func fromGo(v any) any {
	switch x := v.(type) {
	case nil, bool, int64, float64, string, *List, *Dict, *Namespace, Func, Undefined:
		return x
	case int:
		return int64(x)
	case int32:
		return int64(x)
	case float32:
		return float64(x)
	case []string:
		l := &List{}
		for _, s := range x {
			l.Items = append(l.Items, s)
		}
		return l
	case []any:
		l := &List{}
		for _, e := range x {
			l.Items = append(l.Items, fromGo(e))
		}
		return l
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		d := NewDict()
		for _, k := range keys {
			d.Set(k, fromGo(x[k]))
		}
		return d
	}
	return fmt.Sprintf("<%T>", v)
}

func isUndef(v any) bool { _, ok := v.(Undefined); return ok }

func truthy(v any) bool {
	switch x := v.(type) {
	case nil, Undefined:
		return false
	case bool:
		return x
	case int64:
		return x != 0
	case float64:
		return x != 0
	case string:
		return x != ""
	case *List:
		return len(x.Items) > 0
	case *Dict:
		return x.Len() > 0
	}
	return true
}

func typeName(v any) string {
	switch v.(type) {
	case nil:
		return "NoneType"
	case Undefined:
		return "Undefined"
	case bool:
		return "bool"
	case int64:
		return "int"
	case float64:
		return "float"
	case string:
		return "str"
	case *List:
		if v.(*List).Tuple {
			return "tuple"
		}
		return "list"
	case *Dict:
		return "dict"
	case *Namespace:
		return "Namespace"
	}
	return "function"
}

// toStr is Python str() as Jinja prints it (undefined prints as "").
func toStr(v any) string {
	switch x := v.(type) {
	case Undefined:
		return ""
	case string:
		return x
	}
	return repr(v, false)
}

func pyFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	case math.IsNaN(f):
		return "nan"
	}
	if f == math.Trunc(f) && math.Abs(f) < 1e16 {
		return strconv.FormatFloat(f, 'f', -1, 64) + ".0"
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if strings.Contains(s, "e") {
		mant, exp, _ := strings.Cut(s, "e")
		sign := exp[0]
		digits := strings.TrimLeft(exp[1:], "0")
		if len(digits) < 2 {
			digits = strings.Repeat("0", 2-len(digits)) + digits
		}
		return mant + "e" + string(sign) + digits
	}
	return s
}

func pyStrRepr(s string) string {
	q := "'"
	if strings.Contains(s, "'") && !strings.Contains(s, `"`) {
		q = `"`
	}
	var b strings.Builder
	b.WriteString(q)
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case string(r) == q:
			b.WriteString(`\` + q)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r < 0x20 || r == 0x7f:
			fmt.Fprintf(&b, `\x%02x`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteString(q)
	return b.String()
}

// repr is Python repr() (inner=true for elements inside containers).
func repr(v any, inner bool) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case Undefined:
		return ""
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int64:
		return strconv.FormatInt(x, 10)
	case float64:
		return pyFloat(x)
	case string:
		if inner {
			return pyStrRepr(x)
		}
		return x
	case *List:
		parts := make([]string, len(x.Items))
		for i, e := range x.Items {
			parts[i] = repr(e, true)
		}
		if x.Tuple {
			if len(parts) == 1 {
				return "(" + parts[0] + ",)"
			}
			return "(" + strings.Join(parts, ", ") + ")"
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *Dict:
		parts := make([]string, 0, x.Len())
		for _, k := range x.keys {
			parts = append(parts, pyStrRepr(k)+": "+repr(x.m[k], true))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case *Namespace:
		return "<Namespace " + repr(x.attrs, true) + ">"
	}
	return "<function>"
}

// ---- equality and ordering (Python semantics) ----

func numeric(v any) (float64, bool) {
	switch x := v.(type) {
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	case int64:
		return float64(x), true
	case float64:
		return x, true
	}
	return 0, false
}

func equal(a, b any) bool {
	if isUndef(a) || isUndef(b) {
		return isUndef(a) && isUndef(b)
	}
	if fa, ok := numeric(a); ok {
		if fb, ok := numeric(b); ok {
			return fa == fb
		}
		return false
	}
	switch x := a.(type) {
	case nil:
		return b == nil
	case string:
		y, ok := b.(string)
		return ok && x == y
	case *List:
		y, ok := b.(*List)
		if !ok || len(x.Items) != len(y.Items) {
			return false
		}
		for i := range x.Items {
			if !equal(x.Items[i], y.Items[i]) {
				return false
			}
		}
		return true
	case *Dict:
		y, ok := b.(*Dict)
		if !ok || x.Len() != y.Len() {
			return false
		}
		for _, k := range x.keys {
			yv, ok := y.m[k]
			if !ok || !equal(x.m[k], yv) {
				return false
			}
		}
		return true
	}
	return a == b
}

// less compares two values like Python's <.
func less(a, b any) (bool, error) {
	if fa, ok := numeric(a); ok {
		if fb, ok := numeric(b); ok {
			return fa < fb, nil
		}
	}
	if sa, ok := a.(string); ok {
		if sb, ok := b.(string); ok {
			return sa < sb, nil
		}
	}
	if la, ok := a.(*List); ok {
		if lb, ok := b.(*List); ok {
			for i := 0; i < len(la.Items) && i < len(lb.Items); i++ {
				if equal(la.Items[i], lb.Items[i]) {
					continue
				}
				return less(la.Items[i], lb.Items[i])
			}
			return len(la.Items) < len(lb.Items), nil
		}
	}
	return false, fmt.Errorf("'<' not supported between instances of '%s' and '%s'", typeName(a), typeName(b))
}

// length is Python len().
func length(v any) (int, error) {
	switch x := v.(type) {
	case Undefined:
		return 0, nil
	case string:
		return utf8.RuneCountInString(x), nil
	case *List:
		return len(x.Items), nil
	case *Dict:
		return x.Len(), nil
	case *Namespace:
		return x.attrs.Len(), nil
	}
	return 0, fmt.Errorf("object of type '%s' has no len()", typeName(v))
}

// iterate returns the items a for loop sees.
func iterate(v any) ([]any, error) {
	switch x := v.(type) {
	case Undefined:
		return nil, nil
	case *List:
		return x.Items, nil
	case *Dict:
		out := make([]any, len(x.keys))
		for i, k := range x.keys {
			out[i] = k
		}
		return out, nil
	case string:
		var out []any
		for _, r := range x {
			out = append(out, string(r))
		}
		return out, nil
	}
	return nil, fmt.Errorf("'%s' object is not iterable", typeName(v))
}

// ---- JSON (Python json.dumps with ensure_ascii=False) ----

// jsonOpts mirrors json.dumps arguments: indent nil means one line.
type jsonOpts struct {
	indent   *string
	itemSep  string
	keySep   string
	sortKeys bool
}

func toJSON(v any, o jsonOpts, level int) (string, error) {
	switch x := v.(type) {
	case nil:
		return "null", nil
	case bool:
		if x {
			return "true", nil
		}
		return "false", nil
	case int64:
		return strconv.FormatInt(x, 10), nil
	case float64:
		switch {
		case math.IsInf(x, 1):
			return "Infinity", nil
		case math.IsInf(x, -1):
			return "-Infinity", nil
		case math.IsNaN(x):
			return "NaN", nil
		}
		return pyFloat(x), nil
	case string:
		return jsonString(x), nil
	case *Namespace:
		return toJSON(x.attrs, o, level)
	case *List, *Dict:
		var parts []string
		open, close := "[", "]"
		if l, ok := x.(*List); ok {
			for _, e := range l.Items {
				s, err := toJSON(e, o, level+1)
				if err != nil {
					return "", err
				}
				parts = append(parts, s)
			}
		} else {
			open, close = "{", "}"
			d := x.(*Dict)
			keys := append([]string(nil), d.keys...)
			if o.sortKeys {
				sort.Strings(keys)
			}
			for _, k := range keys {
				s, err := toJSON(d.m[k], o, level+1)
				if err != nil {
					return "", err
				}
				parts = append(parts, jsonString(k)+o.keySep+s)
			}
		}
		if len(parts) == 0 {
			return open + close, nil
		}
		if o.indent == nil {
			return open + strings.Join(parts, o.itemSep) + close, nil
		}
		nl := "\n" + strings.Repeat(*o.indent, level+1)
		return open + nl + strings.Join(parts, o.itemSep+nl) + "\n" + strings.Repeat(*o.indent, level) + close, nil
	}
	return "", fmt.Errorf("Object of type %s is not JSON serializable", typeName(v))
}

func jsonString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}
