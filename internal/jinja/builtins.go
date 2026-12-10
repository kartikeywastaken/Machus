package jinja

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// arg returns positional argument i, or keyword name, or def.
func arg(args []any, kw *Dict, i int, name string, def any) any {
	if i < len(args) {
		return args[i]
	}
	if kw != nil {
		if v, ok := kw.Get(name); ok {
			return v
		}
	}
	return def
}

// ---- globals (transformers' chat-template environment) ----

func (r *renderer) globals() map[string]any {
	return map[string]any{
		"raise_exception": Func(func(args []any, kw *Dict) (any, error) {
			return nil, &TemplateError{Msg: toStr(arg(args, kw, 0, "message", ""))}
		}),
		"strftime_now": Func(func(args []any, kw *Dict) (any, error) {
			return strftime(r.now, toStr(arg(args, kw, 0, "format", ""))), nil
		}),
		"namespace": Func(func(args []any, kw *Dict) (any, error) {
			ns := &Namespace{attrs: NewDict()}
			for _, a := range args {
				if d, ok := a.(*Dict); ok {
					for _, k := range d.keys {
						ns.attrs.Set(k, d.m[k])
					}
				}
			}
			for _, k := range kw.keys {
				ns.attrs.Set(k, kw.m[k])
			}
			return ns, nil
		}),
		"dict": Func(func(args []any, kw *Dict) (any, error) {
			d := NewDict()
			for _, a := range args {
				if src, ok := a.(*Dict); ok {
					for _, k := range src.keys {
						d.Set(k, src.m[k])
					}
				}
			}
			for _, k := range kw.keys {
				d.Set(k, kw.m[k])
			}
			return d, nil
		}),
		"range": Func(func(args []any, _ *Dict) (any, error) {
			var start, stop, step int64 = 0, 0, 1
			ints := make([]int64, len(args))
			for i, a := range args {
				n, ok := asInt(a)
				if !ok {
					return nil, fmt.Errorf("range() arguments must be integers")
				}
				ints[i] = n
			}
			switch len(ints) {
			case 1:
				stop = ints[0]
			case 2:
				start, stop = ints[0], ints[1]
			case 3:
				start, stop, step = ints[0], ints[1], ints[2]
			default:
				return nil, fmt.Errorf("range() takes 1 to 3 arguments")
			}
			if step == 0 {
				return nil, fmt.Errorf("range() step must not be zero")
			}
			l := &List{}
			for i := start; (step > 0 && i < stop) || (step < 0 && i > stop); i += step {
				l.Items = append(l.Items, i)
			}
			return l, nil
		}),
	}
}

// strftime implements Python's time formatting for the common directives.
func strftime(t time.Time, f string) string {
	var b strings.Builder
	for i := 0; i < len(f); i++ {
		if f[i] != '%' || i+1 >= len(f) {
			b.WriteByte(f[i])
			continue
		}
		i++
		switch f[i] {
		case 'Y':
			fmt.Fprintf(&b, "%04d", t.Year())
		case 'y':
			fmt.Fprintf(&b, "%02d", t.Year()%100)
		case 'm':
			fmt.Fprintf(&b, "%02d", int(t.Month()))
		case 'd':
			fmt.Fprintf(&b, "%02d", t.Day())
		case 'e':
			fmt.Fprintf(&b, "%2d", t.Day())
		case 'H':
			fmt.Fprintf(&b, "%02d", t.Hour())
		case 'I':
			h := t.Hour() % 12
			if h == 0 {
				h = 12
			}
			fmt.Fprintf(&b, "%02d", h)
		case 'M':
			fmt.Fprintf(&b, "%02d", t.Minute())
		case 'S':
			fmt.Fprintf(&b, "%02d", t.Second())
		case 'f':
			fmt.Fprintf(&b, "%06d", t.Nanosecond()/1000)
		case 'p':
			if t.Hour() < 12 {
				b.WriteString("AM")
			} else {
				b.WriteString("PM")
			}
		case 'b', 'h':
			b.WriteString(t.Month().String()[:3])
		case 'B':
			b.WriteString(t.Month().String())
		case 'a':
			b.WriteString(t.Weekday().String()[:3])
		case 'A':
			b.WriteString(t.Weekday().String())
		case 'j':
			fmt.Fprintf(&b, "%03d", t.YearDay())
		case 'w':
			fmt.Fprintf(&b, "%d", int(t.Weekday()))
		case 'Z', 'z':
		case '%':
			b.WriteByte('%')
		case '-':
			if i+1 < len(f) {
				i++
				switch f[i] {
				case 'd':
					fmt.Fprintf(&b, "%d", t.Day())
				case 'm':
					fmt.Fprintf(&b, "%d", int(t.Month()))
				case 'H':
					fmt.Fprintf(&b, "%d", t.Hour())
				default:
					b.WriteString("%-" + string(f[i]))
				}
			}
		default:
			b.WriteByte('%')
			b.WriteByte(f[i])
		}
	}
	return b.String()
}

// ---- tests ----

func runTest(name string, v any, args []any) (bool, error) {
	a0 := func() any {
		if len(args) > 0 {
			return args[0]
		}
		return Undefined{}
	}
	switch name {
	case "defined":
		return !isUndef(v), nil
	case "undefined":
		return isUndef(v), nil
	case "none":
		return v == nil, nil
	case "string":
		_, ok := v.(string)
		return ok, nil
	case "mapping":
		_, ok := v.(*Dict)
		return ok, nil
	case "iterable":
		switch v.(type) {
		case string, *List, *Dict, Undefined:
			return true, nil
		}
		return false, nil
	case "sequence":
		switch v.(type) {
		case string, *List, *Dict:
			return true, nil
		}
		return false, nil
	case "number":
		switch v.(type) {
		case int64, float64, bool:
			return true, nil
		}
		return false, nil
	case "integer":
		_, ok := v.(int64)
		return ok, nil
	case "float":
		_, ok := v.(float64)
		return ok, nil
	case "boolean":
		_, ok := v.(bool)
		return ok, nil
	case "true":
		b, ok := v.(bool)
		return ok && b, nil
	case "false":
		b, ok := v.(bool)
		return ok && !b, nil
	case "callable":
		switch v.(type) {
		case Func, *Macro:
			return true, nil
		}
		return false, nil
	case "eq", "equalto", "==":
		return equal(v, a0()), nil
	case "ne", "!=":
		return !equal(v, a0()), nil
	case "lt", "lessthan", "<":
		return less(v, a0())
	case "gt", "greaterthan", ">":
		return less(a0(), v)
	case "le", "<=":
		lt, err := less(v, a0())
		return lt || equal(v, a0()), err
	case "ge", ">=":
		gt, err := less(a0(), v)
		return gt || equal(v, a0()), err
	case "in":
		return contains(a0(), v)
	case "odd", "even":
		n, ok := asInt(v)
		if !ok {
			return false, fmt.Errorf("%s test needs an integer", name)
		}
		return (n%2 != 0) == (name == "odd"), nil
	case "divisibleby":
		n, ok1 := asInt(v)
		d, ok2 := asInt(a0())
		if !ok1 || !ok2 || d == 0 {
			return false, fmt.Errorf("divisibleby needs integers")
		}
		return n%d == 0, nil
	case "lower", "upper":
		s, ok := v.(string)
		if !ok {
			return false, nil
		}
		hasCased := false
		for _, r := range s {
			if unicode.IsUpper(r) || unicode.IsLower(r) {
				hasCased = true
				if (name == "lower" && unicode.IsUpper(r)) || (name == "upper" && unicode.IsLower(r)) {
					return false, nil
				}
			}
		}
		return hasCased, nil
	case "sameas":
		return equal(v, a0()) && typeName(v) == typeName(a0()), nil
	case "escaped":
		return false, nil
	}
	return false, fmt.Errorf("no test named '%s'", name)
}

// ---- filters ----

func (r *renderer) runFilter(name string, v any, args []any, kw *Dict) (any, error) {
	switch name {
	case "safe", "e", "escape", "forceescape":
		if name == "safe" {
			return v, nil
		}
		s := toStr(v)
		return strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&#34;", "'", "&#39;").Replace(s), nil
	case "string":
		return toStr(v), nil
	case "trim":
		chars := arg(args, kw, 0, "chars", nil)
		return pyStrip(toStr(v), chars, true, true), nil
	case "length", "count":
		n, err := length(v)
		return int64(n), err
	case "upper":
		return strings.ToUpper(toStr(v)), nil
	case "lower":
		return strings.ToLower(toStr(v)), nil
	case "capitalize":
		return pyCapitalize(toStr(v)), nil
	case "title":
		return jinjaTitle(toStr(v)), nil
	case "replace":
		n := int64(-1)
		if c, ok := asInt(arg(args, kw, 2, "count", int64(-1))); ok {
			n = c
		}
		return strings.Replace(toStr(v), toStr(arg(args, kw, 0, "old", "")), toStr(arg(args, kw, 1, "new", "")), int(n)), nil
	case "default", "d":
		def := arg(args, kw, 0, "default_value", "")
		boolean := truthy(arg(args, kw, 1, "boolean", false))
		if isUndef(v) || (boolean && !truthy(v)) {
			return def, nil
		}
		return v, nil
	case "tojson":
		o := jsonOpts{itemSep: ", ", keySep: ": "}
		switch ind := arg(args, kw, 0, "indent", nil).(type) {
		case int64:
			s := strings.Repeat(" ", int(ind))
			o.indent = &s
		case string:
			o.indent = &ind
		}
		if o.indent != nil {
			o.itemSep = ","
		}
		if seps, ok := arg(nil, kw, 0, "separators", nil).(*List); ok && len(seps.Items) == 2 {
			o.itemSep, o.keySep = toStr(seps.Items[0]), toStr(seps.Items[1])
		}
		o.sortKeys = truthy(arg(nil, kw, 0, "sort_keys", false))
		return toJSON(v, o, 0)
	case "items":
		if isUndef(v) {
			return &List{}, nil
		}
		d, ok := v.(*Dict)
		if !ok {
			return nil, fmt.Errorf("items filter needs a mapping, got %s", typeName(v))
		}
		return dictItems(d), nil
	case "dictsort":
		d, ok := v.(*Dict)
		if !ok {
			return nil, fmt.Errorf("dictsort needs a mapping")
		}
		items := dictItems(d).Items
		sort.SliceStable(items, func(i, j int) bool {
			a, b := items[i].(*List).Items[0].(string), items[j].(*List).Items[0].(string)
			return strings.ToLower(a) < strings.ToLower(b)
		})
		return &List{Items: items}, nil
	case "list":
		items, err := iterate(v)
		return &List{Items: append([]any(nil), items...)}, err
	case "first", "last":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return Undefined{}, nil
		}
		if name == "first" {
			return items[0], nil
		}
		return items[len(items)-1], nil
	case "reverse":
		if s, ok := v.(string); ok {
			rs := []rune(s)
			for i, j := 0, len(rs)-1; i < j; i, j = i+1, j-1 {
				rs[i], rs[j] = rs[j], rs[i]
			}
			return string(rs), nil
		}
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		out := &List{}
		for i := len(items) - 1; i >= 0; i-- {
			out.Items = append(out.Items, items[i])
		}
		return out, nil
	case "join":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		attr := arg(args, kw, 1, "attribute", nil)
		parts := make([]string, len(items))
		for i, it := range items {
			if attr != nil {
				if it, err = getattr(it, toStr(attr)); err != nil {
					return nil, err
				}
			}
			parts[i] = toStr(it)
		}
		return strings.Join(parts, toStr(arg(args, kw, 0, "d", ""))), nil
	case "map":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		out := &List{}
		if attr, ok := kw.Get("attribute"); ok {
			def, hasDef := kw.Get("default")
			for _, it := range items {
				x, err := getattr(it, toStr(attr))
				if err != nil {
					return nil, err
				}
				if isUndef(x) && hasDef {
					x = def
				}
				out.Items = append(out.Items, x)
			}
			return out, nil
		}
		if len(args) == 0 {
			return nil, fmt.Errorf("map needs a filter name or attribute=")
		}
		for _, it := range items {
			x, err := r.runFilter(toStr(args[0]), it, args[1:], NewDict())
			if err != nil {
				return nil, err
			}
			out.Items = append(out.Items, x)
		}
		return out, nil
	case "select", "reject", "selectattr", "rejectattr":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		attr := ""
		rest := args
		if strings.HasSuffix(name, "attr") {
			if len(rest) == 0 {
				return nil, fmt.Errorf("%s needs an attribute", name)
			}
			attr, rest = toStr(rest[0]), rest[1:]
		}
		want := !strings.HasPrefix(name, "reject")
		out := &List{}
		for _, it := range items {
			x := it
			if attr != "" {
				if x, err = getattr(it, attr); err != nil {
					return nil, err
				}
			}
			ok := truthy(x)
			if len(rest) > 0 {
				if ok, err = runTest(toStr(rest[0]), x, rest[1:]); err != nil {
					return nil, err
				}
			}
			if ok == want {
				out.Items = append(out.Items, it)
			}
		}
		return out, nil
	case "unique":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		out := &List{}
		for _, it := range items {
			dup := false
			for _, o := range out.Items {
				if equal(o, it) {
					dup = true
					break
				}
			}
			if !dup {
				out.Items = append(out.Items, it)
			}
		}
		return out, nil
	case "sort":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		out := append([]any(nil), items...)
		attr := arg(args, kw, 2, "attribute", nil)
		key := func(x any) any {
			if attr != nil {
				x, _ = getattr(x, toStr(attr))
			}
			if s, ok := x.(string); ok && !truthy(arg(args, kw, 1, "case_sensitive", false)) {
				return strings.ToLower(s)
			}
			return x
		}
		var sortErr error
		sort.SliceStable(out, func(i, j int) bool {
			lt, err := less(key(out[i]), key(out[j]))
			if err != nil {
				sortErr = err
			}
			return lt
		})
		if truthy(arg(args, kw, 0, "reverse", false)) {
			for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
				out[i], out[j] = out[j], out[i]
			}
		}
		return &List{Items: out}, sortErr
	case "sum":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		var acc any = arg(args, kw, 1, "start", int64(0))
		for _, it := range items {
			if acc, err = arith("+", acc, it); err != nil {
				return nil, err
			}
		}
		return acc, nil
	case "min", "max":
		items, err := iterate(v)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return Undefined{}, nil
		}
		best := items[0]
		for _, it := range items[1:] {
			lt, err := less(it, best)
			if err != nil {
				return nil, err
			}
			if lt == (name == "min") && !equal(it, best) {
				best = it
			}
		}
		return best, nil
	case "abs":
		switch n := v.(type) {
		case int64:
			if n < 0 {
				return -n, nil
			}
			return n, nil
		case float64:
			return math.Abs(n), nil
		}
		return nil, fmt.Errorf("abs needs a number")
	case "int":
		switch n := v.(type) {
		case int64:
			return n, nil
		case float64:
			return int64(n), nil
		case bool:
			i, _ := asInt(n)
			return i, nil
		case string:
			if i, err := strconv.ParseInt(strings.TrimSpace(n), 10, 64); err == nil {
				return i, nil
			}
			if f, err := strconv.ParseFloat(strings.TrimSpace(n), 64); err == nil {
				return int64(f), nil
			}
		}
		d, _ := asInt(arg(args, kw, 0, "default", int64(0)))
		return d, nil
	case "float":
		if f, ok := numeric(v); ok {
			return f, nil
		}
		if s, ok := v.(string); ok {
			if f, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil {
				return f, nil
			}
		}
		return 0.0, nil
	case "round":
		f, ok := numeric(v)
		if !ok {
			return nil, fmt.Errorf("round needs a number")
		}
		p, _ := asInt(arg(args, kw, 0, "precision", int64(0)))
		m := math.Pow(10, float64(p))
		switch toStr(arg(args, kw, 1, "method", "common")) {
		case "ceil":
			return math.Ceil(f*m) / m, nil
		case "floor":
			return math.Floor(f*m) / m, nil
		}
		return math.Round(f*m) / m, nil
	case "indent":
		width := arg(args, kw, 0, "width", int64(4))
		pad := toStr(width)
		if n, ok := width.(int64); ok {
			pad = strings.Repeat(" ", int(n))
		}
		first := truthy(arg(args, kw, 1, "first", false))
		blank := truthy(arg(args, kw, 2, "blank", false))
		lines := strings.Split(toStr(v), "\n")
		for i, l := range lines {
			if (i == 0 && !first) || (l == "" && !blank) {
				continue
			}
			lines[i] = pad + l
		}
		return strings.Join(lines, "\n"), nil
	case "wordcount":
		return int64(len(strings.Fields(toStr(v)))), nil
	case "attr":
		return getattr(v, toStr(arg(args, kw, 0, "name", "")))
	case "center":
		w, _ := asInt(arg(args, kw, 0, "width", int64(80)))
		s := toStr(v)
		n := int(w) - len([]rune(s))
		if n <= 0 {
			return s, nil
		}
		left := n / 2
		if n%2 == 1 && len([]rune(s))%2 == 1 {
			left++
		}
		return strings.Repeat(" ", left) + s + strings.Repeat(" ", n-left), nil
	}
	return nil, fmt.Errorf("no filter named '%s'", name)
}

func dictItems(d *Dict) *List {
	out := &List{}
	for _, k := range d.keys {
		out.Items = append(out.Items, &List{Items: []any{k, d.m[k]}, Tuple: true})
	}
	return out
}

// ---- Python string helpers ----

func pyStrip(s string, chars any, left, right bool) string {
	cut := func(r rune) bool { return unicode.IsSpace(r) }
	if cs, ok := chars.(string); ok {
		cut = func(r rune) bool { return strings.ContainsRune(cs, r) }
	}
	if left {
		s = strings.TrimLeftFunc(s, cut)
	}
	if right {
		s = strings.TrimRightFunc(s, cut)
	}
	return s
}

func pyCapitalize(s string) string {
	rs := []rune(strings.ToLower(s))
	if len(rs) > 0 {
		rs[0] = unicode.ToUpper(rs[0])
	}
	return string(rs)
}

// pyTitle is Python str.title(): a letter after a non-letter is upper-cased,
// other letters lower-cased.
func pyTitle(s string) string {
	var b strings.Builder
	prevCased := false
	for _, r := range s {
		cased := unicode.IsLetter(r)
		switch {
		case cased && !prevCased:
			b.WriteRune(unicode.ToUpper(r))
		case cased:
			b.WriteRune(unicode.ToLower(r))
		default:
			b.WriteRune(r)
		}
		prevCased = cased
	}
	return b.String()
}

// jinjaTitle is Jinja's title filter: words start after spaces, dashes and
// opening brackets.
func jinjaTitle(s string) string {
	var b strings.Builder
	start := true
	for _, r := range s {
		if unicode.IsSpace(r) || strings.ContainsRune("-({[<", r) {
			b.WriteRune(r)
			start = true
			continue
		}
		if start {
			b.WriteRune(unicode.ToUpper(r))
		} else {
			b.WriteRune(unicode.ToLower(r))
		}
		start = false
	}
	return b.String()
}

func pySplit(s string, sep any, maxsplit int64, fromRight bool) *List {
	out := &List{}
	add := func(parts []string) *List {
		for _, p := range parts {
			out.Items = append(out.Items, p)
		}
		return out
	}
	if sep == nil || isUndef(sep) {
		fields := strings.Fields(s)
		if maxsplit < 0 || int(maxsplit) >= len(fields)-1 {
			return add(fields)
		}
		// Python keeps the remainder (with inner whitespace) as the last item.
		if fromRight {
			rest := strings.TrimRightFunc(s, unicode.IsSpace)
			var tail []string
			for k := int64(0); k < maxsplit; k++ {
				i := strings.LastIndexFunc(rest, unicode.IsSpace)
				if i < 0 {
					break
				}
				tail = append([]string{rest[i+1:]}, tail...)
				rest = strings.TrimRightFunc(rest[:i], unicode.IsSpace)
			}
			return add(append([]string{strings.TrimLeftFunc(rest, unicode.IsSpace)}, tail...))
		}
		rest := strings.TrimLeftFunc(s, unicode.IsSpace)
		var head []string
		for k := int64(0); k < maxsplit; k++ {
			i := strings.IndexFunc(rest, unicode.IsSpace)
			if i < 0 {
				break
			}
			head = append(head, rest[:i])
			rest = strings.TrimLeftFunc(rest[i:], unicode.IsSpace)
		}
		return add(append(head, rest))
	}
	sp := toStr(sep)
	if maxsplit < 0 {
		return add(strings.Split(s, sp))
	}
	if !fromRight {
		return add(strings.SplitN(s, sp, int(maxsplit)+1))
	}
	var tail []string
	rest := s
	for k := int64(0); k < maxsplit; k++ {
		i := strings.LastIndex(rest, sp)
		if i < 0 {
			break
		}
		tail = append([]string{rest[i+len(sp):]}, tail...)
		rest = rest[:i]
	}
	return add(append([]string{rest}, tail...))
}

func prefixes(v any) []string {
	if l, ok := v.(*List); ok {
		var out []string
		for _, x := range l.Items {
			out = append(out, toStr(x))
		}
		return out
	}
	return []string{toStr(v)}
}

func strMethod(s, name string) Func {
	switch name {
	case "split", "rsplit":
		return func(args []any, kw *Dict) (any, error) {
			n, _ := asInt(arg(args, kw, 1, "maxsplit", int64(-1)))
			return pySplit(s, arg(args, kw, 0, "sep", nil), n, name == "rsplit"), nil
		}
	case "strip", "lstrip", "rstrip":
		return func(args []any, kw *Dict) (any, error) {
			return pyStrip(s, arg(args, kw, 0, "chars", nil), name != "rstrip", name != "lstrip"), nil
		}
	case "startswith", "endswith":
		return func(args []any, kw *Dict) (any, error) {
			for _, p := range prefixes(arg(args, kw, 0, "prefix", "")) {
				if (name == "startswith" && strings.HasPrefix(s, p)) || (name == "endswith" && strings.HasSuffix(s, p)) {
					return true, nil
				}
			}
			return false, nil
		}
	case "upper":
		return func([]any, *Dict) (any, error) { return strings.ToUpper(s), nil }
	case "lower":
		return func([]any, *Dict) (any, error) { return strings.ToLower(s), nil }
	case "title":
		return func([]any, *Dict) (any, error) { return pyTitle(s), nil }
	case "capitalize":
		return func([]any, *Dict) (any, error) { return pyCapitalize(s), nil }
	case "replace":
		return func(args []any, kw *Dict) (any, error) {
			n, _ := asInt(arg(args, kw, 2, "count", int64(-1)))
			return strings.Replace(s, toStr(arg(args, kw, 0, "old", "")), toStr(arg(args, kw, 1, "new", "")), int(n)), nil
		}
	case "find", "rfind", "index", "rindex":
		return func(args []any, kw *Dict) (any, error) {
			sub := toStr(arg(args, kw, 0, "sub", ""))
			i := strings.Index(s, sub)
			if strings.HasPrefix(name, "r") {
				i = strings.LastIndex(s, sub)
			}
			if i < 0 {
				if strings.Contains(name, "index") {
					return nil, fmt.Errorf("substring not found")
				}
				return int64(-1), nil
			}
			return int64(len([]rune(s[:i]))), nil
		}
	case "count":
		return func(args []any, kw *Dict) (any, error) {
			return int64(strings.Count(s, toStr(arg(args, kw, 0, "sub", "")))), nil
		}
	case "join":
		return func(args []any, kw *Dict) (any, error) {
			items, err := iterate(arg(args, kw, 0, "iterable", &List{}))
			if err != nil {
				return nil, err
			}
			parts := make([]string, len(items))
			for i, it := range items {
				parts[i] = toStr(it)
			}
			return strings.Join(parts, s), nil
		}
	case "splitlines":
		return func([]any, *Dict) (any, error) {
			l := &List{}
			for _, p := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
				l.Items = append(l.Items, p)
			}
			if len(l.Items) > 0 && l.Items[len(l.Items)-1] == "" {
				l.Items = l.Items[:len(l.Items)-1]
			}
			return l, nil
		}
	case "isdigit", "isalpha", "isalnum", "isspace", "islower", "isupper":
		return func([]any, *Dict) (any, error) {
			if name == "islower" || name == "isupper" {
				ok, _ := runTest(strings.TrimPrefix(name, "is"), s, nil)
				return ok, nil
			}
			if s == "" {
				return false, nil
			}
			for _, r := range s {
				ok := map[string]bool{
					"isdigit": unicode.IsDigit(r), "isalpha": unicode.IsLetter(r),
					"isalnum": unicode.IsLetter(r) || unicode.IsDigit(r), "isspace": unicode.IsSpace(r),
				}[name]
				if !ok {
					return false, nil
				}
			}
			return true, nil
		}
	case "format":
		return func(args []any, kw *Dict) (any, error) {
			var b strings.Builder
			n := 0
			for i := 0; i < len(s); i++ {
				if s[i] == '{' && i+1 < len(s) && s[i+1] == '{' {
					b.WriteByte('{')
					i++
					continue
				}
				if s[i] == '}' && i+1 < len(s) && s[i+1] == '}' {
					b.WriteByte('}')
					i++
					continue
				}
				if s[i] == '{' {
					j := strings.IndexByte(s[i:], '}')
					if j < 0 {
						return nil, fmt.Errorf("bad format string")
					}
					field := s[i+1 : i+j]
					var v any
					if field == "" {
						v = arg(args, nil, n, "", Undefined{})
						n++
					} else if k, err := strconv.Atoi(field); err == nil {
						v = arg(args, nil, k, "", Undefined{})
					} else {
						v = arg(nil, kw, 0, field, Undefined{})
					}
					b.WriteString(toStr(v))
					i += j
					continue
				}
				b.WriteByte(s[i])
			}
			return b.String(), nil
		}
	}
	return nil
}

func dictMethod(d *Dict, name string) Func {
	switch name {
	case "get":
		return func(args []any, kw *Dict) (any, error) {
			if v, ok := d.Get(toStr(arg(args, kw, 0, "key", ""))); ok {
				return v, nil
			}
			return arg(args, kw, 1, "default", nil), nil
		}
	case "items":
		return func([]any, *Dict) (any, error) { return dictItems(d), nil }
	case "keys":
		return func([]any, *Dict) (any, error) {
			l := &List{}
			for _, k := range d.keys {
				l.Items = append(l.Items, k)
			}
			return l, nil
		}
	case "values":
		return func([]any, *Dict) (any, error) {
			l := &List{}
			for _, k := range d.keys {
				l.Items = append(l.Items, d.m[k])
			}
			return l, nil
		}
	}
	return nil
}

func listMethod(l *List, name string) Func {
	switch name {
	case "index":
		return func(args []any, kw *Dict) (any, error) {
			x := arg(args, kw, 0, "value", nil)
			for i, it := range l.Items {
				if equal(it, x) {
					return int64(i), nil
				}
			}
			return nil, fmt.Errorf("value is not in list")
		}
	case "count":
		return func(args []any, kw *Dict) (any, error) {
			x := arg(args, kw, 0, "value", nil)
			n := int64(0)
			for _, it := range l.Items {
				if equal(it, x) {
					n++
				}
			}
			return n, nil
		}
	case "append", "extend", "pop", "insert", "remove", "clear", "sort", "reverse":
		return func([]any, *Dict) (any, error) {
			return nil, fmt.Errorf("access to attribute '%s' of 'list' object is unsafe", name)
		}
	}
	return nil
}
