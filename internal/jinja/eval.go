package jinja

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

// Template is a parsed template.
type Template struct{ body []node }

// Parse compiles template source.
func Parse(src string) (*Template, error) {
	segs, err := split(src)
	if err != nil {
		return nil, err
	}
	p := &parser{segs: segs}
	body, _, err := p.parseBody()
	if err != nil {
		return nil, err
	}
	return &Template{body: body}, nil
}

// Options control rendering.
type Options struct {
	// Now is what strftime_now() formats (zero = the current time).
	Now time.Time
}

// TemplateError is raised by raise_exception() in a template.
type TemplateError struct{ Msg string }

func (e *TemplateError) Error() string { return e.Msg }

// Render runs the template with the given variables.
func (t *Template) Render(vars map[string]any, opts Options) (out string, err error) {
	r := &renderer{now: opts.Now}
	if r.now.IsZero() {
		r.now = time.Now()
	}
	globals := &scope{vars: r.globals()}
	r.root = &scope{vars: map[string]any{}, parent: globals}
	for k, v := range vars {
		r.root.vars[k] = fromGo(v)
	}
	var b strings.Builder
	if err := r.exec(t.body, r.root, &b); err != nil {
		if errors.Is(err, errBreak) || errors.Is(err, errContinue) {
			return "", fmt.Errorf("break/continue outside a loop")
		}
		return "", err
	}
	return b.String(), nil
}

type scope struct {
	vars   map[string]any
	parent *scope
}

func (s *scope) lookup(name string) (any, bool) {
	for c := s; c != nil; c = c.parent {
		if v, ok := c.vars[name]; ok {
			return v, true
		}
	}
	return nil, false
}

type renderer struct {
	root *scope
	now  time.Time
}

var (
	errBreak    = errors.New("break")
	errContinue = errors.New("continue")
)

func (r *renderer) exec(nodes []node, sc *scope, out *strings.Builder) error {
	for _, n := range nodes {
		if err := r.execOne(n, sc, out); err != nil {
			return err
		}
	}
	return nil
}

func (r *renderer) execOne(n node, sc *scope, out *strings.Builder) error {
	switch x := n.(type) {
	case *textNode:
		out.WriteString(x.s)
	case *outputNode:
		v, err := r.eval(x.e, sc)
		if err != nil {
			return err
		}
		out.WriteString(toStr(v))
	case *ifNode:
		for i, c := range x.conds {
			v, err := r.eval(c, sc)
			if err != nil {
				return err
			}
			if truthy(v) {
				return r.exec(x.bodies[i], sc, out)
			}
		}
		return r.exec(x.els, sc, out)
	case *forNode:
		return r.execFor(x, sc, out)
	case *setNode:
		v, err := r.eval(x.value, sc)
		if err != nil {
			return err
		}
		if len(x.targets) == 0 { // {% do %}
			return nil
		}
		if len(x.targets) == 1 {
			return r.assign(x.targets[0], v, sc)
		}
		items, err := iterate(v)
		if err != nil {
			return err
		}
		if len(items) != len(x.targets) {
			return fmt.Errorf("cannot unpack %d values into %d targets", len(items), len(x.targets))
		}
		for i, t := range x.targets {
			if err := r.assign(t, items[i], sc); err != nil {
				return err
			}
		}
	case *setBlockNode:
		var b strings.Builder
		if err := r.exec(x.body, sc, &b); err != nil {
			return err
		}
		v, err := r.applyFilters(b.String(), x.filters, sc)
		if err != nil {
			return err
		}
		return r.assign(x.target, v, sc)
	case *macroNode:
		sc.vars[x.name] = &Macro{node: x, r: r}
	case *filterBlockNode:
		var b strings.Builder
		if err := r.exec(x.body, sc, &b); err != nil {
			return err
		}
		v, err := r.applyFilters(b.String(), x.filters, sc)
		if err != nil {
			return err
		}
		out.WriteString(toStr(v))
	case *breakNode:
		return errBreak
	case *continueNode:
		return errContinue
	default:
		return fmt.Errorf("unknown node %T", n)
	}
	return nil
}

func (r *renderer) applyFilters(v any, filters []*filterExpr, sc *scope) (any, error) {
	for _, f := range filters {
		var err error
		if v, err = r.callFilter(f, v, sc); err != nil {
			return nil, err
		}
	}
	return v, nil
}

func (r *renderer) assign(t setTarget, v any, sc *scope) error {
	if t.attr == "" {
		sc.vars[t.name] = v
		return nil
	}
	obj, _ := sc.lookup(t.name)
	ns, ok := obj.(*Namespace)
	if !ok {
		return fmt.Errorf("cannot assign attribute on non-namespace object")
	}
	if strings.HasPrefix(t.attr, "_") {
		return fmt.Errorf("namespace attributes cannot start with an underscore")
	}
	ns.attrs.Set(t.attr, v)
	return nil
}

func (r *renderer) execFor(x *forNode, sc *scope, out *strings.Builder) error {
	it, err := r.eval(x.iter, sc)
	if err != nil {
		return err
	}
	all, err := iterate(it)
	if err != nil {
		return err
	}
	bind := func(s *scope, item any) error {
		if len(x.targets) == 1 {
			s.vars[x.targets[0]] = item
			return nil
		}
		parts, err := iterate(item)
		if err != nil {
			return err
		}
		if len(parts) != len(x.targets) {
			return fmt.Errorf("cannot unpack %d values into %d loop variables", len(parts), len(x.targets))
		}
		for i, name := range x.targets {
			s.vars[name] = parts[i]
		}
		return nil
	}
	items := all
	if x.filter != nil {
		items = nil
		for _, item := range all {
			s := &scope{vars: map[string]any{}, parent: sc}
			if err := bind(s, item); err != nil {
				return err
			}
			v, err := r.eval(x.filter, s)
			if err != nil {
				return err
			}
			if truthy(v) {
				items = append(items, item)
			}
		}
	}
	if len(items) == 0 {
		return r.exec(x.els, sc, out)
	}
	n := len(items)
	for i, item := range items {
		s := &scope{vars: map[string]any{}, parent: sc}
		if err := bind(s, item); err != nil {
			return err
		}
		loop := NewDict(
			"index", int64(i+1), "index0", int64(i),
			"revindex", int64(n-i), "revindex0", int64(n-i-1),
			"first", i == 0, "last", i == n-1, "length", int64(n),
			"depth", int64(1), "depth0", int64(0),
		)
		if i > 0 {
			loop.Set("previtem", items[i-1])
		}
		if i < n-1 {
			loop.Set("nextitem", items[i+1])
		}
		idx := i
		loop.Set("cycle", Func(func(args []any, _ *Dict) (any, error) {
			if len(args) == 0 {
				return nil, fmt.Errorf("no items for cycling given")
			}
			return args[idx%len(args)], nil
		}))
		s.vars["loop"] = loop
		err := r.exec(x.body, s, out)
		if errors.Is(err, errBreak) {
			break
		}
		if err != nil && !errors.Is(err, errContinue) {
			return err
		}
	}
	return nil
}

// ---- expressions ----

func (r *renderer) eval(e expr, sc *scope) (any, error) {
	switch x := e.(type) {
	case *constExpr:
		return x.v, nil
	case *nameExpr:
		if v, ok := sc.lookup(x.name); ok {
			return v, nil
		}
		return Undefined{Name: x.name}, nil
	case *listExpr:
		l := &List{Tuple: x.tuple}
		for _, it := range x.items {
			v, err := r.eval(it, sc)
			if err != nil {
				return nil, err
			}
			l.Items = append(l.Items, v)
		}
		return l, nil
	case *dictExpr:
		d := NewDict()
		for i := range x.keys {
			k, err := r.eval(x.keys[i], sc)
			if err != nil {
				return nil, err
			}
			v, err := r.eval(x.vals[i], sc)
			if err != nil {
				return nil, err
			}
			d.Set(toStr(k), v)
		}
		return d, nil
	case *attrExpr:
		v, err := r.eval(x.x, sc)
		if err != nil {
			return nil, err
		}
		return getattr(v, x.name)
	case *itemExpr:
		v, err := r.eval(x.x, sc)
		if err != nil {
			return nil, err
		}
		idx, err := r.eval(x.idx, sc)
		if err != nil {
			return nil, err
		}
		return getitem(v, idx)
	case *sliceExpr:
		return r.evalSlice(x, sc)
	case *callExpr:
		fn, err := r.eval(x.fn, sc)
		if err != nil {
			return nil, err
		}
		args, kw, err := r.evalArgs(x.args, x.kwKeys, x.kwVals, sc)
		if err != nil {
			return nil, err
		}
		return r.call(fn, args, kw)
	case *filterExpr:
		v, err := r.eval(x.x, sc)
		if err != nil {
			return nil, err
		}
		return r.callFilter(x, v, sc)
	case *testExpr:
		v, err := r.eval(x.x, sc)
		if err != nil {
			return nil, err
		}
		args, _, err := r.evalArgs(x.args, nil, nil, sc)
		if err != nil {
			return nil, err
		}
		ok, err := runTest(x.name, v, args)
		if err != nil {
			return nil, err
		}
		return ok != x.negate, nil
	case *unaryExpr:
		v, err := r.eval(x.x, sc)
		if err != nil {
			return nil, err
		}
		switch x.op {
		case "not":
			return !truthy(v), nil
		case "-":
			switch n := v.(type) {
			case int64:
				return -n, nil
			case float64:
				return -n, nil
			case bool:
				if n {
					return int64(-1), nil
				}
				return int64(0), nil
			}
			return nil, fmt.Errorf("bad operand type for unary -: '%s'", typeName(v))
		default:
			return v, nil
		}
	case *binExpr:
		return r.evalBin(x, sc)
	case *concatExpr:
		var b strings.Builder
		for _, p := range x.parts {
			v, err := r.eval(p, sc)
			if err != nil {
				return nil, err
			}
			b.WriteString(toStr(v))
		}
		return b.String(), nil
	case *compareExpr:
		l, err := r.eval(x.first, sc)
		if err != nil {
			return nil, err
		}
		for i, op := range x.ops {
			rv, err := r.eval(x.rest[i], sc)
			if err != nil {
				return nil, err
			}
			ok, err := compare(op, l, rv)
			if err != nil {
				return nil, err
			}
			if !ok {
				return false, nil
			}
			l = rv
		}
		return true, nil
	case *condExpr:
		c, err := r.eval(x.cond, sc)
		if err != nil {
			return nil, err
		}
		if truthy(c) {
			return r.eval(x.a, sc)
		}
		if x.b == nil {
			return Undefined{}, nil
		}
		return r.eval(x.b, sc)
	}
	return nil, fmt.Errorf("unknown expression %T", e)
}

func (r *renderer) evalArgs(args []expr, kwKeys []string, kwVals []expr, sc *scope) ([]any, *Dict, error) {
	var out []any
	for _, a := range args {
		v, err := r.eval(a, sc)
		if err != nil {
			return nil, nil, err
		}
		out = append(out, v)
	}
	kw := NewDict()
	for i, k := range kwKeys {
		v, err := r.eval(kwVals[i], sc)
		if err != nil {
			return nil, nil, err
		}
		kw.Set(k, v)
	}
	return out, kw, nil
}

func (r *renderer) callFilter(f *filterExpr, v any, sc *scope) (any, error) {
	args, kw, err := r.evalArgs(f.args, f.kwKeys, f.kwVals, sc)
	if err != nil {
		return nil, err
	}
	return r.runFilter(f.name, v, args, kw)
}

func (r *renderer) call(fn any, args []any, kw *Dict) (any, error) {
	switch f := fn.(type) {
	case Func:
		return f(args, kw)
	case *Macro:
		return r.callMacro(f, args, kw)
	case Undefined:
		return nil, fmt.Errorf("'%s' is undefined", f.Name)
	}
	return nil, fmt.Errorf("'%s' object is not callable", typeName(fn))
}

func (r *renderer) callMacro(m *Macro, args []any, kw *Dict) (any, error) {
	n := m.node
	if len(args) > len(n.params) {
		return nil, fmt.Errorf("macro '%s' takes not more than %d argument(s)", n.name, len(n.params))
	}
	s := &scope{vars: map[string]any{}, parent: m.r.root}
	for i, p := range n.params {
		switch {
		case i < len(args):
			s.vars[p] = args[i]
		default:
			if v, ok := kw.Get(p); ok {
				s.vars[p] = v
			} else if n.defaults[i] != nil {
				v, err := r.eval(n.defaults[i], s)
				if err != nil {
					return nil, err
				}
				s.vars[p] = v
			} else {
				s.vars[p] = Undefined{Name: p}
			}
		}
	}
	var b strings.Builder
	if err := r.exec(n.body, s, &b); err != nil {
		return nil, err
	}
	return b.String(), nil
}

func compare(op string, l, r any) (bool, error) {
	switch op {
	case "==":
		return equal(l, r), nil
	case "!=":
		return !equal(l, r), nil
	case "<":
		return less(l, r)
	case ">":
		return less(r, l)
	case "<=":
		lt, err := less(l, r)
		return lt || equal(l, r), err
	case ">=":
		gt, err := less(r, l)
		return gt || equal(l, r), err
	case "in":
		return contains(r, l)
	case "notin":
		ok, err := contains(r, l)
		return !ok, err
	}
	return false, fmt.Errorf("unknown comparison %s", op)
}

func contains(container, item any) (bool, error) {
	switch c := container.(type) {
	case string:
		s, ok := item.(string)
		if !ok {
			return false, fmt.Errorf("'in <string>' requires string as left operand, not %s", typeName(item))
		}
		return strings.Contains(c, s), nil
	case *Dict:
		s, ok := item.(string)
		if !ok {
			return false, nil
		}
		_, has := c.Get(s)
		return has, nil
	case *Namespace:
		s, _ := item.(string)
		_, has := c.attrs.Get(s)
		return has, nil
	case Undefined:
		return false, nil
	}
	items, err := iterate(container)
	if err != nil {
		return false, fmt.Errorf("argument of type '%s' is not iterable", typeName(container))
	}
	for _, x := range items {
		if equal(x, item) {
			return true, nil
		}
	}
	return false, nil
}

func (r *renderer) evalBin(x *binExpr, sc *scope) (any, error) {
	l, err := r.eval(x.l, sc)
	if err != nil {
		return nil, err
	}
	switch x.op {
	case "and":
		if !truthy(l) {
			return l, nil
		}
		return r.eval(x.r, sc)
	case "or":
		if truthy(l) {
			return l, nil
		}
		return r.eval(x.r, sc)
	}
	rv, err := r.eval(x.r, sc)
	if err != nil {
		return nil, err
	}
	return arith(x.op, l, rv)
}

func asInt(v any) (int64, bool) {
	switch x := v.(type) {
	case int64:
		return x, true
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

func arith(op string, l, r any) (any, error) {
	if isUndef(l) || isUndef(r) {
		u := l
		if !isUndef(l) {
			u = r
		}
		return nil, fmt.Errorf("'%s' is undefined", u.(Undefined).Name)
	}
	li, lInt := asInt(l)
	ri, rInt := asInt(r)
	lf, lNum := numeric(l)
	rf, rNum := numeric(r)
	switch op {
	case "+":
		switch {
		case lInt && rInt:
			return li + ri, nil
		case lNum && rNum:
			return lf + rf, nil
		}
		if ls, ok := l.(string); ok {
			if rs, ok := r.(string); ok {
				return ls + rs, nil
			}
		}
		if ll, ok := l.(*List); ok {
			if rl, ok := r.(*List); ok && ll.Tuple == rl.Tuple {
				return &List{Items: append(append([]any(nil), ll.Items...), rl.Items...), Tuple: ll.Tuple}, nil
			}
		}
	case "-":
		switch {
		case lInt && rInt:
			return li - ri, nil
		case lNum && rNum:
			return lf - rf, nil
		}
	case "*":
		switch {
		case lInt && rInt:
			return li * ri, nil
		case lNum && rNum:
			return lf * rf, nil
		}
		if s, ok := l.(string); ok && rInt {
			return strings.Repeat(s, int(max(ri, 0))), nil
		}
		if ll, ok := l.(*List); ok && rInt {
			out := &List{Tuple: ll.Tuple}
			for k := int64(0); k < ri; k++ {
				out.Items = append(out.Items, ll.Items...)
			}
			return out, nil
		}
	case "/":
		if lNum && rNum {
			if rf == 0 {
				return nil, fmt.Errorf("division by zero")
			}
			return lf / rf, nil
		}
	case "//":
		if lNum && rNum {
			if rf == 0 {
				return nil, fmt.Errorf("integer division or modulo by zero")
			}
			if lInt && rInt {
				q := li / ri
				if (li%ri != 0) && ((li < 0) != (ri < 0)) {
					q--
				}
				return q, nil
			}
			return math.Floor(lf / rf), nil
		}
	case "%":
		if lNum && rNum {
			if rf == 0 {
				return nil, fmt.Errorf("integer division or modulo by zero")
			}
			if lInt && rInt {
				m := li % ri
				if m != 0 && ((m < 0) != (ri < 0)) {
					m += ri
				}
				return m, nil
			}
			m := math.Mod(lf, rf)
			if m != 0 && ((m < 0) != (rf < 0)) {
				m += rf
			}
			return m, nil
		}
	case "**":
		if lInt && rInt && ri >= 0 {
			out := int64(1)
			for k := int64(0); k < ri; k++ {
				out *= li
			}
			return out, nil
		}
		if lNum && rNum {
			return math.Pow(lf, rf), nil
		}
	}
	return nil, fmt.Errorf("unsupported operand type(s) for %s: '%s' and '%s'", op, typeName(l), typeName(r))
}

func (r *renderer) evalSlice(x *sliceExpr, sc *scope) (any, error) {
	v, err := r.eval(x.x, sc)
	if err != nil {
		return nil, err
	}
	bound := func(e expr) (*int64, error) {
		if e == nil {
			return nil, nil
		}
		b, err := r.eval(e, sc)
		if err != nil {
			return nil, err
		}
		if b == nil {
			return nil, nil
		}
		n, ok := asInt(b)
		if !ok {
			return nil, fmt.Errorf("slice indices must be integers")
		}
		return &n, nil
	}
	start, err := bound(x.start)
	if err != nil {
		return nil, err
	}
	stop, err := bound(x.stop)
	if err != nil {
		return nil, err
	}
	step, err := bound(x.step)
	if err != nil {
		return nil, err
	}
	var items []any
	isStr := false
	switch s := v.(type) {
	case string:
		isStr = true
		for _, r := range s {
			items = append(items, string(r))
		}
	case *List:
		items = s.Items
	case Undefined:
		return nil, fmt.Errorf("'%s' is undefined", s.Name)
	default:
		return nil, fmt.Errorf("'%s' object is not subscriptable", typeName(v))
	}
	idx := pySlice(len(items), start, stop, step)
	if idx == nil && step != nil && *step == 0 {
		return nil, fmt.Errorf("slice step cannot be zero")
	}
	if isStr {
		var b strings.Builder
		for _, i := range idx {
			b.WriteString(items[i].(string))
		}
		return b.String(), nil
	}
	out := &List{Tuple: v.(*List).Tuple}
	for _, i := range idx {
		out.Items = append(out.Items, items[i])
	}
	return out, nil
}

// pySlice returns the indices selected by Python's [start:stop:step].
func pySlice(n int, start, stop, step *int64) []int {
	st := int64(1)
	if step != nil {
		st = *step
	}
	if st == 0 {
		return nil
	}
	N := int64(n)
	norm := func(p *int64, def int64, lo, hi int64) int64 {
		if p == nil {
			return def
		}
		v := *p
		if v < 0 {
			v += N
		}
		return max(lo, min(v, hi))
	}
	var out []int
	if st > 0 {
		a, b := norm(start, 0, 0, N), norm(stop, N, 0, N)
		for i := a; i < b; i += st {
			out = append(out, int(i))
		}
	} else {
		a, b := norm(start, N-1, -1, N-1), norm(stop, -1, -1, N-1)
		for i := a; i > b; i += st {
			out = append(out, int(i))
		}
	}
	return out
}

// getattr is Jinja's attribute lookup (obj.name).
func getattr(v any, name string) (any, error) {
	switch x := v.(type) {
	case Undefined:
		return nil, fmt.Errorf("'%s' is undefined", undefName(x))
	case *Dict:
		if m := dictMethod(x, name); m != nil {
			return m, nil
		}
		if val, ok := x.Get(name); ok {
			return val, nil
		}
	case *Namespace:
		if val, ok := x.attrs.Get(name); ok {
			return val, nil
		}
	case string:
		if m := strMethod(x, name); m != nil {
			return m, nil
		}
	case *List:
		if m := listMethod(x, name); m != nil {
			return m, nil
		}
	}
	return Undefined{Name: name}, nil
}

func undefName(u Undefined) string {
	if u.Name == "" {
		return "value"
	}
	return u.Name
}

// getitem is Jinja's subscript lookup (obj[key]).
func getitem(v any, key any) (any, error) {
	switch x := v.(type) {
	case Undefined:
		return nil, fmt.Errorf("'%s' is undefined", undefName(x))
	case *Dict:
		if s, ok := key.(string); ok {
			if val, ok := x.Get(s); ok {
				return val, nil
			}
			if m := dictMethod(x, s); m != nil {
				return m, nil
			}
		}
	case *Namespace:
		if s, ok := key.(string); ok {
			if val, ok := x.attrs.Get(s); ok {
				return val, nil
			}
		}
	case *List:
		if i, ok := asInt(key); ok {
			n := int64(len(x.Items))
			if i < 0 {
				i += n
			}
			if i >= 0 && i < n {
				return x.Items[i], nil
			}
		}
	case string:
		if i, ok := asInt(key); ok {
			rs := []rune(x)
			n := int64(len(rs))
			if i < 0 {
				i += n
			}
			if i >= 0 && i < n {
				return string(rs[i]), nil
			}
		} else if s, ok := key.(string); ok {
			if m := strMethod(x, s); m != nil {
				return m, nil
			}
		}
	}
	return Undefined{Name: toStr(key)}, nil
}
