package jinja

import (
	"fmt"
	"strings"
)

// ---- AST ----

type node interface{}

type (
	textNode   struct{ s string }
	outputNode struct{ e expr }
	ifNode     struct {
		conds  []expr
		bodies [][]node
		els    []node
	}
	forNode struct {
		targets []string
		iter    expr
		filter  expr
		body    []node
		els     []node
	}
	setNode struct {
		targets []setTarget
		value   expr
	}
	setBlockNode struct {
		target  setTarget
		filters []*filterExpr // applied to the rendered body; x is nil
		body    []node
	}
	macroNode struct {
		name     string
		params   []string
		defaults []expr // nil where there is no default
		body     []node
	}
	filterBlockNode struct {
		filters []*filterExpr
		body    []node
	}
	breakNode    struct{}
	continueNode struct{}
)

// setTarget is a variable name, or ns.attr for namespace attributes.
type setTarget struct{ name, attr string }

type expr interface{}

type (
	constExpr struct{ v any }
	nameExpr  struct{ name string }
	listExpr  struct {
		items []expr
		tuple bool
	}
	dictExpr struct{ keys, vals []expr }
	attrExpr struct {
		x    expr
		name string
	}
	itemExpr  struct{ x, idx expr }
	sliceExpr struct{ x, start, stop, step expr }
	callExpr  struct {
		fn     expr
		args   []expr
		kwKeys []string
		kwVals []expr
	}
	filterExpr struct {
		x      expr
		name   string
		args   []expr
		kwKeys []string
		kwVals []expr
	}
	testExpr struct {
		x      expr
		name   string
		args   []expr
		negate bool
	}
	unaryExpr struct {
		op string
		x  expr
	}
	binExpr struct {
		op   string
		l, r expr
	}
	concatExpr  struct{ parts []expr }
	compareExpr struct {
		first expr
		ops   []string
		rest  []expr
	}
	condExpr struct{ cond, a, b expr }
)

// ---- statement parser ----

type parser struct {
	segs []segment
	pos  int
}

// stmt returns the keyword and tokens of the current block segment.
func (p *parser) peekKeyword() string {
	if p.pos >= len(p.segs) || p.segs[p.pos].kind != segBlock {
		return ""
	}
	f := strings.Fields(p.segs[p.pos].src)
	if len(f) == 0 {
		return ""
	}
	kw := f[0]
	if i := strings.IndexAny(kw, "(=.|"); i > 0 {
		kw = kw[:i]
	}
	return kw
}

// parseBody parses nodes until one of the end keywords, which it returns
// (without consuming it).
func (p *parser) parseBody(ends ...string) ([]node, string, error) {
	var out []node
	for p.pos < len(p.segs) {
		s := p.segs[p.pos]
		switch s.kind {
		case segText:
			out = append(out, &textNode{s.src})
			p.pos++
		case segVar:
			e, err := parseExprSrc(s.src)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %v", s.line, err)
			}
			out = append(out, &outputNode{e})
			p.pos++
		case segBlock:
			kw := p.peekKeyword()
			for _, e := range ends {
				if kw == e {
					return out, kw, nil
				}
			}
			n, err := p.parseStatement()
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %v", s.line, err)
			}
			if n != nil {
				out = append(out, n)
			}
		}
	}
	if len(ends) > 0 {
		return nil, "", fmt.Errorf("missing {%% %s %%}", ends[len(ends)-1])
	}
	return out, "", nil
}

func (p *parser) parseStatement() (node, error) {
	s := p.segs[p.pos]
	toks, err := tokenize(s.src)
	if err != nil {
		return nil, err
	}
	t := &tokens{toks: toks}
	kw := t.next()
	if kw.kind != tkName {
		return nil, fmt.Errorf("expected a statement, got %q", kw.val)
	}
	p.pos++
	switch kw.val {
	case "if":
		return p.parseIf(t)
	case "for":
		return p.parseFor(t)
	case "set":
		return p.parseSet(t)
	case "macro":
		return p.parseMacro(t)
	case "break":
		return &breakNode{}, t.end()
	case "continue":
		return &continueNode{}, t.end()
	case "generation":
		body, _, err := p.parseBody("endgeneration")
		if err != nil {
			return nil, err
		}
		p.pos++
		return &filterBlockNode{body: body}, nil
	case "filter":
		var filters []*filterExpr
		for {
			f, err := t.parseFilterCall(nil)
			if err != nil {
				return nil, err
			}
			filters = append(filters, f)
			if !t.skipOp("|") {
				break
			}
		}
		if err := t.end(); err != nil {
			return nil, err
		}
		body, _, err := p.parseBody("endfilter")
		if err != nil {
			return nil, err
		}
		p.pos++
		return &filterBlockNode{filters: filters, body: body}, nil
	case "do":
		e, err := t.parseExpr(true)
		if err != nil {
			return nil, err
		}
		return &setNode{value: e}, t.end()
	}
	return nil, fmt.Errorf("unsupported statement %q", kw.val)
}

func (p *parser) parseIf(t *tokens) (node, error) {
	n := &ifNode{}
	cond, err := t.parseExpr(true)
	if err != nil {
		return nil, err
	}
	if err := t.end(); err != nil {
		return nil, err
	}
	for {
		body, kw, err := p.parseBody("elif", "else", "endif")
		if err != nil {
			return nil, err
		}
		n.conds = append(n.conds, cond)
		n.bodies = append(n.bodies, body)
		toks, _ := tokenize(p.segs[p.pos].src)
		t := &tokens{toks: toks}
		t.next()
		p.pos++
		switch kw {
		case "elif":
			if cond, err = t.parseExpr(true); err != nil {
				return nil, err
			}
			if err := t.end(); err != nil {
				return nil, err
			}
		case "else":
			els, _, err := p.parseBody("endif")
			if err != nil {
				return nil, err
			}
			p.pos++
			n.els = els
			return n, nil
		case "endif":
			return n, nil
		}
	}
}

func (p *parser) parseFor(t *tokens) (node, error) {
	n := &forNode{}
	for {
		name := t.next()
		if name.kind != tkName {
			return nil, fmt.Errorf("bad for target")
		}
		n.targets = append(n.targets, name.val)
		if !t.skipOp(",") {
			break
		}
	}
	if !t.skipName("in") {
		return nil, fmt.Errorf("expected 'in' in for")
	}
	iter, err := t.parseTupleExpr(false)
	if err != nil {
		return nil, err
	}
	n.iter = iter
	if t.skipName("if") {
		if n.filter, err = t.parseExpr(true); err != nil {
			return nil, err
		}
	}
	if t.peek().kind == tkName && t.peek().val == "recursive" {
		return nil, fmt.Errorf("recursive loops are not supported")
	}
	if err := t.end(); err != nil {
		return nil, err
	}
	body, kw, err := p.parseBody("else", "endfor")
	if err != nil {
		return nil, err
	}
	p.pos++
	n.body = body
	if kw == "else" {
		els, _, err := p.parseBody("endfor")
		if err != nil {
			return nil, err
		}
		p.pos++
		n.els = els
	}
	return n, nil
}

func (p *parser) parseSet(t *tokens) (node, error) {
	var targets []setTarget
	for {
		name := t.next()
		if name.kind != tkName {
			return nil, fmt.Errorf("bad set target")
		}
		tg := setTarget{name: name.val}
		if t.skipOp(".") {
			attr := t.next()
			if attr.kind != tkName {
				return nil, fmt.Errorf("bad set target")
			}
			tg.attr = attr.val
		}
		targets = append(targets, tg)
		if !t.skipOp(",") {
			break
		}
	}
	if t.skipOp("=") {
		v, err := t.parseTupleExpr(true)
		if err != nil {
			return nil, err
		}
		return &setNode{targets: targets, value: v}, t.end()
	}
	// Block set: {% set x %}...{% endset %}, optionally {% set x | filter %}.
	if len(targets) != 1 {
		return nil, fmt.Errorf("block set takes one target")
	}
	n := &setBlockNode{target: targets[0]}
	for t.skipOp("|") {
		f, err := t.parseFilterCall(nil)
		if err != nil {
			return nil, err
		}
		n.filters = append(n.filters, f)
	}
	if err := t.end(); err != nil {
		return nil, err
	}
	body, _, err := p.parseBody("endset")
	if err != nil {
		return nil, err
	}
	p.pos++
	n.body = body
	return n, nil
}

func (p *parser) parseMacro(t *tokens) (node, error) {
	name := t.next()
	if name.kind != tkName || !t.skipOp("(") {
		return nil, fmt.Errorf("bad macro definition")
	}
	n := &macroNode{name: name.val}
	for !t.skipOp(")") {
		pn := t.next()
		if pn.kind != tkName {
			return nil, fmt.Errorf("bad macro parameter")
		}
		n.params = append(n.params, pn.val)
		var def expr
		if t.skipOp("=") {
			var err error
			if def, err = t.parseExpr(true); err != nil {
				return nil, err
			}
		}
		n.defaults = append(n.defaults, def)
		if !t.skipOp(",") {
			if !t.skipOp(")") {
				return nil, fmt.Errorf("bad macro parameters")
			}
			break
		}
	}
	if err := t.end(); err != nil {
		return nil, err
	}
	body, _, err := p.parseBody("endmacro")
	if err != nil {
		return nil, err
	}
	p.pos++
	n.body = body
	return n, nil
}

// ---- expression parser (Jinja2 precedence) ----

type tokens struct {
	toks []token
	i    int
}

func (t *tokens) peek() token { return t.toks[t.i] }
func (t *tokens) peekAt(k int) token {
	if t.i+k < len(t.toks) {
		return t.toks[t.i+k]
	}
	return token{kind: tkEOF}
}
func (t *tokens) next() token {
	tk := t.toks[t.i]
	if tk.kind != tkEOF {
		t.i++
	}
	return tk
}
func (t *tokens) isOp(op string) bool { return t.peek().kind == tkOp && t.peek().val == op }
func (t *tokens) isName(n string) bool {
	return t.peek().kind == tkName && t.peek().val == n
}
func (t *tokens) skipOp(op string) bool {
	if t.isOp(op) {
		t.i++
		return true
	}
	return false
}
func (t *tokens) skipName(n string) bool {
	if t.isName(n) {
		t.i++
		return true
	}
	return false
}
func (t *tokens) expectOp(op string) error {
	if !t.skipOp(op) {
		return fmt.Errorf("expected %q, got %q", op, t.peek().val)
	}
	return nil
}
func (t *tokens) end() error {
	if t.peek().kind != tkEOF {
		return fmt.Errorf("unexpected %q", t.peek().val)
	}
	return nil
}

func parseExprSrc(src string) (expr, error) {
	toks, err := tokenize(src)
	if err != nil {
		return nil, err
	}
	t := &tokens{toks: toks}
	e, err := t.parseTupleExpr(true)
	if err != nil {
		return nil, err
	}
	return e, t.end()
}

// parseTupleExpr parses "a" or "a, b, ..." (an implicit tuple).
func (t *tokens) parseTupleExpr(withCond bool) (expr, error) {
	first, err := t.parseExpr(withCond)
	if err != nil {
		return nil, err
	}
	if !t.isOp(",") {
		return first, nil
	}
	items := []expr{first}
	for t.skipOp(",") {
		if t.peek().kind == tkEOF || t.isName("if") {
			break
		}
		e, err := t.parseExpr(withCond)
		if err != nil {
			return nil, err
		}
		items = append(items, e)
	}
	return &listExpr{items: items, tuple: true}, nil
}

func (t *tokens) parseExpr(withCond bool) (expr, error) {
	if withCond {
		return t.parseCond()
	}
	return t.parseOr()
}

func (t *tokens) parseCond() (expr, error) {
	a, err := t.parseOr()
	if err != nil {
		return nil, err
	}
	for t.skipName("if") {
		cond, err := t.parseOr()
		if err != nil {
			return nil, err
		}
		var b expr
		if t.skipName("else") {
			if b, err = t.parseCond(); err != nil {
				return nil, err
			}
		}
		a = &condExpr{cond: cond, a: a, b: b}
	}
	return a, nil
}

func (t *tokens) parseOr() (expr, error) {
	l, err := t.parseAnd()
	if err != nil {
		return nil, err
	}
	for t.skipName("or") {
		r, err := t.parseAnd()
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: "or", l: l, r: r}
	}
	return l, nil
}

func (t *tokens) parseAnd() (expr, error) {
	l, err := t.parseNot()
	if err != nil {
		return nil, err
	}
	for t.skipName("and") {
		r, err := t.parseNot()
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: "and", l: l, r: r}
	}
	return l, nil
}

func (t *tokens) parseNot() (expr, error) {
	if t.skipName("not") {
		x, err := t.parseNot()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "not", x: x}, nil
	}
	return t.parseCompare()
}

func (t *tokens) parseCompare() (expr, error) {
	first, err := t.parseMath1()
	if err != nil {
		return nil, err
	}
	c := &compareExpr{first: first}
	for {
		var op string
		switch {
		case t.peek().kind == tkOp && (t.isOp("==") || t.isOp("!=") || t.isOp("<") || t.isOp(">") || t.isOp("<=") || t.isOp(">=")):
			op = t.next().val
		case t.isName("in"):
			t.next()
			op = "in"
		case t.isName("not") && t.peekAt(1).kind == tkName && t.peekAt(1).val == "in":
			t.next()
			t.next()
			op = "notin"
		default:
			if len(c.ops) == 0 {
				return first, nil
			}
			return c, nil
		}
		r, err := t.parseMath1()
		if err != nil {
			return nil, err
		}
		c.ops = append(c.ops, op)
		c.rest = append(c.rest, r)
	}
}

func (t *tokens) parseMath1() (expr, error) {
	l, err := t.parseConcat()
	if err != nil {
		return nil, err
	}
	for t.isOp("+") || t.isOp("-") {
		op := t.next().val
		r, err := t.parseConcat()
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: op, l: l, r: r}
	}
	return l, nil
}

func (t *tokens) parseConcat() (expr, error) {
	first, err := t.parseMath2()
	if err != nil {
		return nil, err
	}
	if !t.isOp("~") {
		return first, nil
	}
	parts := []expr{first}
	for t.skipOp("~") {
		e, err := t.parseMath2()
		if err != nil {
			return nil, err
		}
		parts = append(parts, e)
	}
	return &concatExpr{parts: parts}, nil
}

func (t *tokens) parseMath2() (expr, error) {
	l, err := t.parsePow()
	if err != nil {
		return nil, err
	}
	for t.isOp("*") || t.isOp("/") || t.isOp("//") || t.isOp("%") {
		op := t.next().val
		r, err := t.parsePow()
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: op, l: l, r: r}
	}
	return l, nil
}

func (t *tokens) parsePow() (expr, error) {
	l, err := t.parseUnary(true)
	if err != nil {
		return nil, err
	}
	for t.skipOp("**") {
		r, err := t.parseUnary(true)
		if err != nil {
			return nil, err
		}
		l = &binExpr{op: "**", l: l, r: r}
	}
	return l, nil
}

func (t *tokens) parseUnary(withFilter bool) (expr, error) {
	var x expr
	var err error
	switch {
	case t.skipOp("-"):
		if x, err = t.parseUnary(false); err != nil {
			return nil, err
		}
		x = &unaryExpr{op: "-", x: x}
	case t.skipOp("+"):
		if x, err = t.parseUnary(false); err != nil {
			return nil, err
		}
		x = &unaryExpr{op: "+", x: x}
	default:
		if x, err = t.parsePrimary(); err != nil {
			return nil, err
		}
	}
	if x, err = t.parsePostfix(x); err != nil {
		return nil, err
	}
	if withFilter {
		return t.parseFilterTail(x)
	}
	return x, nil
}

func (t *tokens) parsePrimary() (expr, error) {
	tk := t.next()
	switch tk.kind {
	case tkName:
		switch tk.val {
		case "true", "True":
			return &constExpr{true}, nil
		case "false", "False":
			return &constExpr{false}, nil
		case "none", "None":
			return &constExpr{nil}, nil
		}
		return &nameExpr{tk.val}, nil
	case tkString:
		s := tk.val
		for t.peek().kind == tkString {
			s += t.next().val
		}
		return &constExpr{s}, nil
	case tkInt:
		return &constExpr{tk.n}, nil
	case tkFloat:
		return &constExpr{tk.num}, nil
	case tkOp:
		switch tk.val {
		case "(":
			if t.skipOp(")") {
				return &listExpr{tuple: true}, nil
			}
			e, err := t.parseExpr(true)
			if err != nil {
				return nil, err
			}
			if t.isOp(",") {
				items := []expr{e}
				for t.skipOp(",") {
					if t.isOp(")") {
						break
					}
					x, err := t.parseExpr(true)
					if err != nil {
						return nil, err
					}
					items = append(items, x)
				}
				e = &listExpr{items: items, tuple: true}
			}
			return e, t.expectOp(")")
		case "[":
			l := &listExpr{}
			for !t.skipOp("]") {
				e, err := t.parseExpr(true)
				if err != nil {
					return nil, err
				}
				l.items = append(l.items, e)
				if !t.skipOp(",") {
					if err := t.expectOp("]"); err != nil {
						return nil, err
					}
					break
				}
			}
			return l, nil
		case "{":
			d := &dictExpr{}
			for !t.skipOp("}") {
				k, err := t.parseExpr(true)
				if err != nil {
					return nil, err
				}
				if err := t.expectOp(":"); err != nil {
					return nil, err
				}
				v, err := t.parseExpr(true)
				if err != nil {
					return nil, err
				}
				d.keys, d.vals = append(d.keys, k), append(d.vals, v)
				if !t.skipOp(",") {
					if err := t.expectOp("}"); err != nil {
						return nil, err
					}
					break
				}
			}
			return d, nil
		}
	}
	return nil, fmt.Errorf("unexpected %q", tk.val)
}

func (t *tokens) parsePostfix(x expr) (expr, error) {
	for {
		switch {
		case t.skipOp("."):
			tk := t.next()
			switch tk.kind {
			case tkName:
				x = &attrExpr{x: x, name: tk.val}
			case tkInt:
				x = &itemExpr{x: x, idx: &constExpr{tk.n}}
			default:
				return nil, fmt.Errorf("bad attribute")
			}
		case t.skipOp("["):
			var parts [3]expr
			isSlice := false
			for k := 0; k < 3; k++ {
				if !t.isOp(":") && !t.isOp("]") {
					e, err := t.parseExpr(true)
					if err != nil {
						return nil, err
					}
					parts[k] = e
				}
				if !t.skipOp(":") {
					break
				}
				isSlice = true
			}
			if err := t.expectOp("]"); err != nil {
				return nil, err
			}
			if isSlice {
				x = &sliceExpr{x: x, start: parts[0], stop: parts[1], step: parts[2]}
			} else {
				x = &itemExpr{x: x, idx: parts[0]}
			}
		case t.isOp("("):
			c, err := t.parseCall(x)
			if err != nil {
				return nil, err
			}
			x = c
		default:
			return x, nil
		}
	}
}

func (t *tokens) parseArgs() (args []expr, kwKeys []string, kwVals []expr, err error) {
	if err := t.expectOp("("); err != nil {
		return nil, nil, nil, err
	}
	for !t.skipOp(")") {
		if t.peek().kind == tkName && t.peekAt(1).kind == tkOp && t.peekAt(1).val == "=" {
			k := t.next().val
			t.next()
			v, err := t.parseExpr(true)
			if err != nil {
				return nil, nil, nil, err
			}
			kwKeys, kwVals = append(kwKeys, k), append(kwVals, v)
		} else {
			v, err := t.parseExpr(true)
			if err != nil {
				return nil, nil, nil, err
			}
			args = append(args, v)
		}
		if !t.skipOp(",") {
			if err := t.expectOp(")"); err != nil {
				return nil, nil, nil, err
			}
			break
		}
	}
	return args, kwKeys, kwVals, nil
}

func (t *tokens) parseCall(fn expr) (expr, error) {
	args, kk, kv, err := t.parseArgs()
	if err != nil {
		return nil, err
	}
	return &callExpr{fn: fn, args: args, kwKeys: kk, kwVals: kv}, nil
}

func (t *tokens) parseFilterCall(x expr) (*filterExpr, error) {
	name := t.next()
	if name.kind != tkName {
		return nil, fmt.Errorf("expected a filter name")
	}
	f := &filterExpr{x: x, name: name.val}
	for t.isOp(".") && t.peekAt(1).kind == tkName {
		t.next()
		f.name += "." + t.next().val
	}
	if t.isOp("(") {
		args, kk, kv, err := t.parseArgs()
		if err != nil {
			return nil, err
		}
		f.args, f.kwKeys, f.kwVals = args, kk, kv
	}
	return f, nil
}

var testArgStop = map[string]bool{"and": true, "or": true, "else": true, "if": true, "not": true, "in": true, "is": true}

func (t *tokens) parseFilterTail(x expr) (expr, error) {
	for {
		switch {
		case t.skipOp("|"):
			f, err := t.parseFilterCall(x)
			if err != nil {
				return nil, err
			}
			x = f
		case t.skipName("is"):
			te := &testExpr{x: x}
			if t.skipName("not") {
				te.negate = true
			}
			name := t.next()
			if name.kind != tkName {
				return nil, fmt.Errorf("expected a test name")
			}
			te.name = name.val
			for t.isOp(".") && t.peekAt(1).kind == tkName {
				t.next()
				te.name += "." + t.next().val
			}
			switch pk := t.peek(); {
			case t.isOp("("):
				args, _, _, err := t.parseArgs()
				if err != nil {
					return nil, err
				}
				te.args = args
			case pk.kind == tkString || pk.kind == tkInt || pk.kind == tkFloat ||
				(pk.kind == tkName && !testArgStop[pk.val]) || t.isOp("[") || t.isOp("{"):
				arg, err := t.parsePrimary()
				if err != nil {
					return nil, err
				}
				if arg, err = t.parsePostfix(arg); err != nil {
					return nil, err
				}
				te.args = []expr{arg}
			}
			x = te
		case t.isOp("("):
			c, err := t.parseCall(x)
			if err != nil {
				return nil, err
			}
			x = c
		default:
			return x, nil
		}
	}
}
