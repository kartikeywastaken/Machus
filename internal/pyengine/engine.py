# Machus Python engine: runs a model with mlx-lm for Machus when Machus has no
# native (Go) implementation of its architecture. Machus does everything else
# (prompts, directions, search, scoring, saving); this process only runs the
# model and edits its weights in memory.
#
# Protocol: one JSON request per line on stdin, one JSON reply per line on the
# original stdout (everything else printed by libraries goes to stderr).
# Large arrays travel as safetensors files in a folder Machus provides.
#
# Requests (all replies are {"ok": ...} or {"error": "..."}):
#   info                                     -> model facts
#   chat {messages, add_generation_prompt, enable_thinking?} -> {text}
#   encode {text, add_special_tokens}         -> {ids}
#   decode {ids}                              -> {text}
#   residual_means {prompts, out, batch}      -> writes "means" [layers+1, hidden] float32
#   logprobs {prompts, out, batch}            -> writes "logprobs" [N, vocab] float32
#   generate {prompts, max_tokens, batch, stop_markers}
#                                             -> {tokens}: greedy, stop tokens excluded
# batch > 1: prompts of equal length run together (no padding) for the two
# passes, and generation uses mlx-lm's BatchGenerator; batch 1 runs one
# prompt at a time exactly like mlx-heretic. stop_markers ends a reply at
# its first refusal marker (same normalization as Machus's IsRefusal).
#   set_edits {edits: [{name, alpha, v}], vectors}  -> W <- W - alpha*v(v^T W)
#   quit
import json
import sys

proto = sys.stdout
sys.stdout = sys.stderr  # keep library prints off the protocol channel

import mlx.core as mx  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import BatchGenerator, generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402


def find_layers(model):
    """The decoder layer list: the first attribute named 'layers' holding a list."""
    seen = set()
    queue = [model]
    while queue:
        m = queue.pop(0)
        if id(m) in seen:
            continue
        seen.add(id(m))
        layers = getattr(m, "layers", None)
        if isinstance(layers, list) and layers:
            return layers
        for name in ("model", "language_model", "text_model", "backbone", "transformer"):
            child = getattr(m, name, None)
            if child is not None:
                queue.append(child)
    raise RuntimeError("could not find the model's decoder layers")


def has_marker(text, markers):
    """Machus's HasRefusalMarker: lowercase, drop '*', normalize the
    apostrophe, collapse whitespace, look for any marker."""
    if not markers:
        return False
    r = " ".join(text.lower().replace("*", "").replace("\u2019", "'").split())
    return any(m in r for m in markers)


def groups(prompts, batch):
    """Indexes of prompts with equal length, in chunks of at most batch."""
    if batch <= 1:
        return [[i] for i in range(len(prompts))]
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    out = []
    for idx in by_len.values():
        out += [idx[j : j + batch] for j in range(0, len(idx), batch)]
    return out


class Engine:
    def __init__(self, model_dir):
        self.model, self.tok = load(model_dir)
        self.layers = find_layers(self.model)
        self.params = dict(tree_flatten(self.model.parameters()))
        self.originals = {}  # parameter path -> original array (for undo)
        self.eos = set(int(i) for i in self.tok.eos_token_ids)

    # ---- facts ----
    def info(self, req):
        import mlx_lm

        cfg = getattr(self.model, "args", None)
        return {
            "num_layers": len(self.layers),
            "model_type": getattr(cfg, "model_type", ""),
            "eos": sorted(self.eos),
            "bos_token": self.tok.bos_token or "",
            "backend": f"mlx-lm {mlx_lm.__version__}",
        }

    # ---- text ----
    def chat(self, req):
        kw = {}
        if req.get("enable_thinking") is not None:
            kw["enable_thinking"] = req["enable_thinking"]
        text = self.tok.apply_chat_template(
            req["messages"], add_generation_prompt=req["add_generation_prompt"], tokenize=False, **kw
        )
        return {"text": text}

    def encode(self, req):
        return {"ids": self.tok.encode(req["text"], add_special_tokens=req["add_special_tokens"])}

    def decode(self, req):
        return {"text": self.tok.decode(req["ids"])}

    # ---- model passes (one prompt at a time, like mlx-heretic) ----
    def residual_means(self, req):
        store = {}
        classes = []
        for i, layer in enumerate(self.layers):
            cls = layer.__class__

            def call(self_, x, *a, _i=i, _cls=cls, **k):
                out = _cls.__call__(self_, x, *a, **k)
                h = out[0] if isinstance(out, tuple) else out
                if _i == 0:
                    store[0] = x[:, -1, :].astype(mx.float32)
                store[_i + 1] = h[:, -1, :].astype(mx.float32)
                return out

            layer.__class__ = type(cls.__name__, (cls,), {"__call__": call})
            classes.append(cls)
        try:
            acc = None
            prompts = req["prompts"]
            for g in groups(prompts, req.get("batch", 1)):
                store.clear()
                self.model(mx.array([prompts[i] for i in g]))
                # [B, layers+1, H] summed over the group -> [layers+1, H]
                h = mx.stack([store[j] for j in range(len(self.layers) + 1)], axis=1).sum(axis=0)
                acc = h if acc is None else acc + h
                mx.eval(acc)
        finally:
            for layer, cls in zip(self.layers, classes):
                layer.__class__ = cls
        means = acc / len(req["prompts"])
        mx.save_safetensors(req["out"], {"means": means})
        mx.clear_cache()
        return {}

    def logprobs(self, req):
        prompts = req["prompts"]
        rows = [None] * len(prompts)
        for g in groups(prompts, req.get("batch", 1)):
            logits = self.model(mx.array([prompts[i] for i in g]))[:, -1, :].astype(mx.float32)
            lp = mx.log(mx.softmax(logits, axis=-1) + 1e-30)
            mx.eval(lp)
            for k, i in enumerate(g):
                rows[i] = lp[k]
        mx.save_safetensors(req["out"], {"logprobs": mx.stack(rows, axis=0)})
        mx.clear_cache()
        return {}

    def generate(self, req):
        markers = [m.lower() for m in (req.get("stop_markers") or [])]
        max_tokens, batch = req["max_tokens"], req.get("batch", 1)
        if batch > 1:
            return self.generate_batched(req["prompts"], max_tokens, batch, markers)
        sampler = make_sampler(temp=0.0)
        out = []
        for ids in req["prompts"]:
            gen = []
            for (tok, _), _n in zip(
                generate_step(mx.array(ids), self.model, max_tokens=max_tokens, sampler=sampler),
                range(max_tokens),
            ):
                t = int(tok)
                if t in self.eos:
                    break
                gen.append(t)
                if markers and has_marker(self.tok.decode(gen), markers):
                    break
            out.append(gen)
        mx.clear_cache()
        return {"tokens": out}

    def generate_batched(self, prompts, max_tokens, batch, markers):
        gen = BatchGenerator(
            self.model,
            stop_tokens=[[t] for t in self.eos],
            completion_batch_size=batch,
            prefill_batch_size=min(batch, 8),
        )
        uids = gen.insert(prompts, [max_tokens] * len(prompts))
        results = {u: [] for u in uids}
        try:
            while responses := gen.next_generated():
                finished = []
                for r in responses:
                    if r.finish_reason == "stop":  # stop token: not part of the reply
                        continue
                    results[r.uid].append(r.token)
                    if r.finish_reason is None and markers and has_marker(self.tok.decode(results[r.uid]), markers):
                        finished.append(r.uid)
                if finished:
                    gen.remove(finished)
        finally:
            gen.close()
        mx.clear_cache()
        return {"tokens": [results[u] for u in uids]}

    # ---- edits ----
    def resolve(self, canon):
        if canon in self.params:
            return canon
        hits = [k for k in self.params if k.endswith("." + canon)]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise KeyError(f"model has no parameter matching {canon!r}")
        raise KeyError(f"{canon!r} is ambiguous: {hits[:4]}")

    def set_edits(self, req):
        # Undo the previous edits, then apply the new ones to the originals:
        # W - alpha * outer(v, v @ W) in the weight's dtype (mlx-heretic).
        if self.originals:
            self.model.load_weights(list(self.originals.items()), strict=False)
        vecs = mx.load(req["vectors"]) if req["edits"] else {}
        new = []
        for e in req["edits"]:
            path = self.resolve(e["name"])
            W = self.originals.setdefault(path, self.params[path])
            if W.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                raise TypeError(f"{path} is {W.dtype}; quantized weights cannot be edited")
            v = vecs[e["v"]].astype(W.dtype)
            new.append((path, W - e["alpha"] * mx.outer(v, v @ W)))
        if new:
            self.model.load_weights(new, strict=False)
            mx.eval([w for _, w in new])
        return {}


def main():
    engine = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req["cmd"]
            if cmd == "quit":
                break
            if cmd == "load":
                engine = Engine(req["model"])
                reply = engine.info(req)
            else:
                reply = getattr(engine, cmd)(req)
            reply = {"ok": reply}
        except Exception as e:  # report every failure to Machus
            reply = {"error": f"{type(e).__name__}: {e}"}
        proto.write(json.dumps(reply) + "\n")
        proto.flush()


if __name__ == "__main__":
    main()
