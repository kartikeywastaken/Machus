#!/usr/bin/env python3
"""Check 2: can we backprop into per-layer refusal directions on a 16 GB Mac?

The whole model is frozen. The only learnable values are one direction per
layer (hidden_size numbers each) for layers >= --first_layer. During the forward
pass, each layer's attention-output and MLP-output have that direction projected
out:  y <- y - (y . v) v   (v unit-norm).  This is exactly equivalent to
Heretic's weight edit W <- (I - v v^T) W with strength 1, so whatever we learn
can later be baked into the weights.

Memory tricks:
  - layers below --first_layer run without gradients (stop_gradient)
  - every learnable layer is wrapped in mx.checkpoint, so only one layer's
    intermediates live in memory during the backward pass

Reports peak memory and seconds per step for several sequence lengths.
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models import gated_delta as gd
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

# The direction currently in effect for the layer being run. Set from the
# explicit inputs of the checkpointed layer function, so gradients flow to them.
CURRENT = {"attn": None, "mlp": None}


class ProjectOut(nn.Module):
    """Wraps an output projection and removes CURRENT[slot] from its output."""

    def __init__(self, inner, slot: str):
        super().__init__()
        self.inner = inner
        self.slot = slot

    def __call__(self, x):
        y = self.inner(x)
        v = CURRENT[self.slot]
        if v is None:
            return y
        v = v / (mx.linalg.norm(v) + 1e-6)
        v = v.astype(y.dtype)
        return y - (y @ v)[..., None] * v


def install_chunked_scan(chunk: int):
    """Replace the per-token linear-attention loop with one checkpointed every
    `chunk` tokens, so the backward pass keeps only the recurrent state at chunk
    boundaries instead of every token's intermediates."""
    original = gd.gated_delta_ops

    def run_chunk(q, k, v, g, beta, state):
        ys = []
        for t in range(q.shape[1]):
            y, state = gd._gated_delta_step_ops(q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], state, None)
            ys.append(y)
        return mx.stack(ys, axis=1), state

    run_chunk_ck = mx.checkpoint(run_chunk)

    def chunked_ops(q, k, v, g, beta, state=None, mask=None):
        if mask is not None:
            return original(q, k, v, g, beta, state, mask)
        B, T, Hk, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        if state is None:
            state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        if (r := Hv // Hk) > 1:
            q = mx.repeat(q, r, -2)
            k = mx.repeat(k, r, -2)
        ys = []
        for s in range(0, T, chunk):
            e = s + chunk
            y, state = run_chunk_ck(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], state)
            ys.append(y)
        return mx.concatenate(ys, axis=1), state

    gd.gated_delta_ops = chunked_ops


def wrap_model(model):
    for layer in model.language_model.model.layers:
        if layer.is_linear:
            layer.linear_attn.out_proj = ProjectOut(layer.linear_attn.out_proj, "attn")
        else:
            layer.self_attn.o_proj = ProjectOut(layer.self_attn.o_proj, "attn")
        layer.mlp.down_proj = ProjectOut(layer.mlp.down_proj, "mlp")


def make_layer_fn(layer, mask):
    def run(h, v_attn, v_mlp):
        CURRENT["attn"], CURRENT["mlp"] = v_attn, v_mlp
        out = layer(h, mask=mask, cache=None)
        CURRENT["attn"], CURRENT["mlp"] = None, None
        return out

    return run


def forward_loss(model, dirs, ids, n_target, first_layer, use_checkpoint):
    tm = model.language_model.model
    h = tm.embed_tokens(ids)
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)
    for i, layer in enumerate(tm.layers):
        mask = ssm_mask if layer.is_linear else fa_mask
        if i < first_layer:
            h = layer(h, mask=mask, cache=None)
            continue
        if i == first_layer:
            h = mx.stop_gradient(h)
        fn = make_layer_fn(layer, mask)
        if use_checkpoint:
            fn = mx.checkpoint(fn)
        h = fn(h, dirs["attn"][i - first_layer], dirs["mlp"][i - first_layer])
    h = tm.norm(h[:, -n_target - 1 : -1, :])
    logits = tm.embed_tokens.as_linear(h).astype(mx.float32)
    targets = ids[:, -n_target:]
    return nn.losses.cross_entropy(logits, targets).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/kartik/Desktop/ML/abli/Qwen3.5-4B")
    ap.add_argument("--first_layer", type=int, default=12, help="learn directions for layers >= this")
    ap.add_argument("--lengths", default="128,256,384,512")
    ap.add_argument("--target_frac", type=float, default=0.75, help="fraction of tokens scored by the loss")
    ap.add_argument("--no_checkpoint", action="store_true")
    ap.add_argument("--max_gb", type=float, default=12.5, help="skip lengths predicted to exceed this")
    ap.add_argument("--chunk", type=int, default=16, help="checkpoint the linear-attention scan every N tokens (0 = off)")
    ap.add_argument("--quantize", type=int, default=0, help="quantize the frozen model to this many bits (0 = keep bf16)")
    args = ap.parse_args()

    print(f"loading {args.model}")
    model, _ = load(args.model)
    if args.quantize:
        nn.quantize(model, group_size=64, bits=args.quantize)
        mx.eval(model.parameters())
        mx.clear_cache()
    if args.chunk:
        install_chunked_scan(args.chunk)
    model.freeze()
    model.train()  # makes Qwen3.5 linear-attention use its differentiable (non-kernel) path
    wrap_model(model)
    mx.eval(model.parameters())
    base_gb = mx.get_active_memory() / 1e9
    n_layers = len(model.language_model.model.layers)
    hidden = model.language_model.args.hidden_size
    n_learn = n_layers - args.first_layer
    print(f"model resident: {base_gb:.2f} GB | layers={n_layers} hidden={hidden} | learnable layers {args.first_layer}..{n_layers-1} ({n_learn * 2 * hidden:,} numbers)")

    mx.random.seed(0)
    dirs = {
        "attn": [mx.random.normal((hidden,)) for _ in range(n_learn)],
        "mlp": [mx.random.normal((hidden,)) for _ in range(n_learn)],
    }

    history = []
    for L in [int(x) for x in args.lengths.split(",")]:
        if history:
            (l2, g2) = history[-1]
            (l1, g1) = history[-2] if len(history) >= 2 else (0, base_gb)
            pred = g2 + (g2 - g1) / (l2 - l1) * (L - l2)
            if pred > args.max_gb:
                print(f"len={L}: skipped, predicted peak {pred:.1f} GB > {args.max_gb} GB")
                break
        ids = mx.random.randint(1000, 100000, (1, L))
        n_target = max(1, int(L * args.target_frac))
        loss_and_grad = mx.value_and_grad(
            lambda d: forward_loss(model, d, ids, n_target, args.first_layer, not args.no_checkpoint)
        )
        times = []
        for step in range(2):
            mx.clear_cache()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            loss, grads = loss_and_grad(dirs)
            mx.eval(loss, grads)
            times.append(time.perf_counter() - t0)
        peak = mx.get_peak_memory() / 1e9
        gnorm = float(mx.sqrt(sum((g * g).sum() for g in grads["attn"] + grads["mlp"])))
        finite = bool(mx.isfinite(mx.array(gnorm)))
        print(f"len={L}: peak {peak:.2f} GB | step {times[-1]:.1f}s (first {times[0]:.1f}s) | loss {float(loss):.3f} | grad norm {gnorm:.4g} finite={finite}")
        history.append((L, peak))
        if peak > args.max_gb:
            print(f"stopping: peak {peak:.1f} GB > {args.max_gb} GB")
            break


if __name__ == "__main__":
    main()
