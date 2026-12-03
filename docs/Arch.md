# Machus — Architecture

## What is Machus?

A Go framework for abliterating language models — surgically removing refusal behavior
from model weights. It ships two things: a reusable library and a CLI tool.

The novel contribution is a new abliteration method that works in **thinking mode**,
which existing methods (like Heretic) miss entirely.

---

## The Two Audiences

| Audience | What they care about |
|---|---|
| **Researchers** | Does the new thinking-mode method work? Can they reproduce it? |
| **Engineers** | Give me a command, point it at a model, get an abliterated model out |

---

## Layer Stack

```
┌─────────────────────────────────────────────────┐
│  Layer 5 — CLI                                  │
│  User-facing commands: abliterate, eval, pull   │
├─────────────────────────────────────────────────┤
│  Layer 4 — Abliteration Engine  (THE RESEARCH)  │
│                                                 │
│  classic/   → Heretic method (non-thinking)     │
│  thinking/  → New method (thinking-mode aware)  │
│                                                 │
│  The thinking/ method:                          │
│  1. Freeze all model weights                    │
│  2. Isolate the refusal direction R (~80k nums) │
│  3. Generate synthetic data via self-play:      │
│       - refusing thoughts  (negative)           │
│       - helpful thoughts   (positive)           │
│  4. Train only R via gradient descent           │
│       loss = more helpful + less refusing       │
│            + KL penalty (don't break model)     │
│  5. Bake R back: W = W - R (same as Heretic)   │
├─────────────────────────────────────────────────┤
│  Layer 3 — Model Tools                          │
│  hub/         → download models from HuggingFace│
│  loader/      → parse safetensors / GGUF files  │
│  tokenizer/   → tokenize text for forward passes│
│  export/      → write modified weights back     │
├─────────────────────────────────────────────────┤
│  Layer 2 — Math Layer                           │
│  gonum/mat    → linear algebra (SVD, PCA,       │
│                 matrix ops for weight surgery)  │
├─────────────────────────────────────────────────┤
│  Layer 1 — MLX Bridge                           │
│  CGo → mlx-c → MLX Metal backend               │
│  Runs the model on Apple Silicon GPU            │
│  No Python. Go calls C calls MLX.               │
└─────────────────────────────────────────────────┘
```

---

## Directory Structure

```
Machus/
├── cmd/
│   └── machus/        ← CLI entrypoint
├── internal/
│   ├── mlx/           ← CGo bindings to mlx-c (Layer 1)
│   ├── math/          ← gonum wrappers (Layer 2)
│   ├── hub/           ← HuggingFace downloader (Layer 3)
│   ├── loader/        ← safetensors / GGUF parser (Layer 3)
│   ├── tokenizer/     ← tokenizer (Layer 3)
│   └── export/        ← model export (Layer 3)
├── abliterate/
│   ├── classic/       ← Heretic-style method (Layer 4)
│   └── thinking/      ← New thinking-mode method (Layer 4)
├── eval/              ← test model hasn't got dumber (Layer 4)
├── docs/              ← architecture, research notes
└── experiments/       ← scratch space for testing ideas
```

---

## Build Order

We build bottom to top so each layer is solid before the next depends on it.

1. **Layer 1** — mlx-c CGo bridge: load arrays, run ops on Metal
2. **Layer 3** — load a safetensors model file into memory
3. **Layer 4a** — classic Heretic abliteration (simpler, validates the pipeline)
4. **Layer 4b** — thinking-mode abliteration (the research)
5. **Layer 2** — math utilities as needed during Layer 4
6. **Layer 5** — CLI once the core works

---

## Platform

- **Primary target:** macOS on Apple Silicon (M1/M2/M3/M4)
- **Design:** cross-platform ready (inference bridge is the only platform-specific part)
- **Future bridges:** llama.cpp (Linux/Windows), Ollama (all platforms)

---

## What Makes This Different

| | Heretic | Machus |
|---|---|---|
| Language | Python | Go |
| Thinking mode | No | Yes |
| Method | Static activation diff | Learned, trained direction |
| Reusable library | No | Yes |
| Platform | Any | Mac-first |
