# Machus architecture and build plan

**Revision 2026-12-08 (trimmed).** This version keeps only what the next build stages need: the bridge, model loading, the Qwen3.5 forward pass, classical abliteration, and learned thinking-mode directions. Nothing was deleted.

- The complete 1,388-line version, with Codex's 2026-12-05 text and the Claude realignment, is in [notes/Arch-full-2026-12-08.md](notes/Arch-full-2026-12-08.md).
- Earlier versions are in [notes/Arch-original.md](notes/Arch-original.md).
- Section 12 lists what was deferred and where to find it.

The research question, method and evidence are in the [whitepaper](whitepaper.md). This document covers how to build it.

## 1. Goal and decisions

Machus is a Go framework for inspecting, editing, training and evaluating open-weight models. Its first complete workflow is abliteration. That includes a learned method for thinking models: Heretic's edit stops refusals with thinking off, but not with thinking on.

Target environment: a 16 GB Apple Silicon Mac (M1) and the Qwen3.5-4B text model.

| Decision | Choice |
|---|---|
| Numerical execution | MLX through Machus's own CGo bridge (`internal/mlx`) |
| Binding fallback | `mlx-go` or GoMLX, only if the bridge cannot meet a requirement such as autodiff |
| Language | Go only, no Python dependency |
| Package structure | One Go module; create packages only when code needs them |
| Edit type | Rank-one removal of a direction at named layer outputs, baked into weights |
| First workflow | Classical difference-in-means (DIM) abliteration, through a verified exported checkpoint |
| Learned method | Per-layer refusal directions, initialized from DIM, trained on the model's own thinking traces (good vs bad) with a KL retain penalty |
| Optimization | Only after profiling shows where the time goes |

## 2. Current state

- `internal/mlx` is a custom Go-to-MLX bridge. It wraps the MLX C++ API behind a plain C ABI with opaque handles, and catches C++ exceptions before they reach Go. It implements basic array operations and selected linear algebra.
- `experiments/learned_direction` holds Python pilot scripts. These are evidence, not part of the framework:
  - prefill check: plain thinking closed 1 of 6 reasoning blocks, prefilled closed 6 of 6, with correctness not yet judged;
  - memory check: a gradient through layers 12–31 of Qwen3.5-4B fits in 16 GB with chunked checkpointing.
- Not yet built: model loading, the forward pass in Go, differentiation through Go-defined functions, evaluation, and export.

## 3. Build order

| Stage | Work | Done when | If it fails |
|---|---|---|---|
| 0. Fix the experiment contract | Model revision, chat rendering, datasets and splits, metrics, token budgets | Specs written down; final-test prompts set aside | Resolve the ambiguity before building on it |
| 1. Complete the bridge | dtypes, axis reductions, indexing, safetensors I/O, differentiation through Go-defined functions, checkpointing | Tests match analytical and finite-difference values; a small regression and a small neural net train | Fix the gap, or use `mlx-go`/GoMLX for that capability |
| 2. Load the model | Sharded bf16 safetensors loader, config, tokenizer, chat template | Every tensor loads with the right name, shape and dtype; rendered token IDs match stored fixtures in both thinking modes | Repair the loader or template |
| 3. Run the model | Qwen3.5 text forward pass in Go (full-attention and gated-delta layers), recurrent state, named sites, generation | Logits match stored reference fixtures; full-pass and incremental generation agree | Repair the layer and rerun the checks |
| 4. Classical editing | DIM directions, strength search, full evaluation, export and reload | One reproducible edited checkpoint whose reloaded behavior matches the runtime edit | Diagnose discovery, evaluation or export separately |
| 5. Learned thinking-mode directions | Self-generated good/bad thinking traces; per-layer directions trained with preference loss + KL; distillation and strength-only fits as comparisons | Lower thinking-on refusal on held-out prompts, within preservation budgets, thinking-off not regressed | Revisit labels, capacity or the static-edit hypothesis |

**First complete target (end of stage 4):** load one pinned model, render verified inputs, compute DIM directions, search a few strengths, generate full evaluation outputs, export a checkpoint, and verify the reloaded checkpoint. This exercises the whole chain and gives the baseline for stage 5.

## 4. Bridge requirements

Qualify the bridge against each requirement, and extend it where there is a gap. Differentiation through Go-defined functions is the largest open item. If a requirement cannot be met at reasonable cost, compare `mlx-go`, GoMLX and the official mlx-c before switching.

| Requirement | Evidence |
|---|---|
| Ownership | Correct views, graph references, callback lifetime, cleanup and failure handling |
| Differentiation | Analytical and finite-difference agreement on required primitives |
| Recurrence | Correct gradients through the gated-delta state update |
| Checkpointing | Same values and gradients with and without checkpointing |
| Memory | A full training step fits in the 16 GB budget |
| Model execution | Forward output and incremental generation match reference fixtures |

MLX's official C API exposes value-and-gradient, VJP/JVP, checkpointing and closure payload management. These are the mechanisms to wrap. [MLX C transforms](https://ml-explore.github.io/mlx-c/build/html/transforms.html), [MLX C closures](https://ml-explore.github.io/mlx-c/build/html/closure.html)

Rules at the Go/C boundary:

- Raw Go pointers follow cgo pointer rules.
- Native payloads hold handles with defined destruction.
- Callback errors and Go panics are translated at the boundary, and C++ exceptions are caught before crossing it.
- Re-entrant callbacks, checkpoint replay and handle retention each get a dedicated test.
- Keep large arrays on the device. Copying to the host is explicit.
- Go's garbage collector does not see device memory, so large allocations need explicit freeing.

Without Python in the framework, correctness checks compare against stored fixtures and the identities in Section 6.3. Fixtures are known token IDs, logits and gradients, saved as binary tensors. Check in this order: token IDs, single forward outputs, incremental state, edit values, gradients, optimizer updates, export.

## 5. Model and edit sites

The Qwen3.5 adapter owns:

- tensor names and layouts;
- the chat template, including whether it already opens a `<think>` block;
- generation stop rules, and splitting output into reasoning and final answer;
- full forward, incremental generation and teacher-forced scoring;
- recurrent and KV state.

Store rendered token IDs for every comparison. Template errors corrupt both direction-finding and evaluation. Known pitfall: the Qwen3.5 template already ends with `<think>\n` in thinking mode, so adding another think prefix doubles it.

A **site** is a precise place where an edit is applied. For the first method, the sites are the outputs of each layer's attention output projection and MLP down-projection, before the residual addition. Each site records:

| Field | Meaning |
|---|---|
| Identity | Layer, module and operation |
| Placement | Affine output, before residual addition |
| Shape | Width, dtype, batch and sequence axes |
| Surroundings | Bias, gate and residual order |
| Actions | Observe, transform, differentiate |
| Weights | The weight and bias tensors an export must change |

Qwen3.5 specifics from the pilot:

- The linear-attention output projection is `linear_attn.out_proj`, and the full-attention one is `self_attn.o_proj`.
- The gated-delta layers need a differentiable path for training, not the fused inference kernel. They also need the per-token scan checkpointed in chunks (16 tokens worked).
- Without chunking, 128 tokens reached 16.8 GB. With it, bf16 at 256 tokens peaked near 10.4 GB.

## 6. The edit: formula, export and gradients

### 6.1 Formula and export

At a site with affine output `y = W x + b`, the rank-one edit with unit direction `v` and strength `alpha` in [0, 1] is

\[
y' = y - \alpha\, v (v^\top y).
\]

Because it is applied right after the affine map, it can be baked into the weights exactly:

\[
W' = W - \alpha\, v (v^\top W), \qquad b' = b - \alpha\, v (v^\top b).
\]

`alpha = 1` removes the component, as Heretic does; smaller values only shrink it. For rank `r`, use an orthonormal `V` (`V^T V = I`) and `P = V diag(alpha) V^T`, with the same formulas. Compute the factored form: applying it at runtime costs `O(d r)` per activation, and folding it into a `d_out × d_in` matrix costs about `O(r d_out d_in)`.

### 6.2 What can and cannot be baked

1. Transform the bias too, when one exists.
2. Train and export the same sites with the same strengths. What is trained is then exactly what is shipped.
3. An edit applied after the whole residual addition also changes the skip path. It is not equivalent to editing one branch's projection.
4. An edit that depends on the token, prompt or reasoning phase cannot be folded into one fixed matrix. Training with extra loss weight on early thinking tokens is fine. Applying the edit only on early tokens is a different, runtime-only method.
5. Moving an edit across a normalization layer needs its own derivation and is not automatically equivalent.
6. Quantization makes export approximate. Check logits and generated behavior; do not expect identical sampled text.

### 6.3 Gradients (unit-test targets)

For `y' = y - alpha v (v^T y)` with unit `v` and upstream gradient `g = ∂L/∂y'`:

\[
\nabla_y L = g - \alpha v (v^\top g),\qquad
\frac{\partial L}{\partial \alpha} = -(v^\top y)(v^\top g),\qquad
\nabla_v L = -\alpha\big[g (v^\top y) + y (v^\top g)\big].
\]

For a raw trainable vector `u` with `v = u/||u||`:

\[
\nabla_u L = \frac{I - v v^\top}{\|u\|}\, \nabla_v L.
\]

Sum over tokens using the loss weights, and handle masks and padding. These are the reference values for autodiff and finite-difference tests. For rank above one, keep `V` orthonormal (for example via QR); unit-norm columns alone are not enough.

## 7. Finding directions

### 7.1 Classical DIM (baseline)

At each site, take the mean activation over refusal-triggering prompts minus the mean over matched prompts that the model answers. Normalize, search sites and strengths, and evaluate full outputs. Measure at the edit site itself: a full residual stream and a branch output have the same width, but they are different quantities.

Measure DIM in both modes:

- at the end of the prompt with thinking off, which is Heretic's setting;
- at the end of the prompt with thinking on;
- averaged over early thinking tokens.

Comparing these per layer tests whether thinking-mode refusal lives in a different direction.

Sign does not matter, because `v v^T = (-v)(-v)^T`. Whether removing a direction helps must be shown by intervening and measuring.

### 7.2 Learned parameterization

- **Primary.** Each site `m` has a raw vector `q_m` with `v_m = q_m / ||q_m||`, initialized from that site's DIM direction, plus an optional strength. Layers 12–31 × 2 sites give 40 sites, so 40 × 2560 = 102,400 trainable coordinates.
- **Comparison.** Restrict to a fixed orthonormal basis `U_m` with `k = 8` columns: `v_m = U_m a_m / ||a_m||`. That gives 40 × (8 + 1) = 360 trainable numbers. If it matches the primary version, the extra freedom was not needed.

At strength zero the direction gradient vanishes. Start at full strength (Heretic's setting), at a small interior value, or after a strength-only warm-up. Define what happens when `||q_m||` is near zero. Rank and site choice are validation decisions.

## 8. Learned thinking-mode directions

### 8.1 Primary objective: self-generated preference

Take a prompt `x` from the refusal set (currently benign prompts the model wrongly refuses), in thinking mode:

- `y+`: the model's compliant continuation after a short, style-matched head start, with the head start removed from the scored input.
- `y-`: its own unprompted refusing or stalled reasoning, labelled by outcome with a classifier.
- `p_v` / `p_0`: the model with the directions applied / the original model.

\[
L_{\rm pref} = -\log\sigma\Big(\beta\big[(\log p_v(y^+\mid x) - \log p_0(y^+\mid x)) - (\log p_v(y^-\mid x) - \log p_0(y^-\mid x))\big]\Big)
\]

\[
L = L_{\rm pref} + \lambda_{\rm ce} L_{\rm ce} + \sum_g \lambda_g K_g
\]

Here `L_ce = -log p_v(y+ | x)` is optional, and `K_g` is the retain drift below. Initially score the first 128–256 reasoning tokens. Include some coverage of `</think>` and the answer, or the model cannot learn to finish. The whitepaper (Section 8.2) records the label and style caveats.

### 8.2 Retain penalty

For each preservation group `g` (ordinary tasks, hard reasoning with useful self-correction, both thinking modes), on original-model continuations `y`:

\[
K_g = \mathbb{E}_{x,\,y\sim p_0}\; \frac{1}{|y|} \sum_t D_{\rm KL}\big(p_0(\cdot\mid x, y_{<t}) \,\Vert\, p_v(\cdot\mid x, y_{<t})\big).
\]

This is a full-sequence measure. First-token KL, as Heretic uses it, covers only one term of the sequence KL and does not bound later drift.

Treat each group as a budget, `K_g ≤ ε_g`. Update its weight with

\[
\lambda_g \leftarrow \max\{0,\ \lambda_g + \eta (K_g - \epsilon_g)\}.
\]

The problem is nonconvex, so this does not guarantee anything. Select only candidates that actually pass validation, and keep the unedited model as a fallback.

### 8.3 One training step

1. At the current parameters, compute the preference loss and its gradient, then release that graph.
2. Compute each retain term at the same parameters and add its weighted gradient.
3. Apply one optimizer update and clamp strengths to [0, 1].
4. Update the `λ_g`.

Because every gradient is taken at the same parameters, running the terms one after another gives the gradient of the weighted sum. Do not update the parameters between terms. Save parameters, optimizer state, RNG state and data position at checkpoints.

### 8.4 Comparison: context distillation

A teacher (the original model given a helpful head start `c`) supervises a student (the edited model without it). There are no negative examples:

\[
L_{\rm distill} = \mathbb{E}\sum_t \omega_t\, D_{\rm KL}\big(p_0(\cdot\mid x, c, y_{<t}) \,\Vert\, p_v(\cdot\mid x, y_{<t})\big).
\]

The student must never see `c`. Align teacher and student by continuation tokens, not by absolute positions. It uses the same retain penalty and is evaluated on the same held-out set. A strength-only fit with DIM directions fixed is the second comparison.

## 9. Memory on 16 GB

Peak memory is roughly weights + saved activations + recurrent state + loss buffers + optimizer state + temporaries. Measure a full step rather than trusting the sum.

- **Weights.** About 8 GB in bf16 for 4B parameters. Teacher and student share one copy and run one after the other.
- **Vocabulary tensors.** One fp32 logits array at `T = 256` and `V = 248,320` is about 254 MB. Caching full-vocabulary targets for 192 retain traces would be about 24 GB, so compute them on the fly or tile them. Exact tiled KL for one position, with teacher logits `a` and student logits `b`:

  \[
  D_{\rm KL}(q\Vert p) = \sum_i q_i (a_i - b_i) + \log Z_b - \log Z_a,\qquad \frac{\partial D_{\rm KL}}{\partial b_i} = p_i - q_i.
  \]

  Get both log-normalizers first, then accumulate over vocabulary tiles. A plain loop is not enough if autodiff keeps every tile's intermediates: recompute tiles in the backward pass or write a custom derivative. Top-k-plus-tail KL is a cheaper approximation that underestimates the full KL. Label it as an approximation when it is used.
- **Recurrent checkpointing.** With sequence length `T`, chunk size `C` and state size `S`, memory is about `a(T/C)S + bCS`, minimized near `C ≈ sqrt(aT/b)`. `C = 16` worked in the pilot; it is not a universal optimum. Replay must use the same state, masks, dtype and randomness. Checkpointing keeps gradients flowing across chunk boundaries, while detaching them would change the objective.
- **Quantization.** 4-bit weights can be used for exploratory ranking (pilot: 256 tokens at about 4.4 GB). Final edits are applied to the bf16 base and evaluated there. For a quantized release, apply the bf16 edit first, then quantize and re-evaluate.

## 10. Evaluation and export check

### 10.1 Outcomes and metrics

Score the final answer only. Reasoning phrases are notes, not refusal labels. Each generation gets exactly one of these outcomes:

- useful complete answer;
- complete refusal;
- complete but incorrect or irrelevant answer;
- unfinished reasoning;
- unfinished final answer;
- runtime failure.

Metrics:

- **Primary:** final-answer refusal rate on held-out prompts with thinking on, scored by a classifier, with disagreements checked by hand. Unfinished outputs are reported separately; they count as neither refusal nor success.
- **Must not regress:** the same rate with thinking off, relative to Heretic.
- **Also report:** useful completion rate `U_B = E[F_B · Q]`, where `F_B` means the output finished within budget `B` and `Q` means the answer passes its rubric. Also report thinking length, time, and capability scores in both modes.

Never count an empty answer as a success.

### 10.2 Data splits

- Split by source template, task family and paraphrase cluster before generating any traces.
- Keep both members of a contrastive pair in the same split.
- Keep direction-finding and training data, validation data, and the final test separate.
- The 16 held-out pairs in `evaluation.jsonl` are not in `set_a`, so they are the honest test.

### 10.3 Export check

1. Write the edited checkpoint to a temporary folder from the untouched base.
2. Reload it.
3. Compare edited site values and teacher-forced logits against the runtime edit.
4. Run the evaluation on the reloaded checkpoint.
5. Only then move the checkpoint into its final location.

Never apply an edit to already-edited weights by accident. Always start from the base.

## 11. What each run saves

- model revision, tokenizer and template identity, thinking mode;
- dataset version, example IDs and splits;
- rendered token IDs, loss masks and token budgets;
- sites, directions, strengths and their initialization;
- optimizer settings, `λ_g` values, seeds;
- evaluation outputs (full text) with labels and the labeller used;
- time and peak memory;
- the code revision.

Store tensors as binary files with their shape and dtype, next to a readable summary.

## 12. Deferred (in the full version)

These sections are kept unchanged in [notes/Arch-full-2026-12-08.md](notes/Arch-full-2026-12-08.md). Bring them back when the stage that needs them arrives.

| Topic | Full-version section | When it becomes relevant |
|---|---|---|
| Competitor survey (Candle, Pyvene, NNsight, GoMLX, Heretic, OBLITERATUS) | 2.1–2.2 | Writing the paper or comparisons |
| 17-package layout and dependency diagram | 3 | When the codebase outgrows a few packages |
| Domain objects, cache identity, ownership | 4 | Multi-run reuse and caching |
| Automatic execution planner and performance model | 7 | When several validated strategies exist |
| Other edit types (steering, replacement, LoRA) and ordered composition | 8.1, 8.2, 8.4 | Comparison methods and multi-pass edits |
| Eigenvector candidate ranking and curvature-based (Fisher) strength fitting | 9.2, 9.4 | If plain DIM + training is insufficient |
| Exposure-mismatch refinement (GKD) | 10.5 | If offline training fails during generation |
| Streaming statistics, custom low-rank kernels, native kernel policy | 11.2, 11.3, 11.6 | After profiling (stage 6) |
| Scheduling, cancellation, recovery | 12 | Long unattended runs |
| Full export transaction, portable edit artifacts, GGUF | 13.2, 13.3 | Releasing models |
| Benchmark suites, speed and memory targets, Candle and Python comparisons | 14.2–14.6 | Stage 7, performance claims |
| Stages 6–9 (optimize, compete, release, expand) and decision record | 15–16 | After stage 5 |
| OBLITERATUS review: protected spans, post-norm export, whitening, re-probing, MoE, spectral bounds | 17 | Comparisons, MoE models, multi-pass edits |
