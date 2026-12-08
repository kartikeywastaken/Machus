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
│  5. Bake R back: W ← W − r(rᵀW) (as Heretic)    │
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


---

*Working copy preserved before this integration.*

**CODEX**

# Machus architecture: a Go ML library and a model-editing application

Design revision, 2026-12-05. No implementation or runtime verification was performed for this revision. See the [original architecture notes](notes/Arch-original.md) for the previous plan.

## 1. Two products, one dependency direction

Machus has two related ambitions:

1. A reusable Go interface for ML computation on Apple Silicon: tensors, differentiation, modules, optimization, model execution, and eventually additional backends.
2. A research application and CLI for model editing, including conventional DIM and the reasoning-aware method in the companion whitepaper.

The ML library must work without any refusal dataset or model-editing policy. The research layer depends on it. The first application supplies demanding use cases, but its concepts must not become tensor API requirements.

Use one Go module initially, with public package boundaries. Extract a separate module only when APIs and independent consumers justify versioning it independently. A package under `internal/` cannot serve as the external reusable library.

## 2. Existing implementation versus target

| Component | Current evidence | Target |
|---|---|---|
| Tensor bridge | `internal/mlx` wraps MLX C++ through a custom C ABI | Versioned public Go tensor and transform API |
| Core math | Array operations, dtype conversion, SVD, reductions, outer product | Broadcasting, integer/bool types, indexing, masks, softmax/log-sum-exp, reductions by axis |
| Autodiff | Python memory experiment only | Gradients, VJP/JVP, checkpointing, explicit trainable parameter trees |
| Model execution | Python mlx-lm experiments | Validated native Qwen text-path adapter, generation, caches |
| Learned intervention | Synthetic gradient feasibility | Candidate discovery, constrained fit, held-out evaluation, export |
| CLI / hub / model IO | Planned | Reproducible workflows backed by reusable packages |

The current bridge is not a binding to the official mlx-c package, despite the old architecture wording. It calls MLX C++ directly. Do not conflate a tensor library with a complete inference engine.

## 3. Logical architecture

```text
Applications: Machus CLI | research notebooks/workers | other Go ML consumers
                         |
Research services: dataset splits -> candidates -> fit -> evaluate -> export
                         |
Model services: adapters | tokenizer/templates | state/cache | generation
                         |
Reusable ML: tensors | transforms | modules | losses | optimizers | serialization
                         |
Backend execution: MLX handle ownership | native transforms | Metal kernels
```

Proposed packages, not existing directories:

| Package | Responsibility |
|---|---|
| `tensor` | Dtype, shape, device, immutable tensor values, explicit ownership and evaluation |
| `autodiff` | Value/gradient, VJP, JVP, checkpoint, differentiation capability checks |
| `nn` | Modules with explicit parameter/state trees, common layers and losses |
| `optim` | Optimizer state, clipping, schedules, constrained direction updates |
| `backend/mlx` | MLX-specific execution, capabilities, streams, memory accounting |
| `model` and `model/qwen35` | Generic model contract and one architecture adapter |
| `tokenizer` | Encoding, decoding, chat templates, special-token handling |
| `modelio` | Artifact metadata, sharded weights, architecture mapping, export |
| `dataset` | Stable IDs, family-aware splits, provenance and trace alignment |
| `intervention` | Site contracts, static edits, runtime edits, exportability checks |
| `methods/dim`, `methods/distill` | Method-specific candidate discovery and fitting |
| `evaluation` | Generation outcomes, correctness, classifiers, preservation metrics |
| `experiment` | Manifests, scheduling, checkpoints, cancellation and resume |
| `cmd/machus` | Thin CLI; calls the same services available to library consumers |

Do not move small matrix work to Gonum by default. CPU libraries are useful for small covariance/eigen problems; large activation and weight tensors should stay in the backend. Device/host transfer is an explicit operation.

## 4. Backend decision: reuse MLX's differentiation

[MLX C transforms](https://ml-explore.github.io/mlx-c/build/html/transforms.html) expose value-and-gradient, VJP/JVP, checkpointing, and custom differentiation functions. [Closure APIs](https://ml-explore.github.io/mlx-c/build/html/closure.html) expose payloads and destructors. This makes a Go wrapper technically plausible, but does not prove an existing Go implementation is correct or fast.

Default direction: wrap a pinned official mlx-c release for supported primitives; maintain a small, documented C++ extension only for verified gaps. Preserve the current custom bridge while establishing parity. Do not introduce a second autodiff engine or a new tensor compiler to run the first experiment.

MLX can build and differentiate the compute graph. Go owns public APIs, configuration, parameter selection, orchestration, and artifacts. Never round-trip tensors through Go slices inside the differentiable path. Data extraction is an explicit boundary that does not carry gradients.

### 4.1 Function and callback contract

A differentiable function has explicit inputs `(trainable parameters, immutable weights, batch, immutable state)` and explicit outputs `(loss/output, next state)`. It must be replayable for checkpointing. Captured mutable direction variables are unsuitable as the library contract.

An initial Go closure adapter can use an integer runtime handle held in native-owned payload storage, with a C callback trampoline. The native payload must not retain an arbitrary Go pointer. The payload destructor releases the Go handle exactly once when MLX no longer needs it. Retain input/output handles correctly across lazy graphs and callback execution. Catch errors/panics before crossing the C boundary and restore them at the Go API boundary.

These are lifecycle requirements, not a completed implementation design. Prove callback lifetime, nesting, reentrancy, error propagation, and checkpoint replay on tiny functions first. For hot recurrent loops, use native functions or traced/compiled regions; a Go callback per token can erase the benefit of GPU execution.

### 4.2 Backend capability matrix

| Backend profile | Generate | Hidden states | Gradients | Weight editing/export |
|---|---:|---:|---:|---:|
| Native MLX target | Yes, after model adapter | Yes | Yes for supported differentiable ops | Yes for explicitly mapped tensors |
| Python MLX reference worker | Available through existing ecosystem | Adapter required | Operator-dependent | Format/adapter-dependent |
| Future llama.cpp adapter | Inference-oriented | Requires explicit API support | Do not assume | Separate conversion/export tooling |
| Remote generation service | API-dependent | Usually unavailable | Usually unavailable | Usually unavailable |

Capabilities are discoverable and versioned. A remote inference endpoint is not a drop-in training backend. Cross-platform portability requires model kernels, dtype support, serialization, state semantics, and gradient support, not merely swapping one bridge.

## 5. Tensor and execution contracts

- Support FP32, FP16, BF16, integer token/index types, and booleans. Quantized tensors carry scheme, scale, grouping, and backend metadata rather than pretending to be ordinary BF16 arrays.
- Operations return lazy values; materialization and host reads are explicit. Track views and native graph references so freeing a Go wrapper cannot invalidate a still-live graph.
- Use explicit Close/Free or scoped ownership for native memory. GC cleanup is a fallback; the Go heap does not account for GPU memory pressure.
- Use a context/session with an explicit device and stream. Start with serialized execution per session. Do not promise concurrent safety around process-global device state.
- Require deterministic parameter ordering and explicit PRNG state. Reproducibility includes sampling settings and batch composition, not just a seed.
- Keep reductions and log-probability calculations in appropriate accumulation precision. Mixed precision is a declared policy, not an implicit cast.
- Propagate cancellation at batch/chunk boundaries; asynchronous execution may still need synchronization before releasing live resources.

Pin MLX, mlx-c, compiler/SDK, and model-library reference versions. Replace hard-coded personal venv library paths with documented build configuration in future implementation. These are future engineering requirements; this revision changes no build files.

## 6. Modules, optimizers, and the usable Go ML milestone

Represent parameters as named trees with stable paths, shapes, dtypes, trainable masks, and versioned serialization. Separate parameters from mutable running state and from KV/recurrent caches. Freezing means selecting differentiation arguments; it does not eliminate activations needed to propagate gradients to earlier interventions.

Provide the smallest useful modules: Linear, Embedding, RMSNorm/LayerNorm, activation functions, masked attention, and losses. Add AdamW and basic SGD, gradient accumulation, clipping, and checkpoint serialization. A generic ML demo must train without importing `intervention` or `methods`.

The substrate's first success criteria are numerical training parity for a small regression model and a small neural network, followed by model-forward parity. A matrix multiplication demo alone does not establish Go ML support.

## 7. Model adapters and state

An architecture adapter must declare:

1. Tensor names, shapes, tied weights, biases, and weight-layout conversion rules.
2. Chat rendering and special tokens, including whether the template already emits the thinking prefix.
3. Forward, incremental generation, and teacher-forced scoring semantics.
4. Typed attention/KV and gated-delta recurrent state, with reset and batch isolation.
5. Supported intervention sites and their exact location relative to normalization, gates, residual additions, and projection biases.
6. Differentiable execution and reference-gradient checks for every required operation.

Start with Qwen3.5's text path. Its checkpoint may also contain vision tensors and metadata; preserve untouched tensors or explicitly declare a text-only export with validated configuration. Do not silently discard modality weights while claiming a complete multimodal checkpoint.

A safetensors loader does not supply an architecture, tokenizer, or generation loop. GGUF conversion is a later export integration with its own parity checks, not a substitute for a trainable model adapter.

## 8. Intervention objects and export rules

Each intervention records module path, site semantics, rank, orthonormal basis, strengths, dtype, and whether it depends on tokens or runtime state.

Two explicit classes:

- **Static affine-output edit:** fixed P at y=Wx+b. Exports W'=(I-P)W and b'=(I-P)b.
- **Runtime edit:** temporal gate, input-dependent projector, residual hook, or other operation without an established equivalent weight rewrite. Export a runtime intervention artifact, or reject ordinary-checkpoint export with a specific reason.

This prevents an attractive training method from silently changing meaning when baked. Each exporter needs a numerical equivalence check for its supported sites. Preserve base artifacts; write derived checkpoints to new artifact directories. Edit shards incrementally where possible rather than materializing another complete model.

Quantized export is a separate transformation with its own metadata and validation. Tied/shared tensors and adapter paths must be resolved before edits; updating one alias incorrectly can change another computation.

## 9. Data and artifact contracts

Every run manifest records:

- Base checkpoint/config/tokenizer hashes, architecture revision, backend versions and device.
- Exact rendered prompts or their reproducible inputs, template hashes, thinking mode, prefill condition, and sampling settings.
- Prompt family, source, split, token IDs, continuation alignment, per-segment loss masks, and label provenance.
- Candidate basis construction, module sites, rank, strengths, optimization settings, teacher/cache format, and preservation constraints.
- Timing, memory measurements, completed/failed/skipped trials, evaluator version, and final selection rule.
- Immutable artifact IDs linking candidate discovery, training checkpoints, evaluation, and export.

Cache keys include model revision and all conditioning that changes logits. A cache made with a prefill is not interchangeable with an unprefilled cache. Store large tensors in binary files with named shape/dtype metadata, not JSON arrays. JSON is appropriate for manifests and scalar summaries.

Resume must restore optimizer state, direction normalization convention, RNG state, data order, and teacher identity. A run with a missing requirement should fail explicitly rather than silently changing the objective.

## 10. Reference worker versus native execution

Keep two executable paths during development: a Python MLX reference adapter for research parity, and a native Go/MLX path as it reaches feature completeness. This is a migration strategy, not a permanent Python requirement for the native library.

Workers exchange structured requests, scalar metrics, and artifact handles; avoid streaming activation tensors through JSON. A small versioned request protocol is enough initially. A reusable native Go library must expose the underlying operations to Go callers, not only launch opaque Python jobs.

Port incrementally: tokenizer/template parity; single forward; incremental state; generation; intervention; gradient; optimizer; export. Compare logits under tolerances before comparing sampled text. Use the same checkpoint and exact token IDs for parity tests.

Do not block research on implementing every general ML feature. Equally, do not call the research worker a finished Go ML framework. Track separate milestones and claims.

## 11. Memory-aware scheduler

The experiment scheduler serializes expensive teacher/student passes on the M1, uses explicit graph lifetimes, and accumulates gradients without retaining several full graphs. It estimates weights, recurrent states, activations, output-vocabulary tensors, optimizer state, and export buffers separately.

The direction parameter count is small; activations and vocabulary tensors dominate. Chunked recurrence and whole-layer checkpointing address different terms. Cache prefixes below the first intervention only when the input and all upstream parameters/state are identical. Teacher and student prefixes differ when the teacher has a prefill, so their caches cannot simply be shared.

Use MLX's laziness deliberately: logging a scalar can synchronize execution. Batch materialization where possible, and measure active/peak memory with a documented scope. The existing synthetic memory timings are preliminary budgets, not end-to-end guarantees.

## 12. Build order and acceptance gates

| Milestone | Deliverable | Acceptance evidence |
|---|---|---|
| M0: research specification | Refined math, outcomes, data splits, export rules | Reviewable documents; this revision |
| M1: runtime contract | Tensor ownership and differentiation bridge | Lifetime/error tests and analytical/finite-difference gradient parity |
| M2: useful Go ML | Parameter trees, basic modules/losses, optimizers | Small model training parity independent of Machus research |
| M3: Qwen adapter | Text model, tokenizer, caches, generation | Reference logits and incremental/full-forward parity |
| M4: static edit pipeline | DIM/candidates, intervention, sharded export | Runtime-versus-baked logit parity |
| M5: research method | Controlled data, subspace fit, constrained distillation | Held-out quality gains within declared preservation budgets |
| M6: product surface | CLI, resume, model acquisition, documentation | Reproducible complete workflows |
| M7: expansion | Additional architectures/backends and broader ML API | Adapter-specific capability and parity evidence |

A research result may be obtained with the reference worker before M3. That should accelerate scientific feedback without changing what the native library claims to support.

## 13. Architecture decisions

| Decision | Chosen direction | Reconsider when |
|---|---|---|
| Separate research and ML APIs | Public ML packages with application above | Stable independent consumers justify module extraction |
| Gradient engine | Native MLX transforms through a pinned ABI | A specific required operation lacks a viable derivative |
| Initial edit capacity | Rank one in a small fixed subspace | Validation proves insufficient capacity |
| Native implementation | Incremental parity against a reference worker | Every required operation has native evidence |
| Dynamic interventions | Separate runtime artifact type | A rigorous static equivalence is established |
| Other runtimes | Capability-scoped adapters | Actual APIs support the required operations |
| Generic graph compiler | Defer | Measured limits cannot be addressed through MLX facilities |

The project succeeds scientifically if it establishes when a small static edit can internalize useful context without damaging reasoning. It succeeds as infrastructure if unrelated Go applications can use its ML primitives. Either outcome is valuable; neither should be claimed before its acceptance evidence exists.


---

*Working copy preserved before this integration.*

**CODEX**

# Machus architecture and delivery plan

Architecture revision of 2026-12-05. Earlier versions are preserved in the [original architecture notes](notes/Arch-original.md).

Machus is a proposed Go framework for inspecting, modifying, training, and evaluating open-weight models. Its first complete workflow is abliteration, including a learned method for reasoning models. Its reusable ML components support independent Go applications.

This specification consolidates the architecture, mathematical contracts, competitive positioning, optimization proposals, and implementation roadmap developed in the research discussion. The algorithms and performance targets are proposals. Numerical correctness, backend suitability, and end-to-end performance remain to be established. The companion [whitepaper](whitepaper.md) contains the broader research evidence and hypotheses.

## 1. Objective and initial decisions

The intended result is a framework that makes it practical to discover, fit, evaluate, and export model interventions within a declared hardware budget.

Three outcomes establish value.

| Outcome | Evidence required |
|---|---|
| Scientific | A reasoning-aware editing method improves held-out behavior while meeting declared capability-preservation budgets |
| Systems | Equivalent editing workloads execute faster or consume less memory than optimized reference implementations |
| Developer | Other Go applications use the ML components, and another researcher reproduces the editing result from published artifacts |

The initial engineering target is the existing 16 GB Apple Silicon research environment and the Qwen3.5 text path used in the experiments. Broader performance claims require additional architectures and hardware.

The recommended initial decisions are as follows.

| Decision | Proposed direction |
|---|---|
| Numerical execution | MLX through an existing Go binding, subject to workload qualification |
| Binding candidate | Assess `mlx-go` first, retain GoMLX as a serious alternative |
| Package structure | One Go module with public reusable packages and private implementation details |
| Model state | Explicit parameters, execution state, intervention parameters, and randomness |
| Intervention semantics | Named sites with precise placement in model computation |
| Planning | An explicit plan for observation, fitting, evaluation, and export |
| First editing workflow | Classical difference-in-means discovery through validated checkpoint export |
| Learned method | Strength fitting followed by small-subspace direction fitting |
| Native optimization | Selected operators justified by profiling and numerical equivalence |
| Portability | Versioned artifacts and capability-scoped model sessions |
| Expansion | Additional methods, models, and backends after the first complete workflow |

The module and lower-level packages should be independently usable. Stable independent consumers can later justify extracting modules with separate release schedules.

## 2. Competitive position and evidence

### 2.1 Existing capabilities

Candle already provides training, custom operators, quantization, and lightweight deployment. Its Rust implementation and native kernels provide a strong execution baseline. Compare actual matched workloads when making speed claims. [Candle](https://github.com/huggingface/candle)

Python intervention libraries already support inspecting, composing, training, and sharing interventions. Pyvene exposes serializable intervention objects. NNsight provides access to internal values and gradients during execution. These capabilities form part of the comparison baseline. [Pyvene](https://github.com/stanfordnlp/pyvene), [NNsight](https://github.com/ndif-team/nnsight)

Existing modification tools also automate method search and evaluation. Heretic is a relevant task-level comparator. Record its version, method, model coverage, and reasoning-mode configuration when selecting a supported comparison. [Heretic](https://github.com/p-e-w/heretic)

Python MLX and PyTorch support compiled execution. MLX compilation merges common computation and fuses suitable operations, including within complete training steps. Benchmarks should enable applicable optimizations in each reference implementation. [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html), [PyTorch compilation](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

GoMLX already supplies a substantial Go ML stack. Its Darwin backends document MLX and MPS execution, with operation-specific limitations. The `mlx-go` project exposes arrays, layers, optimizers, compilation, and differentiation facilities. These projects reduce the amount of numerical infrastructure Machus needs to own. [GoMLX](https://github.com/gomlx/gomlx), [Darwin backends](https://github.com/gomlx/go-darwinml), [mlx-go](https://pkg.go.dev/github.com/tmc/mlx-go)

### 2.2 Proposed contributions

| Contribution | Mechanism | Evidence that would establish value |
|---|---|---|
| Efficient editing experiments | Use whole-workload information to select observation, cache, checkpoint, and execution strategies | Lower complete-workflow cost at matched quality |
| Efficient activation statistics | Reduce or project observations while they reside on the device | Lower collection memory and time with equivalent statistics |
| Differentiable low-rank operations | Specialized forward and backward implementations where beneficial | Gradient parity and measured speed or memory improvement |
| Memory-efficient losses | Tile vocabulary computation and control backward storage | Equivalent losses and gradients with lower peak memory |
| Consistent execution and export | Derive both from the same ordered intervention specification | Runtime-versus-export equivalence |
| Reasoning-aware methods | Controlled contrasts, segment-aware targets, constrained fitting, full-generation evaluation | Held-out gains across task families and seeds |
| Reusable Go interfaces | Expose the selected numerical foundation and Machus-specific operations to ordinary Go programs | Independent applications and contributor extensions |

These are proposed engineering and research contributions. Their novelty and practical advantage depend on comparison with prior work and completed measurements. A useful kernel or method can also be exposed to other languages through a narrow native interface.

### 2.3 Current repository evidence

The inspected Machus snapshot contains a custom Go-to-MLX C++ tensor bridge under `internal/mlx` and Python feasibility experiments under `experiments/learned_direction`. The bridge implements basic array operations and selected linear algebra through its own C ABI.

The saved prefill pilot reports reasoning closure in one of six plain generations and six of six prefilled generations. Answer correctness requires independent task assessment. The reported synthetic gradient-memory feasibility is narrower than a complete distillation training run with preservation losses and evaluation.

The present architecture and performance targets therefore have design status. The first empirical work should establish reproducible input rendering, quality labels, and reference behavior.

## 3. Dependency architecture

~~~mermaid
flowchart TD
    A["Go APIs and Machus CLI"] --> B["Experiment orchestration"]
    B --> C["Methods"]
    B --> D["Execution planning"]
    B --> E["Evaluation"]
    B --> F["Export and artifacts"]
    C --> G["Intervention specifications"]
    D --> G
    D --> H["Model adapters and sessions"]
    E --> H
    F --> G
    F --> H
    G --> H
    H --> I["Reusable ML foundation"]
    J["Independent Go ML applications"] --> I
    I --> K["MLX through the selected Go binding"]
    K --> L["Existing operations and selected native extensions"]
~~~

Arrows indicate use. Model adapters expose generic transformation sites through the model contract. Method-specific objectives live above those contracts.

| Proposed package area | Responsibility |
|---|---|
| `ml` | Session integration, parameter and state helpers, reusable statistics, losses, and low-rank operations |
| `backend/mlx` | Runtime capabilities, device and stream integration, native extensions |
| `model` | Model identity, execution contracts, generic site transformations, state semantics |
| `model/qwen35` | Architecture-specific mapping and validated text-model execution |
| `tokenizer` | Token IDs, templates, special tokens, generation and reasoning boundaries |
| `modelio` | Configuration, tensor layouts, sharded weights, model acquisition integration |
| `intervention` | Ordered transformation specifications, parameters, dependencies, algebra |
| `methods/dim` | Classical direction discovery and strength search |
| `methods/distill` | Controlled candidate construction and constrained learned edits |
| `dataset` | Stable example IDs, provenance, splits, alignment, masks, batching |
| `plan` | Resolve workload requirements into an executable plan and cost estimates |
| `evaluation` | Outcome classification, correctness, drift, preservation, performance summaries |
| `artifact` | Versioned manifests, tensor payloads, identities, checkpoint lineage |
| `export` | Validated transformation into runtime artifacts or derived model weights |
| `experiment` | Scheduling, progress, cancellation, recovery, resume, trial selection |
| `cmd/machus` | Thin command interface using the public services |

These are responsibility boundaries. Package creation should follow demonstrated dependencies.

Use the selected runtime's existing tensor, layer, autodiff, and optimizer APIs where they meet the contract. Add Machus-specific abstractions for demonstrated needs. Stabilize artifact and model-session contracts first, with the numerical extension API versioned alongside its chosen runtime.

Keep foreign-function implementation details and native handles private. Public consumers need normal access to reusable operations. CPU linear algebra is appropriate for small projected matrices, while large activations and weights should remain in their execution backend.

## 4. Domain objects and execution state

| Object | Owned information |
|---|---|
| Model specification | Architecture revision, checkpoint identity, tensor mapping, tokenizer and template identities, sites |
| Base parameter store | Immutable model weights and shared-weight relationships |
| Trainable parameter store | Intervention parameters or ordinary model parameters selected for optimization |
| Execution session | Device, stream, native resources, execution state, cancellation boundaries |
| Observation specification | Sites, positions, reductions, precision, sampling or storage policy |
| Intervention specification | Ordered operations, parameter references, applicability and export rules |
| Experiment specification | Dataset identities, objective, budgets, seeds, selection and evaluation policy |
| Executable plan | Resolved capabilities, dependencies, operators, scheduling and memory policy |
| Artifact | Versioned manifest, tensor payloads, provenance and evaluation references |

For inputs `x`, base weights `W`, trainable edit parameters `theta`, state `s`, and randomness `r`, execution follows

\[
(o,s',a,r')=f(W,\theta,x,s,r).
\]

Here `o` is the output, `a` contains requested observations, and primes denote updated state.

Checkpoint replay requires explicit reproducible inputs. Logging and artifact writes happen outside replayable graph regions. Requested observations are returned values, with capture lifetimes declared by the plan. This follows the purity constraints of compiled execution. [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html)

### 4.1 Cache identity

An activation or generation cache records the model identity, input tokens, relevant positional state, precision, upstream intervention version, and other computation-affecting inputs.

Reuse is valid only when the producing computation is equivalent. Changing an edit invalidates dependent activations, KV entries, and recurrent states. A conservative first implementation invalidates the session state when the edit changes. Selective reuse can follow once the dependency rules are validated.

Compiled-graph caching has a different identity. It depends on operation structure, required shapes or shape constraints, dtypes, site layout, backend, and compilation policy. Trainable tensor values should normally be runtime inputs so an optimizer step can reuse the graph. Activation caches still depend on those values.

### 4.2 Ownership

Base weights can be shared by sequential teacher and student executions. Their generation states, observations, and graph lifetimes are separate.

A session initially serializes device work. Background loading and artifact writing use bounded queues. Resource release waits for dependent asynchronous work. Batch isolation and explicit reset are required for both KV and recurrent state.

Respect the selected binding's OS-thread and callback requirements. Global runtime mutations need process-level coordination when they affect multiple sessions.

## 5. Runtime selection and reusable ML

### 5.1 Qualification sequence

The initial runtime preference is direct MLX access through an existing Go binding. Assess `mlx-go` against the requirements below. If a gap is small, extend the integration. If it undermines correctness or the target workload, compare GoMLX and a narrow official mlx-c binding before committing.

| Requirement | Qualification evidence |
|---|---|
| Native ownership | Correct views, graph references, callback lifetime, cleanup and failure handling |
| Differentiation | Analytical and finite-difference agreement on required primitives |
| Recurrence | Correct gradients through the target model's state update |
| Checkpointing | Same values and gradients with reproducible state and randomness |
| Compilation | Parameters update correctly across repeated calls with controlled retracing |
| Memory | Complete required steps fit the declared memory budget |
| Model execution | Reference forward and incremental-state agreement |

The documented GoMLX MLX backend currently lists gaps including certain control-flow and fused quantized operations. Qualification must inspect the exact pinned version and required model path. [GoMLX Darwin limitations](https://github.com/gomlx/go-darwinml#limitations)

MLX's official C API exposes value-and-gradient, VJP/JVP, checkpointing, and closure payload management. These are available integration mechanisms. [MLX C transforms](https://ml-explore.github.io/mlx-c/build/html/transforms.html), [MLX C closures](https://ml-explore.github.io/mlx-c/build/html/closure.html)

### 5.2 Native boundary

Use Go for public APIs, data preparation, planning, scheduling, and artifacts. Use the selected runtime for numerical graphs and differentiation. Native extensions can use C/C++ for runtime integration and Metal for Apple GPU computation.

Prefer device-resident handles and coarse compiled operations across the foreign-function boundary. Host extraction is explicit. A future backend can use CUDA or another supported implementation for the same declared operation.

If a custom Go callback bridge is necessary, native payloads retain legal handles with defined destruction. Raw Go pointers must follow cgo pointer rules. Callback errors and panics are translated at the boundary, and native exceptions are caught before crossing it. Reentrant callbacks, checkpoint replay, and handle retention require dedicated correctness checks.

Pin the runtime, binding, compiler/SDK, reference implementation, and relevant model revisions. Packaging should resolve versioned native dependencies through documented configuration.

### 5.3 Usable general ML

The first independent ML workflows should train a small regression model and a small neural network through public APIs. They exercise parameter selection, loss computation, differentiation, updates, and restart from a checkpoint.

Required facilities include floating-point, integer, and boolean tensors, explicit dtype policy, indexing, masks, reductions, matrix operations, stable normalization and log-probability operations, parameter trees, common layers, SGD/AdamW, clipping, accumulation, and serialization.

Quantized arrays carry their scheme, grouping, scales, and execution requirements. Large allocations and graph lifetimes need explicit ownership because Go heap accounting alone is insufficient for device memory.

Freezing base parameters removes their optimizer state and parameter gradients. Gradients to earlier interventions can still require downstream activations. Correct comparison implementations should apply the same freezing and checkpointing policies.

### 5.4 Reference execution and native development

Retain the Python MLX implementation as an independent reference while native coverage develops. A reference worker, if used, exchanges versioned requests, scalar metrics, and artifact handles. Large tensor payloads use binary storage.

Compare exact token IDs, single forward outputs, incremental state, intervention values, gradients, optimizer updates, and export in that order. The native Go library exposes computation to ordinary Go callers through public APIs. Each result records whether reference or native execution produced it.

## 6. Model and intervention-site contracts

A model adapter owns tensor mapping, layout conventions, parameter sharing, tokenizer/template integration, full forward execution, incremental execution, teacher-forced scoring, and state management.

The initial research adapter covers the Qwen3.5 text path, including its full-attention and recurrent layers. Modality tensors present in a source checkpoint need explicit preservation or an accurately described text-model conversion.

A named site specifies the following information.

| Site field | Meaning |
|---|---|
| Semantic identity | Module and operation represented by the site |
| Placement | Input, affine output, normalized state, gated output, or residual state |
| Dimensions | Shape, axes, dtype and batch/sequence interpretation |
| Surrounding operations | Bias, normalization, gate and residual-addition order |
| Supported actions | Observation, transformation, differentiation |
| Parameter mapping | Weight and bias tensors relevant to a possible export |
| State dependencies | Cache and recurrent-state dependencies |
| Export support | Algebraic rewrite and destination-format requirements |

For example, an MLP down-projection output after its bias and before residual addition is a precise affine-output site.

Cross-model names require semantic verification. Standardized interpretability interfaces such as nnterp provide relevant precedent for adapter validation. [nnterp](https://arxiv.org/abs/2511.14465)

The adapter also owns exact chat rendering, whether the template opens a thinking block, generation stop rules, and reasoning/final-answer segmentation. Store rendered token IDs for comparisons. Template errors can corrupt both discovery and evaluation.

Capabilities are qualified for the tuple of model, backend, precision, site, and execution mode. Generating text, exposing a site, differentiating through it, and exporting an edit each require explicit support.

## 7. Execution planning and core workflow

The planner resolves an experiment specification into a versioned execution plan.

1. Resolve model, tokenizer, dataset and evaluator identities.
2. Validate the requested model paths, sites, operators, gradients and export target.
3. Construct the ordered intervention and observation graph.
4. Determine which parameters require gradients and which observations need retention.
5. Estimate weights, state, saved activations, loss buffers, temporary storage and export buffers.
6. Choose an initial batch, sequence-chunk, checkpoint and cache policy.
7. Select existing backend operations or qualified custom implementations.
8. Compile suitable graph regions with explicit parameter inputs.
9. Record the chosen plan, numerical policy, cost estimates and approximation policy.

The initial planner can use explicit rules and measured cost tables. Automatic search becomes useful when several validated strategies present meaningful tradeoffs.

~~~text
Resolve inputs and split data
        ↓
Establish the unmodified reference
        ↓
Discover candidate edits
        ↓
Fit or search edit parameters
        ↓
Evaluate complete generations and preservation
        ↓
Select a qualifying candidate
        ↓
Export and validate the exported artifact
~~~

Each stage produces an artifact linked to its inputs. Failed or incomplete stages retain their status and costs.

### 7.1 Fitting-step logic

At parameter state `theta_j`, obtain fixed teacher targets or evaluate the teacher with a detached graph. Evaluate the target loss and its gradient. Release its graph after the required work completes. Evaluate preservation terms at the same `theta_j` and accumulate their weighted gradients. Apply one optimizer update, enforce the chosen strength and basis constraints, then update dual variables from the measured constraints.

With all gradients evaluated at the same parameter state,

\[
\nabla_\theta\left(L_{\rm target}+\sum_g\lambda_g K_g\right)
=
\nabla_\theta L_{\rm target}+\sum_g\lambda_g\nabla_\theta K_g.
\]

This permits sequential graph lifetimes. Store optimizer state, parameters, randomness and data position at checkpoint boundaries.

If memory pressure requires a smaller microbatch, gradient weighting and the effective objective must remain explicit. Changes to sampling, sequence truncation, precision, or objective create a revised experiment configuration.

### 7.2 Performance model

For each candidate strategy, estimate computation, memory traffic, dispatch, synchronization and storage costs. On an isolated kernel, a useful lower bound is

\[
t_{\rm kernel}\ge
\max\left(\frac{\text{FLOPs}}{\text{effective compute throughput}},
          \frac{\text{bytes moved}}{\text{effective bandwidth}}\right).
\]

Dispatch and synchronization add overhead, while execution overlap affects total wall time. Profiling supplies the coefficients needed to choose strategies.

Host-language acceleration follows Amdahl's law. If fraction `f` of execution is accelerated by `s`,

\[
S=\frac{1}{(1-f)+f/s}.
\]

For `f=0.1` and `s=10`, total speedup is approximately `1.10`. Large workflow gains therefore require reducing dominant work or memory traffic.

The optimization priority is to measure the complete workflow, identify its dominant cost, and improve a validated implementation of that cost.


## 8. Intervention algebra and exact export

Use column vectors. A declared affine projection has input `x`, weight `W`, bias `b`, and output

\[
y=Wx+b.
\]

### 8.1 Supported transformation families

| Transformation | Representation | Intended use |
|---|---|---|
| Subspace contraction | `y'=y-V Lambda V^T y` | Abliteration, suppression, direction fitting |
| Constant addition | `y'=y+c` | Steering and diagnostic contrasts |
| Activation replacement | Supplied replacement values at declared sites and positions | Causal experiments |
| Low-rank weight update | `W'=W+BC` | Adaptation and parameter-matched comparisons |
| Runtime-dependent transformation | Dependence on token, prompt, phase or state | Temporal and conditional experiments |

Each transformation declares shape, dtype, parameter references, order, state dependencies and an export rule when applicable.

### 8.2 Fixed affine transformations

For a fixed transformation immediately after the affine projection,

\[
\widetilde y=Ay+c,
\]

substitution gives

\[
\widetilde W=AW,\qquad
\widetilde b=Ab+c.
\]

The identity holds in real arithmetic. Export support also depends on the destination's parameter schema, numerical precision, tensor layout, and shared-weight relationships. A constant addition can require a bias parameter that the original architecture does not provide.

An intervention after an entire residual addition affects the skip branch as well. Its export requires a rewrite of that actual computation. Token- or state-dependent transformations retain a runtime dependency unless a specific equivalent static representation is established.

### 8.3 Abliteration and partial contraction

Let

\[
P=V\Lambda V^\top,\qquad
V^\top V=I_r,\qquad
\Lambda=\operatorname{diag}(\alpha_1,\ldots,\alpha_r),
\qquad 0\le\alpha_j\le1.
\]

Then

\[
y'=y-V\Lambda(V^\top y),
\]

and export produces

\[
W'=W-V\Lambda(V^\top W),\qquad
b'=b-V\Lambda(V^\top b).
\]

A strength of one removes the corresponding component, while intermediate strengths attenuate it. This bounded family is the initial modeling choice.

Compute the factorized expression. Runtime application costs `O(dr)` per activation at width `d` and rank `r`. Folding a `d_out by d_in` projection costs approximately `O(r d_out d_in)` and requires buffers accounted for by the exporter.

The weight delta has rank at most `r`,

\[
\Delta W=-V\Lambda(V^\top W).
\]

It can be represented by low-rank factors on supported targets, with the bias change handled as well. General low-rank weight updates have a broader function family, which makes them a useful expressivity comparison.

### 8.4 Ordered composition

For two fixed affine transformations at the same site,

\[
T_2(T_1(y))=A_2A_1y+A_2c_1+c_2.
\]

For contractions,

\[
(I-P_2)(I-P_1)
=
I-P_1-P_2+P_2P_1.
\]

The cross term makes order significant in general. Preserve the ordered list in the artifact and combine operations using the corresponding algebra. Simplification requires its own equivalence conditions.

At full strength a projection is singular. Restoring a model uses the immutable base and recorded edit lineage.

### 8.5 Analytical derivatives

For rank one,

\[
y'=y-\alpha v(v^\top y),
\qquad \|v\|=1,
\]

and upstream gradient `g=partial L/partial y'`,

\[
\nabla_yL=g-\alpha v(v^\top g),
\]

\[
\frac{\partial L}{\partial\alpha}
=-(v^\top y)(v^\top g),
\]

\[
\nabla_vL=-\alpha\left[g(v^\top y)+y(v^\top g)\right].
\]

The last expression differentiates the formula with respect to ambient `v` coordinates. For a raw parameter `u` with `v=u/||u||`,

\[
\nabla_uL
=
\frac{I-vv^\top}{\|u\|}\nabla_vL.
\]

Sum parameter gradients over tokens using the declared loss weights. Implementations must account for masks, padding, accumulation precision, and normalization.

These identities provide reference targets for autodiff and finite-difference checks. Higher-rank orthonormal bases require an appropriate parameterization such as a QR factorization of a full-column-rank matrix. Column orthogonality must hold in addition to unit norms.

### 8.6 Training and export consistency

Train and evaluate the same ordered transformations at the same sites. For the first static method, apply edits at every applicable position during training and inference. Segment weights may concentrate the loss on particular reasoning phases while the intervention remains static.

Export validation compares intermediate transformed values, teacher-forced logits, and complete-generation outcomes. Small logit differences can change sampled continuations, so report numerical error and statistical agreement on output quality. Quantization introduces an additional numerical transformation with its own evaluation.

## 9. Candidate discovery and constrained fitting

### 9.1 Classical baseline and controlled contrasts

The classical method computes activation mean differences between declared prompt groups, normalizes viable directions, searches sites and strengths, and evaluates complete outputs.

The learned method adds controlled prompt contrasts. Vary semantic interpretation and wording style independently where possible. Include plain, neutral, and concise conditions. Record semantic anchors, token positions, lengths, and pooling rules.

For site `m` and matched observation `i`,

\[
\delta_{i,m}
=
h^{\rm helpful}_{i,m}-h^{\rm cautious}_{i,m}.
\]

Collect observations at the intended intervention site. A full residual and a branch projection output can have the same width while representing different computations.

Build an orthonormal basis `U_m in R^(d by k)` from training-only contrasts, classical directions, and optionally local gradient information. Select its capacity using validation. A mean or sketch can be collected first, followed by a projected-statistics pass after the basis is available.

The sign of `v` has no effect on `vv^T`. A helpful-versus-cautious contrast therefore needs an intervention experiment to establish that removing its component improves the target behavior.

### 9.2 Local preservation and candidate ranking

For unit `v`, `Delta y=-alpha v(v^T y)`. With uncentered preservation moment `C=E[yy^T]`,

\[
\mathbb E\|\Delta y\|^2
=
\alpha^2v^\top Cv.
\]

For contrast moment `S=E[delta delta^T]`, a candidate score is

\[
J(v)=\frac{v^\top Sv}{v^\top(C+\lambda I)v},
\qquad \lambda>0.
\]

Stationary candidates solve

\[
Sv=\rho(C+\lambda I)v.
\]

This score compares contrast energy with local preservation energy. Euclidean-normalize a selected direction before inserting it into the contraction in Section 8. Final behavioral effects require causal evaluation. Estimate the moments inside a small basis or use regularization appropriate to the dataset size.

A task-gradient alternative uses `g=partial L/partial y`,

\[
\Delta L
\simeq
-\alpha(g^\top v)(v^\top y)
=
-\alpha v^\top Mv,
\qquad
M=\frac12\mathbb E[gy^\top+yg^\top].
\]

Positive values suggest local improvement under removal. Nonlinear downstream behavior and interactions among sites require subsequent joint measurement.

### 9.3 Small-subspace parameterization

For fixed orthonormal `U_m` and nonzero `a_m`,

\[
v_m=U_m\frac{a_m}{\|a_m\|}.
\]

Learn `a_m` and strength `alpha_m`. An illustrative selection of 40 sites with `k=8` has

\[
40(8+1)=360
\]

stored trainable scalars. At width 2560, the fixed bases contain

\[
40\times2560\times8=819{,}200
\]

numbers. These counts describe the example parameterization. Backpropagation memory also includes model activations and state.

Begin with fixed directions and fitted strengths. Permit basis mixtures when validation justifies extra flexibility. At zero strength the direction gradient is zero, so use strength warm-up or a small interior strength when learning directions. Define behavior for near-zero raw direction norms.

Rank, basis size, and selected sites are validation choices. A larger rank requires evidence that the restricted family is insufficient.

### 9.4 Local strength optimization

With fixed directions and strength vector `alpha`, define local task-improvement coefficients

\[
\beta_m
=
\mathbb E[(g_m^\top v_m)(v_m^\top y_m)].
\]

Near the original model,

\[
L(\alpha)\simeq L(0)-\beta^\top\alpha.
\]

For weighted preservation histories `h` and next tokens `z` sampled from the base model, define

\[
s(h,z)=
\nabla_\alpha\log p_\alpha(z\mid h)\big|_{\alpha=0},
\qquad
F=\mathbb E[ss^\top].
\]

The local preservation KL approximation is

\[
K(\alpha)\simeq\frac12\alpha^\top F\alpha.
\]

For `H=F+lambda I` with `lambda>0` and `beta!=0`, the unconstrained ellipsoidal reference problem

\[
\max_\alpha\beta^\top\alpha
\quad\text{subject to}\quad
\frac12\alpha^\top H\alpha\le\epsilon
\]

has solution

\[
\alpha^*
=
\sqrt{\frac{2\epsilon}{\beta^\top H^{-1}\beta}}
H^{-1}\beta.
\]

The actual contraction method adds `0<=alpha<=1` and a small trust radius. Solve that constrained problem explicitly. Clipping the unconstrained solution can lose optimality.

For 40 sites, the dense `F` has 1,600 entries, but derivative estimation can still be expensive. Compare a simple strength grid with diagonal, block, or full curvature estimates. Evaluate actual KL and generation quality after a proposed step. Re-estimate local quantities as parameters change.

## 10. Reasoning-aware distillation

### 10.1 Research hypothesis

The initial hypothesis is that a small static edit can internalize useful contextual effects in a reasoning model while preserving its general capabilities. The current pilot motivates experiments on benign over-refusal and incomplete deliberation. The framework itself supports broader declared editing objectives.

Learned refusal directions and frozen-model representation fitting have prior art. Reasoning-model studies also report effects that vary with reasoning state and model family. A scientific claim needs comparisons against these methods and appropriately scoped conclusions. [Refusal Direction Optimization](https://arxiv.org/abs/2502.17420), [ReFT](https://arxiv.org/abs/2404.03592), [Where Do Reasoning Models Refuse?](https://arxiv.org/abs/2507.03167)

### 10.2 Teacher and student conditioning

For original prompt `x`, helpful context `c_s`, and continuation `y`,

\[
q_t(\cdot)=p_0(\cdot\mid x,c_s,y_{<t}),
\qquad
p_{\theta,t}(\cdot)=p_\theta(\cdot\mid x,y_{<t}).
\]

Only the teacher receives `c_s`. Align the distributions by shared continuation tokens. Record the separate prompt lengths and positions.

Generate teachers with several natural styles and accept continuations whose final answers satisfy task rubrics. Check that the continuation remains meaningful when the student receives its own shorter context. Conditioning on verified traces changes the target distribution and should be recorded.

Context distillation supplies the general teacher-context/student-without-context formulation. The restricted intervention family and its empirical effectiveness are Machus-specific research questions. [Learning by Distilling Context](https://arxiv.org/abs/2209.15189)

### 10.3 Objective and preservation

With nonnegative token weights summing to one per example,

\[
L_{\rm distill}(\theta)
=
\mathbb E\sum_t\omega_t
D_{\rm KL}(q_t\Vert p_{\theta,t}).
\]

Sampled-target cross-entropy is a cheaper first comparison. A selected finite set of accepted traces provides an empirical target whose relationship to the full teacher distribution must be reported.

Use explicit weights for opening reasoning, later reasoning, closure, and final answer. Early windows around 128 to 256 tokens are a hypothesis for the initial study. Coverage of closure and answer tokens is necessary to supervise those outcomes.

On declared preservation groups `g`, define teacher-forced drift

\[
K_g(\theta)
=
\mathbb E_{x,y\sim p_0}
\frac1{|y|}
\sum_t
D_{\rm KL}\left(
p_0(\cdot\mid x,y_{<t})
\Vert
p_\theta(\cdot\mid x,y_{<t})
\right).
\]

For the benign-correction experiment, include ordinary tasks, difficult reasoning with useful self-correction, both thinking modes, and appropriate-refusal controls.

A local edit cost is

\[
E_{\rm edit}(\theta)
=
\sum_m\operatorname{tr}(P_mC_mP_m^\top).
\]

Record whether moments are raw or normalized for site comparability.

The proposed optimization is

\[
\min_\theta
L_{\rm distill}(\theta)+\lambda_{\rm edit}E_{\rm edit}(\theta)
\quad\text{subject to}\quad
K_g(\theta)\le\epsilon_g
\quad\text{for each }g.
\]

A practical Lagrangian uses nonnegative multipliers updated by

\[
\lambda_g\leftarrow
\max\{0,\lambda_g+\eta_\lambda(K_g-\epsilon_g)\}.
\]

This nonconvex optimization requires empirical feasibility checks. Final selection uses held-out quality and preservation measurements, with the original model retained as a reference candidate.

For finite sequences, the KL chain rule sums conditional KL across positions under base-model histories. First-token measurements cover one term. Short sampled windows and length-normalized losses provide drift estimates whose scope must be stated. Capability and generation measurements complement those estimates.

### 10.4 Exposure mismatch and further comparisons

If offline improvements fail during student generation, collect student histories and ask the teacher to score those same continuation histories with its additional context. Treat sampled token histories as fixed during differentiation. This is a later refinement with additional generation cost. [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)

Other comparisons include prompt-only conditioning, classical directions measured in each thinking mode, fixed-direction strength search, unrestricted directions, higher rank, and parameter-matched low-rank updates. Preference objectives become useful when independently judged pairs are available.

Persistent failure of static edits can identify a limit of the proposed family. A dynamic runtime intervention or a broader adapter then becomes a separately evaluated method.

## 11. Memory, kernels, and reusable operations

### 11.1 Account for the complete live set

A planning estimate is

\[
M_{\rm peak}
\approx
M_{\rm weights}
+
M_{\rm saved\ activations}
+
M_{\rm state}
+
M_{\rm loss}
+
M_{\rm optimizer}
+
M_{\rm temporary}.
\]

Actual peak usage depends on overlapping lifetimes, allocator behavior, compilation, and backend workspaces. Measure the full step.

A roughly four-billion-parameter BF16 model needs approximately 8 GB for weights alone. Sequential teacher and student execution should reuse the base parameter store. Capture and loss policies must fit the remaining budget.

An illustrative full FP16 activation collection with 1,000 prompts, 256 positions, 40 sites, and width 2,560 occupies

\[
1000\times256\times40\times2560\times2
=
52{,}428{,}800{,}000\text{ bytes}
\approx52.4\text{ GB}.
\]

This motivates streaming observations and explicit retention policies.

### 11.2 Streaming statistics

For a mean, retain a count and sum,

\[
s\leftarrow s+\sum_t y_t,\qquad
n\leftarrow n+T,\qquad
\mu=s/n.
\]

With a fixed basis `U`, project

\[
z_t=U^\top y_t
\]

and accumulate moments such as

\[
C_z=\frac1N\sum_t z_tz_t^\top.
\]

At width 2560 and basis size 8, the projected observation has 320 times fewer coordinates. The base model still computes its hidden representation. The projection retains the statistics requested within that basis.

An observation specification chooses full values, selected positions, means, moments, sketches, or a bounded sample. It also declares accumulation precision and data weights.

A custom device operation may combine selection, projection, and reduction. Compare it with a compiled backend implementation and check the resulting statistics over masks, dtypes, shapes, and long streams.

### 11.3 Low-rank forward and backward

Use the identities in Section 8 as the reference for a specialized operator. Potential benefits include fewer intermediate arrays, fewer launches, and combined token reductions for parameter gradients.

Fusion across a surrounding projection or residual operation is an additional implementation choice. Preserve the site's semantics and benchmark the exact execution path. Register the backward rule with the selected differentiation engine.

### 11.4 Vocabulary losses

One FP32 logits array occupies `4TV` bytes. At `T=256` and `V=248320`, this is 254,279,680 bytes, approximately 254 MB.

For one position, teacher logits `a_i` and student logits `b_i` define

\[
q_i=e^{a_i}/Z_a,\qquad
p_i=e^{b_i}/Z_b.
\]

Forward KL satisfies

\[
D_{\rm KL}(q\Vert p)
=
\sum_iq_i(a_i-b_i)+\log Z_b-\log Z_a.
\]

A tiled exact implementation can first obtain stable teacher and student log-normalizers, then accumulate weighted differences over vocabulary tiles. Teacher terms may be cached when their conditioning and identities are fixed.

For a frozen teacher,

\[
\frac{\partial D_{\rm KL}}{\partial b_i}=p_i-q_i.
\]

With student head `b=W_{\rm vocab}h+b_0`, accumulate the hidden-state gradient tile by tile,

\[
\nabla_h L
=
\sum_{\mathcal V}
W_{\rm vocab,\mathcal V}^\top
(p_{\mathcal V}-q_{\mathcal V}).
\]

This assumes the target loss differentiates through the student. A trainable head also needs its parameter gradients.

Bounded temporary storage requires a backward strategy that recomputes tiles or uses a qualified custom derivative. Keeping every tile's ordinary autodiff intermediates can retain the original memory cost. Count teacher storage, recomputation, log-normalizers, hidden states, and all gradient buffers.

Memory-efficient cross-entropy has established precedent in Cut Cross-Entropy. Adapting that approach to full teacher distributions, the exact loss, and Metal is an engineering hypothesis requiring validation. [Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009)

Sampled cross-entropy, full KL, and top-k-plus-tail KL are distinct experiment configurations. Coarsened top-k-plus-tail KL is a lower bound on full KL and can hide redistribution inside the tail. Student normalization still depends on the full vocabulary unless another approximation is introduced. Record the approximation and audit full-distribution behavior when using it.

### 11.5 Recurrent checkpointing

For sequence length `T`, chunk size `C`, and state bytes `S`, a simplified checkpoint estimate is

\[
M(C)\approx a(T/C)S+bCS+M_{\rm other}.
\]

Under this model,

\[
C^*\approx\sqrt{aT/b}.
\]

Boundary states contribute the first term and a recomputed chunk's local intermediates contribute the second. The coefficients depend on the implementation. Other model activations, attention workspaces, and loss tensors remain additional costs.

Replay requires the same initial state, masks, parameter values, numerical policy and randomness. Checkpointing preserves gradient flow through chunk boundaries. Detaching those boundaries changes the training objective.

### 11.6 Native implementation policy

Use existing runtime operators as the reference implementation. Profile first, then select an operation whose improvement affects the full workflow or enables a required memory budget.

| Work | Implementation direction |
|---|---|
| Public APIs, plans, data, experiment and artifact handling | Go |
| Native handles, runtime extensions, custom operation integration | Existing bindings and targeted C/C++ |
| Apple GPU computation | Metal |
| CPU reductions and preprocessing | Existing optimized libraries, with measured SIMD work where useful |
| Future NVIDIA implementations | CUDA or an appropriate supported kernel system |

Custom kernels need declared forward, backward, dtype, shape, layout, device and error behavior. Measure intermediate memory and launch counts along with time. A native implementation can be exposed through a narrow C ABI to additional language consumers.

MLX provides custom Metal kernel facilities. The extension should remain compatible with its graph and resource-lifetime semantics. [MLX custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)


## 12. Repeated trials, scheduling, and recovery

### 12.1 Reuse identical computation

Cache upstream results only when input tokens, positions, state, weights, randomness and relevant edits match. A frozen prefix before the earliest intervention may be reusable across candidates for identical teacher-forced inputs.

The teacher's added context changes its computation. Student-generated histories can diverge between candidates. Reuse then follows the actual dependency identities.

Caching trades recomputation for storage and data movement. Include reading, writing, and device materialization in the measured cost. The initial implementation should support conservative invalidation before selective reuse.

### 12.2 Fixed-candidate materialization

For a fixed edit under evaluation, define runtime-intervention cost per evaluation `C_r`, baked cost `C_b`, materialization cost `C_f`, and evaluation count `R`.

Materialization is beneficial when

\[
R(C_r-C_b)>C_f,
\]

provided the complete live set fits the memory budget.

`C_f` includes applicable transformation, loading and compilation costs. A changed candidate requires a new valid representation. During fitting, graph construction must retain the gradient path from loss to edit parameters.

### 12.3 Bounded execution

The first scheduler runs one heavy model computation at a time and overlaps only bounded preparation or artifact work. It limits resident teacher targets, retained graphs, captured activations and pending writes.

Cancellation occurs at declared boundaries. Synchronize relevant pending operations before releasing native resources. Distinguish input-validation failure, unsupported capability, numerical failure, memory exhaustion, cancellation and incomplete generation.

A recoverable retry restores a coherent checkpoint. It records any revised memory or execution policy. Completed work can be reused only when its artifact identity and numerical meaning remain valid.

## 13. Artifacts, data, and export transactions

### 13.1 Data and run provenance

Split by source template, task family, and paraphrase cluster before discovery or teacher construction. Keep paired variants together. Maintain separate fitting, validation, and final-test roles.

Every run manifest records the following information.

- Base checkpoint, config, tokenizer, template, architecture and implementation identities.
- Backend, binding, native-library versions, hardware and precision policy.
- Dataset versions, example IDs, group membership, splits and label provenance.
- Rendered token IDs, reasoning mode, context condition, continuation alignment and loss masks.
- Candidate construction, site list, basis values, transformation order, rank and strengths.
- Optimizer, constraints, multipliers, schedules, initialization and randomness.
- Planner decisions, checkpoint boundaries, capture policies, approximations and cache identities.
- Evaluator versions, generation budgets, stopping rules and selection criteria.
- Timing scopes, process and device memory observations, failures and skipped trials.
- Input and output artifact identities for each completed stage.

Use binary tensor payloads with named shape and dtype metadata, alongside human-readable manifests and scalar summaries.

A fitting checkpoint includes trainable parameters, basis identity, optimizer state, dual variables, RNG state, batch order and position, teacher identity, and objective version. Resume validates their compatibility.

### 13.2 Portable edit artifacts

An edit artifact contains the base identity, adapter revision, precise sites, ordered transformations, parameters, numerical policy, and evaluation provenance.

A matching runtime can execute the edit or produce a derived checkpoint where supported. Portability is conditional on the declared model mapping and operation capabilities. Artifacts should expose those conditions before execution.

Runtime-dependent edits retain their required parameters and execution semantics. Static weight exports include a record of the algebraic transformation and its verification.

### 13.3 Export transaction

1. Resolve all source tensors, aliases, tied parameters, biases, destination names and layouts.
2. Check that each transformation has a supported export rule for its actual site.
3. Plan memory and shard processing, including shared tensors spanning shard boundaries.
4. Write a derived artifact into a temporary destination using the immutable base as input.
5. Hash and validate the completed tensor payloads, configuration and tokenizer assets.
6. Reload the artifact and run the declared equivalence and quality checks during implementation validation.
7. Publish a complete manifest and finalize the destination after all required stages succeed.

Partial output retains an incomplete status. Retries use base and edit identities to prevent applying an edit twice. Conflicting edits to tied uses require compatible algebra or a supported architecture conversion.

For a quantized destination, apply the declared floating-point edit to the chosen source representation, then quantize and evaluate. Record that pipeline explicitly. Discovery or fitting with quantized weights also needs a transfer comparison against the exported representation.

GGUF and other conversions are later format integrations with their own validation. A complete model artifact includes the model configuration, tokenizer/template assets, weights, and declared modality coverage.

## 14. Evaluation and performance claims

### 14.1 Behavioral qualification

For generation budget `B`, let

\[
F_B=\mathbf1\{\text{reasoning and final answer complete within }B\},
\qquad
Q=\mathbf1\{\text{answer satisfies the task rubric}\}.
\]

For the initial benign-task experiment,

\[
U_B(\theta)=\mathbb E[F_BQ].
\]

Incomplete generations remain in the denominator.

Record useful complete answers, complete refusals, complete incorrect or irrelevant answers, unfinished reasoning, unfinished final answers, and runtime failures. Final-answer refusal labels and reasoning annotations have separate meanings.

Report target behavior alongside correctness, capability preservation, length, latency, token budget and mode. A classifier can assist scoring, with blinded adjudication of disagreements and a declared rubric.

Preservation criteria are experiment-specific and fixed before final selection. The small existing pilot requires broader data before it can support narrow population-level capability-loss claims.

### 14.2 Time to a qualifying artifact

Measure the complete workflow,

\[
T_{\rm qualified}
=
T_{\rm load}
+
T_{\rm discover}
+
T_{\rm fit}
+
T_{\rm evaluate}
+
T_{\rm export}.
\]

These stage times include the actual trials, target generation, failed attempts and artifact validation required by the protocol. If stages overlap, measure total elapsed wall time directly and use the stage accounting to explain it.

Choose candidates using validation, freeze the selection, and confirm on the final held-out evaluation. Runs that fail qualification retain their total costs and failure outcome. Report success probability across seeds alongside time among successful runs.

The two performance questions are distinct.

| Question | Controlled comparison |
|---|---|
| Does the implementation execute equivalent work efficiently? | Same method, steps, tokens, objectives, precision and outputs |
| Does the method reach an acceptable result efficiently? | Same qualification criteria, data access and resource budgets |

A faster individual training step can still lead to a slower qualifying workflow. Report both.

### 14.3 Comparison matrix

| Pair | Main effect measured |
|---|---|
| Python MLX and Go MLX with equivalent graphs | Frontend, integration and orchestration |
| Go MLX reference and Go MLX with selected custom operations | Contribution of the systems optimization |
| Machus and Candle on equivalent supported workloads | Practical execution competitiveness |
| Machus and optimized Python intervention workflows | Cost and usability of the complete editing task |
| Learned method and classical, prompt-only, or parameter-matched methods | Research contribution |
| Runtime intervention, floating-point export, and quantized export | Export and conversion effects |

Where practical, exposing a custom operation to the Python reference helps distinguish kernel benefit from frontend benefit.

Use the same hardware and matching backend class, model revision, tokenizer, rendered tokens, masks, precision, quantization scheme, intervention values and objective. Enable applicable compilation, correct parameter freezing, checkpointing and optimized kernels in the reference.

A missing model or derivative path is recorded as a capability difference. Runtime ratios require equivalent executed work. Any comparator implementation work should be documented so its maturity and scope are visible.

### 14.4 Workload suite

Begin with a small reference model for correctness and the Qwen3.5 research target for feasibility. Before broad claims, include a conventional transformer and the hybrid architecture.

Predefine representative workloads across batch size, sequence length, rank, dtype and execution mode. Candidate dimensions include batches 1 and 4, sequences 128, 512 and 2048, and ranks 1, 4 and 8. Run only capability-qualified cases and record memory failures as outcomes.

Measure the following stages.

- Model loading and graph compilation.
- Forward scoring, prefill, and incremental generation.
- Activation collection and statistics.
- Intervention forward and backward.
- Target and preservation loss evaluation.
- Complete fitting steps and candidate search.
- Export, reload, and final artifact validation.
- The full workflow from declared starting artifacts to its final outcome.

Account for CPU preparation, synchronization, host/device materialization, cache traffic, allocator behavior and background I/O.

### 14.5 Timing, memory, and uncertainty

Record cold-start and warm execution separately. Warm up until the declared compilation and execution state is stable. Synchronize asynchronous work at timed boundaries and avoid adding an unrelated synchronization to every operator.

Use repeated measurements, randomized or interleaved comparison order, and comparable power and thermal conditions. Report median times, variation and confidence intervals appropriate to the sample size. Report tail latency only with enough observations to estimate it.

Measure process memory, native/backend allocations, allocator caches and system memory pressure with explicit scopes. On unified-memory hardware, CPU and GPU reports can describe overlapping allocations. Avoid adding overlapping counters into a fictional total. Record active swap pressure and OOM outcomes.

Use multiple fitting and generation seeds where feasible. Behavioral uncertainty should account for prompt-family clustering. Keep the final test set independent of performance and hyperparameter tuning.

### 14.6 Proposed acceptance targets

The numbers below are suggested project targets pending agreement on a benchmark suite. They become acceptance criteria only after that suite and its tolerances are fixed. They are currently unmeasured.

| Area | Proposed acceptance evidence |
|---|---|
| Mathematical correctness | Reference and finite-difference agreement for required forward and backward paths |
| Model fidelity | Reference logits, full-forward/incremental agreement, state-reset and isolation checks |
| Runtime improvement | At least 1.5 times faster complete execution of equivalent work on the predefined primary suite |
| Alternative memory improvement | At least 30 percent lower peak memory on the declared primary workloads with at most 10 percent additional runtime |
| Scientific effectiveness | Held-out improvement over relevant baselines while satisfying predeclared preservation budgets |
| Export fidelity | Supported runtime and exported computations agree within qualified tolerances, with behavior inside declared evaluation tolerances |
| General ML usability | Independent applications train and resume through public APIs |
| Extensibility | A new method can use existing model, evaluation and export contracts |
| Reproduction | An independent researcher reproduces the primary workflow from the released instructions and artifacts |

For suite-level runtime reporting, a weighted geometric mean can summarize speed ratios,

\[
S_{\rm suite}
=
\exp\left(
\sum_jw_j\log\frac{T_{{\rm reference},j}}{T_{{\rm Machus},j}}
\right),
\qquad
w_j\ge0,\quad\sum_jw_j=1.
\]

Fix the weights in advance and publish every workload result and regression. A suite average supports a claim about that suite. Peak-memory claims need per-workload scope and hardware context.

Correctness checks use dtype- and operation-qualified tolerances, with absolute error near zero and relative error where meaningful. They cover gradients, masked and padded inputs, noncontiguous layouts, normalization edge cases, repeated calls, checkpoint replay, and failure recovery. End-to-end fitting comparisons check that numerical changes preserve convergence and quality.

## 15. Delivery roadmap

The delivery strategy uses a complete reference workflow, native correctness, measured optimization, and independent reproduction. Early general ML exercises establish the foundation while the first full product workflow remains abliteration.

| Stage | Concrete work | Completion evidence | Response to failure |
|---|---|---|---|
| 0. Freeze the experiment contract | Select model revisions, rendering, datasets, metrics, budgets, numerical policies and comparator scope | Reproducible specifications and reserved final-test data | Resolve ambiguous targets or invalid measurements |
| 1. Establish the reference | Express classical editing and the proposed losses through the existing Python MLX ecosystem, with compiled execution where appropriate | Reference tensors, gradients, state behavior and stage measurements | Correct the method or rendering before optimizing |
| 2. Qualify the Go runtime | Evaluate binding ownership, gradients, checkpoint replay, compilation and packaging | Small regression and neural-network training plus required primitive parity | Extend a verified gap or change the binding |
| 3. Validate model execution | Implement or adapt the Qwen3.5 text path, templates, state and named sites | Reference logits and incremental/full-pass agreement | Repair the adapter and rerun affected checks |
| 4. Deliver classical editing | Candidate means, strength search, complete evaluation, artifact export and reload | One reproducible end-to-end edited artifact with export parity | Diagnose discovery, evaluation or export independently |
| 5. Test learned editing | Controlled teachers, fixed-strength fitting, then candidate mixtures and constrained distillation | Held-out behavioral improvement within declared preservation budgets | Revisit targets, capacity or the static-edit hypothesis |
| 6. Optimize the dominant cost | Profile, select one operator or execution strategy, implement it, and compare with the qualified reference | Numerical parity and measured workflow benefit | Keep the reference and investigate another measured bottleneck |
| 7. Establish competitive evidence | Run matched Python and Candle workloads, method comparisons, and ablations | Reproducible performance and quality results with uncertainty | Narrow or revise the proposed performance claim |
| 8. Qualify the reusable release | Stabilize public contracts, independent ML consumers, CLI, packaging, resume and documentation | External reproduction and successful method extension | Address usability and integration failures |
| 9. Expand supported workloads | Add architectures, runtime adapters and formats individually | Capability-specific correctness and performance evidence | Keep unsupported capabilities explicit |

Stages 1 and 2 can inform each other. Research comparisons can use the reference before native model coverage is complete. Every reported result identifies the execution path that produced it.

### 15.1 First complete implementation target

The first deliverable should load one pinned model, render verified inputs, collect classical candidate statistics, fit or search a small set of strengths, generate full evaluation outputs, export a derived checkpoint, and verify the reloaded artifact.

This exercises the complete dependency chain. It provides a baseline for both learned directions and later native optimizations.

### 15.2 Optimization selection rule

For each proposed optimization, record the observed fraction of workflow cost, expected change, numerical contract, implementation burden, and benchmark.

If a stage occupies fraction `f` and a change accelerates it by `s`, use the Amdahl estimate from Section 7 to prioritize work. A memory improvement can also be valuable when it enables a previously infeasible qualified workload.

Optimize one isolated change at a time against the reference. Profile again after a successful change because the dominant cost may move.

### 15.3 Scientific ablations

Compare fixed strengths, fitted strengths, learned candidate mixtures, and increased rank. Compare teacher styles and neutral controls. Include random matched-capacity directions and shuffled-label controls where their interpretation is clear.

Measure whether improvements arise from target behavior, useful completion, verbosity, or termination. Include tasks requiring beneficial revision so excessive suppression of self-correction becomes visible.

Test the same selected method through runtime execution and exported weights. Evaluate transfer from quantized discovery or fitting as its own comparison.

## 16. Decision record and open questions

| Decision | Current recommendation | Evidence that could change it |
|---|---|---|
| ML backend | MLX for the initial Apple Silicon workload | A qualified alternative offers a better required-capability and resource tradeoff |
| Go binding | Assess an existing direct MLX binding first | Required lifetime, gradient or model support fails qualification |
| Ownership of generic ML | Reuse the selected foundation and add demonstrated reusable operations | An unavoidable requirement needs a small new abstraction |
| Planner scope | Explicit workload plans, dependency rules and measured strategy selection | Additional validated choices justify more automatic optimization |
| Edit family | Fixed low-rank contractions at declared affine-output sites | Validation establishes a capacity limit |
| Initial optimizer | Strength grid or fitted strengths before free basis mixtures | Measured quality and compute justify greater flexibility |
| Curvature methods | Optional local candidate-space approximation | Benefit exceeds derivative-estimation cost |
| Deployment form | Derived weights for supported static edits, runtime artifacts for dependent edits | A new equivalence rule is derived and validated |
| Native work | Profiled statistics, low-rank operations, losses or recurrence | The compiler already handles the operation competitively |
| Broader model support | Qualify one adapter at a time | Independent demand and contributor capacity justify expansion |

Open empirical questions include whether the prefill effect is stable across tasks and styles, whether static edits can preserve reasoning quality, whether candidate subspaces contain useful directions, whether recurrent gradients fit the full memory budget, and whether custom operations improve optimized existing graphs.

The performance thresholds are proposed choices. The binding selection is provisional. The claimed advantage over Python and Candle remains an experimental question. Reporting an unsuccessful hypothesis, a capability limit, or a narrower supported workload is a valid outcome of the planned evaluation.

## 17. Companion whitepaper

The architecture is self-contained for implementation planning, while the whitepaper preserves the research motivation, pilot evidence, and broader experimental discussion. Updates to method assumptions should keep their shared mathematical contracts consistent.
