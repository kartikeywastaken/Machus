# Machus architecture

Machus handles prompt selection, search, scoring, and checkpoint writing in Go. The native engine and the Python worker provide the model execution needed by that pipeline.

## How it works
```
 harmful + harmless prompts
            │  chat template, tokenizer
            ▼
 1. Refusal direction   run both sets, take the hidden state at the last prompt
                        token after every layer, average, and normalize the
                        difference (harmful − harmless), per layer
            ▼
 2. Edit                remove that direction from every matrix that writes into
                        the residual stream (attention and MLP outputs):
                        W ← W − α · r (rᵀ W), with a strength α that varies over layers
            ▼
 3. Search              a TPE optimizer tries strength curves; each trial counts
                        refusals on held-out harmful prompts and measures damage as
                        the KL divergence of first-token predictions on harmless ones
            ▼
 4. Choose and save     the setting with the fewest refusals whose KL stays under
                        --kl_target; only the edited tensors are rewritten
```

The direction is also orthogonalized against the harmless mean, as heretic does. The search covers 10 parameters: one direction per layer or a single interpolated one, plus a strength curve each for attention and MLP. It keeps the Pareto front over refusals and KL. The full search history is saved as `trial_results.json` in the output folder.

If no trial stays under `--kl_target`, Machus picks the least damaging trial that still reduces refusals (the one closest to the target) and prints the stronger alternative with the `--kl_target` that would select it. heretic instead takes the trial with the fewest refusals, which is usually the most damaging: on Gemma 3 1B that was 0/32 refusals at KL 0.082 instead of 6/32 at 0.0202.

### Two engines

Running the model is the only part that depends on the architecture, so Machus has two ways to do it:

| | Native engine | Python engine |
|---|---|---|
| Used for | architectures with Go code (below) | compatible architectures available through mlx-lm |
| Runs on | Go + MLX, in-process | a Python helper with mlx-lm (built into the binary) |
| Tokenizer and chat template | Machus's own (template verified against transformers) | the model's own, through transformers |
| Batching | yes | yes (mlx-lm's batch generator; `--batch 1` runs one prompt at a time like heretic) |
| Low-memory mode | yes | no |

`--engine auto` (the default) picks native when possible and Python otherwise. The prompts, directions, search, scoring and saving are the same code either way. On Qwen3.5-4B, the Python engine was also checked against the MLX Heretic fixed-edit reference.

## Supported models
Checkpoints must be unquantized (bf16, fp16 or fp32), in Hugging Face or MLX layout.

**Native engine**

| Family | `model_type` | Status |
|---|---|---|
| Qwen3.5 (hybrid linear + full attention) | `qwen3_5` | tested end to end (Qwen3.5 4B); fixed-edit parity checked |
| Qwen3 | `qwen3` | tested end to end (Qwen3 1.7B) |
| Llama 3.1 / 3.2 | `llama` | tested end to end (Llama 3.2 1B) |
| Mistral (text models) | `mistral` | tiny forward-pass fixture and Mistral Small 3.1 template verified |

The native Mistral engine covers full-attention text models.

**Python engine.** Machus can fall back to compatible mlx-lm architectures. Tested end to end on Gemma 3 (270M and 1B), SmolLM3 3B, Phi-4-mini 3.8B and Qwen2.5 1.5B.

**Chat templates.** Machus renders prompts with each model's own chat template through a built-in Jinja engine, the same way transformers does. Ten templates are verified byte for byte against transformers: Qwen3.5, Qwen3, DeepSeek-R1-Distill-Qwen, Llama 3.1, Llama 3.2, Mistral Small 3.1, Phi-4-mini, SmolLM3, Gemma 3 and gpt-oss. Others still run, with a warning.

Use an unquantized checkpoint for editing. You can quantize the result afterward with a tool such as `mlx_lm.convert -q`.

## Project layout
```
cmd/machus             the command-line tool
internal/heretic       the abliteration method, low-memory mode, engine selection
internal/heretic/tpe   the TPE search (port of Optuna's sampler)
internal/pyengine      the Python engine (mlx-lm helper, embedded in the binary)
internal/model         model contract, generation, saving; llama/ and qwen35/ families
internal/tokenizer     byte-level BPE tokenizer and chat rendering
internal/jinja         Jinja engine for chat templates
internal/modelio       safetensors headers, configs, tensor naming
internal/mlx           Go bindings to MLX (C++), including ported Metal kernels
internal/datasets      prompt sources; internal/hub: Hugging Face downloads
```
