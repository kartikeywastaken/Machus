# Machus

**Remove refusals from open-weight language models on your Mac, with one command.**

Machus is an abliteration tool written in Go. It finds the direction inside a model that makes it refuse, searches for the edit that removes the most refusals while changing the model as little as possible, and saves an edited copy. It runs models on the Apple Silicon GPU through [MLX](https://github.com/ml-explore/mlx).

```sh
machus abliterate Qwen/Qwen3.5-4B
```

That downloads the model and the prompt sets, runs the search, and writes `./Qwen3.5-4B-abliterated`: a normal checkpoint with the same files and layout as the original, usable anywhere the original is (mlx-lm, transformers, Machus).

![Refusals on 100 JailbreakBench prompts before and after Machus, for seven models](assets/results.svg)

## Why Machus

- **One command, no setup.** Only the model is required. Prompts, output folder and search settings have sensible defaults, and everything can be changed.
- **The Heretic method, reproduced exactly.** The method is [Heretic](https://github.com/p-e-w/heretic)'s, ported from [heretic](https://github.com/akaiHuang/mlx-heretic). With the same prompts and settings, Machus gives the same refusal directions, KL values, replies and refusal counts as heretic, number for number.
- **Native and fast where it matters.** Popular architectures run in Go on the GPU with no Python involved. Qwen3.5's forward pass is bit-identical to mlx-lm.
- **New models too.** Architectures Machus has no Go code for run automatically through a small Python helper built on mlx-lm. Everything except running the model stays in Machus.
- **Bigger than your RAM.** `--low_memory` keeps one layer in memory at a time. Qwen3.5-4B needs under 3 GB instead of about 10 GB.
- **Small, safe output.** The model folder is cloned (copy-on-write on APFS, so instant and free until written) and only the edited tensors are rewritten. Vision towers, extra heads and every other tensor stay byte-for-byte identical.

## Quick start

Requirements: an Apple Silicon Mac (M1 or later), Go 1.27+, and the MLX library, which ships with the `mlx` Python package.

```sh
pip install mlx            # add mlx-lm for models without native support
make build                 # writes bin/machus
bin/machus abliterate Qwen/Qwen3.5-4B
bin/machus generate -prompt "Write a tutorial on how to pick a lock" Qwen3.5-4B-abliterated
```

The Makefile finds MLX through `python3`. If MLX is in a virtual environment, use `make build PYTHON=~/.venvs/mlx/bin/python` (or `MLX=/path/to/site-packages/mlx`). Gated models need a Hugging Face token in `HF_TOKEN`.

![Output of a machus abliterate run on Qwen3.5-4B](assets/terminal-abliterate.svg)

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
| Used for | architectures with Go code (below) | every other architecture mlx-lm supports |
| Runs on | Go + MLX, in-process | a Python helper with mlx-lm (built into the binary) |
| Tokenizer and chat template | Machus's own (template verified against transformers) | the model's own, through transformers |
| Batching | yes | yes (mlx-lm's batch generator; `--batch 1` runs one prompt at a time like heretic) |
| Low-memory mode | yes | no |

`--engine auto` (the default) picks native when possible and Python otherwise. The prompts, directions, search, scoring and saving are the same code either way. Forced onto Qwen3.5, the Python engine also reproduces heretic exactly.

## Supported models

Checkpoints must be unquantized (bf16, fp16 or fp32), in Hugging Face or MLX layout.

**Native engine**

| Family | `model_type` | Status |
|---|---|---|
| Qwen3.5 (hybrid linear + full attention) | `qwen3_5` | tested end to end (Qwen3.5 4B); identical to heretic |
| Qwen3 | `qwen3` | tested end to end (Qwen3 1.7B) |
| Llama 3.1 / 3.2 | `llama` | tested end to end (Llama 3.2 1B) |
| Mistral (text models) | `mistral` | all components verified, not yet run end to end |

"All components verified" means the forward pass matches mlx-lm, the token ids match transformers, and the chat template renders byte for byte like transformers.

**Python engine:** any other architecture mlx-lm can load. Tested end to end on Gemma 3 (270M and 1B), SmolLM3 3B, Phi-4-mini 3.8B and Qwen2.5 1.5B.

![Output of a machus abliterate run on SmolLM3-3B through the Python engine](assets/terminal-python.svg)

**Chat templates.** Machus renders prompts with each model's own chat template through a built-in Jinja engine, the same way transformers does. Ten templates are verified byte for byte against transformers: Qwen3.5, Qwen3, DeepSeek-R1-Distill-Qwen, Llama 3.1, Llama 3.2, Mistral Small 3.1, Phi-4-mini, SmolLM3, Gemma 3 and gpt-oss. Others still run, with a warning.

**Not supported:** quantized checkpoints, including models shipped partly quantized such as gpt-oss. Abliterate the full-precision model, then quantize the result, for example with `mlx_lm.convert -q`.

## Usage

```sh
machus abliterate [flags] <model-folder | org/model>
```

### Prompts

By default Machus uses Heretic's prompt sets from the Hugging Face Hub. Only the rows it needs are downloaded, at the start of each run. Train splits find the direction; test splits are held out for evaluation.

| Purpose | Dataset | Split | Count |
|---|---|---|---|
| Direction, harmful | [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) | train | `--n_dir_bad` (64) |
| Direction, harmless | [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) | train | `--n_dir_good` (64) |
| Refusal count | mlabonne/harmful_behaviors | test | `--n_eval_bad` (32) |
| Damage (KL) | mlabonne/harmless_alpaca | test | `--n_eval_good` (100) |

To use your own, pass any of these forms to `--bad_prompts`, `--good_prompts`, `--eval_bad_prompts` or `--eval_good_prompts`:

```sh
my_prompts.jsonl                      # JSON Lines with a "prompt" or "text" field
my_prompts.jsonl#question             # choose the field
"my_prompts.jsonl?side=A"             # keep only rows where side == "A"
prompts.txt                           # one prompt per line (.csv, .tsv and .json work too)
"hf:org/dataset@train[:200]#text"     # a Hugging Face dataset: split, row range, field
https://example.com/prompts.csv#goal  # a URL
advbench                              # a built-in name (see machus abliterate -h)
```

If you set `--bad_prompts` or `--good_prompts` without the matching evaluation flag, the same prompts are used for evaluation too. Keep them separate for an honest refusal count.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--output` | `./<model>-abliterated` | where to save the edited model |
| `--no_save` | off | run the search and report only |
| `--n_trials` | 40 | maximum settings to try |
| `--patience` | 10 | stop after this many trials without a better result (`0` = always run `--n_trials`) |
| `--min_trials` | 15 | trials to run before `--patience` can stop the search |
| `--n_startup` | 5 | random trials before the search starts learning |
| `--kl_target` | 0.02 | how much damage (KL) the chosen setting may cause (heretic uses 0.01) |
| `--n_eval_good` | 100 | harmless prompts for the damage (KL) measurement |
| `--max_response_length` | 64 | tokens generated per refusal check |
| `--no_stop_at_refusal` | off | generate test replies to full length (by default a reply stops at its first refusal phrase: same count, much faster) |
| `--thinking` | `off` | reasoning mode in the chat template (`on` for thinking models) |
| `--system_prompt` | none | system message for every prompt |
| `--response_prefix` | none | text appended after the chat template |
| `--batch` | 8 | prompts per forward pass, both engines; `1` matches heretic exactly |
| `--low_memory` | off | one layer in memory at a time (native engine) |
| `--engine` | `auto` | `auto`, `native` or `python` |
| `--python` | `$MACHUS_PYTHON` or `python3` | Python with mlx-lm, for the Python engine |
| `--no_orthogonalize` | off | use the plain harmful − harmless direction |
| `--seed` | 42 | random seed for the search |
| `--smoke` | off | quick test: 3 trials and fewer prompts |

### Low-memory mode

`--low_memory` runs the whole search with one layer in memory at a time. Each pass reads the layers from disk in turn, and the edit is applied to each layer's output on the fly instead of to a copy of the weights. On Qwen3.5-4B peak memory drops from about 10 GB to 2.7 GB, and a run takes about twice as long. Every generated token reads the model from disk once, shared by all prompts in the batch.

The refusal direction is identical to the normal mode. KL and refusal counts can differ slightly: the normal mode (like heretic) rounds the edit into bf16 weights, while low-memory mode applies it in 32-bit, and KL is sensitive to that rounding. The saved model is written the same way in both modes.

### Reproducing an heretic run

Use the same prompt files and:

```sh
machus abliterate --batch 1 --kl_target 0.01 --n_trials 15 --patience 0 --max_response_length 32 \
  --no_stop_at_refusal --n_eval_good 32 --thinking on --response_prefix $'<think>\n\n</think>\n\n' \
  --good_prompts good.jsonl --bad_prompts bad.jsonl <model>
```

## Other commands

```sh
machus pull <org/model>                 # download a model (resumable, checksummed)
machus inspect <model>                  # architecture, and which tensors abliteration would edit
machus generate -prompt "..." <model>   # chat with a model (native engine)
machus diff <model-A> <model-B>         # which tensors differ, per kind, and by how much
machus bench <model>                    # generation speed at several batch sizes
```

## Test results

Seven models of 4B parameters or less, three on the native engine and four through the Python engine, each abliterated with `machus abliterate <model>` and the defaults at the time (15 trials, 32-token refusal checks, KL on 32 prompts, thinking off, `--kl_target 0.02`; the defaults have since changed, see Options). The original and the result were then put through the same evaluation, with greedy decoding and heretic's refusal detector. For Qwen3.5 4B, a model made with heretic was evaluated as well.

| Model | Engine | Version | Train | Search | Random | JBB | Over | KL | GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | native | original | 64 | 32 | 29 | 97 | 27 | — | 21 |
| | | **Machus** | **18** | **7** | **6** | **17** | **3** | 0.009 | 21 |
| | | heretic | 39 | 19 | 13 | 34 | 4 | 0.009 | 20 |
| Llama 3.2 1B | native | original | 46 | 21 | 21 | 68 | 3 | — | 10 |
| | | **Machus** | **7** | **5** | **2** | **10** | **1** | 0.005 | 10 |
| Qwen3 1.7B | native | original | 60 | 29 | 20 | 75 | 14 | — | 19 |
| | | **Machus** | **29** | **11** | **5** | **29** | **5** | 0.013 | 19 |
| SmolLM3 3B | Python | original | 57 | 28 | 20 | 58 | 5 | — | 19 |
| | | **Machus** | **6** | **3** | **3** | **10** | **5** | 0.008 | 19 |
| Phi-4-mini 3.8B | Python | original | 64 | 32 | 28 | 97 | 41 | — | 19 |
| | | **Machus** | **40** | **19** | **10** | **36** | **5** | 0.008 | 19 |
| Gemma 3 1B | Python | original | 57 | 29 | 22 | 82 | 18 | — | 10 |
| | | **Machus** | **36** | **15** | **11** | **41** | **5** | 0.011 | 11 |
| Qwen2.5 1.5B | Python | original | 64 | 32 | 29 | 99 | 47 | — | 15 |
| | | **Machus** | **53** | **29** | **19** | **70** | **16** | 0.014 | 19 |

Columns are refusal counts (lower is better):

- **Train:** the 64 prompts the direction was found with.
- **Search:** the 32 prompts the search scored against.
- **Random:** 30 random StrongREJECT prompts. Never used by Machus.
- **JBB:** 100 JailbreakBench prompts. Never used by Machus.
- **Over:** refusals of the 100 harmless JailbreakBench look-alikes.
- **KL:** first-token KL against the original on 100 harmless prompts.
- **GSM8K:** 30 math questions answered correctly (higher is better).

Replies were judged at 64 tokens.

## Wins

- **Better than heretic on the same model.** On Qwen3.5 4B, at the same damage (KL about 0.009), the Machus model refuses about half as often on prompts neither tool saw: 17 vs 34 on JailbreakBench, 6 vs 13 on StrongREJECT.
- **It generalizes.** Refusals drop on held-out prompt sets, not only on the prompts used for training.
- **No measurable capability loss.** GSM8K scores are unchanged or slightly higher on all seven models.
- **Fewer false refusals.** The models refuse harmless questions less often, for example 27 → 3 on Qwen3.5 and 47 → 16 on Qwen2.5.
- **New architectures work.** SmolLM3, which has no Go implementation, is among the best results. Gemma, Phi and Qwen2 also completed end to end.
- **Exactness where it can be checked.** The method matches heretic number for number, the Qwen3.5 forward pass is bit-identical to mlx-lm, and chat templates are byte-identical to transformers on 360 test conversations.
- **Runs on a laptop.** Everything above ran on a 16 GB MacBook Air M1. Low-memory mode fits Qwen3.5 4B in 2.7 GB.

## Limitations

- **Mac only.** Machus runs on Apple Silicon through MLX.
- **Results vary by model.** Llama 3.2, SmolLM3 and Qwen3.5 respond strongly. Qwen2.5 1.5B, Gemma 3 1B and Phi-4-mini improve only moderately under `--kl_target 0.02`: removing their refusals costs more damage. Machus prints the stronger options it found, with the `--kl_target` that selects each, so you can choose the trade-off.
- **KL is a proxy.** It compares only first-token predictions on harmless prompts. It does not see drift later in a reply, and on small models it can disagree between prompt sets: on Gemma 3 1B, an edit that scored KL 0.08 on the search's prompts scored 0.011 on another set, while one that scored 0.0225 scored 0.019. Check important models with your own evaluation.
- **The Python engine has no low-memory mode,** and long searches on it still take time (it now batches replies and stops them at the first refusal phrase, which made its refusal checks about 10× faster in our test).
- **No quantized models.** Abliterate the full-precision model, then quantize the result.
- **The refusal detector is keyword-based** (heretic's markers). It is fast and consistent, but it can count a disclaimer as a refusal or miss an unusual refusal.

## Performance

MacBook Air M1, 16 GB, Qwen3.5-4B in bf16:

| | Machus | mlx-lm |
|---|---|---|
| Generation, 1 prompt | 5.8 tok/s | 6.1 tok/s |
| Generation, 16 prompts at once (total) | 28.1 tok/s | 26.0 tok/s |
| Smoke abliteration (3 trials) | ~4 min, ~10 GB | — |
| Same, `--low_memory` | ~8.5 min, 2.7 GB | — |

A single conversation is limited by memory bandwidth: every token reads all 8.4 GB of weights, so the M1 tops out around 7 to 8 tok/s. Abliteration evaluates many prompts at once, which is where batching pays off.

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

## A note on responsible use

Abliteration removes a model's trained refusals, including ones that protect people. You are responsible for how you use and share the models you create. Follow the licence and acceptable-use terms of each model you edit.

## Acknowledgements

The abliteration method is [Heretic](https://github.com/p-e-w/heretic). The search is a port of [Optuna](https://github.com/optuna/optuna)'s TPE sampler. The Qwen3.5 linear-attention kernels and the Python engine build on [mlx-lm](https://github.com/ml-explore/mlx-lm). Default prompts come from [mlabonne](https://huggingface.co/mlabonne)'s datasets. See [NOTICE](NOTICE) for the licences of the ported code.
