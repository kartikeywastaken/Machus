# Machus usage

Build Machus, configure prompt sources, and choose how to run and evaluate a model. Run the examples from the repository root.

## Build

Install Go 1.27.1 or newer and the Python package `mlx` on an Apple Silicon Mac. The package supplies the MLX library used by the Go build. Install `mlx-lm` in the interpreter you use for the Python engine.

```sh
python3 -m pip install mlx
make build
```

The Makefile finds MLX through `python3`. For a virtual environment, use `make build PYTHON=~/.venvs/mlx/bin/python`, or set `MLX` to the MLX package directory. Gated Hugging Face repositories require a token in `HF_TOKEN`.

## Abliterate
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
| `--kl_scale` | 1 | scales the KL objective in the search |
| `--n_eval_good` | 100 | harmless prompts for the damage (KL) measurement |
| `--n_eval_bad` | 32 | harmful prompts used to count refusals |
| `--n_dir_good` | 64 | harmless prompts used to find the direction |
| `--n_dir_bad` | 64 | harmful prompts used to find the direction |
| `--good_prompts`, `--bad_prompts` | Hub training splits | custom direction prompt sources |
| `--eval_good_prompts`, `--eval_bad_prompts` | matching custom source, otherwise Hub test split | custom evaluation prompt sources |
| `--max_response_length` | 64 | tokens generated per refusal check |
| `--no_stop_at_refusal` | off | generate test replies to full length (by default a reply stops at its first refusal phrase: same count, much faster) |
| `--thinking` | `off` | reasoning mode in the chat template (`on` for thinking models) |
| `--system_prompt` | none | system message for every prompt |
| `--response_prefix` | none | text appended after the chat template |
| `--batch` | 8 | prompts per forward pass in either engine; `1` processes prompts individually |
| `--low_memory` | off | one layer in memory at a time (native engine) |
| `--engine` | `auto` | `auto`, `native` or `python` |
| `--python` | `$MACHUS_PYTHON` or `python3` | Python with mlx-lm, for the Python engine |
| `--no_orthogonalize` | off | use the plain harmful − harmless direction |
| `--seed` | 42 | random seed for the search |
| `--smoke` | off | quick test: 3 trials and fewer prompts |

### Low-memory mode

`--low_memory` runs the whole search with one layer in memory at a time. Each pass reads the layers from disk in turn, and the edit is applied to each layer's output on the fly instead of to a copy of the weights. On Qwen3.5-4B peak memory drops from about 10 GB to 2.7 GB, and a run takes about twice as long. Every generated token reads the model from disk once, shared by all prompts in the batch.

The Qwen3.5-4B test produced identical refusal directions in both modes. KL and refusal counts can differ because the normal mode rounds the edit into bf16 weights and low-memory mode applies it in float32 at runtime. Both modes save edits to the checkpoint weights.

### Reproducing an MLX Heretic run

Use the same prompt files and settings to compare against the MLX reference. Machus uses its own random number generator for search.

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

See the [architecture guide](architecture.md) for engine and model support.
