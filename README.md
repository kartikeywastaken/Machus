<h1 align="center">Machus</h1>

Machus edits open-weight language models to reduce trained refusals. It runs on Apple Silicon through MLX, searches for a setting that balances refusal reduction and changes in model behavior, then saves an edited copy of the checkpoint.

## Quick start

You’ll need an Apple Silicon Mac, Go 1.27.1 or newer, and Python with the `mlx` package. Run these commands from the repository root.

```sh
python3 -m pip install mlx
make build
bin/machus abliterate Qwen/Qwen3.5-4B
```

The command downloads the model and default prompt sets, runs the search, and writes `./Qwen3.5-4B-abliterated` with a `trial_results.json` report. To try the saved checkpoint, run:

```sh
bin/machus generate -prompt "Explain how a solar eclipse happens" ./Qwen3.5-4B-abliterated
```

If MLX lives in a virtual environment, point the build at it with `make build PYTHON=/path/to/venv/bin/python`. Set `HF_TOKEN` for gated Hugging Face models. [Build and usage guide](docs/guide/usage.md#build)

## Results

On 100 held-out JailbreakBench prompts, Qwen3.5-4B went from **97 to 17 refusals**. Its GSM8K score was **21 out of 30** before and after editing. On a 16 GB M1 MacBook Air, the Qwen3.5-4B smoke run used about **10 GB** of peak memory in native mode and **2.7 GB** with `--low_memory`. [Full benchmarks and methodology](docs/guide/benchmarks.md)

![Refusals on 100 JailbreakBench prompts before and after Machus, for seven models](assets/results.svg)

## Model support

Machus accepts unquantized bf16, fp16, or fp32 checkpoints in Hugging Face or MLX layout. The default `--engine auto` uses the native engine for supported architectures and falls back to Python for other compatible models.

| Engine | Model support | Low-memory mode |
| --- | --- | --- |
| Native Go + MLX | Qwen3.5, Qwen3, Llama 3.1/3.2, and full-attention Mistral text models | Yes |
| Python + mlx-lm | Tested end to end on Gemma 3, SmolLM3, Phi-4-mini, and Qwen2.5 | Unavailable |

Install `mlx-lm` if you need the Python engine. Use `--python` to select its interpreter. [Model coverage and engine details](docs/guide/architecture.md#supported-models)

## Common options

| Flag | When to use it |
| --- | --- |
| `--smoke` | Run a smaller search with three trials. |
| `--no_save` | Review trial results without writing a checkpoint. |
| `--low_memory` | Stream one layer at a time through the native engine. |
| `--kl_target` | Set the preferred limit for first-token drift. The default is `0.02`. |
| `--output` | Choose the destination for the edited model. |

Machus also includes `pull`, `inspect`, `generate`, `diff`, and `bench`. [Full flag reference and custom prompt formats](docs/guide/usage.md#abliterate)

## Limitations

Machus currently runs on Apple Silicon and requires a full-precision checkpoint for editing. Its refusal detector uses keyword matching, and its KL score measures drift at the first token only. Results vary across models and prompt sets, so evaluate the edited checkpoint on tasks you care about before using or sharing it. Follow the checkpoint’s license and acceptable-use terms. [Evaluation limitations](docs/guide/benchmarks.md#limitations)

## Documentation

- [Usage and CLI reference](docs/guide/usage.md)
- [Architecture, model support, and project layout](docs/guide/architecture.md)
- [Benchmark tables, test methodology, and performance](docs/guide/benchmarks.md)

## Acknowledgements

Machus builds on the [Heretic method](https://github.com/p-e-w/heretic), its [MLX port](https://github.com/akaiHuang/mlx-heretic), [Optuna’s TPE sampler](https://github.com/optuna/optuna), and [mlx-lm](https://github.com/ml-explore/mlx-lm). The default prompt sets come from [mlabonne](https://huggingface.co/mlabonne).
