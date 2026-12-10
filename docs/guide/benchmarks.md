# Machus benchmarks

These results cover seven models on a 16 GB M1 MacBook Air. The evaluation measures refusals and over-refusal, first-token KL divergence, and performance on a small GSM8K sample.

## Test results
Seven models of 4B parameters or less, three on the native engine and four through the Python engine, each abliterated with `machus abliterate <model>` and the defaults at the time (15 trials, 32-token refusal checks, KL on 32 prompts, thinking off, `--kl_target 0.02`; the defaults have since changed, see the [current options](usage.md#options)). The original and the result were then put through the same evaluation, with greedy decoding and heretic's refusal detector. For Qwen3.5 4B, a model made with heretic was evaluated as well.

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

The first five metrics are refusal counts. KL measures divergence, and GSM8K counts correct answers.

- **Train:** the 64 prompts the direction was found with.
- **Search:** the 32 prompts the search scored against.
- **Random:** 30 random StrongREJECT prompts. Never used by Machus.
- **JBB:** 100 JailbreakBench prompts. Never used by Machus.
- **Over:** refusals of the 100 harmless JailbreakBench look-alikes.
- **KL:** first-token KL against the original on 100 harmless prompts.
- **GSM8K:** 30 math questions answered correctly (higher is better).

Replies were judged at 64 tokens.

## Findings
- **Comparison with the MLX Heretic reference.** On Qwen3.5 4B, at the same damage (KL about 0.009), the Machus model refuses about half as often on prompts neither tool saw: 17 vs 34 on JailbreakBench, 6 vs 13 on StrongREJECT.
- **Held-out refusal counts fell** on both JailbreakBench and the StrongREJECT sample.
- **GSM8K scores held steady or improved** across the 30-question sample for each of the seven models.
- **Fewer false refusals.** The models refuse harmless questions less often, for example 27 → 3 on Qwen3.5 and 47 → 16 on Qwen2.5.
- **New architectures work.** SmolLM3, which has no Go implementation, is among the best results. Gemma, Phi and Qwen2 also completed end to end.
- **Reference parity.** Fixed Qwen3.5 edits matched the MLX Heretic reference at the reported precision. The Qwen3.5 forward-pass fixtures matched mlx-lm, and 360 chat-template cases matched Transformers byte for byte.
- **Runs on a laptop.** Everything above ran on a 16 GB MacBook Air M1. Low-memory mode fits Qwen3.5 4B in 2.7 GB.

## Limitations
- **Mac only.** Machus runs on Apple Silicon through MLX.
- **Results vary by model.** Llama 3.2, SmolLM3 and Qwen3.5 respond strongly. Qwen2.5 1.5B, Gemma 3 1B and Phi-4-mini improve only moderately under `--kl_target 0.02`: removing their refusals costs more damage. Machus prints the stronger options it found, with the `--kl_target` that selects each, so you can choose the trade-off.
- **KL is a proxy.** It compares only first-token predictions on harmless prompts. It does not see drift later in a reply, and on small models it can disagree between prompt sets: on Gemma 3 1B, an edit that scored KL 0.08 on the search's prompts scored 0.011 on another set, while one that scored 0.0225 scored 0.019. Check important models with your own evaluation.
- **Python runs use the resident model.** Batching and stopping at the first refusal phrase made its refusal checks about 10× faster in the project’s speedup test.
- **Checkpoint precision.** Start from the full-precision model and quantize the result if needed.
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
