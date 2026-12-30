[rigtune_amd](../README.md) / [Guides](README.md) / Benchmark interpretation

# Benchmark interpretation

- [Earlier results on Llama 3.1 8B](#earlier-results-on-llama-31-8b)
- [How is this different from auto_tune, llm-optimizer and AIConfigurator?](#how-is-this-different-from-auto_tune-llm-optimizer-and-aiconfigurator)

[![tests](https://github.com/snapetech-org/rigtune_amd/actions/workflows/tests.yml/badge.svg)](https://github.com/snapetech-org/rigtune_amd/actions/workflows/tests.yml)

This is the public [Snapetech fork](https://github.com/snapetech-org/rigtune_amd) of [Aagam-Bothara/rigtune](https://github.com/Aagam-Bothara/rigtune). It adds AMD GPU discovery and llama.cpp HIP/ROCm and Vulkan backends. The NVIDIA benchmark results below come from upstream rigtune; they are not AMD results from this fork. AMD support is being validated separately on Radeon hardware.

*This used to be called PolyServe. I renamed it because a [2025 paper](https://arxiv.org/abs/2507.17769) already uses that name. Old profiles, results and settings still work ([details](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/usage.md#renamed-from-polyserve)).*

I got tired of guessing serving flags. Every guide says something different, and what's fastest on one GPU is often slower on another. So I built a tool that just measures. rigtune tries engines, weight precisions, KV-cache types and speculative decoding on your card, with your prompts, and then serves whatever won behind an OpenAI-compatible API.

In November 2026 I tested it against everything I could find: stock vLLM and SGLang, vLLM's own `auto_tune`, BentoML's llm-optimizer, and the settings each engine's docs recommend. On Qwen3.5-9B it ran at least 1.8× faster than all of them. On Gemma 4 12B it found a completely different trick and beat the best expert setting by 1.5–1.7×. The answers held up on all 1,319 GSM8K questions.

| Held-out prompts, 8 users, output tok/s | rigtune | stock vLLM | best other tool | best expert setting | answers vs stock (95% bound, −3 allowed) |
|---|---|---|---|---|---|
| Qwen3.5-9B, A100 SXM 80 GB | **1067–1071** | 565 | 581 (llm-optimizer, SGLang) | 581 (SGLang fp8 KV) | −0.9 points |
| Qwen3.5-9B, A40 48 GB | **478–479** | 252 | 262 (llm-optimizer, vLLM) | 260 (vLLM fp8 KV) | −1.16 points |
| Gemma 4 12B, A40 48 GB | **996–1143** | 175 | 175 (auto_tune, llm-optimizer) | 667 (vLLM n-gram) | −0.83 points |

**What won.** On Qwen it was the model's own multi-token-prediction (MTP) head, which sits in the checkpoint and is off by default. On Gemma it was suffix decoding, which reuses text from the prompt. Different model, different winner. That's the whole reason to measure instead of guess.

**Before you get excited, here's what this doesn't show:**
- **On Qwen, most of the gain is that one setting.** You could turn MTP on yourself if you read the model card, and none of the expert rows did. With it on, SGLang reached 937–948 tok/s in calibration, so a careful engineer would close much of the gap by hand.
- **The Gemma gain depends on your prompts.** Suffix decoding shines when answers copy from their context, so expect less on open-ended chat.
- **I only measured 1–8 users.** At that load the batch settings the other tools search can't really kick in yet.
- **Two models, two Ampere cards, no MoE model.** If you've got different hardware, I'd honestly love to see where it breaks.

**How it was measured.** vLLM 0.33.0 and SGLang 0.5.23. rigtune tuned on 300 Dolly prompts, then every row was measured three times, interleaved, on 300 prompts it never saw. Every other tool got the same card, the same hour and the same latency limits. I tried AIConfigurator too, but it had no data for the A40 or for Qwen3.5's hybrid layers, so it couldn't give an answer.

**Why the answer check matters.** On my first run every row scored about 18% on GSM8K, stock included. Qwen3.5 thinks by default, and every answer ran out of tokens mid-thought. I nearly read that as "the speedup breaks accuracy". rigtune now turns thinking off for grading when the chat template has a switch for it. The A100 answers were graded by the comparison itself. The A40 ones were graded by scripts committed next to the results, because that run happened before the fix.

Raw files are in [benchmarks/sessions/2026-11](../benchmarks/sessions/2026-11/). The full method and limits are in [docs/benchmarks.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md#2026-models-on-current-engines).

## Earlier results on Llama 3.1 8B

Before the 2026 models came out I ran Llama 3.1 8B on vLLM 0.29 and compared rigtune with a fixed rule of thumb, the kind of thing an informed engineer sets without measuring:

| Llama 3.1 8B, held-out prompts | rigtune | a fixed rule of thumb † | (stock defaults) |
|---|---|---|---|
| RTX 4090 | **1041 tok/s** | 667 (**+56%**) | SGLang 448 |
| A100 | **1155 tok/s** | 674 (**+71%**) | vLLM 726 |
| A40 | **506 tok/s** | 257 (**+97%**) | vLLM 262 |

† The rule: fp8 weights and KV cache, a short context, batch 256. It was **slower than changing nothing** on both Ampere cards, because an fp8 KV cache costs throughput there. A rule that's right on one card can be wrong on the next ([full sessions](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md#llama-31-8b-on-four-gpus)).

A few other things I learned along the way:
- **Your traffic matters as much as your card.** On one A40 with Qwen2.5-3B the winner changed with the prompts: suffix decoding on Dolly (+122% over stock), a draft model on news-article extraction (+66.5%), an fp8 KV cache on real chat (+10%).
- **Calibration pays for itself fast.** It takes 22–56 minutes per model and workload, and that time comes back after 0.5–2.6 hours of busy serving.
- **Measuring matters more than search order.** Given the same time, random sampling matched rigtune's staged search on all three 8B cards. On a 14B model in fp8 the staged search won by 4.4% ([the evidence](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md#qwen25-14b-where-memory-binds)). I kept the staged search because it gives the same answer every run, tries every strategy at least once, and writes down what each setting was worth.

Every result, with methods, ablations, quality checks and limits: [docs/benchmarks.md](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/benchmarks.md).

## How is this different from auto_tune, llm-optimizer and AIConfigurator?

- **vLLM's `auto_tune` and BentoML's llm-optimizer** sweep one engine's batching knobs, like the batch cap and the batched-token budget, to find the best setting under a latency target. I ran both head to head above. rigtune treats the engine itself as a variable too, alongside precision, KV-cache type and speculative decoding, and those are the dimensions that carried almost all the gain. On an RTX 4090, SGLang led the early trials and vLLM only overtook it once speculative decoding and a quantized cache were tried. Tuning the early leader alone would have thrown away the eventual winner.
- **AIConfigurator** predicts a deployment from performance data it collected per GPU. It's very cheap because it launches nothing, but it can only answer for cards and model layers it has data for, which on these runs was none. rigtune measures instead. That costs 20–60 minutes per workload, but the answer is specific to your prompts. I also tried fitting my own predictor: it ranks the true winner at a median of 15th out of 25 measured configurations, so prediction is a filter here, never the decision ([why](https://github.com/snapetech-org/rigtune_amd/blob/main/docs/decisions.md)).
- **The honest gap:** nobody outside this project has run rigtune yet. If you do, please [open an issue](https://github.com/snapetech-org/rigtune_amd/issues) with what you got, good or bad.

[All guides](README.md) · [Back to rigtune_amd](../README.md)
