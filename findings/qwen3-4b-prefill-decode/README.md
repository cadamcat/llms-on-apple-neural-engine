# Qwen3-4B with only three ANE graph sizes: long prompts cost far more

This is our earlier complete-model run, with ANE graphs for 256, 2K and 32K tokens only. The GPU was faster at every prompt length. ANE read prompts of <!-- claim:g3.short-contexts@g3-028 -->500–2K<!-- /claim --> tokens for <!-- claim:g3.short-prefill-energy-x@g3-029 -->0.70–0.75×<!-- /claim --> the GPU's energy, but longer ones needed the 32K graph and took <!-- claim:g3.long-prefill-energy-ratio@g3-030 -->2.08–2.43×<!-- /claim -->. A [later run](../qwen3-4b-graph-capacity/) gave ANE a graph that fits each prompt and removed most of that cost.

Both sides ran the complete model in FP16 through Core AI on one M5 Pro, with the same input tokens and a fixed KV capacity.

**Note, 2026-12-22.** These ANE graphs came from the same coreai-models revision as the later run, and [other ways to export two of their parts](../ane-export-layout/) can be faster: at the prefill width, another MLP layout ran at <!-- claim:layout.mlp.fp16.64.speed@layout-001 -->1.59×<!-- /claim --> the speed. The complete model has not been remeasured.

![Warmed prefill and decode speed.](../../docs/figures/g3-speed.svg)

With a <!-- claim:g3.n.1024@g3-001 -->1K<!-- /claim --> prompt, ANE reads <!-- claim:g3.prefill.1024.ane-rate@g3-002 -->832.4 token/s<!-- /claim --> and the GPU <!-- claim:g3.prefill.1024.gpu-rate@g3-004 -->3,235.9 token/s<!-- /claim -->. After it, ANE generates <!-- claim:g3.decode.1024.ane-rate@g3-005 -->13.9 token/s<!-- /claim --> and the GPU <!-- claim:g3.decode.1024.gpu-rate@g3-006 -->30.0 token/s<!-- /claim -->. Speed and energy come from the same warmed-up runs.

![Projection FLOP/s and modelled weight/KV reads, below the ANE graph change.](../../docs/figures/g3-implied.svg)

We can turn these speeds into an estimate of the work done. Each prompt token passes through <!-- claim:g3.projection-parameters@g3-012 -->3.63 billion<!-- /claim --> projection weights, so at <!-- claim:g3.n.1024@g3-014 -->1K<!-- /claim --> ANE does <!-- claim:g3.prefill.1024.ane-tflops@g3-013 -->6.0 TFLOP/s<!-- /claim --> and the GPU <!-- claim:g3.prefill.1024.gpu-tflops@g3-015 -->23.5 TFLOP/s<!-- /claim -->. ANE stays at <!-- claim:g3.short-prefill-ane-tflops@g3-016 -->5.9–6.4 TFLOP/s<!-- /claim --> for prompts of <!-- claim:g3.short-contexts@g3-017 -->500–2K<!-- /claim -->. For each generated token, the model reads its <!-- claim:g3.weight-bytes@g3-018 -->8.04 GB<!-- /claim --> of FP16 weights and the KV cache once, which makes <!-- claim:g3.decode.1024.ane-bandwidth@g3-019 -->115 GB/s<!-- /claim --> on ANE and <!-- claim:g3.decode.1024.gpu-bandwidth@g3-020 -->249 GB/s<!-- /claim --> on the GPU. The GPU stays near that rate up to <!-- claim:g3.n.8192@g3-021 -->8K<!-- /claim -->. That suggests memory bandwidth limits it, but does not prove it. ANE may be held back by its own memory access, by fixed work in the graph or by work outside it; we have not separated these. The estimates leave out writing the new token and the unused part of the graph, and no hardware counter or memory traffic was measured.

![Component energy per token, with timing bounds.](../../docs/figures/g3-energy.svg)

Reading a prompt of <!-- claim:g3.short-contexts@g3-008 -->500–2K<!-- /claim --> took ANE <!-- claim:g3.short-prefill-energy-x@g3-007 -->0.70–0.75×<!-- /claim --> the GPU's energy, and <!-- claim:g3.long-prefill-energy-ratio@g3-009 -->2.08–2.43×<!-- /claim --> at <!-- claim:g3.long-contexts@g3-010 -->4K–16K<!-- /claim -->. This is the sum of the CPU, GPU and ANE software counters while the work ran, including the rest of the system and idle power. Loading, warmup and pauses are not included. We do not know how accurate the counters are; the [conditions](METHOD.md#test-conditions-and-limits) describe the timing uncertainty and the different starting temperatures.

## Why long prompts cost so much

ANE had graphs for <!-- claim:g3.graph-contexts@g3-011 -->256 / 2K / 32K<!-- /claim --> tokens. A prompt can still fit the smaller graph when the next generated token no longer does, so generation slows down at a shorter prompt than reading does. From <!-- claim:g3.n.2048@g3-025 -->2K<!-- /claim --> to <!-- claim:g3.n.4096@g3-026 -->4K<!-- /claim -->, ANE's prompt speed drops by a factor of <!-- claim:g3.prefill-drop@g3-027 -->9.6×<!-- /claim -->.

If the <!-- claim:g3.largest-graph@g3-022 -->32K<!-- /claim --> graph always works through all its keys, attention costs <!-- claim:g3.attention-flops-largest-graph@g3-023 -->19.3 GFLOP/token<!-- /claim -->, against <!-- claim:g3.projection-flops@g3-024 -->7.27 GFLOP/token<!-- /claim --> for the projections. That is an estimate for one graph. A request uses several, and unused keys may be skipped, so it does not tell us how much of the drop comes from the graph's size. The recorded graph events show which graph each request used.

**(2026-09-13)** The [later run](../qwen3-4b-graph-capacity/) tested this with a graph fitted to each prompt. Most of the slowdown and the extra energy went away, and the GPU was still faster.

## Recompute

```sh
python scripts/verify_g3.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

These read the recorded requests and power samples. They load no model and need no device. The [records](../../results/historical/g3-qwen3-4b/) include the prompts, per-token times, KV and graph events and the power data. The original logits and compiled models are not in the repository, so you cannot repeat the output checks from it.

[Exact measurements](MEASUREMENTS.md) · [Full article](../../articles/05-qwen3-4b-prefill-decode-energy.md) · [Methods](METHOD.md#procedure).
