# Core ML and Core AI run at about the same speed, except with a 4-bit palette

With the same weights on ANE, Core ML ran FP16 at <!-- claim:g7.ml-over-ai.fp16.speed@g7-110 -->0.979–0.998×<!-- /claim --> Core AI's speed, and 8-bit at <!-- claim:g7.ml-over-ai.w8a8.speed@g7-111 -->0.962–0.967×<!-- /claim -->. With 4-bit weights saved as a palette (a lookup table), it reached only <!-- claim:g7.ml-over-ai.four-bit.speed@g7-112 -->0.065–0.280×<!-- /claim -->, slower than its own FP16. [Saving them as direct INT4](../coreml-direct-int4/) avoids most of that loss.

We asked this because 8-bit activations had not sped up a 4-bit model in our earlier Core AI tests, and the runtime might have been the reason. It was not. We took the first gate projection (2560 → 10240) and the first MLP of [Gemma 4 E4B mobile QAT](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-ct) (revision `3624117c`), with the checkpoint's own 4-bit codes and per-channel scales, and built each in four formats with both coremltools and coreai-torch. Each call handled <!-- claim:g7.gate.positions-64@g7-001 -->64<!-- /claim --> or <!-- claim:g7.gate.positions-1024@g7-002 -->1024<!-- /claim --> positions of random, normalized input, not text. Every configuration that passed its checks ran for 120 s in each of <!-- claim:g7.rounds@g7-003 -->3<!-- /claim --> new processes.

## FP16 and 8-bit run at similar speeds

At 1024 positions per call, median of three runs:

| Part | Format | Core ML positions/s | Core AI positions/s |
|---|---|---:|---:|
| Gate | FP16 decoded from the codes | <!-- claim:g7.rate.gate.1024.coreml.fp16@g7-004 -->253,802<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.fp16@g7-005 -->258,787<!-- /claim --> |
| Gate | W8A8, the same codes stored as INT8 | <!-- claim:g7.rate.gate.1024.coreml.w8a8@g7-006 -->452,439<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.w8a8@g7-007 -->468,405<!-- /claim --> |
| Gate | W4A16, four-bit indices into an INT8 palette | <!-- claim:g7.rate.gate.1024.coreml.w4a16@g7-008 -->24,569<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.w4a16@g7-009 -->379,220<!-- /claim --> |
| Gate | A8W4, the W4A16 weights with the W8A8 activation QDQ | <!-- claim:g7.rate.gate.1024.coreml.a8w4@g7-010 -->47,980<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.a8w4@g7-011 -->515,465<!-- /claim --> |
| MLP | FP16 decoded from the codes | <!-- claim:g7.rate.mlp.1024.coreml.fp16@g7-012 -->35,448<!-- /claim --> | <!-- claim:g7.rate.mlp.1024.coreai.fp16@g7-013 -->35,549<!-- /claim --> |
| MLP | W4A16 | <!-- claim:g7.rate.mlp.1024.coreml.w4a16@g7-014 -->8,218<!-- /claim --> | <!-- claim:g7.rate.mlp.1024.coreai.w4a16@g7-015 -->112,847<!-- /claim --> |

Over both parts and both call sizes, Core ML ran FP16 at <!-- claim:g7.ml-over-ai.fp16.speed@g7-016 -->0.979–0.998×<!-- /claim --> Core AI's speed and the gate's W8A8 at <!-- claim:g7.ml-over-ai.w8a8.speed@g7-017 -->0.962–0.967×<!-- /claim -->, with byte-identical outputs. The 4-bit graphs are the exception: Core ML ran W4A16 at <!-- claim:g7.ml-over-ai.w4a16.speed@g7-018 -->0.065–0.280×<!-- /claim --> and A8W4 at <!-- claim:g7.ml-over-ai.a8w4.speed@g7-019 -->0.093–0.273×<!-- /claim -->. The gap is widest at 1024 positions. [Every configuration](MEASUREMENTS.md)

So using Core AI instead of Core ML was not the reason that 8-bit activations had not helped earlier. For these weights, Core AI is the faster of the two in 4-bit, and its gate [does speed up with 8-bit activations at 1024 positions](../quantized-speedup-conditions/#positions-per-call-on-a-real-projection).

## Core ML's 4-bit palette is slower than its own FP16

In the saved Core ML graph, `constexpr_blockwise_shift_scale` multiplies the INT8 palette, −8…7, by one FP16 scale per output channel. `constexpr_lut_to_dense` then looks up each 4-bit index in the scaled palette. Core ML ran W4A16 at <!-- claim:g7.coreml.w4a16-over-fp16@g7-020 -->0.097–0.445×<!-- /claim --> the speed of its own FP16, while Core AI ran W4A16 at <!-- claim:g7.coreai.w4a16-over-fp16@g7-021 -->1.465–3.175×<!-- /claim --> the speed of its FP16.

Both 4-bit graphs give correct outputs, Core ML prefers ANE for every operation, and every checked call makes one ANE request. Core ML's W4A16 output is byte-identical to its FP16 output. For the 1024-position gate, the ANE counter reads <!-- claim:g7.ane-power.gate.1024.coreml.w4a16@g7-022 -->2.9 W<!-- /claim --> for Core ML's W4A16, <!-- claim:g7.ane-power.gate.1024.coreai.w4a16@g7-023 -->12.4 W<!-- /claim --> for Core AI's, and <!-- claim:g7.ane-power.gate.1024.coreml.fp16@g7-024 -->9.1 W<!-- /claim --> for Core ML's FP16. The CPU stays below 0.4 W and the GPU near zero, so the extra time is not spent there. We do not know where it goes.

**Corrected 2026-09-15.** This page first said that the lookup comes before the scaling, as in the code that builds the graph. In the saved graph, the scaling comes first.

## A8 graphs of the full MLP fail in both runtimes

All <!-- claim:g7.mlp.a8.configs@g7-025 -->8<!-- /claim --> MLP configurations with 8-bit activations (W8A8 and A8W4) are <!-- claim:g7.mlp.a8.l2@g7-026 -->338–339%<!-- /claim --> off on ordinary rows. Our limit was 5%, so <!-- claim:g7.mlp.a8.admitted@g7-027 -->0<!-- /claim --> were timed. The W8A8 outputs are byte-identical in Core ML and Core AI. This looks like [the multiply that uses the wrong scale](../coreai-qdq-multiply-scale/), which Core ML also shows on ANE: clamping the product removes most of the error. We tried that in <!-- claim:g7.mlp.clamp.configs@g7-108 -->4<!-- /claim --> configurations at <!-- claim:g7.mlp.clamp.positions@g7-109 -->64<!-- /claim --> positions, with W8A8 and A8W4 in both runtimes. It leaves <!-- claim:g7.mlp.clamp.l2@g7-028 -->5.6–5.8%<!-- /claim -->, still above the limit. We have not explained the rest, or compared these outputs with the wrong-scale rule value by value.

## The synthetic chain through Core ML

On the 128-layer synthetic chain, Core ML ran W8A8 at <!-- claim:g7.synthetic.w8a8-over-fp16@g7-029 -->1.88×<!-- /claim --> the speed of its FP16, much like [Core AI and Core ML in the main test](../../docs/MEASUREMENTS.md#128-layer-positive-controls). Its 128-layer A8W4 was too far off to time (relative L2 <!-- claim:g7.synthetic.a8w4.l2@g7-030 -->0.794<!-- /claim -->), although two layers were correct, and so were 128 layers through Core AI. We have not found out why.

## Energy

Faster graphs also used less energy per position. For the 1024-position gate, Core ML's W4A16 used <!-- claim:g7.coreml.gate.1024.w4a16-over-fp16.energy@g7-031 -->3.311–3.335×<!-- /claim --> the energy of its FP16. In Core AI, A8W4 used <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.energy@g7-032 -->0.642–0.647×<!-- /claim --> the energy of W4A16. This is the sum of the CPU, GPU and ANE software counters over each 120 s block. Each block had to pass its own checks, and idle power is not subtracted.

## Reproduce

```sh
python scripts/verify_g7.py
```

This repeats the checks on the recorded outputs, recomputes the speed and energy of every block, and compares both with what the run recorded. Running it again on a device needs the checkpoint, and files that are not published.

## What this does not show

- **Other ways to save 4-bit weights in Core ML.** We tested only one here, and another may run at Core AI's speed.
  **Updated 2026-09-16.** A later test did: [direct INT4 runs at <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-056 -->0.952–0.985×<!-- /claim --> Core AI's 4-bit speed, while an FP16 palette scaled in advance is as slow as the INT8 palette](../coreml-direct-int4/).
- **A model.** We ran one gate and one MLP on synthetic inputs, without attention, KV cache, text or a check of quality.
- **Time on ANE alone.** Speed is the positions completed divided by the time that passed, including the program's waiting. We know ANE was used from the compute plan and the request counts, not from a trace of each operation. This does not show that ANE computes in physical INT8.
- **Other machines or versions.** M5 Pro, macOS 27.0 (26A428), coremltools 9.0, coreai-torch 0.4.1, coreai-core 1.0.0b2.

## Evidence

- [g7-coreml-coreai](../../results/historical/g7-coreml-coreai/) — every configuration with its checks, <!-- claim:g7.blocks@g7-033 -->78<!-- /claim --> blocks, <!-- claim:g7.calls@g7-034 -->9,237,033<!-- /claim --> calls, and <!-- claim:g7.power-samples@g7-035 -->12,353<!-- /claim --> power samples in <!-- claim:g7.captures@g7-036 -->17<!-- /claim --> recordings
- [verify_g7.py](../../scripts/verify_g7.py) · [the importer](../../results/historical/import_g7.py) · [PROVENANCE.md](../../docs/PROVENANCE.md#two-runtime-comparison-and-the-core-ml-qdq-probe)
