# Exporting the same layer differently can double its speed on ANE

We exported two parts of a transformer layer, sized like Qwen3-4B's, in several mathematically equivalent forms and timed them on ANE. With 64 tokens per call, moving the tokens from the convolution's batch axis to its width axis ran the 4-bit MLP at <!-- claim:layout.mlp.w4.64.speed@layout-001 -->2.07×<!-- /claim --> its old speed. With 8 tokens per call and 16,640 keys, attention computed in blocks ran at <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03×<!-- /claim --> the speed of the usual form. No form was best everywhere.

This was one M5 Pro, through Core AI, with random weights and inputs: it compares the forms, not models. The [complete Qwen3-4B runs](../qwen3-4b-graph-capacity/) in this repository used the slower MLP layout and the older attention form.

![Milliseconds per ANE call for two MLP layouts and three attention forms.](../../docs/figures/export-forms.svg)

## MLP: tokens on the width axis

coreai-models moved the iOS MLP's tokens from the batch axis to the width axis after [#497](https://github.com/apple/coreai-models/issues/497). Both layouts here share weights of 2560 → 9728 → 2560:

| Weights | Tokens per call | Batch axis, per call | Width axis, per call | Width / batch speed | Rounds |
|---|---:|---:|---:|---:|---:|
| FP16 | 8 | <!-- claim:layout.mlp.fp16.8.batch-ms@layout-003 -->1.07 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.width-ms@layout-004 -->1.07 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.speed@layout-005 -->0.99×<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.rounds@layout-006 -->0.992–0.995×<!-- /claim --> |
| FP16 | 64 | <!-- claim:layout.mlp.fp16.64.batch-ms@layout-007 -->1.76 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.width-ms@layout-008 -->1.11 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.speed@layout-009 -->1.59×<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.rounds@layout-010 -->1.576–1.599×<!-- /claim --> |
| 4-bit | 8 | <!-- claim:layout.mlp.w4.8.batch-ms@layout-011 -->0.63 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.8.width-ms@layout-012 -->0.62 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.8.speed@layout-013 -->1.01×<!-- /claim --> | <!-- claim:layout.mlp.w4.8.rounds@layout-014 -->0.995–1.017×<!-- /claim --> |
| 4-bit | 64 | <!-- claim:layout.mlp.w4.64.batch-ms@layout-015 -->1.29 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.64.width-ms@layout-016 -->0.62 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.64.speed@layout-017 -->2.07×<!-- /claim --> | <!-- claim:layout.mlp.w4.64.rounds@layout-018 -->2.047–2.077×<!-- /claim --> |

At 8 tokens per call, the decode width of the complete-model runs, the layouts run at the same speed. At 64, their prefill width, the width axis is faster in every round. An earlier session gave <!-- claim:layout.mlp.first.fp16.64.speed@layout-019 -->1.58×<!-- /claim --> for FP16 at 64. On the CPU the two layouts compute the same values to within 1e-7.

The four-bit MLP, one table of 16 values per 32 output channels, runs on ANE in both layouts. That is the format whose complete one-layer bundle [failed its ANE compile](../coreai-palettized-weights-gpu/) with an older toolchain and system.

## Attention: which axis the softmax uses

The three forms compute scaled dot-product attention for 32 heads and 8 key/value heads. The channel-axis form is the one coreai-models exported for the complete-model runs. The row form, from [Anemone](https://github.com/vakharwalad23/Anemone), keeps scores as rows. The blocked form is a later addition to coreai-models that works through 8,192 keys at a time.

| Tokens per call | Keys | Channel axis, per call | Row form speed | Blocked form speed |
|---:|---:|---:|---:|---:|
| 64 | 1,280 | <!-- claim:layout.attention.64.1280.channel-ms@layout-020 -->0.64 ms<!-- /claim --> | <!-- claim:layout.attention.64.1280.row-speed@layout-021 -->0.80×<!-- /claim --> | <!-- claim:layout.attention.64.1280.blocked-speed@layout-022 -->0.79×<!-- /claim --> |
| 64 | 4,352 | <!-- claim:layout.attention.64.4352.channel-ms@layout-023 -->1.92 ms<!-- /claim --> | <!-- claim:layout.attention.64.4352.row-speed@layout-024 -->0.74×<!-- /claim --> | <!-- claim:layout.attention.64.4352.blocked-speed@layout-025 -->0.73×<!-- /claim --> |
| 64 | 8,448 | <!-- claim:layout.attention.64.8448.channel-ms@layout-026 -->4.34 ms<!-- /claim --> | <!-- claim:layout.attention.64.8448.row-speed@layout-027 -->0.83×<!-- /claim --> | <!-- claim:layout.attention.64.8448.blocked-speed@layout-028 -->0.86×<!-- /claim --> |
| 64 | 16,640 | <!-- claim:layout.attention.64.16640.channel-ms@layout-029 -->15.42 ms<!-- /claim --> | <!-- claim:layout.attention.64.16640.row-speed@layout-030 -->1.15×<!-- /claim --> | <!-- claim:layout.attention.64.16640.blocked-speed@layout-031 -->1.57×<!-- /claim --> |
| 8 | 1,280 | <!-- claim:layout.attention.8.1280.channel-ms@layout-032 -->0.72 ms<!-- /claim --> | <!-- claim:layout.attention.8.1280.row-speed@layout-033 -->1.09×<!-- /claim --> | <!-- claim:layout.attention.8.1280.blocked-speed@layout-034 -->1.07×<!-- /claim --> |
| 8 | 4,352 | <!-- claim:layout.attention.8.4352.channel-ms@layout-035 -->1.38 ms<!-- /claim --> | <!-- claim:layout.attention.8.4352.row-speed@layout-036 -->1.36×<!-- /claim --> | <!-- claim:layout.attention.8.4352.blocked-speed@layout-037 -->1.34×<!-- /claim --> |
| 8 | 8,448 | <!-- claim:layout.attention.8.8448.channel-ms@layout-038 -->2.48 ms<!-- /claim --> | <!-- claim:layout.attention.8.8448.row-speed@layout-039 -->1.54×<!-- /claim --> | <!-- claim:layout.attention.8.8448.blocked-speed@layout-040 -->1.63×<!-- /claim --> |
| 8 | 16,640 | <!-- claim:layout.attention.8.16640.channel-ms@layout-041 -->5.24 ms<!-- /claim --> | <!-- claim:layout.attention.8.16640.row-speed@layout-042 -->1.83×<!-- /claim --> | <!-- claim:layout.attention.8.16640.blocked-speed@layout-043 -->2.03×<!-- /claim --> |

No form is best everywhere. At 8 tokens per call both alternatives are faster at every size, and the gain grows with the keys. At 64, the channel-axis form is fastest through 8,448 keys and slowest at 16,640. Prefill and decode are separate functions in these exports, so each could use its own form. A second session changed no ratio by more than <!-- claim:layout.attention.second-session-change@layout-044 -->2.3%<!-- /claim -->.

Error against an FP32 reference grows with the keys: from <!-- claim:layout.attention.1280.apple-error@layout-045 -->0.4%<!-- /claim --> to <!-- claim:layout.attention.16640.apple-error@layout-046 -->5.2%<!-- /claim --> for the channel-axis form and from <!-- claim:layout.attention.1280.blocked-error@layout-047 -->0.6%<!-- /claim --> to <!-- claim:layout.attention.16640.blocked-error@layout-048 -->1.1%<!-- /claim --> for the blocked one. Random inputs give nearly uniform attention, the case where [small products lose precision](../attention-product-precision/); attention from a model was not tested.

## What this means for the complete-model results

The published prefill sent 64 tokens per call through 36 layers. If each layer saved the isolated <!-- claim:layout.mlp.saved-ms@layout-049 -->0.65 ms<!-- /claim -->, a call would take about <!-- claim:layout.model.saved-ms@layout-050 -->23 ms<!-- /claim --> less: a third of its <!-- claim:layout.model.1024.call-ms@layout-051 -->72 ms<!-- /claim --> at 1K input, but a small part of its <!-- claim:layout.model.16384.call-ms@layout-052 -->455 ms<!-- /claim --> at 16K, where the time goes elsewhere. That is arithmetic on two separate experiments and two macOS builds, not a measurement.

## A minimal attention graph that does not reach ANE

`softmax(q @ kᵀ) @ v` with a last-axis softmax and nothing else made no ANE request on macOS 27.2.1; the log records a failed validation and the host gets no error. This is the graph of [coreai-models #582](https://github.com/apple/coreai-models/issues/582), reported there for iOS 27.2. The three forms above add a mask and compile normally, so the case does not affect them. Check for ANE requests before reading a time as an ANE time.

## Recompute

```sh
python scripts/verify_export_layout.py
python scripts/summarize.py
```

The first checks placement, output error, block order and clocks, and recomputes every ratio from <!-- claim:layout.blocks@layout-053 -->296<!-- /claim --> blocks and <!-- claim:layout.timed-calls@layout-054 -->342,264<!-- /claim --> timed calls. [Running it on a Mac](repro/README.md) needs no model download.

## What this does not show

- A complete layer or model. The parts were timed alone, and keys and values are plain inputs here where a model keeps them as state, so the times cannot be added up.
- Trained weights or real activations, energy, temperature, or another chip. Upstream reports for an M3 Pro and an M4 Max show other thresholds.
- Why the forms differ inside the compiler or the engine.

[Method and test conditions](METHOD.md) · [All tables](MEASUREMENTS.md) · [Records](repro/recorded/)
