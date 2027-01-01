# Exporting the same layer differently can double its speed on ANE

We exported two parts of a transformer layer, sized like Qwen3-4B's, in several mathematically equivalent forms and timed them on ANE. With 64 tokens per call, moving the tokens from the convolution's batch axis to its width axis ran the 4-bit MLP at <!-- claim:layout.mlp.w4.64.speed@layout-001 -->2.07×<!-- /claim --> its old speed. With 8 tokens per call and 16,640 keys, attention computed in blocks ran at <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03×<!-- /claim --> the speed of the usual form. No form was best everywhere.

This was one M5 Pro, through Core AI, with random weights and inputs: it compares the forms, not models. The [complete Qwen3-4B runs](../qwen3-4b-graph-capacity/) in this repository used the slower MLP layout and the older attention form.

![Milliseconds per ANE call for two MLP layouts and three attention forms.](../../docs/figures/export-forms.svg)

## MLP: tokens on the width axis

coreai-models moved the iOS MLP's tokens from the batch axis to the width axis after [#497](https://github.com/apple/coreai-models/issues/497). Both layouts here share weights of 2560 → 9728 → 2560:

| Weights | Tokens per call | Batch axis, per call | Width axis, per call | Width-axis speed / batch-axis speed | Range over repeats |
|---|---:|---:|---:|---:|---:|
| FP16 | 8 | <!-- claim:layout.mlp.fp16.8.batch-ms@layout-003 -->1.07 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.width-ms@layout-004 -->1.07 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.speed@layout-005 -->0.99×<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.rounds@layout-006 -->0.992–0.995×<!-- /claim --> |
| FP16 | 64 | <!-- claim:layout.mlp.fp16.64.batch-ms@layout-007 -->1.76 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.width-ms@layout-008 -->1.11 ms<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.speed@layout-009 -->1.59×<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.rounds@layout-010 -->1.576–1.599×<!-- /claim --> |
| 4-bit | 8 | <!-- claim:layout.mlp.w4.8.batch-ms@layout-011 -->0.63 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.8.width-ms@layout-012 -->0.62 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.8.speed@layout-013 -->1.01×<!-- /claim --> | <!-- claim:layout.mlp.w4.8.rounds@layout-014 -->0.995–1.017×<!-- /claim --> |
| 4-bit | 64 | <!-- claim:layout.mlp.w4.64.batch-ms@layout-015 -->1.29 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.64.width-ms@layout-016 -->0.62 ms<!-- /claim --> | <!-- claim:layout.mlp.w4.64.speed@layout-017 -->2.07×<!-- /claim --> | <!-- claim:layout.mlp.w4.64.rounds@layout-018 -->2.047–2.077×<!-- /claim --> |

At 8 tokens per call, which the complete-model runs use to generate text, the two layouts are equally fast. At 64, which they use to read the prompt, the width axis was faster every time. An earlier session gave <!-- claim:layout.mlp.first.fp16.64.speed@layout-019 -->1.58×<!-- /claim --> for FP16 at 64. On the CPU, the two layouts give the same values to within 1e-7.

The 4-bit MLP uses one table of 16 values for every 32 output channels, and it runs on ANE in both layouts. With older tools and an older macOS, a complete layer in that format [did not compile for ANE](../coreai-palettized-weights-gpu/).

## Attention: which axis the softmax uses

All three forms compute standard attention with 32 heads and 8 key/value heads. coreai-models exported the channel-axis form for the complete-model runs. The row form, from [Anemone](https://github.com/vakharwalad23/Anemone), keeps the scores as rows. The blocked form was added to coreai-models later and handles 8,192 keys at a time. Speeds are relative to the channel-axis form.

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

No form is best everywhere. At 8 tokens per call, both alternatives are faster at every size, and they gain more as the keys grow. At 64, the channel-axis form is fastest up to 8,448 keys and slowest at 16,640. These exports have separate functions for reading the prompt and generating text, so each could use its own form. In a second session, no ratio changed by more than <!-- claim:layout.attention.second-session-change@layout-044 -->2.3%<!-- /claim -->.

The error against an FP32 reference grows with the keys: from <!-- claim:layout.attention.1280.apple-error@layout-045 -->0.4%<!-- /claim --> to <!-- claim:layout.attention.16640.apple-error@layout-046 -->5.2%<!-- /claim --> for the channel-axis form, and from <!-- claim:layout.attention.1280.blocked-error@layout-047 -->0.6%<!-- /claim --> to <!-- claim:layout.attention.16640.blocked-error@layout-048 -->1.1%<!-- /claim --> for the blocked one. Random inputs spread attention almost evenly over the keys, which is where [ANE loses precision](../ane-product-rounding/). With these random inputs, the blocked form is the more accurate one.

**Corrected 2027-01-01.** With attention from a real model it is the other way round. The blocked form was <!-- claim:rounding.error.m5.16384.blocked.base@rounding-001 -->13.21%<!-- /claim --> off at 16K and the channel-axis form <!-- claim:rounding.error.m5.16384.channel.base@rounding-002 -->9.81%<!-- /claim -->. [Scaling the values](../ane-product-rounding/) brings them to <!-- claim:rounding.error.m5.16384.blocked.v64@rounding-015 -->0.56%<!-- /claim --> and <!-- claim:rounding.error.m5.16384.channel.v64@rounding-016 -->0.39%<!-- /claim --> without slowing them down.

## On an M1 Pro

We ran the same graphs on an M1 Pro with macOS 27.3.1.

| Part | Case | Speed on the M1 Pro | On the M5 Pro |
|---|---|---:|---:|
| MLP, width axis against batch axis | FP16, 64 tokens | <!-- claim:rounding.m1.mlp.fp16.64@rounding-004 -->1.04×<!-- /claim --> | <!-- claim:layout.mlp.fp16.64.speed@layout-055 -->1.59×<!-- /claim --> |
| | 4-bit, 64 tokens | <!-- claim:rounding.m1.mlp.w4.64@rounding-005 -->1.33×<!-- /claim --> | <!-- claim:layout.mlp.w4.64.speed@layout-056 -->2.07×<!-- /claim --> |
| | FP16, 8 tokens | <!-- claim:rounding.m1.mlp.fp16.8@rounding-006 -->1.00×<!-- /claim --> | <!-- claim:layout.mlp.fp16.8.speed@layout-057 -->0.99×<!-- /claim --> |
| | 4-bit, 8 tokens | <!-- claim:rounding.m1.mlp.w4.8@rounding-007 -->1.01×<!-- /claim --> | <!-- claim:layout.mlp.w4.8.speed@layout-058 -->1.01×<!-- /claim --> |
| Row form against channel axis | 4,352 keys, 8 tokens | <!-- claim:rounding.m1.attention.row.4352.8@rounding-008 -->1.33×<!-- /claim --> | <!-- claim:layout.attention.8.4352.row-speed@layout-059 -->1.36×<!-- /claim --> |
| | 4,352 keys, 64 tokens | <!-- claim:rounding.m1.attention.row.4352.64@rounding-009 -->0.90×<!-- /claim --> | <!-- claim:layout.attention.64.4352.row-speed@layout-060 -->0.74×<!-- /claim --> |
| | 16,640 keys, 8 tokens | crashes | <!-- claim:layout.attention.8.16640.row-speed@layout-061 -->1.83×<!-- /claim --> |
| | 16,640 keys, 64 tokens | <!-- claim:rounding.m1.attention.row.16640.64@rounding-010 -->0.82×<!-- /claim --> | <!-- claim:layout.attention.64.16640.row-speed@layout-062 -->1.15×<!-- /claim --> |
| Blocked form against channel axis | 4,352 keys, 8 tokens | <!-- claim:rounding.m1.attention.blocked.4352.8@rounding-011 -->1.43×<!-- /claim --> | <!-- claim:layout.attention.8.4352.blocked-speed@layout-063 -->1.34×<!-- /claim --> |
| | 4,352 keys, 64 tokens | <!-- claim:rounding.m1.attention.blocked.4352.64@rounding-012 -->1.14×<!-- /claim --> | <!-- claim:layout.attention.64.4352.blocked-speed@layout-064 -->0.73×<!-- /claim --> |
| | 16,640 keys, 8 tokens | <!-- claim:rounding.m1.attention.blocked.16640.8@rounding-013 -->7.55×<!-- /claim --> | <!-- claim:layout.attention.8.16640.blocked-speed@layout-065 -->2.03×<!-- /claim --> |
| | 16,640 keys, 64 tokens | <!-- claim:rounding.m1.attention.blocked.16640.64@rounding-014 -->3.63×<!-- /claim --> | <!-- claim:layout.attention.64.16640.blocked-speed@layout-066 -->1.57×<!-- /claim --> |

The fastest form is not always the same on the two Macs. On the M1 Pro, the MLP layout matters little in FP16. The blocked form wins in all four cases, by far the most at 16,640 keys, where the channel-axis form slows down sharply. The row form is slower there than the channel axis with 64 tokens per call, while it is faster on the M5 Pro. At 16,640 keys and 8 tokens, the row form's first ANE request fails on the M1 Pro (`0xe00002bc`) and the process aborts. [Conditions](../ane-product-rounding/METHOD.md#speed)

## What this means for the complete-model results

Reading the prompt took 64 tokens per call through 36 layers. If every layer saved the <!-- claim:layout.mlp.saved-ms@layout-049 -->0.65 ms<!-- /claim --> measured here, a call would take about <!-- claim:layout.model.saved-ms@layout-050 -->23 ms<!-- /claim --> less. That is a third of its <!-- claim:layout.model.1024.call-ms@layout-051 -->72 ms<!-- /claim --> with a 1K prompt, but little of its <!-- claim:layout.model.16384.call-ms@layout-052 -->455 ms<!-- /claim --> with 16K, where the time goes elsewhere. This is an estimate from two separate experiments on two macOS versions, not a measurement.

## A minimal attention graph that does not reach ANE

A graph with only `softmax(q @ kᵀ) @ v`, taking the softmax over the last axis, made no ANE request on macOS 27.2.1. The log records a failed validation, but the program gets no error. [coreai-models #582](https://github.com/apple/coreai-models/issues/582) reports the same graph for iOS 27.2. The three forms above add a mask and compile normally. Before you read a time as an ANE time, check that ANE requests were made.

## Recompute

```sh
python scripts/verify_export_layout.py
python scripts/summarize.py
```

The first command checks that the graphs ran on ANE, their error, the order of the blocks and the clocks. It then recomputes every ratio from <!-- claim:layout.blocks@layout-053 -->296<!-- /claim --> blocks and <!-- claim:layout.timed-calls@layout-054 -->342,264<!-- /claim --> timed calls. [Running it on a Mac](repro/README.md) needs no model.

## What this does not show

- **A complete layer or model.** Each part was timed alone. Here the keys and values are plain inputs, while a model keeps them as state, so you cannot add the times up.
- **Trained weights, real inputs, energy, temperature or another chip.** Reports from an M3 Pro and an M4 Max show other crossover points.
- **Why the forms differ** inside the compiler or ANE.

[Method and test conditions](METHOD.md) · [All tables](MEASUREMENTS.md) · [Records](repro/recorded/)
