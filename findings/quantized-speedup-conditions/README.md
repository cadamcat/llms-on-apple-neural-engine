# When 8-bit activations speed up a 4-bit model on ANE, and when they do not

Adding 8-bit activations to 4-bit weights (A8W4) can make ANE faster than 4-bit weights alone (W4A16), but it depends on the layer and on how much each call does:

- On a synthetic chain, A8W4 ran at <!-- claim:g1w.depth.both-1.speed@g1w-069 -->0.86×<!-- /claim --> W4A16's speed with one layer and <!-- claim:g1w.depth.both-128.speed@g1w-070 -->1.33×<!-- /claim --> with 128.
- On one real Gemma 4 E4B projection, it changed little at 64 positions per call (<!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-069 -->0.976–0.990×<!-- /claim -->) and helped at 1024 (<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-070 -->1.359–1.360×<!-- /claim -->).
- On eight copies of E4B's first MLP, it gained nothing (<!-- claim:g1w.e4b.native.speed@g1w-071 -->0.977×<!-- /claim -->), and [the output was wrong](../coreai-qdq-multiply-scale/).

These tests started from a [128-layer synthetic chain](../../docs/MEASUREMENTS.md#128-layer-positive-controls) where 8-bit weights and activations (W8A8) ran at 1.86–1.87× FP16's speed. They ask how much of that comes from the format and how much from the test itself.

Unless stated otherwise, each synthetic layer is a 512 → 512 1×1 convolution over 4,096 positions. Times cover the awaited `function.run` call, so they are API latencies, not continuous throughput.

## More layers per call

This chain uses the weights with sixteen values described under [Weights](#weights); <!-- claim:g1w.weights.zero-fraction@g1w-001 -->73.63%<!-- /claim --> of them are exactly zero, and each output channel has its own scale. The A8W4 graph has a QDQ at both ends and between all layers. Two processes ran each length.

| Layers | W4A16 (ms) | A8W4 (ms) | A8W4 speed / W4A16 speed |
|---:|---:|---:|---:|
| 1 | <!-- claim:g1w.depth.bare-1.ms@g1w-002 -->0.35<!-- /claim --> | <!-- claim:g1w.depth.both-1.ms@g1w-003 -->0.40<!-- /claim --> | <!-- claim:g1w.depth.both-1.speed@g1w-004 -->0.86×<!-- /claim --> |
| 2 | <!-- claim:g1w.depth.bare-2.ms@g1w-005 -->0.45<!-- /claim --> | <!-- claim:g1w.depth.both-2.ms@g1w-006 -->0.48<!-- /claim --> | <!-- claim:g1w.depth.both-2.speed@g1w-007 -->0.92×<!-- /claim --> |
| 8 | <!-- claim:g1w.depth.bare-8.ms@g1w-008 -->0.83<!-- /claim --> | <!-- claim:g1w.depth.both-8.ms@g1w-009 -->0.74<!-- /claim --> | <!-- claim:g1w.depth.both-8.speed@g1w-010 -->1.13×<!-- /claim --> |
| 32 | <!-- claim:g1w.depth.bare-32.ms@g1w-011 -->2.25<!-- /claim --> | <!-- claim:g1w.depth.both-32.ms@g1w-012 -->1.78<!-- /claim --> | <!-- claim:g1w.depth.both-32.speed@g1w-013 -->1.27×<!-- /claim --> |
| 128 | <!-- claim:g1w.depth.bare-128.ms@g1w-014 -->7.80<!-- /claim --> | <!-- claim:g1w.depth.both-128.ms@g1w-015 -->5.87<!-- /claim --> | <!-- claim:g1w.depth.both-128.speed@g1w-016 -->1.33×<!-- /claim --> |

Fitting a straight line, each layer costs <!-- claim:g1w.fit.w4a16.slope@g1w-017 -->0.058<!-- /claim --> ms with W4A16 and <!-- claim:g1w.fit.a8w4.slope@g1w-018 -->0.043<!-- /claim --> ms with A8W4, but A8W4 starts <!-- claim:g1w.fit.intercept-gap@g1w-019 -->0.049<!-- /claim --> ms higher. The lines cross at about three layers; we did not measure three to seven. So on this chain, one or a few layers do not gain from 8-bit activations. Other short graphs may.

**Corrected 2026-09-15.** This section first said that a single gate or a few layers are the wrong place to look for a gain, and the title named the number of layers. A single real E4B gate at 1024 positions [does gain](#positions-per-call-on-a-real-projection). More layers are one way to put more work in a call; more positions are another.

With 128 layers, it matters little where the outer QDQs are. A8W4 runs at <!-- claim:g1w.depth.inner-128.speed@g1w-020 -->1.34×<!-- /claim --> W4A16's speed with QDQs only between layers, <!-- claim:g1w.depth.input-128.speed@g1w-021 -->1.34×<!-- /claim --> with one added at the input, <!-- claim:g1w.depth.output-128.speed@g1w-022 -->1.29×<!-- /claim --> with one at the output, and <!-- claim:g1w.depth.both-128.speed@g1w-023 -->1.33×<!-- /claim --> with both.

## Positions per call on a real projection

The [Core ML and Core AI comparison](../coreml-coreai-same-codes/) ran the first gate projection of E4B, 2560 → 10240, through Core AI on ANE, with the checkpoint's own 4-bit codes and per-channel scales. Inputs are random and normalized. Each configuration ran for 120 s in three new processes. Speeds are medians in positions per second, and ratios compare the three pairs.

| Positions per call | FP16 | W4A16 | W8A8 | A8W4 | A8W4 speed / W4A16 | A8W4 energy / W4A16 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | <!-- claim:g7.rate.gate.64.coreai.fp16@g7-054 -->138,305<!-- /claim --> | <!-- claim:g7.rate.gate.64.coreai.w4a16@g7-055 -->216,303<!-- /claim --> | <!-- claim:g7.rate.gate.64.coreai.w8a8@g7-056 -->213,932<!-- /claim --> | <!-- claim:g7.rate.gate.64.coreai.a8w4@g7-057 -->212,866<!-- /claim --> | <!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-058 -->0.976–0.990×<!-- /claim --> | <!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.energy@g7-059 -->0.768–0.778×<!-- /claim --> |
| 1024 | <!-- claim:g7.rate.gate.1024.coreai.fp16@g7-060 -->258,787<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.w4a16@g7-061 -->379,220<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.w8a8@g7-062 -->468,405<!-- /claim --> | <!-- claim:g7.rate.gate.1024.coreai.a8w4@g7-063 -->515,465<!-- /claim --> | <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-064 -->1.359–1.360×<!-- /claim --> | <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.energy@g7-065 -->0.642–0.647×<!-- /claim --> |

At 64 positions, W4A16 is already as fast as W8A8 (which runs at <!-- claim:g7.coreai.gate.64.w8a8-over-w4a16.speed@g7-066 -->0.987–0.990×<!-- /claim --> its speed), and adding 8-bit activations changes little. At 1024, A8W4 runs at <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-067 -->1.359–1.360×<!-- /claim --> W4A16's speed and <!-- claim:g7.coreai.gate.1024.a8w4-over-fp16.speed@g7-068 -->1.991–1.993×<!-- /claim --> FP16's. We checked the output and the ANE requests of every block. More work per call is not the whole story: the eight MLPs [below](#a-released-qat-checkpoint) do more work at 64 positions than this gate does at 1024, and gain nothing. Core ML's 4-bit version of this gate is [slower than its own FP16](../coreml-coreai-same-codes/), so its ratio cannot be compared with this one.

## One scale or many

With the same 128-layer weights, A8W4 runs at <!-- claim:g1w.scale.scalar.speed@g1w-024 -->1.34×<!-- /claim --> W4A16's speed with one scale for the whole tensor, <!-- claim:g1w.scale.equal.speed@g1w-025 -->1.36×<!-- /claim --> with equal scales per channel, and <!-- claim:g1w.scale.varied.speed@g1w-026 -->1.31×<!-- /claim --> with different ones. Having a scale per channel does not prevent the gain.

## Weights

We ran the same 128 layers with two sets of weights: dense ±1 weights, as in the 128-layer test this page starts from, and weights with sixteen values, <!-- claim:g1w.weights.zero-fraction@g1w-027 -->73.63%<!-- /claim --> of them exactly zero.

| Weights | FP16 (ms) | A8W4 speed / FP16 | A8W4 speed / W4A16 |
|---|---:|---:|---:|
| Dense ±1 | <!-- claim:g1w.codebook.old.fp16-ms@g1w-028 -->14.29<!-- /claim --> | <!-- claim:g1w.codebook.old.a8-over-fp16@g1w-029 -->1.89×<!-- /claim --> | <!-- claim:g1w.codebook.old.a8-over-w4a16@g1w-030 -->1.88×<!-- /claim --> |
| Sixteen codes, <!-- claim:g1w.weights.zero-fraction@g1w-031 -->73.63%<!-- /claim --> zeros | <!-- claim:g1w.codebook.full.fp16-ms@g1w-032 -->7.67<!-- /claim --> | <!-- claim:g1w.codebook.full.a8-over-fp16@g1w-033 -->1.36×<!-- /claim --> | <!-- claim:g1w.codebook.full.a8-over-w4a16@g1w-034 -->1.35×<!-- /claim --> |

The zeros make the difference, as a separate FP16 test shows. It ran six sets of weights with the same shapes, in three processes each:

| FP16 weights | Exact zeros | Median time (ms) | Speed of the weights with zeros / this set |
|---|---:|---:|---:|
| Dense ±1 | 0 | <!-- claim:g1w.density.old.ms@g1w-035 -->14.77<!-- /claim --> | <!-- claim:g1w.density.old.speed@g1w-036 -->1.88×<!-- /claim --> |
| Dense ±1, each row shuffled | 0 | <!-- claim:g1w.density.shuffled.ms@g1w-037 -->14.75<!-- /claim --> | <!-- claim:g1w.density.shuffled.speed@g1w-038 -->1.88×<!-- /claim --> |
| Sixteen codes | <!-- claim:g1w.weights.zero-fraction@g1w-039 -->73.63%<!-- /claim --> | <!-- claim:g1w.density.sparse.ms@g1w-040 -->7.85<!-- /claim --> | — |
| Sixteen codes, hidden channels permuted | <!-- claim:g1w.weights.zero-fraction@g1w-041 -->73.63%<!-- /claim --> | <!-- claim:g1w.density.permuted.ms@g1w-042 -->7.84<!-- /claim --> | <!-- claim:g1w.density.permuted.speed@g1w-043 -->1.00×<!-- /claim --> |
| Sixteen codes, zeros set to ±2⁻¹⁴ | 0 | <!-- claim:g1w.density.fill-min.ms@g1w-044 -->14.74<!-- /claim --> | <!-- claim:g1w.density.fill-min.speed@g1w-045 -->1.88×<!-- /claim --> |
| Sixteen codes, zeros set to ±scale/16 | 0 | <!-- claim:g1w.density.fill-16.ms@g1w-046 -->14.74<!-- /claim --> | <!-- claim:g1w.density.fill-16.speed@g1w-047 -->1.88×<!-- /claim --> |

Replacing the zeros with the smallest normal FP16 number leaves all other weights unchanged and makes each row only <!-- claim:g1w.weights.norm-ppm@g1w-048 -->0.7<!-- /claim --> ppm larger, yet the time goes back to that of dense weights. Shuffling the weights changes nothing. So FP16 is faster because of the exact zeros, not because of where they are.

This matters if you benchmark with synthetic weights. Weights with many exact zeros, whether from initialization, pruning or a codebook that contains 0, can run in FP16 at about 1.9× the speed of dense weights of the same shape. A quantized model then looks less impressive against FP16: <!-- claim:g1w.codebook.full.a8-over-w4a16@g1w-049 -->1.35×<!-- /claim --> instead of <!-- claim:g1w.codebook.old.a8-over-w4a16@g1w-050 -->1.88×<!-- /claim --> here. Our main 128-layer test uses dense weights, so it does not have this problem.

## A released QAT checkpoint

We took the first MLP of [Gemma 4 E4B mobile QAT](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-ct) (revision `3624117c`) with its own INT4 codes, per-channel weight scales and fixed 8-bit activation scales. The graph repeats it eight times, with an FP16 RMS norm before each, at 64 positions. Three processes ran each version.

| Graph | Median time (ms) | Speed / W4A16 | Relative L2 error, positions 6–63 |
|---|---:|---:|---:|
| W4A16 | <!-- claim:g1w.e4b.bare.ms@g1w-051 -->4.24<!-- /claim --> | — | <!-- claim:g1w.e4b.8.bare.l2@g1w-052 -->0.38%<!-- /claim --> |
| A8W4 as exported | <!-- claim:g1w.e4b.native.ms@g1w-053 -->4.34<!-- /claim --> | <!-- claim:g1w.e4b.native.speed@g1w-054 -->0.977×<!-- /claim --> | <!-- claim:g1w.e4b.8.native.l2@g1w-055 -->509%<!-- /claim --> |
| A8W4 with the product clamped | <!-- claim:g1w.e4b.clip-product.ms@g1w-056 -->4.34<!-- /claim --> | <!-- claim:g1w.e4b.clip-product.speed@g1w-057 -->0.976×<!-- /claim --> | <!-- claim:g1w.e4b.8.clip-product.l2@g1w-058 -->21.6%<!-- /claim --> |
| A8W4 split around FP32 steps, <!-- claim:g1w.e4b.coarse-calls@g1w-059 -->17<!-- /claim --> calls | <!-- claim:g1w.e4b.split-coarse-a8.ms@g1w-060 -->26.07<!-- /claim --> | <!-- claim:g1w.e4b.split-coarse-a8.speed@g1w-061 -->0.163×<!-- /claim --> | <!-- claim:g1w.e4b.8.split-coarse-a8.l2@g1w-062 -->22.1%<!-- /claim --> |

The exported graph hits [the multiply that uses the wrong scale](../coreai-qdq-multiply-scale/). Clamping the product removes most of the error, but the rest is still large, even after splitting the graph around FP32 steps, and we have not fully explained it. Neither the exported nor the clamped graph is faster.

Too little work per call does not explain why. One call does <!-- claim:g1w.work.stack-gops@g1w-063 -->80.5<!-- /claim --> G operations, as much as <!-- claim:g1w.work.equivalent-layers@g1w-064 -->37.5<!-- /claim --> layers of the synthetic chain, and that chain already ran at <!-- claim:g1w.depth.both-32.speed@g1w-065 -->1.27×<!-- /claim --> the speed with 32 layers. The two also differ in the number of weights per layer (<!-- claim:g1w.work.e4b-million-weights@g1w-066 -->78.6<!-- /claim --> million against <!-- claim:g1w.work.synthetic-weights@g1w-067 -->262,144<!-- /claim -->), in GELU and the gated multiply, and in shape. We have not tested these one at a time.

The eight MLPs are copies of one, and the inputs are synthetic, so the error column describes the calculation, not the quality of the model.

## Reproduce

```sh
python scripts/verify_g1w.py
python scripts/verify_g7.py
```

The first command recomputes every time, ratio and fitted line of the synthetic and QAT tests from the recorded calls. The second recomputes the speed and energy of the real projection.

## What this does not show

A faster graph with 8-bit activations does not show that ANE computes in physical INT8. We do not know whether exact zeros help through compressed weights, skipped work or different code, or how many zeros it takes. We did not measure three to seven layers, sizes between 64 and 1024 positions, a real E4B MLP with 8-bit activations and correct output, or the quality of a full model. Versions: coreai-torch 0.4.1, macOS 27.0 (26A428).

## Evidence

- [g1w-e4b-mobile-qat/timings.json.gz](../../results/historical/g1w-e4b-mobile-qat/) — <!-- claim:g1w.measured-calls@g1w-068 -->56,768<!-- /claim --> measured calls
- [evidence.json](../../results/historical/g1w-e4b-mobile-qat/evidence.json) — how each test was built, its recorded summary, and the E4B errors
- [g7-coreml-coreai](../../results/historical/g7-coreml-coreai/) — the runs of the real projection, with their checks and power samples
- [PROVENANCE.md](../../docs/PROVENANCE.md#e4b-qat-and-attention-runs) — sources and transformations
