# ANE uses the wrong scale in a quantized multiply

When a multiply sits between quantize–dequantize (QDQ) steps with different scales, ANE can apply the scale of the wrong step. A tiny graph whose answer is always 1 returns 2, 4 or 8. Core AI and Core ML both do this on ANE; Core ML on the CPU is correct. It also breaks a released model: the first MLP of Gemma 4 E4B's mobile QAT checkpoint comes out <!-- claim:g1w.e4b.1.native.l2@g1w-028 -->339%<!-- /claim --> off. [Clamping the product](../../workarounds/#2-fix-a-qdq-multiply) fixes the tiny graph and cuts the model's error to <!-- claim:g1w.e4b.1.clip-product.l2@g1w-029 -->6.31%<!-- /claim -->.

**Corrected 2026-09-15.** This page first blamed Core AI. The same graph built with coremltools returns the same wrong values when [Core ML runs it on ANE](#core-ml-returns-the-same-values), so the problem is not specific to Core AI.

## What happens

The test graph has no weights and no model. It splits an FP16 input of all ones into `a` and `b`, quantizes and dequantizes `b` at scale 1/16, multiplies, then quantizes and dequantizes the product at an output scale. It uses signed INT8 with zero point 0. Nothing is rounded or cut off, so the correct answer is always exactly 1.

```text
y = Q_out(a × Q_1/16(b))        Q_s(x) = s × clamp(round(x / s), −128, 127)
```

Through Core AI:

| Output scale | Correct output | ANE output | ANE output with the product clamped |
|---|---:|---:|---:|
| <!-- claim:g1w.probe.s16.scale@g1w-012 -->1/16<!-- /claim --> | <!-- claim:g1w.probe.s16.reference@g1w-013 -->1<!-- /claim --> | <!-- claim:g1w.probe.s16.observed@g1w-014 -->1<!-- /claim --> | <!-- claim:g1w.probe.s16-clip.observed@g1w-015 -->1<!-- /claim --> |
| <!-- claim:g1w.probe.s8.scale@g1w-016 -->1/8<!-- /claim --> | <!-- claim:g1w.probe.s8.reference@g1w-017 -->1<!-- /claim --> | <!-- claim:g1w.probe.s8.observed@g1w-018 -->2<!-- /claim --> | <!-- claim:g1w.probe.s8-clip.observed@g1w-019 -->1<!-- /claim --> |
| <!-- claim:g1w.probe.s4.scale@g1w-020 -->1/4<!-- /claim --> | <!-- claim:g1w.probe.s4.reference@g1w-021 -->1<!-- /claim --> | <!-- claim:g1w.probe.s4.observed@g1w-022 -->4<!-- /claim --> | <!-- claim:g1w.probe.s4-clip.observed@g1w-023 -->1<!-- /claim --> |
| <!-- claim:g1w.probe.s2.scale@g1w-024 -->1/2<!-- /claim --> | <!-- claim:g1w.probe.s2.reference@g1w-025 -->1<!-- /claim --> | <!-- claim:g1w.probe.s2.observed@g1w-026 -->8<!-- /claim --> | <!-- claim:g1w.probe.s2-clip.observed@g1w-027 -->1<!-- /claim --> |

All 1,024 output values are the same. Each call made one successful ANE request, a zero input returned zero, and repeating the input returned the same bytes. The clamp limits the product to `[−128 × output scale, 127 × output scale]`. The true product, 1, always lies inside that range, so mathematically the clamp changes nothing.

## One rule predicts every wrong value

Each wrong output is what you get when an input's integer code is converted back with the scale of a *different* QDQ in the same multiply:

- **This graph.** `b` becomes the code 16. Converted back with the output scale instead of 1/16, it gives 2, 4 and 8, as in the three wrong rows.
- **An earlier graph, from [article 03](../../articles/03-arithmetic-compatibility.md#4-a-multiply-that-is-wrong-without-any-rounding).** 2 at scale 0.5 and 8 at scale 2 both become the code 4, and their product should be 16. The `unequal` graph returns 4, as if both codes used 0.5, the scale of the input built first. Built in the other order, `reverse_order` returns 64, as if both used 2. The published record has only error sizes and output hashes for these two. Since all 1,024 outputs are equal, the hashes are enough to identify the values as 4 and 64.

The rule fits all seven graphs without a clamp, including the two where the wrong scale happens to equal the right one. The graphs with a clamp, and `explicit_q`, return correct values. The rule tells you which values come out, not where in the compiler or runtime the mistake happens.

## Core ML returns the same values

We built the same eight graphs with coremltools (`slice_by_index`, `quantize`, `dequantize`, `mul`, and `clip` for the clamp), converted them for iOS 18, and ran them from a native Core ML program twice: once allowing the CPU and ANE, once with the CPU only. With <!-- claim:g7.qdq.channels@g7-037 -->1,024<!-- /claim --> channels × <!-- claim:g7.qdq.positions@g7-038 -->1,024<!-- /claim --> positions, the compute plan prefers ANE for every operation, and each call makes one ANE request. Within each output, all values are equal:

| Output scale | ANE, all-ones input | ANE, all −1 | ANE, a = 1 and b = 0.5 |
|---|---:|---:|---:|
| 1/16 | <!-- claim:g7.qdq.s16.ane.original@g7-039 -->1<!-- /claim --> | <!-- claim:g7.qdq.s16.ane.negative@g7-040 -->1<!-- /claim --> | <!-- claim:g7.qdq.s16.ane.benchmark@g7-041 -->0.5<!-- /claim --> |
| 1/8 | <!-- claim:g7.qdq.s8.ane.original@g7-042 -->2<!-- /claim --> | <!-- claim:g7.qdq.s8.ane.negative@g7-043 -->2<!-- /claim --> | <!-- claim:g7.qdq.s8.ane.benchmark@g7-044 -->1<!-- /claim --> |
| 1/4 | <!-- claim:g7.qdq.s4.ane.original@g7-045 -->4<!-- /claim --> | <!-- claim:g7.qdq.s4.ane.negative@g7-046 -->4<!-- /claim --> | <!-- claim:g7.qdq.s4.ane.benchmark@g7-047 -->2<!-- /claim --> |
| 1/2 | <!-- claim:g7.qdq.s2.ane.original@g7-048 -->8<!-- /claim --> | <!-- claim:g7.qdq.s2.ane.negative@g7-049 -->8<!-- /claim --> | <!-- claim:g7.qdq.s2.ane.benchmark@g7-050 -->4<!-- /claim --> |

The correct values are 1, 1 and 0.5. The first column matches Core AI. We did not use the third input to find the rule, and the rule predicts it: `b` = 0.5 becomes the code 8, and converting 8 back with 1/8, 1/4 and 1/2 gives 1, 2 and 4. With the clamp, and on the CPU, all eight graphs are correct. Zero inputs return zero, and repeated inputs return the same bytes.

Core ML uses ANE only if the graph is large enough. At 32 × 64, the size of the Core AI test, it prefers the CPU even when ANE is allowed, with or without an extra 1×1 convolution. All <!-- claim:g7.qdq.small-runs@g7-051 -->32<!-- /claim --> of those runs were correct and made no ANE request. The size does not affect what the answer should be.

Two different toolkits give the same wrong outputs, so the mistake most likely happens in something both use. We have not seen where.

## An M1 Pro does it too

On 2027-01-01 we ran the eight graphs through Core AI on an M1 Pro with macOS 27.3.1 and on the M5 Pro with macOS 27.2.1, at 32 × 64 and at 1,024 × 1,024. Both Macs returned 1, 2, 4 and 8, and half of that for `b` = 0.5, as the rule predicts. All clamped graphs were correct, and every call made an ANE request. [Recorded values](../ane-product-rounding/repro/recorded/qdq.json)

## A released QAT checkpoint triggers it

We exported the first MLP of [Gemma 4 E4B mobile QAT](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-ct) (revision `3624117c`) through Core AI, with its own INT4 codes, per-channel weight scales and fixed 8-bit activation scales, at 64 positions. Like the test graph, it multiplies a QDQ output and passes the product through another QDQ. The table shows the relative L2 error against a CPU calculation of the same graph, over positions 6–63, which hold random rows rather than real text.

| Graph | One MLP | The same MLP eight times |
|---|---:|---:|
| W4A16 | <!-- claim:g1w.e4b.1.bare.l2@g1w-001 -->0.21%<!-- /claim --> | <!-- claim:g1w.e4b.8.bare.l2@g1w-002 -->0.38%<!-- /claim --> |
| A8W4 as exported | <!-- claim:g1w.e4b.1.native.l2@g1w-003 -->339%<!-- /claim --> | <!-- claim:g1w.e4b.8.native.l2@g1w-004 -->509%<!-- /claim --> |
| A8W4 with the product clamped | <!-- claim:g1w.e4b.1.clip-product.l2@g1w-005 -->6.31%<!-- /claim --> | <!-- claim:g1w.e4b.8.clip-product.l2@g1w-006 -->21.6%<!-- /claim --> |

A later test built the MLP again in both Core ML and Core AI, from the same codes and scales but without the RMS norm, at 64 and 1024 positions. All eight graphs with 8-bit activations were <!-- claim:g7.mlp.a8.l2@g7-052 -->338–339%<!-- /claim --> off on ordinary rows, and the W8A8 outputs of the two runtimes were byte-identical. Clamping, tried in <!-- claim:g7.mlp.clamp.configs@g7-110 -->4<!-- /claim --> of them at <!-- claim:g7.mlp.clamp.positions@g7-111 -->64<!-- /claim --> positions, left <!-- claim:g7.mlp.clamp.l2@g7-053 -->5.6–5.8%<!-- /claim -->. [Details](../coreml-coreai-same-codes/#a8-graphs-of-the-full-mlp-fail-in-both-runtimes)

So the clamp removes most of the error, but even one layer stays above the 5% limit we used. The eight-layer graph repeats the first MLP, not eight different layers, and none of these numbers measures the quality of the model. The clamp costs no measurable time: with eight MLPs, the exported A8W4 graph runs at **<!-- claim:g1w.e4b.native.speed@g1w-007 -->0.977×<!-- /claim -->** W4A16's speed, and the clamped one at **<!-- claim:g1w.e4b.clip-product.speed@g1w-008 -->0.976×<!-- /claim -->**. Neither is faster than W4A16; see [when 8-bit activations help](../quantized-speedup-conditions/).

## The other workaround can send the graph to the GPU

We tested this section and the next only through Core AI. [Workaround 2](../../workarounds/README.md#2-fix-a-qdq-multiply) also offers writing the quantize step yourself: divide, round, clamp, cast. If you do that division in FP32 just before a convolution with compressed weights, the ANE compile fails and the whole graph runs on the GPU. We tested this with 32 channels, 64 positions and random INT4 codes:

| Graph | ANE requests per call | Whole graph moved to the GPU |
|---|---:|---|
| W4 convolution | 1 | no |
| FP16 divide → W4 convolution | 1 | no |
| **FP32 divide → FP16 cast → W4 convolution** | **0** | **yes** |
| W4 convolution → FP32 divide | 1 | no |
| FP32 divide → FP16-constant convolution | 2 | no |
| **FP32 divide → FP16 cast → W8 convolution** | **0** | **yes** |

The log says `Compiler internal error: Error: MLIR MPS to ANEC conversion failed (default/nonbonded phase)`, then `Full compile with ANE as preferred device failed. Falling back to full compile on GPU.` The output is still exactly right, so checking values does not reveal it. Search the log for `Falling back`; a case-sensitive search for `fallback` misses it.

You can avoid this by splitting the MLP so that the FP32 step runs outside the compressed convolutions. With eight MLPs, that needs <!-- claim:g1w.e4b.coarse-calls@g1w-010 -->17<!-- /claim --> calls instead of one, runs at **<!-- claim:g1w.e4b.coarse-speed-span@g1w-009 -->0.163–0.165×<!-- /claim -->** W4A16's speed, and is still 22% off.

## GELU returns a nonzero value at zero

While isolating the multiply, we found a separate bug: for a zero input, Core AI's GELU returns **<!-- claim:g1w.gelu.zero-output@g1w-011 -->−0.0007538795<!-- /claim -->**, with both `approximate='tanh'` and `approximate='none'`. Writing the formula out in FP16 returns zero. The multiply test contains no GELU.

## Reproduce

Check the recorded outputs without a device:

```sh
python findings/coreai-qdq-multiply-scale/repro/verify.py
python findings/coreai-qdq-multiply-scale/repro/coreml/verify.py
```

The [reproduction](repro/README.md) exports the eight graphs and runs them from a native Core AI program, and [its Core ML section](repro/README.md#core-ml) does the same through Core ML. `python scripts/verify_g1w.py` checks the published E4B, GPU and GELU results. The checkpoint and its activations are not in the repository.

## What this does not show

We found the rule from the two Core AI graphs, and it then predicted the Core ML results for `b` = 0.5. We have not seen which part of the compiler, runtime or hardware causes it, and have not compared the E4B outputs with it value by value. The Core AI test used coreai-torch 0.4.1, macOS 27.0 (26A428) and Xcode 27.0 (27A266a); 0.4.2 was not tested. The Core ML test used coremltools 9.0 on the same macOS. We reported the Core AI case as [apple/coreai-torch #112](https://github.com/apple/coreai-torch/issues/112), before running the Core ML test.

## Evidence

- [repro/recorded/](repro/recorded/) — the Core AI test's raw outputs, graphs and ANE requests per call
- [repro/coreml/recorded/](repro/coreml/recorded/) — the Core ML test's outputs, graphs, preferred devices and ANE requests
- [g7-coreml-coreai](../../results/historical/g7-coreml-coreai/) — checks and output hashes of the MLP in both runtimes
- [g1w-e4b-mobile-qat/evidence.json](../../results/historical/g1w-e4b-mobile-qat/evidence.json) — E4B errors, the graphs that moved to the GPU with their log lines, and the GELU test
- [smoke.json](../../results/fresh/smoke.json) — the earlier graphs, `coreai-qdq-*`
- [PROVENANCE.md](../../docs/PROVENANCE.md#e4b-qat-and-attention-runs) — sources and transformations
