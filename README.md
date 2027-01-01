# LLMs on Apple Neural Engine

English | [中文](README.zh-CN.md)

**Measurements of large language models on the Apple Neural Engine (ANE): how fast it runs them, how much energy it takes, and where it quietly gets the answer wrong.**

With the complete Qwen3-4B on an M5 Pro, the GPU was always faster than ANE. When generating text it ran at <!-- claim:g4a.decode-gpu-faster@g4a-051 -->2.0–3.9×<!-- /claim --> ANE's speed, and when reading the prompt at <!-- claim:g4a.prefill-gpu-faster@g4a-052 -->2.9–15.9×<!-- /claim -->. ANE clearly saved energy only when reading short prompts, where it used <!-- claim:g6.two-run.short-prefill-energy-share@g6-018 -->68–81%<!-- /claim --> of the GPU's.

ANE can also get the answer wrong without telling you. It rounds every single product in a matrix multiply to fixed steps. With a prompt of 16K tokens, that put attention up to <!-- claim:rounding.error.max@rounding-007 -->17%<!-- /claim --> off. As a workaround, scaling the values by 64 brings the error down to about <!-- claim:rounding.error.v64@rounding-002 -->1.0%<!-- /claim --> at most, at almost no cost in speed.

<table>
<tr>
<td><b><!-- claim:g4a.decode-gpu-faster@g4a-053 -->2.0–3.9×<!-- /claim --></b><br><sub>the GPU's speed against ANE when generating text, complete Qwen3-4B</sub></td>
<td><b><!-- claim:g6.two-run.short-prefill-energy-share@g6-019 -->68–81%<!-- /claim --></b><br><sub>of the GPU's energy, for ANE to read prompts of <!-- claim:g4a.short-contexts@g4a-054 -->500–2K<!-- /claim --> tokens</sub></td>
<td><b><!-- claim:rounding.error.max@rounding-008 -->17%<!-- /claim --> → <!-- claim:rounding.error.v64@rounding-009 -->1.0%<!-- /claim --></b><br><sub>attention error at 16K, before and after <a href="workarounds/#5-scale-the-values-before-attention">scaling the values</a></sub></td>
<td><b><!-- claim:layout.mlp.64.speeds@layout-006 -->1.59–2.07×<!-- /claim --></b><br><sub>an MLP on ANE with its tokens on another axis, against before (64 per call, M5 Pro); <a href="findings/ane-export-layout/">more layouts</a></sub></td>
</tr>
</table>

**Start here:** [What to expect](#what-to-expect) · [What works](workarounds/) · [Exporting your own model](#if-you-export-your-own-model) · [All findings](findings/) · [Reproduce](docs/REPRODUCING.md) · [Articles](articles/README.md)

![Left: attention error at 16K for three forms, before and after multiplying the values by 64. Right: the share of changed next tokens grows along the prompt and nearly vanishes with scaling.](docs/figures/product-rounding.svg)

This is research, not a supported product. Nearly everything comes from one M5 Pro; an M1 Pro checked the arithmetic and the layouts. Nobody else has reproduced it yet, and the quality of the generated text was not evaluated.

## What to expect

### Wrong results without an error

| Your situation | What happened here |
|---|---|
| **Attention over a long prompt** | [ANE drops small products](findings/ane-product-rounding/), so attention came out <!-- claim:rounding.error.base@rounding-005 -->4–17%<!-- /claim --> off with real inputs. As a workaround, multiply the values by 64 before they enter the cache: about <!-- claim:rounding.error.v64@rounding-006 -->1.0%<!-- /claim --> at most, at almost no cost in speed |
| **Gemma 4 E4B's mobile QAT checkpoint** | [ANE gets its first MLP wrong](findings/quantized-speedup-conditions/#a-released-qat-checkpoint), <!-- claim:g1w.e4b.1.native.l2@g1w-004 -->339%<!-- /claim --> off, because [a multiply uses the wrong scale](findings/coreai-qdq-multiply-scale/). Core ML and Core AI both do it. A clamp removes most of the error but brings no speed |
| **4-bit weights with several scales per output channel** | In a small test graph, Core ML [ran them on the CPU](findings/coreml-grouped-scale-cpu/), correctly. Core AI [ran them on ANE and got 1921 of 4096 values wrong](findings/coreai-flattened-scale/). Splitting the weights works on Core AI, at [about 4× the time](findings/split-decomposition-cost/) in a synthetic test |

### Falling back to the GPU, or crashing

| Your situation | What happened here |
|---|---|
| **Coreai-models' 4-bit iOS preset** | [It fell back to the GPU without an error](findings/coreai-palettized-weights-gpu/). The output was right, but it generated <!-- claim:g6.w4.decode.1024.rate@g6-015 -->2.87 token/s<!-- /claim --> after a <!-- claim:g6.n.1024@g6-016 -->1K<!-- /claim --> prompt; FP16 on ANE ran at <!-- claim:g6.w4.fp16-faster-decode@g6-017 -->5.1–8.1×<!-- /claim --> that speed |
| **Decoding one or two tokens per call** | [The ANE request fails and the process aborts](findings/ane-short-decode-query/) (`0xe00002c2`). Four and eight work, and generate at the same speed (<!-- claim:g6.q4-q8-speed@g6-014 -->1.001–1.008×<!-- /claim -->) |
| **The row form of attention on an M1 Pro** | With 16,640 keys and 8 tokens per call, [its ANE request fails and the process aborts](findings/ane-export-layout/#on-an-m1-pro) (`0xe00002bc`). It runs on an M5 Pro |

### Speed and energy

| Your situation | What happened here |
|---|---|
| **A complete model in FP16** | [The GPU was faster at every prompt length](findings/qwen3-4b-graph-capacity/); ANE clearly saved energy only on short prompts. Give ANE a graph that fits the prompt: [with only 256, 2K and 32K graphs](findings/qwen3-4b-prefill-decode/), long prompts were several times slower |
| **Your own export to ANE** | [Try equivalent layouts](#if-you-export-your-own-model). With 64 tokens per call, the same MLP ran at <!-- claim:layout.mlp.fp16.64.speed@layout-004 -->1.59×<!-- /claim --> (FP16) and <!-- claim:layout.mlp.w4.64.speed@layout-005 -->2.07×<!-- /claim --> (4-bit) its old speed; with 8, attention over a long context reached <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03×<!-- /claim -->. [On an M1 Pro](findings/ane-export-layout/#on-an-m1-pro) the gains differ, and so does the fastest form |
| **Choosing between Core ML and Core AI** | [About the same speed](findings/coreml-coreai-same-codes/) for FP16 (<!-- claim:g7.ml-over-ai.fp16.speed@g7-103 -->0.979–0.998×<!-- /claim -->, Core ML over Core AI) and 8-bit (<!-- claim:g7.ml-over-ai.w8a8.speed@g7-104 -->0.962–0.967×<!-- /claim -->). For 4-bit weights in Core ML, [save them as direct INT4](findings/coreml-direct-int4/): that reached <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-101 -->0.952–0.985×<!-- /claim --> of Core AI's speed, a palette only <!-- claim:g7.ml-over-ai.four-bit.speed@g7-105 -->0.065–0.280×<!-- /claim --> |
| **Adding 8-bit activations for speed** | [It depends on how much each call does](findings/quantized-speedup-conditions/). On one real 4-bit layer, it changed little at 64 positions per call (<!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-101 -->0.976–0.990×<!-- /claim -->) and helped at 1024 (<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-102 -->1.359–1.360×<!-- /claim -->) |
| **A 4-bit layer running in the background** | On ANE it had [about a quarter of the GPU's speed](findings/w4a16-service-tradeoffs/). At the same load the fans stayed idle either way, and a matrix task on the GPU was delayed less than when the GPU ran the layer too. We cannot say which used less energy: the power recording did not pass its checks |

![Qwen3-4B speed at six prompt lengths, reading the prompt and generating text: the GPU, ANE with a graph sized to each prompt, and ANE in an earlier run with only three graph sizes.](docs/figures/g4a-speed.svg)

ANE falls further behind as the prompt grows. With <!-- claim:g4a.n.1024@g4a-022 -->1K<!-- /claim --> tokens it reads <!-- claim:g4a.prefill.1024.ane-rate@g4a-023 -->887.7 token/s<!-- /claim --> and the GPU <!-- claim:g4a.prefill.1024.gpu-rate@g4a-024 -->3,177.1 token/s<!-- /claim -->. At <!-- claim:g4a.n.16384@g4a-026 -->16K<!-- /claim -->, the GPU reads the prompt at <!-- claim:g4a.prefill.16384.gpu-faster@g4a-027 -->15.94×<!-- /claim --> ANE's speed and generates at <!-- claim:g4a.decode.16384.gpu-faster@g4a-028 -->3.87×<!-- /claim -->. The dashed line is an earlier run where ANE had only three graph sizes to choose from.

These numbers describe this software on this Mac, not the limits of the chip. Energy comes from Apple's software counters for the CPU, GPU and ANE, not from a power meter. [How it was measured](findings/qwen3-4b-graph-capacity/METHOD.md)

### Memory and disk

| Your situation | What happened here |
|---|---|
| **Loading several ANE models in a row** | [Your disk can fill up](findings/ane-compiler-service-disk/). Apple's compiler service kept <!-- claim:g4a.disk.held@g4a-050 -->178.4 GiB<!-- /claim --> of deleted files open in one run. [Get the space back](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) |
| **A process that calls ANE for hours** | From Python, [memory grew by one output buffer per call](findings/iosurface-per-call-growth/), 1,966,080 bytes, and was not given back. Two Swift programs made 33,728 calls each without growing; longer runs are untested |

## If you export your own model

![Milliseconds per ANE call. With 64 tokens per call, the MLP is faster with tokens on the width axis; with 8 there is no difference. With 8 tokens per call, two other forms of attention beat the current one; with 64 they win only at 16,640 keys.](docs/figures/export-forms.svg)

Time one part in a few equivalent forms before you time a whole model. It takes minutes, and no single form is best: it depends on how many tokens you pass per call and how long the context is. First make sure each graph really runs on ANE, because one that is rejected runs somewhere else without telling you. [Results](findings/ane-export-layout/) · [Try it on your Mac](findings/ane-export-layout/repro/README.md), no model needed

## Tested on

| Machine | Memory | OS | Xcode | Tools |
|---|---|---|---|---|
| **Apple M5 Pro** | 48 GiB | macOS 27.0; 27.2.1 for the layout and rounding tests | 27.0, 26.6 | Core AI · MLX 0.32.2 · coremltools 9.0 · coreai-torch 0.4.1, 0.4.2, 0.4.4 |
| **Apple M1 Pro** | 16 GiB | macOS 27.3.1 | — | The same rounding, multiply and layout graphs |

[SCOPE.md](docs/SCOPE.md) lists the versions behind each experiment.

## Quick start

```sh
uv sync --locked --extra apple
.venv/bin/ane-scope doctor
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

You need Python 3.12 and the Apple SDK; no model is downloaded. The suite checks a few small graphs on your Mac. Some of them return wrong values or run on the CPU: that is what they are there to show. [More suites and commands](docs/REPRODUCING.md#run)

No Apple hardware? You can still check the published numbers against the recorded data:

```sh
python scripts/summarize.py
python -m unittest discover -s tests -v
```

This needs only NumPy. [One command per experiment](docs/REPRODUCING.md#checks-that-need-no-device)

## What is in the repository

| Path | What is there |
|---|---|
| `findings/` | One directory per result, with its limits; larger experiments add their method and full tables |
| `workarounds/` | What does work, and what it costs |
| `results/` | The data behind the numbers ([index](results/README.md)) |
| `docs/`, `articles/` | Shared methods and limits, [open questions](docs/RESEARCH.md), [related work](docs/RELATED_WORK.md); longer articles in English and Chinese |

## Corrections

- **2027-01-01. Blocked attention is not the most accurate form.** We had found that with random inputs. With real ones it is [the least accurate](findings/ane-export-layout/#attention-which-axis-the-softmax-uses).
- **2027-01-01. Our formula for 4-bit weights had two steps in the wrong order.** It missed <!-- claim:arithmetic.q8-summary@arithmetic-card -->13 / 7,163,904<!-- /claim --> outputs. With the scale applied last, [it misses none](findings/execution-model/).
- **2026-12-22. The Qwen3-4B results use an older export.** Its MLP layout and attention are slower than [newer ones](findings/ane-export-layout/) in several cases. We have timed those parts, not the complete model.
- **2026-09-15. The wrong-scale multiply is not Core AI's fault alone.** We first blamed Core AI. The same graph goes wrong through Core ML too, so the cause is [on the Neural Engine path](findings/coreai-qdq-multiply-scale/).
- **2026-09-15. A single layer can gain from 8-bit activations.** We had written that it could not, based on a small synthetic layer. [A larger real one does](findings/quantized-speedup-conditions/).

[All corrections and known problems with the data](docs/CORRECTIONS.md)

## Contributing and licence

[CONTRIBUTING.md](CONTRIBUTING.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) ·
[code origins](docs/code-origins.json). Project code and generated experiment records are
MIT; dependencies keep their own licences, and no model weights, Apple framework binaries
or compiled models are redistributed. An independent project, with no Apple endorsement.
