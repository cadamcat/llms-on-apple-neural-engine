# LLMs on Apple Neural Engine

English | [中文](README.zh-CN.md)

**How fast can a complete LLM run on the Apple Neural Engine, and what does it cost in energy?**

On one M5 Pro, Qwen3-4B FP16 runs on both ANE and GPU through Core AI, with an ANE graph sized to each input. The GPU is faster at every tested input from <!-- claim:g4a.all-contexts@g4a-001 -->500–16K<!-- /claim -->: <!-- claim:g4a.decode-gpu-faster@g4a-002 -->2.0–3.9×<!-- /claim --> in decode and <!-- claim:g4a.prefill-gpu-faster@g4a-003 -->2.9–15.9×<!-- /claim --> in prefill.

Energy does not follow speed. For <!-- claim:g4a.short-contexts@g4a-004 -->500–2K<!-- /claim --> prefill, ANE uses <!-- claim:g6.two-run.short-prefill-energy-x@g6-001 -->0.68–0.81×<!-- /claim --> the GPU's component energy per input token across two runs; in decode it uses <!-- claim:g6.two-run.decode-energy-x@g6-002 -->0.86–1.18×<!-- /claim --> as much.

How a layer is exported changes its speed. The same MLP runs <!-- claim:layout.mlp.64.speeds@layout-001 -->1.59–2.07×<!-- /claim --> as fast on ANE with its tokens laid out differently, and attention over a 16K context up to <!-- claim:layout.attention.8.16640.blocked-speed@layout-002 -->2.03×<!-- /claim --> at 8 tokens per call. The complete-model figures here predate that comparison and used the older MLP layout and attention form; the model has not been remeasured.

<table>
<tr>
<td><b><!-- claim:g4a.decode.1024.ane-rate@g4a-011 -->14.56 token/s<!-- /claim --></b><br><sub>ANE decode from <!-- claim:g4a.n.1024@g4a-012 -->1K<!-- /claim --> KV; GPU <!-- claim:g4a.decode.1024.gpu-rate@g4a-013 -->30.09 token/s<!-- /claim --></sub></td>
<td><b><!-- claim:g4a.prefill.500.energy-x@g4a-014 -->0.69×<!-- /claim --></b><br><sub>ANE / GPU energy per input token at <!-- claim:g4a.n.500@g4a-015 -->500<!-- /claim --> prefill</sub></td>
<td><b><!-- claim:g4a.vs-g3.decode.2048.speed@g4a-016 -->4.40×<!-- /claim --></b><br><sub>ANE decode from <!-- claim:g4a.n.2048@g4a-017 -->2K<!-- /claim --> with a matched graph, against <!-- claim:g4a.g3.decode.2048.ane-rate@g4a-018 -->3.11 token/s<!-- /claim --> on the 32K graph</sub></td>
<td><b><!-- claim:layout.mlp.64.speeds@layout-003 -->1.59–2.07×<!-- /claim --></b><br><sub>the same MLP on ANE with tokens on the width axis, 64 per call; <a href="findings/ane-export-layout/">export forms</a></sub></td>
</tr>
</table>

**Start here:** [Complete-model results](findings/qwen3-4b-graph-capacity/) · [Should I use it?](#the-short-answer) · [What works](workarounds/) · [Exporting your own](#if-you-export-your-own-model) · [Findings](findings/) · [Reproduce](docs/REPRODUCING.md) · [Articles](articles/README.md)

![Qwen3-4B prefill and decode speed at six inputs: GPU, ANE with a graph sized to each input, and ANE on the earlier 256 / 2K / 32K graphs.](docs/figures/g4a-speed.svg)

At <!-- claim:g4a.n.1024@g4a-022 -->1K<!-- /claim --> input, prefill runs at <strong><!-- claim:g4a.prefill.1024.ane-rate@g4a-023 -->887.7 token/s<!-- /claim --> on ANE</strong> and <strong><!-- claim:g4a.prefill.1024.gpu-rate@g4a-024 -->3,177.1 token/s<!-- /claim --> on GPU</strong>: the GPU is <!-- claim:g4a.prefill.1024.gpu-faster@g4a-025 -->3.58×<!-- /claim --> faster. ANE slows more as the input grows, so at <!-- claim:g4a.n.16384@g4a-026 -->16K<!-- /claim --> the GPU is <!-- claim:g4a.prefill.16384.gpu-faster@g4a-027 -->15.94×<!-- /claim --> faster in prefill and <!-- claim:g4a.decode.16384.gpu-faster@g4a-028 -->3.87×<!-- /claim --> in decode. The dashed line is an earlier run that chose among 256 / 2K / 32K graphs. Speeds include the host and framework, so they describe these implementations, not the hardware ceiling; energy is the sum of software CPU, GPU and ANE counters, not wall power. [Conditions, energy and model work](findings/qwen3-4b-graph-capacity/).

## Measured on

| Machine | Memory | OS | Xcode | Toolchains |
|---|---|---|---|---|
| **Apple M5 Pro** | 48 GiB | macOS 27.0; 27.2.1 for export forms | 27.0, 26.6 | Core AI · MLX 0.32.2 · coremltools 9.0 · coreai-torch 0.4.1, 0.4.2, 0.4.4 |

Every round records the versions it ran with; [SCOPE.md](docs/SCOPE.md) lists them by round.

## The short answer

| If your model is… | On this toolchain, today |
|---|---|
| **Complete Qwen3-4B FP16** | [GPU is faster at every tested input](findings/qwen3-4b-graph-capacity/), even with an ANE graph sized to each input. ANE saves component energy on short prefill; decode energy per token is close. On a [graph ladder that jumps to 32K](findings/qwen3-4b-prefill-decode/), long inputs are much slower and costlier on ANE |
| **Your own export of a transformer to ANE** | [Try equivalent forms before timing a model](findings/ane-export-layout/). The same MLP ran <!-- claim:layout.mlp.fp16.64.speed@layout-004 -->1.59×<!-- /claim --> (FP16) and <!-- claim:layout.mlp.w4.64.speed@layout-005 -->2.07×<!-- /claim --> (4-bit) as fast with tokens on the width axis at 64 tokens per call, and attention at 8 tokens per call up to <!-- claim:layout.attention.8.16640.blocked-speed@layout-006 -->2.03×<!-- /claim --> as fast in a blocked form |
| **The tested Qwen3 static-shape exports with added one- or two-position decode functions** | [The ANE request fails](findings/ane-short-decode-query/) with `0xe00002c2` and the host aborts; four- and eight-position controls run. Four positions instead of eight left Qwen3-4B decode speed at <!-- claim:g6.q4-q8-speed@g6-014 -->1.001–1.008×<!-- /claim --> |
| **Several ANE model loads in a row** | [The ANE compiler service can keep each deleted compile input open](findings/ane-compiler-service-disk/): one run held <!-- claim:g4a.disk.held@g4a-050 -->178.4 GiB<!-- /claim --> until the service exited. [Reclaim it](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) |
| **Qwen3-4B with the iOS 4-bit palettized preset** through Core AI, ANE preferred | [The ANE compile fails and the model runs on the GPU](findings/coreai-palettized-weights-gpu/), with no error to the host; its checked first output passes the CPU reference built from the exported codes: <!-- claim:g6.w4.decode.1024.rate@g6-015 -->2.87 token/s<!-- /claim --> decode from <!-- claim:g6.n.1024@g6-016 -->1K<!-- /claim -->, while FP16 on ANE is <!-- claim:g6.w4.fp16-faster-decode@g6-017 -->5.1–8.1×<!-- /claim --> faster |
| **The tested direct signed-INT4 Core ML K64 graph**, with two K32 scales per row | Numerically correct, CPU-selected. A related historical graph reports `ANE only support per-cout/per-tensor quantization`; this is not a test of every Q4 format or representation |
| **K32 decomposition** into per-output-channel scales | Core AI passes the small compatibility probe. A separate synthetic ablation is [about 4× slower](findings/split-decomposition-cost/); that is not a universal cost |
| **Grouped 4-bit through Core AI's native LUT path** | Accepted, shows real ANE activity, and [returns the wrong answer](findings/coreai-flattened-scale/) — 1921 of 4096 values, predictably |
| **W4A16 served from the native ANE host** | [About a quarter of the GPU's speed](findings/w4a16-service-tradeoffs/). At equal load the fans stay at idle on both engines; a matrix foreground shows a smaller tail penalty beside ANE inference. Energy undetermined |
| **Resident execution** | The historical Python gate retained 1,966,080 bytes per call. Two native W4A16 service hosts ran 33,728 stage calls each and ended 60–62 MiB smaller; [indefinite residency is untested](findings/iosurface-per-call-growth/) |
| **W4A16 versus A8W4** | Depends on positions per call. One real E4B gate through Core AI runs A8W4 at <!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-101 -->0.976–0.990×<!-- /claim --> W4A16 speed at 64 positions and [<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-102 -->1.359–1.360×<!-- /claim --> at 1024](findings/quantized-speedup-conditions/#positions-per-call-on-a-real-projection). The historical 4K pair, looped over 64-position calls, [ran at 1.013×](findings/ane-vs-gpu-prefill/) |
| **The tested W8A8 synthetic control** | Accelerates — Core AI is **1.86–1.87×** over its FP16 baseline on the controlled 128-layer chain. [The gain depends on work per call and on the weights](findings/quantized-speedup-conditions/): A8W4 runs at <!-- claim:g1w.depth.both-1.speed@g1w-001 -->0.86×<!-- /claim --> W4A16 speed as one layer and <!-- claim:g1w.depth.both-128.speed@g1w-002 -->1.33×<!-- /claim --> as 128; exact zero weights make FP16 itself <!-- claim:g1w.density.old.speed@g1w-003 -->1.88×<!-- /claim --> faster |
| **Gemma 4 E4B mobile QAT A8W4**, first MLP | [Wrong, and not faster](findings/quantized-speedup-conditions/#a-released-qat-checkpoint). A QDQ multiply on the Neural Engine [uses another QDQ's scale](findings/coreai-qdq-multiply-scale/), through Core ML as well as Core AI: <!-- claim:g1w.e4b.1.native.l2@g1w-004 -->339%<!-- /claim --> off in one MLP. With a product clamp, eight repeated MLPs are <!-- claim:g1w.e4b.8.clip-product.l2@g1w-005 -->21.6%<!-- /claim --> off and run at <!-- claim:g1w.e4b.clip-product.speed@g1w-006 -->0.976×<!-- /claim --> W4A16 speed |
| **Core ML instead of Core AI**, same E4B codes on ANE | [Similar speeds for FP16 and gate W8A8](findings/coreml-coreai-same-codes/) (<!-- claim:g7.ml-over-ai.fp16.speed@g7-103 -->0.979–0.998×<!-- /claim --> and <!-- claim:g7.ml-over-ai.w8a8.speed@g7-104 -->0.962–0.967×<!-- /claim --> of Core AI). Core ML's four-bit palette graphs run at <!-- claim:g7.ml-over-ai.four-bit.speed@g7-105 -->0.065–0.280×<!-- /claim --> Core AI's speed, slower than Core ML's own FP16. [Saved as direct INT4](findings/coreml-direct-int4/), the same codes run at <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-101 -->0.952–0.985×<!-- /claim --> Core AI's four-bit speed |

## If you export your own model

![Milliseconds per ANE call. The MLP with tokens on the width axis is faster at 64 tokens per call and equal at 8. At 8 tokens per call, row and blocked attention are faster than the channel-axis form; at 64 they are faster only at 16,640 keys.](docs/figures/export-forms.svg)

Try equivalent forms of one part before timing a model: it takes minutes, and the best one depends on tokens per call and context length. Check each graph for ANE requests first, because a rejected graph runs elsewhere without an error. [The comparison](findings/ane-export-layout/) · [Run it on your Mac](findings/ane-export-layout/repro/README.md), no model download.

## Who this is for

- 🟡 **You want to move inference off the GPU and are deciding whether it is worth it.**
  → [the short answer](#the-short-answer), then
  [the complete-model comparison](findings/qwen3-4b-graph-capacity/).
- 🟢 **You are exporting a transformer to ANE yourself.**
  → [which forms run faster](findings/ane-export-layout/), then
  [what else works](workarounds/).
- 🔴 **Your grouped-quantized model compiles but runs on the CPU, or returns garbage.**
  → [what to do about it](workarounds/), then
  [Core ML's constraint](findings/coreml-grouped-scale-cpu/) and
  [Core AI's scale bug](findings/coreai-flattened-scale/) for why.
- 🟠 **Your long-running ANE process keeps growing.**
  → the historical Python binding retained [1.875 MiB per call](findings/iosurface-per-call-growth/),
  with what did not fix it and who else has reported it; two native Swift hosts ran 33,728
  stage calls each without that growth.
- 🟠 **Your disk fills up while you run ANE models, and `du` cannot find the files.**
  → [the compiler service that holds deleted inputs](findings/ane-compiler-service-disk/) and
  [how to reclaim the space](workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service).
- 🔬 **You are debugging quantized numerics and cannot tell a rounding difference from a
  bug.** → [the execution model](findings/execution-model/), which misses <!-- claim:arithmetic.q8-summary@arithmetic-card -->13 / 7,163,904<!-- /claim --> outputs,
  [the residual](findings/fp16-dot-residual/) and
  [small attention products](findings/attention-product-precision/).
- 🧪 **You want to reproduce or refute this.** → [REPRODUCING.md](docs/REPRODUCING.md).
  The bundled records support offline checks of the registered claims; full historical
  array replay still needs the original assets.

**Status.** A research artifact, not a supported product: one machine, no external replication, and no evaluation of generated text.

## Quick start

```sh
uv sync --locked --extra apple
.venv/bin/ane-scope doctor
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

This runs the synthetic toolchain probes on your Mac with Python 3.12 and the Apple SDK. A completed suite can contain numerical failures and CPU-selected cases; those are the findings, not execution errors. [Other suites, requirements and commands by result](docs/REPRODUCING.md#run).

## Check the evidence without a device

```sh
python scripts/summarize.py                # recompute the published tables and marked numbers
python -m unittest discover -s tests -v    # rounding, saturation and tampered evidence
```

Standard library plus NumPy, on any platform. [One command per experiment](docs/REPRODUCING.md#checks-that-need-no-device); CI runs them all.

## Repository map

| Path | What is there |
|---|---|
| `findings/` | One directory per result: the conclusion, its limits, and for imported experiments the method and full tables |
| `workarounds/` | What does work, with its price and its boundary |
| `results/` | The records behind the numbers; [index](results/README.md) |
| `docs/`, `articles/` | Shared limits and methods, open questions, related work; longer articles in English and Chinese |

## Corrections

- **(2026-12-22) The ANE rates for Qwen3-4B describe an older export.** Its MLP placed the
  tokens of a call on the batch axis, and its attention form is slower at long contexts than
  two alternatives. The [export-form finding](findings/ane-export-layout/) measures the parts; the
  complete-model pages say which numbers it touches. The model has not been remeasured.
- **(2026-09-15) The QDQ multiply defect was attributed to Core AI.** The finding was titled
  "A Core AI QDQ multiply dequantizes with another QDQ's scale". The same graph built with
  coremltools returns the same wrong values through Core ML on the Neural Engine and correct
  values on the CPU, so the [finding](findings/coreai-qdq-multiply-scale/) now names the Neural Engine path.
- **(2026-09-15) A single gate was called the wrong place to look for an A8 gain.** The
  quantized speed-up finding said so from a 512-channel synthetic chain and named depth in its
  title. A real E4B gate at 1024 positions gains; the [finding](findings/quantized-speedup-conditions/)
  now names work per call.

Earlier corrections, incomplete runs and known defects in the evidence are in [CORRECTIONS.md](docs/CORRECTIONS.md).

## What would change the answer

A complete model remeasured with the faster export forms, a second Apple chip, and an evaluation of generated text. [Open questions and what would settle each](docs/RESEARCH.md) · [Related work](docs/RELATED_WORK.md)

## Contributing and licence

[CONTRIBUTING.md](CONTRIBUTING.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) ·
[code origins](docs/code-origins.json). Project code and generated experiment records are
MIT; dependencies keep their own licences, and no model weights, Apple framework binaries
or compiled models are redistributed. An independent project, with no Apple endorsement.
