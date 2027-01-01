# Findings

Each page covers one result: what happened, how to check it, and what is still a guess. Nearly everything was measured on one M5 Pro; an M1 Pro checked the arithmetic and the layouts. [SCOPE.md](../docs/SCOPE.md) says what the numbers can and cannot tell you. For things that do work, see [workarounds](../workarounds/).

## ANE or GPU?

**[Qwen3-4B: the GPU is faster, and ANE saves energy on short prompts](qwen3-4b-graph-capacity/)** — The GPU ran at <!-- claim:g4a.decode-gpu-faster@g4a-001 -->2.0–3.9×<!-- /claim --> ANE's speed when generating text and <!-- claim:g4a.prefill-gpu-faster@g4a-002 -->2.9–15.9×<!-- /claim --> when reading the prompt. ANE read prompts of <!-- claim:g4a.short-contexts@g4a-004 -->500–2K<!-- /claim --> tokens for <!-- claim:g6.two-run.short-prefill-energy-share@g6-004 -->68–81%<!-- /claim --> of the GPU's energy, over two runs.

**[With only three ANE graph sizes, long prompts cost far more](qwen3-4b-prefill-decode/)** — The earlier run of the same model. From <!-- claim:g4a.n.2048@g4a-006 -->2K<!-- /claim --> tokens on, fitting the graph to the prompt brought ANE's text generation to <!-- claim:g4a.vs-g3.long-decode-speed@g4a-005 -->1.80–4.40×<!-- /claim --> this run's speed.

**[Running a 4-bit MLP nonstop: ANE is a quarter as fast, and the fans stay idle](w4a16-service-tradeoffs/)** — At the same load, the fans stayed idle on the GPU too. Memory stayed flat over 33,728 calls, and a matrix task sharing the GPU was delayed less when the MLP ran on ANE. The power recording did not pass its checks, so energy is unknown.

**[A 4-bit MLP ran 2.9–5.1× as fast on the GPU as on ANE](ane-vs-gpu-prefill/)** — Our first test, from Python. The gap was **5.09×** at 1024 positions and **4.41×** at 4096.

## Exporting to ANE

**[Exporting the same layer differently can double its speed](ane-export-layout/)** — With 64 tokens per call, another token layout ran an MLP at <!-- claim:layout.mlp.fp16.64.speed@layout-001 -->1.59×<!-- /claim --> (FP16) and <!-- claim:layout.mlp.w4.64.speed@layout-002 -->2.07×<!-- /claim --> (4-bit) its old speed. With 8, attention over a long context reached <!-- claim:layout.attention.8.16640.blocked-speed@layout-003 -->2.03×<!-- /claim -->. The Qwen3-4B results above do not use these forms yet.

**[Decoding one or two tokens per call crashes](ane-short-decode-query/)** — The first ANE request fails with `0xe00002c2` and the process aborts. Four and eight tokens work.

**[Coreai-models' 4-bit iOS preset runs on the GPU instead, without an error](coreai-palettized-weights-gpu/)** — The output is correct, so only the system log shows it. FP16 on ANE generated text at <!-- claim:g6.w4.fp16-faster-decode@g6-003 -->5.1–8.1×<!-- /claim --> its speed.

## Quantized models

**[Core ML runs weights with several scales per output channel on the CPU](coreml-grouped-scale-cpu/)** — Its compiler says that ANE supports only one scale per output channel or per tensor.

**[Core AI runs them on ANE and returns wrong values](coreai-flattened-scale/)** — 1921 of 4096 were wrong, exactly as if it had read only the first part of the scale table.

**[Splitting the weights fixes that, about four times slower](split-decomposition-cost/)** — Measured on a synthetic layer, so it does not explain why a real MLP is slower on ANE than on the GPU.

**[ANE uses the wrong scale in a quantized multiply](coreai-qdq-multiply-scale/)** — A graph whose answer is always 1 returns 2, 4 or 8, through Core AI and Core ML alike. It puts the first MLP of Gemma 4 E4B's mobile QAT checkpoint <!-- claim:g1w.e4b.1.native.l2@g1w-001 -->339%<!-- /claim --> off. The page also covers a compile failure that moves a whole graph to the GPU, and a GELU that is not zero at zero.

**[When 8-bit activations speed up a 4-bit model, and when they do not](quantized-speedup-conditions/)** — On one real layer they changed little at 64 positions per call (<!-- claim:g7.coreai.gate.64.a8w4-over-w4a16.speed@g7-069 -->0.976–0.990×<!-- /claim -->) and helped at 1024 (<!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-070 -->1.359–1.360×<!-- /claim -->). Eight copies of E4B's first MLP gained nothing (<!-- claim:g1w.e4b.native.speed@g1w-005 -->0.977×<!-- /claim -->).

**[Core ML and Core AI run at about the same speed, except with a 4-bit palette](coreml-coreai-same-codes/)** — Core ML ran at <!-- claim:g7.ml-over-ai.fp16.speed@g7-071 -->0.979–0.998×<!-- /claim --> Core AI's speed in FP16 and <!-- claim:g7.ml-over-ai.w8a8.speed@g7-072 -->0.962–0.967×<!-- /claim --> in 8-bit, but only <!-- claim:g7.ml-over-ai.four-bit.speed@g7-073 -->0.065–0.280×<!-- /claim --> with a 4-bit palette.

**[In Core ML, save 4-bit weights as direct INT4, not as a palette](coreml-direct-int4/)** — That reached <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-057 -->0.952–0.985×<!-- /claim --> Core AI's speed.

## Arithmetic and precision

**[ANE rounds every product in a matrix multiply, and attention over long prompts loses the small ones](ane-product-rounding/)** — A rule written down in advance gives ANE's outputs bit for bit on an M5 Pro and an M1 Pro. Attention with real inputs came out <!-- claim:rounding.error.base@rounding-001 -->4–17%<!-- /claim --> off. As a workaround, scaling the values by 64 brings that to about <!-- claim:rounding.error.v64@rounding-002 -->1.0%<!-- /claim --> at most, at almost no cost in speed.

**[A formula that predicts ANE's 4-bit gate outputs exactly](execution-model/)** — ANE adds up the integer codes first and applies the scale last. That gives all 7,163,904 recorded outputs from two real models. Our first version had the order reversed and missed 13 final outputs.

## Memory and disk

**[Calling ANE from Python uses more memory with every call](iosurface-per-call-growth/)** — 1,966,080 bytes per call, the size of one output. Two Swift programs did not show this.

**[Loading ANE models can fill your disk with deleted files](ane-compiler-service-disk/)** — Apple's compiler service held <!-- claim:g4a.disk.held@g4a-008 -->178.4 GiB<!-- /claim --> in <!-- claim:g4a.disk.held-files@g4a-007 -->29<!-- /claim --> deleted files. Ending it [freed the space](../workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service).

## How solid is each result?

| Finding | What it rests on, and what is open | Can you check it without a device? |
|---|---|---|
| [Qwen3-4B, fitted graphs](qwen3-4b-graph-capacity/) | Two runs at six prompt lengths. Speeds repeat closely; energy ratios move more between runs | Yes, from per-token times and power samples |
| [Qwen3-4B, three graph sizes](qwen3-4b-prefill-decode/) | One run. Which graph each length uses is known; other causes of the slowdown were not separated | Yes, the same way |
| [4-bit MLP as a service](w4a16-service-tradeoffs/) | One completed experiment. The GPU-sharing result has only one group with matched temperatures; energy is unknown | Yes, for the published speeds and sensor values; rerunning needs files that are not published |
| [First GPU comparison](ane-vs-gpu-prefill/) | A first look: 3 of 9 planned processes ran | Yes, for the ratios; rerunning needs files that are not published |
| [Export forms](ane-export-layout/) | Two sessions on single parts with random values. No complete layer or model yet | Yes; a rerun needs a device but no model |
| [Short decode calls](ane-short-decode-query/) | Repeated with 36 layers and with 1. The failing operation is unknown | Yes, for the recorded outcomes; a rerun needs the model and exporter |
| [4-bit preset on the GPU](coreai-palettized-weights-gpu/) | One preset, in one layer and in the complete model. The rejected operation is unknown | Yes, for the logs and speeds; a rerun needs the model |
| [Grouped scales in Core ML](coreml-grouped-scale-cpu/) | Seen with two weight shapes | Yes, for the records |
| [Grouped scales in Core AI](coreai-flattened-scale/) | Repeated, and the wrong values are predicted exactly. The internal cause was not observed | Yes, for the records |
| [Splitting grouped weights](split-decomposition-cost/) | Three processes on each side. Why it is slower is unknown | Yes, from per-call times |
| [Wrong scale in a multiply](coreai-qdq-multiply-scale/) | Repeated in Core AI and Core ML; one rule predicts every wrong value. The internal cause was not observed | Yes, from raw outputs; a rerun needs no model |
| [8-bit activations](quantized-speedup-conditions/) | Synthetic chains, one real MLP and one real projection. The causes were not separated | Yes, from per-call times |
| [Core ML and Core AI](coreml-coreai-same-codes/) | One 4-bit format in Core ML. Where its time goes is unknown | Yes; a rerun needs the checkpoint |
| [Direct INT4](coreml-direct-int4/) | Two palette forms and direct INT4. One comparison spans two test sessions | Yes; a rerun needs the checkpoint |
| [Rounding of products](ane-product-rounding/) | Predicted in advance, on two Macs, in Core AI and Core ML. Its effect on a complete model is simulated | Yes, from published inputs and outputs; a rerun needs no model |
| [4-bit formula](execution-model/) | Two real models, every recorded output. One kind of graph, on one Mac | Yes, for the counts; the full outputs are not published |
| [Memory growth from Python](iosurface-per-call-growth/) | Measured from Python. The cause is unknown, and long Swift runs were not tested | Yes, for the ratios and sizes |
| [Compiler service and disk space](ane-compiler-service-disk/) | One machine and one macOS build. There is no small reproduction yet | Yes, for the sizes and free space |

## What these results do not show

- **The limits of the hardware.** The numbers describe particular programs. The Python, Swift and complete-model tests use different code and graphs, so do not compare across them to judge the chip.
- **What runs inside ANE.** We did not establish that it computes in physical INT8, or that every operation of a graph runs there.
- **Text quality.** It was not evaluated for a complete model.
- **Other chips and versions.** An M1 Pro repeated the rounding, multiply and layout tests. Nothing else was repeated on another chip.

Some tables include variants that failed their accuracy checks. A time in a table does not mean the output was right.
