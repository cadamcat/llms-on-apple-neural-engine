# Coreai-models' 4-bit iOS preset runs on the GPU instead of ANE, without an error

We exported Qwen3-4B with coreai-models' default 4-bit preset for iOS and asked Core AI to prefer ANE. The ANE compile failed, but the host got no error: the model ran on the GPU and its first output was correct, so only the system log shows what happened. It was slow there too. After a <!-- claim:g6.n.1024@g6-014 -->1K<!-- /claim --> prompt it generated <!-- claim:g6.w4.decode.1024.rate@g6-015 -->2.87 token/s<!-- /claim -->; the FP16 model on ANE ran at <!-- claim:g6.w4.fp16-faster-decode@g6-016 -->5.1–8.1×<!-- /claim --> its speed.

## What happens

For iOS, coreai-models compresses Qwen3-4B with the preset `4bit_weight_palettized_group32`: every projection weight becomes a 4-bit index into a table of 16 values, one table per 32 output channels. We loaded it through Core AI with `preferredDevice=NeuralEngine`. It passed the ANE compiler's validation, then failed to compile for ANE, and Core AI carried on and ran it on the GPU. The first output matched a CPU calculation from the same 4-bit codes.

```text
[proxy compileModel:...] returned success=0 : ... error=Error Domain=com.apple.appleneuralengine.compiler Code=1 ... NSUnderlyingError ... Code=22
MPSGraphANEUtils.mm:993: ANE compilation failed! Error = <private>
```

No log line says that it fell back, and the program sees no error. Checking the output alone would not reveal it.

## The same export with and without compression

We exported one layer twice with the same settings, changing only the compression. Each ran in a new process, with the system log recorded from before it started.

| Bundle | ANE validation | ANE compile | ANE requests | Metal shader compilations | 4 tokens per call against 8 |
|---|---|---|---:|---:|---|
| FP16 | completes | succeeds | 8 | 0 | same logits |
| 4-bit palette | completes | fails | 0 | 6 | same logits |

## The complete model

We then loaded the complete model with this preset, for prompts of 1K and 4K tokens. Both logs show <!-- claim:g6.w4.admission-ane-requests@g6-001 -->0<!-- /claim --> ANE requests and up to <!-- claim:g6.w4.metal-compiles@g6-002 -->259<!-- /claim --> Metal shader compilations, and the ANE power counter recorded no energy in any of the six measured blocks. It generated <!-- claim:g6.w4.decode.1024.rate@g6-003 -->2.87 token/s<!-- /claim --> after a <!-- claim:g6.n.1024@g6-004 -->1K<!-- /claim --> prompt and <!-- claim:g6.w4.decode.4096.rate@g6-005 -->1.29 token/s<!-- /claim --> after <!-- claim:g6.n.4096@g6-006 -->4K<!-- /claim -->. FP16 on ANE generated at <!-- claim:g6.w4.fp16-faster-decode@g6-007 -->5.1–8.1×<!-- /claim --> that speed and read the prompt at <!-- claim:g6.w4.fp16-faster-prefill@g6-008 -->5.2–7.0×<!-- /claim -->. At <!-- claim:g6.n.1024@g6-010 -->1K<!-- /claim -->, the system GPU counter recorded <!-- claim:g6.w4.decode.1024.gpu-energy@g6-009 -->5.1 J/token<!-- /claim --> per generated token. The first output matched a CPU model built from the same codes (KL <!-- claim:g6.w4.reference-kl@g6-011 -->0.00004<!-- /claim -->); compared with the FP16 model, compression itself changed it by KL <!-- claim:g6.w4.quantization-kl-1k@g6-012 -->0.26<!-- /claim --> at <!-- claim:g6.n.1024@g6-013 -->1K<!-- /claim -->. [Conditions](../qwen3-4b-graph-capacity/METHOD.md#repeat-and-query-width-conditions-and-limits) · [Records](../../results/historical/g6-qwen3-4b/)

These times show a graph built for ANE running on the GPU. They say nothing about 4-bit speed on ANE, or about a 4-bit model built for the GPU.

## A later check of one part

**(2026-12-22)** On macOS 27.2.1 with coreai-torch 0.4.4, [a single MLP in the same format](../ane-export-layout/) compiles for ANE and makes a request in every call. It takes <!-- claim:layout.mlp.w4.64.width-ms@layout-001 -->0.62 ms<!-- /claim --> per 64 tokens, against <!-- claim:layout.mlp.fp16.64.width-ms@layout-002 -->1.11 ms<!-- /claim --> in FP16. We have not retested a complete layer with attention, so we do not know whether the preset now runs on ANE.

## What this does not show

We tested one preset, with tables shared by 32 channels, on one Mac: macOS 27.0 (26A428), coreai-models 7304c47, coreai-torch 0.4.2. We did not load the `group8` preset, the macOS `4bit` preset or the mixed 4/8-bit configuration. The log hides the compiler's error text, so we do not know which operation it rejected. This is a different problem from [the wrong values with grouped scales](../coreai-flattened-scale/), where the graph did run on ANE.

## Reproduce

```sh
python findings/coreai-palettized-weights-gpu/repro/verify.py
python scripts/verify_g6.py
```

The first command checks the two one-layer exports: their settings, the compile results, the ANE requests and the matching logits. The second recomputes the complete-model results. The [reproduction guide](repro/README.md) has the export and device steps.
