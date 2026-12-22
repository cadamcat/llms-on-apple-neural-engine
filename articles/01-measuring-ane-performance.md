# How we check that a quantized model really runs faster on ANE

English | [中文](zh/01-如何验证ANE的量化加速.md)

2026-09-10 · [Series index](README.md)

## In short

Asking for ANE and seeing a shorter time does not prove that quantization made ANE faster. The model may have run elsewhere, or returned wrong values. This article shows what we check before we trust a time, using a synthetic chain of 128 convolutions. On an M5 Pro, the 8-bit and 4-bit versions reach about 35 T operations per second, about 1.86–1.87× the speed of FP16. That shows that quantization can speed up this graph on ANE. It does not show where each operation runs, whether the hardware computes in INT8, or that a full model gains.

## 1. What the speed counts

The test is a chain of 128 convolutions with a fixed shape of `[1,512,64,64]`. Each layer is a 512×512 pointwise convolution over 4096 positions. We count its work as

`2 × depth × 512² × 4096`

The 2 counts one multiplication and one addition; it is not a number of device instructions. With 128 layers, this gives 274,877,906,944 operations, about 0.2749 T. With 2 layers, it gives 4,294,967,296. The speed in T ops/s is this work divided by the median time of a call. For example, 274,877,906,944 operations in about 7.84 ms make about 35.06 T ops/s. Only the convolutions are counted, but the time also includes the quantize steps, slices and additions. The result tells you how fast this graph finishes. You cannot turn it into tokens per second.

The weights come from Hadamard matrices, with rows permuted and signs flipped in each layer, and can be rebuilt from a seed. They are only ±1 times one shared scale, so they cover neither all 4-bit values nor the scales of a real model. The input has only 16 different vectors, repeated over 4096 positions. This makes the correct answer easy to compute and to compare byte for byte, but it does not look like real LLM data. [Methods](../docs/METHODS.md)

## 2. Each version needs its own correct answer

FP16, W8A8 (8-bit weights and activations) and A8W4 (4-bit weights, 8-bit activations) start from the same weights. The last two also quantize and dequantize the activations between layers (QDQ), so the three graphs compute slightly different things. The FP16 reference adds in FP32 and rounds to FP16 at the end of each layer. The quantized reference uses the declared scales, rounds to FP16 in between, and rounds to 8 bits with ties going away from zero (RZA). A second one with ties to even (RNE) only helps to explain differences; it does not decide whether a run passes.

That W8A8 and A8W4 are about equally fast here does not mean that they would be with real weights, or that their quality is the same. Splitting a convolution also changes where values are rounded, so the split and unsplit versions each have their own reference, fixed in advance.

![The workload and the saved files are fixed first; then come the checks of the output, the resources and the device, and only then the timing.](../docs/figures/evidence-pipeline.svg)

Figure 1. The order of the checks. A version with wrong output, or one that ran on the CPU or left too little evidence, is recorded but not timed.

## 3. Four calls that test the output

Before any timing, each process makes four calls: the normal input, all zeros, the input with its sign flipped, and the normal input again. Flipping the sign should flip the output of the convolution chains and the grouped-weight tests, and leave the multiply tests unchanged. The repeated call must match byte for byte, and zeros must give zeros. All outputs must be finite, and where we allow a small error, at least 25% of the values must be nonzero. The allowed relative L2 error is 0.01 for 2 layers and 0.05 for 128. The grouped-weight and multiply tests must be exact.

This catches outputs that are zero, have the wrong sign or change between calls. It does not prove that every input gives the right answer. It does filter out real cases: Core AI's `group-native64` ran on ANE with wrong values, so it was not timed. Both grouped-weight versions in Core ML gave the right values, but ran on the CPU.

## 4. Check the saved file, not the code that made it

The Python object before conversion is not what runs. For Core ML, we load the saved file again, follow the connections between its operations, note which weights each convolution really reads, and decode the weights, scales and zero points ourselves. For Core AI, we read the saved bytecode and check its INT8 weights or 4-bit indices. If we do not recognise a format, for example because the optimizer changed it, the check fails.

So we know that the saved model really contains low-bit weights, rather than that we asked for them. It also showed that the two toolkits store grouped weights differently. Core ML saves signed INT4 with a scale per block, and Core AI saves 4-bit indices, an INT8 table and scales. The same test can therefore run different code on the device. We record the path and SHA-256 of every file and check them again later.

## 5. Supported, preferred and really used are three different things

For Core ML, we save the compute plan, which lists the supported and preferred device of each operation. Separately, we record the system log of the process, and every one of the four calls must contain a successful ANE request. For Core AI, we ask for ANE, record which function was loaded, and check the log in the same way. Core AI does not tell us where each operation ran.

The saved graph shows what was asked for. The preferred device shows what the compiler intends. A request in the log shows that ANE took part in that call. None of them shows that every operation ran on ANE, or that the hardware computed in INT8. Our reports list these separately.

## 6. What the 35 T ops/s mean

We used an Apple M5 Pro with macOS 27.0 build 26A428, Xcode 27.0, coremltools 9.0 and coreai-torch 0.4.1 / coreai-core 1.0.0b2. Each version ran in three processes. After the four checks, each process made 10 warmup calls and 30 timed ones. The versions ran in forward, reverse and forward order. [Every call](../results/fresh/throughput.json)

| Version | Median time per call, over three processes (ms) | Speed (T ops/s) |
|---|---:|---:|
| Core ML FP16 128 | 14.768–15.115 | 18.19–18.61 |
| Core ML W8A8 128 | 7.934–8.052 | 34.14–34.65 |
| Core AI FP16 128 | 14.631–14.662 | 18.75–18.79 |
| Core AI W8A8 128 | 7.839–7.865 | 34.95–35.06 |
| Core AI A8W4 128 | 7.833–7.837 | 35.07–35.09 |

The time covers the whole call from Swift, including the runtime and waiting. Copying, checking and saving the output are not included, and the log recording stops before the warmup. So this is not the time of the computation on ANE alone.

"About 35 T ops/s" is the speed of W8A8 and A8W4 through Core AI; the fastest process, with A8W4, reached 35.09. FP16 reached about 18.8, so the quantized chain ran at about 1.86–1.87× its speed. This is not ANE's peak or the speed of a full model. It also depends on the test itself. With the same shapes, but weights of which <!-- claim:g1w.weights.zero-fraction@g1w-001 -->73.63%<!-- /claim --> are exactly zero, FP16 runs at <!-- claim:g1w.density.old.speed@g1w-002 -->1.88×<!-- /claim --> its speed here, and A8W4's speed relative to FP16 falls from <!-- claim:g1w.codebook.old.a8-over-fp16@g1w-003 -->1.89×<!-- /claim --> to <!-- claim:g1w.codebook.full.a8-over-fp16@g1w-004 -->1.36×<!-- /claim -->. With fewer layers the gain shrinks as well: with one layer, A8W4 runs at only <!-- claim:g1w.depth.both-1.speed@g1w-005 -->0.86×<!-- /claim --> the speed of W4A16, which has 4-bit weights and FP16 activations. [When 8-bit activations help](../findings/quantized-speedup-conditions/). The 30 calls in one process are not independent, and the range over three processes is not a confidence interval.

![Speed of the five versions: bars show the median of three processes, with the speed relative to FP16 on the right.](../docs/figures/throughput-by-process.svg)

Figure 2. Each bar is the median of three processes, and its label gives the full range. The ratios on the right compare each quantized version with FP16 from the same round. [Data behind the figure](../docs/figures/manifest.json)

## 7. Try it, or recompute it

On a supported Mac:

```sh
uv sync --locked --extra apple
.venv/bin/ane-scope run --suite throughput --output runs/my-throughput
.venv/bin/ane-scope verify runs/my-throughput
.venv/bin/ane-scope report runs/my-throughput
```

The output directory must be new. If exporting, compiling or running fails, or the evidence is damaged, the run is recorded as failed. A version with wrong output, or without ANE requests, is recorded but not timed. A successful exit code therefore does not mean that every version ran faster: look at `manifest.json`, at `admission.json` in each process directory, and at the number of timed calls. The run saves its source code, data and file hashes, so you can tell later exactly what ran.

Without a device, you can recompute the speeds from the recorded calls as `source_ops / (p50_ms × 10^9)`. That checks our arithmetic, not whether ANE was used. The [reproduction guide](../docs/REPRODUCING.md) covers installation, working offline and resource limits. Nothing downloads a model. These commands check the published tables:

```sh
.venv/bin/python scripts/summarize.py
.venv/bin/python results/historical/tests/verify_historical.py
```

The [next article](02-group-quantization-and-split.md) looks at 4-bit weights with several scales per output channel, and what it costs to run them. A [later one](04-w4a16-service-tradeoffs.md) runs a 4-bit MLP for longer and measures heat and its effect on other GPU work.
