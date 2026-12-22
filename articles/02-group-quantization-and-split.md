# Group-quantized weights on ANE: what runs, what breaks and what splitting costs

English | [中文](zh/02-分组量化如何改变ANE的执行图.md)

2026-09-10 · [Series index](README.md)

Many 4-bit models give each output channel several scales, one per group of inputs. That affects more than the size of the file. In our tests, Core ML ran such weights on the CPU, and Core AI ran them on ANE with wrong values. Splitting the weights gives the right answer on ANE through Core AI, but takes about four times as long in a synthetic test.

## 1. A correct file is only the first step

Group quantization is usually described as a way to store weights: a few input channels share a scale, and each code is multiplied by it. On Apple's stack, three more questions follow. Is the saved file right? Does the compiler accept this kind of scale? And does the model really run on ANE? A successful export and a correct result on the CPU answer only the first.

We use two synthetic tests. The one for speed is a chain with 512 channels, seeded Hadamard weights, and inputs repeated over 4096 positions. The one for compatibility is small: 64 inputs, 64 outputs, grouped weights and an identity matrix as input. They answer different questions, and neither measures the quality of an LLM. [Methods](../docs/METHODS.md)

## 2. What a group scale is

Take one output channel with 64 signed INT4 weights. Our small test divides them into two groups of 32, each with its own scale, `s₀` or `s₁`:

$$ W = \mathrm{concat}(s_0q_0, s_1q_1),\qquad (Wx)_o = \sum_{g\in\{0,1\}} s_g\sum_{k\in g}q_{o,k}x_k . $$

These scales belong to the weights. There is one for each group of inputs in each output channel, not one for the whole output channel, and they have nothing to do with activations.

This is why splitting works. Written as two convolutions with 32 inputs each, every convolution needs only one scale per output channel:

$$ W x = (s_0q_0)x_0 + (s_1q_1)x_1. $$

With exact arithmetic, the result is the same. For 512 inputs, one layer becomes 16 convolutions and 15 additions, and two layers become 32 convolutions and 30 additions.

![Two layers with one 512-input convolution each, compared with sixteen 32-input convolutions per layer whose results are added in FP16.](../docs/figures/split-structure.svg)

Figure 1. Each version is one graph and runs in one call. The split one has 32 convolutions, 30 additions and one QDQ between its two layers. The small compatibility test is drawn separately below.

These are operations inside one exported model, not separate calls.

The same formula does not give the same bits. The split version rounds to FP16 after every part and every addition, and the unsplit one does not. Each is therefore checked against its own reference, fixed in advance. [Details](../docs/METHODS.md)

## 3. Without groups, quantization does help

In a chain of 128 layers with one shared scale, Core AI reaches 34.95–35.06 T ops/s with W8A8 and 35.07–35.09 with A8W4, about 1.86–1.87× the speed of FP16. All versions gave correct outputs and made ANE requests. [Every call](../results/fresh/throughput.json)

So low-bit weights can run faster on ANE, at least for this graph, chip and software. The weights are only ±1 and their scale is simple, so this says nothing about real 4-bit checkpoints, tokens per second or energy. We also cannot see where each operation ran, or whether the hardware computed in INT8.

## 4. What splitting costs

We ran the same two-layer A8W4 graph through Core AI, once with 512-input convolutions and once split into groups of 32. Both gave correct outputs and ran on ANE. Each version ran in three processes with 10 warmup calls and 30 timed ones, and the order changed between rounds. The unsplit version ran at 4.10×, 4.05× and 3.96× the speed of the split one, a range of 3.96–4.10×. It took 0.432–0.446 ms per call, and the split one 1.764–1.772 ms. [Measurements](../docs/MEASUREMENTS.md)

This does not mean that group quantization always costs a factor of four. Splitting adds convolutions and additions, and it also changes how the compiler combines and schedules them, which code runs for small convolutions, and where values are rounded. We have not separated these effects. We only know that the whole split graph is much slower on this Mac.

An earlier run, with one process per version, gave 4.44×. It is [a separate test](../results/historical/selected-evidence.json) and not part of the range above. We do not know why the two differ.

![Time per call in three pairs of processes: about 0.43–0.45 ms unsplit and 1.76–1.77 ms split.](../docs/figures/split-latency.svg)

Figure 2. Each line connects the two versions from one round; it does not show a change over time. The earlier 4.44× is not included. [Data behind the figure](../docs/figures/manifest.json)

## 5. Core ML and Core AI fail in different ways

**Core ML.** The small test uses `[64,64,1,1]` signed INT4 weights with two scales per output row. Core ML saves them correctly and gives the right output, but runs them on the CPU, whether split or not. The reasons differ. Unsplit, only the CPU is listed as supported. Split, both the CPU and ANE are listed, but Core ML prefers the CPU, and none of the four test calls made an ANE request. So "supported" does not mean "used".

**Core AI.** Core AI runs the unsplit version on ANE and gets it wrong, with a relative L2 error of 0.450247. The output is exactly what you get if the two-dimensional scale table is read as one flat list. The split version is exactly right, also on ANE. This suggests that the wrong scales are used, but we have not seen where. The two toolkits store these weights differently, so there is no reason to assume one shared bug. [Details](../findings/coreai-flattened-scale/)

**A real piece of a model.** For a piece of Gemma with 15360 outputs, Core ML's compiler said why it refused: ANE supports only one scale per output channel or per tensor. [The message](../results/historical/coreml-native-k64-rejection.json). Split, that piece did run on ANE, while our small split test runs on the CPU. The two differ in size, weights and scales, so we do not know which of these matters.

## 6. What we saw, and what might explain it

The explanations in this table have not been tested.

| What we saw | How we know | Possible explanation | Still open |
|---|---|---|---|
| Core ML computes the unsplit weights correctly, on the CPU | Correct file and output; no ANE request | The compiler does not accept scales that change along the inputs | Is it the grouping, the QDQ, the layout or a combination? |
| Core AI gets the unsplit weights wrong, as if it read the scales as a flat list | Wrong output and ANE requests in the same calls | The lookup-table path picks the wrong scale for a group | Which step inside does this? |
| Core AI gets the split weights right, on ANE | Correct output and ANE requests | One scale per output channel is easier for it to handle | How much do the additions, scheduling and choice of code each cost? |
| Unsplit runs at about four times the speed of split | Times from three pairs of processes | Small convolutions, additions or scheduling cost more | What does each operation cost, and which could be combined? |

A correct file, a run on ANE, INT8 arithmetic in the hardware and a good model are four different things, and each needs its own evidence. If the output is wrong or ANE was not used, we do not compare the speed.

## 7. Try it, and what to test next

Use the [locked environment](../docs/REPRODUCING.md) and new output directories:

```sh
.venv/bin/ane-scope run --suite split --output runs/article-split
.venv/bin/ane-scope verify runs/article-split
.venv/bin/ane-scope run --suite compatibility --output runs/article-groups
.venv/bin/ane-scope verify runs/article-groups
```

These run one after another. Versions with wrong output, or without ANE requests, are recorded but not timed. Without ANE, `.venv/bin/python scripts/summarize.py` recomputes the tables from [every recorded call](../results/fresh/split.json).

Next, change one thing at a time while keeping the data the same: the 8-bit inputs, the size of the groups, or how the parts are added. If you change the kind of scale, first check that the weights still decode to the same values. If they do not, report the effect on quality separately. Real 4-bit weights, dense activations, other shapes, chips and versions all remain to be tested.

A [later article](04-w4a16-service-tradeoffs.md) runs a real 4-bit MLP for longer and measures heat and its effect on other GPU work.
