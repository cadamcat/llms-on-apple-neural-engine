# Splitting grouped weights makes a layer about four times slower

Weights with several scales per output channel did not work on ANE directly, so [one workaround](../../workarounds/#1-split-grouped-weights-into-per-output-channel-scales) is to split a convolution into smaller ones and add up the results. The answer is right, but in a synthetic test on Core AI the split version took about four times as long.

## What happens

We took one convolution with 512 inputs, split it into sixteen with 32 inputs each, and gave each one scale per output channel. Their results are then added in pairs in FP16. This is a synthetic test on Core AI, separate from [the Core ML case](../coreml-grouped-scale-cpu/) that makes splitting necessary.

With exact arithmetic, both versions compute the same thing. On ANE, the split one runs at about a quarter of the speed:

| Case | Processes | Median time per call (ms) |
|---|---:|---:|
| `coreai-a8w4-2` (one convolution, 512 inputs) | 3 | 0.432–0.446 |
| `coreai-a8w4-split32-2` (16 × 32 inputs, then added) | 3 | 1.764–1.772 |

The unsplit version ran at **3.96–4.10×** the speed of the split one: 4.10×, 4.05× and 3.96× in three pairs. An earlier single pair gave 4.44×; it is a separate test and not part of this range.

![Time per call of the unsplit and split versions in three pairs; the split one takes about four times as long.](../../docs/figures/split-latency.svg)

Both versions gave the correct output and made ANE requests in every checked call. Splitting costs time, not accuracy.

## Why each version has its own reference

The same formula written as another graph rounds in other places. The split version rounds to FP16 after every part and every addition, while the unsplit one rounds once, at the layer's output. Checking both against one reference would be wrong, so each has its own, fixed in advance, with ties rounded away from zero after each part and addition. This extra rounding is part of what splitting changes.

![Two-layer wide and split graphs use the same K512 weights but different partial-sum and reduction boundaries.](../../docs/figures/split-structure.svg)

Per layer, that is 16 convolutions and 15 additions instead of 1 convolution. The test has two layers with one 8-bit QDQ between them and none at the end, and one call runs the whole graph.

## Reproduce

```sh
.venv/bin/ane-scope run --suite split --output runs/my-split
.venv/bin/ane-scope verify runs/my-split
```

This runs three pairs of processes, in forward, reverse and forward order, each with 10 warmup calls and 30 timed ones. Without a device, recompute the ratios from the recorded calls:

```sh
python scripts/summarize.py
```

## What this does not show

**Why it is slower.** The number of convolutions, the extra rounding, the additions, the compiler's choice of code for small convolutions and the scheduling all change together. The data show that the whole split graph is about four times slower on this Mac, not which part is responsible.

Finding out would take a planned experiment that changes one thing at a time and repeats in reverse order. It is listed in [RESEARCH.md](../../docs/RESEARCH.md) and has not been done.

**Real weights.** The weights are ±1 times one shared scale, and 16 input vectors repeat over 4096 positions. That makes the correct answer easy to compute, but real models have more varied scales.

## Evidence

- [split.json](../../results/fresh/split.json) — every measured call
- [MEASUREMENTS.md](../../docs/MEASUREMENTS.md) — the recomputed table
- [METHODS.md](../../docs/METHODS.md) — how the test runs, and its references
