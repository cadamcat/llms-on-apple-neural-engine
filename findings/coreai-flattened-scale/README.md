# Core AI returns wrong values for weights with several scales per output channel

In a small test graph with two scales per output channel, Core AI ran on ANE without an error and got 1921 of 4096 values wrong. The wrong values are exactly what you get by using only the first 64 entries of the scale table, one per output. [Splitting the weights](../../workarounds/#1-split-grouped-weights-into-per-output-channel-scales) so that each part has one scale gives the right answer.

## What happens

The test is a `[64, 64, 1, 1]` signed-INT4 convolution with two scales per output row, each covering 32 inputs, and an identity input. We read the saved file back: its 4-bit indices, lookup table, two-dimensional scale table and connections are all correct. ANE requests were made in all four test calls.

The output is still wrong: **1921 of 4096 values** differ from the correct result, a relative L2 error of **0.450247**.

## What the wrong values match

Before comparing, we wrote down a guess at the mistake and computed what it would give:
*read the two-dimensional scale table as one long list, and use its first 64 entries as one scale per output row.* We then compared both versions of the layer with the correct result and with this guess:

| Case | Against the correct result | Against the guessed mistake |
|---|---|---|
| `coreai-group-native64`, scales as they are | wrong, L2 0.450247, 1921 mismatches | **exact match, L2 0, 0 mismatches** |
| `coreai-group-split32`, weights split | exact match, L2 0 | differs, L2 0.450393, 1921 mismatches |

The wrong output matches the guess in every value, and the correct output does not match it.

Both versions made ANE requests in every test call. **Running on ANE does not mean the answer is right**, so our records keep the two checks apart.

## Reproduce

The [reproduction](repro/README.md) has the original exporter, Swift host, synthetic inputs and recorded outputs. Check those outputs without a device:

```sh
python findings/coreai-flattened-scale/repro/verify.py
```

Its README lists the environment, the device commands and the status of the upstream report. We have not rerun its small device program; the outputs come from the original test.

## What this does not show

The match tells us what the result looks like, not where the mistake happens: we did not see inside the compiler or ANE. Core AI and Core ML store these weights differently and [fail in different ways](../coreml-grouped-scale-cpu/), so this does not point to a part they share.

This was coreai-torch 0.4.1 on one Mac. Earlier results for 0.4.1 and 0.4.2 are in [quantization-expected-results.json](../../results/historical/quantization-expected-results.json); we have not repeated the 0.4.2 test.

## Evidence

- [smoke.json](../../results/fresh/smoke.json) — the `coreai-group-*` cases, with the guessed mistake under `flattened-scale-hypothesis`
- [MEASUREMENTS.md](../../docs/MEASUREMENTS.md) — the table of all small test cases
- [The exporter that builds these graphs](../../src/ane_scope/_coreai.py)
