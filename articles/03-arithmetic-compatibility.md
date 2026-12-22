# When ANE's output differs: rounding, a wrong scale, or a worse model?

English | [中文](zh/03-ANE算术兼容性.md)

2026-09-10 · [Series index](README.md)

**Before you call an output wrong, say what you compare it with.** We found two very different kinds of difference on ANE. One disappears once you use the right rounding rule. The other is a real error: it appears even with numbers that need no rounding. Calling both "8-bit precision loss" would hide what needs fixing.

This article shows how we build a correct answer to check against, using our convolution chains, quantized multiplies and grouped weights. The main tests ran on an M5 Pro with macOS 27.0 build 26A428, Xcode 27.0, coreai-torch 0.4.1 / coreai-core 1.0.0b2 and coremltools 9.0. We say so where a result comes from an earlier run.

## 1. An error is always an error against something

We measure error as relative L2:

```text
relative_L2(actual, reference) = ||actual − reference||₂ / ||reference||₂
```

It tells you how far apart two outputs are. It is not the share of wrong values, or of wrong tokens. It does not work if the correct answer is zero, so for a zero input we simply require a zero output.

There are three things you may want to know. Did the device compute the quantized graph correctly? Compare it with a correct calculation of that graph. How much did quantization change the values? Compare it with FP16. Is the model still good? Measure KL, NLL or a task. The first two can help explain the third, but cannot replace it.

A correct calculation also has to say where it rounds. You can add in FP32 and round once, round every part to FP16, or round to 8 bits in between. All three follow the same formula and give different results. [Our reference code](../src/ane_scope/references/prepare.py) writes out every step. [Methods](../docs/METHODS.md)

![Did the device compute it correctly, how much did quantization change it, and is the model still good? Each question needs its own comparison.](../docs/figures/arithmetic-levels.svg)

Figure 1. Three separate questions. Choosing another reference changes the comparison, not what the device returned.

## 2. How to round a tie can change the end of a long chain

Take 8-bit quantization with zero point 0 and scale 0.125. It divides `x` by the scale, rounds to an integer and cuts off at the INT8 range. If the result lies exactly halfway between two integers, there are two common rules:

| Input x | x / scale | Ties to even: RNE | Ties away from zero: RZA |
|---:|---:|---:|---:|
| 0.0625 | 0.5 | 0 | 1 |
| −0.0625 | −0.5 | 0 | −1 |
| 0.1875 | 1.5 | 2 | 2 |

RZA rounds to the nearest value and, at a tie, picks the one farther from zero. It does not cut toward zero. Both rules use the same scale and the same 8 bits and differ only at ties. But the result goes into the next convolution and is rounded again, so in a long chain the difference can spread.

In an early run, the <!-- claim:g1w.qdq.ties-even-mismatches@g1w-001 -->128<!-- /claim -->-layer W8A8 chain was **0.232654** away from our RNE reference, so we did not time it. We then compared the same output with a reference that changed nothing but the tie rule. Against RZA, the difference was only about **0.000091523**.

**The output had not improved; we had found a better description of it.** Choosing a reference after seeing the output proves little. So that run still counts as failed. We then fixed a new input (seed 20260912), both references and the same limits in advance, and only then ran the new test. [Record of the early run](../results/historical/arithmetic-reference-evidence.json)

The new test agreed with RZA. So do the [main speed tests](../results/fresh/throughput.json):

| The same <!-- claim:g1w.qdq.ties-even-mismatches@g1w-002 -->128<!-- /claim -->-layer W8A8 output | Relative L2 |
|---|---:|
| Against RZA, chosen in advance | 0.000109 |
| Against RNE, for comparison only | 0.211 |

Core ML and Core AI both give these values, and so does A8W4 through Core AI. In [`throughput.json`](../results/fresh/throughput.json), `numerical.comparisons` and `RNE-not-gate.comparisons` carry the same output hash, which shows that both rows are about one output. RNE does not decide whether a run passes.

This tells us which rule fits this chain, not that ANE always rounds this way. Our reference for the chain still uses RNE when it converts to FP16, while the one for split convolutions uses RZA there too. And a small difference of 0.000109 remains. [Where each reference rounds](../docs/METHODS.md)

A later test covered every possible input for a single step. We gave one Core AI QDQ on ANE all <!-- claim:g1w.qdq.finite-values@g1w-003 -->63,488<!-- /claim --> finite FP16 values at scale 1. Every result matched RZA. RNE would have differed for <!-- claim:g1w.qdq.ties-even-mismatches@g1w-004 -->128<!-- /claim --> of them, the ties such as ±0.5 and ±2.5. [Recorded counts](../results/historical/g1w-e4b-mobile-qat/evidence.json)

![The same W8A8 output from Core AI is about 0.000109 away from the RZA reference and 0.211 from the RNE one.](../docs/figures/rounding-reference.svg)

Figure 2. The axis is logarithmic. Both points describe one output from the first process. They compare two references; nothing was fixed or made faster in between. [Data behind the figure](../docs/figures/manifest.json)

## 3. Correct quantized output can still be far from FP16

In that new test, the W8A8 output was about **0.68** away from the FP16 output, relative to FP16. It was also very close to its own RZA reference. Both can be true: ANE computed the quantized graph correctly, and the quantized graph is simply a different calculation. [Source and definition](../results/historical/arithmetic-reference-evidence.json)

The same goes for the [35 T ops/s chain](01-measuring-ane-performance.md). It shows that ANE can compute a quantized graph correctly and faster. The <!-- claim:g1w.qdq.ties-even-mismatches@g1w-005 -->128<!-- /claim -->-layer chain has no language task, attention, KV cache or vocabulary, so its 0.68 does not mean that a model would lose 68% of anything.

So we keep two separate limits, one for "computed correctly" and one for "still a good model". A better reference does not change any measured KL, NLL or MLP quality. It tells you where to look next: at how the graph runs, or at how the model was quantized.

## 4. A multiply that is wrong without any rounding

To rule out rounding, we made a smaller test: `g = 2` times `u = 8`, which should be 16. Both inputs are quantized and dequantized (QDQ) before the multiply.

With scales 0.5 and 2, both inputs become exactly 4. That is far from the INT8 limits and not a tie, so converting back must give 2 and 8. For comparison, we also use scale 2 for both, which gives exactly 1 and 4. RNE and RZA agree on all of these.

Each version got the normal input, zeros, the flipped sign and a repeat. For the normal input:

| Core AI graph | Input scales | L2 error | Largest error | ANE requests in all four calls |
|---|---|---:|---:|---|
| `equal` | 2, 2 | 0 | 0 | Yes |
| `unequal` | 0.5, 2 | 0.75 | 12 | Yes |
| `reverse_order` | 0.5, 2 | 3.0 | 48 | Yes |
| `explicit_q` | 0.5, 2 | 0 | 0 | Yes |

`reverse_order` builds the two inputs in the other order and should still give 16. `explicit_q` writes the quantize step out as divide, round, clamp and cast, and keeps the dequantize step. It is correct here, so another way of writing the graph can avoid the error. We did not test it with other inputs or measure its speed. [The code](../src/ane_scope/_coreai.py) · [All four results](../results/fresh/smoke.json)

So the error depends on how the graph is written, and rounding cannot explain it. That it changes with the build order suggests that something goes wrong with the scales during compilation, but these results alone do not show what.

A later test found the rule. The wrong outputs are 4 and 64; the recorded hashes identify them, because all values in each output are equal. Both inputs have the code 4, and both were converted back with one scale: 0.5 if `g` was built first, 2 if `u` was. Another small graph computes `Q_out(a × Q_1/16(b))` for an input of ones. It returns 1, 2, 4 and 8 as the output scale goes from 1/16 to 1/2, which is `b`'s code converted back with the output scale. Limiting the product to the range of the output step makes all four correct. One rule covers every wrong value in both tests: an input is converted back with another step's scale. We found it from the outputs, not by looking inside. [The finding](../findings/coreai-qdq-multiply-scale/) adds a released QAT model with the same problem, the limits of both workarounds, and a Core ML test that gives the same wrong values on ANE and correct ones on the CPU (added 2026-09-15).

The log shows that ANE took part in these calls, not which part of the hardware or software made the mistake. We tested only coreai-torch 0.4.1 here. An earlier comparison of 0.4.1 and 0.4.2 is in the [version table](../results/historical/quantization-expected-results.json), with its [sources](../results/historical/quantization-provenance.json).

![The multiply test with equal scales, different scales, the inputs built in reverse order, and the quantize step written out.](../docs/figures/qdq-scale-controls.svg)

Figure 3. The errors are for the normal input; the ANE column requires a request in all four calls. None of these inputs is a tie or gets cut off.

## 5. Grouped weights: guess the mistake, then test the guess

Another small test has 64 inputs and 64 outputs, two scales per output row, and an identity matrix as input. Each output value then shows exactly one weight, so no long sums get in the way.

Through Core AI, the saved 4-bit indices, lookup table, scales and connections are all correct. Yet **1921 / 4096** output values are wrong, with a relative L2 error of **0.450247**. We guessed what might have happened: the two-dimensional scale table is read as one flat list, and its first 64 values are used as one scale per row. We computed what that would give, and it matches ANE's output exactly. The version with split weights is exactly right. [Both comparisons](../results/fresh/smoke.json)

So the guess predicts every wrong value, and a correct version does not match it. That still does not show us what happens inside. Core ML stores these weights in another way and computes them correctly, but on the CPU, so it does not tell us whether that form would be right on ANE. The [second article](02-group-quantization-and-split.md) covers which device runs what.

## 6. Check it yourself

Without a device, check the published tables and records:

```sh
.venv/bin/python scripts/summarize.py
.venv/bin/python results/historical/tests/verify_historical.py
.venv/bin/python -m unittest discover -s tests -v
```

The first command checks the tables and the numbers in the text. The second checks the earlier speed records. The third runs the tests that need no device, including ties, cut-off values and damaged records. None of them runs ANE. The record of the early rounding run also lists its source files and hashes.

On a [supported Mac](../docs/REPRODUCING.md), use a new output directory:

```sh
.venv/bin/ane-scope run --suite compatibility --output runs/article-arithmetic
.venv/bin/ane-scope verify runs/article-arithmetic
.venv/bin/ane-scope report runs/article-arithmetic
```

This runs the grouped-weight and multiply tests. For a new RNE and RZA comparison with <!-- claim:g1w.qdq.ties-even-mismatches@g1w-006 -->128<!-- /claim --> layers, use `--suite throughput` and another new directory; that also runs all the timed calls. Everything runs one after another, within resource limits.

If Apple fixes these problems, record the correct outputs as new results. The tests do not require the errors to stay. Fix your reference before you see new outputs. If you have to change it, give it a new version, test it on a new input, and keep the old failure. That way you can tell whether the device, your reference or the model has changed.

The [next article](04-w4a16-service-tradeoffs.md) runs a 4-bit MLP for longer and measures heat and its effect on other GPU work.
