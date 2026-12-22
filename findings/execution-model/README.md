# A formula that predicts ANE's 4-bit gate outputs almost exactly

Apple does not document how ANE rounds. We wrote down a formula for a group-quantized gate, fixed it, and then compared it with outputs ANE had already produced for two real models. After the final 8-bit rounding, it was right for all but 13 of 7,163,904 values. Before that rounding it misses more, 1,210 values, so it is a good description rather than proof of what the hardware does.

## The formula

For each group of 32 input channels (binary16 is FP16):

1. Decode the original Q4_0 weights to binary16; apply the original input QDQ.
2. Take the **exact** dot product of the 32 decoded weights and resulting inputs.
3. Round to nearest binary16, with midpoint ties **away from zero** (RZA).
4. Apply the same rounding at every add of the original balanced reduction tree.
5. Apply the original group-32 output QDQ.

Step 3 is the surprise. The framework's documentation and the declared arithmetic both suggest that ties round to even, but rounding ties away from zero predicts ANE's outputs better. A later test gave a single Core AI QDQ on ANE all <!-- claim:g1w.qdq.finite-values@g1w-001 -->63,488<!-- /claim --> finite FP16 values, at scale 1. Every one matched rounding away from zero; rounding to even would have differed at 128 of them. [Recorded counts](../../results/historical/g1w-e4b-mobile-qat/evidence.json)

## What it predicts

| Model | Final 8-bit outputs | Wrong with this formula | Wrong with our original reference | Fewer errors by |
|---|---:|---:|---:|---:|
| E2B | 1,449,984 | **0** | 13,903 | 100% |
| Qwen8B | 5,713,920 | **13** | 31,155 | 99.958% |

For the final 8-bit outputs, the formula is exact for E2B and wrong in 13 values for Qwen8B: **13 of 7,163,904** overall. The largest relative L2 error falls from 5.29e-3 to 0 for E2B, and from 8.83e-3 to 2.98e-4 for Qwen8B.

Before that last rounding to 8 bits, it is wrong in **16 values for E2B and 1,194 for Qwen8B**. The rounding hides many small differences, so good final outputs do not mean that every step before them is exact.

We computed every prediction twice, with two separately written programs, and compared them byte for byte. One uses exact integer arithmetic in units of 2⁻²⁴, with bounds that rule out int64 overflow. The other uses FP64 dot products, finds the midpoint between neighbouring FP16 values, and adds in a different order.

## Reproduce

This needs no device and no model weights:

```sh
python results/historical/tests/verify_arithmetic.py
```

This recomputes the percentages from the stored counts and checks the published list of wrong values against them.

## What this does and does not show

A *specific, written-down* formula gives almost all of ANE's final 8-bit outputs for the recorded inputs of two real models. That is why the 13 remaining values are worth studying rather than being noise.

It does **not** show that the hardware works this way; another procedure could give the same outputs. It covers only these weights, these inputs and this software version, and it did **not** meet our strict goal of matching both models byte for byte.

The outputs come from one projection, not a full model, so they say nothing about text quality, speed or energy.

## Evidence

- [cross-model-validation.json](../../results/historical/cross-model-validation.json) — counts for each model, where the 13 wrong values are, and source paths
- [verify_arithmetic.py](../../results/historical/tests/verify_arithmetic.py) — the check above, using only the standard library
- [prepare.py](../../src/ane_scope/references/prepare.py) — the same rounding rule, written again for the synthetic tests
- [One of the 13 wrong values, in detail](../fp16-dot-residual/)
