# A formula that predicts ANE's 4-bit gate outputs exactly

Apple does not document how ANE rounds. We wrote down a formula for a gate with 4-bit weights in groups of 32, and compared it with outputs ANE had already produced for two real models. It gives all <!-- claim:rounding.codes.outputs@rounding-001 -->7,163,904<!-- /claim --> of them bit for bit.

**Corrected 2027-01-01.** The formula published here first applied the scale to the weights before summing. That was wrong in <!-- claim:rounding.codes.old-fp16@rounding-002 -->1,210<!-- /claim --> FP16 outputs, 13 of which were still wrong after the final rounding to 8 bits. ANE sums the integer codes first and applies the scale afterwards. With that order, no output is wrong.

## The formula

For each group of 32 input channels:

1. Apply the original input QDQ. Keep the weights as their integer codes, −8 to 7.
2. Add up code × input **exactly**, and round the sum to FP16. Ties go **away from zero**.
3. Multiply by the group's scale, and round to FP16 in the same way.
4. Add the groups in the original tree, rounding every addition in the same way.
5. Apply the original output QDQ.

Rounding ties away from zero is a surprise: the framework's documentation and the declared arithmetic both suggest ties to even. A later test gave a single Core AI QDQ on ANE all <!-- claim:g1w.qdq.finite-values@g1w-001 -->63,488<!-- /claim --> finite FP16 values, at scale 1. Every one matched rounding away from zero; rounding to even would have differed at 128 of them. [Recorded counts](../../results/historical/g1w-e4b-mobile-qat/evidence.json)

## How each order does

| Model | Outputs | Wrong in FP16, scale first | Wrong in FP16, scale last | Wrong in 8 bits, scale first | Wrong in 8 bits, scale last | Wrong in 8 bits, our original reference |
|---|---:|---:|---:|---:|---:|---:|
| E2B | 1,449,984 | 16 | **0** | 0 | **0** | 13,903 |
| Qwen8B | 5,713,920 | 1,194 | **0** | 13 | **0** | 31,155 |

The new order came from a [single dot product](../fp16-dot-residual/DETAILS.md) that no rounding of the exact result could explain. We wrote it down before recounting the other outputs.

With these weights and inputs, every code × input is a multiple of 2⁻¹⁶, so [the rounding of single products](../ane-product-rounding/) that ANE applies in FP16 graphs loses nothing here.

## Reproduce

This needs no device and no model weights:

```sh
python results/historical/tests/verify_arithmetic.py
python scripts/verify_product_rounding.py
```

The first command checks the counts of the first formula and its 13 wrong values, and that the new order gives the value of the one published dot product. The second checks the recount.

## What this does and does not show

A *specific, written-down* formula gives every one of ANE's recorded outputs for two real models, before and after the last rounding.

It does **not** show that the hardware works this way; another procedure could give the same outputs. It covers only these weights, these inputs, groups of 32 and one software version on one M5 Pro.

The outputs come from one projection, not a full model, so they say nothing about text quality, speed or energy.

## Evidence

- [cross-model-validation.json](../../results/historical/cross-model-validation.json) — counts of the first formula, where its 13 wrong values are, and source paths
- [codes.json](../ane-product-rounding/repro/recorded/codes.json) — the recount with both orders, for each input
- [verify_arithmetic.py](../../results/historical/tests/verify_arithmetic.py) — the check above, using only the standard library
- [prepare.py](../../src/ane_scope/references/prepare.py) — the same rounding rule, written again for the synthetic tests
- [The dot product that gave the order away](../fp16-dot-residual/DETAILS.md)
