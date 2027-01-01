# Tracing one dot product

Our first [formula for ANE's 4-bit arithmetic](../execution-model/) missed a few values. We traced one of them to a single dot product of 32 terms. The exact result lies between two neighbouring FP16 numbers, and correct rounding has to pick one of those. ANE returned a third. You can check this from the 32 published numbers, without Apple hardware.

**Explained 2027-01-01.** ANE adds up the integer codes first and applies the scale afterwards. The sum of code × input is exactly −8.00390625, halfway between two FP16 numbers. It rounds away from zero to −8.0078125. Times the scale, 0.007476806640625, and rounded again, that is −0.05987548828125, the value ANE returned. The same order also corrects every other value that the first formula missed.

## What happens

The dot product comes from Qwen8B's first gate projection (output channel 11793, token position 22, input channels 2912–2943). Binary16 is FP16:

| | value |
|---|---:|
| Exact dot product (FP64, and as an exact integer −1004010 × 2⁻²⁴) | −0.05984365940093994 |
| Nearest binary16 below the exact value | **−0.059844970703125** |
| Nearest binary16 above the exact value | **−0.059814453125** |
| Our first formula (correct rounding; both tie rules agree here) | −0.059844970703125 |
| **What the ANE returned** | **−0.05987548828125** |

The exact result lies between two FP16 numbers. Correct rounding must return one of them, whichever rounding rule you use. **ANE returned a third number, the next one below the lower neighbour.**

The exact result is not near the midpoint, so this is not about how its own ties are handled. No single rounding of the exact result can explain it. Two roundings can: one before the scale is applied and one after.

## Reproduce

The 32 terms are published as plain numbers. You need no device, no model and no Apple software:

```sh
python results/historical/tests/verify_arithmetic.py
```

The script computes the exact dot product with `fractions.Fraction`, finds the two neighbouring FP16 values with `struct`, and checks that ANE's result is neither. It then recovers the codes and the scale from the weights and checks that the new order gives ANE's value. The rest checks the search described next.

## How we found it

The wrong output is a sum of 128 blocks, each with 32 inputs. We halved the range seven times until one block was left:

| Step | Blocks | Continued with | Predicted | ANE |
|---:|---|---|---:|---:|
| 0 | 0–127 | 64–127 | −0.078674316406 | −0.078735351562 |
| 1 | 64–127 | 64–95 | −0.097412109375 | −0.097473144531 |
| 2 | 64–95 | 80–95 | −0.030654907227 | −0.030715942383 |
| 3 | 80–95 | 88–95 | −0.027236938477 | −0.027297973633 |
| 4 | 88–95 | 88–91 | −0.044403076172 | −0.044464111328 |
| 5 | 88–91 | 90–91 | −0.065490722656 | −0.065551757812 |
| 6 | 90–91 | **91** | −0.059844970703 | −0.059875488281 |

Before each step, two things had to hold: adding the two halves **on ANE, in a separate graph**, had to give the output of the whole, and that sum had to match our rounding rule exactly. Both held at all seven steps, for real, zero and repeated inputs. We had fixed the search order in advance ("the first half that differs, left first"), so we did not pick the path after seeing the results.

Cutting out part of a graph can change how it is compiled. We therefore rebuilt each whole from its measured halves, and do not claim to have seen inside the original graph.

We also read back the weights of blocks 90 and 91 through ANE, one input at a time. **None** differed from the weights decoded on the CPU, so wrongly decoded weights are not the cause under those conditions. The record lists differences in the sign of zero separately.

## Why this one dot product matters

If we put ANE's value for this one block into the prediction, leave every other block as predicted, and repeat the seven additions, all seven sums and the final 8-bit output match ANE. So this dot product fully accounted for the *first* of the 13 wrong 8-bit values. We did not trace the other 12 one by one; the [recount](../execution-model/) with the new order has none left.

A sum of 4,096 products in attention shows a larger error, which has [another cause](../ane-product-rounding/).

## What this does not show

This is one dot product from one model, on one Mac and one software version. The recount covers the recorded outputs of two models, all from the same kind of graph.

## Evidence

- [dot-localization.json](../../results/historical/dot-localization.json) — the search, the 32 terms, the repeated additions and source paths
- [verify_arithmetic.py](../../results/historical/tests/verify_arithmetic.py)
- [The formula that misses this value](../execution-model/)
