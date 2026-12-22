# One ANE dot product that correct rounding cannot explain

[Our formula for ANE's arithmetic](../execution-model/) misses a few values, and this is one of them, traced to a single dot product of 32 terms. The exact result lies between two neighbouring FP16 numbers, and correct rounding has to pick one of those. ANE returned a third. You can check this from the 32 published numbers, without Apple hardware.

## What happens

The dot product comes from Qwen8B's first gate projection (output channel 11793, token position 22, input channels 2912–2943). Binary16 is FP16:

| | value |
|---|---:|
| Exact dot product (FP64, and as an exact integer −1004010 × 2⁻²⁴) | −0.05984365940093994 |
| Nearest binary16 below the exact value | **−0.059844970703125** |
| Nearest binary16 above the exact value | **−0.059814453125** |
| Our formula (correct rounding; both tie rules agree here) | −0.059844970703125 |
| **What the ANE returned** | **−0.05987548828125** |

The exact result lies between two FP16 numbers. Correct rounding must return one of them, whichever rounding rule you use. **ANE returned a third number, the next one below the lower neighbour.**

The exact result is not near the midpoint, so this is not about how ties are handled. A different final rounding of the exact result cannot explain it either. ANE may round the individual products, treat very small products differently, or lose precision while adding. We cannot tell which.

## Reproduce

The 32 terms are published as plain numbers. You need no device, no model and no Apple software:

```sh
python results/historical/tests/verify_arithmetic.py
```

The script computes the exact dot product with `fractions.Fraction`, finds the two neighbouring FP16 values with `struct`, and checks that ANE's result is neither. That takes about twenty lines; the rest checks the search described next.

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

If we put ANE's value for this one block into the prediction, leave every other block as predicted, and repeat the seven additions, all seven sums and the final 8-bit output match ANE. So this dot product fully accounts for the *first* of the 13 wrong values in [our formula](../execution-model/). This is a check on saved data, not a fix, and we have not traced the other 12.

A sum of 4,096 products in attention shows [a larger error](../attention-product-precision/) that simple rounding does not explain either.

## A possible explanation, not yet tested

Two of the 32 exact products are smaller than 2⁻¹⁴, the smallest normal FP16 value:

| Input channel | Decoded weight | Input | Exact product |
|---:|---:|---:|---:|
| 2916 | 0.00747680664062 | −0.0078125 | −5.84125518799e-05 |
| 2927 | 0.00747680664062 | 0.00390625 | 2.92062759399e-05 |

ANE may treat such small numbers differently before adding. To test that, a rule fixed in advance has to explain all six deviations in this block without adding new ones, and then hold for another document or a neighbouring block. Two small products being there does not prove anything by itself.

## What this does not show

This is one dot product from one model, on one Mac and one software version. It is about arithmetic rather than speed, so it may well be the same on other Apple chips, and checking that would be cheap.

## Evidence

- [dot-localization.json](../../results/historical/dot-localization.json) — the search, the 32 terms, the repeated additions and source paths
- [verify_arithmetic.py](../../results/historical/tests/verify_arithmetic.py)
- [The formula that misses this value](../execution-model/)
