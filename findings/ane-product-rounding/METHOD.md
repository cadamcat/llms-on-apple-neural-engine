# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

| | M5 Pro | M1 Pro |
|---|---|---|
| Memory | 48 GiB | 16 GiB |
| macOS | 27.2.1 (26B131) | 27.3.1 (26C91) |
| Dates | 2026-12-22 to 2027-01-01 | 2027-01-01 |

Chip and system version differ together, so a difference between the two Macs cannot be assigned to either. Graphs were exported once with coreai-torch 0.4.4 (the QDQ graphs with 0.4.1, the Core ML graphs with coremltools 9.0) and the same files ran on both. Both Macs were on mains power with ordinary applications open. A CPU-heavy job ran on the M5 Pro during part of its timing session.

Every graph made 20 checked calls. A graph counts only if each call made at least one ANE request and the last output equals the first. Two Core ML graphs ran on the CPU on the M1 Pro and are not counted.

## Order of the predictions

The rule came from the isolated `P @ V` outputs of the [earlier attention test](../attention-product-precision/DETAILS.md), recorded in September on macOS 27.0. It was then written down together with the predicted outputs of eleven new graphs. In that first round, only one graph matched in full. In the graph where every output is a single product, 99.5% matched, and every miss involved a subnormal number. The rule was changed to count subnormals at exponent −14 and frozen again.

The second round used new seeds and added five kinds of graph. All its predictions were written before it ran, and the rule has not been changed since. The M1 Pro ran the same files against the same predictions.

The fourteen synthetic graphs of the second round that match on both Macs are published with their inputs and outputs. The eight attention graphs use values from a model and are published as counts.

## Attention with real inputs

Queries, keys and values come from layers 1, 9 and 27 of Qwen3-0.6B (16 heads, 8 key/value heads, head size 128) reading a Chinese novel, with 4,096 and 16,384 tokens. Each graph computes the last 64 rows with a causal mask. The error is the relative L2 of the whole output against FP64, from the same FP16 inputs, so it includes ANE's softmax as well as the product.

`P ×64` multiplies the probabilities by 64 and divides the product by 64 inside the graph. `V ×64` takes values that are already multiplied by 64 and divides the output by 64. Writing the cache is not part of the graph.

On 2026-12-28, coreai-models changed how `BlockedSDPA` starts its sum (#745). We measured layer 1 again with the version of 2026-12-31 (`f18033e`): <!-- claim:rounding.later.4096.8192.base@rounding-001 -->11.8%<!-- /claim --> at 4K and <!-- claim:rounding.later.16384.8192.base@rounding-002 -->13.2%<!-- /claim --> at 16K with blocks of 8,192 keys, as before, and <!-- claim:rounding.later.16384.16384.base@rounding-003 -->17.0%<!-- /claim --> with blocks of 16,384.

## Speed

Speed uses Qwen3-4B sizes (32 heads, 8 key/value heads) with random inputs, at 4,352 and 16,640 keys and 8 and 64 tokens per call. Each block discards 1 s of calls and times 2 s. The versions of one form run forward, then backward, in three rounds, and a round's speed is the ratio of summed times. The criterion set in advance was: at least 98% is nearly free, 95–98% a small cost. On the M1 Pro, one case fell just below: the row form with 4,352 keys and 8 tokens per call ran at 97.8%.

On the M1 Pro, the row form with 16,640 keys and 8 tokens per call fails on its first ANE request (`0xe00002bc`) and the process aborts, with or without scaling. It runs on the M5 Pro. The same session also timed the [MLP layouts and attention forms](../ane-export-layout/) on the M1 Pro.

## Simulation

Qwen3-0.6B runs in FP32 on the GPU. In the `P @ V` runs, only that product uses FP16 inputs and the chosen arithmetic. In the runs over all products, so do the projections, the attention scores and the MLP, and values in between are rounded to FP16; the output head stays FP32. A GPU shader applies the rule and was checked against recorded ANE outputs, all equal. *Standard* means an exact sum rounded once to FP16.

Each text is one passage of 16,384 tokens (the documents have 11,810). Changed tokens and KL compare with FP32; the change in prediction loss compares with standard FP16 in the same products. Less than 0.01 had been set in advance as negligible for average quality.

## 4-bit weights

The recount uses the gate outputs recorded for the [older formula](../execution-model/) and the same weights, quantized again from the original tensors; the packed bytes match the recorded hash. The new order was derived from one 32-term dot product and written down before the recount. The older formula gives its published error counts in the same script.

## Rebuild the records

```sh
python results/historical/import_product_rounding.py --workspace /path/to/research-workspace --output /path/to/new-recorded
python scripts/verify_product_rounding.py --bundle /path/to/new-recorded
```

The importer needs NumPy. It recomputes every frozen prediction from the stored inputs, every attention error from the saved outputs, and the ANE request counts of the M1 Pro, Core ML and QDQ runs from their logs.
