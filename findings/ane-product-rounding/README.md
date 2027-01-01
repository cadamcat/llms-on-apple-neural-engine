# ANE rounds every product in a matrix multiply, and attention over long prompts loses the small ones

When ANE multiplies two FP16 matrices, it first rounds each single product to a multiple of 2⁻¹⁶ and drops the smallest ones. Only then does it add them up. With this rule we predicted ANE's output bit for bit on an M5 Pro and an M1 Pro, before running the tests.

It matters for attention. The longer the prompt, the smaller the probabilities, and the more of `probabilities × values` is lost. With real inputs, attention came out <!-- claim:rounding.error.base@rounding-001 -->4–17%<!-- /claim --> off on ANE, depending on its form and length. **A workaround costs almost no speed: multiply the values by 64 before they enter the cache, and divide the attention output by 64. That left an error of about <!-- claim:rounding.error.v64@rounding-062 -->1.0%<!-- /claim --> at most.** It avoids the range where ANE is inaccurate. It does not change how ANE rounds.

## The rule

For a matrix product or a 1×1 convolution with FP16 inputs and weights:

1. Add the exponents of the two numbers, as FP16 stores them. Numbers too small for a normal FP16 value (subnormals) count as −14. If the sum is below −16, the product is 0.
2. Otherwise, round the product to the nearest multiple of 2⁻¹⁶. Ties go away from zero.
3. Add all products exactly, then round the sum to FP16. Ties go away from zero.

We found the rule in older data and then froze it. The first new test showed that it was wrong for subnormals, so we changed that one point and froze it again. After that:

| Test | M5 Pro, macOS 27.2.1 | M1 Pro, macOS 27.3.1 |
|---|---:|---:|
| Graphs where every output matches, of <!-- claim:rounding.graphs@rounding-003 -->24<!-- /claim --> | <!-- claim:rounding.m5.graphs@rounding-004 -->22<!-- /claim --> | <!-- claim:rounding.m1.graphs@rounding-005 -->23<!-- /claim --> |
| Outputs in those graphs | <!-- claim:rounding.m5.outputs@rounding-006 -->80,187<!-- /claim --> | <!-- claim:rounding.m1.outputs@rounding-007 -->96,571<!-- /claim --> |
| The same through Core ML, graphs on ANE | <!-- claim:rounding.coreml.m5@rounding-008 -->5<!-- /claim --> of <!-- claim:rounding.coreml.m5@rounding-009 -->5<!-- /claim --> | <!-- claim:rounding.coreml.m1@rounding-010 -->3<!-- /claim --> of <!-- claim:rounding.coreml.m1@rounding-011 -->3<!-- /claim --> |

The graphs cover different lengths, sizes and shapes, very small numbers, and eight attention heads of a real model. Ordinary FP16 arithmetic, an exact sum rounded once, gets at most <!-- claim:rounding.standard.max@rounding-012 -->55%<!-- /claim --> of the outputs right in these graphs, except in one where all numbers are large and the two hardly differ.

Two kinds of graph do not fit:

- **Multiplying element by element** does not use the rule, on either Mac.
- **A 3×3 convolution** follows it on the M1 Pro but not on the M5 Pro. There the outputs still lie on the 2⁻¹⁶ steps, so the compiler may be using another algorithm. The two Macs also run different macOS versions, so we cannot say which of the two makes the difference.

## What it does to attention

![Left: attention error at 16K for three forms, before and after multiplying the values by 64. Right: the share of changed next tokens grows along the prompt and nearly vanishes with scaling.](../../docs/figures/product-rounding.svg)

We took queries, keys and values from three layers of Qwen3-0.6B, ran the whole attention step on ANE, and compared it with an FP64 calculation. The table shows the worst of the three layers.

| Form | Prompt | M5 Pro as it is | M5 Pro, values ×64 | M1 Pro as it is | M1 Pro, values ×64 |
|---|---:|---:|---:|---:|---:|
| Channel axis (coreai-models `SDPA`) | 4K | <!-- claim:rounding.error.m5.4096.channel.base@rounding-013 -->3.97%<!-- /claim --> | <!-- claim:rounding.error.m5.4096.channel.v64@rounding-014 -->0.22%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.channel.base@rounding-015 -->3.97%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.channel.v64@rounding-016 -->0.22%<!-- /claim --> |
| | 16K | <!-- claim:rounding.error.m5.16384.channel.base@rounding-017 -->9.81%<!-- /claim --> | <!-- claim:rounding.error.m5.16384.channel.v64@rounding-018 -->0.39%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.channel.base@rounding-019 -->9.81%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.channel.v64@rounding-020 -->0.39%<!-- /claim --> |
| Row (Anemone) | 4K | <!-- claim:rounding.error.m5.4096.row.base@rounding-021 -->3.98%<!-- /claim --> | <!-- claim:rounding.error.m5.4096.row.v64@rounding-022 -->0.14%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.row.base@rounding-023 -->3.98%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.row.v64@rounding-024 -->0.14%<!-- /claim --> |
| | 16K | <!-- claim:rounding.error.m5.16384.row.base@rounding-025 -->9.83%<!-- /claim --> | <!-- claim:rounding.error.m5.16384.row.v64@rounding-026 -->0.15%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.row.base@rounding-027 -->9.84%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.row.v64@rounding-028 -->0.15%<!-- /claim --> |
| Blocked (coreai-models `BlockedSDPA`) | 4K | <!-- claim:rounding.error.m5.4096.blocked.base@rounding-029 -->11.81%<!-- /claim --> | <!-- claim:rounding.error.m5.4096.blocked.v64@rounding-030 -->0.41%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.blocked.base@rounding-031 -->11.81%<!-- /claim --> | <!-- claim:rounding.error.m1.4096.blocked.v64@rounding-032 -->0.41%<!-- /claim --> |
| | 16K | <!-- claim:rounding.error.m5.16384.blocked.base@rounding-033 -->13.21%<!-- /claim --> | <!-- claim:rounding.error.m5.16384.blocked.v64@rounding-034 -->0.56%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.blocked.base@rounding-035 -->13.21%<!-- /claim --> | <!-- claim:rounding.error.m1.16384.blocked.v64@rounding-036 -->0.56%<!-- /claim --> |

The blocked form is the least accurate because it multiplies by the values before it normalizes the probabilities, so its products are smaller still. Early layers lose the most. In the last layer, the first two forms are only <!-- claim:rounding.error.last-layer.base@rounding-037 -->0.1–0.3%<!-- /claim --> off to begin with, and scaling does not help.

## What it does to the output

We simulated the rule inside Qwen3-0.6B, in every layer, on five texts. The simulator reproduces ANE's recorded outputs bit for bit, but this is not a run of the model on ANE. Between 8K and 16K tokens, this share of next-token choices changes compared with FP32:

| Text | Ordinary FP16 | ANE's rule | ANE's rule, probabilities ×64 |
|---|---:|---:|---:|
| Chinese novel | <!-- claim:rounding.change.honglou.pv-std@rounding-038 -->0.02%<!-- /claim --> | <!-- claim:rounding.change.honglou.pv-ane@rounding-039 -->4.25%<!-- /claim --> | <!-- claim:rounding.change.honglou.pv-ane64@rounding-040 -->0.17%<!-- /claim --> |
| English novel, *Moby-Dick* | <!-- claim:rounding.change.moby.pv-std@rounding-041 -->0.04%<!-- /claim --> | <!-- claim:rounding.change.moby.pv-ane@rounding-042 -->2.49%<!-- /claim --> | <!-- claim:rounding.change.moby.pv-ane64@rounding-043 -->0.09%<!-- /claim --> |
| English novel, *Pride and Prejudice* | <!-- claim:rounding.change.pride.pv-std@rounding-044 -->0.00%<!-- /claim --> | <!-- claim:rounding.change.pride.pv-ane@rounding-045 -->2.21%<!-- /claim --> | <!-- claim:rounding.change.pride.pv-ane64@rounding-046 -->0.04%<!-- /claim --> |
| Technical documents, up to 11.8K | <!-- claim:rounding.change.docs.pv-std@rounding-047 -->0.08%<!-- /claim --> | <!-- claim:rounding.change.docs.pv-ane@rounding-048 -->2.16%<!-- /claim --> | <!-- claim:rounding.change.docs.pv-ane64@rounding-049 -->0.14%<!-- /claim --> |
| Python code | <!-- claim:rounding.change.code.pv-std@rounding-050 -->0.04%<!-- /claim --> | <!-- claim:rounding.change.code.pv-ane@rounding-051 -->0.72%<!-- /claim --> | <!-- claim:rounding.change.code.pv-ane64@rounding-052 -->0.01%<!-- /claim --> |

The effect grows with the length of the prompt and is close to nothing below 1K. It changes some of the output, but we saw no clear loss of quality: the average prediction loss moves by at most <!-- claim:rounding.nll.max@rounding-053 -->0.008<!-- /claim --> in any part of any text, sometimes up and sometimes down.

Nearly all of it comes from `probabilities × values`. Applying the rule to every other matrix product as well changes the share for *Pride and Prejudice* from <!-- claim:rounding.change.pride.pv-ane@rounding-054 -->2.21%<!-- /claim --> to only <!-- claim:rounding.change.pride.all-ane@rounding-055 -->2.30%<!-- /claim -->.

## A workaround for attention

Multiply the values by 64 when you write them to the KV cache, and divide the attention output by 64:

```python
value = value * 64.0                        # once, when the cache is written
out = attention(query, key, value, mask) / 64.0
```

With this change, the three forms ran at <!-- claim:rounding.speed.m5.v64@rounding-063 -->98–103%<!-- /claim --> of their old speed on the M5 Pro and <!-- claim:rounding.speed.m1.v64@rounding-064 -->98–108%<!-- /claim --> on the M1 Pro. Scaling the probabilities instead is as accurate, but cost the channel-axis form more time (it ran at <!-- claim:rounding.speed.m5.p64.channel@rounding-065 -->84–95%<!-- /claim -->), and the blocked form then failed to compile for ANE at 16K.

It has limits:

- **Some error stays.** ANE still rounds the scaled products, and some are still too small. With blocks of 16,384 keys, the size coreai-models uses for Qwen3.5, the blocked form went from <!-- claim:rounding.later.16384.16384.base@rounding-066 -->17.0%<!-- /claim --> to <!-- claim:rounding.later.16384.16384.v64@rounding-067 -->1.0%<!-- /claim -->.
- **The values can overflow.** They must stay below about 1,000. The largest in our test was 124. The blocked form also adds unnormalized products, so check its range with your own model.
- **The cause stays.** An M1 Pro and an M5 Pro round alike, so this is probably how the hardware works. Apple could scale automatically in the compiler, or document the limit.

The blocked form could do better by normalizing the probabilities before it multiplies by the values. We have not tried that. We reported it as [coreai-models #778](https://github.com/apple/coreai-models/issues/778), with a script that needs no model and the coreai-models version of 2026-12-31, which still has the error.

## Ordinary linear layers show it too

An open question in [coremltools #2625](https://github.com/apple/coremltools/issues/2625) has a very simple example: a linear layer with 4,096 inputs and every weight 1/4096. If all inputs are equal, the output should equal the input. On ANE it is a little off, and the discussion suspects the precision of the sum.

The rule gives another reason. Each product is rounded before the sum, so the output can only be a multiple of 1/16. We ran the example through Core ML on the M5 Pro, and all <!-- claim:rounding.linear.outputs@rounding-068 -->1,024<!-- /claim --> outputs matched that prediction:

| Input, and the right answer | 1.002 | 1.021 | 1.031 | 1.051 | 1.080 |
|---|---:|---:|---:|---:|---:|
| ANE | 1.0 | 1.0 | 1.0625 | 1.0625 | 1.0625 |

The same discussion shows larger errors on the CPU. Those have another cause.

## 4-bit weights work differently

With 4-bit weights split into groups of 32, ANE multiplies the inputs by the integer codes, adds them up and rounds to FP16. It applies the scale only after that, and rounds again. Our [older formula](../execution-model/) applied the scale first and got <!-- claim:rounding.codes.old-fp16@rounding-059 -->1,210<!-- /claim --> of <!-- claim:rounding.codes.outputs@rounding-060 -->7,163,904<!-- /claim --> outputs wrong. With the scale last, it gets <!-- claim:rounding.codes.new@rounding-061 -->0<!-- /claim --> wrong.

## Check it

Without a device:

```sh
python scripts/verify_product_rounding.py          # a sample, standard library only
python scripts/verify_product_rounding.py --all    # every published output, needs NumPy
```

[Run it on your own Mac](repro/README.md), no model needed.

## What this does not show

- **How the hardware is built.** The rule predicts the outputs. Another mechanism could give the same ones.
- **Other chips.** We tested one M5 Pro and one M1 Pro, nothing in between.
- **A complete model on ANE.** The effect on the output is a simulation of one small model. Softmax, normalization and other steps have errors of their own that it leaves out.
- **Text quality.** We measured changed tokens and prediction loss, not a task.
- **Models that use the blocked form.** In coreai-models these are Gemma 4 and Qwen3.5; we used inputs from Qwen3-0.6B.

Another study reports that M1 drops very small numbers in matrix products and M5 keeps them ([arXiv 2606.22283](https://arxiv.org/abs/2606.22283)). We saw the same behaviour on both. It uses private interfaces, so the conditions differ.

[Method and test conditions](METHOD.md) · [All tables](MEASUREMENTS.md) · [Records](repro/recorded/)
