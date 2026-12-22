# Core ML runs weights with several scales per output channel on the CPU

Many 4-bit checkpoints give each output channel several scales, one per group of inputs. In our tests, Core ML computed such weights correctly but never ran them on ANE. Its compiler says why: on ANE it supports only one scale per output channel or one for the whole tensor.

## What happens

We stored the weights as signed INT4 with Core ML's blockwise scales. The output is **correct**, but no call used ANE, for two different reasons:

| Case | Output | Devices the plan lists as supported | Preferred | ANE requests in four test calls |
|---|---|---|---|---:|
| `coreml-group-native64` | correct, L2 0 | **CPU only** | `MLCPUComputeDevice` | 0 |
| `coreml-group-split32` | correct, L2 0 | CPU **and** Neural Engine | `MLCPUComputeDevice` | 0 |

With the scales as they are, ANE is not an option at all. After splitting the weights, it *is* an option, but Core ML does not choose it. "Supported on ANE", "prefers ANE" and "ran on ANE" are three different things, and only the last means that ANE did the work.

## The compiler says why

For a piece of a real Gemma model, a `[15360, 64, 1, 1]` weight with `[15360, 2, 1, 1]` scales, the Core ML compiler printed this twice:

```
Unsupported op 4 (ios18.conv): ANE only support per-cout/per-tensor quantization
```

In other words, the scale may differ per output channel or be one for the whole tensor, but it may not change along the inputs, as it does here. The message is about this direct form. It does not cover every checkpoint format, group size or way to write the graph.

One workaround is to split the weights so that each part has one scale per output channel. There may be others. It has [a cost](../split-decomposition-cost/).

## Reproduce

```sh
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

Each run records the supported and preferred device of every convolution, and the system log of the process. Without a device, see the recorded plans in [smoke.json](../../results/fresh/smoke.json) and the summary in [MEASUREMENTS.md](../../docs/MEASUREMENTS.md).

## What this does not show

The compiler message came from a piece with 15,360 outputs and real Gemma weights and scales. The small test above has 64 outputs. **They differ in more than size**, and the larger one, once split, did run on ANE, while the small one did not. So we do not know that size is the reason, and this does not describe every Core ML INT4 graph. That Core ML chose the CPU for one graph does not mean that ANE cannot run it.

## Evidence

- [coreml-native-k64-rejection.json](../../results/historical/coreml-native-k64-rejection.json) — the two messages, with times, process, shapes and source path
- [smoke.json](../../results/fresh/smoke.json) — plans and ANE requests of the `coreml-group-*` cases
- [The exporter, and its check of the saved file](../../src/ane_scope/_coreml.py)
