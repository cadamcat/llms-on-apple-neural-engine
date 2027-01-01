# How to read the numbers

- **Running on ANE.** We check the system log for the requests our program sends to ANE. Where a graph went to the CPU or GPU instead, the page says so.
- **Time** is the whole call as the program sees it, including the framework and scheduling.
- **Speed** is positions per second for a layer or a part of one, and tokens per second for a complete model.
- **Error** is the relative L2 distance from a reference calculation on the same inputs.
- **Names like W4A16 and A8W4** say how a graph is stored: W is the number of bits for the weights, A for the activations.

## The synthetic speed tests

These tests need no model, so anyone can run them. They build a chain of convolutions from a fixed seed, export it through Core AI and Core ML, and time it from a small Swift program. Before timing, we decode the saved file to check its weights, and compare the output with a reference.

Speed here is in source-equivalent operations per second: `2 × depth × 512² × 4096` divided by a process's p50 prediction time. A MAC counts as two operations. Only the source convolutions count, not the QDQ, slice and add operations around them.

The weights are ±1 times one shared scale, which makes the right answer easy to compute. It also affects speed: at the same shapes, <!-- claim:g1w.weights.zero-fraction@g1w-001 -->73.63%<!-- /claim --> exact-zero weights make FP16 run at <!-- claim:g1w.density.old.speed@g1w-002 -->1.88×<!-- /claim --> the speed and cut the A8W4 gain over FP16 to <!-- claim:g1w.codebook.full.a8-over-fp16@g1w-003 -->1.36×<!-- /claim -->. [Quantized speed-up conditions](../findings/quantized-speedup-conditions/)

## The imported records

The records in `results/historical/` and beside some findings come from our own research runs, some of them with real models. We publish values derived from the models, not their weights. One set of real attention inputs is [available too](../findings/ane-product-rounding/repro/blocked-sdpa/).

## How to read a spread

The synthetic suites run three processes for each configuration, with 30 timed calls in each. A range gives the lowest and highest of the three process medians.

## Machines and versions

Most tests ran on an M5 Pro with 48 GiB. The rounding, QDQ multiply and export-form tests also ran on an M1 Pro with 16 GiB.

| Round | macOS build | Xcode | Other |
|---|---|---|---|
| Rounding of products | 26B131 (27.2.1); M1 Pro 26C91 (27.3.1) | 27.0 | coreai-torch 0.4.4, coremltools 9.0; coreai-torch 0.4.1 for the QDQ graphs |
| Export forms | 26B131 (27.2.1); M1 Pro 26C91 (27.3.1) | 27.0 | coreai-core 1.0.0, coreai-torch 0.4.4, Torch 2.9.0 |
| Matched graphs and their repeat | 26A428 (same-day system record) | not recorded | Core AI on both paths; ANE tiers written by coreai-core 1.0.0b2 |
| Graph ladder | 26A428 | 27.0 (27A266a) | Core AI on both paths; coreai-torch 0.4.2 for the export |
| W4A16 service | 26A428 | 27.0 | MLX 0.32.2 on the GPU host |
| Fresh synthetic suites | 26A428 | 27.0 / SDK 27.0 | coremltools 9.0, coreai-torch 0.4.1, coreai-core 1.0.0b2 |
| Native MLP follow-up | 26A428 | 27.0 (Swift 6.4) | — |
| Historical Python MLP | — | 26.6 / SDK 26.5 | MLX 0.32.2; its SDK blocker is not the native follow-up's status |
| Historical quantization matrix | 26A5425a | — | coreai-torch 0.4.1 and 0.4.2 |
| E4B QAT speed conditions and QDQ probes | 26A428 | 27.0 (27A266a) | coreai-torch 0.4.1, Torch 2.11.0 |
| Weight-free attention | not recorded | not recorded | coreai-torch 0.4.2, Torch 2.9.0 |
| Core ML / Core AI same codes and the Core ML QDQ probe | 26A428 | 27.0 | coremltools 9.0, coreai-torch 0.4.1, coreai-core 1.0.0b2, Torch 2.11.0 |
| Core ML four-bit storage forms | 26A428 | 27.0 | coremltools 9.0, coreai-torch 0.4.1, coreai-core 1.0.0b2, Torch 2.11.0 |

The W4A16 service versions come from records made that day and a statement after the run that no software had changed.

## Where to find things

| Question | Where to look |
|---|---|
| How one experiment was run, its conditions and its full tables | `METHOD.md` and `MEASUREMENTS.md` beside each finding |
| Methods and energy rules shared by several experiments | [METHODS.md](METHODS.md) |
| The synthetic suites' numbers | [MEASUREMENTS.md](MEASUREMENTS.md) |
| Which cases fail, and how they fail | [findings/](../findings/) |
| How to reproduce or recompute | [REPRODUCING.md](REPRODUCING.md) |
| Where imported records came from | [PROVENANCE.md](PROVENANCE.md) |
| What is still open | [RESEARCH.md](RESEARCH.md) |
