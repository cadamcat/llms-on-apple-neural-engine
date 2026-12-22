# Scope: what these numbers mean, and what they do not

This is the one place where the boundaries are stated in full. Other documents
link here.

## What is measured

The fresh device suites measure a synthetic convolution chain, exported through two Apple runtimes, executed by
a small Swift host, and timed around one synchronous prediction. Weights come
from a fixed seed; no model is downloaded and none is included. Every timed
configuration first passes numerical controls, a persisted-asset audit and
observed ANE participation.

Two kinds of evidence sit side by side and must not be confused. The
**synthetic suites** in this package are model-free and timed. The **imported
records** in `results/historical/` come from a closed research workspace and
include gate outputs from two real models — no weights or activations are
published, only derived scalars: counts, residual coordinates, the 32 terms of
one dot product, and a bisection ladder. Those are labelled
`historical_import: true`, and a fresh run never overwrites them.

The arithmetic findings rest on the imported records. The **controlled**
performance findings — the 128-layer positive control and the wide/split
ablation — rest on the synthetic suites in this package. The **ANE-versus-GPU
comparison** is a third thing again: an imported first observation from one
timed process per path, on a Python, 64-position chunked implementation, whose
1024- and 4096-position cases loop saved activations rather than running an
end-to-end prefill. A later [native MLP follow-up](../results/historical/native-mlp-followup.json)
adds separate native-host and tiled-asset observations, including bounded memory checks at 64- and
256-position tiles. Historical Python and native timing rounds are not pooled. None of these
experiments validates the others.

## The throughput unit

Source-equivalent operations per second: `2 × depth × 512² × 4096` divided by a
process's p50 prediction time. A MAC counts as two operations. The numerator
counts the source convolutions only — QDQ, slice and reduction operations cost
real time inside the measured interval but add nothing to it, so a graph with
more operations is not credited with more work.

This unit answers one question: *how fast does this synthetic graph finish?* It
is not a physical instruction count and it does not convert into model tokens
per second.

## What the fresh synthetic timing evidence establishes

- The saved asset really contains the representation it claims: weights,
  scales and zero points are decoded independently from the persisted file,
  not read back out of the in-memory program.
- The output matches a reference frozen before the run, under stated
  intermediate precision and rounding rules.
- ANE requests occurred inside every control window of the timed process, and
  for Core ML every audited convolution preferred the Neural Engine.
- The measured latency was produced with those checks already passed, in three
  independent processes per arm.

## What it does not establish

These limits distinguish the evidence sets rather than assigning one protocol to all of them.

1. **No physical INT8.** A quantized representation and an observed ANE request
   do not prove that integer hardware instructions ran. Nothing here observes
   instruction mix or utilisation.
2. **No exclusive placement.** Core AI exposes no per-operation mapping. The
   evidence is control-window participation plus the requested specialization,
   which is weaker than a placement trace.
3. **No model quality claim.** FP16, W8A8 and A8W4 start from identical weight
   values but are not quality-equivalent models. Task quality needs NLL, KL or
   a downstream evaluation; the synthetic suites do not provide it. Imported gate
   agreement is also not a task-quality result.
4. **The synthetic suites are not distributional benchmarks.** Their weights are Hadamard, sign-flipped and
   permuted; each code is ±1 times a shared scale, and 16 distinct spatial
   vectors are repeated across 4096 positions. That keeps a reference tractable
   and is deliberately unlike a real activation distribution. The measured rate
   and the paired quantized ratio belong to this fixture as much as to its
   format: at the same shapes, <!-- claim:g1w.weights.zero-fraction@g1w-001 -->73.63%<!-- /claim --> exact-zero weights make FP16 run at <!-- claim:g1w.density.old.speed@g1w-002 -->1.88×<!-- /claim --> the speed
   and cut the A8W4 gain over FP16 to <!-- claim:g1w.codebook.full.a8-over-fp16@g1w-003 -->1.36×<!-- /claim -->, and a single layer runs slower.
   [Quantized speed-up conditions](../findings/quantized-speedup-conditions/).
5. **The W4A16 service run has no accepted energy result.** It adds finite component thermal and
   coexistence observations, with the conditions below. Its failed power capture
   does not support joules or an energy-efficiency ranking. The complete-model runs have separate software component energy estimates, described with their findings.
6. **One host, distinct run identities.** Apple M5 Pro, 48 GiB, macOS 27.0, and
   27.2.1 for the export-form timings. Each round ran with its own versions:

   | Round | macOS build | Xcode | Other |
   |---|---|---|---|
   | Export forms | 26B131 (27.2.1) | 27.0 | coreai-core 1.0.0, coreai-torch 0.4.4, Torch 2.9.0 |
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

   The W4A16 service versions come from same-day preflight records and a post-run statement
   that no software changed that day. Version and source identities belong to
   each run, not to a shared headline. No independent host replication is
   included.

Two more apply to the arithmetic findings specifically:

7. **A matching output is not an implementation.** A written-down model that
   reproduces the device byte-exact is consistent with the hardware doing those
   steps. It does not show that it does. The same goes for an error model that
   predicts a wrong answer exactly.
8. **Gate outputs, not models.** The cross-model validation covers one gate's
   outputs. The 13/7,163,904 mismatch count is after output QDQ; before it,
   E2B has 16 differences and Qwen8B 1,194. It says nothing about full-model correctness, perplexity or any
   downstream task.

And two to the historical Python ANE-versus-GPU comparison:

9. **Implementations, not a ceiling.** The initial latencies describe the Python
   path. A native host subsequently ran, and its 64- and 256-position tiles passed short memory gates.
   Native `run` includes framework, scheduling and synchronization, so it still
   does not isolate pure device cost. Long-term stability remains unmeasured.
10. **A first observation, not a benchmark.** Three of nine planned timed
    processes completed before the run stopped for memory safety, and the GPU
    side is one backend, one kernel and one version.

## How to read a spread

For the fresh throughput and split suites: three independent processes per arm,
30 measured calls in each. Reported ranges
are the minimum and maximum across the three process medians. They are **not**
confidence intervals: 30 calls inside one process are correlated observations,
not 30 replications, and OS scheduling, thermal state and background activity
are not fully controlled.

## Where each kind of evidence lives

| Question | Where to look |
|---|---|
| How one experiment was run, its conditions and its full tables | `METHOD.md` and `MEASUREMENTS.md` beside each finding |
| Methods and energy rules shared by several experiments | [METHODS.md](METHODS.md) |
| The synthetic suites' numbers | [MEASUREMENTS.md](MEASUREMENTS.md) |
| Which cases fail, and how they fail | [findings/](../findings/) |
| How to reproduce or recompute | [REPRODUCING.md](REPRODUCING.md) |
| Where imported records came from | [PROVENANCE.md](PROVENANCE.md) |
| What is still open | [RESEARCH.md](RESEARCH.md) |

Incorrect outputs, CPU-selected cases and incomplete evidence are recorded as
observations without a benchmark time.

