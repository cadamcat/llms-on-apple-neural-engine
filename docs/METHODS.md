# Experimental methods

![Frozen workload and persisted-asset audits precede numerical, resource and device checks; only admitted cases are timed.](figures/evidence-pipeline.svg)

Five things are kept apart and never collapsed into one verdict: numerical
correctness, serialised representation, compiler eligibility, observed device
participation, and performance. A requested compute unit or a declared low-bit
type is not evidence of any of the others. Incorrect outputs, CPU choices and
incomplete evidence stay recorded as observations with no benchmark time.
[SCOPE.md](SCOPE.md) states what the resulting numbers mean.

## The fixture

Every fixture is model-free and deterministic. The chain uses 512×512 signed
Hadamard matrices, independently permuted and sign-flipped per layer with seed
20260910. Weight scale is binary16 `0.044189453125`. A held-out input seed
20260912 generates 16 independent spatial vectors of Q8 codes in [-8, 8],
scaled by 0.125, tiled to 4096 positions.

FP16, W8A8 and A8W4 all start from identical initial weight values; the two
quantized formats insert an activation QDQ between layers. Their arithmetic
references therefore differ from FP16, and a latency comparison between them is
a representation control, not a matched-quality model evaluation.

The FP16 reference uses FP32 dot products with binary16 rounding at the
boundaries. The quantized reference uses exact bounded integer dot products,
the declared scales, binary16 intermediate boundaries, and Q8 nearest rounding
with ties away from zero (RZA). A separate ties-to-even (RNE) reference is kept
for comparison and is **never** substituted after an output has been observed.

## Numerical admission

Every process receives four inputs: original, zero, sign-negated and repeated
original. A linear chain or group probe must negate its output with its input;
a multiplication probe must preserve it. References, outputs and files are all
hashed. The repeated original output must be byte-identical, every output must
be finite, and the zero case must be numerically zero. A non-zero positive or
negative control under a relative-L2 gate additionally requires at least 25%
non-zero output.

Chain relative-L2 limits are 0.01 at depth 2 and 0.05 at depth 128 — inherited
synthetic-control engineering thresholds, not universal quantization criteria.
Exact-grid group and multiplication probes and the SplitConv profile require
zero numerical difference, with signed-zero bit differences reported
separately. A failing compatibility result is never admitted
to timing.

## The split profile

![Two-layer wide and split graphs use the same K512 weights but different partial-sum and reduction boundaries.](figures/split-structure.svg)

The split profile uses two layers of 16 contiguous K32 dot products, a balanced
adjacent FP16 addition tree, and one inter-layer QDQ. Its reference models FP16
midpoint ties away from zero at the partial and reduction boundaries. Wide and
split therefore carry separate frozen references: the change in reduction and
rounding boundaries is part of the ablation.

## Serialised assets and device evidence

Core ML assets are reloaded from their persisted protobuf and weight blob. The
audit follows convolution, QDQ, slice and add operands, checks codes, scales
and zero points, and independently materialises the weight values. Core AI
assets are reloaded from bytecode through a version-specific internal reader;
signed INT8 and packed four-bit palette indices are decoded independently while
following weight and graph operands. **An unrecognised representation fails the
audit.**

The Swift Core ML host compiles the saved asset, reads the model description
and a compute plan, and records supported and preferred devices. The Core AI
host requests Neural Engine specialization, validates function, input and
output names and the actual output shape and dtype, and records that
per-operation mapping is unavailable. Its input NDArray shape and dtype are
explicit and the persisted graph signature is audited before execution.

Target-PID unified logging runs around loading and the four controls. Each
control's window must contain a successful ANE request for timing admission.
Core ML additionally requires every audited convolution to prefer ANE. Core AI
admission uses control-window participation plus the requested specialization
and the loaded function identity.

## Timing and replication

The full control is 128 convolutions at `[1, 512, 64, 64]`. Source work is
`2 × depth × 512² × 4096` operations, a MAC counting as two. The wide/split
comparison uses depth 2 and the same denominator, so an additional *graph*
operation is not an additional *source* operation in this metric.

Each timing process performs the four controls, then 10 warmups and 30 measured
synchronous predictions. Output copying, finite checks, hashing and file writes
all happen after the timer stops, and unified log capture is stopped before
timing begins. The first and last timed outputs are retained, and every timed
output hash must equal the original control. Physical footprint growth from
warm to measured must be at most 32 MiB.

Three fresh processes per arm run in forward, reverse, forward order. Reported
values are per-process p50 and p95, paired round ratios, and the range across
process medians — see [SCOPE.md](SCOPE.md#how-to-read-a-spread) for how to read
that range.

## Small compatibility fixtures

The group fixture is signed INT4 `[64, 64, 1, 1]` with two K32 scales per row,
alternating exact 0.125 and 0.25 scales, and an identity input. Input A8 QDQ
uses declared per-input-channel scales. Core AI uses a four-bit INT8 LUT plus
scale; Core ML uses direct signed INT4 blockwise scaling. These are different
frontend representations, so their outputs and device choices do not isolate a
single shared compiler stage. The flattened-scale reference is a separately
generated candidate error prediction, frozen before comparison.

The multiplication fixture uses inputs 2 and 8 on an exact grid, with equal
scales (2, 2), unequal scales (0.5, 2), reversed construction order and an
explicit quantization expression. These are minimal semantic probes, not
comprehensive multiplication tests.

The original Gemma-derived group fragment had 15360 output rows; the model-free
probe here has 64. Device choice differs across those shapes, and each
is reported. Historical methods and versions are in
[HISTORICAL.md](PROVENANCE.md) and [PROVENANCE.md](PROVENANCE.md).

## Component energy

The primary energy source is Apple's `powermetrics` CPU, GPU and ANE energy counters, extracted from each complete plist frame. macmon and auxiliary channels were collected for observation; their mixed system-power values do not enter the primary energy sum. The portable bundle includes selected source plist fields and receipt anchors, plus original raw-frame byte ranges and hashes. The parser recomputes power/energy consistency, source timestamp mapping and receipt continuity before integration.

The source timestamp is quantized, and its relation to the sample endpoint is not calibrated. Each sample is assigned the union of timestamp-at-start and timestamp-at-end possibilities, widened by an assumed counter lag. The primary lag assumption is <!-- claim:g3.primary-lag@g3-002 -->2 s<!-- /claim -->; other sensitivity cases are in protocol.json. The estimate uses the midpoint of this interval and a uniform-energy-within-sample assumption. Samples that are wholly inside a work window contribute to the lower bound; any sample that may overlap contributes to the upper bound. These are timing-attribution calculations, not a calibration of Apple's estimator.

For each block, component energy is the sum of CPU, GPU and ANE joules. Dividing by completed tokens gives J/token; dividing by block seconds gives mean watts. Thus mean watts divided by block token/s gives the same J/token. There is no idle subtraction. The exact component breakdown and timing ranges are in [MEASUREMENTS](../findings/qwen3-4b-prefill-decode/MEASUREMENTS.md).

A pair requires complete and equal work, a continuous power window and an active-versus-idle response in the corresponding accelerator domain. The response rule and all timing sensitivity cases are executable in `scripts/g3/power.py`. The original short prefill pair failed this rule on the GPU side; the longer r6 pair uses the ongoing r5 capture. Run IDs qualify request IDs, and the capture reference is checked explicitly. Host clocks label software boundaries; they are not timestamps for exclusive hardware occupancy.
