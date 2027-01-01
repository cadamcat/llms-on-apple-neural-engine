# Provenance ledger

All entries below are marked `historical_import: true`. Paths are workspace-relative and omit any user-specific absolute prefix.

## Names

The bundles, scripts and claim markers keep short identifiers from when the experiments ran. The pages use these names:

| Identifier | Name in the pages | Finding |
|---|---|---|
| `g1w` | E4B QAT runs | [Quantized speed-up conditions](../findings/quantized-speedup-conditions/), [QDQ multiply](../findings/coreai-qdq-multiply-scale/) |
| `g2` | W4A16 service run | [W4A16 service](../findings/w4a16-service-tradeoffs/) |
| `g3` | graph-ladder run | [Prefill, decode and energy](../findings/qwen3-4b-prefill-decode/) |
| `g4a` | matched-graph run | [A graph sized to each input](../findings/qwen3-4b-graph-capacity/) |
| `g5` | attention runs | [Attention precision](../findings/attention-product-precision/) |
| `g6` | repeat run | [Repeat and decode query width](../findings/qwen3-4b-graph-capacity/#repeat-and-decode-query-width) |
| `g7` | two-runtime comparison | [Same codes in two runtimes](../findings/coreml-coreai-same-codes/) |
| `g8` | storage-form comparison | [Direct INT4](../findings/coreml-direct-int4/) |

In records, engine `C` is W4A16 on ANE, `A` is A8W4 on ANE and `G` is the GPU; a following number is the tile size in positions.

## The first imported records

| Evidence | Original source | Content | Record |
|---|---|---|---|
| Core AI W8A8 128 | `results/g1-int8-control-20260910/runs/coreai-heldout-w8a8-128/result.json` plus paired `run.json` | 30 measured rows, 34.7269958834T headline, controls and process metadata | Path in `selected-evidence.json` |
| Core ML W8A8 process 1 | `results/g1-int8-control-20260910/runs/heldout-w8a8-128-1/result.json` plus paired `run.json` | 30 measured rows, 34.2644425287T | Path in `selected-evidence.json` |
| Core ML W8A8 process 2 | `results/g1-int8-control-20260910/runs/heldout-w8a8-128-2/result.json` plus paired `run.json` | 30 measured rows, 34.2480767946T | Path in `selected-evidence.json` |
| Core AI FP16 baseline | `results/g1-int8-control-20260910/runs/coreai-heldout-fp16-128/result.json` plus paired `run.json` | Same-round FP16 denominator, 30 measured rows | Path in `selected-evidence.json` |
| Core ML FP16 pair | `results/g1-int8-control-20260910/runs/heldout-fp16-128-1/result.json` and `heldout-fp16-128-2/result.json` plus paired `run.json` | Same-round FP16 denominators, 30 rows/process | Path in `selected-evidence.json` |
| Wide K512 A8W4 pair | `results/g1-w4-bridge-20260910/runs/a8w4-128-1/result.json` and `a8w4-128-2/result.json` plus paired `run.json` | Same-round full wide baselines, 30 rows/process | Path in `selected-evidence.json` |
| Wide K512 A8W4 | `results/g1-w4-bridge-20260910/runs/a8w4-2-bench/result.json` plus paired `run.json` | 30 measured rows, p50 0.399729ms | Path in `selected-evidence.json` |
| Split K32 A8W4 | `results/g1-w4-bridge-20260910/runs/split32-2-bench/result.json` plus paired `run.json` | 30 measured rows, p50 1.773229ms | Path in `selected-evidence.json` |

Context sources retained for interpretation include `results/g1-int8-control-20260910/REPORT.md`, `results/g1-w4-bridge-20260910/REPORT.md`, an earlier reproduction package, and the group Core ML report and review. The reports cite the ANEMLL public benchmark gist as external context: https://gist.github.com/Anemll/49e219448ad350ef67ff4bfdcb9ebd8c. That citation is attribution/context, not an independent validation of these imported rows.

Hardware and software version claims must be taken from each original run/prepared metadata; this ledger does not infer a machine model from a headline. No absolute paths, full system logs, model weights, or compile caches are included.

## The first imported timings

The INT8 control recorded Core AI W8A8 at **34.73 T source-equivalent ops/s**,
with a paired FP16 baseline giving **1.89×**. Two Core ML W8A8 processes
recorded 34.26 and 34.25 T ops/s against their own same-round FP16 baselines.
The source graph is 128 layers at `[1, 512, 64, 64]`, with 30 measured calls
after four controls and ten warmups in each process.

The W4 bridge recorded a wide K512 A8W4 p50 of **0.400 ms** and a K32 split p50
of **1.773 ms**, both two-layer and 4096-position controls, for a recomputed
ratio of **4.44×**. That is a structural cost for this synthetic bridge. It is
not a claim that slicing, narrow convolution, reduction or fusion alone caused
it.

Both are preserved with every measured timing row, process
identity, control-admission field, source path and epoch range in
[`selected-evidence.json`](../results/historical/selected-evidence.json),
including the same-round FP16 baselines and both wide A8W4 processes, so each
speed-up pairs within its own round. Every headline recomputes from those rows
and the recorded `projection_ops`; no summary-only number is used.

These reports use modified Hadamard and low-entropy controls. They are not a
strict reproduction of arbitrary Gemma or Q4_0 weights, and a persisted INT4
graph or a preferred-device entry is not proof of physical INT8 on the ANE.

Two further experiments from the same workspace — the cross-model validation of
a derived arithmetic model, and the bisection that localized its first
unexplained residual — are imported separately and written up in
[findings/](../findings/). Their provenance is in
[PROVENANCE.md](PROVENANCE.md); they are rechecked by
`python results/historical/tests/verify_arithmetic.py`.

The initial Python MLP comparison and its IOSurface growth are preserved in
[ane-vs-gpu-prefill.json](../results/historical/ane-vs-gpu-prefill.json). They are
followed by [native-mlp-followup.json](../results/historical/native-mlp-followup.json):
native host and pipeline progress, separate timing rounds, and
bounded C64/C256 memory passes. The later observations do not rewrite the old
failure or establish indefinite stability. No cross-round ratio is formed by
mixing an old ANE measurement with a new GPU denominator.

### How the records were selected

A standard-library extractor
([extract.py](../results/historical/extract.py)) reads each run's `result.json`
and its paired `run.json`, keeps every `phase == measured`
record and recomputes the median from `duration_ns`. Each record keeps its
start and end epoch nanoseconds, duration and measured index;
process identity comes from the paired run metadata. Control admission is
retained exactly as recorded: numerical pass, ANE control participation,
preferred-device evidence, memory gate, repeat hashes and child return code.

The source experiments used `[1, 512, 64, 64]`, 128 layers for the INT8
throughput controls and two layers for the bridge comparison; the bridge report
states 4096 spatial positions. The throughput denominator is the source-graph
projection recorded by the original run, not a physical MAC count. The timing
interval is the Swift prediction or function-run interval, excluding output
copy, hashing and persistence.

The extractor imports no array, model or device library. It copies no weights,
assets, system logs or compiled packages, serialises no absolute path, and
reruns nothing. It reads a configurable `ANE_SCOPE_SOURCE_ROOT` and emits
workspace-relative paths only.

### Audit limits

`result.json.records` is the source for every retained timing row; the paired
`run.json` supplies process PID, reported p50 and p95, projected ops,
runtime and format, and the run-level gates. The optional per-run
`admission.json` path and `benchmark_admitted` field are recorded where present.

The median is recomputed from the measured `duration_ns` rather than copied.
Reported throughput stays a run summary, because it depends on that run's
`projection_ops` and timing summary — but with the full 30-row record list the
headline can be recalculated independently.

The hardware string comes from the source run's tooling record
and macOS manifest, not inferred from a benchmark number. The fixed shape comes
from the corresponding protocols and reports. These are provenance fields: they
describe the machine that produced the imported records, and say nothing about
where the current package has been run.

Two interpretation limits are worth repeating here because they are easy to
lose when reading old records: ANE control participation is process-and-call
evidence, not per-operation accounting; and a preferred compute unit is plan
evidence, not execution. See [PROVENANCE.md](PROVENANCE.md) for the per-record
source ledger.

## Execution-model evidence

Two further experiments were imported by
[import_arithmetic.py](../results/historical/import_arithmetic.py), which reads
`results/g1-generalize-20260910` and `results/g1-localize-20260910` in the closed
workspace and lists every file it reads.

| Evidence | Content |
|---|---|
| [cross-model-validation.json](../results/historical/cross-model-validation.json) | Per-model output counts, residual counts and maximum relative L2 for a derived arithmetic model, plus the 13 residual coordinates with their predicted and actual pre-quantization values |
| [dot-localization.json](../results/historical/dot-localization.json) | The seven-level bisection ladder with its guards, the 32 terms of the located dot product, the single-coordinate counterfactual trace, and the open subnormal hypothesis |

Only derived scalars are copied. **No weight tensor, activation array or model
file is published**, and the extractor imports no array, model or device library.
Both files carry `historical_import: true` and are rechecked, without a device,
by [verify_arithmetic.py](../results/historical/tests/verify_arithmetic.py). What
they show is written up in [findings/](../findings/).

## ANE-versus-GPU comparison

[import_prefill.py](../results/historical/import_prefill.py) reads
`results/g1-prefill-20260910` in the closed workspace and emits
[ane-vs-gpu-prefill.json](../results/historical/ane-vs-gpu-prefill.json):
latency percentiles for three paths, the ratios between them, process
footprints, per-variant IOSurface growth, the recorded gates, the external
sources cited for the leak, and the completeness record showing that three of
nine planned timed processes finished.

It copies derived scalars only — no weights, activations or model files — and is
rechecked without a device by
[verify_prefill.py](../results/historical/tests/verify_prefill.py). The write-up
is in [findings/ane-vs-gpu-prefill](../findings/ane-vs-gpu-prefill/) and
[findings/iosurface-per-call-growth](../findings/iosurface-per-call-growth/).

## Native MLP follow-up

[import_native_followup.py](../results/historical/import_native_followup.py) writes
[native-mlp-followup.json](../results/historical/native-mlp-followup.json), which retains
the timing and memory scalars of the native tiled-asset round (named G1-TILE in the
record's scope field) with their source identities. The earlier native host and
persistent-pipeline development contributes no timing rounds to this selection. The
tiled-asset round used that native persistent host: 64- and 256-position tiles
passed bounded memory checks, and the 256-position tile at 4K measured 582.19 ms against its
same-round GPU 152.25 ms. For the natural 16→32 memory window of that tile,
Swift grew by 16,384 bytes and the Python controller by 114,688 bytes. Long-term
stability, energy and coexistence remain unmeasured; A8W4's failed 256-position memory gate
is not covered by the W4A16 pass.

The Python MLP SDK probe used Xcode 26.6 / macOS SDK 26.5. The fresh synthetic
suites use Xcode/SDK 27.0. Follow-up runtime and binary identities are retained
per source run, not inferred from either headline. Timing interfaces and
process counts must be read within each round; no old/new measurements are pooled.

## Implementation origins

[code-origins.json](code-origins.json) lists the selected local research recipes by origin path. They were refactored into generic fixture generation, Core ML/Core AI exporters, persisted-asset audits and Swift hosts. No original model weights or compiled assets are shipped. Imported records describe their original protocol; fresh package results have their own source identities and are separate observations.

## Arithmetic article evidence

[arithmetic-reference-evidence.json](../results/historical/arithmetic-reference-evidence.json) is a small historical excerpt added for [article 03](../articles/03-arithmetic-compatibility.md). It retains exact JSON pointers and values with their source paths. A separately labeled streaming read of the old FP16/W8A8 outputs confirms the FP16 denominator of their relative-L2 comparison. This is a document-evidence recheck, with zero new device calls. The historical source files and existing result bundles were not overwritten.

## Documentation figure sources

[figures/manifest.json](figures/manifest.json) records each SVG's source paths and its plotted values or semantic scope; `render_figures.py --check` regenerates every figure and compares the bytes. The plots use the fresh or historical source identified for each figure; distinct experiments are never pooled, and the diagrams describe documented method. Generation and checking use the Python standard library alone, execute no device experiment, and are byte-reproducible. See the [figure catalog](../scripts/figures/README.md) for the regeneration commands and what the checks do not cover.

## W4A16 service run

The [W4A16 service bundle](../results/historical/g2-w4a16-night/) is marked `historical_import: true`:
its source is the separate closed-workspace r4 run on 2026-09-11, not one of the
public package's `fresh` suites. The r4 device phase reused only the original
completed baseline; earlier stopped device attempts are not pooled.

[import_g2.py](../results/historical/import_g2.py) records every source read in
[provenance.json](../results/historical/g2-w4a16-night/provenance.json). It exports
selected fields from all P2 control/warmup/measured records and all 578,711
P1/P3/saturated events, exact arrival offsets, all audited r4 sensor/resource
samples, P0 natural checkpoints, classifications and failure statuses. Gzip
streams have fixed metadata. No sample is discarded because of latency, thermal
mismatch or memory-baseline behaviour.

The r4 run recorded no toolchain versions. `protocol.json` takes them from the
same-day preflight package verification and Xcode recheck, and the OS build from
the r3 attempt; a post-run statement says that no software changed that day. The GPU host
ran MLX 0.32.2 from the workspace `performance/.venv`, which the frozen
`g2_client.py` launches.

Absolute workspace prefixes are removed from metadata paths; numeric clocks,
values and per-request input/output hashes are unchanged. Paths in these records identify
workspace sources and are not promised repository files. Model tensors, private
process listings, complete power bytes and compiled assets are not included.

The thermal classifier `scripts/g2/thermal.py` is copied from the workspace
`g2_thermal.py`. The new portable
accounting checks selected rows against imported expectations. It does not
re-execute the original 87-check audit, materialize numerical references or
re-establish per-PID placement from the private unified logs.

The screensaver note is a post-run statement, supported by process-presence snapshots; the classifier and original outcomes are unchanged. Energy remains
undetermined after the complete strict power parse failed. Detailed limits and
reproduction levels live in [SCOPE](../findings/w4a16-service-tradeoffs/METHOD.md#test-conditions-and-limits) and
[REPRODUCING](../findings/w4a16-service-tradeoffs/METHOD.md#rebuild-the-records).

## Graph-ladder run

[import_g3.py](../results/historical/import_g3.py) extracts closed r4, r5 and r6 records into [g3-qwen3-4b](../results/historical/g3-qwen3-4b/). r4 contributes single-request coverage and recorded output controls; r5 contributes the stage matrix and complete shared capture; r6 contributes the longer short-prefill pair. Request IDs are qualified by run, and r6 points to the same r5 power stream.

The importer reads source request results and commands, not the analysis report. It re-serializes an explicit whitelist of original plist fields for elapsed time, timestamp, thermal state, invalid flags and component power/energy. Original frame byte ranges link the extracts to the archived capture; receipt clocks and recorded decoded values allow an independent parser check of the public fields. Unselected hardware/process fields are omitted. The public extract cannot reproduce an audit of every original telemetry channel; the all-channel audit and process closure are imported records.

Inputs are token IDs from a frozen snapshot of this repository's own documentation. Token counts and source-document paths are bundled; the original text snapshots, model weights, compiled assets and logits arrays are not. The model revision, asset preparation and host source identity are research-run metadata, not evidence of a new public-suite device run. Both arms use Core AI; the W4A16 service run's MLX version does not describe them.

The [provenance manifest](../results/historical/g3-qwen3-4b/provenance.json) lists every read source and the transformations. The portable energy and token-contract code adapts the recorded research checks; origins are listed in [code-origins.json](code-origins.json). Bundle regeneration and document maintenance do not execute a device.

## E4B QAT and attention runs

[import_g1w.py](../results/historical/import_g1w.py) reads the closed E4B QAT rounds and writes [g1w-e4b-mobile-qat](../results/historical/g1w-e4b-mobile-qat/) plus the QDQ probe records in [the finding's reproduction](../findings/coreai-qdq-multiply-scale/repro/recorded/). Timings keep every measured call's duration for the zero-weight, depth, codebook, scale and E4B rounds; warmup, control and output hashes are dropped. Numerical results are copied as scalar fields: E4B relative L2 per graph, compile-fallback cases, the GELU zero control and the unit-scale QDQ rounding counts. Unified-log messages are reduced to the compile-error and fallback lines, without source-file prefixes or temporary paths. The summaries recorded when each round closed travel alongside, so the verifier checks its recomputation against them.

The probe records are the raw FP16 outputs, saved graph text and per-call ANE request counts of the executed package. `host.swift` is byte-identical to that package; `export.py` and `run.py` were reformatted, with parsed syntax trees identical to the executed files.

[import_g5.py](../results/historical/import_g5.py) writes [g5-attention](../results/historical/g5-attention/): per-operation timings for both speed rounds, the first round's recorded per-block means, the later round's absolute medians, both rounds' paired speed medians, and relative L2, row maximum and maximum absolute error per case. Replayed cases are collapsed after checking that they agree. FP16 inputs, device outputs and exported graphs stay in the research workspace.

Both importers refuse an existing output directory and regenerate byte-identical bundles from the same sources. Each `provenance.json` lists every source read.

## Matched-graph run

[import_g4a.py](../results/historical/import_g4a.py) reads one closed run and writes [g4a-qwen3-4b](../results/historical/g4a-qwen3-4b/). It refuses a run that did not close in one attempt, a host that did not exit cleanly, a capture whose audit failed, and mismatches in the selected identity files frozen at launch: ANE metadata and main.hash, the GPU export record, and the host sources and binaries. Launch-frozen files are checked against their launch hashes at import; those hashes are not published. Compiled bytecode sizes and graph inventories are retained. Request results and commands are kept for every boundary, full and prefill request; the boundary request's input IDs are checked against the recorded inputs and dropped, and no logits are kept. Inputs are the same token IDs as the graph-ladder run; the recomputation requires the input file to be among the graph-ladder bundle's sources.

Asset identity keeps each ANE tier's graph inventory, compile receipt and short flow check, and the GPU asset's export record. Runtime identity keeps the host's engine-selection excerpt, the launch hashes of the host binaries, which the repeat run compares, and the diff of the three Swift sources from the graph-ladder host. Power frames are reduced to the same whitelist as the graph-ladder run. The run's recorded summary travels with the bundle so the verifier can compare. Disk fields from the load gate and the observer are kept with host start and end times; process IDs and command lines are dropped.

With `--leak-output` the importer also writes the [disk observations](../findings/ane-compiler-service-disk/evidence/) from saved terminal output: lsof rows are parsed and the per-user temporary directory is rewritten as `$TMPDIR`; the prompt, inode numbers and session user name are removed, and the importer refuses output that still contains that name or a personal path. `provenance.json` lists every source in both outputs.

## Repeat run

[import_g6.py](../results/historical/import_g6.py) reads one closed night and writes [g6-qwen3-4b](../results/historical/g6-qwen3-4b/). It refuses a run whose controller did not close without failed segments, a terminal with more than one attempt, a run configuration or launch record that differs from the frozen preparation, a host that did not exit cleanly, a capture whose audit failed and mismatches in identity files frozen at launch: tier metadata and main.hash, the W4 code inventory, the W4 reference summary, both host sources and binaries. Request results and commands are kept for every request of every query session and repeat arm; input IDs are checked and dropped, and no logits are kept. W4 codes are reduced to per-projection shapes, group size and maximum index; the admission logs are reduced to counts of direct ANE requests, request failures and Metal shader compilations. Power frames of all four captures use the matched-graph whitelist, tagged by capture. Load-gate, observer and reclaim-wait disk fields are kept; process IDs and command lines are dropped.

## Two-runtime comparison and the Core ML QDQ probe

[import_g7.py](../results/historical/import_g7.py) reads one closed run and writes [g7-coreml-coreai](../results/historical/g7-coreml-coreai/). It refuses a run with cancelled or unrun blocks, a launch record whose hash differs from the run's, a frozen workspace launch file whose bytes changed, a block that did not close, pass its controls or keep its final output, a preparation record that disagrees with its admission file, a mismatch between a recorded and a recounted ANE request count, out-of-order call clocks and a capture whose audit failed. It keeps every prepared configuration's asset audit, numeric comparisons, placement result and control-output hashes, which stand in for the unbundled outputs in the zero, repeat and cross-runtime comparisons, with Core ML compute plans reduced to operator, first output and preferred device class; one configuration's first placement check missed the `ios18.conv` prefix, and its offline recheck of the same log is kept as the admission of record. Per-call clocks are reduced to p50, p90, maximum and busy fraction. Power frames of all seventeen captures use the matched-graph whitelist, tagged by capture. Launch sources from this repository are named `ane-scope/<path>`. Their current working copies may have changed since the run and are not checked against the launch hashes; workspace launch files still must match. Process IDs, command lines, logs, models and output tensors are dropped.

[import_qdq_coreml.py](../results/historical/import_qdq_coreml.py) writes the [Core ML probe records](../findings/coreai-qdq-multiply-scale/repro/coreml/recorded/): the eight persisted graph texts, the six outputs of each of the sixteen 1,024 × 1,024 runs gzip-compressed with a zero mtime, each run's preferred devices and ANE request counts, and the recorded results of the 32 × 64 runs. The three probe sources in `coreml/` are the workspace files, unchanged. The portable verifier follows the saved QDQ connections and checks both quantize and dequantize scales, zero points and product-clamp bounds. The two-runtime verifier requires all six control-request counts before checking ANE participation. These checks validate the archived records; the recorded measurements and admission thresholds are unchanged.

## Storage-form comparison

[import_g8.py](../results/historical/import_g8.py) reads the closed original run and its follow-up and writes [g8-coreml-four-bit](../results/historical/g8-coreml-four-bit/). It refuses a phase that did not close or left jobs unrun, a launch record whose hash differs from the phase's, a frozen workspace launch file whose bytes changed, an original inventory other than completed, rejected and cancelled jobs, cancellations that do not match the rejections, a follow-up whose jobs are not exactly the rejected and cancelled ones with their original fields and order, a rejection other than a numerically passing admission refused only for a missing ANE control request, a block that did not close, pass its controls or keep its final output, a preparation record that disagrees with its admission file, an ANE request recount under the phase's clock mapping that differs from the record, out-of-order call clocks, a block inventory that differs from the final audit's and a capture whose audit failed.

Asset audits keep operator counts and, per projection, the codes and decoded-FP16 hashes, which the verifier compares across representations and with the reference inputs' codes; scale hashes are dropped. Each admission keeps its numeric comparisons, its placement result with the clock mapping it used, the ANE request counts under both mappings and the control-output hashes, which stand in for the unbundled outputs; Core ML compute plans are reduced to operator, first output and preferred device class. Per-call clocks are reduced to p50, p90, maximum and busy fraction. Power frames of all nineteen captures use the matched-graph whitelist, tagged by phase and capture. Idle windows keep the recorded idle means, and the process closures keep their counts. Capture audits retain sampler exit and reaping status but omit sampler PIDs. The second phase's records are named `recovery` at the source and `follow-up` in the bundle. The model revision and weight shapes come from the two-runtime comparison's records, whose inputs this one reused. Launch sources from this repository are not checked against the launch hashes. Process IDs, command lines, logs, models and output tensors are dropped.

## Hash reduction — 2026-09-15

Published records keep a hash only where a check or statement compares it and the hashed bytes are not in the repository: the W4A16 service run's per-request input and output hashes (repeated outputs, equal work), the W4A16 service slot comparisons now made on the inputs and arrival offsets themselves, the native follow-up call output hashes, the two-runtime control-output hashes (zero, repeat and cross-runtime identity), the repeat run's W4 code-inventory hashes (reference built from the exported codes), the matched-graph host launch hashes that the repeat run compares, the fresh device-suite records and their source identity, and the grouped-LUT reproduction, which is anchored to the fresh smoke record.

Removed without changing any value: every `products` map and its product-identity check; source hash maps in `provenance.json` and the older historical records, now lists of source paths; launch and runtime source hash maps; power-frame hashes; model, tier, metadata, header, export and asset-file hashes; the two-runtime comparison's clock, block-output and weight-code hashes; hashes of bundled outputs and archived scripts in the finding reproductions; `docs/code-origins.json` hashes; and the figure manifest's source, generator and SVG hashes, replaced by regeneration and byte comparison. The same pass removed the workspace's Chinese status sentence from `g2-w4a16-night/expected-summary.json` and three pre-registration excerpts from `arithmetic-reference-evidence.json`.

The importers were changed to write the reduced records and rerun against the closed workspace; their output matched the reduced files except for transformation text and the sources no longer read. `arithmetic-reference-evidence.json`, `coreml-native-k64-rejection.json` and `quantization-provenance.json` have no importer and were edited directly.

## Grouped-LUT reproduction

[findings/coreai-flattened-scale/repro](../findings/coreai-flattened-scale/repro/) packages two cases of the fresh `smoke` suite. The files under `frozen/ane_scope/` are unchanged copies of the measured source snapshot, with hashes equal to that record's source identity; the recorded outputs, fixture arrays and MLIR text are copied unchanged, and `recorded/results.json` selects the two cases and their environment from the published record. `run_device.py`, `verify.py` and `archive.py` are new packaging helpers written for the reproduction, not part of the measured source.

## Short decode query import

[import_short_query.py](../results/historical/import_short_query.py) writes the [recorded outcomes](../findings/ane-short-decode-query/repro/recorded/) of five diagnostic probe runs. For each width it keeps the probe result, host return code and same-history comparison; the host's unified log is reduced to direct ANE request successes, failure status lines and loaded function names, and the MPSGraph assertion to its error code and counts. It keeps the decode functions' input signatures, the `torch.export` constraint line of the width-1 trace export and the two-line host allow-list diff. The archived export and probe scripts are checked against the hashes recorded at import.

## Palettized placement import

[import_palettized_placement.py](../results/historical/import_palettized_placement.py) writes the [recorded pair](../findings/coreai-palettized-weights-gpu/repro/recorded/) from two one-layer bundles. It keeps each export record and probe result; each process-name log stream is reduced to direct ANE request and Metal shader-compile counts plus its validation, compile, load, compile-failure and delegate-option lines, with pointer values and build paths removed.

## Export-form timings

[import_export_layout.py](../results/historical/import_export_layout.py) reads five closed sessions and writes the [recorded timings](../findings/ane-export-layout/repro/recorded/). It recomputes each graph's relative L2 from the saved output and its FP32 reference, recounts the ANE requests from the host's log and refuses a value that differs from the record. Every timed block is kept; output arrays, logs, model paths and process IDs are dropped. A sixth, placement-only session over the same attention graphs is omitted. The scripts in `repro/` are the ones that ran, with the path of the Anemone checkout and two comments changed; the runner gained support for groups of three forms between the MLP and the attention sessions, which leaves the order of pairs unchanged.

## Product rounding

[import_product_rounding.py](../results/historical/import_product_rounding.py) writes the [recorded tests](../findings/ane-product-rounding/repro/recorded/) of the rounding rule on two Macs, the scaled attention, the simulation, the M1 Pro timings, the recount of the 4-bit gate outputs, a later run of the blocked form with newer coreai-models code, and the linear-layer example. It recomputes every frozen prediction from the stored inputs and refuses a difference, recomputes attention errors from saved outputs, and recounts ANE requests from logs for the M1 Pro, Core ML and QDQ runs. Inputs and outputs of the fourteen synthetic graphs are published; graphs with values from a model are reduced to counts and errors. Logs, model paths, process IDs, prompts and the simulated per-token values are dropped. `repro/export.py` is a shorter rewrite of the exporter that ran; `repro/run.py` is the runner of the [export-form reproduction](../findings/ane-export-layout/repro/), unchanged.

The [blocked-attention scripts](../findings/ane-product-rounding/repro/blocked-sdpa/) were written for coreai-models #778. Their released inputs are the saved `q`, `k` and `v` of layer 1, compressed and otherwise unchanged, with the token IDs they came from.

## Documentation layout — 2026-12-22

Each imported experiment's conditions, procedure and tables moved from the shared documents to `METHOD.md` and `MEASUREMENTS.md` beside its finding, and the experiments are named by what they tested instead of by [short identifiers](#names). No recorded value, criterion or published quantity changed; table headers and figure labels were reworded. The former `VALIDATION.md` was a dated log of import checks and was removed, except for the source comparison and resource peaks now in [REPRODUCING](REPRODUCING.md#current-checkout-versus-the-measured-source) and the record counts now in each `METHOD.md`. The former `HISTORICAL.md` is the section on the first imported records above. The earlier versions remain in the git history.
