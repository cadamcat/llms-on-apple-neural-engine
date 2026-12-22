# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

This run measures complete Qwen3-4B FP16 on one M5 Pro through Core AI on both arms: a static-shape ANE path and a sequential GPU path. This differs from the [W4A16 service comparison](../w4a16-service-tradeoffs/) against MLX. The main plots use warmed stage blocks at inputs <!-- claim:g3.contexts@g3-001 -->500 / 1,024 / 2,048 / 4,096 / 8,192 / 16,384<!-- /claim -->; the ANE graph contexts are <!-- claim:g3.graph-contexts@g3-002 -->256 / 2K / 32K<!-- /claim -->. Actual graph calls are recorded, but no per-operation placement trace was collected in these blocks. The power-domain response supports activity on the requested accelerator, not exclusive execution of every operation there.

Both arms use identical source weights and initial token IDs. Decode performs <!-- claim:g3.decode-steps@g3-003 -->1,024<!-- /claim --> forwards from a prepared cache, including steps after EOS. Output tokens are freely generated, not forced to match. The recorded short-answer, cache and first-output reference checks do not establish equal task quality or perplexity. Inputs come from a single family built from the repository documentation; model assets and original logits are not in the portable package.

The main speed, mean power and J/token refer to the same work block, including host and request-handling time. Model load, pre-block warmup and post-block recovery are excluded. The initial single-request coverage results are separate measurements, each with <!-- claim:g3.coverage-steps@g3-004 -->256<!-- /claim --> decode forwards, and are not a cold-start benchmark. Consecutive requests or decode segments are not independent process repetitions.

Energy is the CPU + GPU + ANE software component sum during the work interval, without idle subtraction. It excludes unreported domains and is not wall-input energy. Thermal starts were not matched, observer overhead was not independently isolated, and estimator accuracy and latency are uncalibrated. The plotted bounds describe sample-time attribution under the stated timing assumptions, not statistical confidence or a calibrated sensor error bar. [Energy calculation](#procedure).

The short GPU prefill block at <!-- claim:g3.n.500@g3-005 -->500<!-- /claim --> had too few interior power samples for its response rule. The primary pair uses the longer follow-up session (r6 in the records), with <!-- claim:g3.supplement-count@g3-006 -->192<!-- /claim --> requests per arm and the same power capture. Other primary pairs come from the main session (r5); r4 is the coverage session. Original short blocks remain listed with their response status.

The implied compute and read rates use the measured token rates and the model's structure record. Prefill counts two FLOPs per projection weight per token; attention is listed separately. Decode assumes one read of every FP16 weight and the existing KV at each step, summing the cache growth across the block. The byte model excludes current-token writes and fixed-graph padding. These are effective model-work rates, not device counters; no DRAM traffic was measured. A nearly flat modelled byte rate is consistent with bandwidth-dominated execution, but cannot identify the bottleneck or distinguish ANE memory-access limits from graph and host costs. The same-machine synthetic ANE FP16 reference uses a different graph on one fixed shape, not a hardware peak. [Calculation](#procedure).

Larger contexts select larger fixed ANE functions. The function selection and curve transitions are observed together; a controlled change of graph shapes is still needed to isolate their cost. The [matched-graph run](../qwen3-4b-graph-capacity/) is that change for the whole ladder at once; it does not separate the cost of individual graph functions. These rates do not directly measure UMA bandwidth, and this FP16 run does not establish a quantized-path benefit. [Article](../../articles/05-qwen3-4b-prefill-decode-energy.md) · [Bundle](../../results/historical/g3-qwen3-4b/).

## Procedure

The [graph-ladder protocol](../../results/historical/g3-qwen3-4b/protocol.json) fixes Qwen3-4B source revision, FP16 precision, input IDs, cache capacity, function shapes and host identity. Both paths use Core AI, with separate model assets and engine implementations. A coverage request includes prefill and subsequent decode; the main stage figures instead use warmed repeated prefill or a continued decode request. Each prefill resets its KV and samples the first output. Stage decode starts at the stated initial KV and evaluates <!-- claim:g3.decode-steps@g3-007 -->1,024<!-- /claim --> sequential forwards with free continuation, continuing through EOS.

The importer keeps complete request results and commands, token-end clocks and graph begin/end events. The portable validator checks reset and carry state, counts, sequential graph work, KV progression and phase clocks. It then sums completed input or decode tokens and divides by the interval from the first request's start to the last request's end. Dispatch and recording gaps within this interval are part of the block. Loading, separate warmup and recovery lie outside it.

Energy follows the [shared component-energy rules](../../docs/METHODS.md#component-energy).

The implied prefill rate counts two FLOPs per transformer projection weight per input token. Attention is listed separately using the approximate mean causal context `n/2`; normalization and the output head are outside the projection count. The tied embedding and output head share one stored weight matrix. The same-machine synthetic reference is the median Core AI FP16 chain rate from `results/fresh/throughput.json`, also counting two source-equivalent operations per MAC.

The decode byte model assumes one full FP16 weight read and one existing-KV read per forward. For `s` forwards starting at KV length `n`, it sums `s × weight_bytes + kv_bytes_per_position × (s × n + s × (s − 1) / 2)` and divides by the whole block's measured time. Existing KV means positions before each forward; current-token writes and fixed-graph padding are excluded. This accounts for cache growth during the block. It estimates effective model bytes, not DRAM transactions, and a lower value than another engine does not identify a bottleneck.

## Rebuild the records

```sh
python scripts/verify_g3.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

These standard-library commands check the complete-model bundle without an Apple device. The first re-parses selected power plist fields, validates every request's clocks and KV work, and recomputes coverage and stage metrics. The others check published numbers and generated SVG identity. The model weights, compiled assets and original reference logits are outside the portable bundle.

For a research workspace containing the closed source runs, create a new import directory explicitly:

```sh
python results/historical/import_g3.py --workspace /path/to/research-workspace --output /path/to/new-g3-bundle
python scripts/verify_g3.py --bundle /path/to/new-g3-bundle
```

Device replay needs the fixed model revision, separately exported ANE/GPU FP16 assets, the recorded Swift host and Core AI environment, input IDs, reference controls and an authenticated software capture. Those are identified in protocol.json and provenance.json. This repository's synthetic `ane-scope run` suites do not run the full-model experiment. A portable full-model device launcher is not included.
