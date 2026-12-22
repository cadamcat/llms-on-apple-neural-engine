# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Matched graphs: conditions and limits

This run measures the same complete Qwen3-4B FP16 model and inputs as the [graph-ladder run](../qwen3-4b-prefill-decode/), adapting its Swift host to one ANE graph per input: capacities <!-- claim:g4a.capacities@g4a-001 -->768 / 1,280 / 2,304 / 4,352 / 8,448 / 16,640<!-- /claim --> for inputs <!-- claim:g4a.contexts@g4a-002 -->500 / 1,024 / 2,048 / 4,096 / 8,192 / 16,384<!-- /claim -->. The GPU keeps its <!-- claim:g4a.gpu-capacity@g4a-003 -->32,768<!-- /claim -->-position asset. One boundary request per arm records graph events, and those events use only functions of the arm's capacity. The timed requests do not record graph events; they run in the same host session after the boundary request. ANE execution is supported by direct ANE requests logged from the host process in short per-tier checks before the run (none on the GPU path) and by ANE counter energy in every ANE block. That is participation evidence, not exclusive per-operation placement; the GPU counter also records energy during every ANE block.

Decode is teacher-forced: each of <!-- claim:g4a.repetitions@g4a-004 -->3<!-- /claim --> requests per arm continues with the same 257 token IDs from an earlier GPU run, so both paths process the same continuation and step count at a given input size. Across sizes the continuation is fixed, but attention work grows with KV length. It measures work, not generation quality. The warmup request's first and last logits are finite for every arm, and at 1K both arms match an independent reference within the recorded thresholds; no broader quality evaluation was run. The three decode requests share one host session and are repetitions, not independent processes. The whole matrix is one run on one machine; a [later night](#repeat-and-query-width-conditions-and-limits) repeated it in new host sessions.

Decode rate divides <!-- claim:g4a.decode-steps@g4a-005 -->256<!-- /claim --> steps per request by first-to-last-token time, summed over the three requests; prefill rate divides completed input tokens by a whole block of one-token requests, gaps included. Model load, warmup and the quiet periods are excluded. Energy is the CPU + GPU + ANE software component sum over those windows at a <!-- claim:g4a.primary-lag@g4a-006 -->2 s<!-- /claim --> counter lag, without idle subtraction; it is neither wall-input energy nor energy attributed to the named accelerator. Each block is admitted separately; the whole capture's audit also passed. The plotted bounds describe sample-time attribution, not sensor accuracy.

Three ANE blocks have median CPU power more than 1.35× that of the neighbouring inputs on the same path: both ANE 4K blocks and the ANE 1K decode block. The disk was nearly full and diagnostic commands ran during the ANE 4K session; the cause of the 1K block's raise was not isolated. These blocks are reported as measured, with ratios without the CPU counter beside them; the [repeat](#repeat-and-query-width-conditions-and-limits) reran every arm. Thermal starts were not matched.

The ladder comparison uses that run's warmed prefill blocks and the first <!-- claim:g4a.decode-steps@g4a-007 -->256<!-- /claim --> steps of each of its decode blocks, with energy integrated over the same steps. Ladder decode was freely generated from a carried cache rather than teacher-forced; the forward work per step is the same. The GPU rates of the two runs agree within <!-- claim:g4a.vs-g3.gpu-speed@g4a-008 -->0.97–1.02×<!-- /claim -->, supporting graph capacity as a major explanation, without bounding machine-state effects on ANE. The runs did not match thermal starts or isolate every change to the host and decode protocol.

The implied compute and read rates follow the [ladder run's model](../qwen3-4b-prefill-decode/METHOD.md#procedure), over KV N to N + 255 for decode, with causal attention at N/2 keys listed as a separate part. They exclude fixed-graph padding, including the seven padded query positions of each decode step, and current-token writes; removing four logical query positions brought little speed benefit, without establishing how much compiled padding work was removed ([repeat](#repeat-and-query-width-conditions-and-limits)). They are model-work rates, not device counters.

During the run a system service kept each ANE host's deleted compile input open; one GPU load waited at the disk gate between blocks. That wait does not overlap a measured block. [Disk finding](../ane-compiler-service-disk/) · [Article](../../articles/06-qwen3-4b-matched-graphs.md) · [Bundle](../../results/historical/g4a-qwen3-4b/).

## Matched graphs: procedure

The [matched-graph protocol](../../results/historical/g4a-qwen3-4b/protocol.json) fixes the inputs, ANE capacities, GPU asset, continuation IDs, repetitions, prefill counts, quiet and tail periods and the admission margin. Inputs run from the largest to the smallest, and the first path alternates between inputs. For each input and path one host session loads the model and runs a boundary request of 257 outputs with graph telemetry, waits <!-- claim:g4a.quiet@g4a-009 -->25 s<!-- /claim --> idle, runs <!-- claim:g4a.repetitions@g4a-010 -->3<!-- /claim --> teacher-forced full requests, waits again, runs the prefill block (<!-- claim:g4a.prefill-counts@g4a-011 -->130 / 90 / 55 / 34 / 15 / 7<!-- /claim --> one-token requests for the six inputs) and closes after a short tail. Every host must close cleanly. Before each load the runner waits until the volume's important-usage capacity is at least the recorded gate.

The portable validator adapts the ladder run's token contract to a fixed capacity per request: output counts, token clocks, phase clocks, reset state, final KV within capacity, and forced IDs equal to the generated IDs. For the boundary request it also walks the graph events: sequential device work, KV progression and, on ANE, the capacity in every graph name and the query width of 64 for prompt chunks and 8 for decode.

A decode block's windows are first to last token of each full request; its rate is <!-- claim:g4a.decode-steps@g4a-012 -->256<!-- /claim --> steps per request divided by the summed window time. A prefill block's single window runs from the first request's start to the last request's end. Energy integrates the union of a block's windows, counting each power sample once with the same endpoint, lag and midpoint rules as the ladder run; lower and upper bounds use wholly-inside and possibly-overlapping samples. A block is admitted when the capture's power stream is complete with no clock issues, the block ends at least <!-- claim:g4a.margin@g4a-013 -->15 s<!-- /claim --> before the last power receipt, the accelerator domain responds to the work under the [shared response rule](../../docs/METHODS.md#component-energy), and timing coverage holds at 0, 1, 2 and 5 s lags. All requests must use the protocol's decode query width. The recomputation must equal the request statistics, block rates, integration-window fields, energy bounds, normalized energy, response and admission the runner recorded.

A block's CPU median power uses samples wholly inside its windows with no lag. The energy figure marks a block whose median exceeds 1.35× that of both neighbouring inputs on the same path.

Ladder comparison: prefill uses that run's primary prefill pairs; decode uses the first 256 token clocks of each of its decode blocks, from request start to the 256th token's end, and integrates its energy over that window with its single-window rule, which must pass its integrity checks.

The implied rates reuse the ladder run's model-work counts. Prefill adds causal attention FLOPs at `n/2` mean keys to the projection FLOPs. Decode splits the per-step read into `weight_bytes` and `kv_bytes_per_position × (n + (s − 1) / 2)` for `s = 256` steps from KV `n`, multiplied by the measured decode rate.

The disk table pairs each host session with the last load-gate reading before it; rows that waited below the gate precede it. The change for a session is the difference to the next session's reading.

## Repeat and query width: conditions and limits

The repeat is one night on the same machine, inputs, continuation IDs and per-block energy rules as the matched-graph run, in <!-- claim:g6.captures@g6-001 -->4<!-- /claim --> power captures. Between captures the power stream closes so the ANE compiler reclaim task can release held compile inputs before the next capture opens. Ten idle minutes with no model open and close the night; their component power, <!-- claim:g6.idle-power@g6-002 -->0.31–0.87 W<!-- /claim -->, is recorded and not subtracted.

**Query width.** New FP16 tiers from the same frozen exporter add a four-position decode function to the eight- and 64-position functions, whose signatures equal the first run's. The query sessions use the first run's host rebuilt with a wider query allow-list; that two-line change is the only source difference. Each input runs both widths in one host, the first width alternating between inputs, and the boundary request's graph events record the decode function each width selected. At admission the two widths returned the same logits under the same greedy history. The width comparison is within this night; it is not a comparison with the first run's binaries. A one- or two-position query does not execute ([finding](../ane-short-decode-query/)).

**W4 placement.** The W4 tiers use the upstream iOS preset `4bit_weight_palettized_group32`: one 16-entry lookup table per 32 output channels for every projection, with the embedding, output head, activations and KV in FP16. Every FP16 tier's admission logged direct ANE requests from the host process and every FP16 block carries ANE counter energy. Both W4 admissions logged <!-- claim:g6.w4.admission-ane-requests@g6-003 -->0<!-- /claim --> direct ANE requests and up to <!-- claim:g6.w4.metal-compiles@g6-004 -->259<!-- /claim --> Metal shader compilations, and every W4 block carries no ANE counter energy, so its energy admission fails the ANE response rule. The W4 numbers are therefore GPU execution of that preset through the ANE-preferred Core AI host; they measure neither 4-bit weights on ANE nor the GPU path's own 4-bit asset. The admission log stream opened after the host reported ready; a matched one-layer pair logged from before load shows the palettized bundle's ANE compile failing ([finding](../coreai-palettized-weights-gpu/)). The W4 first output matched a CPU model built from the exported codes within KL <!-- claim:g6.w4.reference-kl@g6-005 -->0.00004<!-- /claim -->; that reference checks conversion and execution of those codes, not the KMeans that chose them. Against the FP16 reference the quantized model's 1K first-output KL is <!-- claim:g6.w4.quantization-kl-1k@g6-006 -->0.26<!-- /claim -->; no quality evaluation was run.

**Repeat.** Every matched-graph arm ran again with the same assets, host binaries and protocol in new host sessions, with each input's arm order reversed. Its speeds are <!-- claim:g6.repeat.speed@g6-007 -->0.97–1.02×<!-- /claim --> those of the first run; component energy per token in the repeat is <!-- claim:g6.repeat.decode-energy@g6-008 -->0.89–1.15×<!-- /claim --> of the first run's in decode and <!-- claim:g6.repeat.prefill-energy@g6-009 -->0.87–1.04×<!-- /claim --> in prefill. Thermal starts were not matched between runs, and both runs are on one machine. The repeat records one change between host sessions at each input. Ranges across input lengths and both runs describe the observed points, not repeatability or prediction intervals for a fixed input. Two runs do not establish bounds on future energy variation.

[Measurements](MEASUREMENTS.md#repeat-and-query-width) · [Method](#repeat-and-query-width-procedure) · [Bundle](../../results/historical/g6-qwen3-4b/)

## Repeat and query width: procedure

The [repeat protocol](../../results/historical/g6-qwen3-4b/protocol.json) lists the segments of each capture. A query session loads one ANE tier in one host. For each decode width it runs a boundary request of 257 outputs with graph telemetry and checks that the decode graph events use that width's function; at 1K the first output is compared with the tier's reference (the HF FP16 reference, or for W4 the CPU model built from the exported codes). It then waits 25 s idle and runs three teacher-forced full requests, width by width, with the first width alternating between sessions; W4 sessions add the matched-graph prefill block. Repeat arms run the matched-graph procedure unchanged. An idle segment records its window with no host. Before each load the runner waits for the important-usage gate. Between captures it waits up to eight minutes for the reclaim task to act, then opens the next capture.

Blocks, windows, integration, bounds and admission follow the [matched-graph procedure](#matched-graphs-procedure), each block against the last power receipt of its own capture. The verifier also requires: every timed request's query to match its width; the boundary graph events to include the width's decode function at the tier's capacity; direct ANE requests in every FP16 admission log and none, with Metal shader compilations, in both W4 admission logs; ANE counter energy in every FP16 block; and in every W4 block zero ANE counter energy with the ANE response rule as the only failed admission condition. Repeat ratios divide each repeat block by the first run's block recomputed from its own bundle. Idle power is the component energy over the window at the 2 s lag divided by its length. The recomputation must equal the rates, energy fields, admissions and idle power the runner recorded.

## Rebuild the matched-graph records

```sh
python scripts/verify_g4a.py
python scripts/verify_ane_compiler_disk.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

The first checks every request's clocks, KV contract and configured query, and walks the boundary requests' graph events. It compares request statistics and each block's rate, energy bounds, normalization and admission with the recorded summary; it also recomputes the ladder comparison from that run's bundle. The second recomputes the disk observations. Neither needs a device.

To rebuild from a research workspace containing the closed run, write new directories:

```sh
python results/historical/import_g4a.py --workspace /path/to/research-workspace --output /path/to/new-g4a --leak-output /path/to/new-disk-evidence
python scripts/verify_g4a.py --bundle /path/to/new-g4a
```

Device replay needs the six ANE tier assets and the GPU asset identified in asset-identity.json, the recorded Swift host, a sudo-authenticated power capture and enough free disk for every ANE load in the run. A portable launcher is not included.

The verifier covers <!-- claim:g4a.requests@g4a-014 -->710<!-- /claim --> request results, <!-- claim:g4a.power-samples@g4a-015 -->5,004<!-- /claim --> power samples and all <!-- claim:g4a.blocks@g4a-016 -->24<!-- /claim --> blocks.

## Rebuild the repeat and query-width records

```sh
python scripts/verify_g6.py
python scripts/summarize.py
```

The verifier checks every request's clocks, KV contract and query width, the boundary graph events, the admission-log placement counts and each block's rate, energy and admission against the recorded summary, and divides the repeat blocks by the first run recomputed from its bundle. It needs no device.

To rebuild from a research workspace containing the closed run:

```sh
python results/historical/import_g6.py --workspace /path/to/research-workspace --output /path/to/new-g6
python scripts/verify_g6.py --bundle /path/to/new-g6
```

Device replay needs the repeat's FP16 and W4 tiers and the W4 codes identified in asset-identity.json, the matched-graph assets, both host binaries and a sudo-authenticated power capture. A portable launcher is not included.

The short decode query outcomes are checked with `python findings/ane-short-decode-query/repro/verify.py`; the device steps and archived scripts are in [its reproduction](../ane-short-decode-query/repro/README.md). Rebuild the recorded outcomes from a research workspace with `python results/historical/import_short_query.py --workspace /path/to/research-workspace --output /path/to/new-recorded`. The palettized placement pair is checked with `python findings/coreai-palettized-weights-gpu/repro/verify.py` and rebuilt with `python results/historical/import_palettized_placement.py`; its device steps are in [that reproduction](../coreai-palettized-weights-gpu/repro/README.md).

It covers <!-- claim:g6.requests@g6-010 -->898<!-- /claim --> request results, <!-- claim:g6.power-samples@g6-011 -->13,774<!-- /claim --> power samples in <!-- claim:g6.captures@g6-012 -->4<!-- /claim --> captures and <!-- claim:g6.blocks@g6-013 -->42<!-- /claim --> blocks.
