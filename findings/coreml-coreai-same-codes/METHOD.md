# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

This comparison builds the first Gemma 4 E4B mobile QAT gate projection and MLP from the checkpoint's four-bit codes and per-output-channel scales, with coremltools and with coreai-torch, as FP16 decoded from the codes, W4A16 (four-bit indices into an INT8 palette), W8A8 on the same codes, and A8W4 with the checkpoint's static activation scales. Both runtimes prefer the Neural Engine. Inputs are seeded RMS-normalized activations at 64 and 1024 positions, not text, and the MLP has no attention, residual or normalization. Its results are component speeds and energies, not model throughput or quality.

Every timed configuration had passed a relative-L2 screen against an independent CPU reference (0.005 for FP16 and W4A16 and 0.05 for the A8 graphs; 0.01 for the two-layer and 0.05 for the 128-layer synthetic chain) and made a successful ANE request in each control call before it was timed; Core ML's compute plan also had to prefer the Neural Engine for each projection convolution. Every other non-constant Core ML operation preferred it too, which the verifier checks separately. These screens are implementation checks. The <!-- claim:g7.mlp.a8.configs@g7-074 -->8<!-- /claim --> MLP A8 configurations failed and were not timed. Each timed real-weight configuration ran in <!-- claim:g7.rounds@g7-075 -->3<!-- /claim --> new hosts, runtimes and representations alternating in a fixed order reversed in the middle round, for 120 s after a warmup and a quiet period; ranges are those three rounds, not confidence intervals. Speed is completed positions over each block's wall clock with synchronous Core ML prediction or awaited Core AI `run`, which includes framework and scheduling time.

Energy is the CPU + GPU + ANE software counters integrated over each block, admitted with the matched-graph run's response, coverage and interior rules and not idle-subtracted; all <!-- claim:g7.blocks@g7-076 -->78<!-- /claim --> blocks passed. A block that passes placement shows ANE participation, not exclusive ANE execution of every operation, and a faster A8 graph is not evidence of a physical INT8 datapath.

The Core ML QDQ probe is a separate numerical run: the model-free multiply graph at 1,024 × 1,024 through a native Core ML host, on the Neural Engine and on the CPU, without timing.

[Measurements](MEASUREMENTS.md) · [Method](#procedure) · [Bundle](../../results/historical/g7-coreml-coreai/)

## Procedure

The [two-runtime protocol](../../results/historical/g7-coreml-coreai/protocol.json) records the representations, limits, seeds and order. Both exporters read the same codes and FP16-rounded scales and neither recalibrates or re-clusters them; each saved asset is read back to check its codes, palette dtype, scale axis and QDQ boundaries. The CPU reference decodes the codes to FP16, multiplies in FP32 and rounds each QDQ to nearest with ties away from zero; GELU uses the tanh approximation in FP32. The limits apply to all rows and to ordinary rows (from row 6) of the original, sign-flipped and seeded inputs; the zero input must return zero and repeated inputs the same bytes.

Every block starts a new host, which loads the asset, runs the six control inputs while the host-PID unified log is streamed, and stops the log. The controls must pass before timing: the numeric screen, one successful direct ANE request inside each of the six control call windows, no ANE compile or fallback failure lines, and for Core ML the expected number of projection convolutions, each preferring the Neural Engine in the compute plan. The host then warms up for at least ten calls and 5 s, waits 25 s, and calls on the seeded input for at least 120 s (60 s for the synthetic chain), finishing the call in progress; it keeps only the start and end clock of each call and the final output, which must equal the control output for that input. Blocks run in groups by round, workload and positions, one power capture per group.

Speed is positions × calls over the block window. Energy integrates the component counters over the window at 0, 1, 2 and 5 s lags as in the [matched-graph run](../qwen3-4b-graph-capacity/METHOD.md#matched-graphs-procedure), with the 2 s estimate as the result; a block is admitted if its capture passed, the stream extends 15 s beyond it, every lag covers the window and the ANE counter rises within 5 s. The verifier re-applies the numeric, repeat, zero and placement rules to every recorded control, recomputes every block from its window, call count and power frames, and compares with the recorded measurement. Three of its checks go beyond the run's rules and are named as such: the zero output must hash to all-zero bytes, where the run counted nonzero values; every non-constant Core ML operation must prefer the Neural Engine; and each block must show ANE power above 1 W and GPU power below 0.05 W. All hold for every record. Ratios pair blocks of the same round. Idle power is the component energy over each 300 s window at the 2 s lag.

The Core ML QDQ probe builds the graph with the coremltools MIL builder, runs each arm in a new host with `cpuAndNeuralEngine` and with `cpuOnly`, and records the compute plan, the ANE requests in each control call and the six outputs. The verifier checks the saved graph's QDQ connections, paired scales, zero points and product-clamp bounds, that every output tensor holds one value, the zero and repeat controls, the placement, the substitution values on the unclamped Neural Engine arms and the reference values on every other run.

## Rebuild the records

```sh
python scripts/verify_g7.py
python findings/coreai-qdq-multiply-scale/repro/coreml/verify.py
python scripts/summarize.py
```

The first re-applies every admission rule to the recorded controls and recomputes every block's speed and component energy against the recorded measurement; the second checks the Core ML QDQ probe's outputs, graphs and placement. Neither needs a device.

To rebuild from a research workspace containing the closed run and the probe runs:

```sh
python results/historical/import_g7.py --workspace /path/to/research-workspace --output /path/to/new-g7
python scripts/verify_g7.py --bundle /path/to/new-g7
python results/historical/import_qdq_coreml.py --workspace /path/to/research-workspace --output /path/to/new-coreml-recorded
```

Device replay needs the E4B codes and scales, both exporters, the host and a sudo-authenticated power capture; a portable launcher is not included. The Core ML probe needs no model: see [its reproduction](../coreai-qdq-multiply-scale/repro/README.md#core-ml).

It covers all <!-- claim:g7.configs@g7-077 -->42<!-- /claim --> prepared configurations and <!-- claim:g7.blocks@g7-078 -->78<!-- /claim --> blocks from <!-- claim:g7.power-samples@g7-079 -->12,353<!-- /claim --> power samples.
