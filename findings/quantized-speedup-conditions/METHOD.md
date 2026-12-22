# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

These runs measure quantized speed on synthetic 1×1 convolution chains and on the first MLP of Gemma 4 E4B mobile QAT, and isolates the QDQ multiply defect with model-free graphs. They run no complete model and measure no energy.

They time awaited `function.run` calls from a native Swift host. The rounds use two or three fresh processes per arm; ranges are process medians, not confidence intervals. An A8 graph that is faster is not evidence of a physical INT8 datapath. ANE request logs show participation per call, not per-operation placement. The E4B stack repeats one real layer eight times behind a shared RMS norm, and its inputs are synthetic control rows. Relative L2 compares a device output with its own CPU reference: it is implementation error, not model quality.

All timings are recomputed from per-call records. The model checkpoint and activations are not distributed. [QDQ multiply](../coreai-qdq-multiply-scale/) is a separate finding from the same rounds.

## Rebuild the records

```sh
python scripts/verify_g1w.py
python findings/coreai-qdq-multiply-scale/repro/verify.py
```

The first recomputes every timing, paired speed and fitted line from the bundled calls and checks them against the summaries recorded when each round closed; relative L2 values are imported scalars. The second checks the QDQ probe's raw outputs, controls and the scale-substitution rule. Neither needs a device or third-party package.

The QDQ probe runs on a Mac without a model: see [its reproduction](../coreai-qdq-multiply-scale/repro/README.md). The E4B graphs need the fixed checkpoint revision and the research workspace's exporters, which are not in this repository. To rebuild the bundle from a workspace, write new directories:

```sh
python results/historical/import_g1w.py --source-root /path/to/research-workspace --output /path/to/new-g1w --probe-output /path/to/new-probe-records
python scripts/verify_g1w.py --bundle /path/to/new-g1w
```

The verifier recomputes <!-- claim:g1w.measured-calls@g1w-001 -->56,768<!-- /claim --> measured calls and compares its p50s and ratios with the summaries recorded when each round closed.
