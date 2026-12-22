# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

These runs measure a weight-free attention graph. They run no complete model and measure no energy.

They time resident operations, including host output handling and, for the streamed path, K/V and mask copies between calls. The rounds use two or three fresh processes per arm; ranges are process medians, not confidence intervals. ANE request logs show participation per call, not per-operation placement. Relative L2 compares a device output with its own FP64 reference: it is implementation error, not model quality.

The inputs are synthetic uniform, random and small-constant attention; the complete model was not re-evaluated against it. Relative L2 values are imported scalars, while the timings are recomputed from per-call records. The FP16 attention arrays are not distributed.

## Rebuild the records

```sh
python scripts/verify_g5.py
```

This recomputes every timing and paired speed from the bundled operations and checks them against the summaries recorded when each round closed; relative L2 values are imported scalars. It needs no device or third-party package.

A device run needs the FP16 attention inputs, which are not in this repository. To rebuild the bundle from a workspace, write a new directory:

```sh
python results/historical/import_g5.py --source-root /path/to/research-workspace --output /path/to/new-g5
python scripts/verify_g5.py --bundle /path/to/new-g5
```

The verifier recomputes <!-- claim:g5.timed-operations@g5-001 -->54,930<!-- /claim --> timed operations and compares every first-round block mean, the later round's absolute medians and both rounds' paired speed medians with the summaries recorded at close.
