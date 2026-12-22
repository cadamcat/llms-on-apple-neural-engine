# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

One M5 Pro with 48 GiB, macOS 27.2.1 (26B131), Xcode 27.0, coreai-core 1.0.0, coreai-torch 0.4.4, coreai-opt 0.5.0 and Torch 2.9.0, on 2026-12-22. This is a newer system and toolchain than the other findings use, so its times are compared only within a session. Ordinary applications were open; the one-minute load average at the start of a session was between 2.0 and 4.2.

The MLP has Qwen3-4B's sizes, 2560 and 9728, with SiLU. The batch-axis layout is the forward pass of coreai-models `7304c47`, the revision that exported the complete-model graphs; the width-axis layout is that of `0e52931`. Weights are Gaussian with standard deviation 0.02. The four-bit weights come from one k-means run of the upstream iOS preset's settings and are shared by both layouts and widths.

The attention graphs take queries, keys, values and a mask as inputs. The channel-axis form has the same forward pass at both revisions. Every key is visible. Keys and values are inputs, not a state that stays on the device.

Every timed graph made one successful ANE request in each of its 20 control calls. That is participation, not exclusive per-operation placement. Relative L2 compares an output with an FP32 CPU reference of the same random inputs; it is implementation error, not model quality. MLP graphs had to stay below 0.01. The attention limit of 0.1 was set after a placement pass had shown errors up to 5.2%, so it only excludes broken outputs and is not a numerical admission.

## Procedure

One host process loads every graph of a session with the Neural Engine preferred. For each graph it waits 0.2 s, makes 20 control calls, keeps the first output and checks that the last is identical. The host's unified log is streamed during loading and controls and stopped before timing.

Timing alternates the forms of one part, width and size: forward, then backward, with both the groups and the forms reversed in the next round. Each block discards 0.4–1 s of calls and then times 0.8–2 s, finishing the call in progress. A block's time per call is its window divided by its calls. A round's speed is the ratio of the two forms' summed times in that round, and the finding quotes the median round.

Short blocks were chosen after checking 138 blocks of the [two-runtime](../coreml-coreai-same-codes/) and [storage-form](../coreml-direct-int4/) comparisons, most of them 120 s long: after 2 s are discarded, the next 5 s give the whole block's speed within 0.8%. That check covers steady component speed only. It does not cover energy, which needs longer windows, or behaviour after warming up.

## Rebuild the records

```sh
python results/historical/import_export_layout.py --workspace /path/to/research-workspace --output /path/to/new-recorded
python scripts/verify_export_layout.py --bundle /path/to/new-recorded
```

The importer recomputes every relative L2 from the saved outputs and recounts the ANE requests from the host's log. The arrays, logs and compiled models are not in this repository. [The reproduction](repro/README.md) creates its own.
