# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

This comparison stores the [two-runtime comparison](../coreml-coreai-same-codes/)'s gate projection and MLP codes and per-output-channel scales four ways in Core ML — FP16 decoded from the codes, a palette built from INT8 and the scale (that comparison's W4A16), a palette with the scale already applied in FP16, and direct signed INT4 — and repeats its Core AI palette. The saved constants of the four Core ML forms decode to the same FP16 weights, so they differ in how the weights are stored, not in their values. Activations are FP16; inputs, references and the 0.005 relative-L2 screen are also from there. Its results are component speeds and energies, not model throughput or quality.

Admission, timing and energy follow the two-runtime comparison: all <!-- claim:g8.configs@g8-061 -->20<!-- /claim --> configurations passed before timing, each ran in <!-- claim:g8.rounds@g8-062 -->3<!-- /claim --> new hosts, and all <!-- claim:g8.blocks@g8-063 -->60<!-- /claim --> blocks passed energy admission. The run has two phases. The original run's placement check rejected the first round of <!-- claim:g8.rejected@g8-064 -->3<!-- /claim --> configurations before timing and cancelled their later rounds; a follow-up timed only those blocks, with the same check mapped through Mach clocks instead of log wall time. A ratio across the phases pairs blocks from different capture periods, and the follow-up began with a higher idle power, so its energy is less comparable than its speed.

Byte-identical outputs across representations show the same arithmetic result, not the same kernel or placement, and a faster direct-INT4 graph is not evidence of a four-bit datapath.

[Measurements](MEASUREMENTS.md) · [Method](#procedure) · [Bundle](../../results/historical/g8-coreml-four-bit/)

## Procedure

The [storage-form protocol](../../results/historical/g8-coreml-four-bit/protocol.json) records the representations, phases and clock mappings. The Core ML exporter builds each form from the same codes and FP16-rounded scales; the saved package is read back without loading the model, and its audit records the constant-expression operators and, per projection, the hashes of the codes and of the decoded FP16 weights. The verifier requires each form's expected operators, codes equal to the reference inputs' codes, and one decoded-weight set shared by the four Core ML forms at both sizes. The Core AI asset is the two-runtime comparison's export.

Controls, the numeric, zero and repeat rules, warmup, timing, energy integration and block admission are those of the [two-runtime comparison](../coreml-coreai-same-codes/METHOD.md#procedure), with a single 0.005 limit. Placement counts successful direct ANE requests inside each control call window, ±100 µs. The original phase placed each log line on the host clock through its microsecond wall-clock timestamp and an epoch/monotonic pair read at host start. The follow-up read Mach continuous/absolute bridges before and after the controls and mapped each log line's continuous ticks onto the host's absolute clock; the mapped interval, bridge uncertainty included, must lie inside the window. The follow-up timed exactly the rejected first rounds and their cancelled later rounds, with the original job IDs, seeds and order.

The importer recounts every admission from the host-PID log under both mappings and refuses a count that differs from the record under the phase's own mapping; every original host uses one bridge read during the original run. The verifier applies the run's rule under each phase's mapping. Beyond the run's rules, and named as such, it requires the Mach-clock recount to find a request in every control call of every admission and block, every non-constant Core ML operation to prefer the Neural Engine, and each block to show ANE power above 1 W and GPU power below 0.05 W. Ratios pair blocks of the same round and are labelled when they cross phases. Output classes group representations whose control-output hashes are equal for every input. The comparison with the earlier run divides this run's median speed by the earlier one's for the configurations stored the same way in both.

## Rebuild the records

```sh
python scripts/verify_g8.py
python scripts/summarize.py
```

The first checks every saved representation's operators, codes and decoded-weight identity, re-applies the admission rules to the recorded controls under each phase's clock mapping and to the rejected admissions, and recomputes every block's speed and component energy against the recorded measurement. `summarize.py` regenerates the tables, including the comparison with the earlier bundle. Neither needs a device.

To rebuild from a research workspace containing both closed phases:

```sh
python results/historical/import_g8.py --workspace /path/to/research-workspace --output /path/to/new-g8
python scripts/verify_g8.py --bundle /path/to/new-g8
```

Device replay needs the E4B codes and scales, the Core ML exporter, the two-runtime comparison's Core AI export and host, and a sudo-authenticated power capture; a portable launcher is not included.

It covers <!-- claim:g8.configs@g8-065 -->20<!-- /claim --> prepared configurations, <!-- claim:g8.rejected@g8-066 -->3<!-- /claim --> rejected admissions and <!-- claim:g8.blocks@g8-067 -->60<!-- /claim --> blocks from <!-- claim:g8.power-samples@g8-068 -->10,625<!-- /claim --> power samples.

Before the import, the source run was also checked from raw files that are not in this repository: the four Core ML packages' constants were decoded with NumPy and are bitwise equal to each other and to the codes times the FP16 scale; the output tensors of every admission and block were compared with the CPU references (largest relative L2 <!-- claim:g8.max-relative-l2@g8-069 -->0.00218<!-- /claim -->) and the byte-identity classes confirmed; both clock mappings were reimplemented from the logs and reproduce every recorded count.
