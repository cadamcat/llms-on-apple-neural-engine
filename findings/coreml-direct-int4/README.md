# In Core ML, save 4-bit weights as direct INT4, not as a palette

Core ML can store the same 4-bit weights in several ways, and on ANE the choice decides the speed. Saved as direct INT4, they ran at <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-056 -->0.952–0.985×<!-- /claim --> Core AI's speed. Saved as a palette (a lookup table), they ran slower than Core ML's own FP16, and applying the scale to the palette in advance did not help.

This follows up on the [Core ML and Core AI comparison](../coreml-coreai-same-codes/), which found the slow palette. We stored the first gate projection (2560 → 10240) and the first MLP of [Gemma 4 E4B mobile QAT](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-ct) in four ways, from the same 4-bit codes and per-output-channel scales, and ran Core AI's palette again for comparison:

| Name | How it is saved |
|---|---|
| FP16 | the codes times the scale, as FP16 constants |
| INT8 palette | 4-bit indices into a 16-entry INT8 palette, −8…7, plus the scale; the earlier comparison's W4A16 |
| FP16 palette | the same indices into a per-channel FP16 palette with the scale already applied |
| Direct INT4 | the codes as signed INT4 plus the scale, no palette |

All four decode to exactly the same FP16 weights. Activations stay FP16, and both runtimes prefer ANE. Each call handled <!-- claim:g8.positions-64@g8-001 -->64<!-- /claim --> or <!-- claim:g8.positions-1024@g8-002 -->1024<!-- /claim --> positions of random, normalized input, not text. Every configuration ran for 120 s in each of <!-- claim:g8.rounds@g8-003 -->3<!-- /claim --> new processes.

## Direct INT4 comes close to Core AI

Positions per second, median of three runs. † marks runs from the [second session](#two-test-sessions).

| Part | Positions | Core ML FP16 | Core ML INT8 palette | Core ML FP16 palette | Core ML direct INT4 | Core AI INT8 palette |
|---|---:|---:|---:|---:|---:|---:|
| Gate | 64 | <!-- claim:g8.rate.gate.64.fp16@g8-004 -->135,086<!-- /claim --> | <!-- claim:g8.rate.gate.64.int8-lut@g8-005 -->60,192<!-- /claim --> | <!-- claim:g8.rate.gate.64.fp16-lut@g8-006 -->60,165<!-- /claim --> | <!-- claim:g8.rate.gate.64.int4@g8-007 -->208,706<!-- /claim --> | <!-- claim:g8.rate.gate.64.coreai@g8-008 -->216,296<!-- /claim --> |
| Gate | 1024 | <!-- claim:g8.rate.gate.1024.fp16@g8-009 -->253,816<!-- /claim --> | <!-- claim:g8.rate.gate.1024.int8-lut@g8-010 -->24,569<!-- /claim --> | <!-- claim:g8.rate.gate.1024.fp16-lut@g8-011 -->24,567<!-- /claim --> | <!-- claim:g8.rate.gate.1024.int4@g8-012 -->368,359<!-- /claim --> | <!-- claim:g8.rate.gate.1024.coreai@g8-013 -->379,146<!-- /claim --> |
| MLP | 64 | <!-- claim:g8.rate.mlp.64.fp16@g8-014 -->55,831<!-- /claim --> | <!-- claim:g8.rate.mlp.64.int8-lut@g8-015 -->22,055<!-- /claim --> | <!-- claim:g8.rate.mlp.64.fp16-lut@g8-016 -->22,054<!-- /claim --> | <!-- claim:g8.rate.mlp.64.int4@g8-017 -->97,713<!-- /claim --> | <!-- claim:g8.rate.mlp.64.coreai@g8-018 -->99,361<!-- /claim --> |
| MLP | 1024 | <!-- claim:g8.rate.mlp.1024.fp16@g8-019 -->35,442<!-- /claim --> † | <!-- claim:g8.rate.mlp.1024.int8-lut@g8-020 -->8,217<!-- /claim --> | <!-- claim:g8.rate.mlp.1024.fp16-lut@g8-021 -->8,217<!-- /claim --> † | <!-- claim:g8.rate.mlp.1024.int4@g8-022 -->107,942<!-- /claim --> † | <!-- claim:g8.rate.mlp.1024.coreai@g8-023 -->112,861<!-- /claim --> |

Core ML's direct INT4 ran at <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-024 -->0.952–0.985×<!-- /claim --> Core AI's speed in the three configurations measured in the same session, and at <!-- claim:g8.int4-over-coreai.mlp.1024.speed@g8-025 -->0.956–0.957×<!-- /claim --> for the 1024-position MLP, which was measured across two. Against Core ML's own FP16, it ran at <!-- claim:g8.int4-over-fp16.other.speed@g8-026 -->1.451–1.751×<!-- /claim --> the speed for the gate and the 64-position MLP, and at <!-- claim:g8.int4-over-fp16.mlp.1024.speed@g8-027 -->3.045–3.047×<!-- /claim --> for the 1024-position MLP. That last number is high partly because FP16 is slow there: one call takes <!-- claim:g8.api.mlp.1024.fp16@g8-028 -->28.9 ms<!-- /claim -->, <!-- claim:g8.api.mlp-over-gate.1024.fp16@g8-029 -->7.2×<!-- /claim --> the gate's <!-- claim:g8.api.gate.1024.fp16@g8-030 -->4.0 ms<!-- /claim -->. With direct INT4, the MLP takes <!-- claim:g8.api.mlp.1024.int4@g8-031 -->9.5 ms<!-- /claim -->, only <!-- claim:g8.api.mlp-over-gate.1024.int4@g8-032 -->3.4×<!-- /claim --> its gate. Core AI's FP16 MLP was about as slow in the earlier comparison, at <!-- claim:g8.g7.rate.mlp.1024.coreai.fp16@g8-033 -->35,549<!-- /claim --> positions/s. [Every ratio](MEASUREMENTS.md)

On every checked input, direct INT4 gives byte for byte the same output as Core AI's palette, and FP16 the same as both Core ML palettes. That shows the same results, not that the same code ran on the same unit.

## Scaling the palette in advance does not help

The FP16 palette ran at <!-- claim:g8.fp16-lut-over-int8-lut.speed@g8-034 -->0.997–1.004×<!-- /claim --> the INT8 palette's speed. On the 1024-position gate, both ran at <!-- claim:g8.palettes-over-fp16.gate.1024.speed@g8-035 -->0.097×<!-- /claim --> the speed of Core ML's FP16. There, the ANE counter reads <!-- claim:g8.ane-power.gate.1024.int8-lut@g8-036 -->2.9 W<!-- /claim --> for the INT8 palette, <!-- claim:g8.ane-power.gate.1024.fp16@g8-037 -->9.1 W<!-- /claim --> for FP16 and <!-- claim:g8.ane-power.gate.1024.int4@g8-038 -->12.1 W<!-- /claim --> for direct INT4. Core AI also stores a palette, and reads <!-- claim:g8.ane-power.gate.1024.coreai@g8-039 -->12.4 W<!-- /claim -->, so a palette is not slow in itself: Core ML's way of using one is. We do not know where the time goes.

## Energy

Faster graphs also used less energy per position. Direct INT4 used <!-- claim:g8.int4-over-fp16.gate.1024.energy@g8-040 -->0.898–0.923×<!-- /claim --> the energy of Core ML's FP16 for the 1024-position gate and <!-- claim:g8.int4-over-fp16.mlp.1024.energy@g8-041 -->0.704–0.712×<!-- /claim --> for the 1024-position MLP. Against the INT8 palette, it used <!-- claim:g8.int4-over-int8-lut.gate.1024.energy@g8-042 -->0.271–0.279×<!-- /claim --> for the gate. This is the sum of the CPU, GPU and ANE software counters over each 120 s block. Each block had to pass its own checks, and idle power is not subtracted.

## Two test sessions

The first session refused to time three Core ML configurations of the 1024-position MLP. Their outputs were correct, but the check for ANE use found no ANE request inside some calls. The check was at fault: it matched the log's wall-clock times with the program's own clock. With the Mach clock, which the log and the program share, every one of those calls contains a successful request. A second session timed only the <!-- claim:g8.blocks.follow-up@g8-043 -->9<!-- /claim --> missing blocks, using the Mach clock with the same 100 µs tolerance and the same files, inputs, program and rules. None of the <!-- claim:g8.blocks.original@g8-044 -->51<!-- /claim --> blocks from the first session was repeated. Counted this way, every checked call of all <!-- claim:g8.blocks@g8-045 -->60<!-- /claim --> timed blocks contains an ANE request.

Comparing across sessions assumes that speed did not change between them, and two things suggest it did not. The <!-- claim:g8.g7-agreement.count@g8-046 -->12<!-- /claim --> configurations that the earlier Core ML and Core AI comparison also measured ran at <!-- claim:g8.g7-agreement@g8-047 -->0.997–1.001×<!-- /claim --> their earlier speed, including <!-- claim:g8.g7-agreement.mlp.1024.fp16@g8-048 -->1.000×<!-- /claim --> for the FP16 MLP of the second session. And the two palettes of the 1024-position MLP, one from each session, gave identical outputs at the same <!-- claim:g8.rate.mlp.1024.int8-lut@g8-055 -->8,217<!-- /claim --> positions/s. Energy compares less well: the idle Mac drew <!-- claim:g8.idle.follow-up.start@g8-049 -->0.658 W<!-- /claim --> before the second session, against <!-- claim:g8.idle.original.start@g8-050 -->0.157 W<!-- /claim --> before the first.

## Reproduce

```sh
python scripts/verify_g8.py
```

This checks how each file stores its weights and that they decode to the same values, repeats the checks on the recorded outputs with each session's clock, recomputes the speed and energy of every block, and compares both with what the run recorded. Running it again on a device needs the checkpoint, and files that are not published.

## What this does not show

- **4-bit arithmetic.** A faster INT4 graph does not show that ANE computes in four bits; see [SCOPE.md](../../docs/SCOPE.md#what-it-does-not-establish).
- **Other ways to save the weights.** We tested two palettes, with one scale per output channel. Core ML [runs weights with several scales per channel on the CPU](../coreml-grouped-scale-cpu/), and palettes for a whole tensor and other options were not tested.
- **A model.** We ran one gate and one MLP on synthetic FP16 inputs, without 8-bit activations, attention, KV cache, text or a check of quality.
- **Time on ANE alone.** Speed is the positions completed divided by the time that passed. We know ANE was used from the compute plan and the request counts, not from a trace of each operation.
- **Other machines or versions.** M5 Pro, macOS 27.0 (26A428), coremltools 9.0, coreai-torch 0.4.1, coreai-core 1.0.0b2.

## Evidence

- [g8-coreml-four-bit](../../results/historical/g8-coreml-four-bit/) — every configuration with its checks, the three refused in the first session, <!-- claim:g8.blocks@g8-051 -->60<!-- /claim --> blocks, <!-- claim:g8.calls@g8-052 -->6,018,688<!-- /claim --> calls, and <!-- claim:g8.power-samples@g8-053 -->10,625<!-- /claim --> power samples in <!-- claim:g8.captures@g8-054 -->19<!-- /claim --> recordings
- [verify_g8.py](../../scripts/verify_g8.py) · [the importer](../../results/historical/import_g8.py) · [PROVENANCE.md](../../docs/PROVENANCE.md#storage-form-comparison)
