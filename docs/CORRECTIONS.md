# Corrections and known defects in the evidence

Statements that were changed after publication, dated, and runs whose record is incomplete. A correction to one finding also stays on its page.

- **(2027-01-01) Blocked attention was described as the more accurate form at long contexts.** That came
  from random inputs. With queries, keys and values of a real model it is the least accurate of the three
  forms. The [export-form finding](../findings/ane-export-layout/) says so beside the old numbers.
- **(2027-01-01) The 4-bit formula applied the scale before the sum.** It missed 1,210 FP16 outputs, 13 of them
  also after the last rounding. ANE applies the scale after the sum, and with that order the
  [formula](../findings/execution-model/) gives every recorded output. The [dot product](../findings/fp16-dot-residual/DETAILS.md)
  published as unexplained follows from it.
- **(2026-12-22) The ANE rates for Qwen3-4B describe an older export.** Its MLP placed the
  tokens of a call on the batch axis, and its attention form is slower at long contexts than
  two alternatives. The [export-form finding](../findings/ane-export-layout/) measures the parts; the
  complete-model pages say which numbers it touches. The model has not been remeasured.
- **(2026-09-15) The QDQ multiply defect was attributed to Core AI.** The finding was titled
  "A Core AI QDQ multiply dequantizes with another QDQ's scale". The same graph built with
  coremltools returns the same wrong values through Core ML on the Neural Engine and correct
  values on the CPU, so the [finding](../findings/coreai-qdq-multiply-scale/) now names the Neural Engine path.
- **(2026-09-15) A single gate was called the wrong place to look for an A8 gain.** The
  quantized speed-up finding said so from a 512-channel synthetic chain and named depth in its
  title. A real E4B gate at 1024 positions gains; the [finding](../findings/quantized-speedup-conditions/)
  now names work per call.
- **(2026-09-11) The first W4A16 service write-up said the ANE ran with lower fan speeds.**
  That held only at full load, where the GPU completed about 3.7 times the work. At equal
  load, the fans stayed at idle on both engines.
- **The W4A16 service power capture failed.** The receiver hit its 1 GiB limit and the stream failed
  its clock-alignment rules, so all six equal-work energy comparisons are undetermined.
- **An animated screensaver ran during the W4A16 service run.** The Ventura dynamic screensaver loaded
  automatically and was noticed only after the run; all 775 background snapshots contain its
  process. There is no animation-off control, so its effect on either engine is unknown.
- **The prefill comparison is incomplete.** Three of nine planned timed processes finished
  before the run was stopped for memory safety. The ratios are a first observation, not a
  validated benchmark.
- **A 128-layer W8A8 control originally failed its reference at relative L2 0.233.** The
  frozen reference used ties-to-even where the device rounds ties away from zero. A new
  reference, new held-out inputs and the original thresholds were frozen first, then the
  experiment rerun. That correction became
  [the execution model](../findings/execution-model/).
- **The strict cross-model byte gate did not pass.** E2B matched exactly; Qwen8B left 13
  residuals.
- **The historical split ratio was 4.44×; the fresh one is 3.96–4.10×.** Different runs,
  one process against three. Not pooled, and the difference is not attributed to any
  software change.
- **The first smoke attempt completed 12 of 14 cases.** Two Core AI group exports were
  rejected by the audit parser, which did not yet handle a hexadecimal constant and an
  open-ended slice. The parser was fixed and the cases rerun.
- **Core AI's requested compute unit was never per-operation proof.** An external code
  review pointed this out; the fields now record that limit.
- **Earlier figures declared a font most readers do not have**, so they rendered in a
  fallback serif everywhere except the machine that made them. Figures are now plain SVG
  text with a system font stack, and regeneration is byte-reproducible.
