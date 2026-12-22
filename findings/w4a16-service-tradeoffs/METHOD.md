# Method and test conditions

[Finding](README.md) · [Full tables](MEASUREMENTS.md) · [Limits shared by every number](../../docs/SCOPE.md) · [Shared methods](../../docs/METHODS.md)

## Test conditions and limits

This is a separate imported native W4A16 experiment on one M5 Pro. It uses Gemma
4 12B's first-layer full MLP (H3840/I15360), same-source Q4_0 weights and FP16
I/O. Three saved inputs are cycled; some shapes repeat saved activations. N is
MLP positions, not LLM context or tokens. Attention, KV cache, layer-to-layer
transfer, full-model quality and application deployment are outside this run.

Each backend has its own frozen numerical reference. Same source weights do not
require cross-backend byte identity. Actual ANE participation was audited in
same-target-PID control windows; the portable bundle retains that audit's
metadata, not a new device replay or physical instruction counter.

- **Two timing denominators.** Seven-size rates use N × 30 divided by accumulated client
  call time, then a median across three hosts. Saturated service uses completions
  strictly inside the observation window divided by window duration. Hashing,
  checks and service orchestration remain in the latter; no overhead is deducted.
- **Finite residency.** Multiple fresh hosts complete separate blocks. Neither
  the original eight-hour protocol budget nor a sampled memory pass means one
  complete model remained resident all night. Initial swap was nonzero; no
  observed growth is the reported result. The two native ANE memory-phase hosts ended
  smaller than they began; that shows the historical Python per-call growth did
  not appear in those runs, not that it cannot.
- **Thermal observations.** CPU/GPU sensor means are not case or ANE junction
  temperature; RPM is not acoustic noise. Saturated blocks complete unequal
  work. Equal-rate means cover six minutes, and most blocks do not reach the
  recorded platform rule. They are not equilibrium temperature differences.
  Fan speeds did not differ at equal load; saturated fan differences come with
  unequal work, and GPU loads between the highest equal rate and GPU saturation
  were not measured.
- **Coexistence.** Only one of six starting groups matches. Results include all eighteen slots and the unmatched
  groups; the memory-access alone baselines are anomalous. In all
  four matrix groups the ANE-condition p95 is slightly below the alone baseline,
  so that baseline is not a zero-interference reference. Tails
  describe completed jobs; violations include every arrival. A fixed-rate
  throughput-retention ratio is not maximum spare GPU capacity or a GUI frame rate.
- **Environment.** Normal personal-PC system background is accepted and recorded.
  An unintended Ventura dynamic screensaver loaded during the run and was noticed after completion;
  all 775 background snapshots contained its process. That does not establish
  continuous rendering in every slot or per-process GPU overhead. No animation-off
  control exists. Effects on the two backends need not cancel.
- **Power.** Capacity truncation and strict clock-alignment failures leave all six
  equal-work energy pairs undetermined. Power sampling ended during the first
  0.75R GPU block, changing observer overhead. **Correction (2026-09-11):** earlier
  text attributed implausible system-power spikes to SMC. In the recorded
  [macmon source](https://github.com/vladkens/macmon/blob/6919d7781b6c55a6e3bedff83a210435837e1dfe/src_lib/metrics.rs#L561-L564),
  a successful SMC read produces `sys_power = max(PSTR, CPU + GPU + ANE)`.
  Component-power spikes can therefore enter this column. PSTR was not recorded
  separately, so these readings cannot identify an SMC fault or establish energy
  use. The `SMC_over_1000W` field in the imported `expected-summary.json` retains
  the original label for these mixed readings; its name is not a sensor diagnosis.

The public records support scalar recomputation; the original 87-check device
and asset audit remains imported evidence. Repeating it or the device protocol
requires additional workspace assets. See [reproduction](#rebuild-the-records).

## Procedure

This imported experiment has its own protocol; the model-free synthetic fixture
in the [shared methods](../../docs/METHODS.md#the-fixture) is not its workload. The [W4A16 service protocol record](../../results/historical/g2-w4a16-night/protocol.json)
contains the frozen phase/group definitions, source and asset identities, and
engineering limits. [The conditions above](#test-conditions-and-limits) define the
interpretation boundaries.

The workload is one full four-stage MLP from same-source Q4_0 weights. At N<256,
ANE uses tile64; at larger N it uses tile256. MLX executes the whole request.
The seven-size phase is P2 in the records. Each of its cells has three saved-input controls, zero and a repeated first input,
then ten warmups and thirty measured requests. Seven sizes and a same-host
N1024 tile diagnostic produce 45 cells in six hosts. Each cell's rate is
N × 30 / sum(client seconds); medians are taken across hosts, not pooled calls.
Quantiles linearly interpolate at (sample_count − 1) × q.

The memory phase (P0) uses four fresh C/G/G/C hosts, each with 512 measured N4096 requests plus
five controls and ten warmups. Natural checkpoints are 0/32/64/128/256/512.
The original memory-envelope amendment and previous stopped attempts remain
part of workspace provenance; their device samples are not mixed into this one, which the records call r4.

The service phase freezes arrival offsets from independent inference and
foreground pilots. The coexistence phase (P1) has matrix loads at 0.5F/0.75F and a memory-access load at
0.5F, each alone, with ANE and with GPU, in two orders: eighteen four-minute
observation slots. The equal-rate phase (P3) uses 0.25R/0.5R/0.75R, two orders, with six-minute windows.
R is the slower inference pilot rate; each foreground uses its own F. All
arrivals, terminal states, deadlines and drain completions are retained. The
four saturated C/G/G/C blocks observe sixteen minutes each, without an offered
arrival rate; request caps are checked for censoring.

Thermal starts use the final thirty seconds of setup, after loading and warmup.
The frozen group rule checks six distinct sensor samples spanning at least
25 seconds, gaps at most ten seconds, median temperature spread at most 2°C,
fan spread at most max(200 RPM, 10% of the lowest median), and matching covered
thermal states. Unmatched groups remain in the results. The portable classifier
is copied from the recorded workspace source, identified in provenance.

A final five-minute window is an approximate platform only when both temperature
OLS slopes versus actual time have magnitude ≤0.2°C/min, minute-completion
range/mean is ≤5%, there is no thermal-state upgrade, and coverage is sufficient.
This engineering rule does not establish equilibrium. Plot sensor gaps above
ten seconds and resource gaps above two seconds are broken, never interpolated.

The run retained normal personal-PC background. The screensaver report is an explicit
post-run annotation; it does not change frozen acceptance classifications.
No display-off control was run. The whole-capture power
acceptance failed.

## Rebuild the records

```sh
python scripts/verify_g2.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

These standard-library commands read the imported [W4A16 service bundle](../../results/historical/g2-w4a16-night/).
The first checks file identities and recomputes per-host timing, all-arrival
service accounting, matched-input identities, thermal classifications and sampled
resource peaks. The next two check the derived tables and SVG identities.
No command here launches a model, changes system settings or requests power privileges.

| Level | Available here | What is still needed |
|---|---|---|
| Recompute the published scalar observations | Yes: selected fields for every service event and all relevant sensor samples | Python standard library |
| Repeat the original complete device/asset audit | Imported result and identities only | Original unified logs, numerical outputs, assets and workspace audit tools |
| Rerun the device protocol | Not a public CLI suite | Model preparation, native/GPU hosts, guarded controller and a compatible Apple host |

With the closed workspace available, `results/historical/import_g2.py` accepts
explicit `--workspace` and `--output` paths; the latter must be a new directory.
It extracts scalar fields only; the sources it names are not independently inspectable.

A future device replay should freeze its own display conditions and verify
what happens after the screen has been idle. Normal system background is not a
zero-process admission requirement. Any new results belong in a new run, separate from the
screensaver-conditioned observations here and their failed power acceptance.
