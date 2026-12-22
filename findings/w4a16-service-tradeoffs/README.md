# Running a 4-bit MLP nonstop: ANE is a quarter as fast, and the fans stay idle

We ran the same 4-bit MLP as a service on ANE and on the GPU (MLX) of one M5 Pro.

- **Speed.** ANE ran at **<!-- claim:g2.ane-share@summary-share -->0.248×<!-- /claim -->** the GPU's speed, and at **<!-- claim:g2.service-share@summary-service-share -->0.270×<!-- /claim -->** when both served requests nonstop.
- **Memory.** It did not grow with each call on ANE, as it had [from Python](../iosurface-per-call-growth/).
- **Heat.** With the same number of requests, the fans stayed idle on both sides, and the GPU sensor read a few degrees warmer when the GPU did the work. The fans sped up only when the GPU ran flat out.
- **Sharing the GPU.** A matrix task on the GPU was delayed less when the MLP ran on ANE.

Three things limit these results. A dynamic screensaver started by accident during the run. Five of the six groups that shared the GPU started at different temperatures. And the power recording did not pass its checks, so we cannot compare energy. [Conditions and limits](METHOD.md#test-conditions-and-limits)

## The comparison

We ran the MLP of Gemma 4 12B's first layer with the same Q4_0 weights on both sides, and FP16 in and out. On ANE it ran through Core AI from a Swift program, on the GPU through MLX. A request covers the whole MLP: gate, up, GELU, product and down. The [method](METHOD.md#procedure) says exactly what is timed, and which reference each side was checked against.

![Speed of all three processes on each side, and their medians, at seven MLP sizes.](../../docs/figures/g2-throughput.svg)

With 1024 positions per request, ANE handles about **<!-- claim:g2.ane-rate@ane-rate -->6,760 positions/s<!-- /claim -->** and the GPU **<!-- claim:g2.gpu-rate@gpu-rate -->27,300 positions/s<!-- /claim -->** (median of three processes). The figure shows all seven sizes, including one slow GPU process at 512; the exact numbers are in [MEASUREMENTS](MEASUREMENTS.md). N counts positions inside this MLP and is not the length of a prompt. Above 256 positions, ANE's speed is flat because every request is cut into pieces of 256. The [earlier test from Python](../ane-vs-gpu-prefill/) is separate.

Pieces of 256 positions ran at **1.075–1.081×** the speed of pieces of 64, tested at 1024 positions in the same process, three times. That is a useful choice for a program; it does not show the most ANE can do.

![Three comparisons of 64- and 256-position pieces, each within one process.](../../docs/figures/g2-tile.svg)

The ratio changes when requests come nonstop. ANE completed **6.4** requests/s and the GPU **23.7**, so ANE ran at **<!-- claim:g2.service-share@service-share -->0.270×<!-- /claim -->** the GPU's speed. After each response, the program checks, hashes and logs it, which takes about 4.4 ms on both sides. That costs the faster GPU a larger part of its time. We did not subtract it.

## Temperature and fans

![Completed requests per second against GPU sensor temperature and fan 0 speed, for the six pairs at equal load and the four blocks at full load.](../../docs/figures/g2-load-fans.svg)

**At the same load**, the fans did not speed up. We sent requests at three fixed rates, up to **<!-- claim:g2.equal-rate-max@equal-rate -->4.9 requests/s<!-- /claim -->**; all **14,244** were completed, and each of the six pairs started at matching temperatures. Fan 0 idles at about **<!-- claim:g2.fan-idle@fan-idle -->1,350 RPM<!-- /claim -->**, and its average stayed within a few RPM of that on both sides. The GPU sensor read **1.33–3.29°C** higher when the GPU did the work (**<!-- claim:g2.temperature-gap@temperature -->1.3–3.3 °C<!-- /claim -->** rounded), and the CPU sensor 0.69–2.23°C, averaged over six minutes. In most blocks the temperature was still changing, so these are not final values.

![Six pairs at equal load and their mean temperature differences.](../../docs/figures/g2-matched-rate-thermal.svg)

**At full load**, they did on the GPU. ANE, at **<!-- claim:g2.ane-saturated@ane-saturated -->6.4 requests/s<!-- /claim -->**, left them idle. The GPU, at **<!-- claim:g2.gpu-saturated@gpu-saturated -->23.7 requests/s<!-- /claim -->**, ran fan 0 at **<!-- claim:g2.fan-saturated@fan-saturated -->3,100–3,500 RPM<!-- /claim -->**. Over the last five minutes, the median GPU sensor reading was 70.0–72.0°C with the GPU and 57.5–58.8°C with ANE. By then, temperatures were steady by our rule in all four blocks, and both pairs had started at matching temperatures. But the GPU did about 3.7 times the work, so this does not show an advantage for ANE at equal work. We did not test the GPU between 4.9 and 23.7 requests/s, so we do not know where its fans start to speed up.

![Four blocks at full load, with both temperature sensors and both fans.](../../docs/figures/g2-saturated-thermal.svg)

## Sharing the GPU with another task

![The slowest 5% and 1% of the other GPU task's response times in all eighteen tests, including those that started at different temperatures.](../../docs/figures/g2-coexistence-tails.svg)

We ran another GPU task by itself, beside the MLP on ANE, and beside the MLP on the GPU, and compared its p95: the time that 95% of its operations stay under. Only one group, a matrix task at half its maximum rate, had matching starting temperatures. Its p95 was **30.921 ms** by itself, **30.771 ms** beside ANE and **34.248 ms** beside the GPU. The figure marks the other five groups as unmatched. In every test, the MLP completed all 792 requests on time.

All four matrix groups show the same pattern, whichever test came first. Beside the MLP on the GPU, the p95 was **3.3–5.6 ms** higher than by itself. Beside the MLP on ANE, it was **0.144–0.151 ms** *lower*. Extra work should not make a task faster, so the task by itself is not a clean baseline. Perhaps the chip stays in a slower state when the load is light, and any second task wakes it up; adding a task that uses only the CPU would test that. The delay from the GPU is more than twenty times that shift, so its direction is fairly safe. Its size is not: the screensaver may have used the GPU too, and that would hurt more when the GPU was already doing both jobs.

The second task, which mostly reads memory, shows this problem more clearly. By itself it missed its deadline in **13.50% / 13.37%** of cases, against **5.75% / 5.83%** beside ANE and **12.36% / 12.34%** beside the GPU. That does not mean that ANE makes memory faster. The baseline has to be explained before these numbers can be used. All counts are in [MEASUREMENTS](MEASUREMENTS.md).

Our guess is that moving the MLP to ANE leaves more of the GPU for other work. To test it, we would repeat the matrix task with matching temperatures, with and without the screensaver, and with a CPU-only task. If the difference disappears, this run does not support the guess. A test at a fixed rate also cannot tell how much GPU capacity is left.

## Memory stays flat

Four new processes each completed 512 requests of 4096 positions. The two on ANE made **<!-- claim:g2.native-calls@native-calls -->33,728 calls<!-- /claim -->** each and ended **<!-- claim:g2.native-shrink@native-shrink -->60–62 MiB<!-- /claim -->** smaller than they started. If each gate call had left one output behind, as [from Python](../iosurface-per-call-growth/), those calls alone would have added about **61.8 GiB**. The program, the structure of the model and the call size all differ from the Python test, so this does not prove that the Python bindings are to blame. It does show that not every way of calling ANE grows like this.

Over the whole experiment (23,183 samples), the MLP programs used at most **2.928 GiB**, all our processes together had at most **2.419 GiB** resident, and swap did not grow. The second figure is measured in another way, which is why it is smaller. Its rises and falls while the GPU was shared come from the memory task. With 4096 positions, MLX processes ended at 1.55–2.32 GiB and ANE processes at 536 MiB. We restarted processes between parts of the experiment, so this does not show what happens over days.

![All memory samples, with separate limits for resident memory and footprint.](../../docs/figures/g2-memory.svg)

## Recompute the observations

```sh
python scripts/verify_g2.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

The [records](../../results/historical/g2-w4a16-night/) contain every request, all temperature, fan and memory samples that passed the checks, the original classifications and the sources. Recomputing needs no Apple hardware. Repeating the full check of outputs and ANE use, or the experiment itself, needs files and models that are not published, and the command-line tool does not include this test. [What you can reproduce](METHOD.md#rebuild-the-records)

Open questions are in [RESEARCH.md](../../docs/RESEARCH.md).
