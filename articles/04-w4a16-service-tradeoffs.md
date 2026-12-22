# Is it worth running a 4-bit MLP on ANE? Speed, heat and sharing the GPU

English | [中文](zh/04-W4A16留在ANE上值得吗.md)

This article is about one 4-bit MLP. For a complete model, see [article 05: Qwen3-4B in FP16](05-qwen3-4b-prefill-decode-energy.md).

2026-09-11 · [Series index](README.md)

## In short

ANE does not have to be the fastest to be useful. A slower ANE may be enough if it keeps the Mac cooler, or leaves the GPU free for other work. We ran the MLP of one model's first layer, with the same 4-bit (Q4_0) weights, on ANE and on the GPU of an M5 Pro. ANE had about a quarter of the GPU's speed. At the same load, the fans stayed idle on both sides, and the GPU sensor read a few degrees warmer when the GPU did the work. The fans sped up only when the GPU ran flat out. Memory did not grow with each call on ANE, and a matrix task on the GPU was delayed less when the MLP ran on ANE. We cannot say which used less energy, because the power recording failed its checks. A screensaver started during the run, and some tests started at different temperatures, so not every difference can be explained. None of this shows what a full LLM would gain.

## 1. Speed, heat and other work are separate questions

The first three articles ask whether quantized graphs run faster on ANE, and whether they run correctly. This one asks what happens when such a model runs for a long time. How much work does it get through? How warm does the Mac get? And what happens to other work on the GPU?

The answers can point in different directions. Lower power does not mean less energy if the work takes longer. A lower temperature may only mean that less work was done. So we compared both sides twice: each working as fast as it can, and both getting the same requests. For the effect on other GPU work, we also ran that work alone, and checked that the MLP met its deadlines.

## 2. What we ran

The MLP comes from the first layer of Gemma 4 12B, with 3840 inputs and an inner size of 15360: gate, up, GELU, product and down. Both sides use the same Q4_0 weights and take FP16 in and out. ANE runs it through Core AI from a Swift program, the GPU through MLX. N is the number of positions in one request. ANE works through a request 64 positions at a time below N256 and 256 at a time from there on; the GPU takes it all at once. The inputs are three saved activations, repeated for the larger sizes.

The sizes are 64, 128, 256, 512, 1024, 2048 and 4096 positions. Each side ran every size in three new processes, with five checked calls, ten warmup calls and thirty timed ones. With an extra comparison of 64 and 256 positions at a time, that makes 45 tests. The two sides do not have to give identical bits. Each had to match its own reference, fixed in advance, before we compared speed. [Method](../findings/w4a16-service-tradeoffs/METHOD.md#procedure) · [Conditions](../findings/w4a16-service-tradeoffs/METHOD.md#test-conditions-and-limits) · [Sources](../docs/PROVENANCE.md#w4a16-service-run)

## 3. ANE has a quarter of the GPU's speed

![MLP speed at seven sizes: thin lines are the three processes, thick lines their medians.](../docs/figures/g2-throughput.svg)

Figure 1. The three processes are the repeats; the thirty calls inside one are not independent. One GPU process was slow at N512. The horizontal axis is logarithmic and counts positions in the MLP.

At N1024, ANE handles about **6,760 positions/s** and the GPU **27,300 positions/s**, so ANE runs at **0.248×** the GPU's speed. From N256 up, ANE stays at 6,751–6,764 positions/s, because it always works through 256 at a time. A larger graph might be faster; we did not test one.

Working through 256 positions at a time ran at **1.075–1.081×** the speed of 64 at a time, compared within the same process at N1024. Our earlier tests from Python and Swift used other programs, so do not read differences from them as the effect of one change.

When requests come nonstop, the clock also covers checking, hashing and logging each response. ANE then completed **6.400 / 6.386 requests/s** in its two blocks (6.4 on average), and the GPU **23.709 / 23.680 requests/s** (23.7). That puts ANE at **0.270×** the GPU's speed, more than the 0.248× above, because the same checking takes a larger part of the faster GPU's time. This does not mean that the device slowed down. We use the real completion times and subtract nothing.

## 4. Cooler at full load, and at the same load

![CPU and GPU temperature and the speed of both fans over the four blocks at full load.](../docs/figures/g2-saturated-thermal.svg)

Figure 2. Four blocks of sixteen minutes each, in the order they ran. Both pairs started at matching temperatures, and all four were steady by our rule in the last five minutes. The GPU did more work, so this does not show that ANE needs less energy for the same work.

**At full load**, the median GPU sensor reading over the last five minutes was **57.5–58.8°C** with ANE and **70.0–72.0°C** with the GPU. The fans also ran at very different speeds. A sensor inside the chip is not the temperature of the case, and fan speed is not noise; we measured neither.

**At the same load**, both sides got the same requests, at 0.25, 0.5 and 0.75 of the rate that the slower side had managed in a trial run, twice each. All **14,244** requests were completed on time, and all six pairs started at matching temperatures.

![Difference in mean CPU and GPU sensor temperature at the same load: GPU doing the work minus ANE doing it.](../docs/figures/g2-matched-rate-thermal.svg)

Figure 3. Over six minutes, the GPU sensor read **1.33–3.29°C** higher when the GPU did the work. That is less than at full load, because the amount of work differs, so do not quote one number for both. In most blocks the temperature was still changing. The power recording stopped during the first GPU block at 0.75, which slightly changed the load on the Mac.

The temperatures differ at the same load, but the fans do not. Up to **4.9 requests/s**, both sides leave them near idle, about **1,350 RPM** for fan 0 and within a few RPM of each other, while the GPU sensor reads **1.3–3.3 °C** higher with the GPU. The fans differ only at full load. ANE still leaves them idle at **6.4 requests/s**, while the GPU, at **23.7 requests/s**, runs fan 0 at **3,100–3,500 RPM**. But the GPU then does far more work, so this does not show that ANE is quieter for equal work. We did not test the GPU between 4.9 and 23.7 requests/s, so we do not know where its fans start to speed up.

![At the same load, the fans stay idle on both sides; only the GPU at full load makes them speed up.](../docs/figures/g2-load-fans.svg)

Figure 4. GPU sensor temperature on the left, speed of fan 0 on the right. Points at the same load are six-minute means; those at full load are medians of the last five minutes. The shaded range was not measured, and the dashed line is the median fan speed at the start. Fan 1 behaves the same; its values are in the figure note.

## 5. What happens to other work on the GPU

We used two GPU tasks: a matrix calculation, and one that mostly reads memory. First we measured how much each could do alone. Then we gave it a fixed share of that and ran it alone, beside the MLP on ANE, and beside the MLP on the GPU. The MLP got the same requests both times, so any difference does not come from it doing less.

![p95 and p99 of the GPU task in all eighteen tests; those that started at a different temperature are marked.](../docs/figures/g2-coexistence-tails.svg)

Figure 5. 95% of the task's operations finish within the p95 (solid) and 99% within the p99 (dashed). Each panel has its own scale. Missed deadlines are counted over everything that was requested. [All counts](../findings/w4a16-service-tradeoffs/MEASUREMENTS.md)

Only one group, the second matrix test at half load, started at matching temperatures. Its p95 was **30.921 ms** alone, **30.771 ms** beside ANE and **34.248 ms** beside the GPU. So ANE hardly affected it, and the GPU slowed it down. The other matrix groups point the same way, but started at different temperatures and fan speeds. In all twelve tests with the MLP, it completed its 792 requests on time.

All four matrix groups agree, whichever test ran first. Beside the GPU, the p95 was **3.3–5.6 ms** higher than alone. Beside ANE, it was **0.144–0.151 ms** *lower*, almost the same amount every time. More work should not make a task faster, so running alone is not a clean baseline. Perhaps the chip stays in a slower state when it has little to do, and any second task wakes it up. A second task that uses only the CPU would test that. The delay from the GPU is more than twenty times as large, so its direction is fairly safe. Its size may depend on the screensaver, which may have used the GPU too.

The task that reads memory missed its deadline in **13.50% / 13.37%** of cases alone, **5.75% / 5.83%** beside ANE and **12.36% / 12.34%** beside the GPU. Its slowest operations were also slower beside the GPU. That does not mean that ANE makes memory faster; the baseline has to be explained first. The task got through nearly all its work each time, but that does not tell us how much of the GPU was left.

## 6. Background work and the screensaver

A Mac in daily use always has other things running, so we did not try to stop them.

A dynamic Ventura screensaver started by itself during the run, and its process appears in all 775 background checks. That does not mean that it was drawing all the time. It could compete with the GPU directly, or affect ANE through shared memory and heat, and perhaps not equally. We had no test without it, so we do not know its effect and did not subtract it. Repeating N1024 with a still and a moving screen, in alternating order, would show whether it matters.

## 7. Memory, energy and what is still open

Four new processes each completed 512 requests at N4096. The two on ANE made **33,728** calls each and ended **60–62 MiB** smaller than they started. If each gate call had left one output behind, as it [did from Python](../findings/iosurface-per-call-growth/), those calls alone would have added about **61.8 GiB**. The programs differ in more than the language, so this does not prove that Python is to blame. It does show that not every way of calling ANE grows like this.

Over 23,183 samples, the MLP programs used at most **2.928 GiB**, all our processes together had at most **2.419 GiB** resident, and swap did not grow. The two figures are measured in different ways. The rises and falls while the GPU was shared come from the memory task, not from the MLP. At N4096, MLX processes ended at 1.55–2.32 GiB and ANE processes at 536 MiB. This does not show what happens with a full model or over days, and the growth from Python has not been fixed.

We have no energy result. The power recording hit its 1 GiB limit, its end is cut off, and its clock failed our checks, so we leave all six comparisons at equal work open. **Correction (2026-09-11):** we first blamed implausible system-power readings on SMC. That column mixes SMC readings with estimates for the components, so it cannot show a fault in SMC, and it cannot replace the failed recording. [What was measured](../findings/w4a16-service-tradeoffs/METHOD.md#test-conditions-and-limits)

So a 4-bit MLP on ANE is slower, and it may leave the GPU freer for other work. That is worth studying further. It is one MLP on one Mac, and does not tell you about complete models, an iPhone or other Apple chips. We did not test 8-bit activations here.

## 8. Check it yourself

```sh
python scripts/verify_g2.py
python scripts/summarize.py
python scripts/render_figures.py --check
```

The [published records](../results/historical/g2-w4a16-night/) contain every request, the temperature, fan and memory samples, and the sources. These commands recompute the tables and curves in this article. They do not repeat the original checks of outputs and ANE use. That, and running the experiment again, needs files that are not published. [What you can reproduce](../findings/w4a16-service-tradeoffs/METHOD.md#rebuild-the-records)
