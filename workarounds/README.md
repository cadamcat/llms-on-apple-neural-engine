# What works on ANE

Most of the [findings](../findings/) describe problems. This page has five things you can do about them, with what each costs and where it stops working. The first three are part of the test suite, so you can check them on your own Mac.

| You want to… | Do this | What it costs |
|---|---|---|
| Run 4-bit weights with several scales per output channel | [Split them, so that each part has one scale](#1-split-grouped-weights-into-per-output-channel-scales) | About **4 times as long** in a synthetic test |
| Get the right answer from a quantized multiply | [Clamp the product, or write the quantize step yourself](#2-fix-a-qdq-multiply) | No measurable time for the clamp. A real QAT MLP is still off |
| Make a model faster by quantizing it | [Use 8-bit with one scale per tensor or output channel](#3-stay-with-per-tensor-or-per-output-channel-8-bit) | You have to requantize a 4-bit checkpoint, and each call needs enough work |
| Get back disk space after loading ANE models | [End `ANECompilerService` when it holds deleted files](#4-reclaim-disk-space-held-by-the-ane-compiler-service) | A compile running at that moment may fail once |
| Make attention over long prompts accurate | [Scale the values by 64](#5-scale-the-values-before-attention) | Almost no time; the values must stay below about 1,000 |

---

## 1. Split grouped weights into per-output-channel scales

**The problem.** Core ML's compiler accepts one scale per output channel or per tensor on ANE, [and says so](../findings/coreml-grouped-scale-cpu/). Many 4-bit checkpoints have several per channel, one for each group of inputs. Core ML ran our test graph with such weights on the CPU. We have not tried every format or way to write the graph.

**What to do.** Cut the weights into those groups, give each group its own convolution with one scale per output channel, and add the results:

```
W x  =  (s₀ q₀) x₀  +  (s₁ q₁) x₁  +  …
```

With exact arithmetic, nothing changes. A convolution with 512 inputs becomes sixteen with 32 inputs, plus fifteen FP16 additions, in every layer.

**What you get.** In a small test on Core AI, the split version is exactly right and runs on ANE. The same weights without splitting give [wrong values](../findings/coreai-flattened-scale/).

**What it costs.** In a separate synthetic test with 512 inputs, splitting took [about four times as long](../findings/split-decomposition-cost/): the unsplit version ran at **3.96–4.10×** its speed, over three pairs of runs. Many things change at once, so we cannot say which part is slow.

**Where it stops working.** This worked on Core AI, at the size we tested. On **Core ML**, a small split graph with 64 outputs was correct but still ran on the CPU, while an earlier one from Gemma with 15,360 outputs *did* run on ANE. They differ in more than size, so we do not know why. **Splitting does not guarantee ANE. Check your own shape.**

**Check it:**

```sh
.venv/bin/ane-scope run --suite compatibility --output runs/my-groups
.venv/bin/ane-scope verify runs/my-groups
```

Compare `coreai-group-split32` with `coreai-group-native64`. The `placement.json` in each run directory lists the supported and preferred devices and the ANE requests of the process. The graphs are built in [`_coreai.py`](../src/ane_scope/_coreai.py) for Core AI and [`_coreml.py`](../src/ane_scope/_coreml.py) for Core ML.

---

## 2. Fix a QDQ multiply

**The problem.** When the two inputs of a multiply are quantized with different scales, ANE can return the wrong product. In a test where the answer is 16 and nothing needs rounding, the relative L2 error is **0.75** and the largest error **12**. Building the two inputs in the other order changes the relative error to 3.0. ANE [uses the scale of the wrong step](../findings/coreai-qdq-multiply-scale/), and does so through Core AI and Core ML alike. Clamping was tested in both; writing the quantize step yourself only in Core AI.

**The cheap fix: clamp the product.** If the product goes into another quantize step, first limit it to the range that step can represent:

```python
p = (a * qdq(b, s_in)).clamp(min=-128 * s_out, max=127 * s_out)
return qdq(p, s_out)
```

Quantizing cuts off at those bounds anyway, so the clamp never changes the correct result. It fixed all four versions of our small test graph, in Core AI and in Core ML, and each call still made one ANE request. With eight MLPs, it cost no measurable time (<!-- claim:g1w.e4b.clip-product.speed@g1w-001 -->0.976×<!-- /claim --> W4A16's speed, against <!-- claim:g1w.e4b.native.speed@g1w-002 -->0.977×<!-- /claim --> without it). On a real Gemma 4 E4B QAT MLP it removed most of the error, but left <!-- claim:g1w.e4b.1.clip-product.l2@g1w-003 -->6.31%<!-- /claim --> for one layer and <!-- claim:g1w.e4b.8.clip-product.l2@g1w-004 -->21.6%<!-- /claim --> for eight copies of it. There it is not a complete fix.

**The other fix: write the quantize step yourself.** Divide by the scale, round, clamp and cast to an integer, and keep the dequantize step as it was:

```python
q = torch.round(x / scale).clamp(-128, 127).to(torch.int8)
return torch.ops.coreai.dequantize.default(q, scale, zero, None, 0, torch.int8)
```

**What you get.** An exact result, on ANE in all four test calls, with the same inputs, scales and software version that otherwise gave the wrong one.

**What we do not know.** We tested this on **one small graph**, with inputs 2 and 8 and scales 0.5 and 2. We did **not** test other values or scales, inputs that get cut off, larger graphs or speed. Try it on your own case, but do not count on it.

**Do the division in FP16 if compressed weights follow.** If you divide in FP32, cast back to FP16 and go straight into a 4- or 8-bit convolution, the ANE compile fails and the whole graph runs on the GPU. The output is still right, so you will not notice. Look for `Falling back to full compile on GPU` in the log of your process. [Which graphs do this](../findings/coreai-qdq-multiply-scale/#the-other-workaround-can-send-the-graph-to-the-gpu)

**Check it:** run the same `compatibility` suite and compare `coreai-qdq-explicit_q` with `coreai-qdq-unequal` and `coreai-qdq-reverse_order`. The four graphs are in [`_coreai.py`](../src/ane_scope/_coreai.py) under `Multiply`.

---

## 3. Stay with per-tensor or per-output-channel 8-bit

**What works.** 8-bit weights and activations with one scale per tensor or per output channel do run faster on ANE, if there is enough work. On a 128-layer synthetic chain, Core AI ran W8A8 at **1.86–1.87×** the speed of FP16. Core ML got faster too, and prefers ANE for every convolution we checked. Both made ANE requests in every test call.

**What it costs.** Your 4-bit checkpoint is not in this format, so you have to requantize it. That may change the quality of the model, which we have not tested.

**Where it stops working.** The gain [depends on the layer and on how much each call does](../findings/quantized-speedup-conditions/). Adding 8-bit activations to 4-bit weights (A8W4 against W4A16) gave <!-- claim:g1w.depth.both-1.speed@g1w-005 -->0.86×<!-- /claim --> the speed with one synthetic layer and <!-- claim:g1w.depth.both-128.speed@g1w-006 -->1.33×<!-- /claim --> with 128. On a real E4B projection it gave <!-- claim:g7.coreai.gate.1024.a8w4-over-w4a16.speed@g7-001 -->1.359–1.360×<!-- /claim --> at 1024 positions and nothing at 64. Eight copies of E4B's first MLP gained nothing either (<!-- claim:g1w.e4b.native.speed@g1w-008 -->0.977×<!-- /claim -->). So time the call size you will use. If your test weights contain many exact zeros, FP16 itself can run at <!-- claim:g1w.density.old.speed@g1w-007 -->1.88×<!-- /claim --> its usual speed, which hides part of the gain.

**Check it:**

```sh
.venv/bin/ane-scope run --suite throughput --output runs/my-throughput
python scripts/summarize.py
```

The numbers are in [MEASUREMENTS.md](../docs/MEASUREMENTS.md). [SCOPE.md](../docs/SCOPE.md) explains what "source-equivalent ops/s" means.

---

## 4. Reclaim disk space held by the ANE compiler service

**The problem.** Each time a new process loaded Qwen3-4B on ANE, Apple's `ANECompilerService` kept a file of several gigabytes open, even after that process had ended and the file was deleted. The space comes back only when the service exits, and `du` does not show it. We saw this on an M5 Pro with macOS 27.0 and the FP16 model. [Details](../findings/ane-compiler-service-disk/)

**Check it.** List the deleted files that the service holds:

```sh
sudo lsof -nP -a +L1 -c ANECompiler
```

**Free it by hand.** When no ANE model is loading or running, end the service. On our Mac it ignored SIGTERM, so use SIGKILL. macOS starts it again when the next model needs compiling.

```sh
sudo kill -9 <PID from the listing>
```

**Or install a task that does it.** [`ane-compiler-reclaim/`](ane-compiler-reclaim/) contains a LaunchDaemon that runs as root every five minutes. It ends the service only if no `powermetrics` is running, no live process owns an `mpsgraph-*` directory or a file the service holds, and the deleted files add up to at least 2 GiB. It tries SIGTERM first, then SIGKILL after 10 seconds, and logs what it did and the free space before and after to `/Library/Logs/ane-compiler-reclaim.log`.

```sh
sudo sh workarounds/ane-compiler-reclaim/install.sh
sudo ANE_RECLAIM_DRY_RUN=1 sh /usr/local/libexec/ane-compiler-reclaim.sh   # current decision
```

Because root runs the script, the installer copies it to `/usr/local/libexec/`, which only root can change. To remove it, run `sudo launchctl bootout system/local.ane-compiler-reclaim`, then delete `/Library/LaunchDaemons/local.ane-compiler-reclaim.plist` and the script.

**Where it stops working.** A compile that starts while the task is ending the service may be interrupted. The task does nothing while `powermetrics` runs, so a long power measurement still needs disk space for every ANE load. We have tested only macOS 27.0 with Qwen3-4B. Dry-run tests cover the rules (`tests/test_ane_compiler_reclaim.py`), and the task has ended the service once for real, freeing the space it logged.

---

## 5. Scale the values before attention

**The problem.** In FP16, ANE [rounds every product to a multiple of 2⁻¹⁶ and drops the smallest](../findings/ane-product-rounding/). Over a long prompt most attention probabilities are small, so much of `probabilities × values` is lost. With real inputs, attention came out <!-- claim:rounding.error.base@rounding-001 -->4–17%<!-- /claim --> off.

**What to do.** Multiply the values by 64 when you write them to the KV cache, and divide the attention output by 64:

```python
value = value * 64.0                        # once, when the cache is written
out = attention(query, key, value, mask) / 64.0
```

**What you get.** An error of about <!-- claim:rounding.error.v64@rounding-002 -->1.0%<!-- /claim --> at most, in three forms of attention. We checked this on an M5 Pro and, except for blocks of 16,384 keys, on an M1 Pro.

**What it costs.** Almost nothing: <!-- claim:rounding.speed.m5.v64@rounding-003 -->98–103%<!-- /claim --> of the old speed on the M5 Pro and <!-- claim:rounding.speed.m1.v64@rounding-004 -->98–108%<!-- /claim --> on the M1 Pro.

**Where it stops working.** This avoids the problem; it does not remove it. ANE still rounds the scaled products, so some error stays: with blocks of 16,384 keys, the blocked form still came out <!-- claim:rounding.later.16384.16384.v64@rounding-005 -->1.0%<!-- /claim --> off. The values must stay below about 1,000, or they overflow; the largest we saw was 124. We timed attention alone, not a complete model with its cache. Scaling the probabilities instead is slower in one form and did not compile for ANE in another.

**Check it:** [the scripts](../findings/ane-product-rounding/repro/README.md) show the rounding on your own Mac.

---

## Checking your own model

The command-line tool runs fixed tests without a model; you cannot give it your checkpoint. But you can use the same method on any operation you suspect:

1. **Read the saved file, not the code that built it.** Load the package again and decode the weights, scales and zero points yourself. If you do not recognise a format, treat that as a failure. ([example](../src/ane_scope/_coreml.py))
2. **Look at the compute plan, and keep `supported` apart from `preferred`.** They can differ, and neither shows that ANE did the work.
3. **Record the system log of your process around each call.** Asking for ANE proves nothing; a successful ANE request during the call does. The compiler's refusals appear there too, which is how we found Core ML's rule about scales.
4. **Write down the correct answer before you look at the output**, including where it rounds and how. A different reference may explain a difference, but does not make the output right or the model good.
5. **If something is wrong, write down what you think is happening instead, and test that too.** If the wrong output matches your guess exactly and the correct one does not, you have learned much more than from a large error.

## What has no workaround here

- **Running for days.** From Python, memory grew by [1,966,080 bytes per call](../findings/iosurface-per-call-growth/). Swift programs did not grow over tens of thousands of calls, but we have not run one for days.
- **The gap to the GPU.** From Swift, with 256 positions at a time, the 4-bit MLP still took 582.19 ms for 4K positions, against 152.25 ms on the GPU in the same test. We do not know how much of that comes from splitting the weights. A [longer experiment](../findings/w4a16-service-tradeoffs/) covers temperature and sharing the GPU; its energy result is missing.
