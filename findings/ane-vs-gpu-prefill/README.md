# A 4-bit MLP ran 2.9–5.1× as fast on the GPU as on ANE

This was our first test of whether to move a 4-bit model from the GPU to ANE. For one MLP with the same weights, called from Python, the answer was no: the GPU was faster at every size. The test did not cover energy, other work sharing the GPU, or a complete model. The [complete Qwen3-4B runs](../qwen3-4b-graph-capacity/) came later.

## The measurement

We ran the MLP of one model's first layer in three ways: the gate and up projections, GELU, their product and the down projection. All three start from the **same Q4_0 weights** and take FP16 in and out. Speed is in positions per second:

| Positions | ANE · A8W4 | ANE · W4A16 | GPU · MLX Q4 | GPU speed / ANE speed |
|---:|---:|---:|---:|---:|
| 64 | 5,236/s | 5,242/s | **15,042/s** | 2.87× |
| 1024 | 5,429/s | 5,276/s | **27,622/s** | 5.09× |
| 4096 | 5,372/s | 5,304/s | **23,686/s** | 4.41× |

In time per call, that is 12.22, 188.63 and 762.50 ms on ANE against 4.25, 37.07 and 172.93 ms on the GPU.

Three things stand out.

**ANE stays near 5,300 positions/s at every size.** The GPU rises from 15,042 at 64 positions to 27,622 at 1024, then falls to 23,686 at 4096. Our ANE program always sends 64 positions at a time, so its flat speed does not show what ANE could do with larger calls.

**Communication between processes does not explain the gap.** Timed inside the worker process, 4096 positions take 747.02 ms and 756.76 ms on ANE against 157.30 ms on the GPU, which is still 4.75× as fast.

**8-bit activations changed little here.** At 4096 positions, A8W4 ran at **1.013×** W4A16's speed. With one process each, this does not show that they are equal, and other graphs [can gain](../quantized-speedup-conditions/).

Counting the work a dense model would need, ANE reaches about 1.94 TOP/s and the GPU 9.22. This is an estimate from the time, **not** a count of operations on the chip, and it says nothing about Apple's published TOPS figures.

## Reproduce

The repository has the recorded times, memory use and which processes finished. Recompute every ratio without a device:

```sh
python results/historical/tests/verify_prefill.py
```

Running the measurement again needs files that are not published.

## What this does not show

**What the hardware can do.** These tests called ANE from Python, 64 positions at a time. A later Swift program sent 256 positions at a time and took **582.19 ms** for 4096 positions, against **152.25 ms** for the GPU in the same test. Both times include everything the program does around the call. That test had one process on each side and is separate from the one above. [How the later versions progressed](../../results/historical/native-mlp-followup.json)

**Speed on a whole prompt.** The larger sizes repeat saved activations through one layer. There is no attention, no KV cache and no token rate.

**A finished benchmark.** We planned nine processes and ran three, one for each version, then stopped because memory kept growing. Treat the ratios as a first look.

**The fastest possible GPU.** We used one version, MLX 0.32.2 with its Q4 kernel. We chose to send all positions at once before the timed runs, because 64 at a time took 281 ms against 170 ms. Other GPU code may be faster or slower, and we did not trace which Metal kernels ran.

## What might explain the gap

Other findings suggest reasons, but none has been tested on this MLP:

1. Core ML [runs this kind of 4-bit weight on the CPU](../coreml-grouped-scale-cpu/).
2. Core AI [runs it on ANE with wrong values](../coreai-flattened-scale/).
3. Splitting the weights [takes about four times as long](../split-decomposition-cost/) in a synthetic test. That test has another shape and other scales, so the similar ratio may be a coincidence.
4. Memory [grew with every call from Python](../iosurface-per-call-growth/). Later Swift versions passed short memory checks.

To connect these to the measured time, the same real MLP would have to be tested with and without each of them.

## Evidence

- [ane-vs-gpu-prefill.json](../../results/historical/ane-vs-gpu-prefill.json) — times, ratios, memory use, checks and source paths
- [verify_prefill.py](../../results/historical/tests/verify_prefill.py)
- Correct weights and outputs: all 176,947,200 weight values, decoded on the CPU, match MLX's own decoding. The ANE outputs match earlier runs of the same files byte for byte. The largest error of the GPU's down projection against a CPU reference is 3.49e-4
- Runs on ANE: 72 successful ANE requests for each ANE version, exactly four in each checked call

## A later, longer test

A [later experiment](../w4a16-service-tradeoffs/) ran a W4A16 MLP from Swift at seven sizes, with three processes on each side, and measured temperature and the effect on other GPU work. It is a separate test. It does not complete this one, and it did not include A8W4.
