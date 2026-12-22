# Calling ANE from Python uses more memory with every call

Each call to one MLP gate through Core AI's Python bindings left memory 1,966,080 bytes larger, exactly the size of its output. None of the four fixes we tried helped, and a full measurement reached about 20 GiB. Two later Swift programs made 33,728 calls each and ended 60–62 MiB smaller than they began. Longer runs were not tested.

## What happens

We called one gate projection of an MLP repeatedly through Core AI's Python bindings, and the process's memory grew with every call. Between call 32 and call 128, its IOSurface memory rose by 188,743,680 bytes: **1,966,080 bytes per call**.

One output is 15360 channels × 64 positions × 2 bytes = **1,966,080 bytes**, so each call leaves behind the size of one output. We measured the growth but did not find out what keeps the memory.

Memory of the process in a full measurement:

| Version | After the measurement | After 60 s idle |
|---|---:|---:|
| ANE · A8W4 | **20.21 GiB** | 19.84 GiB |
| ANE · W4A16 | **20.23 GiB** | 19.85 GiB |
| GPU · MLX | 2.24 GiB | 1.41 GiB |

Each ANE version made 161 calls from outside, 13,376 calls to its four models in total, and loaded each model once. On the GPU, MLX used at most 1.33 GiB and freed all of it at the end.

## Four fixes that did not help

We ran each in its own process, with the same 128 calls:

| What we tried | Growth per call |
|---|---:|
| Normal read-back into NumPy | 1,966,080 bytes |
| A native autorelease pool around each call | 1,966,080 bytes |
| Reusing the input NDArray | 1,966,080 bytes |
| Reading the buffer directly, without DLPack | 1,966,080 bytes |

Memory grows even if you never read the output into NumPy. After we closed the context and removed every Python reference, the last version still held about 242 MiB of IOSurface memory, in a process of about 294 MiB.

## Reproduce

```sh
python results/historical/tests/verify_prefill.py
```

This recomputes the growth per call for every version and checks that it equals the size of one output. Running the test again needs files that are not published.

## Someone else saw this too

The [Pocket TTS port to Core AI](https://github.com/john-rocky/coreai-model-zoo/blob/main/models/pocket-tts/README.md#the-port-in-five-core-ai-bugs) reports the same kind of leak in the Python bindings and works around it by restarting a subprocess after a number of calls. Its author says that calling from Swift does not show it, and filed FB24322437.

**It is another person's report about another model**, and we have not shown that the cause is the same.

## From Swift

We later replaced Python with a Swift program that keeps running, and its growth stayed small. In a first short test, W4A16 passed its memory limits with 64 and with 256 positions at a time. With 256, memory grew by **16,384 bytes** in Swift and **114,688 bytes** in the Python program controlling it, between requests 16 and 32 of 4K positions. A8W4 with 256 positions failed its own limit. [Records](../../results/historical/native-mlp-followup.json)

A [longer experiment](../w4a16-service-tradeoffs/) then served 512 requests of 4096 positions from each of four new processes. The two on ANE made 33,728 calls each:

| Process | Calls | Memory at start | After 512 requests |
|---|---:|---:|---:|
| ANE 1 | 33,728 | 597.8 MiB | 536.0 MiB |
| MLX 1 | — | 2,401.4 MiB | 1,591.6 MiB |
| MLX 2 | — | 2,401.2 MiB | 2,371.3 MiB |
| ANE 2 | 33,728 | 596.3 MiB | 536.2 MiB |

Both ANE processes ended 60–62 MiB smaller than they began. Had each gate call left one output behind, as from Python, those calls alone would have added about 61.8 GiB. The program, the structure of the model and the call size all differ from the Python test, so this does not prove that the bindings are to blame. It does show that not every way of calling ANE grows like this.

## What this does not show

The numbers are what macOS assigns to the process, not exclusive physical memory, and not the size of the weights. The system as a whole still reported at least 78% free memory, and swap changed by at most 2.38 MiB. That does not fit with 20 GiB in one process, and we have not explained it.

We have not found the cause of the growth from Python, and the Swift results do not prove that Swift never leaks. Apple's [autorelease pool guidance](https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/MemoryMgmt/Articles/mmAutoreleasePools.html) recommends such pools for long loops; here one did not help.

## Why it matters

ANE makes most sense for a model that stays loaded and answers many requests at low power. Memory that grows with every call rules that out, so we skipped the long energy test and the test beside other GPU work that we had planned from Python. The Swift experiment later measured temperature and the effect on other GPU work. Its power recording did not pass the checks, so the energy question is still open.

## Evidence

- [ane-vs-gpu-prefill.json](../../results/historical/ane-vs-gpu-prefill.json) — growth for each version, memory, outside sources and limits
- [verify_prefill.py](../../results/historical/tests/verify_prefill.py)
- [The speeds measured before we stopped](../ane-vs-gpu-prefill/)
