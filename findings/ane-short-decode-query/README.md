# Decoding one or two tokens per call crashes on ANE

A Qwen3-4B graph that decodes one or two tokens per call fails on its first ANE request at that width, and the process aborts. Four and eight tokens per call work and give the same output. If you add your own decode width to a coreai-models export, use at least four; three was not tested.

## What happens

coreai-models exports Qwen3-4B for ANE with one function per fixed number of tokens. We exported functions for 1, 8 and 64 tokens in one bundle. The 64- and 8-token calls ran on ANE, but the first 1-token call failed:

```text
ANE_ProgramSendRequest:1029 status=e00002c2
ANEProgramProcessRequestDirect() Failed with status=0x2 : statusType=0x9
ANERegion.mm:414: failed assertion `ANE inference operation failed. Error Domain=com.apple.metalperformanceshadersgraph Code=-19
```

The process then aborts. `0xe00002c2` is the IOKit code for an invalid argument. In the 36-layer model, the message counts 19 successful ANE requests after a 1,024-token prompt, and no earlier failure.

## Which cases fail

Each row is a new process on one M5 Pro. It reads the prompt 64 tokens at a time, then generates with the listed number of tokens per call.

| Bundle | Decode functions in the bundle | Tokens per call | Outcome |
|---|---|---:|---|
| 36 layers, capacity 1,280 (the complete model) | 1, 8, 64 | 8 | runs |
| same | same | 1 | fails after 19 successful requests |
| 1 layer, capacity 768 | 1, 8, 64 | 8 | runs |
| same | same | 1 | fails after 2 |
| 1 layer, capacity 768 | 1, 64 | 1 | fails after 2 |
| 1 layer, capacity 768 | 1, 2, 4, 8, 64 | 4 | runs; same greedy tokens and logits as width 8 |
| same | same | 2 | fails after 2 |

So the failure does not need the full model, a long prompt or an 8-token function in the same bundle, and it does not depend on a position that is a multiple of 8. In the {1, 2, 4, 8, 64} bundle, 2 tokens failed while 4 and 8 ran; 1 was not tried there. The inputs of the failing functions look like those of the working ones, only smaller: `transformer_input` 1 × q × 1 × 2560, `position_ids` 1 × q and `causal_mask` 1 × C × 1 × q.

Tracing the graph with 1 token instead of the exporter's default 8 does not work either: `torch.export` reports that `seq_len` was marked dynamic but became the constant 1.

## What this does not show

By default the exporter makes functions for 8, 16 and 64 tokens. We added 1, 2 and 4 ourselves and changed two lines in the host program to allow them, so the failure is outside the exporter's normal settings. We do not know which operation ANE rejects, and did not try 3 tokens. A repeat of the complete-model runs used 4 tokens per call to see [whether fewer unused positions help](../qwen3-4b-graph-capacity/#repeat-and-decode-query-width).

Environment: Apple M5 Pro, macOS 27.0 (26A428), coreai-models 7304c47, coreai-torch 0.4.2, Torch 2.9.0.

## Reproduce

Check the [recorded outcomes](repro/recorded/) without a device:

```sh
python findings/ane-short-decode-query/repro/verify.py
```

This checks each case's functions, exit code, ANE request and failure counts, error message, and whether the outputs match. The [reproduction guide](repro/README.md) has the export and device commands. They need the pinned Qwen3-4B weights, coreai-models and its Swift host.
