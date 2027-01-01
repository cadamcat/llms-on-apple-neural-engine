# Attention error on ANE, with synthetic and real inputs

[repro.py](repro.py) runs coreai-models' iOS `SDPA` and `BlockedSDPA` on ANE and on the GPU, and compares both with FP64. It is the script of [coreai-models #778](https://github.com/apple/coreai-models/issues/778), which can now also read saved inputs. Run it inside a [coreai-models](https://github.com/apple/coreai-models) checkout, on a Mac with Xcode 27:

```sh
uv run python repro.py                     # synthetic inputs, no model
uv run python repro.py layer1-16384.npz    # real inputs
```

On an M5 Pro with macOS 27.2.1 and coreai-models `f18033e`, the real inputs gave:

| Relative L2 error against FP64 | ANE, 4,096 tokens | GPU | ANE, 16,384 tokens | GPU |
|---|---:|---:|---:|---:|
| `SDPA` | 3.97% | 0.10% | 9.81% | 0.12% |
| the same, values ×64 | 0.15% | 0.10% | 0.36% | 0.12% |
| `BlockedSDPA(block_size=8192)` | 11.81% | 0.11% | 13.21% | 0.13% |
| the same, values ×64 | 0.41% | 0.11% | 0.56% | 0.13% |
| `BlockedSDPA(block_size=16384)` | 13.65% | 0.11% | 17.04% | 0.15% |
| the same, values ×64 | 0.53% | 0.11% | 1.01% | 0.15% |

## The real inputs

The [attention-inputs-v1 release](https://github.com/cadamcat/llms-on-apple-neural-engine/releases/tag/attention-inputs-v1) has the inputs of layer 1 of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0) while it reads the novel *Dream of the Red Chamber*, which is in the public domain:

| File | Size | Content |
|---|---:|---|
| `layer1-4096.npz` | 16 MB | the first 4,096 tokens of the passage |
| `layer1-16384.npz` | 63 MB | the first 16,384 tokens of the passage |
| `tokens.json` | 0.1 MB | the token IDs, from Project Gutenberg eBook 24264 |

The arrays are FP16, taken after the query and key norms and the rotary embedding. `q` is `[16 heads, 64 rows, 128]`, for the last 64 positions. `k` and `v` are `[8 heads, tokens, 128]`.

## Capture your own

[capture.py](capture.py) saves the same arrays for any layer, text and length. It uses transformers' attention interface, so it should also work with other models; we ran it only with Qwen3-0.6B.

```sh
python capture.py Qwen/Qwen3-0.6B --tokens tokens.json --length 16384 --layer 1 --output layer1-16384.npz
```

This takes about 20 seconds and 4 GB of memory on the M5 Pro. The released files came from an earlier program on the GPU. The script's arrays differ from them by less than 0.05%, and its 16,384-token file gives the same errors on ANE to within 0.01 percentage points.
