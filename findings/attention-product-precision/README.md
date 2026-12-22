# Attention over 4,096 keys is about 5% off on ANE

In FP16, a plain attention graph over 4,096 keys came out <!-- claim:g5.random.dense-l2@g5-036 -->5.22–5.42%<!-- /claim --> away from an FP64 reference on ANE. The same calculation in FP16 on the CPU was 0.031% off, so FP16 alone is not the reason. The error appears when the attention probabilities are multiplied by the values: that step alone, with probabilities near 0.00024, was <!-- claim:g5.pv.l2@g5-038 -->3.95%<!-- /claim --> off. Multiplying the probabilities by 64 first, then dividing the result by 64, cut that to <!-- claim:g5.pv.scale-64-l2@g5-037 -->0.060%<!-- /claim -->. No model or real text was used.

## What happens

The graph has no weights and is sized like Qwen3: 32 query heads, 8 key/value heads and head size 128, with 64 queries over 4,096 keys. Q, K and V are random FP16 values from three seeds. Errors are relative L2 against a separate FP64 calculation, and we had set 1% as the limit.

| Calculation on ANE | Error, three seeds |
|---|---:|
| All keys at once: softmax, then `P @ V` | <!-- claim:g5.random.dense-l2@g5-001 -->5.22–5.42%<!-- /claim --> |
| 1,024 keys at a time, same calculation | <!-- claim:g5.random.block-l2@g5-002 -->1.01–1.02%<!-- /claim --> |
| 1,024 keys at a time, `exp(S − m) @ V`, then normalize | <!-- claim:g5.random.post-pv-l2@g5-003 -->0.106–0.113%<!-- /claim --> |

PyTorch computes the first version in FP16 on the CPU with an error of <!-- claim:g5.cpu.dense-l2@g5-004 -->0.031%<!-- /claim --> (seed 0), so FP16 does not have to be this far off.

## The error comes from multiplying probabilities by values

We tested that step alone, with every nonzero probability between <!-- claim:g5.pv.probability-span@g5-005 -->0.000244–0.000248<!-- /claim -->. It is **<!-- claim:g5.pv.l2@g5-006 -->3.95%<!-- /claim -->** off, and its output is byte-identical to the full graph run with zero Q and K. Scaling `P` up first changes the error:

| `P` given to the same graph | Error |
|---|---:|
| `P`, as computed | <!-- claim:g5.pv.l2@g5-007 -->3.95%<!-- /claim --> |
| 16 × `P`, output divided by 16 on the CPU | <!-- claim:g5.pv.scale-16-l2@g5-008 -->0.22%<!-- /claim --> |
| 64 × `P`, output divided by 64 on the CPU | <!-- claim:g5.pv.scale-64-l2@g5-009 -->0.060%<!-- /claim --> |
| 64 × `P`, output divided by 64 inside the graph | <!-- claim:g5.pv.scale-64-l2@g5-010 -->0.060%<!-- /claim --> |

With every value of V set to 0.0005 or 0.00025, the result is **all zeros**. Multiplying by the weights before normalizing them gives errors of <!-- claim:g5.constant.full-unnormalized-l2@g5-011 -->0.67%<!-- /claim --> and <!-- claim:g5.constant.half-unnormalized-l2@g5-012 -->2.37%<!-- /claim --> instead.

Even the version that passed with random inputs fails with small values. With V set to 0.00025, its error is <!-- claim:g5.near-zero.kv-unrolled-l2@g5-013 -->2.38%<!-- /claim --> with all 4,096 keys at once and <!-- claim:g5.near-zero.post1024-l2@g5-014 -->2.36%<!-- /claim --> with 1,024 at a time. The full graph with `P` scaled by 512 is <!-- claim:g5.near-zero.dense-l2@g5-015 -->3.15%<!-- /claim --> off there.

We tried three simple explanations on the first query of the isolated step. None gives ANE's output:

| Possible explanation | Error against the exact result | Distance from ANE's output |
|---|---:|---:|
| Each product is rounded to FP16, then summed exactly | <!-- claim:g5.rounding.rounded-half-products-wide-sum.vs-truth@g5-016 -->0.030%<!-- /claim --> | <!-- claim:g5.rounding.rounded-half-products-wide-sum.vs-device@g5-017 -->4.04%<!-- /claim --> |
| Each product is rounded, then summed one by one in FP16 | <!-- claim:g5.rounding.serial-half-accumulation.vs-truth@g5-018 -->0.89%<!-- /claim --> | <!-- claim:g5.rounding.serial-half-accumulation.vs-device@g5-019 -->4.19%<!-- /claim --> |
| Products too small for a normal FP16 number are dropped | <!-- claim:g5.rounding.products-flushed-below-half-min-normal.vs-truth@g5-020 -->17.7%<!-- /claim --> | <!-- claim:g5.rounding.products-flushed-below-half-min-normal.vs-device@g5-021 -->18.2%<!-- /claim --> |

This is the second multiply-and-sum on ANE that simple rounding does not explain, after [one dot product of 32 terms](../fp16-dot-residual/).

## Working in blocks did not make it faster

To see the effect of block size alone, we ran the same calculation (multiply by V, then normalize) with 4,096 keys at once and with 1,024 at a time, inside one graph:

| Block size | Time per operation (ms) |
|---|---:|
| 4,096 keys | <!-- claim:g5.time.post4096.resident@g5-030 -->4.40<!-- /claim --> |
| 1,024 keys | <!-- claim:g5.time.post1024.resident@g5-031 -->4.35<!-- /claim --> |

The smaller blocks ran at **<!-- claim:g5.speed.b1024-vs-b4096.resident@g5-032 -->1.009×<!-- /claim -->** the speed of the large one, or **<!-- claim:g5.speed.b1024-vs-b4096.with-transfer@g5-033 -->0.980×<!-- /claim -->** once converting the layout and reading the result back are included. So they did not help. The times cover the Core AI call and the program's handling of the output.

An earlier test compared the original calculation with the more accurate one in blocks, so it measures both changes together. It used three processes with five pairs each. The version with four calls also copies K, V and the masks within the timed part.

| Version | Time per operation (ms) | With layout conversion and read-back (ms) |
|---|---:|---:|
| All keys at once (<!-- claim:g5.random.dense-l2@g5-022 -->5.22–5.42%<!-- /claim --> error) | <!-- claim:g5.time.dense.resident@g5-023 -->1.63<!-- /claim --> | <!-- claim:g5.time.dense.with-transfer@g5-024 -->9.53<!-- /claim --> |
| 1,024-key blocks, one graph | <!-- claim:g5.time.kv-unrolled.resident@g5-025 -->4.34<!-- /claim --> | <!-- claim:g5.time.kv-unrolled.with-transfer@g5-026 -->12.12<!-- /claim --> |
| 1,024-key blocks, four calls | <!-- claim:g5.time.kv-streamed.resident@g5-027 -->11.30<!-- /claim --> | <!-- claim:g5.time.kv-streamed.with-transfer@g5-028 -->13.75<!-- /claim --> |

The accurate version in one graph runs at **<!-- claim:g5.speed.kv-unrolled-vs-dense.resident@g5-029 -->0.376×<!-- /claim -->** the speed of the original. Converting and copying data on the CPU adds <!-- claim:g5.transfer-ms-span@g5-034 -->7.6–8.1<!-- /claim --> ms to each version that uses one graph, more than the operation itself.

We did not test blocks with 32K keys, where [an earlier complete-model run](../qwen3-4b-prefill-decode/) slowed down sharply. Fitting the graph to the prompt [removed most of that slowdown](../qwen3-4b-graph-capacity/); neither run measured the precision of attention. A later test of [other ways to write attention](../ane-export-layout/) does find a faster blocked form for long contexts.

## Reproduce

```sh
python scripts/verify_g5.py
```

This recomputes every time above from <!-- claim:g5.timed-operations@g5-035 -->54,930<!-- /claim --> recorded operations and checks the ratios. The errors are published as single values; the inputs and outputs behind them are not in the repository.

## What this does not show

The inputs are synthetic: even or random attention, and constants chosen to be small. Real attention is often concentrated on fewer keys, and we tested no real Q, K, V, layer or text. We also did not check the complete-model runs for this error. We could not see inside ANE, so very small numbers being dropped, rounding of products or a compiler rewrite all remain possible. Versions: coreai-torch 0.4.2, Torch 2.9.0.

## Evidence

- [g5-attention/evidence.json](../../results/historical/g5-attention/evidence.json) — every error above; sources are listed in `provenance.json`
- [g5-attention/timings.json.gz](../../results/historical/g5-attention/) — per-operation timings
- [PROVENANCE.md](../../docs/PROVENANCE.md#e4b-qat-and-attention-runs) — sources and transformations
