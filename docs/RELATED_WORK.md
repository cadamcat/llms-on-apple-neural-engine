# Related work

Checked on the web on 2026-12-22. Papers are described from their abstracts and projects from their own pages; none of their numbers was reproduced here. Chips, models and power meters differ, so a figure from one project is not a baseline for another. This is not a systematic review.

## Complete language models on ANE

[Anemone](https://github.com/vakharwalad23/Anemone) runs Qwen3-4B, 8B and 14B with 4-bit lookup-table weights on an M3 Pro's Neural Engine through Core AI, with a draft model on the GPU and output checked against plain greedy decoding. Its notes bear on two results here. It reports that Core AI's iOS MLP layout and attention form cost speed at larger models and longer contexts, and it runs a palettized format on ANE where [the preset tested here](../findings/coreai-palettized-weights-gpu/) fell back to the GPU. Its energy figures are whole-system readings; the ones here are component counters.

[Orion](https://arxiv.org/abs/2603.06728) programs ANE directly for training and inference and catalogues compiler constraints. [CoreML-LLM](https://github.com/john-rocky/CoreML-LLM), [Anemll](https://github.com/Anemll/Anemll), [apple/ml-ane-transformers](https://github.com/apple/ml-ane-transformers) and [llm-smallification](https://github.com/lube8163-lab/llm-smallification) are conversion, layout and low-memory work.

## Weight formats

[How Weight Encoding Affects Language Model Placement and Performance on the Apple Neural Engine](https://arxiv.org/abs/2608.22110) compares dense FP16, INT8 and ternary lookup-table exports through Core ML on M1 and M3, and finds that encoding changes placement as well as traffic. The [two-runtime](../findings/coreml-coreai-same-codes/) and [storage-form](../findings/coreml-direct-int4/) comparisons here ask a narrower question: the same decoded weights, stored differently.

## The engine below Core ML

[Apple Neural Engine: Architecture, Programming, and Performance](https://arxiv.org/abs/2606.22283) reverse-engineers the datapath, compiler and driver and measures M1 and M5. [ANEForge](https://arxiv.org/abs/2606.17090) ([code](https://github.com/sbryngelson/ANEForge), [guide](https://github.com/sbryngelson/ane-guide)) and [ane-native](https://github.com/paoloanzn/ane-native) run graphs through private interfaces. This repository uses Core ML and Core AI, so their observations are not interchangeable with the ones here.

[maderix/ANE](https://github.com/maderix/ANE) and [ANEMLL's benchmark](https://gist.github.com/Anemll/49e219448ad350ef67ff4bfdcb9ebd8c) report convolution chains near 18T FP16 and 34–35T W8A8 operations per second on M4 and M5. They share code lineage, so they are not two independent replications. The [synthetic control](MEASUREMENTS.md) here uses the same shape with repeated, low-entropy inputs; it is a controlled comparison, not a reproduction of theirs.

## Upstream reports that touch these findings

| Report | Relation |
|---|---|
| [coreai-models #497](https://github.com/apple/coreai-models/issues/497) | The iOS MLP placed the tokens of a call on the convolution's batch axis; since changed. The exporter used for the [Qwen3-4B runs](../findings/qwen3-4b-graph-capacity/) had the older layout |
| [coreai-models #279](https://github.com/apple/coreai-models/issues/279), [coremltools #2932](https://github.com/apple/coremltools/issues/2932) | Per-block or grouped weights return wrong values on the Neural Engine, as in the [grouped-scale probe](../findings/coreai-flattened-scale/) |
| [coreai-torch #149](https://github.com/apple/coreai-torch/issues/149), [coremltools #2930](https://github.com/apple/coremltools/issues/2930) | FP16 GELU loses precision on the Neural Engine and returns a nonzero value at zero, as [seen here](../findings/coreai-qdq-multiply-scale/#gelu-returns-a-nonzero-value-at-zero) |
| [coreai-models #582](https://github.com/apple/coreai-models/issues/582) | On iOS 27.2 a plain attention graph fails ANE validation and runs on the GPU without an error; reported fixed in 27.3 |
| [coreai-models #387](https://github.com/apple/coreai-models/issues/387) | An ANE compile failure ends in an assertion; the thread also tracks large first-load disk writes |
| [coremltools #2625](https://github.com/apple/coremltools/issues/2625) | FP16 models come out less accurate than expected. Its linear-layer example follows the [rounding of products](../findings/ane-product-rounding/#ordinary-linear-layers-show-it-too) on the Neural Engine; the larger CPU errors reported there do not |

Reported from this repository: [coreai-torch #93](https://github.com/apple/coreai-torch/issues/93) (grouped lookup tables), [coreai-torch #112](https://github.com/apple/coreai-torch/issues/112) (QDQ multiply), [coreai-models #778](https://github.com/apple/coreai-models/issues/778) (blocked attention at long contexts) and [coremltools #2857](https://github.com/apple/coremltools/pull/2857) (documentation).
