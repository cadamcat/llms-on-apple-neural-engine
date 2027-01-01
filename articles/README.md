# LLMs on Apple Neural Engine: articles

English | [中文](zh/README.md)

To decide whether to move LLM inference to ANE, start with [article 06](06-qwen3-4b-matched-graphs.md), then [article 05](05-qwen3-4b-prefill-decode-energy.md) for the earlier run with only three graph sizes. For quantization and how we measure, start with article 01. Each article links to its Chinese version below the title.

| Article | Question |
|---|---|
| [01 · How we check that a quantized model really runs faster on ANE](01-measuring-ane-performance.md)  |  What do you have to check before you trust a time? |
| [02 · Group-quantized weights on ANE: what runs, what breaks and what splitting costs](02-group-quantization-and-split.md)  |  Can ANE run weights with several scales per output channel? |
| [03 · When ANE's output differs: rounding, a wrong scale, or a worse model?](03-arithmetic-compatibility.md)  |  What does an error number really tell you? |
| [04 · Is it worth running a 4-bit MLP on ANE? Speed, heat and sharing the GPU](04-w4a16-service-tradeoffs.md)  |  Is slower but cooler a good trade? |
| [05 · Qwen3-4B on ANE: prefill, decode and energy](05-qwen3-4b-prefill-decode-energy.md)  |  When does lower power mean lower energy for a complete LLM? |
| [06 · Qwen3-4B on ANE with a graph sized to each input](06-qwen3-4b-matched-graphs.md)  |  How much of ANE's slowdown on long prompts came from having only three graph sizes? |

Shorter pages cover [when 8-bit activations help](../findings/quantized-speedup-conditions/), [the multiply that uses the wrong scale](../findings/coreai-qdq-multiply-scale/), [how ANE rounds every product](../findings/ane-product-rounding/) and [why loading ANE models can fill your disk](../findings/ane-compiler-service-disk/). [All findings](../findings/)

For exact values and checks without a device, see [measurements](../docs/MEASUREMENTS.md) and [reproduction commands](../docs/REPRODUCING.md). [How to read the numbers](../docs/SCOPE.md), [methods](../docs/METHODS.md) and [provenance](../docs/PROVENANCE.md) explain what was measured and where the records come from. The figures have English labels in both languages; the [figure catalog](../scripts/figures/README.md) lists their sources. [Open research questions](../docs/RESEARCH.md).
