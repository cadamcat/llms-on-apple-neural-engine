# Open questions

What the [findings](../findings/) have not answered, and what would answer it. Each entry names the result that would settle it, so a hypothesis stays apart from an established result.

![Runtime compatibility, deviation from FP16 and model quality need three separate comparisons.](figures/arithmetic-levels.svg)

## What is measured

- Complete-model speed and component energy on one M5 Pro, ANE against GPU, with an ANE graph sized to each input ([graph capacity](../findings/qwen3-4b-graph-capacity/), [prefill and decode](../findings/qwen3-4b-prefill-decode/)).
- How much the exported form of an MLP or an attention layer changes its ANE speed ([export forms](../findings/ane-export-layout/)).
- A resident W4A16 component service: speed, thermal response at equal load and foreground coexistence. Its energy is undetermined ([service tradeoffs](../findings/w4a16-service-tradeoffs/)).
- Which quantized representations run, and which run fast: a QDQ multiply that dequantizes with another QDQ's scale on the Neural Engine ([QDQ multiply](../findings/coreai-qdq-multiply-scale/)), K-grouped scales that Core ML sends to the CPU ([grouped scales](../findings/coreml-grouped-scale-cpu/)), an upstream palettized preset whose ANE compile failed so the model ran on the GPU ([palettized preset](../findings/coreai-palettized-weights-gpu/)), and the one four-bit form Core ML runs near Core AI's speed ([direct INT4](../findings/coreml-direct-int4/)).
- What an A8 speed-up depends on: work per call, chain depth and exact-zero weights ([speed-up conditions](../findings/quantized-speedup-conditions/)).
- An operating cost of running ANE models: the compiler service holding deleted compile inputs until it exits ([compiler disk](../findings/ane-compiler-service-disk/)).

## Complete models on ANE

| Question | What would settle it |
|---|---|
| How fast is the complete model with the faster forms? In isolation the blocked attention runs at <!-- claim:layout.attention.8.16640.blocked-speed@layout-001 -->2.03×<!-- /claim --> the speed at 16,640 keys and 8 tokens per call, and the FP16 MLP at <!-- claim:layout.mlp.fp16.64.speed@layout-002 -->1.59×<!-- /claim --> at 64 | A full layer with its key/value state in old and new forms, then the complete model with the same inputs |
| Where does the rest of ANE's time go as context grows? Fixed-graph work and host overhead are not separated | The same full layer at several graph capacities |
| Why did four decode query positions instead of eight change speed only <!-- claim:g6.q4-q8-speed@g6-001 -->1.001–1.008×<!-- /claim -->? A minimum execution width or fixed work could mask a benefit | The time of one layer against query width, below and above eight |
| What draws the <!-- claim:g6.decode-gpu-energy@g6-002 -->0.257–0.265 J/token<!-- /claim --> that the system GPU counter records during ANE-path decode? Its process and operation are unassigned | Replacing a suspected GPU operation by an equivalent one and seeing that energy drop |
| Does a complete four-bit model run on ANE, and does it keep direct INT4's component speed of <!-- claim:g8.int4-over-coreai.same-phase.speed@g8-102 -->0.952–0.985×<!-- /claim --> Core AI's? | ANE requests in every call and a first output within the numeric screen, then a paired run with FP16 |
| How good is the generated text? Nothing here evaluates it | Perplexity or a task score on several inputs, for each precision |
| Does ANE inference free the GPU for a foreground task in a complete model? The component run showed a smaller matrix-tail penalty in one matched group | Foreground p99 alone, beside GPU inference and beside ANE inference, with display conditions crossed and thermal starts matched |

## Quantized execution

| Question | What would settle it |
|---|---|
| What do Core ML's palette forms spend their time on, while the ANE counter reads a quarter of Core AI's power? | A small `constexpr_lut_to_dense` against `constexpr_blockwise_shift_scale` graph that keeps the gap; it would also make the gap reportable upstream |
| Can the A8 MLP be correct? | A multiply that both frontends compile correctly, or a clamp that meets the numeric screen |
| Why does an E4B-sized call gain nothing from A8 when a synthetic chain of equal work does? Weight count per layer, the gated multiply and the shape are not separated | A chain of E4B shape without the GELU or the multiply, adding one at a time |
| How does the A8 gain grow between 64 and 1024 positions, and why does Core ML's 128-layer A8W4 chain miss its reference? | Intermediate positions on the same projection; the same chain at intermediate depths |
| Why is the 1024-position MLP so slow as FP16 in both runtimes? | The MLP's three projections timed alone and together |
| How much does the [rounding of products](../findings/ane-product-rounding/) change a complete model on ANE, with its softmax, cache and generated text? So far it is a simulation of one small model | The model on ANE with and without scaled values, on the same prompts, against a reference |
| Does blocked attention stay accurate without scaled values if it normalizes before it multiplies by them, and what does that cost? | The blocked form with that change, on ANE, against the one in coreai-models |
| Do Gemma 4 and Qwen3.5, which use the blocked attention form, lose as much as the inputs tested here? | The same error measured on their own queries, keys and values |
| Why does a 3×3 convolution follow the rounding rule on an M1 Pro and not on an M5 Pro? | The same graph on both chips with the same macOS version |

## Arithmetic and tools

- The rounding rule was checked on an M1 Pro and an M5 Pro. M2 to M4 would show whether it ever changed, and 4-bit weights without groups of 32 whether the [scale-last order](../findings/execution-model/) is general.
- [ANECompilerService](../findings/ane-compiler-service-disk/): a small model, a Core ML load and another macOS build would show how general the held inputs are.
- The private Core AI interfaces used for attribution are version-pinned and will age. External symptoms and internal attribution stay separable in every page.

## What a wider claim needs

1. **Another chip and toolchain.** One chip, one OS and one toolchain version limit every result. The arithmetic findings are about semantics and are the most likely to transfer; testing them needs a controlled replay of the frozen assets.
2. **A stronger GPU baseline.** The complete-model GPU path runs through Core AI. The same model, tokens and quality gate through MLX would show whether that is the GPU's best.
3. **One variable at a time.** The [split cost](../findings/split-decomposition-cost/) still needs an ablation over K, reduction depth, output-channel count and representation, each varied alone, with effects that survive order reversal.

A proposal for a new experiment is worth judging on one question: which uncertain mechanism does it distinguish?

## Method traps already met

- **Energy needs a declared work and quality match.** Freeze input and output token budgets and cache policy; record completed, dropped and unfinished requests. Different generated text is not automatically unequal work, but different lengths or task quality need explicit treatment. Greedy decoding and a seed alone do not guarantee identical output.
- **Unified memory resists attribution.** `powermetrics` reports component estimates, not wall power, and the GPU counter moves during ANE work.
- **The mean hides stutter.** Offloading is supposed to prevent it, so the metric has to be a tail.
- **A long window does not fix drift between rounds.** Alternate the arms inside one process and compare pairs.

See [RELATED_WORK.md](RELATED_WORK.md) for neighbouring projects and [PROVENANCE.md](PROVENANCE.md) for the imported records.
