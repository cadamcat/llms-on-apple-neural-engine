# Evidence

`fresh/` holds the package's own synthetic suites. `historical/` holds records imported from separate experiments; each bundle has a script that recomputes the published numbers without a device. Directory names are the [short identifiers](../docs/PROVENANCE.md#names) of the runs.

| Records | Finding | Recompute |
|---|---|---|
| [fresh/](fresh/) | [Synthetic tables](../docs/MEASUREMENTS.md) | `scripts/summarize.py` |
| [g4a-qwen3-4b](historical/g4a-qwen3-4b/) | [Qwen3-4B, a graph sized to each input](../findings/qwen3-4b-graph-capacity/) | `scripts/verify_g4a.py` |
| [g6-qwen3-4b](historical/g6-qwen3-4b/) | [Its repeat and decode query width](../findings/qwen3-4b-graph-capacity/#repeat-and-decode-query-width) | `scripts/verify_g6.py` |
| [g3-qwen3-4b](historical/g3-qwen3-4b/) | [Qwen3-4B on a 256 / 2K / 32K ladder](../findings/qwen3-4b-prefill-decode/) | `scripts/verify_g3.py` |
| [g2-w4a16-night](historical/g2-w4a16-night/) | [W4A16 service](../findings/w4a16-service-tradeoffs/) | `scripts/verify_g2.py` |
| [g7-coreml-coreai](historical/g7-coreml-coreai/) | [Same codes in Core ML and Core AI](../findings/coreml-coreai-same-codes/) | `scripts/verify_g7.py` |
| [g8-coreml-four-bit](historical/g8-coreml-four-bit/) | [Direct INT4 and the palette forms](../findings/coreml-direct-int4/) | `scripts/verify_g8.py` |
| [g1w-e4b-mobile-qat](historical/g1w-e4b-mobile-qat/) | [Quantized speed-up conditions](../findings/quantized-speedup-conditions/) | `scripts/verify_g1w.py` |
| [g5-attention](historical/g5-attention/) | [Attention precision](../findings/attention-product-precision/) | `scripts/verify_g5.py` |
| JSON files in [historical/](historical/) | [Execution model](../findings/execution-model/), [dot residual](../findings/fp16-dot-residual/), [Python MLP comparison](../findings/ane-vs-gpu-prefill/), [split cost](../findings/split-decomposition-cost/) | `historical/tests/verify_*.py` |

The [export-form timings](../findings/ane-export-layout/) (`scripts/verify_export_layout.py`) and the probes that need no model keep their records in `repro/` beside their finding.
