# Check the rounding rule on your own Mac

Needs an Apple silicon Mac with macOS 27, Xcode 27 and Python 3.12. No model is downloaded. `export.py` writes five small graphs with random values, together with the output that [rule.py](rule.py) predicts for each. Then ANE runs them.

```sh
cd findings/ane-product-rounding/repro
python3.12 -m venv .venv && .venv/bin/pip install -r ../../ane-export-layout/repro/requirements.txt
mkdir -p bin && xcrun swiftc -O -parse-as-library -target arm64-apple-macos27.0 ../../ane-export-layout/repro/host.swift -o bin/layout-host
.venv/bin/python export.py
.venv/bin/python run.py first --limit 1 --arms attention-64 attention-512 attention-4096 tiny convolution
.venv/bin/python compare.py first
```

On the M5 Pro, `compare.py` printed:

```text
attention-64     ANE requests 20 of 20   equal to the rule 100.00%   to ordinary FP16 48.88%
attention-512    ANE requests 20 of 20   equal to the rule 100.00%   to ordinary FP16 10.01%
attention-4096   ANE requests 20 of 20   equal to the rule 100.00%   to ordinary FP16 0.93%
tiny             ANE requests 20 of 20   equal to the rule 100.00%   to ordinary FP16 0.00%
convolution      ANE requests 20 of 20   equal to the rule 100.00%   to ordinary FP16 2.12%
```

A graph without ANE requests ran somewhere else and says nothing about the rule. `python export.py 7` uses other random values. On another chip we would like to know the result either way.

`recorded/` holds the results of the two Macs in the [finding](../README.md). In `recorded/vectors/`, each synthetic graph has its two operands (`.a.gz`, `.b.gz`) and the output of each Mac (`.m5.gz`, `.m1.gz`), as little-endian FP16. `recorded/graphs.json` gives the shapes.
