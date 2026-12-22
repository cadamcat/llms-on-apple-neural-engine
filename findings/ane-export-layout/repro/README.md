# Run the comparison on a Mac

Needs an Apple silicon Mac with macOS 27, Xcode 27 and Python 3.12. No model is downloaded: weights and inputs are seeded random values. The recorded run used an M5 Pro with macOS 27.2.1; expect different times, and possibly a different best form, elsewhere.

```sh
cd findings/ane-export-layout/repro
git clone https://github.com/apple/coreai-models && git -C coreai-models checkout 0e529316403111cc940ed376d979a4b72c9c9e0e
git clone https://github.com/vakharwalad23/Anemone && git -C Anemone checkout 36b233315a2b9e9cf6fb1baf2b6de09b8d8ea6b3
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p bin && xcrun swiftc -O -parse-as-library -target arm64-apple-macos27.0 host.swift -o bin/layout-host
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python export.py attention mlp mlp4 long
```

`mlp4` runs k-means through an extension that Torch compiles on first use; that build fails if the path of the environment contains a space.

```sh
.venv/bin/python run.py placement --arms chain sdpa-c256 sdpa-c4096
.venv/bin/python run.py mlp --rounds 4 --skip 1 --seconds 1.5 --pairs mlp-fp16-batch-q64,mlp-fp16-width-q64 mlp-fp16-batch-q8,mlp-fp16-width-q8 mlp-w4-batch-q64,mlp-w4-width-q64 mlp-w4-batch-q8,mlp-w4-width-q8
.venv/bin/python run.py attention --limit 0.1 --rounds 3 --skip 0.5 --seconds 1.5 --pairs att-apple-c16640-q8,att-row-c16640-q8,att-blocked-c16640-q8
```

`run.py` prints each graph's ANE requests and output error before timing, and stops if a graph made no request. `python scripts/verify_export_layout.py` from the repository root checks the recorded run without a device.

The scripts are the ones that were run, with the path of the Anemone checkout and two comments changed. `BatchMLP` follows the forward pass of coreai-models `7304c47`, which is BSD-3-Clause; the other forms are imported from the two checkouts.
