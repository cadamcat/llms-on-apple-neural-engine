# Loading ANE models can fill your disk with deleted files

Each time a new process loaded Qwen3-4B on ANE, free disk space fell by about the size of the model and did not come back when the process exited. `du` cannot find the missing space, because the files are already deleted: Apple's `ANECompilerService` still holds them open. In one run it held <!-- claim:g4a.disk.held-files@g4a-019 -->29<!-- /claim --> files, <!-- claim:g4a.disk.held@g4a-020 -->178.4 GiB<!-- /claim --> in total. Ending the service [frees the space](../../workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service). We saw this on one M5 Pro with macOS <!-- claim:g4a.disk.macos@g4a-001 -->27.0 (26A428)<!-- /claim --> and Qwen3-4B FP16 only.

**Where the files come from.** Each load through Core AI writes a file named `…ANE_region_0_0.bc.mlir` under `$TMPDIR/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-…/`; for this model it is <!-- claim:g4a.disk.file-size@g4a-002 -->6.77–6.79 GiB<!-- /claim -->. The service, which runs as root, opens it. The directory is removed when the loading process exits, but the space stays allocated until the service exits too.

![Free disk space through the matched-graph run: a step down after each ANE host, none after GPU hosts, and a jump when the service ended.](../../docs/figures/ane-compiler-disk.svg)

The curve shows all free space on the machine, so other programs may have contributed to changes beyond the files listed here.

## Evidence

- **What the service held.** During the [Qwen3-4B runs](../qwen3-4b-graph-capacity/), `sudo lsof +L1` showed one `ANECompilerService` process holding <!-- claim:g4a.disk.held-files@g4a-003 -->29<!-- /claim --> deleted `.mlir` files, <!-- claim:g4a.disk.held@g4a-004 -->178.4 GiB<!-- /claim --> in total. <!-- claim:g4a.disk.large-files@g4a-005 -->26<!-- /claim --> of them were <!-- claim:g4a.disk.file-size@g4a-006 -->6.77–6.79 GiB<!-- /claim --> each. The oldest came from a process that ran on <!-- claim:g4a.disk.oldest@g4a-007 -->2026-09-11<!-- /claim -->, two days earlier. Every process that had created one was gone.
- **Ending the service gives the space back.** Free space went from <!-- claim:g4a.disk.free-before@g4a-008 -->20.7 GiB<!-- /claim --> to <!-- claim:g4a.disk.free-after@g4a-009 -->209.8 GiB<!-- /claim -->, a gain of <!-- claim:g4a.disk.released@g4a-010 -->189.1 GiB<!-- /claim -->. That is more than the files in the listing, which leaves out files under 100 MB; we did not identify the rest.
- **Each ANE load added one file.** Until the service was ended, free space was <!-- claim:g4a.disk.per-ane-host@g4a-011 -->6.8–7.0 GiB<!-- /claim --> lower after each program that used ANE, and unchanged after each one that used the GPU. The test needed <!-- claim:g4a.disk.gate@g4a-013 -->30 GiB<!-- /claim --> free before the next load. With <!-- claim:g4a.disk.gate-usable@g4a-014 -->28.9 GiB<!-- /claim --> left, it checked <!-- claim:g4a.disk.gate-waits@g4a-012 -->15<!-- /claim --> times and went on only after the service was ended.
- **A restarted service does the same.** The service came back with the next ANE load, and a second listing showed one deleted file for each program that had used ANE since. Each of those programs lowered free space by about <!-- claim:g4a.disk.after-restart@g4a-015 -->14.5 GiB<!-- /claim -->, and the file explains about half of that. No process held the rest open; macOS later counted it as space it could free. We did not find where it was.
- **The cleanup task works.** After the run, the [cleanup task](../../workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) ended the service while it held <!-- claim:g4a.disk.reclaim-files@g4a-016 -->3<!-- /claim --> deleted files (<!-- claim:g4a.disk.reclaim@g4a-017 -->20.3 GiB<!-- /claim -->), and free space rose by the same amount. The service ignored SIGTERM for 10 seconds, so the task used SIGKILL.

The [evidence](evidence/) has both listings and the free-space readings. The temporary directory is written as `$TMPDIR`, and the user name is removed.

## What it means

If you see the same thing, plan disk space for every ANE load since the service last started, not only for the models now running. Removing the `mpsgraph-*` directories does not help, because the files are already deleted. `sudo lsof -nP -a +L1 -c ANECompiler` lists what the service holds. Ending the service frees it, and macOS starts it again when needed.

## What this does not show

- Whether smaller models, Core ML or other macOS builds do the same. We saw this only with Qwen3-4B in FP16 on <!-- claim:g4a.disk.macos@g4a-018 -->27.0 (26A428)<!-- /claim -->.
- Whether `ANECompilerService` itself keeps the file open, or the way the request hands it over. Both are closed software.
- Whether the service would ever exit by itself. It ran for days without doing so.

There is no small test case yet, and this has not been reported to Apple.

## Recompute

```sh
python scripts/verify_ane_compiler_disk.py
```

This reads the recorded listings and free-space checks, and needs no device. [Workaround](../../workarounds/#4-reclaim-disk-space-held-by-the-ane-compiler-service) · [Recorded data](../../results/historical/g4a-qwen3-4b/)
