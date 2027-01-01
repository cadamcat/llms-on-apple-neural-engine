"""iOS SDPA and BlockedSDPA on the Neural Engine and the GPU against FP64. Run inside a coreai-models checkout.

    python repro.py                       # synthetic inputs, no model
    python repro.py layer1-16384.npz      # queries, keys and values saved by capture.py, with a causal mask
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from coreai_models.primitives.ios.sdpa import SDPA, BlockedSDPA
from coreai_torch import TorchConverter

SCALE = 64.0
SWIFT = """
import CoreAI
import Foundation
struct Job: Decodable { let model: String; let unit: String; let output: String; let inputs: [String: String]; let shapes: [String: [Int]] }
@main struct Run {
    static func main() async throws {
        for job in try JSONDecoder().decode([Job].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))) {
            let options = SpecializationOptions(preferredComputeUnitKind: job.unit == "gpu" ? .gpu : .neuralEngine)
            let function = try await AIModel(contentsOf: URL(fileURLWithPath: job.model), options: options).loadFunction(named: "main")!
            var inputs: [String: NDArray] = [:]
            for (name, path) in job.inputs {
                let shape = job.shapes[name]!, data = try Data(contentsOf: URL(fileURLWithPath: path))
                var strides = [Int](repeating: 1, count: shape.count)
                for i in (0..<shape.count - 1).reversed() { strides[i] = strides[i + 1] * shape[i + 1] }
                var array = NDArray(shape: shape, scalarType: .float16, strides: strides)
                array.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
                    data.withUnsafeBytes { p.update(from: $0.bindMemory(to: Float16.self).baseAddress!, count: data.count / 2) }
                }
                inputs[name] = array
            }
            var result = try await function.run(inputs: inputs)
            let y = result.remove("y")!.ndArray!
            let bytes = y.view(as: Float16.self).withUnsafePointer { p, shape, strides in
                var out = [Float16]()
                for c in 0..<shape[1] { for s in 0..<shape[3] { out.append(p[c * strides[1] + s * strides[3]]) } }
                return out.withUnsafeBytes { Data($0) }
            }
            try bytes.write(to: URL(fileURLWithPath: job.output))
        }
    }
}
"""


class ScaledValues(torch.nn.Module):
    """The values were multiplied by 64 when they were written to the cache."""

    def __init__(self, sdpa):
        super().__init__()
        self.sdpa = sdpa

    def forward(self, q, k, v, mask):
        return self.sdpa(q, k, v, mask) / SCALE


def synthetic_inputs(HEADS=8, KV_HEADS=2, DIM=128, KEYS=16384, ROWS=8):
    """Every query attends a little more to one key; the rest is a long tail."""
    g = torch.Generator().manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(KV_HEADS, 1, DIM, generator=g), dim=-1)
    q = torch.randn(HEADS, ROWS, DIM, generator=g) + 8 * u.repeat_interleave(HEADS // KV_HEADS, 0)
    k, v = torch.randn(KV_HEADS, KEYS, DIM, generator=g), torch.randn(KV_HEADS, KEYS, DIM, generator=g)
    k = k - (k * u).sum(-1, keepdim=True) * u
    k[:, 0], v[:, 0] = 10 * u[:, 0], 0.05 * v[:, 0]
    return q.half(), k.half(), v.half()


def main():
    if len(sys.argv) > 1:
        arrays = np.load(sys.argv[1])
        q, k, v = (torch.from_numpy(arrays[name]) for name in "qkv")
    else:
        q, k, v = synthetic_inputs()
    (HEADS, ROWS, DIM), (KV_HEADS, KEYS, _) = q.shape, k.shape
    hidden = torch.zeros(KEYS, ROWS, dtype=torch.bool)
    if len(sys.argv) > 1:  # the queries belong to the last positions
        hidden = torch.arange(KEYS)[:, None] > torch.arange(KEYS - ROWS, KEYS)
    mask = torch.where(hidden, -40000.0, 0.0).reshape(1, KEYS, 1, ROWS).half()
    kk, vv = (x.double().repeat_interleave(HEADS // KV_HEADS, 0) for x in (k, v))
    scores = (q.double() @ kk.transpose(1, 2) / DIM**0.5).masked_fill(hidden.T, -torch.inf)
    reference = (scores.softmax(-1) @ vv).numpy()
    channels = lambda x: x.transpose(1, 2).reshape(1, -1, 1, x.shape[1]).contiguous()
    forms = {
        "SDPA": lambda: SDPA(head_dim=DIM),
        "BlockedSDPA(block_size=8192)": lambda: BlockedSDPA(head_dim=DIM, block_size=8192),
        "BlockedSDPA(block_size=16384)": lambda: BlockedSDPA(head_dim=DIM, block_size=16384),
    }
    jobs, labels = [], []
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name, make in forms.items():
            for label, module, values in ((name, make(), v), (name + ", values x64", ScaledValues(make()), v * SCALE)):
                tensors = {"q": channels(q), "k": channels(k), "v": channels(values), "mask": mask}
                out = folder / str(len(labels))
                out.mkdir()
                program = torch.export.export(module.eval().half(), tuple(tensors.values())).run_decompositions(torch.export.default_decompositions())
                converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
                converter.add_exported_program(program, input_names=list(tensors), output_names=["y"])
                converter.to_coreai().save_asset(out / "model.aimodel")
                for n, t in tensors.items():
                    t.numpy().tofile(out / n)
                labels.append(label)
                jobs += [{"model": str(out / "model.aimodel"), "unit": unit, "output": str(out / unit),
                          "inputs": {n: str(out / n) for n in tensors}, "shapes": {n: list(t.shape) for n, t in tensors.items()}} for unit in ("ane", "gpu")]
        (folder / "run.swift").write_text(SWIFT)
        (folder / "jobs.json").write_text(json.dumps(jobs))
        subprocess.run(["xcrun", "swiftc", "-O", "-parse-as-library", "-target", "arm64-apple-macos27.0", folder / "run.swift", "-o", folder / "ane-sdpa-repro"], check=True)
        subprocess.run([folder / "ane-sdpa-repro", folder / "jobs.json"], check=True)
        print(f"{'relative L2 error against FP64':44}{'Neural Engine':>14}{'GPU':>8}")
        for i, label in enumerate(labels):
            errors = []
            for unit in ("ane", "gpu"):
                y = np.fromfile(folder / str(i) / unit, np.float16).astype(np.float64).reshape(HEADS, DIM, ROWS).transpose(0, 2, 1)
                errors.append(np.linalg.norm(y - reference) / np.linalg.norm(reference))
            print(f"{label:44}{errors[0]:>14.2%}{errors[1]:>8.2%}")


main()
