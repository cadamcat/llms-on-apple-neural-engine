"""Export the small attention graphs and the Qwen3-4B-sized MLP in both layouts. Weights and inputs are seeded random values."""
import json, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from coreai_torch import TorchConverter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'coreai-models/python/src'))
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.sdpa import SDPA

DIM, HIDDEN = 2560, 9728  # Qwen3-4B


class BatchMLP(MLP):
    """forward() of coreai-models 7304c47: tokens on the convolution's batch axis."""

    def forward(self, x):
        b, s, _, d = x.shape
        x = x.reshape(b * s, d, 1, 1)
        return self.down_proj(self.up_proj(x) * nn.functional.silu(self.gate_proj(x))).reshape(b, s, 1, d)


class Chain(nn.Module):
    """apple/coreai-models #582"""

    def forward(self, q, k, v):
        return torch.matmul(torch.softmax(torch.matmul(q, k.transpose(2, 3)), dim=-1), v)


def decompositions():
    table = torch.export.default_decompositions()  # as export/ios.py: keep silu as one operation
    table.pop(torch.ops.aten.silu.default)
    table.pop(torch.ops.aten.silu.out)
    return table


def palettize(module, inputs):
    """The upstream iOS default, 4bit_weight_palettized_group32: 16 values per 32 output channels."""
    from coreai_opt import ExportBackend
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig
    spec = {'n_bits': 4, 'granularity': {'type': 'per_grouped_channel', 'axis': 0, 'group_size': 32}}
    config = KMeansPalettizerConfig.from_dict({'kmeans_palettization_config': {'global_config': {'op_state_spec': {'weight': spec}}}})
    palettizer = KMeansPalettizer(module, config)
    return palettizer.finalize(palettizer.prepare(example_inputs=tuple(inputs), num_workers=1), backend=ExportBackend.CoreAI)


def save(name, module, inputs):
    out = HERE / 'assets' / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    start = time.monotonic()
    module = module.eval()
    with torch.no_grad():
        expected = module.float()(*[x.float() for x in inputs])
    module = module.half()
    program = torch.export.export(module, tuple(inputs)).run_decompositions(decompositions())
    names = [f'x{i}' for i in range(len(inputs))]
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    converter.add_exported_program(program, input_names=names, output_names=['y'])
    converter.to_coreai().save_asset(out / 'model.aimodel')
    for n, x in zip(names, inputs):
        x.numpy().tofile(out / f'{n}.raw')
    expected.float().numpy().tofile(out / 'expected.f32')
    record = {'name': name, 'model': str(out / 'model.aimodel'), 'output_shape': list(expected.shape),
              'inputs': [{'name': n, 'shape': list(x.shape), 'path': str(out / f'{n}.raw')} for n, x in zip(names, inputs)]}
    (out / 'ASSET.json').write_text(json.dumps(record, indent=1))
    print(name, f'{time.monotonic() - start:.1f} s', flush=True)


def attention():
    torch.manual_seed(1)
    save('chain', Chain(), [torch.randn(1, 12, 64, 64).half() for _ in range(3)])
    for context in (256, 4096):  # Qwen3-4B: 32 heads, 8 key/value heads, head size 128, eight query positions
        q, k, v = torch.randn(1, 4096, 1, 8), torch.randn(1, 1024, 1, context), torch.randn(1, 1024, 1, context)
        save(f'sdpa-c{context}', SDPA(head_dim=128), [x.half() for x in (q, k, v, torch.zeros(1, context, 1, 8))])


def mlp():
    torch.manual_seed(2)
    weights = {f'{n}_proj.weight': (torch.randn(o, i, 1, 1) * 0.02).half().float()
               for n, o, i in (('gate', HIDDEN, DIM), ('up', HIDDEN, DIM), ('down', DIM, HIDDEN))}
    for width in (8, 64):
        x = torch.randn(1, width, 1, DIM).half()
        for layout, cls in (('batch', BatchMLP), ('width', MLP)):
            module = cls(DIM, HIDDEN)
            module.load_state_dict(weights)
            save(f'mlp-fp16-{layout}-q{width}', module, [x])


def mlp4():
    """One k-means run; both layouts and both widths share its palettized weights."""
    torch.manual_seed(2)
    weights = {f'{n}_proj.weight': (torch.randn(o, i, 1, 1) * 0.02).half()
               for n, o, i in (('gate', HIDDEN, DIM), ('up', HIDDEN, DIM), ('down', DIM, HIDDEN))}
    x64 = torch.randn(1, 64, 1, DIM).half()
    module = MLP(DIM, HIDDEN).half()
    module.load_state_dict(weights)
    module = palettize(module.eval(), [x64])
    print('palettized', type(module).__name__, flush=True)
    for width in (8, 64):
        for layout, cls in (('batch', BatchMLP), ('width', MLP)):
            module.forward = cls.forward.__get__(module)
            save(f'mlp-w4-{layout}-q{width}', module, [x64[:, :width]])


def long():
    """Three attention forms at four graph capacities. Every key is visible; K and V are plain inputs, not a state."""
    sys.path.insert(0, str(HERE / 'Anemone/convert/anemone_convert'))
    from attention import RowSDPA
    from coreai_models.primitives.ios.sdpa import BlockedSDPA
    torch.manual_seed(3)
    for context in (1280, 4352, 8448, 16640):
        k, v, q = torch.randn(1, 1024, 1, context), torch.randn(1, 1024, 1, context), torch.randn(1, 4096, 1, 64)
        for width in (8, 64):
            inputs = [x.half() for x in (q[..., :width], k, v, torch.zeros(1, context, 1, width))]
            for form, cls in (('apple', SDPA), ('row', RowSDPA), ('blocked', BlockedSDPA)):
                save(f'att-{form}-c{context}-q{width}', cls(head_dim=128), inputs)


if __name__ == '__main__':
    for part in sys.argv[1:]:
        globals()[part]()
