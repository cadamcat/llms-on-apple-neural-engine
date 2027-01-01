"""Write small matrix-product and convolution graphs, their inputs and the outputs predicted by rule.py. No device, no model."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from coreai_torch import TorchConverter

import rule

HERE = Path(__file__).resolve().parent


class Product(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


def save(name, module, inputs, a, b):
    out = HERE / 'assets' / name
    out.mkdir(parents=True, exist_ok=True)
    program = torch.export.export(module.eval().half(), tuple(inputs)).run_decompositions(torch.export.default_decompositions())
    names = [f'x{i}' for i in range(len(inputs))]
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    converter.add_exported_program(program, input_names=names, output_names=['y'])
    converter.to_coreai().save_asset(out / 'model.aimodel')
    for n, x in zip(names, inputs):
        x.numpy().tofile(out / f'{n}.raw')
    a, b = a.double().numpy(), b.double().numpy()
    shape = list(module(*inputs).shape)
    (a @ b).astype(np.float32).tofile(out / 'expected.f32')
    np.savez(out / 'predicted.npz', rule=rule.matmul(a, b).astype(np.float16), standard=rule.standard(a, b).astype(np.float16))
    (out / 'ASSET.json').write_text(json.dumps({
        'name': name, 'model': str(out / 'model.aimodel'), 'output_shape': shape,
        'inputs': [{'name': n, 'shape': list(x.shape), 'path': str(out / f'{n}.raw')} for n, x in zip(names, inputs)]}, indent=1))
    print(name, flush=True)


def main(seed):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randn(*shape, generator=g)
    half = lambda x: x.half().float()
    for n in (64, 512, 4096):
        p, v = half(torch.softmax(draw(32, n) * 1.5, -1)), half(draw(n, 64) * .5)
        save(f'attention-{n}', Product(), [p[None, None].half(), v[None, None].half()], p, v)
    a, b = half(draw(32, 256) * 2.0 ** -13), half(draw(256, 64) * 2.0 ** (-2 - 12 * torch.rand(256, 64, generator=g)))
    save('tiny', Product(), [a[None, None].half(), b[None, None].half()], a, b)
    w, x = half(draw(64, 512) * .0005), half(draw(512, 64))
    conv = torch.nn.Conv2d(512, 64, 1, bias=False)
    conv.weight = torch.nn.Parameter(w[:, :, None, None].clone(), requires_grad=False)
    save('convolution', conv, [x[None, :, None, :].half()], w, x)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
