"""Import the product-rounding tests of two Macs, the scaling fix, the simulation and the four-bit recount; no device. Needs NumPy."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('import_g4a', HERE / 'import_g4a.py')
g4a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g4a)

GRID, M1, FIX, IMPACT, CODES = (Path('workplans') / n for n in (
    'ane-product-grid-20261222', 'ane-m1pro-20270101', 'ane-pv-scale-fix-20261222', 'ane-attention-impact-20261222', 'ane-q4-codes-20270101'))
VECTORS = ('single', 'soft-64', 'soft-512', 'soft-4096', 'mag-0', 'mag-6', 'mag-10', 'mag-14', 'swap', 'conv-w02', 'conv-w0005', 'tiny', 'shape', 'convsum')
REAL = tuple(f'real-{layer}-{kind}' for layer in (0, 9, 18, 27) for kind in ('worst', 'median'))
REQUEST = 'ANEProgramProcessRequestDirect() status=0x0'


def half(data, shape=None):
    x = np.frombuffer(data, '<f2')
    return x.reshape(shape) if shape else x


def fp16(x, away=True):
    a = np.abs(x)
    unit = np.ldexp(1.0, np.maximum(np.frexp(a)[1] - 1, -14) - 10)
    return np.sign(x) * (np.floor(a / unit + .5) if away else np.rint(a / unit)) * unit


def rule(a, b):
    """Every product to the nearest 2^-16, ties away; zero if the FP16 exponent fields sum below -16."""
    field = lambda x: np.where(x != 0, np.maximum(np.frexp(x)[1] - 1, -14), -10**6)
    fa, fb, out = field(a), field(b), np.empty((a.shape[0], b.shape[1]))
    for i in range(len(a)):
        z = a[i][:, None] * b * 65536
        z = np.sign(z) * np.floor(np.abs(z) + .5)
        z[fa[i][:, None] + fb < -16] = 0
        out[i] = z.sum(0)
    return fp16(out / 65536)


def counts(reader, run, machine):
    """ANE requests inside each graph's checked calls, recounted from the host's log."""
    import datetime
    rows = reader.json(run / 'controls.json')
    if machine == 'm1':
        anchor, times = int(reader.raw(run / 'anchor.txt')), []
        for line in reader.raw(run / 'unified.ndjson').decode(errors='replace').splitlines():
            if REQUEST in line and line.startswith('{'):
                stamp = datetime.datetime.strptime(json.loads(line)['timestamp'], '%Y-%m-%d %H:%M:%S.%f%z')
                times.append(int(stamp.timestamp() * 1e9) - anchor)
        found = {r['name']: sum(r['start_ns'] - 50e6 <= t <= r['end_ns'] + 50e6 for t in times) for r in rows}
    else:
        found = {c['arm']: c['ane_requests'] for c in reader.json(run / 'REPORT.json')['controls']}
    return {r['name']: {'calls': r['calls'], 'ane_requests': found[r['name']], 'repeat_identical': r['repeat_identical']} for r in rows}


def operands(reader, name):
    folder = GRID / 'assets' / name
    shapes = reader.json(folder / 'ASSET.json')['inputs']
    x = [half(reader.raw(folder / f'x{i}.raw'), s['shape']).squeeze() for i, s in enumerate(shapes)]
    if 'convsum' in name:
        return np.ones((64, 256), np.float16), x[0]
    if 'conv-w' in name:
        import io
        return np.load(io.BytesIO(reader.raw(GRID / f'weight-{name}.npy'))).astype(np.float16), x[0]
    return x


def extract(workspace, output):
    reader = g4a.Reader(workspace)
    writer = g4a.Writer(reader, output)
    (writer.output / 'vectors').mkdir()
    runs = {('m5', 't2'): (GRID / 'runs/t2', 'm5'), ('m5', 'real'): (GRID / 'runs/real', 'm5'), ('m1', 't2'): (M1 / 'runs/t2', 'm1')}
    evidence = {k: counts(reader, *v) for k, v in runs.items()}
    graphs = []
    for name in [f't2-{v}' for v in VECTORS] + list(REAL) + ['t2-mul', 't2-conv3']:
        simple = name.removeprefix('t2-')
        predicted = np.load(Path(workspace) / GRID / 'predicted' / f'{name}.npz')
        row = {'name': simple, 'machines': {}}
        for machine in ('m5', 'm1'):
            run = runs[machine, 't2' if machine == 'm1' or name.startswith('t2') else 'real'][0]
            raw = reader.raw(run / f'{name}.raw')
            y = half(raw)
            source = evidence[machine, 't2' if machine == 'm1' or name.startswith('t2') else 'real'][name]
            row['machines'][machine] = source | {
                'outputs': len(y), 'match_rule': int((predicted['r16'].ravel() == y).sum()),
                'match_standard': int(max((predicted[k].ravel() == y).sum() for k in ('s_even', 's_away')))}
            if simple in VECTORS:
                (writer.output / 'vectors' / f'{simple}.{machine}.gz').write_bytes(gzip.compress(raw, mtime=0))
        if simple in VECTORS:
            a, b = operands(reader, name)
            if not np.array_equal(rule(a.astype(float), b.astype(float)).ravel(), predicted['r16'].astype(float).ravel()):
                raise ValueError('frozen_prediction:' + simple)
            row |= {'a': list(a.shape), 'b': list(b.shape)}
            for key, x in (('a', a), ('b', b)):
                (writer.output / 'vectors' / f'{simple}.{key}.gz').write_bytes(gzip.compress(x.astype('<f2').tobytes(), mtime=0))
        graphs.append(row)
    first = counts(reader, GRID / 'runs/t1', 'm5')
    early = []
    for name in first:
        p = np.load(Path(workspace) / GRID / 'predicted' / f'{name}.npz')
        y = half(reader.raw(GRID / 'runs/t1' / f'{name}.raw'))
        early.append({'name': name.removeprefix('t1-'), 'outputs': len(y), 'match_first_rule': int((p['r16'].ravel() == y).sum())})
    coreml = []
    for machine, run in (('m5', 'm5-coreml'), ('m1', 'coreml')):
        for name, c in counts(reader, M1 / 'runs' / run, 'm1').items():
            p, y = np.load(Path(workspace) / M1 / 'coreml' / name / 'predicted.npz'), half(reader.raw(M1 / 'runs' / run / f'{name}.raw'))
            coreml.append({'machine': machine, 'name': name.removeprefix('ml-')} | c | {'outputs': len(y), 'match_rule': int((p['r2'].ravel() == y).sum())})
    writer.dump('graphs.json', {'second_round': graphs, 'first_round': early, 'coreml': coreml})

    qdq = []
    for machine, run in (('m5', 'm5-qdq'), ('m1', 'qdq')):
        for name, c in counts(reader, M1 / 'runs' / run, 'm1').items():
            values = np.unique(half(reader.raw(M1 / 'runs' / run / f'{name}.raw')))
            _, channels, scale, *rest = name.split('-')
            qdq.append({'machine': machine, 'channels': 2 * int(channels), 'output_scale': f'1/{scale[1:]}', 'clamped': 'clip' in rest,
                        'b': {'b1': 1.0, 'b05': 0.5}[rest[-1]], 'values': [float(v) for v in values]} | c)
    writer.dump('qdq.json', qdq)

    accuracy = []
    import io
    for length in (4096, 16384):
        for layer in (1, 9, 27):
            z = {k: v.astype(float) for k, v in np.load(io.BytesIO(reader.raw(FIX / f'real/l{layer}-n{length}.npz'))).items()}
            s = z['q'] @ np.repeat(z['k'], 2, 0).transpose(0, 2, 1) / 128 ** .5
            s[:, np.arange(length) > np.arange(length - 64, length)[:, None]] = -np.inf
            p = np.exp(s - s.max(-1, keepdims=True))
            exact = (p / p.sum(-1, keepdims=True)) @ np.repeat(z['v'], 2, 0)
            for machine, run in (('m5', FIX / f'runs/real-{length}'), ('m1', M1 / 'runs/fix')):
                control = counts(reader, run, machine)
                for form in ('channel', 'row', 'blocked'):
                    for fix in ('base', 'p64', 'v64'):
                        name = f'real-l{layer}-n{length}-{form}-{fix}'
                        if name not in control:
                            continue
                        y = half(reader.raw(run / f'{name}.raw')).astype(float).reshape(16, 128, 64).transpose(0, 2, 1)
                        heads = np.linalg.norm(y - exact, axis=(1, 2)) / np.linalg.norm(exact, axis=(1, 2))
                        accuracy.append({'machine': machine, 'layer': layer, 'keys': length, 'form': form, 'fix': fix,
                                         'relative_l2': float(np.linalg.norm(y - exact) / np.linalg.norm(exact)), 'worst_head': float(heads.max())} | control[name])
    writer.dump('accuracy.json', accuracy)

    speed = []
    for machine, run in (('m5', FIX / 'runs/speed-1'),) + tuple(('m1', M1 / 'runs' / n) for n in ('fix-4k', 'fix-16k', 'forms-mlp', 'forms-att')):
        config, control = reader.json(run / 'config.json'), counts(reader, run, machine)
        names = [a['name'] for a in config['arms']]
        speed.append({'machine': machine, 'name': run.name, 'discard_s': config['skip'], 'block_s': config['seconds'], 'arms': control,
                      'schedule': [names[i] for i in config['schedule']],
                      'blocks': [{k: b[k] for k in ('arm', 'start_ns', 'end_ns', 'calls')} for b in reader.json(run / 'blocks.json')]})
    crashed = reader.raw(M1 / 'runs/one-speed-c16640-q8-row-base/stderr.log').decode(errors='replace')
    if 'failed status=0xe00002bc' not in crashed or (Path(workspace) / M1 / 'runs/one-speed-c16640-q8-row-base/controls.json').exists():
        raise ValueError('row_form_failure')
    writer.dump('speed.json', {'runs': speed, 'not_timed': [
        {'machine': 'm5', 'graph': 'blocked p64, 16,640 keys', 'reason': 'ANE compile failed; no ANE request'},
        {'machine': 'm1', 'graph': 'row base and v64, 16,640 keys, 8 tokens per call', 'reason': 'the first ANE request fails with 0xe00002bc and the process aborts'}]})
    later = Path('workplans/upstream-blocked-sdpa-20270101')
    report = reader.json(later / 'runs/real/REPORT.json')['controls']
    linear = Path('workplans/coremltools-2625-20270101')
    requests = reader.raw(linear / 'run/log.txt').decode(errors='replace').count(REQUEST)
    row = next(r for r in reader.json(linear / 'run/controls.json') if r['name'] == 'linear-1024')
    writer.dump('later.json', {
        'blocked_after_745': [{'layer': 1, 'keys': int(r['arm'].split('-')[0][4:]), 'block_size': int(r['arm'].split('-')[1][1:]), 'fix': 'v64' if r['arm'].endswith('v64') else 'base',
                               'relative_l2': r['relative_l2'], 'calls': r['calls'], 'ane_requests': r['ane_requests']} for r in report],
        'linear_layer': {'inputs': 4096, 'weight': 1 / 4096, 'calls': row['calls'], 'ane_requests': requests,
                         'x': [float(v) for v in half(reader.raw(linear / 'assets/linear-1024/x.raw'), (1024, 4096))[:, 0]],
                         'y': [float(v) for v in half(reader.raw(linear / 'run/linear-1024.raw'))]}})
    writer.dump('impact.json', reader.json(IMPACT / 'impact.json'))
    writer.dump('codes.json', [reader.json(CODES / f'result-{m}.json') for m in ('e2b', 'qwen8b')])
    writer.dump('protocol.json', {
        'historical_import': True, 'dates': '2026-12-22 to 2027-01-01',
        'machines': {'m5': {'chip': 'Apple M5 Pro', 'memory_GiB': 48, 'macOS': '27.2.1 (26B131)'}, 'm1': {'chip': 'Apple M1 Pro', 'memory_GiB': 16, 'macOS': '27.3.1 (26C91)'}},
        'software': {'coreai-torch': '0.4.4; 0.4.1 for the QDQ graphs', 'coremltools': '9.0', 'coreai-models': '0e529316403111cc940ed376d979a4b72c9c9e0e'},
        'rule': 'product = 0 if the FP16 exponent fields of the operands sum below -16, subnormals counting as -14; otherwise nearest multiple of 2^-16, ties away; exact sum; nearest FP16, ties away',
        'later': 'blocked_after_745 uses coreai-models f18033e on the M5 Pro; linear_layer is the example of apple/coremltools #2625 through Core ML on the M5 Pro',
        'order': 'The rule and every predicted output were written before the second round ran on the M5 Pro and before any graph ran on the M1 Pro.',
        'simulation': 'Qwen3-0.6B with FP32 elsewhere; pv = only probabilities x values, all = every matrix product except the output head; std = exact sum rounded once to FP16; ane = the rule; 64 = probabilities multiplied by 64 first'})
    writer.dump('provenance.json', {'importer': 'results/historical/import_product_rounding.py', 'sources': sorted(reader.sources), 'transformations': [
        'Recompute each frozen prediction from the stored operands and refuse a difference; count matching outputs.',
        'Publish operands and outputs of the fourteen synthetic graphs; publish counts only for graphs with values from a model.',
        'Recount ANE requests from the host log for the M1 Pro and the Core ML and QDQ runs; the M5 Pro runs keep the count made when they ran.',
        'Recompute attention errors from saved outputs against FP64; drop inputs, outputs, logs, model paths and process IDs.']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    extract(args.workspace, args.output)
