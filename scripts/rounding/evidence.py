"""Recheck the product-rounding rule and the numbers built on it from the recorded bundle; standard library only."""
import array
import gzip
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = 'findings/ane-product-rounding/repro/recorded'
MACHINES = ('m5', 'm1')
TEXTS = ('honglou', 'moby', 'pride', 'docs', 'code')
SAMPLE = 96  # outputs recomputed per graph and machine; verify_product_rounding.py --all does every one


def halves(path):
    """FP16 values as floats, through the struct-compatible half format of memoryview."""
    data = gzip.decompress(path.read_bytes())
    if sys.byteorder != 'little':
        swapped = array.array('H', data)
        swapped.byteswap()
        data = swapped.tobytes()
    return memoryview(data).cast('e')


def field(x):
    """The exponent as FP16 stores it: subnormals share the lowest one, -14."""
    return max(math.frexp(x)[1] - 1, -14)


def to_fp16(x):
    """Nearest FP16, ties away from zero."""
    if x == 0:
        return 0.0
    unit = math.ldexp(1.0, field(x) - 10)
    return math.copysign(math.floor(abs(x) / unit + .5) * unit, x)


def dot(a, b):
    """One output of a matrix product under the rule; a and b are FP16 values."""
    total = 0
    for x, y in zip(a, b, strict=True):
        if x and y and field(x) + field(y) >= -16:
            z = x * y * 65536
            total += math.copysign(math.floor(abs(z) + .5), z)
    return to_fp16(total / 65536)


def check_vectors(root, graph):
    (rows, n), (_, columns) = graph['a'], graph['b']
    name = graph['name']
    a, b = halves(root / f'vectors/{name}.a.gz'), halves(root / f'vectors/{name}.b.gz')
    outputs = {m: halves(root / f'vectors/{name}.{m}.gz') for m in MACHINES}
    size = rows * columns
    if len(a) != rows * n or len(b) != n * columns or any(len(y) != size for y in outputs.values()):
        raise ValueError('rounding_shape:' + name)
    for k in range(min(SAMPLE, size)):
        index = k * size // min(SAMPLE, size)
        i, j = divmod(index, columns)
        value = dot(a[i * n:(i + 1) * n], b[j::columns])
        for machine, y in outputs.items():
            if y[index] != value:
                raise ValueError(f'rounding_output:{name}:{machine}:{index}')


def compare(run, base, other):
    ms = {}
    for block in run['blocks']:
        ms.setdefault(block['arm'], []).append((block['end_ns'] - block['start_ns']) / 1e6 / block['calls'])
    pairs = [(ms[base][i] + ms[base][i + 1]) / (ms[other][i] + ms[other][i + 1]) for i in range(0, len(ms[base]), 2)]
    return {'base_ms': statistics.median(ms[base]), 'other_ms': statistics.median(ms[other]), 'speed': statistics.median(pairs), 'rounds': pairs}


def derive(bundle=None):
    root = Path(bundle) if bundle else ROOT / BASE
    load = lambda name: json.loads((root / name).read_text())
    graphs = load('graphs.json')
    table = {g['name']: g for g in graphs['second_round']}
    for name, g in table.items():
        for machine, row in g['machines'].items():
            if row['ane_requests'] != row['calls'] or not row['repeat_identical']:
                raise ValueError(f'rounding_placement:{name}:{machine}')
            holds = row['match_rule'] == row['outputs']
            if holds != (name not in ('mul',) and (name, machine) != ('conv3', 'm5')):
                raise ValueError(f'rounding_match:{name}:{machine}')
        if 'a' in g:
            check_vectors(root, g)
    for row in graphs['coreml']:
        if row['ane_requests'] and not (row['ane_requests'] == row['calls'] and row['match_rule'] == row['outputs']):
            raise ValueError(f"rounding_coreml:{row['name']}:{row['machine']}")
    qdq = load('qdq.json')
    for row in qdq:
        factor = 1 if row['clamped'] else 16 / int(row['output_scale'][2:])
        if row['ane_requests'] != row['calls'] or row['values'] != [row['b'] * factor]:
            raise ValueError(f"rounding_qdq:{row['machine']}:{row['output_scale']}")
    accuracy = {(r['machine'], r['layer'], r['keys'], r['form'], r['fix']): r for r in load('accuracy.json')}
    speed = load('speed.json')
    fixes, forms = {}, {}
    for run in speed['runs']:
        if [b['arm'] for b in run['blocks']] != run['schedule']:
            raise ValueError('rounding_schedule:' + run['name'])
        for arm, row in run['arms'].items():
            if row['ane_requests'] < row['calls']:
                raise ValueError(f"rounding_timed_placement:{run['machine']}:{arm}")
        for arm in run['arms']:
            if arm.startswith('speed') and not arm.endswith('-base'):
                _, keys, tokens, form, fix = arm.split('-')
                fixes[run['machine'], int(keys[1:]), int(tokens[1:]), form, fix] = compare(run, arm.rsplit('-', 1)[0] + '-base', arm)
            elif 'width' in arm:
                _, weights, _, tokens = arm.split('-')
                forms['mlp', weights, int(tokens[1:])] = compare(run, arm.replace('width', 'batch'), arm)
            elif arm.startswith(('att-row', 'att-blocked')):
                _, form, keys, tokens = arm.split('-')
                forms[form, int(keys[1:]), int(tokens[1:])] = compare(run, f'att-apple-{keys}-{tokens}', arm)
    later = load('later.json')
    if any(r['ane_requests'] != r['calls'] for r in [*later['blocked_after_745'], later['linear_layer']]):
        raise ValueError('rounding_placement:later')
    linear = later['linear_layer']
    for i, (x, y) in enumerate(zip(linear['x'], linear['y'], strict=True)):
        if i % 16 == 0 and dot([x] * linear['inputs'], [linear['weight']] * linear['inputs']) != y:
            raise ValueError(f'rounding_linear:{i}')
    impact = load('impact.json')
    bands = {(r['text'], r['arithmetic'], r['from']): r for r in impact['bands']}
    codes = {r['model']: dict(zip(('outputs', 'old_fp16', 'new_fp16', 'old_q8', 'new_q8'), r['total'], strict=True)) for r in load('codes.json')}
    for model, r in codes.items():
        if r['new_fp16'] or r['new_q8']:
            raise ValueError('rounding_codes:' + model)
    return {'graphs': table, 'first': graphs['first_round'], 'coreml': graphs['coreml'], 'qdq': qdq, 'accuracy': accuracy, 'fixes': fixes, 'forms': forms,
            'not_timed': speed['not_timed'], 'bands': bands, 'heads': impact['heads'], 'codes': codes, 'protocol': load('protocol.json'),
            'later': {(r['keys'], r['block_size'], r['fix']): r['relative_l2'] for r in later['blocked_after_745']}, 'linear': linear,
            'blocks': sum(len(r['blocks']) for r in speed['runs'])}


def measurements(data):
    """Tables for the finding's MEASUREMENTS.md."""
    share = lambda a, b: f'{a / b:.4f}' if a < b else 'all'
    out = ['## Graphs checked against the rule', '', 'Share of outputs equal bit for bit. *Standard* sums exactly and rounds once to FP16. [Conditions](METHOD.md#test-conditions-and-limits).', '',
           '| Graph | Outputs | M5 Pro, rule | M5 Pro, standard | M1 Pro, rule | M1 Pro, standard |', '|---|---:|---:|---:|---:|---:|']
    for name, g in data['graphs'].items():
        m = g['machines']
        out.append(f"| `{name}` | {m['m5']['outputs']:,} | " + ' | '.join(share(m[k][v], m[k]['outputs']) for k in MACHINES for v in ('match_rule', 'match_standard')) + ' |')
    out += ['', '## Core ML', '', '| Machine | Graph | Outputs | ANE requests | Equal to the rule |', '|---|---|---:|---:|---:|']
    for r in data['coreml']:
        out.append(f"| {r['machine'].upper()} Pro | `{r['name']}` | {r['outputs']:,} | {r['ane_requests']} of {r['calls']} | {share(r['match_rule'], r['outputs']) if r['ane_requests'] else 'ran on the CPU'} |")
    out += ['', '## Attention error with real inputs', '', 'Relative L2 of the whole attention output against FP64, in percent; the worst head in brackets.', '',
            '| Layer | Keys | Form | M5 as is | M5 P ×64 | M5 V ×64 | M1 as is | M1 V ×64 |', '|---:|---:|---|---:|---:|---:|---:|---:|']
    cell = lambda r: '—' if r is None else f"{100 * r['relative_l2']:.3f} ({100 * r['worst_head']:.1f})" + ('' if r['ane_requests'] else ' not on ANE')
    for keys in (4096, 16384):
        for layer in (1, 9, 27):
            for form in ('channel', 'row', 'blocked'):
                g = lambda m, f: cell(data['accuracy'].get((m, layer, keys, form, f)))
                out.append(f"| {layer} | {keys:,} | {form} | {g('m5', 'base')} | {g('m5', 'p64')} | {g('m5', 'v64')} | {g('m1', 'base')} | {g('m1', 'v64')} |")
    out += ['', '## Speed of the scaled versions', '', 'Against the same form as it is; median of three rounds and their range.', '',
            '| Machine | Keys | Tokens per call | Form | Scaled | As is ms | Scaled ms | Speed | Rounds |', '|---|---:|---:|---|---|---:|---:|---:|---|']
    for (m, keys, tokens, form, fix), r in data['fixes'].items():
        out.append(f"| {m.upper()} Pro | {keys:,} | {tokens} | {form} | {fix[0].upper()} ×64 | {r['base_ms']:.3f} | {r['other_ms']:.3f} | {r['speed']:.3f}× | {min(r['rounds']):.3f}–{max(r['rounds']):.3f}× |")
    out += ['', 'Not timed:', ''] + [f"- {r['machine'].upper()} Pro, {r['graph']}: {r['reason']}." for r in data['not_timed']]
    out += ['', '## Export forms on the M1 Pro', '', 'The MLP compares tokens on the width axis with the batch axis; attention forms are against the channel-axis form.', '',
            '| Part | Case | Baseline ms | This form ms | Speed | Rounds |', '|---|---|---:|---:|---:|---|']
    for key, r in data['forms'].items():
        part, case = ('MLP', f"{'FP16' if key[1] == 'fp16' else '4-bit'}, {key[2]} tokens") if key[0] == 'mlp' else (f'Attention, {key[0]}', f'{key[1]:,} keys, {key[2]} tokens')
        out.append(f"| {part} | {case} | {r['base_ms']:.3f} | {r['other_ms']:.3f} | {r['speed']:.3f}× | {min(r['rounds']):.3f}–{max(r['rounds']):.3f}× |")
    out += ['', '## Simulated effect on Qwen3-0.6B', '', 'Changed next tokens against FP32, mean KL from FP32, and NLL against standard FP16 in the same products.', '',
            '| Text | Products | Arithmetic | Positions | Next token changed | KL | NLL change |', '|---|---|---|---|---:|---:|---:|']
    label = {'std': 'standard FP16', 'ane': 'ANE rule', 'ane64': 'ANE rule, P ×64'}
    for (text, kind, start), r in data['bands'].items():
        scope, arithmetic = kind.split('-')
        out.append(f"| {text} | {'P @ V' if scope == 'pv' else 'all'} | {label[arithmetic]} | {start:,}–{r['to']:,} | {100 * r['top1_changed'] / r['positions']:.2f}% | {r['kl_mean']:.1e} | {r['nll_minus_standard']:+.4f} |")
    return '\n'.join(out) + '\n'
