"""Recompute the export-layout timings from the recorded blocks; standard library only."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
BASE = 'findings/ane-export-layout/repro/recorded'
CONTEXTS = (1280, 4352, 8448, 16640)
FORMS = ('apple', 'row', 'blocked')
LIMITS = {'mlp': 0.01, 'att': 0.1}


def check(run):
    """Outputs, placement and the recorded order; a graph that fails is never timed."""
    arms = {a['name']: a for a in run['arms']}
    for name, arm in arms.items():
        if not arm['repeat_identical']:
            raise ValueError('layout_repeat:' + name)
        if run['blocks'] and arm['ane_requests'] != arm['calls']:
            raise ValueError('layout_ane_requests:' + name)
        if run['blocks'] and not arm['relative_l2'] < LIMITS[name[:3]]:
            raise ValueError('layout_numeric:' + name)
    if [b['arm'] for b in run['blocks']] != run['schedule']:
        raise ValueError('layout_schedule:' + run['name'])
    end = 0
    for block in run['blocks']:
        seconds = (block['end_ns'] - block['start_ns']) / 1e9
        if block['start_ns'] < end + run['discard_s'] * 1e9 or not run['block_s'] <= seconds < run['block_s'] + 0.1:
            raise ValueError('layout_block_clock:' + run['name'])
        end = block['end_ns']


def groups(run):
    """Adjacent forward-then-backward groups of the schedule, one list of arm orders per group and round."""
    out, i, names = [], 0, run['schedule']
    size = 2 if names and names[0].startswith('mlp') else 3
    while i < len(names):
        part = names[i:i + 2 * size]
        if len(set(part)) != size or part != part[::-1]:
            raise ValueError('layout_order:' + run['name'])
        out.append(run['blocks'][i:i + 2 * size])
        i += 2 * size
    return out


def compare(run, baseline, other):
    """Milliseconds per call of each arm and the paired speed of every round."""
    ms = lambda b: (b['end_ns'] - b['start_ns']) / 1e6 / b['calls']
    rounds = [g for g in groups(run) if any(b['arm'] == baseline for b in g)]
    per = {n: [[ms(b) for b in g if b['arm'] == n] for g in rounds] for n in (baseline, other)}
    ratios = [sum(a) / sum(b) for a, b in zip(per[baseline], per[other], strict=True)]
    median = lambda n: statistics.median(v for g in per[n] for v in g)
    return {'baseline': baseline, 'other': other, 'baseline_ms': median(baseline), 'other_ms': median(other),
            'speed': statistics.median(ratios), 'rounds': ratios}


def derive(bundle=None):
    root = Path(bundle) if bundle else ROOT / BASE
    runs = {r['name']: r for r in json.loads((root / 'runs.json').read_text())}
    if list(runs) != ['attention-1', 'mlp-fp16-1', 'mlp-both-1', 'attention-long-1', 'attention-long-2']:
        raise ValueError('layout_runs')
    for run in runs.values():
        check(run)
    small = {a['name']: a for a in runs['attention-1']['arms']}
    if small['chain']['ane_requests'] or not runs['attention-1']['validation_messages']:
        raise ValueError('layout_chain_placement')
    if any(small[n]['ane_requests'] != small[n]['calls'] for n in ('sdpa-c256', 'sdpa-c4096')):
        raise ValueError('layout_ane_requests:sdpa')
    mlp = {(w, q): compare(runs['mlp-both-1'], f'mlp-{w}-batch-q{q}', f'mlp-{w}-width-q{q}') for w in ('fp16', 'w4') for q in (8, 64)}
    mlp_first = {('fp16', q): compare(runs['mlp-fp16-1'], f'mlp-fp16-batch-q{q}', f'mlp-fp16-width-q{q}') for q in (8, 64)}
    attention = {(name, q, c, f): compare(runs[f'attention-long-{name}'], f'att-apple-c{c}-q{q}', f'att-{f}-c{c}-q{q}')
                 for name in (1, 2) for q in (8, 64) for c in CONTEXTS for f in FORMS[1:]}
    error = {a['name']: a['relative_l2'] for r in runs.values() for a in r['arms']}
    return {'runs': runs, 'protocol': json.loads((root / 'protocol.json').read_text()), 'mlp': mlp, 'mlp_first': mlp_first,
            'attention': attention, 'error': error, 'blocks': sum(len(r['blocks']) for r in runs.values()),
            'calls': sum(b['calls'] for r in runs.values() for b in r['blocks'])}


def measurements(data):
    """Tables for the finding's MEASUREMENTS.md."""
    label = {'fp16': 'FP16', 'w4': '4-bit'}
    ms = lambda v: f'{v:.3f}'
    span = lambda v: f'{min(v):.3f}–{max(v):.3f}×' if len(v) > 1 else '—'
    lines = ['## MLP layout', '', 'Milliseconds per call are medians over blocks; speeds are paired within each round. [Conditions and limits](METHOD.md#test-conditions-and-limits).', '',
             '| Session | Weights | Tokens per call | Batch axis ms | Width axis ms | Width / batch speed | Rounds |', '|---|---|---:|---:|---:|---:|---|']
    for session, table in (('first', data['mlp_first']), ('second', data['mlp'])):
        for (w, q), r in table.items():
            lines.append(f"| {session} | {label[w]} | {q} | {ms(r['baseline_ms'])} | {ms(r['other_ms'])} | {r['speed']:.3f}× | {span(r['rounds'])} |")
    lines += ['', '## Attention forms', '', 'Speeds are against the channel-axis form. The second session has one round.', '',
              '| Session | Tokens per call | Keys | Channel-axis ms | Row ms | Row speed | Blocked ms | Blocked speed |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, session in ((1, 'first'), (2, 'second')):
        for q in (64, 8):
            for c in CONTEXTS:
                r, b = data['attention'][name, q, c, 'row'], data['attention'][name, q, c, 'blocked']
                lines.append(f"| {session} | {q} | {c:,} | {ms(r['baseline_ms'])} | {ms(r['other_ms'])} | {r['speed']:.3f}× | {ms(b['other_ms'])} | {b['speed']:.3f}× |")
    lines += ['', '## Relative L2 against the FP32 reference', '', '| Graph | Relative L2 |', '|---|---:|']
    lines += [f'| `{n}` | {v:.5f} |' for n, v in sorted(data['error'].items())]
    return '\n'.join(lines) + '\n'
