"""Named document quantities derived from the export-layout blocks and the matched-graph prefill rates."""
from .evidence import BASE, CONTEXTS

LAYERS, PROMPT_WIDTH = 36, 64  # Qwen3-4B layers; tokens per prefill call in the complete-model runs


def span(values, places, unit=''):
    low, high = f'{min(values):.{places}f}', f'{max(values):.{places}f}'
    return (low if low == high else f'{low}–{high}') + unit


def quantities(data, g4a):
    from doc_claims import Quantity
    out = {}

    def add(key, value, en='', zh=None, source='runs.json'):
        out['layout.' + key] = Quantity(str(value), en, en if zh is None else zh, source if '/' in source else BASE + '/' + source)

    for (w, q), r in data['mlp'].items():
        add(f'mlp.{w}.{q}.batch-ms', f"{r['baseline_ms']:.2f}", 'ms')
        add(f'mlp.{w}.{q}.width-ms', f"{r['other_ms']:.2f}", 'ms')
        add(f'mlp.{w}.{q}.speed', f"{r['speed']:.2f}×")
        add(f'mlp.{w}.{q}.rounds', span(r['rounds'], 3, '×'))
    add('mlp.first.fp16.64.speed', f"{data['mlp_first']['fp16', 64]['speed']:.2f}×")
    add('mlp.64.speeds', span([data['mlp'][w, 64]['speed'] for w in ('fp16', 'w4')], 2, '×'))
    add('mlp.64.speeds-rounded', span([data['mlp'][w, 64]['speed'] for w in ('fp16', 'w4')], 1, '×'))
    add('mlp.8.speeds', span([data['mlp'][w, 8]['speed'] for w in ('fp16', 'w4')], 2, '×'))
    for q in (64, 8):
        for c in CONTEXTS:
            row, blocked = data['attention'][1, q, c, 'row'], data['attention'][1, q, c, 'blocked']
            add(f'attention.{q}.{c}.channel-ms', f"{row['baseline_ms']:.2f}", 'ms')
            add(f'attention.{q}.{c}.row-speed', f"{row['speed']:.2f}×")
            add(f'attention.{q}.{c}.blocked-speed', f"{blocked['speed']:.2f}×")
    for form in ('apple', 'row', 'blocked'):
        add(f'attention.16640.{form}-error', span([100 * data['error'][f'att-{form}-c16640-q{q}'] for q in (8, 64)], 1, '%'))
        add(f'attention.1280.{form}-error', span([100 * data['error'][f'att-{form}-c1280-q{q}'] for q in (8, 64)], 1, '%'))
    change = max(abs(data['attention'][2, q, c, f]['speed'] / data['attention'][1, q, c, f]['speed'] - 1)
                 for q in (8, 64) for c in CONTEXTS for f in ('row', 'blocked'))
    add('attention.second-session-change', f'{100 * change:.1f}%')
    add('timed-calls', f"{data['calls']:,}")
    add('blocks', data['blocks'])
    add('sessions', len(data['runs']))
    r = data['mlp']['fp16', 64]
    prefill = {p['context']: p for p in g4a['pairs'] if p['mode'] == 'prefill'}
    saved = r['baseline_ms'] - r['other_ms']
    add('mlp.saved-ms', f'{saved:.2f}', 'ms')
    add('model.saved-ms', f'{LAYERS * saved:.0f}', 'ms')
    for n in (1024, 16384):
        add(f'model.{n}.call-ms', f"{PROMPT_WIDTH / prefill[n]['ane']['rate'] * 1000:.0f}", 'ms',
            source='results/historical/g4a-qwen3-4b/requests.jsonl.gz')
    return out
