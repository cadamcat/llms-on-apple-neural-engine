"""Named document quantities derived from the product-rounding bundle."""
from .evidence import BASE, TEXTS

LAST = 8192  # first position of the longest-context band


def span(values, places, unit=''):
    low, high = f'{min(values):.{places}f}', f'{max(values):.{places}f}'
    return (low if low == high else f'{low}–{high}') + unit


def quantities(data):
    from doc_claims import Quantity
    out = {}

    def add(key, value, source):
        out['rounding.' + key] = Quantity(str(value), '', '', BASE + '/' + source)

    graphs = data['graphs']
    holds = lambda m: [n for n, g in graphs.items() if g['machines'][m]['match_rule'] == g['machines'][m]['outputs']]
    add('graphs', len(graphs), 'graphs.json')
    for m in ('m5', 'm1'):
        add(f'{m}.graphs', len(holds(m)), 'graphs.json')
        add(f'{m}.outputs', f"{sum(graphs[n]['machines'][m]['outputs'] for n in holds(m)):,}", 'graphs.json')
    standard = [100 * graphs[n]['machines']['m5']['match_standard'] / graphs[n]['machines']['m5']['outputs'] for n in holds('m5') if n != 'mag-0']
    add('standard.max', f'{max(standard):.0f}%', 'graphs.json')
    for m in ('m5', 'm1'):
        rows = [r for r in data['coreml'] if r['machine'] == m]
        add(f'coreml.{m}', sum(bool(r['ane_requests']) for r in rows), 'graphs.json')
    change = lambda t, k: 100 * (r := data['bands'][t, k, LAST])['top1_changed'] / r['positions']
    for t in TEXTS:
        for k in ('pv-std', 'pv-ane', 'pv-ane64'):
            add(f'change.{t}.{k}', f'{change(t, k):.2f}%', 'impact.json')
    for t in ('pride', 'code'):
        for k in ('all-std', 'all-ane', 'all-ane64'):
            add(f'change.{t}.{k}', f'{change(t, k):.2f}%', 'impact.json')
    add('change.ane', span([change(t, 'pv-ane') for t in TEXTS], 1, '%'), 'impact.json')
    add('change.ane64', span([change(t, 'pv-ane64') for t in TEXTS], 2, '%'), 'impact.json')
    add('nll.max', f"{max(abs(r['nll_minus_standard']) for (_, k, _), r in data['bands'].items() if 'ane' in k):.3f}", 'impact.json')
    errors = sorted(h['ane'] for h in data['heads'])
    add('heads', len(errors), 'impact.json')
    add('heads.median', f'{50 * (errors[len(errors) // 2 - 1] + errors[len(errors) // 2]):.2f}%', 'impact.json')
    add('heads.max', f'{100 * errors[-1]:.1f}%', 'impact.json')
    add('heads.standard-max', f"{100 * max(h['standard'] for h in data['heads']):.2f}%", 'impact.json')
    A = data['accuracy']
    worst = lambda m, keys, form, fix: max(100 * r['relative_l2'] for (mm, _, k, f, x), r in A.items() if (mm, k, f, x) == (m, keys, form, fix))
    for m in ('m5', 'm1'):
        for keys in (4096, 16384):
            for form in ('channel', 'row', 'blocked'):
                for fix in ('base', 'v64'):
                    add(f'error.{m}.{keys}.{form}.{fix}', f'{worst(m, keys, form, fix):.2f}%', 'accuracy.json')
    later = {fix: [100 * v for (_, _, x), v in data['later'].items() if x == fix] for fix in ('base', 'v64')}
    base = [worst('m5', k, f, 'base') for k in (4096, 16384) for f in ('channel', 'row', 'blocked')] + later['base']
    add('error.base', span(base, 0, '%'), 'accuracy.json')
    fixed = [worst(m, k, f, 'v64') for m in ('m5', 'm1') for k in (4096, 16384) for f in ('channel', 'row', 'blocked')] + later['v64']
    add('error.v64', f'{max(fixed):.1f}%', 'accuracy.json')
    add('error.max', f'{max(base):.0f}%', 'accuracy.json')
    for (keys, block, fix), value in data['later'].items():
        add(f'later.{keys}.{block}.{fix}', f'{100 * value:.1f}%', 'later.json')
    x, y = data['linear']['x'], data['linear']['y']
    add('linear.outputs', f'{len(y):,}', 'later.json')
    add('linear.error', f'{max(abs(a - b) for a, b in zip(x, y)):.2f}', 'later.json')
    add('error.last-layer.base', span([100 * r['relative_l2'] for (m, l, _, f, x), r in A.items() if (m, l, x) == ('m5', 27, 'base') and f != 'blocked'], 1, '%'), 'accuracy.json')
    for m in ('m5', 'm1'):
        add(f'speed.{m}.v64', span([100 * r['speed'] for k, r in data['fixes'].items() if k[0] == m and k[4] == 'v64'], 0, '%'), 'speed.json')
    add('speed.m5.p64.channel', span([100 * r['speed'] for k, r in data['fixes'].items() if k[0] == 'm5' and k[3:] == ('channel', 'p64')], 0, '%'), 'speed.json')
    for w in ('fp16', 'w4'):
        for q in (8, 64):
            add(f'm1.mlp.{w}.{q}', f"{data['forms']['mlp', w, q]['speed']:.2f}×", 'speed.json')
    for (form, keys, q), r in ((k, r) for k, r in data['forms'].items() if k[0] != 'mlp'):
        add(f'm1.attention.{form}.{keys}.{q}', f"{r['speed']:.2f}×", 'speed.json')
    c = data['codes'].values()
    add('codes.outputs', f"{sum(r['outputs'] for r in c):,}", 'codes.json')
    add('codes.old-fp16', f"{sum(r['old_fp16'] for r in c):,}", 'codes.json')
    add('codes.old-q8', sum(r['old_q8'] for r in c), 'codes.json')
    add('codes.new', sum(r['new_fp16'] + r['new_q8'] for r in c), 'codes.json')
    return out
