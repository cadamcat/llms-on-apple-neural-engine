"""Export forms on ANE: MLP layout and attention form, milliseconds per call."""
from .canvas import Canvas, T_SMALL
from .g2 import panel, series
from layout.evidence import BASE, CONTEXTS, derive

FORMS = (('apple', 'slate', 'channel-axis softmax'), ('row', 'amber', 'row softmax'), ('blocked', 'teal', 'blocked'))


def forms(data):
    c = Canvas('One layer part, several exported forms',
               'Milliseconds per ANE call: an MLP with tokens on the batch or width axis, and attention in three forms over the number of keys.', 420)
    c.header('One layer part, several exported forms', 'Qwen3-4B sizes · M5 Pro Neural Engine through Core AI · random weights and inputs',
             'Milliseconds per call, lower is faster. Each part was timed alone, so the panels do not add up to a layer.')
    c.legend(40, 100, [('dot', 'slate', 'tokens on the batch axis'), ('dot', 'teal', 'tokens on the width axis')])
    points = []
    cells = [('fp16', 8, 'FP16 · 8'), ('fp16', 64, 'FP16 · 64'), ('w4', 8, '4-bit · 8'), ('w4', 64, '4-bit · 64')]
    centres = [(i + .5) / 4 for i in range(4)]
    x, y = panel(c, 75, 150, 260, 190, 'MLP', 2, [0, .5, 1, 1.5, 2], [(t, n) for t, (_, _, n) in zip(centres, cells)], 'Weights · tokens per call')
    for centre, (weights, width, _) in zip(centres, cells):
        row = data['mlp'][weights, width]
        for left, key, color in ((-23, 'baseline_ms', 'slate'), (1, 'other_ms', 'teal')):
            value = row[key]
            c.bar(x(centre) + left, y(value), 22, y(0) - y(value), color, radius=0)
            c.text(x(centre) + left + 11, y(value) - 5, f'{value:.2f}', T_SMALL, color, anchor='middle')
        points.append({'weights': weights, 'tokens_per_call': width, 'batch_ms': row['baseline_ms'], 'width_ms': row['other_ms']})
    c.legend(400, 100, [('line', color, name) for _, color, name in FORMS])
    ticks = [(i / 3, f'{n:,}') for i, n in enumerate(CONTEXTS)]
    for left, width, top, marks in ((400, 8, 6, [0, 2, 4, 6]), (660, 64, 16, [0, 4, 8, 12, 16])):
        x, y = panel(c, left, 150, 200, 190, f'Attention · {width} tokens per call', top, marks, ticks, 'Keys')
        for form, color, _ in FORMS:
            rows = [data['attention'][1, width, n, 'row' if form == 'apple' else form] for n in CONTEXTS]
            values = [r['baseline_ms' if form == 'apple' else 'other_ms'] for r in rows]
            series(c, [(x(i / 3), y(v)) for i, v in enumerate(values)], color, 2.2, dots=True)
            points += [{'form': form, 'tokens_per_call': width, 'keys': n, 'ms': v} for n, v in zip(CONTEXTS, values)]
    c.footnote(402, 'Keys are the four graph capacities of the complete-model runs, evenly spaced; the lines join measurements.')
    return c, points


def generate(repo, out):
    canvas, points = forms(derive())
    (out / 'export-forms.svg').write_text(canvas.finish())
    yield {'filename': 'export-forms.svg', 'sources': [BASE + '/runs.json'], 'points_or_scope': points,
           'generation': 'Shared standard-library Canvas; medians recomputed from the timed blocks.',
           'scope': 'Isolated MLP and attention graphs with random values on one M5 Pro; no complete layer or model.'}
