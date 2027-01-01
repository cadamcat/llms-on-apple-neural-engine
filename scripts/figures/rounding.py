"""Rounding of products on ANE: attention error before and after scaling, and changed tokens over the prompt."""
from .canvas import Canvas, T_SMALL
from .g2 import panel, series
from rounding.evidence import BASE, TEXTS, derive

FORMS = (('channel', 'Channel axis'), ('row', 'Row'), ('blocked', 'Blocked'))
BANDS = ((0, '<1K'), (1024, '1–2K'), (2048, '2–4K'), (4096, '4–8K'), (8192, '8–16K'))


def chart(data):
    c = Canvas('What the rounding of products costs attention',
               'Left: error of the attention output at 16K for three forms, as they are and with values times 64. Right: share of next tokens changed by position, for five texts.', 400)
    c.header('What the rounding of products costs attention', 'Left: M5 Pro Neural Engine, real inputs, 16K tokens, worst of three layers · Right: simulation of Qwen3-0.6B',
             'Lower is better in both panels.')
    c.legend(40, 100, [('dot', 'slate', 'as it is'), ('dot', 'teal', 'values ×64')])
    points = []
    centres = [(i + .5) / 3 for i in range(3)]
    x, y = panel(c, 75, 150, 300, 180, 'Attention output error, %', 15, [0, 5, 10, 15], list(zip(centres, [n for _, n in FORMS])))
    for centre, (form, _) in zip(centres, FORMS):
        for left, fix, color in ((-29, 'base', 'slate'), (1, 'v64', 'teal')):
            value = max(100 * r['relative_l2'] for (m, _, k, f, s), r in data['accuracy'].items() if (m, k, f, s) == ('m5', 16384, form, fix))
            c.bar(x(centre) + left, y(value), 28, y(0) - y(value), color, radius=0)
            c.text(x(centre) + left + 14, y(value) - 5, f'{value:.1f}' if value >= 1 else f'{value:.2f}', T_SMALL, color, anchor='middle')
            points.append({'form': form, 'values': fix, 'error_percent': value})
    c.legend(470, 100, [('line', 'slate', "ANE's rule"), ('line', 'teal', 'probabilities ×64')])
    places = [(i / 4, label) for i, (_, label) in enumerate(BANDS)]
    x, y = panel(c, 480, 150, 360, 180, 'Next tokens changed, %, one line per text', 5, [0, 1, 2, 3, 4, 5], places, 'Position in the prompt')
    for arithmetic, color in (('pv-ane', 'slate'), ('pv-ane64', 'teal')):
        for text in TEXTS:
            rows = [data['bands'][text, arithmetic, start] for start, _ in BANDS]
            values = [100 * r['top1_changed'] / r['positions'] for r in rows]
            series(c, [(x(i / 4), y(v)) for i, v in enumerate(values)], color, 1.8, dots=True)
            points += [{'text': text, 'arithmetic': arithmetic, 'from': start, 'changed_percent': v} for (start, _), v in zip(BANDS, values)]
    c.footnote(388, 'Right: only probabilities × values use the rule; changes are against FP32. The technical documents end at 11.8K tokens.')
    return c, points


def generate(repo, out):
    canvas, points = chart(derive())
    (out / 'product-rounding.svg').write_text(canvas.finish())
    yield {'filename': 'product-rounding.svg', 'sources': [BASE + '/accuracy.json', BASE + '/impact.json'], 'points_or_scope': points,
           'generation': 'Shared standard-library Canvas; shares recomputed from counts.',
           'scope': 'Attention graphs on ANE with inputs from one model, and a GPU simulation of that model; not a complete model on ANE.'}
