"""Recompute the product-rounding outputs, errors, timings and counts without a device."""
import argparse
import json
from pathlib import Path
import sys

from rounding.evidence import BASE, MACHINES, ROOT, SAMPLE, derive, halves


def every_output(root):
    """All published outputs, with NumPy and the rule as written for the reproduction."""
    import numpy as np
    sys.path.insert(0, str(ROOT / 'findings/ane-product-rounding/repro'))
    import rule
    total = 0
    for graph in json.loads((root / 'graphs.json').read_text())['second_round']:
        if 'a' not in graph:
            continue
        a, b = (np.array(halves(root / f"vectors/{graph['name']}.{k}.gz"), dtype=np.float64).reshape(graph[k]) for k in 'ab')
        expected = rule.matmul(a, b).ravel()
        for machine in MACHINES:
            y = np.array(halves(root / f"vectors/{graph['name']}.{machine}.gz"), dtype=np.float64)
            if not np.array_equal(y, expected):
                raise ValueError(f"rounding_output:{graph['name']}:{machine}")
            total += y.size
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle')
    parser.add_argument('--all', action='store_true', help='check every published output (needs NumPy)')
    args = parser.parse_args()
    data = derive(args.bundle)
    checked = f'{every_output(Path(args.bundle) if args.bundle else ROOT / BASE):,} outputs' if args.all else f'up to {SAMPLE} outputs per graph'
    print(f"Product rounding passed: {checked} recomputed on two Macs, {len(data['accuracy'])} attention errors, "
          f"{data['blocks']} timed blocks. No device execution.")
