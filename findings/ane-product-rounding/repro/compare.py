"""compare.py RUN: ANE outputs of a run against the predictions written by export.py."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
run = HERE / 'runs' / sys.argv[1]
for row in json.loads((run / 'REPORT.json').read_text())['controls']:
    name = row['arm']
    y = np.fromfile(run / f'{name}.raw', '<f2')
    predicted = np.load(HERE / 'assets' / name / 'predicted.npz')
    rule, standard = (np.mean(predicted[k].ravel() == y) for k in ('rule', 'standard'))
    print(f"{name:16} ANE requests {row['ane_requests']} of {row['calls']}   equal to the rule {rule:.2%}   to ordinary FP16 {standard:.2%}")
