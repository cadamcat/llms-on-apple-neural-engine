"""Import the MLP-layout and attention-form timings into the finding's recorded evidence; no device."""
import argparse
import array
import importlib.util
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('import_g4a', HERE / 'import_g4a.py')
g4a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g4a)

BASE = 'workplans/qwen3-ane-layout-20261222'
RUNS = ('attention-1', 'mlp-fp16-1', 'mlp-both-1', 'attention-long-1', 'attention-long-2')
REQUEST = 'ANEProgramProcessRequestDirect() status=0x0'
VALIDATION = ('Parsing failed, invalid', 'Failed to validate')


def relative_l2(output, expected):
    values = [v for (v,) in struct.iter_unpack('<e', output)]
    reference = array.array('f', expected)
    if len(values) != len(reference):
        raise ValueError('output_size')
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(values, reference)) / sum(b * b for b in reference))


def requests(log):
    """Successful direct ANE requests grouped by pauses; every graph is followed by at least 0.4 s without calls."""
    times, messages = [], []
    for line in log.decode(errors='replace').splitlines():
        if line.startswith('{'):
            row = json.loads(line)
            if REQUEST in row.get('eventMessage', ''):
                times.append(row['machTimestamp'] * 125 / 3 / 1e9)
            messages += [m for m in VALIDATION if m in row.get('eventMessage', '')]
    groups = []
    for t in sorted(times):
        if groups and t - groups[-1][-1] < 0.3:
            groups[-1].append(t)
        else:
            groups.append([t])
    return [len(g) for g in groups], messages


def extract(workspace, output):
    reader = g4a.Reader(workspace)
    writer = g4a.Writer(reader, output)
    runs = []
    for name in RUNS:
        folder = Path(BASE) / 'runs' / name
        config, report = reader.json(folder / 'config.json'), reader.json(folder / 'REPORT.json')
        controls = reader.json(folder / 'controls.json')
        counts, messages = requests(reader.raw(folder / 'unified.ndjson'))
        recorded = [c['ane_requests'] for c in report['controls']]
        if counts != [n for n in recorded if n]:
            raise ValueError('ane_request_recount:' + name)
        arms = []
        for arm, control, row in zip(config['arms'], controls, report['controls'], strict=True):
            if not arm['name'] == control['name'] == row['arm']:
                raise ValueError('arm_order:' + name)
            error = relative_l2(reader.raw(folder / (arm['name'] + '.raw')), reader.raw(Path(BASE) / 'assets' / arm['name'] / 'expected.f32'))
            if not math.isclose(error, row['relative_l2'], rel_tol=1e-9):
                raise ValueError('relative_l2:' + arm['name'])
            arms.append({'name': arm['name'], 'input_shapes': [i['shape'] for i in arm['inputs']], 'output_shape': arm['output_shape'],
                         'calls': control['calls'], 'ane_requests': row['ane_requests'], 'relative_l2': error,
                         'repeat_identical': control['repeat_identical'], 'load_s': control['load_ns'] / 1e9})
        record = {'name': name, 'macOS_build': report['machine']['macOS'], 'load_average_start': report['machine']['load_average'],
                  'validation_messages': messages, 'arms': arms, 'discard_s': config['skip'], 'block_s': config['seconds'],
                  'schedule': [config['arms'][i]['name'] for i in config['schedule']], 'blocks': []}
        if config['schedule']:
            record['blocks'] = [{k: b[k] for k in ('arm', 'start_ns', 'end_ns', 'calls', 'p50_ns', 'p95_ns')} for b in reader.json(folder / 'blocks.json')]
        runs.append(record)
    writer.dump('runs.json', runs)
    writer.dump('protocol.json', {
        'historical_import': True, 'date': '2026-12-22', 'machine': {'chip': 'Apple M5 Pro', 'memory_GiB': 48},
        'software': {'macOS': '27.2.1 (26B131)', 'xcode': '27.0', 'coreai-core': '1.0.0', 'coreai-torch': '0.4.4', 'coreai-opt': '0.5.0', 'torch': '2.9.0'},
        'sources': {'coreai-models': '0e529316403111cc940ed376d979a4b72c9c9e0e', 'coreai-models with the older MLP': '7304c47e8fea8a2d650b33474c14fc9944bbe8f6',
                    'Anemone': '36b233315a2b9e9cf6fb1baf2b6de09b8d8ea6b3'},
        'forms': {'mlp batch': 'tokens on the convolution batch axis, coreai-models 7304c47', 'mlp width': 'tokens on the width axis, coreai-models 0e52931',
                  'attention apple': 'coreai-models SDPA, softmax on the channel axis; the same forward at both revisions',
                  'attention row': 'Anemone RowSDPA, last-axis softmax per key/value group', 'attention blocked': 'coreai-models BlockedSDPA at 0e52931, blocks of 8,192 keys'},
        'shapes': {'mlp': {'dim': 2560, 'hidden': 9728}, 'attention': {'heads': 32, 'key_value_heads': 8, 'head_dim': 128}},
        'values': 'Seeded random weights and inputs. The four-bit weights hold 16 values per 32 output channels, one k-means run shared by both layouts and widths. '
                  'Attention masks nothing, and keys and values are plain inputs, not a state.',
        'order': 'Within a group the arms run forward, then backward; the next round reverses both the groups and the arms.'})
    writer.dump('provenance.json', {'importer': 'results/historical/import_export_layout.py', 'sources': sorted(reader.sources), 'transformations': [
        'Recompute relative L2 from the saved outputs and the FP32 CPU references; omit both arrays.',
        'Recount successful direct ANE requests from the host-PID log, grouped by pauses between graphs, and refuse a count that differs from the record.',
        'Keep every timed block; drop model paths, process IDs and logs.',
        'Omit attention-long-place, a placement-only pass over the graphs that attention-long-1 loaded and checked again.']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    extract(args.workspace, args.output)
