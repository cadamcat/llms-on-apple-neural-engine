"""Run one host session: load each arm, check output and Neural Engine requests, then time the arms in A B B A blocks.

run.py OUT --pairs a,b c,d,e [--rounds 5]   timing groups, each arm relative to the first; blocks run forward, then backward
run.py OUT --arms a b c                     placement and output check only
"""
import argparse, datetime, json, os, statistics as st, subprocess, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MARK = 'ANEProgramProcessRequestDirect() status=0x0'


def wait(path, child):
    while not path.exists():
        if child.poll() is not None:
            error = path.parent / 'error.json'
            raise SystemExit('host exited: ' + (error.read_text() if error.exists() else str(child.returncode)))
        time.sleep(.05)


p = argparse.ArgumentParser()
p.add_argument('out'); p.add_argument('--arms', nargs='*', default=[]); p.add_argument('--pairs', nargs='*', default=[])
p.add_argument('--rounds', type=int, default=5); p.add_argument('--skip', type=float, default=1); p.add_argument('--seconds', type=float, default=3); p.add_argument('--limit', type=float, default=0.01)
a = p.parse_args()
pairs = [x.split(',') for x in a.pairs]
names = a.arms + [n for pair in pairs for n in pair]
schedule = []
for r in range(a.rounds if pairs else 0):
    for group in (pairs if r % 2 == 0 else pairs[::-1]):
        group = group if r % 2 == 0 else group[::-1]
        schedule += [names.index(n) for n in group + group[::-1]]
out = HERE / 'runs' / a.out
out.mkdir(parents=True)
arms = [json.loads((HERE / 'assets' / n / 'ASSET.json').read_text()) for n in names]
(out / 'config.json').write_text(json.dumps({'arms': arms, 'controls': 20, 'skip': a.skip, 'seconds': a.seconds, 'schedule': schedule}))
machine = {'macOS': subprocess.run(['sw_vers', '-buildVersion'], capture_output=True, text=True).stdout.strip(), 'load_average': os.getloadavg()}
with (out / 'unified.ndjson').open('w') as log:
    child = subprocess.Popen([str(HERE / 'bin/layout-host'), str(out / 'config.json'), str(out)], env=dict(os.environ, OS_ACTIVITY_DT_MODE='YES'),
                             stdout=(out / 'stdout.log').open('w'), stderr=(out / 'stderr.log').open('w'))
    logger = None
    try:
        wait(out / 'ready.json', child)
        anchor = time.time_ns() - time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)
        logger = subprocess.Popen(['/usr/bin/log', 'stream', '--predicate', f'processIdentifier == {child.pid}', '--level', 'debug', '--style', 'ndjson'], stdout=log)
        time.sleep(1.5)
        (out / 'go').touch()
        wait(out / 'controls.json', child)
        time.sleep(1)
        logger.terminate(); logger.wait(); logger = None
        controls = json.loads((out / 'controls.json').read_text())
        requests, problems = [], []
        for line in (out / 'unified.ndjson').read_text(errors='replace').splitlines():
            if not line.startswith('{'):
                continue
            r = json.loads(line); m = r.get('eventMessage', '')
            t = int(datetime.datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S.%f%z').timestamp() * 1e9) - anchor if 'timestamp' in r else 0
            if MARK in m:
                requests.append(t)
            if any(s in m for s in ('ANE compilation failed', 'Falling back', 'Failed with status', 'Parsing failed, invalid', 'Failed to validate')):
                problems.append((t, m[:160]))
        result, ok = [], True
        for c, arm in zip(controls, arms):
            y = np.fromfile(out / (c['name'] + '.raw'), np.float16).astype(np.float64)
            e = np.fromfile(HERE / 'assets' / c['name'] / 'expected.f32', np.float32).astype(np.float64)
            row = {'arm': c['name'], 'load_s': c['load_ns'] / 1e9, 'ane_requests': sum(c['start_ns'] - 50e6 <= t <= c['end_ns'] + 50e6 for t in requests),
                   'calls': c['calls'], 'relative_l2': float(np.linalg.norm(y - e) / np.linalg.norm(e)), 'repeat_identical': c['repeat_identical'],
                   'control_ms_per_call': (c['end_ns'] - c['start_ns']) / 1e6 / c['calls']}
            row['on_ane'] = row['ane_requests'] >= row['calls']
            ok &= row['on_ane'] and row['relative_l2'] < a.limit
            result.append(row); print(json.dumps(row), flush=True)
        report = {'machine': machine, 'controls': result, 'log_problems': problems[:20], 'log_problem_count': len(problems)}
        print('log problems', len(problems), problems[:3])
        if schedule:
            if not ok:
                print('controls failed: not timed'); child.kill()
            else:
                (out / 'bench').touch(); wait(out / 'blocks.json', child)
                blocks = json.loads((out / 'blocks.json').read_text())
                ms = [(b['arm'], (b['end_ns'] - b['start_ns']) / 1e6 / b['calls']) for b in blocks]
                report['pairs'] = []
                for x, y in ((group[0], n) for group in pairs for n in group[1:]):
                    v = {n: [t for k, t in ms if k == n] for n in (x, y)}
                    ratios = [(v[x][i] + v[x][i + 1]) / (v[y][i] + v[y][i + 1]) for i in range(0, len(v[x]), 2)]
                    row = {'a': x, 'b': y, 'a_ms': st.median(v[x]), 'b_ms': st.median(v[y]), 'speed_b_over_a': st.median(ratios), 'per_round': ratios}
                    report['pairs'].append(row); print(json.dumps(row))
        report['machine']['load_average_end'] = os.getloadavg()
        (out / 'REPORT.json').write_text(json.dumps(report, indent=1))
    finally:
        if logger:
            logger.terminate()
        if child.poll() is None:
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill()
