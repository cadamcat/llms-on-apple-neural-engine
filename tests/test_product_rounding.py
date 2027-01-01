"""The product-rounding checks fail by name on changed outputs, placement, values or order."""
import gzip
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rounding.evidence import BASE, derive, dot


class ProductRounding(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.bundle = Path(temporary.name) / 'recorded'
        shutil.copytree(ROOT / BASE, self.bundle)

    def fails(self, name, file, edit):
        path = self.bundle / file
        value = json.loads(path.read_text())
        edit(value)
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, name):
            derive(self.bundle)

    def test_rule(self):
        step = 2.0 ** -16
        self.assertEqual(dot([2.0 ** -8], [1.5 * 2.0 ** -8]), 2 * step)        # tie, away from zero
        self.assertEqual(dot([-2.0 ** -8], [1.5 * 2.0 ** -8]), -2 * step)
        self.assertEqual(dot([1.75 * 2.0 ** -9], [1.75 * 2.0 ** -8]), 0)       # above a step, but the exponents sum to -17
        self.assertEqual(dot([1.75 * 2.0 ** -15], [1.75 * 2.0 ** -2]), 2 * step)  # a subnormal counts as -14
        self.assertEqual(dot([2.0 ** -9] * 1000, [2.0 ** -9] * 1000), 0)       # many small products are all lost
        self.assertEqual(dot([1.0, 1.0], [1.0, 2.0 ** -10]), 1 + 2.0 ** -10)

    def test_recorded(self):
        data = derive(self.bundle)
        self.assertEqual({m for g in data['graphs'].values() for m in g['machines']}, {'m5', 'm1'})

    def test_changed_output(self):
        path = self.bundle / 'vectors/soft-512.m1.gz'
        raw = bytearray(gzip.decompress(path.read_bytes()))
        raw[:2] = struct.pack('<e', struct.unpack('<e', raw[:2])[0] + 0.25)
        path.write_bytes(gzip.compress(bytes(raw)))
        with self.assertRaisesRegex(ValueError, 'rounding_output:soft-512:m1:0'):
            derive(self.bundle)

    def test_graph_off_ane(self):
        self.fails('rounding_placement:tiny:m1', 'graphs.json',
                   lambda g: next(r for r in g['second_round'] if r['name'] == 'tiny')['machines']['m1'].update(ane_requests=0))

    def test_real_attention_must_match(self):
        self.fails('rounding_match:real-9-worst:m5', 'graphs.json',
                   lambda g: next(r for r in g['second_round'] if r['name'] == 'real-9-worst')['machines']['m5'].update(match_rule=4095))

    def test_repaired_multiply_is_noticed(self):
        self.fails('rounding_qdq', 'qdq.json', lambda q: next(r for r in q if not r['clamped'] and r['output_scale'] == '1/2').update(values=[1.0]))

    def test_linear_layer_steps(self):
        self.fails('rounding_linear:512', 'later.json', lambda d: d['linear_layer']['y'].__setitem__(512, d['linear_layer']['x'][512] + 0.03))

    def test_dropped_block(self):
        self.fails('rounding_schedule:speed-1', 'speed.json', lambda s: s['runs'][0]['blocks'].pop())

    def test_wrong_four_bit_output(self):
        self.fails('rounding_codes:qwen8b', 'codes.json', lambda c: c[1]['total'].__setitem__(2, 1))


if __name__ == '__main__':
    unittest.main()
