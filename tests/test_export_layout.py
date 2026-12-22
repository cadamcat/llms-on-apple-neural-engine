"""The export-layout checks fail by name on changed placement, outputs, order or clocks."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from layout.evidence import BASE, derive


class ExportLayout(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.bundle = Path(temporary.name) / 'recorded'
        shutil.copytree(ROOT / BASE, self.bundle)

    def fails(self, name, edit):
        path = self.bundle / 'runs.json'
        runs = json.loads(path.read_text())
        edit({r['name']: r for r in runs})
        path.write_text(json.dumps(runs))
        with self.assertRaisesRegex(ValueError, name):
            derive(self.bundle)

    def test_recorded(self):
        data = derive(self.bundle)
        # The second session's blocks give both arms of a round; a ratio never mixes rounds or sessions.
        self.assertEqual([len(r['rounds']) for r in data['mlp'].values()], [4] * 4)
        self.assertEqual([len(r['rounds']) for r in data['mlp_first'].values()], [5] * 2)

    def test_missing_request(self):
        self.fails('layout_ane_requests:mlp-w4-width-q64', lambda r: r['mlp-both-1']['arms'][1].update(ane_requests=19))

    def test_chain_reaching_ane(self):
        self.fails('layout_chain_placement', lambda r: r['attention-1']['arms'][0].update(ane_requests=20))

    def test_wrong_output(self):
        self.fails('layout_numeric:att-blocked-c1280-q64', lambda r: r['attention-long-1']['arms'][2].update(relative_l2=0.2))

    def test_unstable_output(self):
        self.fails('layout_repeat:mlp-fp16-batch-q8', lambda r: r['mlp-fp16-1']['arms'][0].update(repeat_identical=False))

    def test_dropped_block(self):
        self.fails('layout_schedule:mlp-both-1', lambda r: r['mlp-both-1']['blocks'].pop())

    def test_unbalanced_order(self):
        def edit(runs):
            run = runs['mlp-both-1']
            run['schedule'][0], run['schedule'][1] = run['schedule'][1], run['schedule'][0]
            run['blocks'][0]['arm'], run['blocks'][1]['arm'] = run['blocks'][1]['arm'], run['blocks'][0]['arm']
        self.fails('layout_order:mlp-both-1', edit)

    def test_overlapping_blocks(self):
        def edit(runs):
            blocks = runs['attention-long-1']['blocks']
            blocks[1]['start_ns'] = blocks[0]['end_ns']
        self.fails('layout_block_clock:attention-long-1', edit)


if __name__ == '__main__':
    unittest.main()
