"""Mutate disposable document copies to exercise numeric-reference failures."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from doc_claims import DOCUMENTS, check_document, contains_number, quantities
from g2.evidence import derive


SERVICE = 'findings/w4a16-service-tradeoffs/README.md'


class DocumentClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = quantities(ROOT, derive())

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in DOCUMENTS:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, self.root / name)

    def edit(self, old, new, name=SERVICE):
        path = self.root / name
        body = path.read_text()
        self.assertIn(old, body)
        path.write_text(body.replace(old, new, 1))

    def check(self, name=SERVICE):
        # Each claim family has its own inventory of required locations.
        body=re.sub(r'<!-- claim:(?!g2\.|arithmetic\.)[^>]+-->.*?<!-- /claim -->', '',
                    (self.root / name).read_text(), flags=re.DOTALL)
        language, required = DOCUMENTS[name]
        return check_document(body, self.catalog, language, required=required, name=name)

    def test_sources_exist_and_documents_match(self):
        for quantity in self.catalog.values():
            self.assertTrue((ROOT / quantity.source.split(':', 1)[0]).is_file(), quantity.source)
        for name in DOCUMENTS:
            self.assertEqual(self.check(name), [])

    def test_wrong_summary_fails_cli_with_correct_repeat_elsewhere(self):
        marker = '<!-- claim:g2.service-share@summary-service-share -->'
        correct = self.catalog['g2.service-share'].display('en')
        self.edit(marker + correct, marker + '0.999×')
        # The later service paragraph still satisfies a mere presence check.
        self.assertTrue(contains_number((self.root / SERVICE).read_text(), correct))
        edited = (self.root / SERVICE).read_text()
        for name in ('scripts', 'results', 'docs', 'articles', 'findings', 'workarounds'):
            shutil.copytree(ROOT / name, self.root / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        (self.root / SERVICE).write_text(edited)
        result = subprocess.run([sys.executable, '-B', str(self.root / 'scripts/summarize.py')],
                                cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('g2.service-share@summary-service-share: expected', result.stderr)

    def test_chinese_ratio_may_use_bei_but_not_another_value(self):
        from doc_claims import Quantity, check_document
        catalog = {'x.speed': Quantity('2.03×', '', '', 'record')}
        body = '<!-- claim:x.speed@x-001 -->{}<!-- /claim -->'
        run = lambda text, language: check_document(body.format(text), catalog, language,
                                                    required={'x-001': 'x.speed'}, name='page')
        self.assertEqual(run('2.03 倍', 'zh'), [])
        self.assertIn('x.speed@x-001', ' '.join(run('2.30 倍', 'zh')))
        self.assertIn('x.speed@x-001', ' '.join(run('2.03 倍', 'en')))

    def test_wrong_unit_fails_at_its_location(self):
        value = self.catalog['g2.ane-rate'].display('en')
        self.edit(value + '<!-- /claim -->', value.replace('positions/s', 'requests/s') + '<!-- /claim -->')
        self.assertTrue(any('g2.ane-rate@ane-rate: expected' in error for error in self.check()))

    def test_short_count_cannot_hide_in_a_larger_number(self):
        marker = '<!-- claim:arithmetic.q8-summary@arithmetic-card -->'
        value = self.catalog['arithmetic.q8-summary'].display('en')
        self.edit(marker + value, marker + '1' + value, 'README.md')
        self.assertTrue(any('arithmetic.q8-summary@arithmetic-card: expected' in error for error in self.check('README.md')))
        for body in ('113', '13.50', '1,313', 'Q13', '13%', '13e2', '<!-- 13 -->'):
            self.assertFalse(contains_number(body, '13'), body)
        for body in ('13 outputs', '13.', '13, with more before QDQ'):
            self.assertTrue(contains_number(body, '13'), body)

    def test_deleting_a_reference_is_reported_by_name(self):
        marker = '<!-- claim:g2.ane-share@summary-share -->'
        value = self.catalog['g2.ane-share'].display('en')
        self.edit(marker + value + '<!-- /claim -->', value)
        self.assertIn(SERVICE + ': missing claim g2.ane-share@summary-share', self.check())

    def test_duplicate_location_or_changed_source_is_rejected(self):
        self.edit('g2.service-share@service-share', 'g2.service-share@summary-service-share')
        self.assertTrue(any('duplicate claim location summary-service-share' in error for error in self.check()))
        self.edit('g2.ane-rate@ane-rate', 'g2.gpu-rate@ane-rate')
        self.assertTrue(any('unknown or changed claim g2.gpu-rate@ane-rate' in error for error in self.check()))

    def test_malformed_and_unclosed_markers_are_rejected(self):
        self.edit('claim:g2.ane-share@summary-share', 'claim:g2.ane-share')
        self.assertIn(SERVICE + ': malformed claim marker', self.check())
        path = self.root / SERVICE
        path.write_text(path.read_text() + '\n<!-- claim:g2.ane-share@summary-share -->')
        self.assertIn(SERVICE + ': unclosed claim g2.ane-share@summary-share', self.check())

    def test_rewording_and_reordering_do_not_pin_the_sentence(self):
        path = self.root / SERVICE
        body = path.read_text()
        marker = '<!-- claim:g2.ane-share@summary-share -->'
        value = self.catalog['g2.ane-share'].display('en')
        reference = marker + value + '<!-- /claim -->'
        body = body.replace(reference, '', 1)
        path.write_text('A rewritten introduction: ' + reference + '\n' + body)
        self.assertEqual(self.check(), [])


if __name__ == '__main__':
    unittest.main()
