from pathlib import Path
import json
import sys
import unittest

CASE = Path(__file__).resolve().parents[1] / 'CMAME_four_region_small_convergence_20261202'
sys.path.insert(0, str(CASE / 'research'))
from optimizer_helpers_v1 import stopping

CFG = json.loads((CASE / 'research/protocol.json').read_text())['settings']


class TestStopping(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertTrue(stopping(1000., 999.5, CFG)['converged'])
        self.assertFalse(stopping(1000., 999., CFG)['converged'])
        self.assertFalse(stopping(1000., 998., CFG)['converged'])

    def test_scale(self):
        for old in (1., 1e-12, 1e-23):
            self.assertTrue(stopping(old, old*.9995, CFG)['converged'])
            self.assertFalse(stopping(old, old*.5, CFG)['converged'])

    def test_unaccepted_or_invalid_objective(self):
        for pair in [(1.,1.), (1.,2.), (0.,0.), (1.,-1.), (float('nan'),0.)]:
            with self.assertRaises(RuntimeError):
                stopping(*pair, CFG)
