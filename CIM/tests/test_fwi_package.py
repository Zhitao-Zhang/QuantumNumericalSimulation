"""Check the shared simulator and frozen four-region run inputs."""
import hashlib
import json
from pathlib import Path
import unittest

CIM = Path(__file__).resolve().parents[1]
CASE = CIM.parent / "CMAME/validated_four_region_20261204"
OPTIMIZER = CASE / "CMAME_four_region_small_convergence_20261202/cim_outer_optimizer"


class FwiPackageTest(unittest.TestCase):
    def test_both_entry_points_share_one_simulator(self):
        self.assertTrue((CIM / "cimsim").samefile(OPTIMIZER / "cimsim"))

    def test_every_runtime_source_is_pinned(self):
        manifest = json.loads((CASE / "gpu_case_manifest.json").read_text())
        package = OPTIMIZER / "cimsim"
        actual = {
            str(path.relative_to(CASE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in package.rglob("*") if path.suffix in {".py", ".cu"}
        }
        pinned = {k: v for k, v in manifest["files"].items() if "/cimsim/" in k}
        self.assertEqual(actual, pinned)
