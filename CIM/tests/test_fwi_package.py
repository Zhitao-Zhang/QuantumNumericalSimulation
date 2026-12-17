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

    def test_staged_step_uses_the_packaged_revision(self):
        import runpy
        import subprocess
        import sys
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"

            def build(command, cwd, check):
                for artifact in ("c2_small_driver", "build_info.txt"):
                    (cwd / artifact).touch()

            args = [str(CASE / "reproduce.py"), str(dest), "--build-only"]
            with patch.object(sys, "argv", args), patch.object(subprocess, "run", build):
                runpy.run_path(args[0], run_name="__main__")

            staged = dest / OPTIMIZER.relative_to(CASE)
            manifest = dest / "gpu_case_manifest.json"
            self.assertEqual(manifest.read_bytes(), (CASE / manifest.name).read_bytes())
            data = json.loads(manifest.read_text())
            data["simulator_commit"] = "a" * 40
            manifest.write_text(json.dumps(data))
            subprocess.run([sys.executable, "-c", """
import os
import numpy as np
from cim_fwi_step import binary_increment_qubo, choose_binary_cim_update

os.environ["CIM_DEVICE"] = "cpu"
args = binary_increment_qubo(np.ones(4), np.eye(4), 4.0)
_, meta = choose_binary_cim_update(*args, seed=17, timesteps=1, batch_size=2)
assert meta["cim_simulator_commit"] == "a" * 40, meta
"""], cwd=staged, check=True)
