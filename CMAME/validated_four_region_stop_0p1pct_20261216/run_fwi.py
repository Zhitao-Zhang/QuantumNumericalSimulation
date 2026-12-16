"""Run the 50 Hz four-region case with one common objective reduction criterion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FEM = ROOT / "CMAME_four_region_small_fwi_20261130"
CONV = ROOT / "CMAME_four_region_small_convergence_20261202"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimizer", choices=["bfgs", "cim-cpu", "cim-gpu"])
    parser.add_argument("output", type=Path, help="new result directory")
    args = parser.parse_args()
    observation = FEM / "output/small_true_v2"
    protocol = json.loads((CONV / "research/protocol.json").read_text())
    digest = hashlib.sha256((observation / "S/seismograms.csv").read_bytes()).hexdigest()
    if digest != protocol["observation_sha256"]:
        parser.error("frozen observation SHA mismatch")
    if args.output.exists():
        parser.error("choose a new output directory")
    if not (FEM / "c2_small_driver").is_file() or not (FEM / "build_info.txt").is_file():
        subprocess.run(["bash", "build_small.sh"], cwd=FEM, check=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.optimizer == "bfgs":
        command = [CONV / "verify_bfgs_uncached.py", observation, args.output]
    else:
        import torch
        device = "cuda" if args.optimizer == "cim-gpu" else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        os.environ["CIM_DEVICE"] = device
        command = [CONV / "cim_outer_optimizer/run_cim_recovery.py", args.output]
    subprocess.run([sys.executable, *command], check=True)


if __name__ == "__main__":
    main()
