"""Run with PYTHONPATH=. and pass the original cimsim package directory as argv[1]."""
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import cimsim
from benchmark.instances import load_instance, random_ising


def reference_package(path):
    spec = importlib.util.spec_from_file_location(
        "cim_reference", path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def measure(solver, matrix, batch, steps, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = solver(matrix, batch_size=batch, num_timesteps=steps,
                    device="cuda", save_trajectories=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    spins = result.all_best_spins.astype(np.float64)
    assert np.all(np.abs(spins) == 1)
    expected = -0.5 * ((spins @ matrix) * spins).sum(1)
    np.testing.assert_allclose(expected, result.all_best_energies, rtol=2e-5, atol=0.005)
    np.testing.assert_allclose(expected.min(), result.best_energy, rtol=2e-5, atol=0.005)
    return elapsed, result


def main():
    original = reference_package(Path(sys.argv[1]).resolve())
    assert "PRO 5000" in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision() == "highest"
    root = Path(cimsim.__file__).parent
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          cuda=torch.version.cuda, precision=torch.get_float32_matmul_precision(),
                          files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(root.iterdir())
                                 if p.suffix in (".py", ".cu") and not p.name.startswith(".")},
                          smi=subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used",
                                                       "--format=csv"], text=True))), flush=True)
    for name, batches in [("random_N1000_d010", [64, 1, 10]), ("dense_seed600", [64]),
                          ("maxcut_N100_d050", [1, 10])]:
        for batch in batches:
            for kind, steps in [("ahc", 10), ("cac", 200)]:
                n = 100 if name.startswith("maxcut") else 1000
                calls = {"original": getattr(original, "solve_" + kind),
                         "optimized": getattr(cimsim, "solve_" + kind)}
                samples = {key: [] for key in calls}
                quality = []
                for repeat in range(-1, 9):
                    matrix = (random_ising(n, 1, 600) if name == "dense_seed600"
                              else load_instance(name)[0])
                    pair = {}
                    for key in (list(calls) if repeat % 2 else reversed(calls)):
                        seconds, result = measure(calls[key], matrix, batch, steps, 2026 + repeat)
                        pair[key] = result
                        if repeat >= 0:
                            samples[key].append(seconds)
                        elif key == "optimized":
                            first_call = seconds
                    if repeat >= 0:
                        ref, new = pair["original"], pair["optimized"]
                        quality.append(dict(equal_spins=float((ref.all_best_spins == new.all_best_spins).mean()),
                                            reference_energy=ref.best_energy, optimized_energy=new.best_energy))
                pointwise = (21*batch*n + 2*batch + 2 if kind == "ahc" else 19*batch*n + 6*batch + 2)
                flop = 200 * (4*batch*n*n + pointwise)
                median = statistics.median(samples["optimized"])
                print(json.dumps(dict(instance=name, algorithm=kind, n=n, batch=batch, ticks=200,
                                      samples=samples, first_call_seconds=first_call, quality=quality,
                                      mfu_pct=100*flop/(median*65e12),
                                      speedup=statistics.median(samples["original"])/median)), flush=True)


if __name__ == "__main__":
    main()
