"""Audit native FP32 work separately from solver timing. Run with PYTHONPATH=."""
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmark.instances import load_instance
from cimsim import _cuda, solve, solve_ahc, solve_cac


def audit():
    matrix, _ = load_instance("random_N1000_d010")
    batch, ticks = 64, 200
    device = torch.cuda.current_device()
    shifts = torch.arange(32, device=device, dtype=torch.int32)
    counts = torch.empty((ticks, batch), dtype=torch.int32, device=device)
    executed_count = torch.zeros((), dtype=torch.int32, device=device)
    full_projections = torch.zeros_like(executed_count)
    amplitude_projections = torch.zeros_like(executed_count)
    sparse_projections = torch.zeros_like(executed_count)
    full_kernel = _cuda._coupling_partials
    initialize = _cuda._Loop.initialize
    step = _cuda._Loop.step
    probe = _cuda._Loop.zero_terminal

    class CountFullProjections:
        def __getitem__(self, grid):
            launch = full_kernel[grid]

            def measured(*args, **kwargs):
                launch(*args, **kwargs)
                full_projections.add_(1)

            return measured

    def reset_count(plan):
        initialize(plan)
        executed_count.zero_()
        full_projections.zero_()
        amplitude_projections.zero_()
        sparse_projections.zero_()

    def observe_step(plan, tick=0, score_only=False):
        step(plan, tick, score_only=score_only)
        executed_count.add_(1)
        if not score_only:
            if plan.sparse is not None and tick:
                sparse_projections.add_(1)
            else:
                amplitude_projections.add_(1)
        if plan.tiled and tick and not score_only:
            words = plan.sparse.flip_words
            total = ((words[..., None] >> shifts) & 1).sum((1, 2))
            counts[tick].copy_(torch.minimum(total, plan.x.shape[1] - total))
        elif plan.incremental:
            counts[tick].copy_(plan.counts)

    terminal = []
    limits = {}

    def observe_probe(plan):
        limits["cac"] = plan.delta_limit
        terminal.append(probe(plan))
        return terminal[-1]

    with patch.object(_cuda, "_coupling_partials", CountFullProjections()), \
         patch.object(_cuda._Loop, "initialize", reset_count), \
         patch.object(_cuda._Loop, "step", observe_step), patch.object(_cuda._Loop, "zero_terminal", observe_probe):
        for algorithm, solve, length in [("AHC", solve_ahc, 10), ("CAC", solve_cac, 200)]:
            for seed in range(2026, 2035):
                torch.manual_seed(seed)
                terminal.clear()
                result = solve(matrix, batch_size=batch, num_timesteps=length, device="cuda",
                               save_trajectories=False)
                executed = int(executed_count)
                full = int(full_projections)
                flips = int(counts[:executed - 1].sum()) if algorithm == "AHC" else None
                spin_rows = full * batch
                if algorithm == "CAC":
                    assert len(terminal) == 1
                    limit = limits["cac"]
                    if limit:
                        # Every 32-row tile executes a spin projection if any row exceeds the limit.
                        row_counts = counts[:executed - 1].cpu().numpy()
                        for first in range(0, batch, 32):
                            tile = row_counts[:, first:first + 32]
                            spin_rows += int((tile.max(axis=1) > limit).sum()) * tile.shape[1]
                spins = result.all_best_spins.astype(np.float64)
                np.testing.assert_allclose(-0.5 * ((spins @ matrix) * spins).sum(1),
                                           result.all_best_energies, atol=.005, rtol=2e-5)
                print(json.dumps(dict(algorithm=algorithm, device=os.environ["CUDA_VISIBLE_DEVICES"],
                                      seed=seed, requested_ticks=ticks, executed_ticks=executed,
                                      amplitude_dense_projections=int(amplitude_projections),
                                      amplitude_sparse_projections=int(sparse_projections),
                                      spin_dense_projections=spin_rows / batch,
                                      spin_dense_rows=spin_rows,
                                      flipped_rows_across_delta_ticks=flips, best=result.best_energy)), flush=True)


def measure_smart(solver, matrix, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = solver(matrix, device="cuda", batch_size=64)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    spins = result.all_best_spins.astype(np.float64)
    np.testing.assert_allclose(-0.5 * ((spins @ matrix) * spins).sum(1),
                               result.all_best_energies, atol=.005, rtol=2e-5)
    return elapsed, result


def benchmark_smart():
    matrix, _ = load_instance("random_N1000_d010")
    for seed in range(2026, 2030):
        elapsed, result = measure_smart(solve, matrix, seed)
        print(json.dumps(dict(seconds=elapsed, best=result.best_energy, seed=seed,
                              device=os.environ["CUDA_VISIBLE_DEVICES"],
                              trials=len(result.all_best_spins))), flush=True)


def paired_smart(path):
    from verify_optimized import reference_package

    assert "PRO 5000" in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision() == "highest"
    serial = reference_package(Path(path).resolve()).solve
    for repeat in range(-1, 9):
        seed = 2026 + repeat
        matrix, _ = load_instance("random_N1000_d010")
        runs = [("serial", serial), ("grouped", solve)]
        pair = {key: measure_smart(fn, matrix, seed)
                for key, fn in (runs if repeat % 2 else reversed(runs))}
        baseline, current = (pair[key][1] for key in ("serial", "grouped"))
        np.testing.assert_array_equal(current.all_best_spins, baseline.all_best_spins)
        np.testing.assert_array_equal(current.all_best_energies, baseline.all_best_energies)
        print(json.dumps(dict(seed=seed, warmup=repeat < 0, serial_s=pair["serial"][0],
                              grouped_s=pair["grouped"][0], best=current.best_energy,
                              trials=len(current.all_best_spins), equal_spins_and_energies=True,
                              device=os.environ["CUDA_VISIBLE_DEVICES"])), flush=True)


def audit_smart():
    import threading

    initialize, step, run = _cuda._Loop.initialize, _cuda._Loop.step, _cuda._Loop.run
    records = []

    def counted_step(plan, tick=0, score_only=False):
        step(plan, tick, score_only=score_only)
        if not hasattr(plan, "projection_rows"):
            plan.projection_rows = torch.zeros(2, dtype=torch.int64, device=plan.x.device)
        if not score_only:
            plan.projection_rows[0].add_(len(plan.x))
        if not plan.incremental or tick == 0:
            plan.projection_rows[1].add_(len(plan.x))

    def reset(plan):
        initialize(plan)
        plan.projection_rows.zero_()

    def count_run(plan, ticks, stream):
        run(plan, ticks, stream)
        amp, spin = plan.projection_rows.tolist()
        records.append(dict(algorithm="CAC" if plan.cac else "AHC", batch=len(plan.x),
                            requested_ticks=ticks, amplitude_rows=amp, spin_rows=spin))

    matrix, _ = load_instance("random_N1000_d010")
    with patch.object(_cuda, "_local", threading.local()), \
         patch.object(_cuda._Loop, "initialize", reset), \
         patch.object(_cuda._Loop, "step", counted_step), patch.object(_cuda._Loop, "run", count_run):
        _, result = measure_smart(solve, matrix, 2026)
    print(json.dumps(dict(seed=2026, records=records, best=result.best_energy,
                          device=os.environ["CUDA_VISIBLE_DEVICES"])), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["smart"]:
        benchmark_smart()
    elif len(sys.argv) == 3 and sys.argv[1] == "smart-pair":
        paired_smart(sys.argv[2])
    elif sys.argv[1:] == ["smart-work"]:
        audit_smart()
    elif not sys.argv[1:]:
        audit()
    else:
        raise SystemExit("Usage: verify_native.py [smart | smart-work | smart-pair REFERENCE_PACKAGE]")
