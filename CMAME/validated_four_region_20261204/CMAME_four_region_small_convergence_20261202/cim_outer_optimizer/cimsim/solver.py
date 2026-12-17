"""Smart CIM solver — multi-configuration ensemble.

Runs AHC and CAC with several hyperparameter settings in parallel,
then returns the best solution found across all runs.  No J-scaling
or ramp schedule (empirically harmful); the advantage comes purely
from broader exploration of the parameter × random-seed landscape.
"""

from contextlib import nullcontext
import time
import numpy as np
from typing import Optional

from .ahc import _default_cuda_ensemble, solve_ahc
from .cac import solve_cac
from .ising import IsingResult, _supports_cuda_loop, _uses_split_projection


# Parameter grids chosen to cover the sweet spots for different problem families
_AHC_EPS_GRID = [0.04, 0.07, 0.12, 0.20]
_CAC_GAMMA_GRID = [5e-3, 1e-2, 5e-2]


def solve(
    J: np.ndarray,
    h: Optional[np.ndarray] = None,
    num_timesteps: int = 2000,
    batch_size: int = 10,
    algorithm: str = 'both',
    device=None,
) -> IsingResult:
    """Multi-configuration CIM solver.

    Runs AHC with 4 eps values and CAC with 3 gamma values, each using
    the given batch_size.  Returns the single best solution found.

    Total effective trials = batch_size * (4 + 3) = 7 * batch_size
    when algorithm='both'.
    """
    t0 = time.time()
    results = []
    queued_ahc = nullcontext()

    if algorithm in ('ahc', 'both'):
        settings = [(eps, batch_size) for eps in _AHC_EPS_GRID]
        if (device is not None and num_timesteps > 0
                and _uses_split_projection(len(J), batch_size)
                and _supports_cuda_loop(J, h, device, batch_size)):
            eps, trials = tuple(_AHC_EPS_GRID), len(_AHC_EPS_GRID) * batch_size
            settings = [(eps, trials)]
            if algorithm == 'both' and num_timesteps > 256:
                from ._cuda import _queued_ensemble_ahc, _read_constant_result, _uses_concurrent_ahc
                ticks, params = _default_cuda_ensemble(num_timesteps, eps)
                if _uses_concurrent_ahc(len(J), trials, device, eps, ticks):
                    queued_ahc = _queued_ensemble_ahc(J, h, ticks, trials, device, params)
                    settings = []
        for eps, trials in settings:
            r = solve_ahc(
                J, h=h, num_timesteps=num_timesteps, batch_size=trials,
                eps=eps, noise=0, save_trajectories=False, device=device,
            )
            results.append(r)

    with queued_ahc as pending:
        if algorithm in ('cac', 'both'):
            for gamma in _CAC_GAMMA_GRID:
                r = solve_cac(
                    J, h=h, num_timesteps=num_timesteps, batch_size=batch_size,
                    gamma=gamma, noise=0, save_trajectories=False, device=device,
                )
                results.append(r)

    if pending is not None:
        results.insert(0, _read_constant_result(*pending))

    all_spins = np.concatenate([r.all_best_spins for r in results], axis=0)
    all_energies = np.concatenate([r.all_best_energies for r in results])
    total_time = time.time() - t0
    best_idx = int(np.argmin(all_energies))

    return IsingResult(
        best_spins=all_spins[best_idx],
        best_energy=float(all_energies[best_idx]),
        spin_trajectories=None,
        energy_evolution=None,
        all_best_spins=all_spins,
        all_best_energies=all_energies,
        wall_time=total_time,
    )
