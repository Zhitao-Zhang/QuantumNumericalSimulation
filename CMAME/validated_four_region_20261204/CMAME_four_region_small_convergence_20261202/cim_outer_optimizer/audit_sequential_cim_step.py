"""Reconstruct and audit a CIM update from saved waveforms after a controller failure."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH_ROOT = next(candidate for candidate in (ROOT, ROOT.parent, ROOT.parent.parent)
                     if (candidate / 'CMAME_four_region_small_fwi_20261130').exists()
                     and (candidate / 'CMAME_four_region_small_convergence_20261202').exists())
sys.path.insert(0, str(RESEARCH_ROOT))
from cim_fwi_step import binary_increment_qubo, choose_binary_cim_update
from CMAME_four_region_small_convergence_20261202.research.optimizer_helpers_v1 import wave

OLD = RESEARCH_ROOT / 'CMAME_four_region_small_fwi_20261130'
OUT = ROOT / 'second_cim_step'
BASE = ROOT / 'first_cim_step_v4/trial_forward'
obs_path = OLD / 'output/small_true_v2/S/seismograms.csv'
observed = np.loadtxt(obs_path, delimiter=',', skiprows=1)[:, 2:].ravel()
energy = float(observed @ observed)
base_metrics = json.loads((BASE / 'metrics.json').read_text())
theta = np.asarray(base_metrics['theta'])
base_wave = wave(BASE / 'prediction/seismograms.csv')
residual = base_wave - observed
sensitivities = np.column_stack([
    (wave(OUT / f'finite_difference_{r}/prediction/seismograms.csv') - base_wave) / 0.0025
    for r in range(4)
])
gradient = sensitivities.T @ residual / energy
q, offset, design = binary_increment_qubo(residual, sensitivities, energy)
delta, cim = choose_binary_cim_update(q, offset, design, seed=20261205,
                                      timesteps=600, batch_size=32)
trial_metrics = json.loads((OUT / 'trial_forward/metrics.json').read_text())
trial_wave = wave(OUT / 'trial_forward/prediction/seismograms.csv')
candidate = np.asarray(trial_metrics['theta'])
actual_delta = candidate - theta
j0 = float(residual @ residual / (2 * energy))
j1 = float(np.sum((trial_wave - observed) ** 2) / (2 * energy))
armijo = j0 + 1e-4 * float(gradient @ actual_delta)
resid = float(trial_metrics['forward_residual'])
result = {
    'status': 'complete', 'solver': 'CIM-simulated AHC on binary-encoded QUBO',
    'theta_start': theta.tolist(), 'J_start': j0,
    'finite_difference_gradient': gradient.tolist(), 'gradient_source': 'forward finite difference',
    'delta_theta': actual_delta.tolist(), 'theta_candidate': candidate.tolist(),
    'CIM_requested_delta': delta.tolist(),
    'J_candidate_exact': j1, 'armijo_bound': armijo,
    'accepted': bool(j1 < j0 and j1 <= armijo and gradient @ actual_delta < 0),
    'CIM_encoding': cim, 'exact_forward_residual': resid,
    'observation_sha256': hashlib.sha256(obs_path.read_bytes()).hexdigest(),
    'full_recovery_convergence_tested': False,
    'controller_error': 'NameError while writing summary after successful FEM forward; summary rebuilt from saved waveforms.'
}
assert np.allclose(delta, actual_delta, rtol=0, atol=1e-15)
assert j1 == trial_metrics['J'] or np.isclose(j1, trial_metrics['J'], rtol=1e-11, atol=1e-20)
assert resid <= 1.01e-11
result['independent_audit_passed'] = bool(result['accepted'] and resid <= 1.01e-11)
(OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
(OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
