"""Independently audit the accepted first CIM-selected elastic-FWI update."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from cim_fwi_step import binary_increment_qubo, choose_binary_cim_update
from CMAME_four_region_small_convergence_20261202.research.optimizer_helpers_v1 import wave

ROOT = Path(__file__).resolve().parent
RESEARCH_ROOT = next(candidate for candidate in (ROOT, ROOT.parent, ROOT.parent.parent)
                       if (candidate / 'CMAME_four_region_small_fwi_20261130').exists()
                       and (candidate / 'CMAME_four_region_small_convergence_20261202').exists())
sys.path.insert(0, str(RESEARCH_ROOT))
OLD = RESEARCH_ROOT / 'CMAME_four_region_small_fwi_20261130'
RUN = ROOT / 'first_cim_step_v4'
SENS = ROOT / 'first_cim_step_v3'
BASE = ROOT / 'first_cim_step_v2/baseline'
settings = json.loads((OLD / 'research/protocol.json').read_text())['settings']
summary = json.loads((RUN / 'summary.json').read_text())
obs_path = OLD / 'output/small_true_v2/S/seismograms.csv'
observed = np.loadtxt(obs_path, delimiter=',', skiprows=1)[:, 2:].ravel()
energy = float(observed @ observed)
predicted = wave(BASE / 'prediction/seismograms.csv')
residual = predicted - observed
sensitivities = np.column_stack([
    (wave(SENS / f'finite_difference_{region}/prediction/seismograms.csv') - predicted) / 0.0025
    for region in range(4)
])
trial = wave(RUN / 'trial_forward/prediction/seismograms.csv')
trial_j = float(np.sum((trial - observed) ** 2) / (2 * energy))
start_j = float(np.sum(residual ** 2) / (2 * energy))
metrics = json.loads((BASE / 'metrics.json').read_text())
gradient_adjoint = np.asarray(metrics['region_gradients'][-1])
gradient_fd = sensitivities.T @ residual / energy
gradient_difference = float(np.linalg.norm(gradient_fd - gradient_adjoint) / np.linalg.norm(gradient_adjoint))
delta = np.asarray(summary['delta_theta'])
theta = np.asarray(summary['theta_start'])
armijo_bound = start_j + settings['Armijo_c'] * float(gradient_adjoint @ delta)
trial_metrics = json.loads((RUN / 'trial_forward/metrics.json').read_text())
q, offset, design = binary_increment_qubo(residual, sensitivities, energy)
replayed_delta, cim_metadata = choose_binary_cim_update(q, offset, design, seed=20261204,
                                                        timesteps=600, batch_size=32)
linearized_j = float(np.sum((residual + sensitivities @ delta) ** 2) / (2 * energy))
check = {
    'observation_sha256': hashlib.sha256(obs_path.read_bytes()).hexdigest(),
    'observation_matches_recorded_sha256': hashlib.sha256(obs_path.read_bytes()).hexdigest() == summary['observation_sha256'],
    'objective_recomputed_from_waveform': trial_j,
    'objective_matches_solver_metric': bool(np.isclose(trial_j, trial_metrics['J'], rtol=1e-11, atol=1e-20)),
    'starting_objective_recomputed': start_j,
    'CIM_candidate_reproduces_from_seed': bool(np.allclose(replayed_delta, delta, rtol=0, atol=1e-15)),
    'adjoint_gradient': gradient_adjoint.tolist(),
    'finite_difference_gradient': gradient_fd.tolist(),
    'FD_adjoint_relative_difference': gradient_difference,
    'FD_adjoint_check_passed_at_1_percent': gradient_difference <= 0.01,
    'parameter_bounds_passed': bool(np.max(np.abs(theta + delta)) <= 0.1),
    'per_update_bound_passed': bool(np.max(np.abs(delta)) <= settings['step_inf_cap'] + 1e-15),
    'Armijo_bound': armijo_bound,
    'Armijo_passed': bool(trial_j <= armijo_bound and trial_j < start_j and gradient_adjoint @ delta < 0),
    'linear_residual': float(trial_metrics['forward_residual']),
    'linear_residual_passed': float(trial_metrics['forward_residual']) <= settings['residual_limit'],
    'CIM_metadata': cim_metadata,
    'linearized_objective_at_CIM_candidate': linearized_j,
    'full_waveform_CIM_step_accepted': bool(trial_j <= armijo_bound and trial_j < start_j),
    'full_recovery_convergence_tested': False,
    'reference_BFGS_first_step_J': float(json.loads((OLD / 'output/recovery_360x220_v1/accepted_01.json').read_text())['objective']),
    'CIM_step_J_relative_to_BFGS_first_step': float((trial_j - json.loads((OLD / 'output/recovery_360x220_v1/accepted_01.json').read_text())['objective']) / json.loads((OLD / 'output/recovery_360x220_v1/accepted_01.json').read_text())['objective']),
}
assert check['observation_matches_recorded_sha256']
assert check['objective_matches_solver_metric']
assert check['CIM_candidate_reproduces_from_seed']
assert check['FD_adjoint_check_passed_at_1_percent']
assert check['parameter_bounds_passed'] and check['per_update_bound_passed']
assert check['Armijo_passed'] and check['linear_residual_passed']
summary['solver'] = 'CIM-simulated AHC on binary-encoded QUBO'
summary['cim_encoding'] = summary.pop('onehot_choices', summary.get('cim_encoding'))
summary['gradient_source'] = 'adjoint checked against four one-sided forward finite differences'
summary['finite_difference_gradient'] = gradient_fd.tolist()
summary['adjoint_gradient_relative_difference'] = gradient_difference
summary['independent_audit'] = 'audit_real_step.json'
(RUN / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
(RUN / 'audit_real_step.json').write_text(json.dumps(check, indent=2, allow_nan=False) + '\n')
print(json.dumps(check, indent=2))
