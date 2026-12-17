"""One CIM-selected, full-waveform-validated update for the four-region FWI case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RESEARCH_ROOT = next(candidate for candidate in (ROOT, ROOT.parent, ROOT.parent.parent)
                       if (candidate / 'CMAME_four_region_small_fwi_20261130').exists()
                       and (candidate / 'CMAME_four_region_small_convergence_20261202').exists())
sys.path.insert(0, str(RESEARCH_ROOT))

from cimsim.solver import solve as cim_solve
from CMAME_four_region_small_convergence_20261202.research.optimizer_helpers_v1 import wave

OLD = RESEARCH_ROOT / 'CMAME_four_region_small_fwi_20261130'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def binary_qubo_to_ising(q):
    """Convert E(x)=x.T Q x, x in {0,1}, to -s.T J s/2-h.T s."""
    q = np.asarray(q, dtype=np.float64)
    check(q.ndim == 2 and q.shape[0] == q.shape[1], 'QUBO must be square')
    check(np.allclose(q, q.T, atol=1e-12), 'QUBO must be symmetric')
    scale = float(np.max(np.abs(q)))
    check(scale > 0 and np.isfinite(scale), 'invalid QUBO scale')
    q = q / scale
    coupling = -0.5 * q
    np.fill_diagonal(coupling, 0.0)
    field = -0.5 * q.sum(axis=1)
    return coupling, field, scale


def binary_increment_qubo(residual, sensitivities, observed_energy, *, lower=None, upper=None):
    """Encode each bounded regional increment with three unconstrained bits."""
    offset = np.full(4, -0.025) if lower is None else np.asarray(lower, dtype=float)
    limit = np.full(4, 0.025) if upper is None else np.asarray(upper, dtype=float)
    check(offset.shape == limit.shape == (4,) and np.all(limit > offset), 'invalid increment interval')
    design = np.zeros((4, 12))
    for region in range(4):
        stride = (limit[region] - offset[region]) / 7.0
        design[region, 3*region:3*region+3] = stride * np.array([1., 2., 4.])
    shifted_residual = residual + sensitivities @ offset
    linear = design.T @ sensitivities.T @ shifted_residual / observed_energy
    gram = sensitivities.T @ sensitivities / observed_energy
    q = 0.5 * design.T @ gram @ design
    q[np.diag_indices_from(q)] += linear
    return q, offset, design


def choose_binary_cim_update(q, offset, design, seed, timesteps, batch_size):
    torch.manual_seed(seed)
    coupling, field, scale = binary_qubo_to_ising(q)
    requested_device = os.environ.get('CIM_DEVICE', 'auto')
    device = (torch.device('cuda') if requested_device == 'auto' and torch.cuda.is_available()
              else torch.device('cpu') if requested_device == 'auto'
              else torch.device(requested_device))
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(f'CIM_DEVICE={device} requested, but CUDA is unavailable')
        torch.set_float32_matmul_precision('highest')
    result = cim_solve(coupling, h=field, num_timesteps=timesteps,
                       batch_size=batch_size, algorithm='ahc', device=device)
    candidates = [result.best_spins, *result.all_best_spins]
    best = None
    for spins in candidates:
        spin_values = np.asarray(spins, dtype=np.float64)
        if spin_values.size != 12:
            continue
        bits = (spin_values > 0).astype(np.float64)
        energy = float(bits @ q @ bits)
        if best is None or energy < best[0]:
            best = (energy,bits)
    check(best is not None, 'CIM returned no binary spin candidates')
    delta=offset+design@best[1]
    bits=best[1].astype(np.int8)
    return delta, dict(qubo_energy=best[0], energy_scale=scale,
                       bits=bits.reshape(4,3).tolist(), cim_best_energy=result.best_energy,
                       cim_wall_time_s=result.wall_time, raw_candidates=len(candidates),
                       cim_device=str(device),
                       cim_simulator_commit=json.loads(
                           (RESEARCH_ROOT / 'gpu_case_manifest.json').read_text())['simulator_commit'],
                       decoded_by='direct three-bit regional increment encoding')

def run_call(driver, observation, output, mode, theta, direction):
    values=lambda x: ','.join(format(float(v),'.17g') for v in x)
    command=[str(driver),str(observation),str(output),mode,values(theta),values(direction)]
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.with_suffix('.log').open('x') as log:
        subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    metrics=json.loads((output/'metrics.json').read_text())
    residual=max(metrics['initial_residual'],metrics['forward_residual'],*metrics.get('adjoint_residuals',[]))
    check(residual<=1.01e-11, f'linear residual {residual:.3e}')
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--theta',default='0,0,0,0')
    parser.add_argument('--seed',type=int,default=20261204)
    parser.add_argument('--timesteps',type=int,default=500)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--baseline-cache',type=Path)
    parser.add_argument('--sensitivity-cache',type=Path)
    parser.add_argument('--fd-step',type=float,default=0.0025)
    parser.add_argument('--refine', action='store_true',
                        help='Scale the binary grid to the local waveform residual near a solution.')
    args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    theta=np.array([float(x) for x in args.theta.split(',')])
    check(theta.shape==(4,) and np.max(np.abs(theta))<=.1,'theta out of bounds')
    observation=OLD/'output/small_true_v2/S/seismograms.csv'
    driver=OLD/'c2_small_driver'
    observed=np.loadtxt(observation,delimiter=',',skiprows=1)[:,2:].ravel()
    observed_energy=float(observed@observed)
    if args.baseline_cache:
        cache=args.baseline_cache.resolve()
        baseline=json.loads((cache/'metrics.json').read_text())
        check(np.allclose(baseline['theta'],theta,rtol=0,atol=1e-15), 'baseline cache theta mismatch')
        baseline_wave=cache/'prediction/seismograms.csv'
        predicted=wave(baseline_wave)
        (out/'baseline').mkdir()
        np.savetxt(out/'baseline/prediction_waveform_reference.txt',predicted)
    else:
        baseline=run_call(driver,observation,out/'baseline','objective',theta,np.zeros(4))
        predicted=wave(out/'baseline/prediction/seismograms.csv')
    residual=predicted-observed
    finite_difference_columns=[]
    started=time.monotonic()
    check(args.fd_step>0 and np.isfinite(args.fd_step), 'invalid finite-difference step')
    if args.sensitivity_cache:
        cache=args.sensitivity_cache.resolve()
        for region in range(4):
            shifted_wave=wave(cache/f'finite_difference_{region}/prediction/seismograms.csv')
            finite_difference_columns.append((shifted_wave-predicted)/args.fd_step)
    else:
        for region in range(4):
            direction=np.eye(4)[region]
            signed_step = args.fd_step if theta[region] + args.fd_step <= .1 else -args.fd_step
            shifted=theta+signed_step*direction
            check(np.max(np.abs(shifted)) <= .1, 'finite-difference sample outside parameter box')
            run_call(driver,observation,out/f'finite_difference_{region}','forward',shifted,np.zeros(4))
            shifted_wave=wave(out/f'finite_difference_{region}/prediction/seismograms.csv')
            finite_difference_columns.append((shifted_wave-predicted)/signed_step)
    tangent_columns=np.column_stack(finite_difference_columns)
    check(np.isfinite(tangent_columns).all(),'non-finite finite-difference sensitivity')
    objective=float(residual@residual/(2*observed_energy))
    # Only the scalar trust radius is estimated from the linearization. AHC
    # supplies all four signed components used by the full waveform trial.
    radius = .025
    if args.refine:
        singular = np.linalg.svd(tangent_columns, compute_uv=False)
        if singular[-1] > 0:
            radius = min(radius, max(np.linalg.norm(residual) / singular[-1], 1e-14))
    lower = np.maximum(-radius, -.1 - theta)
    upper = np.minimum(radius, .1 - theta)
    q,offset,design=binary_increment_qubo(residual,tangent_columns,observed_energy,
                                         lower=lower, upper=upper)
    delta,cim=choose_binary_cim_update(q,offset,design,args.seed,args.timesteps,args.batch_size)
    check(np.max(np.abs(delta))<=.025+1e-15,'CIM step exceeds step bound')
    candidate=theta+delta
    check(np.max(np.abs(candidate))<=.1+1e-15,'CIM candidate exceeds parameter bounds')
    trial=run_call(driver,observation,out/'trial_forward','forward',candidate,np.zeros(4))
    trial_wave=wave(out/'trial_forward/prediction/seismograms.csv')
    trial_j=float((trial_wave-observed)@(trial_wave-observed)/(2*observed_energy))
    gradient_fd=tangent_columns.T@residual/observed_energy
    gradient_adjoint=np.array(baseline['region_gradients'][-1]) if 'region_gradients' in baseline else None
    gradient_relative_difference=(float(np.linalg.norm(gradient_fd-gradient_adjoint)/max(np.linalg.norm(gradient_adjoint),1e-300)) if gradient_adjoint is not None else None)
    if gradient_relative_difference is not None:
        check(gradient_relative_difference<=0.01, f'FD/adjoint gradient mismatch {gradient_relative_difference:.3g}')
    gradient=gradient_adjoint if gradient_adjoint is not None else gradient_fd
    armijo_bound=objective+1e-4*float(gradient@delta)
    accepted=bool(trial_j<objective and trial_j<=armijo_bound and float(gradient@delta)<0)
    exact_grid=[]
    for bits in np.ndindex(*(2,)*12):
        encoded=np.asarray(bits,dtype=np.float64)
        step=offset+design@encoded
        if np.max(np.abs(step))<=.025+1e-15 and np.max(np.abs(theta+step))<=.1:
            y=residual+tangent_columns@step
            exact_grid.append((float(y@y/(2*observed_energy)),tuple(bits)))
    best_linear=min(exact_grid)
    local_j_selected=float((residual+tangent_columns@delta)@(residual+tangent_columns@delta)/(2*observed_energy))
    summary=dict(status='complete',solver='CIM-simulated AHC on binary-encoded QUBO',
                 inner_linear_solver='BiCGSTAB unchanged',theta_start=theta.tolist(),
                 J_start=objective,gradient=gradient.tolist(),finite_difference_gradient=gradient_fd.tolist(),
                 adjoint_gradient_relative_difference=gradient_relative_difference,
                 gradient_source='adjoint, checked against forward-FD' if gradient_adjoint is not None else 'forward-FD',
                 delta_theta=delta.tolist(),
                 theta_candidate=candidate.tolist(),J_candidate_exact=trial_j,
                 armijo_bound=armijo_bound,accepted=accepted,cim_encoding=cim,
                 local_linearized_grid_best_J=best_linear[0],local_grid_bits=best_linear[1],
                 local_linearized_J_selected=local_j_selected,
                 cim_linearized_gap_to_discrete_best_J=float(local_j_selected-best_linear[0]),
                 exact_candidate_residual=trial['forward_residual'],
                 regional_update_encoding='3 binary spins per parameter, 8 levels inside feasible interval',
                 update_radius=float(radius), increment_lower=lower.tolist(), increment_upper=upper.tolist(),
                 forward_finite_difference_sensitivities=4,finite_difference_step=args.fd_step,
                 elapsed_s=time.monotonic()-started,
                 observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
                 objective_normalization='0.5*||F(theta)-d||^2/||d||^2',
                 note='CIM directly selects an unconstrained binary-encoded update from a one-sided finite-difference local quadratic approximation. Full FEM forward validation decides acceptance.')
    save(out/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
