"""Build and run the frozen four-region GPU-CIM experiment in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SMALL = 'CMAME_four_region_small_fwi_20261130'
SOLVER = Path('CMAME_four_region_small_convergence_20261202/cim_outer_optimizer')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new run directory')
    parser.add_argument('--check-only', action='store_true', help='build FEM and run CUDA/QUBO checks')
    args = parser.parse_args()
    dest = args.destination.resolve()
    manifest = json.loads((ROOT / 'gpu_case_manifest.json').read_text())
    for path, expected in manifest['files'].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            parser.error(f'input checksum mismatch: {path}')
    os.environ.update(CIM_DEVICE='cuda', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA device unavailable in this PyTorch environment')
    device = torch.cuda.get_device_name(0)
    subprocess.run([sys.executable, ROOT / 'reproduce.py', dest, '--build-only'], check=True)
    binary_sha = hashlib.sha256((dest / SMALL / 'c2_small_driver').read_bytes()).hexdigest()
    subprocess.run([sys.executable, ROOT / SOLVER / 'test_cim_qubo.py'], check=True)
    metadata = dict(gpu=device, torch=str(torch.__version__), cuda=torch.version.cuda,
                    binary_sha256=binary_sha, matches_reference_binary=binary_sha==manifest['reference_binary_sha256'],
                    observation_sha256=manifest['files'][SMALL+'/output/small_true_v2/S/seismograms.csv'])
    (dest/'gpu_environment.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    if args.check_only:
        return
    recovery = dest / 'cim_recovery'
    start = time.time()
    subprocess.run([sys.executable, dest/SOLVER/'run_cim_recovery.py', recovery, '--max-updates','20'], check=True)
    result = json.loads((recovery/'summary.json').read_text())
    truth = json.loads((dest/SOLVER.parent/'scoring_only/truth.json').read_text())
    rows = []
    for update in result['updates']:
        if update['accepted']:
            number = update['update']
            audit = recovery / f'audit_{number:02d}.json'
            step = json.loads((recovery/f'update_{number:02d}/summary.json').read_text())
            if not json.loads(audit.read_text())['passed'] or step['cim_encoding']['cim_device'] != 'cuda':
                raise RuntimeError(f'invalid GPU step {number}')
            errors = [(x-y)*truth['background_vp_m_s'] for x,y in zip(update['theta'],truth['theta_true'])]
            rows.append(dict(step=number, J=update['objective'], errors_m_s=errors,
                             max_error_m_s=max(map(abs, errors)), elapsed_to_audit_s=audit.stat().st_mtime-start,
                             cim_s=step['cim_encoding']['cim_wall_time_s']))
    score = dict(gpu_accepted=rows, first_gate=next((r for r in rows if r['max_error_m_s']<=7.5), None),
                 gpu_elapsed_s=time.time()-start, gpu_outcome=result['status'])
    (dest/'gpu_score.json').write_text(json.dumps(score, indent=2))
    if result['status'] not in ('predeclared_convergence','update_budget_exhausted'):
        raise SystemExit(result['status'])


if __name__ == '__main__':
    main()
