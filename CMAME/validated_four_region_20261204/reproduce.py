"""Build the four-region FEM case and run the selected outer optimizer."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in (HERE, *HERE.parents)
            if (parent / "CMAME_four_region_small_fwi_20261130").is_dir())
OLD = 'CMAME_four_region_small_fwi_20261130'
NEW = 'CMAME_four_region_small_convergence_20261202'


def run(command, cwd):
    print('Running', command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new directory, must not already exist')
    parser.add_argument('--build-only', action='store_true', help='prepare and compile without propagation')
    parser.add_argument('--cuda-fem', action='store_true', help='build the four-region CIM driver with CUDA')
    parser.add_argument('--optimizer', choices=('cim', 'bfgs'), default='cim')
    parser.add_argument('--max-updates', type=int, default=20, choices=range(1, 21),
                        metavar='1..20', help='number of CIM model updates')
    args = parser.parse_args()
    if args.cuda_fem and args.optimizer != 'cim':
        parser.error('--cuda-fem requires the CIM driver')
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for name in (OLD, NEW):
        source = ROOT / name
        target = dest / name
        target.mkdir()
        for item in ('CASE_SPEC.json', 'verify_small.py', 'research', 'scoring_only'):
            path = source / item
            if path.is_dir():
                shutil.copytree(path, target / item, ignore=shutil.ignore_patterns('__pycache__'))
            else:
                shutil.copy2(path, target / item)
    old, new = dest / OLD, dest / NEW
    shutil.copytree(ROOT / OLD / 'source_snapshot', old / 'source_snapshot',
                    ignore=shutil.ignore_patterns('build', '__pycache__'))
    shutil.copytree(ROOT / OLD / 'inputs', old / 'inputs')
    shutil.copy2(ROOT / OLD / 'build_small.sh', old / 'build_small.sh')
    shutil.copy2(ROOT / NEW / 'audit_recovery.py', new / 'audit_recovery.py')
    if args.cuda_fem:
        shutil.copytree(ROOT / 'fem_cuda', dest / 'fem_cuda')
        # Source the frozen build to reuse the exact grid flags and library identity.
        run(['bash', '-c', """
            source build_small.sh
            mv c2_small_driver c2_small_driver.cpu
            library="source_snapshot/$dir/libcmame_forward.a"
            bash ../fem_cuda/build.sh source_snapshot "$library" c2_small_driver "$flags"
            source_snapshot/$dir/fem_forward --build-info > build_info.txt
            sha256sum c2_small_driver "$library" >> build_info.txt
        """], old)
    else:
        run(['bash', 'build_small.sh'], old)
    for name in ('c2_small_driver', 'build_info.txt'):
        shutil.copy2(old / name, new / name)
    if args.optimizer == 'cim':
        source = HERE if (HERE / 'run_cim_recovery.py').exists() else ROOT / NEW / 'cim_outer_optimizer'
        shutil.copy2(ROOT / 'gpu_case_manifest.json', dest)
        optimizer = new / 'cim_outer_optimizer'
        optimizer.mkdir()
        for name in ('run_cim_recovery.py', 'cim_fwi_step.py'):
            shutil.copy2(source / name, optimizer / name)
        shutil.copytree(source / 'cimsim', optimizer / 'cimsim',
                        ignore=shutil.ignore_patterns('__pycache__'))
        # Carry forward the measured data used by the BFGS reference.
        target = old / 'output/small_true_v2/S'
        target.mkdir(parents=True)
        shutil.copy2(ROOT / OLD / 'output/small_true_v2/S/seismograms.csv', target)
        (new / 'output').mkdir()
        shutil.copy2(ROOT / NEW / 'output/protocol_used.json', new / 'output/')
        if not args.build_only:
            run([sys.executable, str(optimizer / 'run_cim_recovery.py'),
                 str(dest / 'cim_recovery'), '--max-updates', str(args.max_updates)], dest)
        return
    if args.build_only:
        return
    build_id = (old / 'build_info.txt').read_text().splitlines()[0].split('=', 1)[1]
    (old / 'output').mkdir()
    (old / 'output/recovery_360x220_v1').parent.mkdir(exist_ok=True)
    run([str(old / 'source_snapshot/build' / build_id / 'fem_forward'),
         'inputs/small_true_v2.cfg', '--initial-acceleration', 'legacy_zero'], old)
    obs = old / 'output/small_true_v2'
    replay = old / 'output/recovery_360x220_v1'
    run([sys.executable, 'verify_small.py', str(obs), str(replay), '--updates', '2'], old)
    run([sys.executable, 'verify_small.py', str(obs), str(new / 'output'),
         '--replay', str(replay), '--updates', '20'], new)
    run([sys.executable, 'audit_recovery.py'], new)


if __name__ == '__main__':
    main()
