"""Rebuild and repeat the validated two-step plus continuation workflow in a fresh directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OLD = 'CMAME_four_region_small_fwi_20261130'
NEW = 'CMAME_four_region_small_convergence_20261202'


def run(command, cwd):
    print('Running', command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new directory, must not already exist')
    parser.add_argument('--build-only', action='store_true', help='prepare and compile without propagation')
    args = parser.parse_args()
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
    run(['bash', 'build_small.sh'], old)
    for name in ('c2_small_driver', 'build_info.txt'):
        shutil.copy2(old / name, new / name)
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
