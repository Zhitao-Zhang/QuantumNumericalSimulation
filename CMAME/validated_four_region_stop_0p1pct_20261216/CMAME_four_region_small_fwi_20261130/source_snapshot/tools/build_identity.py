#!/usr/bin/env python3
"""Content-addressed build identity; never edit the preserved baseline."""
import argparse
import hashlib
import pathlib
import shlex
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--compiler', default='g++')
p.add_argument('--flags', default='')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
h = hashlib.sha256()
h.update(a.compiler.encode())
h.update(a.flags.encode())
h.update(subprocess.check_output(shlex.split(a.compiler) + ['--version']))
paths = list(root.glob('*.h')) + list(root.glob('*.cpp'))
paths += list((root / 'tests').glob('*.cpp')) + list((root / 'tests').glob('*.h'))
paths += list((root / 'experiments').glob('*.cpp')) + [root / 'Makefile', pathlib.Path(__file__)]
for path in sorted(paths):
    h.update(str(path.relative_to(root)).encode())
    h.update(path.read_bytes())
print(h.hexdigest())
