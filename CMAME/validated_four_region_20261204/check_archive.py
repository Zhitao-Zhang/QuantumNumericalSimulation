"""Verify archived bytes and independently audit saved waveforms in a temporary copy."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
for relative, record in manifest.items():
    actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    if actual != record['sha256']:
        raise RuntimeError(f'SHA256 mismatch: {relative}')
new = 'CMAME_four_region_small_convergence_20261202'
old = 'CMAME_four_region_small_fwi_20261130'
with tempfile.TemporaryDirectory(prefix='four_region_archive_audit_') as temp:
    work = Path(temp)
    for name in (old, new):
        shutil.copytree(root / name / 'output', work / name / 'output')
    shutil.copytree(root / new / 'scoring_only', work / new / 'scoring_only')
    shutil.copy2(root / new / 'audit_recovery.py', work / new / 'audit_recovery.py')
    (work / new / 'output/audit.json').unlink()
    subprocess.run([sys.executable, str(work / new / 'audit_recovery.py')],
                   check=True, stdout=subprocess.DEVNULL)
    actual = json.loads((work / new / 'output/audit.json').read_text())
    expected = json.loads((root / new / 'output/audit.json').read_text())
    if actual != expected:
        raise RuntimeError('Recomputed audit differs from archived audit')
    if not actual['converged'] or not actual['all_regions_within_tolerance']:
        raise RuntimeError('Archived recovery did not pass')
print(f'PASS: {len(manifest)} source/evidence SHA256 checks and independent waveform audit')
