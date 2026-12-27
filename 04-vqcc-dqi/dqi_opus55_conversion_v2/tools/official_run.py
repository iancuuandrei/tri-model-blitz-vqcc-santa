# SPDX-License-Identifier: Apache-2.0
"""Run Google's UNMODIFIED verify_submission_dqi.verify() on a .kmb for one salt (default spec, 102,400 shots,
no explicit seed) and save its report. The verifier and kickmix extension digests are checked before use.
usage: official_run.py CIRCUIT.kmb OUT.json [--salt S] [--workers 1]"""
import argparse, hashlib, json, time
from pathlib import Path

PROJ = Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc')
VER = PROJ / 'data/official/verifiers/dqi/verify_submission_dqi.py'
KM = PROJ / 'data/official/kickmix/kickmix.so'
def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('out')
ap.add_argument('--salt', default='')
ap.add_argument('--workers', type=int, default=1)
a = ap.parse_args()
assert sha(VER) == 'f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
assert sha(KM) == 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
import kickmix as km
from dqi import verify_submission_dqi as official
assert Path(km.__file__).resolve() == KM.resolve() and Path(official.__file__).resolve() == VER.resolve()
t0 = time.time()
circuit = km.Circuit.from_file(a.kmb, format='kmb')
spec = official.ProblemSpecDQI.benchmark_instance()
assert spec.num_shots == 102400 and spec.m == 4095 and spec.n == 70 and spec.degree == 12
rpt = official.verify(circuit, spec, salt=a.salt, max_workers=a.workers)
rpt.update(salt=a.salt, verifier_sha256=sha(VER), kickmix_sha256=sha(KM), seconds=round(time.time() - t0, 1))
json.dump(rpt, open(a.out, 'w'), indent=1, default=lambda v: v.item())
print(json.dumps({k: rpt.get(k) for k in ('salt', 'status', 'value_errors', 'phase_errors', 'toffoli_count', 'score',
                                          'num_qubits', 'circuit_sha256', 'seconds')}), flush=True)
