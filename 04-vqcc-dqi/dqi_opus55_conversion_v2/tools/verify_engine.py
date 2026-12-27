# SPDX-License-Identifier: Apache-2.0
"""kickmix-engine verification of a DQI .kmb on several salts (official sampler path, official seeds, 102,400 shots
per salt). Writes one JSON per salt plus a summary to OUTDIR. The official verifier is run separately
(official_run.py); for the same file and salt both see identical shots.
usage: verify_engine.py CIRCUIT.kmb OUTDIR --salts ,a,b,c,d [--threads 2]"""
import argparse, json, os, statistics, time
from kickmix_engine.dqi import DQITask
from kickmix_engine import __version__

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('out')
ap.add_argument('--salts', default=',opus55-conv-v2-A,opus55-conv-v2-B,opus55-conv-v2-C,opus55-conv-v2-D')
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--seeds', default='', help='explicit seeds (comma separated) instead of salts: identical shots for any circuit')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
task = DQITask(a.kmb)
task.prepare()
rows = []
runs = [dict(seed=int(x)) for x in a.seeds.split(',')] if a.seeds else [dict(salt=x) for x in a.salts.split(',')]
for i, kw in enumerate(runs):
    t0 = time.time()
    salt = kw.get('salt', f"seed={kw.get('seed')}")
    r = task.verify(threads=a.threads, self_check=2 if i == 0 else 0, **kw)
    fails = [dict(batch=int(b['index']), value=[int(x) for x in b['val_shots']], phase=[int(x) for x in b['phase_shots']])
             for b in task.per_batch if len(b['val_shots']) or len(b['phase_shots'])]
    r.update(salt=salt, engine=__version__, seconds=round(time.time() - t0, 1), failures=fails)
    json.dump(r, open(os.path.join(a.out, f'engine-{i}.json'), 'w'), indent=1, default=lambda v: v.item())
    rows.append(r)
    print(json.dumps({k: r.get(k) for k in ('salt', 'status', 'value_errors', 'phase_errors', 'toffoli_count', 'score',
                                            'num_qubits', 'circuit_sha256', 'seconds')}), flush=True)
summary = dict(circuit_sha256=rows[0]['circuit_sha256'], salts=[r['salt'] for r in rows],
               shots=sum(r['verified_shots'] for r in rows),
               failures=sum(r['value_errors'] + r['phase_errors'] for r in rows),
               mean_toffoli=statistics.mean(r['toffoli_count'] for r in rows),
               scores=[r['score'] for r in rows], mean_score=statistics.mean(r['score'] for r in rows))
json.dump(summary, open(os.path.join(a.out, 'engine-summary.json'), 'w'), indent=1)
print(json.dumps(summary), flush=True)
