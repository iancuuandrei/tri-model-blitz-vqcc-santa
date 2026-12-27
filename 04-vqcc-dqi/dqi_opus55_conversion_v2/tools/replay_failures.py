# SPDX-License-Identifier: Apache-2.0
"""Replay the isolated failing DQI syndromes on a compiled .kmb with kickmix-engine.

Lane layout of the single 256-shot batch: the failing syndromes first, then ordinary verifier draws (controls).
Reports per-lane value/phase error bits for the failing lanes and the control error totals.

usage: replay_failures.py CIRCUIT.kmb CENSUS.json [CENSUS2.json ...] [--seeds 3] [--threads 2] [--out OUT.json]
"""
import argparse, json, time
import numpy as np
import kickmix_engine as E
from kickmix_engine.dqi import DQITask, pack_rows

ap = argparse.ArgumentParser()
ap.add_argument('kmb')
ap.add_argument('census', nargs='+')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--out', default=None)
a = ap.parse_args()

fails = []
for path in a.census:
    c = json.load(open(path))
    for r in c['runs']:
        for f in r.get('failures', []):
            fails.append(dict(salt=r['salt'], **f))
print(f'{len(fails)} failing syndromes loaded', flush=True)

t0 = time.time()
task = DQITask(a.kmb)
task.prepare()
print(f'prepared {task.circuit_hash[:16]} in {time.time()-t0:.0f}s', flush=True)
v, spec = task.v, task.spec
tables = v.FieldTables(v.km.GF2Field(spec.degree))
wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
res = dict(circuit=task.circuit_hash, failures=[], runs=[])
for seed in range(a.seeds):
    rng = np.random.default_rng(424242 + seed)
    syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
    for i, f in enumerate(fails):
        syn[i] = np.array(f['syndromes'], dtype=np.int64)
    qin = pack_rows(syn, spec.degree)[None]
    bin_ = pack_rows(mbuc, spec.degree)[task.e_keep][None]
    sims = np.stack([E.seed_words(9000 + seed)])
    t1 = time.time()
    r = E.run_batches(task.prog, sims, task.syn_ids, qin, task.e_compact, bin_, threads=a.threads)
    val = E.words_to_bools(np.asarray(r['val_err']).reshape(1, 4))[0]
    phs = E.words_to_bools(np.asarray(r['phase']).reshape(1, 4))[0] if 'phase' in r else None
    row = dict(seed=seed, failing_value=val[:len(fails)].astype(int).tolist(),
               control_value_errors=int(val[len(fails):].sum()), seconds=round(time.time() - t1, 1))
    if phs is not None:
        perr = phs != ph
        row['failing_phase'] = perr[:len(fails)].astype(int).tolist()
        row['control_phase_errors'] = int(perr[len(fails):].sum())
    res['runs'].append(row)
    print(json.dumps(row), flush=True)
res['failures'] = [dict(salt=f['salt'], batch=f['batch'], shot=f['shot'], weight=f['weight']) for f in fails]
if a.out:
    json.dump(res, open(a.out, 'w'), indent=1)
