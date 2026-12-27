# SPDX-License-Identifier: Apache-2.0
"""Failure census for a DQI .kmb: run the kickmix-engine verifier path (official sampler, official seeds) on several
salts, collect every failing shot, and reconstruct its error pattern (weight, positions, values) by replaying the
official `sample_shots` draw with an instrumented copy of the same code (same RNG calls in the same order).

usage: failure_census.py CIRCUIT.kmb OUT.json --salts s0,s1,... [--threads 3]
       (salt '' = default)
"""
import argparse, json, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('out')
ap.add_argument('--salts', default='')
ap.add_argument('--threads', type=int, default=3)
a = ap.parse_args()
from kickmix_engine.dqi import DQITask

task = DQITask(a.kmb)
task.prepare()
v, spec = task.v, task.spec
tables = v.FieldTables(v.km.GF2Field(spec.degree))
wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2


def replay(rng_seed, batch_size=256):
    """Instrumented copy of verify_submission_dqi.sample_shots: identical RNG call sequence."""
    rng = np.random.default_rng(rng_seed)
    max_value = (1 << tables.degree) - 1
    weights = rng.choice(len(wp), size=batch_size, p=wp)
    mbuc = rng.integers(0, max_value, size=(batch_size, spec.m), endpoint=True, dtype=np.int64)
    syndromes = np.zeros((batch_size, spec.n), dtype=np.int64)
    pats = {}
    rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
    for shot in np.flatnonzero(weights):
        k = int(weights[shot])
        pos = rng.choice(spec.m, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        pats[int(shot)] = (pos.tolist(), vals.tolist())
    return weights, syndromes, mbuc, pats


salts = a.salts.split(',') if a.salts else ['']
res = dict(circuit=task.circuit_hash, runs=[])
for salt in salts:
    t0 = time.time()
    s = task.verify(salt=salt, threads=a.threads)
    tasks = task.tasks(salt)
    fails = []
    for b in task.per_batch:
        bad = [(sh, 'value') for sh in b['val_shots']] + [(sh, 'phase') for sh in b['phase_shots']]
        if not bad:
            continue
        start, rng_seed, sim_seed = tasks[b['index']]
        weights, syn, mbuc, pats = replay(rng_seed)
        for sh, kind in bad:
            pos, vals = pats.get(int(sh), ([], []))
            fails.append(dict(batch=int(b['index']), shot=int(sh), kind=kind, weight=int(weights[sh]),
                              positions=pos, values=vals, syndromes=syn[sh].tolist()))
    res['runs'].append(dict(salt=salt, status=s['status'], value_errors=s['value_errors'],
                            phase_errors=s['phase_errors'], toffoli=s['toffoli_count'], score=s['score'],
                            seconds=round(time.time() - t0, 1), failures=fails))
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res['runs'][-1]), flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
