# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the error patterns and syndromes of failing shots listed in verify_engine.py receipts, by replaying
the official sampler's RNG sequence for those batches (same calls, same order as verify_submission_dqi.sample_shots).
Writes a census-format JSON ({'runs': [{'salt':..., 'failures': [{..., 'syndromes': [...]}]}]}).
usage: failing_shots.py CIRCUIT_SHA256 OUT.json ENGINE_RECEIPT.json [...]"""
import json, sys
import numpy as np
from dqi import verify_submission_dqi as v

sha, out = sys.argv[1], sys.argv[2]
spec = v.ProblemSpecDQI.benchmark_instance()
tables = v.FieldTables(v.km.GF2Field(spec.degree))
wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2

def replay(rng_seed, batch_size=256):
    rng = np.random.default_rng(rng_seed)
    max_value = (1 << tables.degree) - 1
    weights = rng.choice(len(wp), size=batch_size, p=wp)
    rng.integers(0, max_value, size=(batch_size, spec.m), endpoint=True, dtype=np.int64)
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
    return weights, syndromes, pats

res = dict(circuit=sha, runs=[])
for path in sys.argv[3:]:
    r = json.load(open(path))
    assert r['circuit_sha256'] == sha
    salt = r['salt']
    base = v._initial_seed(sha, salt)
    starts = range(0, spec.num_shots, 256)
    seeds = np.random.SeedSequence(base, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
    fails = []
    for f in r.get('failures', []):
        rng_seed = int.from_bytes(seeds[f['batch'], 0], 'little')
        weights, syn, pats = replay(rng_seed)
        for kind in ('value', 'phase'):
            for sh in f[kind]:
                pos, vals = pats.get(int(sh), ([], []))
                fails.append(dict(batch=f['batch'], shot=int(sh), kind=kind, weight=int(weights[sh]), positions=pos,
                                  values=vals, syndromes=syn[sh].tolist()))
    res['runs'].append(dict(salt=salt, value_errors=r['value_errors'], phase_errors=r['phase_errors'], failures=fails))
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps([dict(salt=x['salt'], n=len(x['failures']), weights=[f['weight'] for f in x['failures']]) for x in res['runs']]))
