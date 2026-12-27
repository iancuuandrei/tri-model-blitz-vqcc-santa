# SPDX-License-Identifier: Apache-2.0
"""Is a failing DQI input deterministic?  Replays each failing syndrome of a census file in all 256 lanes of an engine
batch (random masks, several simulator seeds) and counts value errors / phase errors.  Input-determined failures fail
in every lane; measurement-dependent ones in a fraction of lanes.

usage: failure_determinism.py CIRCUIT.kmb census.json [--seeds 4]
"""
import json, sys
import numpy as np
from kickmix_engine.dqi import DQITask, pack_rows
from kickmix_engine import seed_words, run_batches, words_to_bools

kmb, census = sys.argv[1], json.load(open(sys.argv[2]))
nseeds = int(sys.argv[sys.argv.index('--seeds') + 1]) if '--seeds' in sys.argv else 4
task = DQITask(kmb); task.prepare()
spec = task.spec
rng = np.random.default_rng(12345)
for run in census['runs']:
    for f in run.get('failures', []):
        syn = np.array([f['syndromes']] * 256, dtype=np.int64)
        res = []
        for s in range(nseeds):
            mbuc = rng.integers(0, 4095, size=(256, spec.m), endpoint=True, dtype=np.int64)
            qin = pack_rows(syn, spec.degree)[None]
            bin_ = pack_rows(mbuc, spec.degree)[task.e_keep][None]
            sim = np.stack([seed_words(int(rng.integers(1, 2**62)))])
            r = run_batches(task.prog, sim, task.syn_ids, qin, task.e_compact, bin_, threads=2)
            val = words_to_bools(np.asarray(r['val_err']).reshape(1, 4))[0]
            res.append(int(val.sum()))
        print(json.dumps(dict(salt=run['salt'], batch=f['batch'], shot=f['shot'], weight=f['weight'],
                              value_error_lanes_per_seed=res)), flush=True)
