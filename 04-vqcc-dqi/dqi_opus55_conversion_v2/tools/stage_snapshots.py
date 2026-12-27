# SPDX-License-Identifier: Apache-2.0
"""Quantum-state snapshots of a DQI circuit at its INFO_TAG stage boundaries, for failing and control lanes.

For every chosen boundary, the prefix [0, boundary) is cut (registers kept), compiled with kickmix-engine and run on
one 256-lane batch (failing syndromes first, then verifier draws), with dump=True. The bit-sliced qubit state of all
lanes is saved to OUT.npz as q_<boundary op index> (uint64 [num_qubits, 4]).

usage: stage_snapshots.py CIRCUIT.kmb CENSUS.json OUT.npz [--cuts tagidx,tagidx,...] [--end] [--threads 2]
"""
import argparse, json, os, time
import numpy as np
import kickmix_engine as E
from kickmix_engine.dqi import DQITask, pack_rows
from kmbcut import Cutter

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('census'); ap.add_argument('out')
ap.add_argument('--cuts', default='')
ap.add_argument('--ops', default='', help='explicit op indices (comma separated)')
ap.add_argument('--end', action='store_true')
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--scratch', default=os.path.expanduser('~/opus55_conv_v2'))
a = ap.parse_args()

fails = []
for r in json.load(open(a.census))['runs']:
    for f in r.get('failures', []):
        fails.append(f)
cut = Cutter(a.kmb)
points = []
if a.cuts:
    points += [int(cut.tag_ops[int(i)]) for i in a.cuts.split(',')]
if a.ops:
    points += [int(x) for x in a.ops.split(',')]
if a.end:
    points.append(len(cut.k.op_types))
v = None
res = {}
for b in points:
    t0 = time.time()
    path = os.path.join(a.scratch, f'prefix_{b}.kmb')
    cut.write(path, 0, b)
    task = DQITask(path)
    task.prepare()
    if v is None:
        v, spec = task.v, task.spec
        tables = v.FieldTables(v.km.GF2Field(spec.degree))
        wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        rng = np.random.default_rng(424242 + a.seed)
        syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
        for i, f in enumerate(fails):
            syn[i] = np.array(f['syndromes'], dtype=np.int64)
        res['syndromes'] = syn
    qin = pack_rows(syn, spec.degree)[None]
    bin_ = pack_rows(mbuc, spec.degree)[task.e_keep][None]
    r = E.run_batches(task.prog, np.stack([E.seed_words(9000 + a.seed)]), task.syn_ids, qin, task.e_compact, bin_,
                      threads=a.threads, dump=True)
    res[f'q_{b}'] = np.asarray(r['dump_q'][0])
    res[f'tof_{b}'] = np.asarray(r['toffoli_count'])
    os.remove(path)
    print(json.dumps(dict(boundary=b, seconds=round(time.time() - t0, 1),
                          toffoli=int(np.asarray(r['toffoli_count'])[0]))), flush=True)
    np.savez_compressed(a.out, nfail=len(fails), syn_ids=np.asarray(task.syn_ids), **res)
