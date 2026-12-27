# SPDX-License-Identifier: Apache-2.0
"""Probe register values inside a traced (spy.py) DQI circuit without changing its computation.

A probe copies the qubits of one traced call argument, at that call's entry tag ('@c<k>') or exit tag ('@r<k>'), into
fresh spy qubits (ids >= the circuit width) with CX gates. CX copies onto fresh |0> qubits leave every original qubit
and the phase unchanged, so all original values are those of the unmodified circuit; the spy qubits are read from the
engine's final-state dump (they are never cleaned, so the engine's own value-error flag is meaningless here).

library use:
    P = Probe(kmb_path, pkl_path)
    P.add(k, 'argname', where='c'|'r')  -> probe id
    vals = P.run(census_json, lanes=256)  -> {probe id: int array [lanes]}, failing lanes first
"""
import json, os, pickle, sys
import numpy as np
import kickmix_engine as E
from kickmix_engine.dqi import DQITask, pack_rows
from kmbcut import Cutter, K, tag_index


def flatten(x):
    if isinstance(x, int):
        return [x]
    out = []
    for y in x:
        out += flatten(y)
    return out


class Calls:
    """Compact trace view (spy_compact.py output): calls[k] -> [name, file, line, depth, args or None]."""
    def __init__(self, compact):
        c = np.load(os.path.join(compact, 'calls.npz'))
        meta = json.load(open(os.path.join(compact, 'names.json')))
        self.names, self.files = meta['names'], meta['files']
        self.stage_names, self.stage_ops = meta['stages'], np.array(meta['stage_ops'])
        self.name, self.fil, self.line, self.depth = c['name'], c['fil'], c['line'], c['depth']
        self.c_op, self.r_op, self.parent, self.stage = c['c_op'], c['r_op'], c['parent'], c['stage']
        self.args = pickle.load(open(os.path.join(compact, 'args.pkl'), 'rb'))

    def __len__(self):
        return len(self.name)

    def __getitem__(self, k):
        return [self.names[self.name[k]], self.files[self.fil[k]], int(self.line[k]), int(self.depth[k]),
                self.args.get(k)]


class Probe:
    def __init__(self, kmb, compact):
        self.cut = Cutter(kmb)
        self.calls = Calls(compact)
        self.probes = []  # (op index, [qubit ids], label)

    def op_of(self, where, k):
        return int(self.calls.c_op[k] if where == 'c' else self.calls.r_op[k])

    def add_ids(self, op, ids, label):
        self.probes.append((int(op), [int(x) for x in ids], label))
        return len(self.probes) - 1

    def add(self, k, arg, where='c', label=None):
        ids = flatten(self.calls[k][4][arg])
        return self.add_ids(self.op_of(where, k), ids, label or f'{self.calls[k][0]}#{k}.{arg}@{where}')

    def build(self, path):
        k = self.cut.k
        t = k.op_types
        nq = k.num_qubits
        order = sorted(range(len(self.probes)), key=lambda i: self.probes[i][0])
        spy_base = {}
        nxt = nq
        for i in order:
            spy_base[i] = nxt
            nxt += len(self.probes[i][1])
        # condition depth check at insertion points
        depth = self.cut.condition_depth_at([self.probes[i][0] + 1 for i in order])
        self.skipped = set()
        keep = []
        for i, dd in zip(order, depth):
            if dd:
                self.skipped.add(i)       # inside a PUSH_CONDITION block (phase-fixup helpers): not probed
            else:
                keep.append(i)
        order = keep
        c2 = self.cut.c2
        segs_t, segs_q0, segs_q1 = [], [], []
        prev = 0
        qq0, qq1 = k.stream('qq0'), k.stream('qq1')
        for i in order:
            op, ids, _ = self.probes[i]
            # insert after the tag op itself (tag at index op): split at op+1
            cut = op + 1
            segs_t.append(np.asarray(t[prev:cut]))
            segs_q0.append(np.asarray(qq0[c2[prev]:c2[cut]]))
            segs_q1.append(np.asarray(qq1[c2[prev]:c2[cut]]))
            n = len(ids)
            segs_t.append(np.full(n, 0x21, dtype=np.uint8))
            segs_q0.append(np.asarray(ids, dtype='<u4'))
            segs_q1.append(np.arange(spy_base[i], spy_base[i] + n, dtype='<u4'))
            prev = cut
        segs_t.append(np.asarray(t[prev:]))
        segs_q0.append(np.asarray(qq0[c2[prev]:]))
        segs_q1.append(np.asarray(qq1[c2[prev]:]))
        ot = np.concatenate(segs_t)
        ot = ot[ot != K.INFO_TAG]   # tags have no effect on simulation; drop them (13M+ in a traced build)
        st = {n: np.asarray(k.stream(n)) for n in ['qqq0', 'qqq1', 'qqq2', 'q0', 'b0', 'bc']}
        st['qq0'] = np.concatenate(segs_q0).astype('<u4')
        st['qq1'] = np.concatenate(segs_q1).astype('<u4')
        off, n_ang, _ = k.offsets['angles']
        ang = bytes(k.raw[off: off + 16 * n_ang])
        K.write_kmb(path, ot, st, ang, (), self.cut.registers, num_qubits=nxt, num_bits=k.num_bits)
        self.spy_base = spy_base
        return nxt

    def run(self, census, scratch, seed=0, threads=2, extra_syndromes=None):
        path = os.path.join(scratch, 'probe.kmb')
        nq = self.build(path)
        fails = []
        for r in json.load(open(census))['runs']:
            for f in r.get('failures', []):
                fails.append(f)
        if extra_syndromes is not None:
            fails += [dict(syndromes=list(map(int, s))) for s in extra_syndromes]
        task = DQITask(path)
        task.prepare()
        v, spec = task.v, task.spec
        tables = v.FieldTables(v.km.GF2Field(spec.degree))
        wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        rng = np.random.default_rng(424242 + seed)
        syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
        for i, f in enumerate(fails):
            syn[i] = np.array(f['syndromes'], dtype=np.int64)
        qin = pack_rows(syn, spec.degree)[None]
        bin_ = pack_rows(mbuc, spec.degree)[task.e_keep][None]
        r = E.run_batches(task.prog, np.stack([E.seed_words(9000 + seed)]), task.syn_ids, qin, task.e_compact, bin_,
                          threads=threads, dump=True)
        q = np.asarray(r['dump_q'][0])
        bits = np.unpackbits(np.ascontiguousarray(q).view(np.uint8).reshape(q.shape[0], 32), axis=-1,
                             bitorder='little').astype(np.int64)
        out = {}
        for i, (op, ids, label) in enumerate(self.probes):
            if i not in self.spy_base:
                continue
            base = self.spy_base[i]
            nw = (len(ids) + 11) // 12
            val = np.zeros((nw, 256), dtype=np.int64)   # 12-bit chunks in argument order
            for j in range(len(ids)):
                val[j // 12] |= bits[base + j] << (j % 12)
            out[i] = val
        self.syndromes = syn
        self.nfail = len(fails)
        os.remove(path)
        return out
