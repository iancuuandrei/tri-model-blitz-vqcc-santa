#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact functional-dependency probes on the wire state of an invsqrt circuit (all 3,133,452 x, HMR outcomes 0).

  python depend.py CIRCUIT.kmx CUT [CUT ...] [--live LIVE.npz] [--targets q1,q2] [--ban q3,q4]

For each cut (op index; the state BEFORE that op) and each live non-target candidate, tests whether the target
wire's value is a function of the other live wires (all x), and if so greedily shrinks the support (several
orders) and prints the smallest support found and its size. Library: state_at(), determined(), shrink().
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402


def states_at(path, cuts, outcome='zero'):
    """dict cut -> (nq, n) bool array of wire values before op `cut` (all legal x)."""
    ops, header, xq, nq = B.load(path)
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome=outcome)
    out = {}
    for c in sorted(cuts):
        sim.run(c)
        out[c] = np.array([B.unpack_bits(sim.q[w], sim.n) for w in range(nq)])
    return out, ops, xq, nq


def key_of(vals, wires):
    k = np.zeros(vals.shape[1], np.uint64)
    for j, w in enumerate(wires):
        k |= vals[w].astype(np.uint64) << np.uint64(j)
    return k


def determined(vals, target, wires):
    """True if vals[target] is a function of vals[wires] on every row; also returns #conflicting rows."""
    if not wires:
        t = vals[target]
        return bool(t.all() or (~t).all()), 0
    k = key_of(vals, wires)
    t = vals[target].astype(np.uint64)
    kk = (k << np.uint64(1)) | t if len(wires) < 63 else None
    if kk is None:
        raise ValueError('too many wires')
    u = np.unique(kk)
    base = u >> np.uint64(1)
    dup = base[1:] == base[:-1]
    return (not dup.any()), int(dup.sum())


def shrink(vals, target, wires, orders=3, seed=0):
    rng = np.random.default_rng(seed)
    best = list(wires)
    for o in range(orders):
        cur = list(wires)
        seq = list(cur)
        if o == 1:
            seq = seq[::-1]
        elif o >= 2:
            rng.shuffle(seq)
        for w in seq:
            trial = [v for v in cur if v != w]
            if determined(vals, target, trial)[0]:
                cur = trial
        if len(cur) < len(best):
            best = cur
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit')
    ap.add_argument('cuts', type=int, nargs='+')
    ap.add_argument('--live', default=None, help='liveness npz from liveness.py (busy wires); default: nonzero wires')
    ap.add_argument('--targets', default=None)
    ap.add_argument('--ban', default='')
    ap.add_argument('--orders', type=int, default=3)
    a = ap.parse_args()
    st, ops, xq, nq = states_at(a.circuit, a.cuts)
    live = np.load(a.live) if a.live else None
    ban = {int(s[1:]) for s in a.ban.split(',') if s}
    for c in a.cuts:
        vals = st[c]
        if live is not None:
            lw = [w for w in range(nq) if live['nz'][c, w]]
        else:
            lw = [w for w in range(nq) if vals[w].any()]
        targets = [int(s[1:]) for s in a.targets.split(',')] if a.targets else lw
        print(f'cut {c}: {len(lw)} nonzero wires: {" ".join("q%d" % w for w in lw)}', flush=True)
        for t in targets:
            others = [w for w in lw if w != t and w not in ban]
            ok, nbad = determined(vals, t, others)
            if not ok:
                print(f'  q{t}: INFORMATION (undetermined on {nbad} key groups given all {len(others)} others)', flush=True)
                continue
            sup = shrink(vals, t, others, orders=a.orders)
            print(f'  q{t}: function of others; support {len(sup)}: {" ".join("q%d" % w for w in sup)}', flush=True)


if __name__ == '__main__':
    main()
