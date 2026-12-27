# SPDX-License-Identifier: Apache-2.0
"""k3-fold laboratory on the certified Q39 champion (own code, Apache-2.0).

Builds a folded op list from the champion:
  * re-encode the k flags after NORM:  k0^=k3, k1^=k3, k2^=k3  (k=8,9,10 -> patterns 7,6,5)
  * fold (ops inserted before original op F), unfold (ops inserted before original op U)
  * END prologue/epilogue around original ops [E0, E1): k3 must be on q35 there.  Either an ORACLE
    (the simulator writes q35 := [x<64] / clears it) or explicit recovery ops (text lists).
  * un-encode before NORM undo (original op N0).
Then runs qhdl_bitsim on all legal x and reports the contract.

Library use: build(...) -> (ops, marks); run(...)."""
import sys
import time

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import B, K3, MAX_X, load, pack, vals  # noqa: E402

ENC = ['CX q35 q23', 'CX q35 q24', 'CX q35 q34']
E0, E1, NORM_END, N0 = 6904, 7507, 415, 20641


def build(ops, fold, unfold, end_pro=None, end_epi=None, enc_at=NORM_END, unenc_at=N0, e0=E0, e1=E1):
    """fold/unfold: (orig_index, [op text]). end_pro/end_epi: list of op text or None (oracle).
    Returns new op list and dict of marks (new indices) for oracle snapshots."""
    ins = {}

    def add(i, lines, tag=None):
        ins.setdefault(i, []).append((lines, tag))
    add(enc_at, ENC)
    add(fold[0], fold[1])
    if end_pro is None:
        add(e0, [], 'oracle_set')
        add(e0, ENC)
    else:
        add(e0, end_pro)
    if end_epi is None:
        add(e1, ENC)
        add(e1, [], 'oracle_clear')
    else:
        add(e1, end_epi)
    add(unfold[0], unfold[1])
    add(unenc_at, ENC)
    new, marks = [], {}
    for i in range(len(ops) + 1):
        for lines, tag in ins.get(i, []):
            if tag:
                marks[tag] = len(new)
            new.extend(B.parse_line(t) for t in lines)
        if i < len(ops):
            new.append(ops[i])
    return new, marks


def run(new, marks, nq, xq, outcome='zero', count=False, probes=(), on_probe=None):
    sim = B.BitSim(new, num_qubits=nq, x_qubits=xq, outcome=outcome, count_toffoli=count)
    k3p = pack(K3)
    snaps = sorted(set(list(marks.values()) + list(probes)))

    def cb(i, s):
        if marks.get('oracle_set') == i:
            assert not s.q[35].any(), 'q35 not clean at END entry'
            s.q[35] = k3p.copy()
        if marks.get('oracle_clear') == i:
            bad = int(np.bitwise_count(s.q[35] ^ k3p).sum())
            assert bad == 0, f'q35 != k3 at END exit on {bad} rows'
            s.q[35][:] = 0
        if i in probes and on_probe:
            on_probe(i, s)
    sim.run(None, snaps, cb)
    return sim


def report(sim, tag=''):
    r = B.contract(sim)
    ok = r['x_restored'] and r['scratch_clean'] and r['dirty'] == 0
    return dict(tag=tag, ok_values=ok, **r)


def bad_rows(sim):
    """rows (x) where x is not restored or scratch is dirty."""
    bad = np.zeros(sim.n, bool)
    for k, qq in enumerate(sim.xq):
        ref = ((sim.rows >> k) & 1).astype(bool)
        bad |= vals(sim, qq) != ref
    xs = set(sim.xq)
    for w in range(sim.nq):
        if w not in xs:
            bad |= vals(sim, w)
    return np.where(bad)[0] + 1
