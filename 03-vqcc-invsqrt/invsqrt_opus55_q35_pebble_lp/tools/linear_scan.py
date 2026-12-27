#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Free (CNOT-only) park scan: for every run at live width >= LEVEL and every wire w idle across it (previous touch p,
next touch n), test on ALL legal x (outcome-0 branch) whether w's value at cut p+1 is a GF(2)-affine function of the
wires that are live and untouched over [p+1, n). If so, w can be cleared by CNOTs (and an X) right after p and
restored by the same CNOTs right before n: 0 Toffolis, one wire less over the span. Also reports constant spans.

  python linear_scan.py CIRCUIT.kmx LIVE.npz [LEVEL]
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402
from plateaus import runs_of  # noqa: E402


def first_bit(v):
    nz = np.flatnonzero(v)
    if len(nz) == 0:
        return None
    wi = int(nz[0])
    word = int(v[wi])
    return wi * 64 + ((word & -word).bit_length() - 1)


def in_affine_span(target, vecs, ones):
    """GF(2) membership of target in span(vecs + [ones]); vectors are packed uint64 arrays. Returns combo or None."""
    basis = []  # (pivot, vec, combo set)
    for idx, v in enumerate(list(vecs) + [ones]):
        v = v.copy()
        combo = {idx}
        for piv, bv, bc in basis:
            if (int(v[piv // 64]) >> (piv % 64)) & 1:
                v ^= bv
                combo ^= bc
        p = first_bit(v)
        if p is not None:
            basis.append((p, v, combo))
    t = target.copy()
    combo = set()
    for piv, bv, bc in basis:
        if (int(t[piv // 64]) >> (piv % 64)) & 1:
            t ^= bv
            combo ^= bc
    if t.any():
        return None
    return combo


def main():
    path, livep = sys.argv[1], sys.argv[2]
    level = int(sys.argv[3]) if len(sys.argv) > 3 else None
    ops, header, xq, nq = B.load(path)
    L = np.load(livep)
    width, busy, touched, nz = L['width'], L['busy'], L['touched'], L['nz']
    level = level or int(width.max())
    rs = runs_of(width >= level)
    touch_ops = [np.where(touched[:, w])[0] for w in range(nq)]
    spans = defaultdict(list)
    for (a, b) in rs:
        for w in range(nq):
            if not busy[a:b, w].any():
                continue
            t = touch_ops[w]
            if ((t >= a) & (t < b)).any():
                continue
            prev = t[t < a]
            nxt = t[t >= b]
            p = int(prev[-1]) if len(prev) else -1
            n = int(nxt[0]) if len(nxt) else len(ops)
            spans[(w, p, n)].append((a, b))
    by_cut = defaultdict(list)
    for (w, p, n), cov in spans.items():
        by_cut[p + 1].append((w, n, cov))
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero')
    ones = sim.valid
    t0 = time.time()
    covered = set()
    hits = []
    for cut in sorted(by_cut):
        sim.run(cut)
        for (w, n, cov) in by_cut[cut]:
            stable = [v for v in range(nq) if v != w and nz[cut, v] and not touched[cut:n, v].any()]
            combo = in_affine_span(sim.q[w], [sim.q[v] for v in stable], ones)
            if combo is not None:
                names = ['1' if i == len(stable) else 'q%d' % stable[i] for i in sorted(combo)]
                hits.append((w, cut - 1, n, cov, names))
                covered |= set(cov)
                print(f'q{w} span ({cut - 1}..{n}) covers {len(cov)} runs: AFFINE = {" ^ ".join(names) or "0"}',
                      flush=True)
    print(f'{len(rs)} runs; {len(covered)} covered by free (affine) parks; {len(hits)} spans; {time.time() - t0:.1f} s')
    unc = [r for r in rs if r not in covered]
    print('uncovered runs (first 40):', unc[:40])


if __name__ == '__main__':
    main()
