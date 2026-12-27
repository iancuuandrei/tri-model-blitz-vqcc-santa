#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Park-and-rebuild scan: for every run of ops at live width >= LEVEL (liveness.py profile), every wire that is idle
across the run (untouched from its previous touch p to its next touch n) is a candidate to be erased just after p and
rebuilt just before n. The rebuild is possible iff the wire's value at p+1 is a function of the wires that are live
and untouched over [p+1, n) (their values are the same at both ends). Exact on all legal x (outcome-0 branch).
Candidates are scanned in op order with one simulator pass (states are taken and dropped cut by cut).

  python park_scan.py CIRCUIT.kmx LIVE.npz [LEVEL] [--min-runs K]
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402
import depend as D  # noqa: E402
from plateaus import runs_of  # noqa: E402


def main():
    path, livep = sys.argv[1], sys.argv[2]
    level = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else None
    min_runs = int(sys.argv[sys.argv.index('--min-runs') + 1]) if '--min-runs' in sys.argv else 1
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
    spans = {k: v for k, v in spans.items() if len(v) >= min_runs}
    print(f'{len(rs)} runs at >= {level}; {len(spans)} idle spans covering >= {min_runs} runs', flush=True)
    at_restore = '--at-restore' in sys.argv
    by_cut = defaultdict(list)
    for (w, p, n), cov in spans.items():
        if at_restore:
            by_cut[n].append((w, p + 1, cov))      # value read at the restore cut (untouched since p+1)
        else:
            by_cut[p + 1].append((w, n, cov))
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero')
    t0 = time.time()
    found = []
    for cut in sorted(by_cut):
        sim.run(cut)
        vals = np.array([B.unpack_bits(sim.q[w], sim.n) for w in range(nq)])
        for (w, n, cov) in by_cut[cut]:
            if at_restore:                          # every wire live at the restore cut may feed the rebuild
                stable = [v for v in range(nq) if v != w and nz[cut, v]]
            else:
                stable = [v for v in range(nq) if v != w and nz[cut, v] and not touched[cut:n, v].any()]
            ok, nbad = D.determined(vals, w, stable)
            if ok:
                sup = D.shrink(vals, w, stable, orders=2)
                found.append((w, cut - 1, n, len(cov), sup))
                print(f'q{w} idle (cut {cut}, other end {n}) covers {len(cov)} runs: REBUILDABLE from {len(sup)} stable wires: '
                      f'{" ".join("q%d" % s for s in sup)}', flush=True)
            else:
                print(f'q{w} idle (cut {cut}, other end {n}) covers {len(cov)} runs: information given {len(stable)} stable '
                      f'wires ({nbad} conflicts)', flush=True)
    print(f'done in {time.time() - t0:.1f} s; {len(found)} rebuildable spans')


if __name__ == '__main__':
    main()
