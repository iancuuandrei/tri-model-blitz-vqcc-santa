# SPDX-License-Identifier: Apache-2.0
"""Free riding patterns (flips of fractional loads at birth) per class k=8 / k=9. Run from work/src."""
import sys, itertools
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '../../tools')
import importlib.util
spec = importlib.util.spec_from_file_location('pb', '../../tools/probe_born_lib.py')
pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
x, kr, qi, di, tol, MARGIN = pb.x, pb.kr, pb.qi, pb.di, pb.tol, pb.MARGIN
res = {}
for cls in (8, 9):
    f = (kr == cls).astype(np.int64)
    sel = (kr == cls) & (x >= 4)
    for pat in range(1, 32):
        pert = {-(b + 1): f for b in range(5) if pat >> b & 1}
        for dm in (0, 1, 2, 3):
            s, _ = pb.div1p(qi, di, pert)
            D = pb.M.div2_dividend(s, np.zeros_like(kr)) ^ (f * dm)
            y, r, ok = pb.finish(D)
            E = np.abs(pb.errs(y)); best = E.min(axis=0)
            need = (tol.astype(np.int64) - best) >= MARGIN
            bad = np.flatnonzero(sel & ~(need & ok))
            ratio = best / tol.astype(np.float64)
            res[(cls, pat, dm)] = (len(bad), [int(x[b]) for b in bad], float(ratio[sel].max()))
    print('class', cls)
    for (c, pat, dm), (nb, bl, mr) in sorted(res.items(), key=lambda t: (t[1][0], t[1][2])):
        if c == cls and nb <= 3:
            print(f'  flips at positions {[-(b+1) for b in range(5) if pat>>b&1]} D^={dm}: bad={nb} {bl} maxratio={mr:.3f}')
