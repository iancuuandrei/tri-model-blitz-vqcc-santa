# LP margin for DIV configs with smart tail rules, ideal HO (rounded), exact MAIN, floor word, 32 rotations
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR
from lp7 import lp_word
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
for spec in sys.argv[1:]:
    F1, r1, F2, r2 = spec.split(',')
    F1 = int(F1); F2 = int(F2)
    S1 = C.nr_div(delta << F1, d, [t + F1 for t in range(5, -13, -1)], TR.make(r1))
    V = C.div2_dividend(S1)
    S2 = C.nr_div(V << F2, d, [t - 8 + F2 for t in range(17, -1, -1)], TR.make(r2))
    P2 = C.P_from(S2)
    Pex = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
    Cf = C.ho_ideal_C(P2)
    for off in (0,):
        Nreg = np.round(P2 + Cf + off).astype(np.int64)
        S3 = C.main_div((1 << 27) + Nreg, d, F3=8)
        W, Yfl = C.word_floor(S3, k)
        t1 = time.time()
        r = lp_word(W, n_rot=32)
        e = P2 / 2 - Pex
        print(f'[{spec} off={off}] P err [{e.min():.2f},{e.max():.2f}] 32rot margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]} ({time.time()-t1:.0f}s)', flush=True)
