# truncation configs: DIV1 F1, DIV2 F2 (round carries), ideal HO (rounded), exact MAIN, floor word; LP margins
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
from lp7 import lp_word
t0 = time.time()
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
cfgs = [(20, 20, 'exact'), (5, 1, 'F1=5 F2=1'), (4, 1, 'F1=4 F2=1'), (5, 0, 'F1=5 F2=0'), (6, 1, 'F1=6 F2=1')]
which = sys.argv[1:] if len(sys.argv) > 1 else None
for F1, F2, lab in cfgs:
    if which and lab.split()[0] not in which and lab not in which:
        continue
    S1 = C.div1(delta, d, F1=F1)
    V = C.div2_dividend(S1)
    S2 = C.div2(V, d, F2=F2)
    P2 = C.P_from(S2)
    Pex = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
    Cf = C.ho_ideal_C(P2)
    Nreg = np.round(P2 + Cf).astype(np.int64)
    N = (1 << 27) + Nreg
    S3 = C.main_div(N, d, F3=8)
    W, Yfl = C.word_floor(S3, k)
    Yex = 2.0 ** 36 / np.sqrt(n.astype(np.float64))
    print(f'[{lab}] P err {np.min(P2/2-Pex):.3f}..{np.max(P2/2-Pex):.3f}  Yfl-ex {np.min(Yfl-Yex):.3f}..{np.max(Yfl-Yex):.3f}', flush=True)
    for nr in (32,):
        t1 = time.time()
        r = lp_word(W, n_rot=nr)
        print(f'[{lab}] {nr} rot: margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]} ({time.time()-t1:.0f}s)', flush=True)
