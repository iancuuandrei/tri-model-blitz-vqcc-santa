# single-group HO test: C depends only on P >> s (bucket), table = midrange of ideal C over the bucket (+ offset)
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
from lp7 import lp_word
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2)               # 2 P_mid (odd)
Cid = C.ho_ideal_C(P2)
P = P2 // 2                     # floor of P_mid
for s in (int(a) for a in sys.argv[1:]):
    b = P >> s
    # per bucket: min and max of ideal C over the FULL bucket range (not only reachable), use exact formula at ends
    lo = (b << s).astype(np.float64); hi = lo + (1 << s)
    Clo = C.ho_ideal_C((2 * lo).astype(np.int64)); Chi = C.ho_ideal_C((2 * hi).astype(np.int64))
    Ct = np.round((np.minimum(Clo, Chi) + np.maximum(Clo, Chi)) / 2)
    err = Ct - Cid
    print(f's={s}: HO err [{err.min():.2f},{err.max():.2f}] rms {np.sqrt((err**2).mean()):.2f}', flush=True)
    Nreg = (P2 + Ct).astype(np.int64)
    S3 = C.main_div((1 << 27) + Nreg, d, F3=8)
    W, Yfl = C.word_floor(S3, k)
    r = lp_word(W, n_rot=32)
    print(f's={s}: 32 rot margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]}', flush=True)
