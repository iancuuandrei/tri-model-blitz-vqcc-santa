import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
du = (uk // 65536).astype(np.int64); deu = (uk % 65536 - 32768).astype(np.int64)
D1ex = deu.astype(np.float64) / du
Pex = -(deu.astype(np.float64) * 2.0 ** 21) / (du.astype(np.float64) ** 2)
def mk(nm):
    if nm in ('round', 'neon', 'tracked'):
        return TR.make(nm)
    return TR.make_family(nm)
for r1 in ('lin12', 'mux', 'muxref', 'tracked'):
    S1, R1 = C.nr_div(deu << 4, du, [t + 4 for t in range(5, -13, -1)], mk(r1), return_R=True)
    e1 = (C.mid_value2(S1) * 2.0 ** -13 - D1ex) * 2 ** 13
    V = C.div2_dividend(S1)
    print(f'DIV1 {r1:8s}: D1 err [{e1.min():.2f},{e1.max():.2f}] Rfinal [{R1.min()},{R1.max()}]', flush=True)
    for r2 in ('lin12', 'mux', 'muxref', 'tracked'):
        S2, R2 = C.nr_div(V, du, [t - 8 for t in range(17, -1, -1)], mk(r2), return_R=True)
        e = C.mid_value2(S2) / 2.0 - Pex
        print(f'     DIV2 {r2:8s}: P err [{e.min():.2f},{e.max():.2f}] (centered half-range {(e.max()-e.min())/2:.2f}) Rfinal [{R2.min()},{R2.max()}]', flush=True)
