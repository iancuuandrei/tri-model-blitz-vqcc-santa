import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
# work on unique (d, delta) pairs only (much fewer than 3.1M)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk, inv = np.unique(key, return_inverse=True)
du = (uk // 65536).astype(np.int64); deu = (uk % 65536 - 32768).astype(np.int64)
print('unique (d,delta)', len(uk), flush=True)
D1ex = deu.astype(np.float64) / du
Pex = -(deu.astype(np.float64) * 2.0 ** 21) / (du.astype(np.float64) ** 2)
for F1 in (4, 5, 6):
    for r1 in ('round', 'neon', 'tracked'):
        S1, R1 = C.nr_div(deu << F1, du, [t + F1 for t in range(5, -13, -1)], TR.make(r1), return_R=True)
        D1m = C.mid_value2(S1).astype(np.float64) * 2.0 ** -13
        e1 = (D1m - D1ex) * 2 ** 13
        u, c = np.unique(R1, return_counts=True)
        print(f'DIV1 F1={F1} {r1:8s}: D1 err (2^-13 units) [{e1.min():.2f},{e1.max():.2f}] rms {np.sqrt((e1**2).mean()):.3f} Rfinal {dict(zip(u.tolist()[:9], c.tolist()[:9]))}', flush=True)
        V = C.div2_dividend(S1)
        for r2 in ('round', 'tracked'):
            S2, R2 = C.nr_div(V, du, [t - 8 for t in range(17, -1, -1)], TR.make(r2), return_R=True)
            P = C.mid_value2(S2).astype(np.float64) / 2
            e = P - Pex
            u2, c2 = np.unique(R2, return_counts=True)
            print(f'     DIV2 F2=0 18r {r2:8s}: P err [{e.min():.2f},{e.max():.2f}] rms {np.sqrt((e**2).mean()):.3f} R2final {dict(zip(u2.tolist()[:6], c2.tolist()[:6]))}', flush=True)
