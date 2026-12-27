import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
Pex = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
def run(F1, rule1, F2, rule2, rows2=18):
    S1 = C.nr_div(delta << F1, d, [t + F1 for t in range(5, -13, -1)], TR.make(rule1))
    V = C.div2_dividend(S1)
    t_lo = 17 - rows2 + 1
    S2, R2 = C.nr_div(V << F2, d, [t - 8 + F2 for t in range(17, t_lo - 1, -1)], TR.make(rule2), return_R=True)
    q = C.odd_value(S2[:-1]); qf = 2 * q + (1 - 2 * S2[-1].astype(np.int64))   # units 2^(t_lo-1)
    P = qf.astype(np.float64) * 2.0 ** (t_lo - 1)
    u, c = np.unique(R2, return_counts=True)
    err = P - Pex
    return err.min(), err.max(), np.sqrt((err**2).mean()), dict(zip(u.tolist()[:8], c.tolist()[:8]))
for F1 in (4, 5):
    for r1 in ('round', 'neon', 'tracked'):
        for (F2, rows2) in ((0, 18), (0, 17), (1, 18)):
            for r2 in ('round', 'neon', 'tracked'):
                lo, hi, rms, R = run(F1, r1, F2, r2, rows2)
                print(f'F1={F1} {r1:8s} F2={F2} rows2={rows2} {r2:8s}: P err [{lo:6.2f},{hi:6.2f}] rms {rms:.3f}  R2final {R}', flush=True)
