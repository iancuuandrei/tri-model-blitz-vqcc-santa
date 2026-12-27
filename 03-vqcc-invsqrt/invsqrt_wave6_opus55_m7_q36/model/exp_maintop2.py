# smallest feature sets (register top bits r23..r19 and d bits A0..A6) that determine the folded frames
import sys, itertools
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2); Cf = C.ho_ideal_C(P2)
Nreg = np.round(P2 + Cf).astype(np.int64)
A = (d >> 1) & 127
M24 = (1 << 24) - 1
def s24(v):
    v = v & M24
    return np.where(v >= (1 << 23), v - (1 << 24), v)
Rt = (1 << 27) + Nreg
reg = s24(Nreg)
def det(tgt, feats):
    kk = np.zeros(len(tgt), np.int64)
    for f in feats:
        kk = kk * 2 + f
    m = 1 << len(feats)
    c1 = np.bincount(kk, weights=tgt, minlength=m); c = np.bincount(kk, minlength=m)
    return int(np.sum((c1 > 0) & (c1 < c)))
for i, t in enumerate(range(18, 13, -1), start=1):
    yi = (Rt < 0).astype(np.int64)
    if i >= 3:
        feats = {f'r{b}': ((reg & M24) >> b) & 1 for b in range(19, 24)}
        feats.update({f'A{b}': (A >> b) & 1 for b in range(7)})
        names = list(feats)
        found = None
        for nf in range(1, 7):
            for combo in itertools.combinations(names, nf):
                if det(yi, [feats[c] for c in combo]) == 0:
                    found = combo
                    break
            if found:
                break
        print(f'y{i} fwd: minimal determining set {found}', flush=True)
    sgn = 1 - 2 * yi
    Rt = Rt - sgn * (d << t)
    reg = s24(reg - sgn * (d << t))
