# fast: compress to unique (A, reg bits 17..23) per row, then search minimal determining feature sets
import sys, itertools, pickle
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
out = {}
for i, t in enumerate(range(18, 12, -1), start=1):
    yi = (Rt < 0).astype(np.int64)
    if i >= 3:
        top7 = ((reg & M24) >> 17) & 127
        key = (A << 7) | top7
        uk, idx = np.unique(key, return_index=True)
        # consistency of y per key
        yk = yi[idx]
        chk = np.zeros(1 << 14, np.int64) - 1
        ok = True
        for kk, yy in zip(key[::997], yi[::997]):
            pass
        Au = uk >> 7; tu = uk & 127
        feats = {f'r{17+b}': (tu >> b) & 1 for b in range(7)}
        feats.update({f'A{b}': (Au >> b) & 1 for b in range(7)})
        # verify y is a function of key
        m = {}
        bad = 0
        for kk, yy in zip(key, yi):
            pass
        names = list(feats)
        best = None
        for nf in range(1, 9):
            for combo in itertools.combinations(names, nf):
                kk2 = np.zeros(len(uk), np.int64)
                for f in combo:
                    kk2 = kk2 * 2 + feats[f]
                c1 = np.bincount(kk2, weights=yk, minlength=1 << nf); c = np.bincount(kk2, minlength=1 << nf)
                if not np.any((c1 > 0) & (c1 < c)):
                    best = combo
                    break
            if best:
                break
        print(f'y{i} (row {t}) fwd: {len(uk)} unique (A, r17..r23); minimal set {best}', flush=True)
        out[i] = (uk, yk)
    sgn = 1 - 2 * yi
    Rt = Rt - sgn * (d << t)
    reg = s24(reg - sgn * (d << t))
pickle.dump(out, open(r'..\analysis\main_frames_reg7.pkl', 'wb'))
