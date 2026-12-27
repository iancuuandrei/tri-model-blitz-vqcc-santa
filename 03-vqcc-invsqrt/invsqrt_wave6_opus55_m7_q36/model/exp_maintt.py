# truth tables for MAIN folded frames: forward f_i(A, top_before) and undo g_i(A, top_after) for y3, y4, y5
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2); Cf = C.ho_ideal_C(P2)
Nreg = np.round(P2 + Cf).astype(np.int64) - 2048
A = (d >> 1) & 127
M24 = (1 << 24) - 1
def s24(v):
    v = v & M24
    return np.where(v >= (1 << 23), v - (1 << 24), v)
Rt = (1 << 27) + 2048 + Nreg
reg = s24(2048 + Nreg)
tabs = {}
for i, t in enumerate(range(18, 13, -1), start=1):
    yi = (Rt < 0).astype(np.int64)
    topb = ((reg & M24) >> 23) & 1
    sgn = 1 - 2 * yi
    Rt = Rt - sgn * (d << t)
    reg = s24(reg - sgn * (d << t))
    topa = ((reg & M24) >> 23) & 1
    if i >= 3:
        for nm, tp in (('fwd', topb), ('undo', topa)):
            key = A * 2 + tp
            tt = {}
            for kk in np.unique(key):
                v = np.unique(yi[key == kk])
                assert len(v) == 1, (i, nm, kk, v)
                tt[int(kk)] = int(v[0])
            tabs[(i, nm)] = tt
            ones = sorted(kk for kk, v in tt.items() if v == 1)
            zeros = sorted(kk for kk, v in tt.items() if v == 0)
            print(f'y{i} {nm}: {len(tt)} cases, ones {len(ones)}', flush=True)
            # summarize by d value: for each A, list (top -> y)
            summ = {}
            for kk, v in tt.items():
                summ.setdefault(kk >> 1, {})[kk & 1] = v
            # find A where y depends on top
            dep = [a for a, m in summ.items() if len(set(m.values())) > 1]
            print(f'   A values where y depends on top: {[(a, 2*a+257+1 - 1) for a in dep][:20]}', flush=True)
            # threshold structure: y as function of A when independent
            ind = sorted((a, list(m.values())[0]) for a, m in summ.items() if len(set(m.values())) == 1)
            trans = [ind[j][0] for j in range(1, len(ind)) if ind[j][1] != ind[j - 1][1]]
            print(f'   transitions of y over A (independent part): {trans}', flush=True)
import pickle
pickle.dump(tabs, open(r'..\analysis\main_frame_tabs.pkl', 'wb'))
