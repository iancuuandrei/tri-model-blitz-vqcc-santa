# MAIN top signs y3..y8 (rows 16..11): dependence on d and N_reg top bits / later signs
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
P2 = C.P_from(S2); Cf = C.ho_ideal_C(P2)
K = 0
Nreg = np.round(P2 + Cf).astype(np.int64) - 2048      # 20-bit signed register value (N = 2^27 + 2048 + Nreg)
print('Nreg range', Nreg.min(), Nreg.max(), -(1 << 19), (1 << 19) - 1)
N = (1 << 27) + 2048 + Nreg
S3 = C.main_div(N, d, F3=8)        # signs for rows t = 18..-7, then final
y = {i + 1: S3[i].astype(np.int64) for i in range(len(S3))}   # y1 = row 18's sign
print('y1 const', y[1].min(), y[1].max(), 'y2 const', y[2].min(), y[2].max())
A = d >> 1 & 127   # Q0..Q6 as a 7-bit number
nb = Nreg & ((1 << 20) - 1)
def is_func(target, *keys):
    key = np.zeros(len(target), np.int64)
    for kk, nbits in keys:
        key = (key << nbits) | kk
    # target must be constant per key
    order = np.argsort(key, kind='stable')
    ks = key[order]; ts = target[order]
    brk = np.r_[True, ks[1:] != ks[:-1]]
    grp = np.cumsum(brk) - 1
    mn = np.minimum.reduceat(ts, np.flatnonzero(brk)); mx = np.maximum.reduceat(ts, np.flatnonzero(brk))
    bad = int((mn != mx).sum())
    return bad, int(brk.sum())
for name, tgt in (('y3', y[3]), ('y4', y[4]), ('y5', y[5]), ('y6', y[6]), ('y7', y[7])):
    for nt in (1, 2, 3, 4, 5):
        top = nb >> (20 - nt)
        bad, ng = is_func(tgt, (A, 7), (top, nt))
        print(f'{name} = f(d, Nreg top {nt} bits): conflicting keys {bad} of {ng}', flush=True)
    for later in range(4, 10):
        if later <= int(name[1:]):
            continue
        bad, ng = is_func(tgt, (A, 7), (y[later], 1))
        print(f'{name} = f(d, y{later}): conflicting keys {bad} of {ng}', flush=True)
print('--- forward-readable tests: y_i vs (d, top bits of the mod-2^24 register before row i) ---')
M24 = (1 << 24) - 1
def s24(v):
    v = v & M24
    return np.where(v >= (1 << 23), v - (1 << 24), v)
Rt = (1 << 27) + 2048 + Nreg    # true N
reg = s24(2048 + Nreg)          # register mod 2^24 (2^27 vanishes)
sig = {}
for i, t in enumerate(range(18, 11, -1), start=1):
    yi = (Rt < 0).astype(np.int64)
    if i >= 3:
        for nt in (1, 2, 3, 4):
            top = (reg & M24) >> (24 - nt)
            bad, ng = is_func(yi, (A, 7), (top, nt))
            print(f'y{i} = f(d, reg top {nt} bits) before row {t}: conflicts {bad} of {ng}', flush=True)
    sgn = 1 - 2 * yi
    Rt = Rt - sgn * (d << t)
    reg = s24(reg - sgn * (d << t))
