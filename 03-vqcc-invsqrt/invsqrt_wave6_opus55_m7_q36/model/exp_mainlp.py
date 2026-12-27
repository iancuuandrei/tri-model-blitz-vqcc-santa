# MAIN tail precision: exact DIVs (F1=F2=20) + ideal HO, MAIN variants -> 32-rotation LP margin
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR, hofit as HF
from lp7 import lp_word
t0 = time.time()
ch = HF.chain_pats(20, 'round', 20, 'round', TR.make)
A, d, k = ch['A'], ch['d'], ch['k']
# A here is 2 P_mid with 20 extra bits?  P_from uses mid_value2 of the digits only (18 digits): F2 only shifts V
Nreg = np.round(A + C.ho_ideal_C(A)).astype(np.int64)
print('setup', f'{time.time()-t0:.0f}s', flush=True)
variants = {
    'F3=8 exact': (8, None),
    'F3=0 round': (0, TR.make('round')),
    'F3=0 lin(s,~s)': (0, TR.make_lin([(0, 0, 0, 1), (1, 0, 0, 1)])),
    'F3=0 lin(d^s)': (0, TR.make_lin([(0, 1, 0, 1)])),
    'F3=0 tracked': (0, TR.make('tracked')),
    'F3=0 neon': (0, TR.make('neon')),
    'F3=1 round': (1, TR.make('round')),
}
for name, (F3, rule) in variants.items():
    S3 = C.nr_div(((1 << 27) + Nreg) << F3, d, [t + F3 for t in range(18, -8, -1)], rule)
    W, Yfl = C.word_floor(S3, k)
    t1 = time.time()
    r = lp_word(W, n_rot=32)
    print(f'{name:16s}: margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]} ({time.time()-t1:.0f}s)', flush=True)
