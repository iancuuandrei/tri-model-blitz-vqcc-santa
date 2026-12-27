# HO variants with the circuit model (exact DIVs), LP margin at 32 rotations
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, howalsh as H, homodel as HM
from lp7 import lp_word
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
z = [S2[i].astype(np.int64) for i in range(18)]   # z for t = 17..0
f = S2[18].astype(np.int64)
Z = np.zeros(len(x), np.int64)
for i, t in enumerate(range(17, -1, -1)):
    Z |= z[i] << t
pat = 2 * Z + f
variant = sys.argv[1]
thr = float(sys.argv[2]); fq = int(sys.argv[3])
OFF = -2048
if variant == 'H2':      # f dropped, 2 slots
    patt = 2 * Z                       # f = 0 in the table
    T = H.table_ideal()
    c0, w = H.chi_coeffs(T)
    # restrict to terms not involving bit 0 (f)
    terms = [S for S in H.term_list(w, thr) if not (S & 1)]
    A = ((1 << 19) - 2 - 4 * Z)
    ft, order = 2, ('e', 'c')
else:                    # H1: P_mid, 1 slot (c hidden at bit 0), e folded exactly
    patt = pat
    T = H.table_ideal()
    c0, w = H.chi_coeffs(T)
    terms = list(H.term_list(w, thr))
    A = ((1 << 19) - 1 - 2 * pat)
    ft, order = 1, ('c',)
bits, const = HM.term_bits(c0 + OFF, w, terms, fq)
print(f'{variant} thr {thr} fq {fq}: terms {len(terms)} addend bits {len(bits)}', flush=True)
Nu, e, cc = HM.evaluate(patt, A, bits, const, fq, split=7, first_target=ft, slot_order=order)
Nreg = np.where(Nu >= (1 << 19), Nu - (1 << 20), Nu)
Pid = (1 << 18) - 0.5 - pat.astype(np.float64)
Nid = 2 * Pid + H.C_ideal(Pid) + OFF
err = Nreg - Nid
print(f'  N err [{err.min():.2f},{err.max():.2f}] mean {err.mean():.2f}  e rate {e.mean():.3f} c rate {cc.mean():.3f}', flush=True)
S3 = C.main_div((1 << 27) - OFF + Nreg, d, F3=8)
W, Yfl = C.word_floor(S3, k)
r = lp_word(W, n_rot=32)
print(f'  32 rot margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]}', flush=True)
