# HO design "2 passes, 2 slots": pass M (terms with a MID digit z5..z9, controls MID+TOP) -> carry c7 (slot 1);
# pass T (terms within TOP z10..z17 + cubic/singles) -> carry e (slot 0) folded into the top. f dropped (P_odd).
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, howalsh as H, tailrules as TR
from lp7 import lp_word
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
mode = sys.argv[1]          # 'exact' DIVs or rules spec 'F1,r1,r2'
thr = float(sys.argv[2]); fq = int(sys.argv[3]); keepf = int(sys.argv[4]) if len(sys.argv) > 4 else 0
if mode == 'exact':
    S1 = C.div1(delta, d, F1=20); V = C.div2_dividend(S1); S2 = C.div2(V, d, F2=20)
else:
    F1, r1, r2 = mode.split(',')
    mk = lambda nm: TR.make(nm) if nm in ('round', 'neon', 'tracked') else TR.make_family(nm)
    S1 = C.nr_div(delta << int(F1), d, [t + int(F1) for t in range(5, -13, -1)], mk(r1))
    V = C.div2_dividend(S1)
    S2 = C.nr_div(V, d, [t - 8 for t in range(17, -1, -1)], mk(r2))
Z = np.zeros(len(x), np.int64)
for i, t in enumerate(range(17, -1, -1)):
    Z |= S2[i].astype(np.int64) << t
f = S2[18].astype(np.int64)
T = H.table_ideal(); c0, w = H.chi_coeffs(T)
if keepf:
    pat = 2 * Z + f; A = (1 << 19) - 1 - 2 * pat
else:
    pat = 2 * Z; A = (1 << 19) - 2 - 4 * Z       # P_odd
terms = [S for S in H.term_list(w, thr) if keepf or not (S & 1)]
# split: MID = pattern bits of z5..z9 = pat bits 6..10 ; LOW = z0..z4 = pat bits 1..5 (dropped), f = bit 0
MIDm = sum(1 << b for b in range(6, 11)); LOWm = sum(1 << b for b in range(1, 6))
termsT = [S for S in terms if not (S & (MIDm | LOWm))]
termsM = [S for S in terms if (S & MIDm) and not (S & LOWm)]
q = 1 << fq
def val(ts):
    acc = np.zeros(len(x), np.int64)
    for S in ts:
        v = int(round(w[S] * q))
        acc += v * H._parity(pat & S)
    return acc
CT = val(termsT); CM = val(termsM)
const = int(round(c0 * q))
Cq = (const + CT + CM)                  # units 2^-fq
# pass M addend must be >= 0: complement negative terms -> constant moves to pass T
negM = sum(-int(round(w[S] * q)) for S in termsM if w[S] < 0)
CMpos = CM + negM                        # >= 0
constT = const - negM
print(f'terms T {len(termsT)} M {len(termsM)}; CMpos range [{CMpos.min()/q:.1f},{CMpos.max()/q:.1f}]', flush=True)
Au = A & ((1 << 20) - 1)
# pass M over columns < 7 (fraction columns via fq): c7 = floor((A_low7*q + CMpos)/(128 q))
c7 = ((Au & 127) * q + CMpos) >> (7 + fq)
low_after = ((Au & 127) * q + CMpos) & ((128 * q) - 1)
# pass T: total over columns < 12 incl. c7 at 128
tot = (Au & 4095) * q + CMpos + CT + constT        # == (Au&4095)*q + Cq
e = tot >> (12 + fq)
print(f'c7 values {np.unique(c7)}, e values {np.unique(e)}', flush=True)
Nexact = (A * q + Cq) >> fq             # floor (A signed)
Nreg = (Nexact & ~np.int64(3)) | e | (c7 << 1)   # 21-bit register: no wrap
Pid = (1 << 18) - 0.5 - (2 * Z + f).astype(np.float64)
Nid = 2 * Pid + H.C_ideal(Pid)
err = Nreg - Nid
print(f'N err [{err.min():.2f},{err.max():.2f}] mean {err.mean():.2f}; Nreg range [{Nreg.min()},{Nreg.max()}]', flush=True)
S3 = C.main_div((1 << 27) + Nreg, d, F3=8)
W, Yfl = C.word_floor(S3, k)
r = lp_word(W, n_rot=32)
print(f'{mode} thr {thr} fq {fq} keepf {keepf}: 32 rot margin {r["margin"]:,} charge {r["charge"]:.3f} worst {r["worst_ratio"]:.4f} x={r["worst_x"]}', flush=True)
