# HO precision needed: fractional-coefficient Walsh tables (fq) in the best implementable config
# DIV1 F1=5 neon, DIV2 F2=1 neon, MAIN neon tails, 32 rotations.  argv: fq:thr ...
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR, hofit as HF, howalsh as H
from lp7 import lp_word
t0 = time.time()
ch = HF.chain_pats(5, 'neon', 1, 'neon', TR.make)
pat, A, d, k = ch['pat'], ch['A'], ch['d'], ch['k']
pr = np.unique(pat)
T = H.table_ideal(); c0, w = H.chi_coeffs(T)
print('setup', f'{time.time()-t0:.0f}s', flush=True)
for spec in sys.argv[1:]:
    fq, thr = spec.split(':'); fq = int(fq); thr = float(thr)
    terms = H.term_list(w, thr)
    terms = np.array([S for S in terms if min(b for b in range(19) if (int(S) >> b) & 1) >= 7])
    tab, cost = H.build_table(c0, w, terms, fq, offset=0.0, mode='floor')
    e = tab[pr] - T[pr]
    off = -(e.max() + e.min()) / 2
    tab, cost = H.build_table(c0, w, terms, fq, offset=off, mode='floor')
    e = tab[pr] - T[pr]
    Nreg = A + tab[pat]
    S3 = C.nr_div((1 << 27) + Nreg, d, list(range(18, -8, -1)), TR.make('neon'))
    W, Yfl = C.word_floor(S3, k)
    t1 = time.time()
    r = lp_word(W, n_rot=32)
    print(f'fq {fq} thr {thr}: terms {cost["n_terms"]} bits {cost["addend_bits"]} tab err [{e.min():.2f},{e.max():.2f}] '
          f'margin {r["margin"]:,} charge {r["charge"]:.3f} ({time.time()-t1:.0f}s)', flush=True)
