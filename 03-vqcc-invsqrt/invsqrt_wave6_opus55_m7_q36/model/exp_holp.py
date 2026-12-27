# End-to-end LP margin: DIV1(F1, rules1) -> DIV2(F2, rules2) -> HO table (thr / exact) -> MAIN (implemented tail
# rules) -> floor word -> 32-rotation LP.  argv: F1 F2 r1 r2 thr...   (r = 'round' | python list literal)
import sys, time, ast
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR, hofit as HF, howalsh as H
from lp7 import lp_word
F1, F2 = int(sys.argv[1]), int(sys.argv[2])
def parse(s):
    return s if s in ('round', 'neon', 'tracked') else ast.literal_eval(s)
r1, r2 = parse(sys.argv[3]), parse(sys.argv[4])
thrs = sys.argv[5:]
mk = lambda r: TR.make(r) if isinstance(r, str) else TR.make_lin(r)
t0 = time.time()
ch = HF.chain_pats(F1, r1, F2, r2, mk)
pat, A, d, k, delta = ch['pat'], ch['A'], ch['d'], ch['k'], ch['delta']
Pex = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
e = A / 2.0 - Pex
print(f'F1={F1} F2={F2} r1={r1} r2={r2}: P err [{e.min():.2f},{e.max():.2f}] ({time.time()-t0:.0f}s)', flush=True)
pr = np.unique(pat)
MAINR = TR.make_lin([(0, 0, 0, 1), (1, 0, 0, 1)])
for thr in thrs:
    if thr == 'ideal':
        Nreg = np.round(A + C.ho_ideal_C(A)).astype(np.int64); info = 'ideal'
    else:
        r = HF.fit(pr, thr=float(thr))
        terms = [(S, q) for S, q in r['terms'] if HF.term_ok(S, q)]
        r = HF.finish(terms, H.chi_coeffs(H.table_ideal())[0], H.table_ideal(), pr)
        Nreg = A + r['table'][pat]
        info = f'thr {thr} terms {r["nterms"]} bits {r["nbits"]} tab err [{r["err"][0]:.2f},{r["err"][1]:.2f}]'
    S3 = C.nr_div((1 << 27) + Nreg, d, list(range(18, -8, -1)), MAINR)
    W, Yfl = C.word_floor(S3, k)
    t1 = time.time()
    res = lp_word(W, n_rot=32)
    print(f'  {info}: margin {res["margin"]:,} charge {res["charge"]:.3f} worst {res["worst_ratio"]:.4f} x={res["worst_x"]} ({time.time()-t1:.0f}s)', flush=True)
