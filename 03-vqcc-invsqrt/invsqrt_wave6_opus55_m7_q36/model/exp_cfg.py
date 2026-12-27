# Combined precision LP: DIV1 (F1, r1) -> DIV2 (F2, r2) -> HO (ideal or Walsh thr) -> MAIN (F3=0, rM) -> 32/33 rot LP
# argv: one or more configs 'F1;r1;F2;r2;ho;rM;nrot'  (r = round|neon|tracked|python list of linear rules)
import sys, time, ast
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C, tailrules as TR, hofit as HF, howalsh as H
from lp7 import lp_word
def mk(r):
    if r in ('round', 'neon', 'tracked'):
        return TR.make(r)
    if r in ('lin12', 'mux', 'muxref'):
        return TR.make_family(r)
    return TR.make_lin(ast.literal_eval(r))
cache = {}
for cfg in sys.argv[1:]:
    F1, r1, F2, r2, ho, rM, nrot = cfg.split(';')
    F1, F2, nrot = int(F1), int(F2), int(nrot)
    t0 = time.time()
    key = (F1, r1, F2, r2)
    if key not in cache:
        cache[key] = HF.chain_pats(F1, r1, F2, r2, mk)
    ch = cache[key]
    pat, A, d, k, delta = ch['pat'], ch['A'], ch['d'], ch['k'], ch['delta']
    Pex = -(delta.astype(np.float64) * 2.0 ** 21) / (d.astype(np.float64) ** 2)
    e = A / 2.0 - Pex
    if ho == 'ideal':
        Nreg = np.round(A + C.ho_ideal_C(A)).astype(np.int64); info = 'HO ideal'
    else:
        pr = np.unique(pat)
        r = HF.fit(pr, thr=float(ho))
        terms = [(S, q) for S, q in r['terms'] if HF.term_ok(S, q)]
        r = HF.finish(terms, H.chi_coeffs(H.table_ideal())[0], H.table_ideal(), pr)
        Nreg = A + r['table'][pat]
        info = f'HO thr {ho} bits {r["nbits"]} err [{r["err"][0]:.2f},{r["err"][1]:.2f}]'
    S3 = C.nr_div((1 << 27) + Nreg, d, list(range(18, -8, -1)), mk(rM))
    W, Yfl = C.word_floor(S3, k)
    t1 = time.time()
    res = lp_word(W, n_rot=nrot)
    print(f'[{cfg}] P err [{e.min():.2f},{e.max():.2f}] {info}: margin {res["margin"]:,} charge {res["charge"]:.3f} '
          f'worst {res["worst_ratio"]:.4f} x={res["worst_x"]} ({time.time()-t0:.0f}s)', flush=True)
