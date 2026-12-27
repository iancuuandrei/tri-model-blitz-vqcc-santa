# HO table error vs addend bits on the realised pattern set (F1/F2/rules from argv), integer coefficients
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import hofit as HF, tailrules as TR
t0 = time.time()
mk = lambda r: TR.make_lin(r) if isinstance(r, list) else TR.make(r)
ch = HF.chain_pats(5, [], 1, [], mk)
pr = np.unique(ch['pat'])
print('reachable patterns', len(pr), f'{time.time()-t0:.0f}s', flush=True)
for thr in (4, 2, 1, 0.75, 0.5, 0.4, 0.3):
    r = HF.fit(pr, thr=thr)
    bad = [(S, q) for S, q in r['terms'] if not HF.term_ok(S, q)]
    print(f'thr {thr}: terms {r["nterms"]} bits {r["nbits"]} err [{r["err"][0]:.2f},{r["err"][1]:.2f}] block_ok {r["block_ok"]} bad {len(bad)} {bad[:4]}', flush=True)
