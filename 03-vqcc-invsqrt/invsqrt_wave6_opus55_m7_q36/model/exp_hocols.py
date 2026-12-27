import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import howalsh as H, hofit as HF
T = H.table_ideal(); c0, w = H.chi_coeffs(T)
pr = np.arange(1 << 19)
for thr in (1.0, 0.75, 0.5):
    idx = np.nonzero(np.abs(w) >= thr)[0]
    terms = [(int(S), int(np.round(w[S]))) for S in idx if int(np.round(w[S])) != 0]
    terms = [(S, q) for S, q in terms if min(b for b in range(19) if (S >> b) & 1) >= 7]
    r = HF.finish(terms, c0, T, pr)
    colsL = [0] * 13; colsH = [0] * 13
    negsum = 0
    for S, q in terms:
        bits = [b for b in range(19) if (S >> b) & 1]
        cmin = min(bits) + 1
        if q < 0:
            negsum += -q
        v = abs(q); c = 0
        while v:
            if v & 1:
                (colsL if cmin <= 11 else colsH)[c] += 1
            v >>= 1; c += 1
    K = r['K'] - negsum
    print(f'thr {thr}: terms {len(terms)} bits {r["nbits"]} err [{r["err"][0]:.2f},{r["err"][1]:.2f}] K={K} (c0 {c0:.1f}, negsum {negsum})')
    print('   level L bits per col', colsL[:8])
    print('   level H bits per col', colsH[:13])
    # order of terms by controls
    lv = sorted(set(min(b for b in range(19) if (S >> b) & 1) + 1 for S, q in terms))
    print('   min-control positions used', lv)
