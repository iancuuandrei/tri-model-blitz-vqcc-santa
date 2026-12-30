# SPDX-License-Identifier: Apache-2.0
"""Exhaustive check of all 8,001 1-internal-product circuits for w23 and q19 (47 cares, 6 vars),
plus exact sub-stage product breakdown of short_router.py and short_end.py.
"""
import os, sys, json, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import numpy as np
import short_end, short_router, endpoint
from prefix import solve
from probe_digits_2anc import pack, get_care_tables, build_unique, quad_rank_on_cols

def exhaustive_1internal(name, X, y):
    """Test ALL C(127, 2) = 8,001 distinct quadratic products m0 = A0 & B0 on 6 vars + const!"""
    M, K = X.shape # 47 x 6
    # Precompute all 127 nontrivial affine masks (ignore const bit on A0/B0? No, affine includes const!)
    # Wait: (A0 ^ 1) & B0 = A0 & B0 ^ B0, which shifts m0 by a linear term B0 -> SAME quadratic span of (X, m0)!!
    # So we ONLY need LINEAR A0, B0 (no constant bit!), i.e. 63 nonzero linear forms -> C(63, 2) = 1,953 pairs!!
    x_cols = [pack(X[:, j]) for j in range(K)]
    lin = []
    for m in range(1, 1 << K):
        v = 0
        for j in range(K):
            if (m >> j) & 1:
                v ^= x_cols[j]
        lin.append(v)
    # Precompute base quadratic columns of X (1 + 6 + 15 = 22 cols)
    base_cols = [(1 << M) - 1] + x_cols
    for i in range(K):
        for j in range(i + 1, K):
            base_cols.append(x_cols[i] & x_cols[j])
    # Reduce base_cols once!
    base_piv = {}
    for w in base_cols:
        while w:
            p = w.bit_length() - 1
            if p not in base_piv:
                base_piv[p] = w
                break
            w ^= base_piv[p]
    def reduce_vec(w, piv):
        while w:
            p = w.bit_length() - 1
            if p not in piv:
                return w
            w ^= piv[p]
        return 0
    y_red = reduce_vec(pack(y), base_piv)
    assert y_red != 0

    hits = []
    checked = 0
    for i in range(len(lin)):
        ai = lin[i]
        for j in range(i + 1, len(lin)):
            checked += 1
            m0 = ai & lin[j]
            # Extra cols from m0: m0, m0 & x0, ..., m0 & x5 (7 cols)
            piv = dict(base_piv)
            for w in [m0] + [m0 & xc for xc in x_cols]:
                w = reduce_vec(w, piv)
                if w:
                    piv[w.bit_length() - 1] = w
            if reduce_vec(y_red, piv) == 0:
                m0_arr = np.array([(m0 >> b) & 1 for b in range(M)], dtype=np.uint8)
                rk, kn = quad_rank_on_cols(np.column_stack([X, m0_arr]), y)
                hits.append((rk, kn, i + 1, j + 1))
                print(f"  *** {name} EXHAUSTIVE 1-INTERNAL HIT! pair=({i+1},{j+1}), quad_rank={rk}, null={kn}, total={1+rk} T ***", flush=True)
    print(f"Exhaustive 1-internal {name}: checked ALL {checked} linear pairs -> {len(hits)} hits", flush=True)
    return hits

def profile_router():
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    v = list(range(23, 29)); F = list(range(29, 32)); reg = list(range(23)) + [32]
    c.extra = []
    c.tag("END")
    angles = [(1 << (28 + i)) + x for i, x in enumerate(cfg["phase_fit"]["delta"])]
    word, restore = endpoint.recode(c, [None] + v, reg)
    hi, lo = short_end.classifiers(cfg)
    flags, close = short_end.expand(c, F, word + v[:2] + reg[:2], hi, lo, False)
    coeff = dict(mask=[False] * 33, angles=angles, add_t=False, one_direct_t=True)
    prof = []
    t0 = c.toffolis_exp()
    k9 = short_router.route(c, flags, word, coeff, profile=prof)
    print("\n=== Exact short_router.py profile ===")
    prev = t0
    for nm, tot in prof:
        print(f"  {nm:16s}: {tot - prev:5.2f} T (cum {tot - t0:6.2f} T)")
        prev = tot
    print(f"  TOTAL router    : {prev - t0:6.2f} T")

def main():
    t0 = time.time()
    profile_router()
    q, w = get_care_tables()
    X_w23, y_w23 = build_unique([q[5], q[4], q[3], q[2], q[1], w[3]], w[4])
    X_q19, y_q19 = build_unique([q[2], w[2], w[3], w[4], w[5], w[6]], q[3])
    print("\n=== Exhaustive 1-internal (3-T) test on w23 and q19 ===")
    exhaustive_1internal("w23", X_w23, y_w23)
    exhaustive_1internal("q19", X_q19, y_q19)
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
