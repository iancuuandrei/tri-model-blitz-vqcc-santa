# SPDX-License-Identifier: Apache-2.0
"""Probe exact low-T circuits for q18 (currently 6.5 T), w23 (4.0 T), and q19 (4.0 T)."""
import os, sys, json, time, random
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
for _p in (str(HERE), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import short_end


def gf2_rref_rows(M):
    """Return basis row indices and pivot columns for binary matrix M."""
    A = M.copy()
    nr, nc = A.shape
    piv_cols = []
    r = 0
    for c in range(nc):
        piv = -1
        for i in range(r, nr):
            if A[i, c]:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(nr):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        piv_cols.append(c)
        r += 1
    return A[:r], piv_cols


def quad_min_rank(X, y):
    """Exact minimum symplectic rank r of a quadratic matching y on rows X (N x d), or None if no quadratic fits.
    Returns (min_rank, quad_vec, lin_vec) or (None, None, None).
    """
    N, d = X.shape
    # Columns: 1, x_0..x_{d-1}, x_i&x_j (i<j)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    cols = [np.ones(N, dtype=np.uint8)] + [X[:, i] for i in range(d)] + [X[:, i] & X[:, j] for i, j in pairs]
    M = np.column_stack(cols)
    nc = M.shape[1]
    # Solve M @ v = y over GF(2)
    A = np.hstack([M, y.reshape(-1, 1)]).copy()
    piv_cols = []
    r = 0
    for c in range(nc):
        piv = -1
        for i in range(r, N):
            if A[i, c]:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        mask = A[:, c] == 1
        mask[r] = False
        A[mask] ^= A[r]
        piv_cols.append(c)
        r += 1
    if np.any(A[r:, nc]):
        return None, None, None
    # Particular solution
    part = np.zeros(nc, dtype=np.uint8)
    for idx, c in enumerate(piv_cols):
        part[c] = A[idx, nc]
    piv_set = set(piv_cols)
    free_cols = [c for c in range(nc) if c not in piv_set]
    null_basis = []
    for fc in free_cols:
        vec = np.zeros(nc, dtype=np.uint8)
        vec[fc] = 1
        for idx, c in enumerate(piv_cols):
            if A[idx, fc]:
                vec[c] = 1
        null_basis.append(vec)
    # Extract quadratic parts (indices >= 1+d)
    q0 = part[1 + d:]
    q_null = [v[1 + d:] for v in null_basis if np.any(v[1 + d:])]

    # Deduplicate q_null via GF(2) basis
    if q_null:
        B = np.array(q_null, dtype=np.uint8)
        B, _ = gf2_rref_rows(B)
        q_null = [B[i] for i in range(B.shape[0])]

    def symp_rank(qvec):
        S = np.zeros((d, d), dtype=np.uint8)
        for idx, (i, j) in enumerate(pairs):
            if qvec[idx]:
                S[i, j] = 1
                S[j, i] = 1
        # Rank over GF(2) of skew-symmetric matrix is 2 * symplectic_rank
        R = S.copy()
        rk = 0
        for c in range(d):
            piv = -1
            for i in range(rk, d):
                if R[i, c]:
                    piv = i
                    break
            if piv < 0:
                continue
            if piv != rk:
                R[[rk, piv]] = R[[piv, rk]]
            for i in range(rk + 1, d):
                if R[i, c]:
                    R[i] ^= R[rk]
            rk += 1
        assert rk % 2 == 0
        return rk // 2

    best_r = symp_rank(q0)
    best_q = q0.copy()
    k = len(q_null)
    if k <= 14:
        # Exhaustive over affine subspace q0 + span(q_null) using Gray code
        cur = q0.copy()
        for step in range(1, 1 << k):
            bit = (step & -step).bit_length() - 1
            cur ^= q_null[bit]
            sr = symp_rank(cur)
            if sr < best_r:
                best_r = sr
                best_q = cur.copy()
                if best_r <= 1:
                    break
    else:
        # Greedy local descent + random restarts over q_null
        rng = random.Random(42)
        for trial in range(40):
            cur = q0.copy()
            if trial > 0:
                for b in q_null:
                    if rng.getrandbits(1):
                        cur ^= b
            sr = symp_rank(cur)
            improved = True
            while improved:
                improved = False
                for b in q_null:
                    cand = cur ^ b
                    csr = symp_rank(cand)
                    if csr < sr:
                        cur, sr = cand, csr
                        improved = True
            if sr < best_r:
                best_r = sr
                best_q = cur.copy()
    return best_r, best_q, k


def extract_care_sets():
    """Extract exact care sets from full 3,133,452 inputs using short_end.data."""
    cfg = json.loads((COUNCIL58 / "body_select0.json").read_text())
    seen_q18 = set()
    seen_q18_ext = set()
    seen_w23 = set()
    seen_q19 = set()
    # We have all 3,133,452 inputs in 12 batches
    for sl in short_end.batches(short_end.N):
        u, v, k, y, r = short_end.data(cfg, sl)
        # v has bits 0..5 -> q16..q21 (wait: let's check endpoint.py: v=[None]+v_6 where v_6=range(23,29))
        # In endpoint.py: bits.update({f"q{15+j}": x for j, x in enumerate(v)}) with v = [None] + v_6
        # So v_6[0]=q16, v_6[1]=q17, v_6[2]=q18, v_6[3]=q19, v_6[4]=q20, v_6[5]=q21!
        # Wait: let's verify! In short_end.data: v is 6-bit int (q - 64), bits 0..5 = q16..q21.
        # y is 25-bit word w1..w25 (bit j = w_{j+1}, so w20 is bit 19, w25 is bit 24).
        q16 = (v >> 0) & 1
        q17 = (v >> 1) & 1
        q18 = (v >> 2) & 1
        q19 = (v >> 3) & 1
        q20 = (v >> 4) & 1
        q21 = (v >> 5) & 1
        w19 = (y >> 18) & 1
        w20 = (y >> 19) & 1
        w21 = (y >> 20) & 1
        w22 = (y >> 21) & 1
        w23 = (y >> 22) & 1
        w24 = (y >> 23) & 1
        w25 = (y >> 24) & 1

        # Pack q18 inputs (q17, w20, w21, w22, w23, w24, w25) + target q18
        p18 = q17 | (w20 << 1) | (w21 << 2) | (w22 << 3) | (w23 << 4) | (w24 << 5) | (w25 << 6) | (q18 << 7)
        seen_q18.update(np.unique(p18).tolist())

        # Pack q18 extended with q16, w19
        p18e = p18 | (q16 << 8) | (w19 << 9)
        seen_q18_ext.update(np.unique(p18e).tolist())

        # w23 inputs (q21, q20, q19, q18, q17, w22) + target w23
        p23 = q21 | (q20 << 1) | (q19 << 2) | (q18 << 3) | (q17 << 4) | (w22 << 5) | (w23 << 6)
        seen_w23.update(np.unique(p23).tolist())

        # q19 inputs (q18, w21, w22, w23, w24, w25) + target q19
        p19 = q18 | (w21 << 1) | (w22 << 2) | (w23 << 3) | (w24 << 4) | (w25 << 5) | (q19 << 6)
        seen_q19.update(np.unique(p19).tolist())

    def unpack(seen, n_in):
        arr = sorted(seen)
        X = np.array([[(val >> b) & 1 for b in range(n_in)] for val in arr], dtype=np.uint8)
        y = np.array([(val >> n_in) & 1 for val in arr], dtype=np.uint8)
        # Verify deterministic function
        seen_x = {}
        for i in range(len(arr)):
            key = tuple(X[i].tolist())
            if key in seen_x:
                assert seen_x[key] == y[i], f"Non-deterministic at {key}!"
            seen_x[key] = y[i]
        return X, y

    X18, y18 = unpack(seen_q18, 7)
    X23, y23 = unpack(seen_w23, 6)
    X19, y19 = unpack(seen_q19, 6)
    print(f"Care set sizes: q18={len(y18)}, q18_ext={len(seen_q18_ext)}, w23={len(y23)}, q19={len(y19)}", flush=True)
    return (X18, y18), (X23, y23), (X19, y19)


def lin_eval(X, mask):
    out = np.zeros(X.shape[0], dtype=np.uint8)
    for b in range(X.shape[1]):
        if (mask >> b) & 1:
            out ^= X[:, b]
    return out


def probe_q18(X, y):
    print("\n=== Probing q18 (95 care states, 7 inputs, baseline 6.5 T) ===", flush=True)
    N, d = X.shape
    # Build all distinct non-zero linear products m = A & B (A < B in 1..2^d-1, no constant since const shifts are linear)
    lin_vecs = [lin_eval(X, m) for m in range(1, 1 << d)]
    # Deduplicate products modulo affine span of X
    M_aff = np.column_stack([np.ones(N, dtype=np.uint8), X])
    # Actually we only care about distinct product vectors (up to affine? wait: m0+affine can change quadratic rank? NO!
    # Adding affine to a feature a' = a ^ L(x) is an invertible linear change of coords in (x, a), preserving quadraticity AND symplectic rank!)
    # So we can deduplicate m = A & B up to exact vector equality first (or affine span)!
    seen = {}
    prods = []
    for i in range(len(lin_vecs)):
        for j in range(i + 1, len(lin_vecs)):
            v = lin_vecs[i] & lin_vecs[j]
            # Wait: check if v is constant/linear? Easy to skip if already seen
            key = v.tobytes()
            if key not in seen:
                seen[key] = (i + 1, j + 1)
                prods.append((i + 1, j + 1, v))
    print(f"  Distinct depth-1 products A&B on 7 vars: {len(prods)}", flush=True)

    # 1. Check 1 internal product a = A & B!
    t0 = time.time()
    hits1 = []
    for idx, (ma, mb, v) in enumerate(prods):
        Xa = np.column_stack([X, v])
        r, _, kn = quad_min_rank(Xa, y)
        if r is not None:
            hits1.append((r, ma, mb, kn))
    print(f"  [1-internal] Checked all {len(prods)} depth-1 products in {time.time()-t0:.1f}s: {len(hits1)} hits", flush=True)
    if hits1:
        hits1.sort()
        print("    Best 1-internal:", hits1[:10], flush=True)

    # 2. Check 2 independent depth-1 products (a, b) -> 0 T HMR!
    # Total cost = 2 + r (so r<=4 gives <= 6.0 T, r=3 gives 5.0 T, r=2 gives 4.0 T!)
    print("  [2-depth1] Sampling 8,000 pairs of depth-1 products (a, b)...", flush=True)
    rng = random.Random(20261231)
    t0 = time.time()
    best_r = 99
    hits2 = []
    # Also prioritize sparse A, B first (like shear.py's m0)!
    sparse_idx = [k for k, (ma, mb, _) in enumerate(prods) if ma.bit_count() <= 3 and mb.bit_count() <= 3]
    print(f"    Sparse products (wt<=3): {len(sparse_idx)}", flush=True)
    for trial in range(8000):
        if trial < 2000 and len(sparse_idx) >= 2:
            i1, i2 = rng.sample(sparse_idx, 2)
        else:
            i1, i2 = rng.sample(range(len(prods)), 2)
        Xa = np.column_stack([X, prods[i1][2], prods[i2][2]])
        # Fast quadratic feasibility check first (without symp_rank!)
        r, _, kn = quad_min_rank(Xa, y)
        if r is not None:
            hits2.append((r, prods[i1][:2], prods[i2][:2], kn))
            if r < best_r:
                best_r = r
                print(f"    [2-depth1] HIT trial={trial}: rank={r} (TOTAL={2+r:.1f} T!) kn={kn} a={prods[i1][:2]} b={prods[i2][:2]}", flush=True)
                if best_r <= 2:
                    break
    print(f"  [2-depth1] Done 8,000 trials in {time.time()-t0:.1f}s: {len(hits2)} quadratic hits, best_rank={best_r}", flush=True)

    # 3. Check 2 depth-2 products (a = m0(x), b = m1(x, a)) -> 0.5 T HMR!
    # Total cost = 2.5 + r (so r=3 gives 5.5 T, r=2 gives 4.5 T!)
    print("  [2-depth2] Sampling 12,000 depth-2 pairs (a=m0(x), b=m1(x,a))...", flush=True)
    t0 = time.time()
    best_r2 = 99
    hits2d = []
    for trial in range(12000):
        i1 = rng.choice(sparse_idx) if trial < 4000 else rng.randrange(len(prods))
        va = prods[i1][2]
        Xa1 = np.column_stack([X, va])
        # Pick random m1 = A1(x, a) & B1(x, a) where at least one includes a (bit 7)
        ma1 = rng.randrange(1, 256) | 128
        mb1 = rng.randrange(1, 256)
        if ma1 == mb1:
            continue
        vb = lin_eval(Xa1, ma1) & lin_eval(Xa1, mb1)
        Xab = np.column_stack([Xa1, vb])
        r, _, kn = quad_min_rank(Xab, y)
        if r is not None:
            hits2d.append((r, prods[i1][:2], (ma1, mb1), kn))
            if r < best_r2:
                best_r2 = r
                print(f"    [2-depth2] HIT trial={trial}: rank={r} (TOTAL={2.5+r:.1f} T!) kn={kn} a={prods[i1][:2]} b=({ma1},{mb1})", flush=True)
                if best_r2 <= 2:
                    break
    print(f"  [2-depth2] Done 12,000 trials in {time.time()-t0:.1f}s: {len(hits2d)} hits, best_rank={best_r2}", flush=True)

    # 4. Check 3 depth-1 shear: a = m0(x), b = m1(x), then a' = a ^ m2(x, b) -> 0.0 T HMR!
    # Wait: HMR(a') repays m0(x) + m2(x, b) = 0 T CZ! Then HMR(b) repays m1(x) = 0 T CZ!
    # Total cost = 3.0 + r (so r=3 gives 6.0 T, r=2 gives 5.0 T!)
    print("  [3-depth1-shear] Sampling 12,000 zero-HMR shear triples (a=m0(x), b=m1(x), a'=a^m2(x,b))...", flush=True)
    t0 = time.time()
    best_r3 = 99
    hits3 = []
    for trial in range(12000):
        i1, i2 = rng.sample(sparse_idx, 2) if trial < 4000 else rng.sample(range(len(prods)), 2)
        va = prods[i1][2]
        vb = prods[i2][2]
        Xb = np.column_stack([X, vb])
        ma2 = rng.randrange(1, 256)
        mb2 = rng.randrange(1, 256)
        if ma2 == mb2:
            continue
        va2 = va ^ (lin_eval(Xb, ma2) & lin_eval(Xb, mb2))
        Xba = np.column_stack([Xb, va2])
        r, _, kn = quad_min_rank(Xba, y)
        if r is not None:
            hits3.append((r, prods[i1][:2], prods[i2][:2], (ma2, mb2), kn))
            if r < best_r3:
                best_r3 = r
                print(f"    [3-depth1-shear] HIT trial={trial}: rank={r} (TOTAL={3.0+r:.1f} T!) kn={kn}", flush=True)
                if best_r3 <= 2:
                    break
    print(f"  [3-depth1-shear] Done 12,000 trials in {time.time()-t0:.1f}s: {len(hits3)} hits, best_rank={best_r3}", flush=True)


def probe_6var(name, X, y):
    print(f"\n=== Probing {name} ({len(y)} cares, 6 inputs, baseline 4.0 T) ===", flush=True)
    N, d = X.shape
    lin_vecs = [lin_eval(X, m) for m in range(1, 1 << d)]
    seen = {}
    prods = []
    for i in range(len(lin_vecs)):
        for j in range(i + 1, len(lin_vecs)):
            v = lin_vecs[i] & lin_vecs[j]
            key = v.tobytes()
            if key not in seen:
                seen[key] = (i + 1, j + 1)
                prods.append((i + 1, j + 1, v))
    print(f"  Distinct depth-1 products on 6 vars: {len(prods)}", flush=True)
    # Check 2 depth-1 products + rank-1 output (3.0 T total!)
    rng = random.Random(20261231)
    t0 = time.time()
    best_r = 99
    n_quad = 0
    for trial in range(10000):
        i1, i2 = rng.sample(range(len(prods)), 2)
        Xa = np.column_stack([X, prods[i1][2], prods[i2][2]])
        r, _, kn = quad_min_rank(Xa, y)
        if r is not None:
            n_quad += 1
            if r < best_r:
                best_r = r
                print(f"    [{name} 2-depth1] HIT trial={trial}: rank={r} (TOTAL={2+r:.1f} T!) kn={kn} a={prods[i1][:2]} b={prods[i2][:2]}", flush=True)
                if best_r <= 1:
                    break
    print(f"  [{name} 2-depth1] 10,000 trials in {time.time()-t0:.1f}s: {n_quad} quad hits, best_rank={best_r}", flush=True)


if __name__ == "__main__":
    (X18, y18), (X23, y23), (X19, y19) = extract_care_sets()
    probe_q18(X18, y18)
    probe_6var("w23", X23, y23)
    probe_6var("q19", X19, y19)
