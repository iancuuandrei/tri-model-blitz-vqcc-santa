import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from prefix import solve as gf2_solve
import formulae as F
from logic import factors

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def get_care_states():
    # Fast scan of x=1..3133452 in chunks -> returns the 95 unique 11-bit tuples!
    # Actually we only need to check all unique (q_in, w20..w25) — takes ~20s once; save to follow_end/tmp/care95.npy!
    cache = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\care95.npy")
    if cache.exists():
        states = np.load(cache)
    else:
        seen = np.zeros(1 << 11, dtype=np.uint8)
        h_cor = correction()
        N = 3133452
        for lo in range(1, N + 1, 262144):
            x = np.arange(lo, min(lo + 262144, N + 1), dtype=np.int64)
            k_route, q_in, P_v, _, _ = adjust_pre_div2(x)
            u = 2 * P_v + h_cor[(P_v >> 7) + 2048]
            y, _ = adjusted(q_in, u, k_route)
            v = q_in - 128
            code = (
                ((v >> 2) & 1) | (((v >> 3) & 1) << 1) | (((v >> 4) & 1) << 2)
                | (((v >> 5) & 1) << 3) | (((v >> 6) & 1) << 4)
                | (((y >> 19) & 1) << 5) | (((y >> 20) & 1) << 6) | (((y >> 21) & 1) << 7)
                | (((y >> 22) & 1) << 8) | (((y >> 23) & 1) << 9) | (((y >> 24) & 1) << 10)
            )
            seen[code] = 1
        states = np.flatnonzero(seen)
        np.save(cache, states)
    names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
    return {nm: (states >> i) & 1 for i, nm in enumerate(names)}

def min_quad_rank(X, y):
    """Find minimum quadratic rank (if degree <= 2) of y on care-set matrix X (m x n)."""
    m, n = X.shape
    cols = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    cols += [pack(X[:, i] & X[:, j]) for i, j in pairs]
    # Check if solvable and find minimum symplectic rank over nullspace!
    basis = {}
    nulls = []
    for j, w in enumerate(cols):
        mask = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mask)
                break
            a, b = basis[p]
            w ^= a
            mask ^= b
        else:
            nulls.append(mask)
    part = 0
    z = pack(y)
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        a, b = basis[p]
        part ^= b
        z ^= a
    # Search nullspace (if <= 12, exact; else sample)
    offset = 1 + n
    def symp_rank(sol):
        qm = sol >> offset
        rows = [0] * n
        mm = qm
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        return len(pivs) // 2

    best = (symp_rank(part), part)
    kn = min(len(nulls), 12)
    for cm in range(1, 1 << kn):
        s = part
        for bi in range(kn):
            if (cm >> bi) & 1:
                s ^= nulls[bi]
        rk = symp_rank(s)
        if rk < best[0]:
            best = (rk, s)
    return best

def dedup(bits, in_names, out_name):
    seen = {}
    rows = []
    ys = []
    N = len(bits[out_name])
    for i in range(N):
        k = tuple(int(bits[nm][i]) for nm in in_names)
        v = int(bits[out_name][i])
        if k in seen:
            assert seen[k] == v, f"not determined: {in_names} -> {out_name}"
            continue
        seen[k] = v
        rows.append(k)
        ys.append(v)
    return np.array(rows, dtype=np.int64), np.array(ys, dtype=np.int64)

def search_45T_candc(X, y, name):
    """
    Search for a 4.5-T CANDC schedule (budget=1!) for 6-var function y(X):
      a = L0 & R0             (1.0 T -> t)
      b = L1(x, a) & R1(x, a) (1.0 T -> h)
      HMR(t)                  (0.0 T, CZ a)
      first = L2(x, b) & R2(x, b) (1.0 T -> t)
      p = HMR(h)
      last = L3(x) & R3(x)    (1.0 T -> t, INDEPENDENT OF a!!)
      CANDC(a, h, p)          (0.5 T!!)
      CZ(b(h), p)             (0.0 T)
      CANDE(a, h, p)          (0.0 T)
    Total = 4.5 T (saves -0.5 T vs small()'s 5.0 T!!)!
    Equivalently: f(x) = lin(x, b) ^ (L2(x, b) & R2(x, b)) ^ (L3(x) & R3(x))
    where a = L0 & R0 and b = L1(x, a) & R1(x, a) -> i.e., f(x) is quadratic in (x, b) of rank <= 2!!
    WAIT A SECOND!! CHECK THAT!!
    Look at f(x) = lin(x, b) ^ first(x, b) ^ last(x):
      1) 'first' uses b (rank 1 in (x, b))
      2) 'last' does NOT use a or b (rank 1 in x!)
    So if we find (a, b) such that f(x) is QUADRATIC of rank <= 2 in (x, b) (WITH AT MOST 1 PRODUCT USING b!!),
    THEN IT AUTOMATICALLY GIVES A 4.5-T CANDC SCHEDULE!!
    """
    m, n = X.shape
    print(f"\n=== SEARCHING 4.5-T CANDC SCHEDULE FOR {name} (m={m}, n={n}) ===")
    # Also check EVEN BETTER: 4.0-T schedule where f(x) = lin(x, b) ^ (L2(x, b) & R2(x, b)) (rank-1 in (x, b), 3.5 T!!)?
    #Wait: let's enumerate/sample all rank-1 products a = L0 & R0 (for n=6, there are only ~651 distinct quadratic monomials L0&R0 up to linear equivalence? No, (2^6-1)*(2^6-2)/6 = 651 pairs of non-zero linear forms!!)!
    # WAIT A SECOND!! FOR n=6, THERE ARE ONLY 651 DISTINCT PRODUCTS L0 & R0 (MOD AFFINE)!!
    # Let's include constant bit in L0, R0? L0&R0 with constants just shifts by linear terms, which doesn't change the nonlinear part of a, EXCEPT b = (L1 ^ c_a*a) & (R1 ^ c_b*a) can depend on a ^ linear!
    # Specifically, for a = L0 & R0 (where L0, R0 are linear masks in 1..63, plus 1-bit affine offsets? Actually (L0^1)&(R0^1) = L0&R0 ^ L0 ^ R0 ^ 1, so up to linear terms there are ONLY 651 distinct quadratic rank-1 products a in 6 variables!!)!
    # And b = (L1 ^ a) & (R1 ^ c1*a) — wait: in small(), b had a in BOTH factors (b = (L1^a)&(R1^a) = L1&R1 ^ a&(L1^R1^1)) OR in ONE factor (b = (L1^a)&R1 = L1&R1 ^ a&R1)!
    # Notice: (L1^a)&(R1^a) = L1&R1 ^ a&(1 ^ L1 ^ R1) — that's just a & L_eff plus quadratic!
    # Wait: if we just check whether y is QUADRATIC of rank <= 2 in (x, b) where ONLY 1 product uses b!
    # That means: y = L_out(x) ^ c_b * b ^ (b & L_b(x)) ^ Q_x(x) where Q_x(x) has rank <= 1 in x (if rank 0, 3.5 T; if rank 1, 4.5 T!!)!
    # WAIT A SECOND!! TEST THAT DIRECTLY!!
    # Rewrite: y ^ (b & L_b(x)) is QUADRATIC OF RANK <= 1 IN x!!
    # Wait: we can ALSO check ALL 651 a's and sample b = (L1 ^ a) & R1 (or (L1^a)&(R1^a))!
    # Let's first check existing small() formulas' (a, b) and then run a fast structured search!
    X_aug = np.column_stack([np.ones(m, dtype=np.int64), X])
    rng = np.random.default_rng(42)

    def eval_m(M, mask):
        out = np.zeros(M.shape[0], dtype=np.int64)
        for j in range(M.shape[1]):
            if (mask >> j) & 1:
                out ^= M[:, j]
        return out

    # Precompute all 63 non-zero linear vectors on X (plus constant = 126 affine forms)
    lin_vecs = [eval_m(X_aug, m_i) for m_i in range(1 << (n + 1))]
    # Check if y = Q1(x) ^ (b & Lb(x)) where b = (L1 ^ a) & (R1 ^ d*a) and a = L0 & R0!
    # For a given b: test if y is quadratic in (X, b) with rank <= 2!
    # Even faster: solve linear system for (L_out, L_b, Q_x) in (X, b) — ONLY 1 + 6 + 15 + 7 = 29 columns vs 47 rows!!
    # Checking if y is degree-2 in (X, b) (with NO b^2) is ONE 29-col GF(2) solve (<0.05 ms)!!
    base_cols = (
        [pack(np.ones(m, dtype=np.int64))]
        + [pack(X[:, j]) for j in range(n)]
        + [pack(X[:, i] & X[:, j]) for i in range(n) for j in range(i + 1, n)]
    )
    y_pk = pack(y)
    found = []
    # First build all distinct rank-1 quadratic products a = L0 & R0 (mod linear, L0 < R0 in 1..63)
    seen_a = set()
    a_list = []
    for l0 in range(1, 1 << n):
        vl0 = lin_vecs[l0 << 1]
        for r0 in range(l0 + 1, 1 << n):
            vr0 = lin_vecs[r0 << 1]
            va = vl0 & vr0
            pk = pack(va)
            if pk not in seen_a:
                seen_a.add(pk)
                a_list.append((l0 << 1, r0 << 1, va))
    print(f"  distinct rank-1 a's: {len(a_list)}")
    t0 = time.time()
    hits = 0
    for tr in range(25000):
        l0, r0, va = a_list[int(rng.integers(len(a_list)))]
        # Also allow affine shift in a (l0 ^ c0, r0 ^ c1)
        ca0 = int(rng.integers(2))
        ca1 = int(rng.integers(2))
        va_aff = (lin_vecs[l0 ^ ca0]) & (lin_vecs[r0 ^ ca1])
        # b = (L1 ^ va_aff) & (R1 ^ d*va_aff)
        l1 = int(rng.integers(0, 1 << (n + 1)))
        r1 = int(rng.integers(1, 1 << (n + 1)))
        both_a = int(rng.integers(2))
        vb = (lin_vecs[l1] ^ va_aff) & (lin_vecs[r1] ^ (va_aff if both_a else 0))
        cols_b = base_cols + [pack(vb)] + [pack(vb & X[:, j]) for j in range(n)]
        sol = gf2_solve(cols_b, y_pk)
        if sol is not None:
            hits += 1
            # Check exact symplectic rank of the X-only quadratic part AND the (X, b) part!
            Xb = np.column_stack([X, vb])
            rk, rsol = min_quad_rank(Xb, y)
            if rk is not None and rk <= 2:
                # Check if at most ONE product uses b (i.e. rank of X-only part after removing b-product is <= 1!)
                # Wait: in a rank-2 quadratic in (X, b), check if b appears in ONLY 1 product!
                # Even better: check factors() of rsol directly!
                pairs = [(i, j) for i in range(n + 1) for j in range(i + 1, n + 1)]
                terms = []
                if rsol & 1: terms.append(())
                for j in range(n + 1):
                    if (rsol >> (1 + j)) & 1: terms.append((j,))
                for idx, p_ij in enumerate(pairs):
                    if (rsol >> (1 + n + 1 + idx)) & 1: terms.append(p_ij)
                lin_t, prod_t = factors(terms)
                b_prods = sum(1 for A_f, B_f in prod_t if (n in A_f or n in B_f))
                if b_prods <= 1:
                    print(f"  >>> FOUND {2 + rk + 0.5 if rk==2 else 2 + rk + 0.5} T CANDC SCHEDULE!! (rk={rk}, b_prods={b_prods}, tr={tr}, hits={hits})")
                    print(f"      a=({l0^ca0},{r0^ca1}), b=({l1},{r1},both={both_a}), lin={lin_t}, prods={prod_t}")
                    found.append((rk, b_prods, (l0^ca0, r0^ca1, l1, r1, both_a), lin_t, prod_t))
                    if len(found) >= 3:
                        break
    print(f"  Done {name}: hits(deg2 in X,b)={hits}, valid CANDC<=4.5T={len(found)} ({time.time()-t0:.1f}s)")
    return found

def check_shannon_on_measured(bits):
    """
    Check Shannon expansion of:
      1) q19 on w22 (w22 is HMR'd right after q19!): q19 = A(rest) ^ (w22 & B(rest))
      2) w23 on q18 (q18 is HMR'd right after w23!): w23 = A'(rest) ^ (q18 & B'(rest))
    Check exact MC / quadratic rank of A and B (only 5 variables!!)!
    """
    print("\n=== SHANNON EXPANSION ON IMMEDIATELY-MEASURED WIRES ===")
    for fn, mv, rest in [
        ("q19", "w22", ["q18", "w21", "w23", "w24", "w25"]),
        ("w23", "q18", ["q21", "q20", "q19", "q17", "w22"]),
    ]:
        # Evaluate formula on all 2^6 = 64 inputs (or care set!)
        prog = getattr(F, fn)
        ins = prog["inputs"]
        # Use care set (47/64)!
        X_full, y_full = dedup(bits, ins, fn)
        mi = ins.index(mv)
        ri = [ins.index(r) for r in rest]
        idx0 = np.flatnonzero(X_full[:, mi] == 0)
        idx1 = np.flatnonzero(X_full[:, mi] == 1)
        rk0, _ = min_quad_rank(X_full[idx0][:, ri], y_full[idx0])
        rk1, _ = min_quad_rank(X_full[idx1][:, ri], y_full[idx1])
        print(f"  {fn} split on {mv}:")
        print(f"    {mv}==0 ({len(idx0)} care rows): quad_rank={rk0}")
        print(f"    {mv}==1 ({len(idx1)} care rows): quad_rank={rk1}")
        # Also check B = y(mv=0) ^ y(mv=1) on overlapping rest tuples!
        map0 = {tuple(X_full[i, ri].tolist()): int(y_full[i]) for i in idx0}
        map1 = {tuple(X_full[i, ri].tolist()): int(y_full[i]) for i in idx1}
        both_k = sorted(set(map0) & set(map1))
        Xb = np.array(both_k, dtype=np.int64)
        yb = np.array([map0[k] ^ map1[k] for k in both_k], dtype=np.int64)
        rkb, _ = min_quad_rank(Xb, yb)
        print(f"    derivative B=d{fn}/d{mv} ({len(both_k)} overlap rows): quad_rank={rkb}")

def check_q18_structure(bits):
    """
    Check q18 (95/128 care set, currently 7.0 T in restore18!) for:
      1) Does q18 = A ^ (w22 & B) or split on any var give <= 6.0 T?
      2) Check q18's existing 6-gate DAG (m0..m5): can it run in 6.5 T using restore_top-style HMR+CANDC?
      3) Check if q18 has a 5-gate or budget-2 6-gate formula!
    """
    print("\n=== Q18 STRUCTURE & 6.0/6.5-T ANALYSIS ===")
    ins = F.q18["inputs"]  # ['q17', 'w20', 'w21', 'w22', 'w23', 'w24', 'w25']
    X, y = dedup(bits, ins, "q18")
    for vi, vnm in enumerate(ins):
        rest = [j for j in range(len(ins)) if j != vi]
        i0 = np.flatnonzero(X[:, vi] == 0)
        i1 = np.flatnonzero(X[:, vi] == 1)
        rk0, _ = min_quad_rank(X[i0][:, rest], y[i0])
        rk1, _ = min_quad_rank(X[i1][:, rest], y[i1])
        print(f"  q18 split on {vnm}: v=0({len(i0)} rows) quad_rk={rk0}, v=1({len(i1)} rows) quad_rk={rk1}")
    # Also check q20(q19, w22, w23, w24, w25) (care 23/32) AND q20(q18, q19, w23, w24, w25) (care 23/32)
    for in_set, tgt in [
        (["q19", "w22", "w23", "w24", "w25"], "q20"),
        (["q18", "q19", "w23", "w24", "w25"], "q20"),
        (["q20", "w22", "w23", "w24", "w25"], "q21"),
        (["q18", "q20", "w21", "w23", "w24", "w25"], "q19"),
        (["q18", "q20", "w21", "w22", "w23", "w24", "w25"], "q19"),
    ]:
        try:
            Xt, yt = dedup(bits, in_set, tgt)
            rkt, _ = min_quad_rank(Xt, yt)
            print(f"  {tgt}({','.join(in_set)}) [{len(yt)}/{1<<len(in_set)}]: quad_rank={rkt}")
        except AssertionError:
            print(f"  {tgt}({','.join(in_set)}): NOT determined")

def main():
    bits = get_care_states()
    check_shannon_on_measured(bits)
    check_q18_structure(bits)
    X_w23, y_w23 = dedup(bits, F.w23["inputs"], "w23")
    X_q19, y_q19 = dedup(bits, F.q19["inputs"], "q19")
    search_45T_candc(X_w23, y_w23, "w23")
    search_45T_candc(X_q19, y_q19, "q19")

if __name__ == "__main__":
    main()
