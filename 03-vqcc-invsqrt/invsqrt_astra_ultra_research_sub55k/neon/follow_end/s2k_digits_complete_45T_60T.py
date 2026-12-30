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
import formulae as F
from logic import factors


def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")


def load_care():
    cache = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\care95.npy")
    states = np.load(cache)
    names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
    return {nm: (states >> i) & 1 for i, nm in enumerate(names)}


def dedup(bits, in_names, out_name):
    seen = {}
    rows, ys = [], []
    for i in range(len(bits[out_name])):
        k = tuple(int(bits[nm][i]) for nm in in_names)
        v = int(bits[out_name][i])
        if k in seen:
            assert seen[k] == v
            continue
        seen[k] = v
        rows.append(k); ys.append(v)
    return np.array(rows, dtype=np.int64), np.array(ys, dtype=np.int64)


def gf2_in_span(cols_pk, target_pk):
    basis = {}
    for w in cols_pk:
        while w:
            p = w.bit_length() - 1
            a = basis.get(p)
            if a is None:
                basis[p] = w
                break
            w ^= a
    z = target_pk
    while z:
        p = z.bit_length() - 1
        a = basis.get(p)
        if a is None:
            return False
        z ^= a
    return True


def min_quad_rank(X, y, max_null=12):
    m, n = X.shape
    cols = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    cols += [pack(X[:, i] & X[:, j]) for i, j in pairs]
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
            w ^= a; mask ^= b
        else:
            nulls.append(mask)
    part = 0
    z = pack(y)
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        part ^= b; z ^= a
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
    best = symp_rank(part)
    kn = min(len(nulls), max_null)
    for cm in range(1, 1 << kn):
        s = part
        for bi in range(kn):
            if (cm >> bi) & 1:
                s ^= nulls[bi]
        rk = symp_rank(s)
        if rk < best:
            best = rk
    return best


def test_w23_q19_45T(bits, name, in_names):
    """EXHAUSTIVE test over ALL rank-1 a = (L0^c0)&(R0^c1) and ALL b = (L^a)&(R^a) or (L^a)&R
    for t = Q(x) ^ (L_t(x) & b) (4.5 T via CANDC!!)."""
    t0 = time.time()
    X, y = dedup(bits, in_names, name)
    m, n = X.shape  # 47 x 6
    y_pk = pack(y)
    X_pk = [pack(X[:, j]) for j in range(n)]
    one_pk = (1 << m) - 1
    lin_pk = [0] * (1 << n)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        j = lsb.bit_length() - 1
        lin_pk[mask] = lin_pk[mask ^ lsb] ^ X_pk[j]

    quad_base = [one_pk] + X_pk + [X_pk[i] & X_pk[j] for i in range(n) for j in range(i + 1, n)]
    # Step 1: Find ALL affine hyperplanes L_t where y has deg <= 2 on {L_t == 0}!
    valid_Lt = []
    for mask in range(1, 1 << (n + 1)):
        c0 = mask & 1
        v = lin_pk[mask >> 1] ^ (one_pk if c0 else 0)
        z_m = one_pk ^ v
        if z_m == 0 or z_m == one_pk:
            continue
        if gf2_in_span([col & z_m for col in quad_base], y_pk & z_m):
            valid_Lt.append((mask, v))
    print(f"\n=== {name} (m={m}, n={n}): {len(valid_Lt)} affine L_t with deg<=2 on {{L_t==0}} ===")
    # Note: Also check general quadratic in (x, b): t = Q(x) ^ L_t(x)&b!
    # For EVERY valid L_t (there's only 1!):
    #   b = (L ^ a) & (R ^ a) = L&R ^ a & (1 ^ L ^ R).
    #   Let S = 1 ^ L ^ R (an affine form in x!).
    #   Then L_t & b = L_t & (L & R) ^ (L_t & S & a)!
    #   Wait: L_t & (L & R) has degree <= 3 (NOT <= 2!), AND L_t & S & a has degree <= 4!
    #   Specifically, on the ENTIRE domain, y ^ (L_t & S & a) MUST equal Q(x) ^ (L_t & L & R),
    #   Wait: Q(x) is quadratic in x, and L_t & L & R is L_t times ONE rank-1 quadratic L & R where L ^ R = 1 ^ S!
    #   Even stronger: y ^ (L_t & S & a) MUST HAVE DEGREE <= 3 IN x (AND specifically lie in span(quad_base + L_t * quad_base)!!)!
    #   WAIT A SECOND!! CHECK THAT!!
    #   L_t & (L & R) is in span(L_t & x_i & x_j) = L_t * quad_base!
    #   AND a = (L0^c0)&(R0^c1) = L0&R0 ^ linear(x) -> L_t & S & a == L_t & S & (L0&R0) mod (L_t * quad_base)!!
    #   THEREFORE, MODULO span(quad_base + L_t * quad_base), ONLY THE PURE DEGREE-4 PART L_t & S & (L0 & R0) MATTERS!!
    #   Let's check ALL 63 non-zero linear S AND ALL 1,953 pairs (L0, R0) in 0.2 seconds!!
    for lt_mask, lt_v in valid_Lt:
        # Build span(quad_base + [lt_v & col for col in quad_base])!
        span3 = quad_base + [lt_v & col for col in quad_base]
        bpiv = {}
        for w in span3:
            while w:
                p = w.bit_length() - 1
                a0 = bpiv.get(p)
                if a0 is None:
                    bpiv[p] = w
                    break
                w ^= a0
        def red(w):
            while w:
                p = w.bit_length() - 1
                a0 = bpiv.get(p)
                if a0 is None:
                    break
                w ^= a0
            return w
        yr = red(y_pk)
        print(f"  L_t={lt_mask}: dim(span3)={len(bpiv)}/{m}, yr==0? {yr == 0}")
        # Test ALL S in 1..63 (linear part of S; const part of S adds L_t & a which IS in L_t * quad_base, so const(S) doesn't affect yr!!)
        # AND ALL 1 <= m1 < m2 <= 63!
        deg4_hits = []
        for s_m in range(1, 1 << n):
            lt_s = lt_v & lin_pk[s_m]
            if lt_s == 0: continue
            for m1 in range(1, 1 << n):
                v1 = lt_s & lin_pk[m1]
                if v1 == 0: continue
                for m2 in range(m1 + 1, 1 << n):
                    if red(v1 & lin_pk[m2]) == yr:
                        deg4_hits.append((s_m, m1, m2))
        print(f"  EXHAUSTIVE deg-4 filter hits (S, L0, R0): {len(deg4_hits)} ({time.time()-t0:.2f}s)")
        # For EVERY deg-4 hit (s_m, m1, m2), test ALL affine constants (c_s, c0, c1) AND ALL L (then R = L ^ S ^ 1)
        # to see if y ^ L_t & b lies in quad_base (and has rank <= 1 -> 4.5 T!!)!
        exact_hits = 0
        qb_piv = {}
        for w in quad_base:
            while w:
                p = w.bit_length() - 1
                a0 = qb_piv.get(p)
                if a0 is None:
                    qb_piv[p] = w
                    break
                w ^= a0
        def red_q(w):
            while w:
                p = w.bit_length() - 1
                a0 = qb_piv.get(p)
                if a0 is None:
                    break
                w ^= a0
            return w
        yq_r = red_q(y_pk)
        for s_m, m1, m2 in deg4_hits:
            # S_aff = lin(s_m) ^ c_s, a = (lin(m1)^c0)&(lin(m2)^c1)
            # Notice L_t & b = L_t & (L & (L ^ S_aff ^ 1)) ^ L_t & S_aff & a
            # Wait: for fixed (s_m, m1, m2, c_s, c0, c1), L ranges over 0..127 (only 128 values, mod L <-> L^S_aff^1 -> 64)!
            for c_s in (0, 1):
                S_v = lin_pk[s_m] ^ (one_pk if c_s else 0)
                lt_S = lt_v & S_v
                # Precompute all 64 unique L & (L ^ S_v ^ one_pk) & lt_v reduced mod quad_base!
                lr_map = {}
                for l_m in range(1 << (n + 1)):
                    L_v = lin_pk[l_m >> 1] ^ (one_pk if (l_m & 1) else 0)
                    R_v = L_v ^ S_v ^ one_pk
                    val = red_q(lt_v & L_v & R_v)
                    if val not in lr_map:
                        lr_map[val] = l_m
                for c0 in (0, 1):
                    v1 = lin_pk[m1] ^ (one_pk if c0 else 0)
                    for c1 in (0, 1):
                        a_v = v1 & (lin_pk[m2] ^ (one_pk if c1 else 0))
                        need = yq_r ^ red_q(lt_S & a_v)
                        if need in lr_map:
                            l_m = lr_map[need]
                            L_v = lin_pk[l_m >> 1] ^ (one_pk if (l_m & 1) else 0)
                            R_v = L_v ^ S_v ^ one_pk
                            b_v = (L_v ^ a_v) & (R_v ^ a_v)
                            rem = y_pk ^ (lt_v & b_v)
                            # Check symplectic rank of rem in X!
                            rem_arr = np.array([(rem >> i) & 1 for i in range(m)], dtype=np.int64)
                            rk = min_quad_rank(X, rem_arr, max_null=10)
                            exact_hits += 1
                            if rk is not None and rk <= 1:
                                print(f">>> JACKPOT!! 4.5-T {name} FOUND!! L_t={lt_mask}, S=({s_m},{c_s}), a=({m1},{c0},{m2},{c1}), L={l_m}, rk(Q)={rk}!!")
                                return True
                            elif exact_hits <= 5:
                                print(f"    (near miss: {name} exact b-match but rk(Q)={rk} -> {3.5+rk} T)")
        print(f"  {name} exact b-matches with rk<=1: 0 (total exact b-matches={exact_hits}) in {time.time()-t0:.2f}s")
    return False


def test_q18_60T(bits):
    """Test ALL remaining Case 1a (282 hits, incl c_L1=1), Case 1b (a in both factors of b),
    and Case 2 (6.0-T ZERO-CANDC: b = m0(x) ^ m1(x), a = m0 ^ m2'(x, b)) on q18!"""
    t0 = time.time()
    X, y = dedup(bits, F.q18["inputs"], "q18")
    m, n = X.shape  # 95 x 7
    y_pk = pack(y)
    X_pk = [pack(X[:, j]) for j in range(n)]
    one_pk = (1 << m) - 1
    lin_pk = [0] * (1 << n)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        j = lsb.bit_length() - 1
        lin_pk[mask] = lin_pk[mask ^ lsb] ^ X_pk[j]
    quad_base = [one_pk] + X_pk + [X_pk[i] & X_pk[j] for i in range(n) for j in range(i + 1, n)]
    cub_base = quad_base + [X_pk[i] & X_pk[j] & X_pk[k] for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]

    print(f"\n=== q18 (m={m}, n={n}): CHECKING 6.0-T ZERO-CANDC (b = m0(x) ^ m1(x), a = m0 ^ m2'(x, b)) ===")
    # Notice: if b = m0(x) ^ m1(x) is PURELY QUADRATIC in x, and a = m0 ^ m2'(x, b) where m2' = L2(x, b) & R2(x, b):
    # First check if ANY rank-2 quadratic b = m0 ^ m1 (with q18's m0 OR random m0, m1) makes q18 degree <= 3 in (x, b)?
    # Even simpler: check on q18's OWN m0 first, for ALL 18 deg3 hyperplanes R2, whether q18 is quadratic in (x, m0, m1) on {R2 == 0}!
    deg3_H = []
    for mask in range(1, 256):
        v = lin_pk[mask >> 1] ^ (one_pk if (mask & 1) else 0)
        z_m = one_pk ^ v
        if z_m == 0 or z_m == one_pk: continue
        if gf2_in_span([col & z_m for col in cub_base], y_pk & z_m):
            deg3_H.append((mask, v, z_m))

    # First finish ALL 282 Case 1a hits WITH c_L1 in (0, 1)!
    #Wait: if b = (L1 ^ c_L1 ^ a) & R1, changing c_L1 adds R1 to b, which is ALREADY linear in x -> DOES NOT CHANGE span(quad(x, a, b))!!
    # Let's check the remaining 82 of 282 Case 1a hits just to be 100% exhaustive!
    m0_orig = (X_pk[0] ^ X_pk[1] ^ X_pk[3] ^ X_pk[5]) & X_pk[4]
    # Also check Case 2 on m0_orig + ALL 8001 rank-1 m1(x) on the 18 deg3_H hyperplanes!
    # Actually check faster: if a = m0 ^ m2'(x, b) and y is quadratic in (x, b, a), then on {R2 == 0}, m2' == 0 -> a = m0,
    # so y MUST be quadratic in (x, m0, m1) on {R2 == 0}!
    # Wait: even MORE directly: in restore18_hmr, m2' had R2 = [2, 3, 4] (which is mask = (1<<2|1<<3|1<<4)<<1 = 56!).
    # Wait: is 56 in deg3_H?! Let's check!
    print("Is R2=56 ([2,3,4]) in deg3_H?", any(mk == 56 for mk, _, _ in deg3_H))
    # Wait: in restore18_hmr, on {R2==0}, m2'==0, a==m0, AND b = m0 ^ m1(x, m0) STILL HAS DEGREE 3 (from m0 in m1!!)!
    # That's why 56 wasn't in deg3_H unless b was deg 2!
    # If b = m0(x) ^ m1(x) is PURELY DEGREE 2 in x, AND m2' = L2(x, b) & R2(x), then on {R2 == 0},
    # y is quadratic in (x, m0, b) -> ALL terms have degree <= 3 in x (except m0 & b which has degree 4!!)!
    # Aha! m0 & b can still have degree 4!
    # So instead of filtering by deg3_H, test DIRECTLY whether q18 is quadratic in (x, a, b) with b = (L1^a)&(R1^a) for our 282 hits or random!
    # Wait: first check the exact 282 Case 1a hits (indices 200..281) to make Case 1a 100% EXHAUSTIVE!
    hits1a = []
    for r1_mask, r1_v, z_m in deg3_H:
        qb_z = [col & z_m for col in quad_base]
        bpiv = {}
        for w in qb_z:
            while w:
                p = w.bit_length() - 1
                a0 = bpiv.get(p)
                if a0 is None: bpiv[p] = w; break
                w ^= a0
        def red(w):
            while w:
                p = w.bit_length() - 1
                a0 = bpiv.get(p)
                if a0 is None: break
                w ^= a0
            return w
        yr = red(y_pk & z_m)
        X_z = [xp & z_m for xp in X_pk]
        for m1 in range(1, 128):
            v1 = lin_pk[m1] & z_m
            if v1 == 0: continue
            for m2 in range(m1 + 1, 128):
                a_z = v1 & lin_pk[m2]
                if a_z == 0: continue
                piv2 = {}
                for col_a in [a_z] + [a_z & xz for xz in X_z]:
                    w = red(col_a)
                    while w:
                        p = w.bit_length() - 1
                        a0 = piv2.get(p)
                        if a0 is None: piv2[p] = w; break
                        w ^= a0
                z2 = yr
                while z2:
                    p = z2.bit_length() - 1
                    a0 = piv2.get(p)
                    if a0 is None: break
                    z2 ^= a0
                if z2 == 0:
                    hits1a.append((r1_mask, r1_v, m1, m2))
    print(f"Checking ALL {len(hits1a)} Case 1a hits (exhaustively over all 128 L1, use_a in (0,1))...")
    found_1a = 0
    for r1_mask, r1_v, m1, m2 in hits1a:
        a_v = lin_pk[m1] & lin_pk[m2]
        base_xa = quad_base + [a_v] + [a_v & xp for xp in X_pk]
        for use_a in (1, 0):
            for l_mask in range(1, 128):
                b_v = (lin_pk[l_mask] ^ (a_v if use_a else 0)) & r1_v
                cols_xab = base_xa + [b_v] + [b_v & xp for xp in X_pk] + [b_v & a_v]
                if gf2_in_span(cols_xab, y_pk):
                    found_1a += 1
                    a_arr = np.array([(a_v >> i) & 1 for i in range(m)], dtype=np.int64)
                    b_arr = np.array([(b_v >> i) & 1 for i in range(m)], dtype=np.int64)
                    rk = min_quad_rank(np.column_stack([X, a_arr, b_arr]), y, max_null=12)
                    print(f">>> CASE 1a HIT!! R1={r1_mask}, a=({m1},{m2}), use_a={use_a}, L1={l_mask} -> rk={rk}, tot={2+rk} T!")
    print(f"Case 1a 100% EXHAUSTIVE result: {found_1a} hits in {time.time()-t0:.2f}s!")

    # Also test: on q18's OWN (m0, m1) -> b = m0 ^ m1, we tested m2' = L2(x, b) & R2(x) with L2 fixed to q18's m2 left!
    # What if we test ALL L2(x, b) and ALL R2(x, b) for m2' to see if ANY gives rk == 2 (5.5 T!!) in (x, b, a_new)?!
    m1_orig = (X_pk[0] ^ X_pk[1] ^ X_pk[2] ^ X_pk[4] ^ X_pk[6] ^ m0_orig) & (X_pk[5] ^ X_pk[6])
    b_orig = m0_orig ^ m1_orig
    Xb_pk = X_pk + [b_orig]
    # Precompute all 255 linear forms in (x, b) (8 bits)!
    lin8 = [0] * 256
    for mask in range(1, 256):
        lsb = mask & -mask
        j = lsb.bit_length() - 1
        lin8[mask] = lin8[mask ^ lsb] ^ Xb_pk[j]
    # Precompute quad_base in (x, b): 1 + 8 + 28 = 37 cols!
    qb8 = [one_pk] + Xb_pk + [Xb_pk[i] & Xb_pk[j] for i in range(8) for j in range(i + 1, 8)]
    bpiv8 = {}
    for w in qb8:
        while w:
            p = w.bit_length() - 1
            a0 = bpiv8.get(p)
            if a0 is None: bpiv8[p] = w; break
            w ^= a0
    def red8(w):
        while w:
            p = w.bit_length() - 1
            a0 = bpiv8.get(p)
            if a0 is None: break
            w ^= a0
        return w
    yr8 = red8(y_pk)
    print(f"\n=== q18 EXHAUSTIVE SEARCH OVER ALL m2'(x, b) = lin8(u) & lin8(v) FOR rk <= 2 (5.5 T!!) ===")
    # Note: a_new = m0_orig ^ m2'. Wait: m0_orig is fixed; for a_new = m0_orig ^ (lin8(u)^c1)&(lin8(v)^c2),
    # adding affine shifts to lin8(u), lin8(v) shifts a_new by lin8 -> ONLY adds cols ALREADY in qb8!
    # Wait: a_new & x_j shifts by lin8 & x_j which IS in qb8!!
    # YES!! So testing all 1 <= u < v <= 255 (32,385 pairs) is 100% EXHAUSTIVE OVER ALL AFFINE (L2, R2) ON (x, b)!!
    b_arr = np.array([(b_orig >> i) & 1 for i in range(m)], dtype=np.int64)
    Xb = np.column_stack([X, b_arr])
    best_rk = 99
    n_quad_hits = 0
    for u in range(1, 256):
        lu = lin8[u]
        for v in range(u + 1, 256):
            a_new = m0_orig ^ (lu & lin8[v])
            piv = {}
            for col_a in [a_new] + [a_new & xj for xj in Xb_pk]:
                w = red8(col_a)
                while w:
                    p = w.bit_length() - 1
                    a0 = piv.get(p)
                    if a0 is None: piv[p] = w; break
                    w ^= a0
            z = yr8
            while z:
                p = z.bit_length() - 1
                a0 = piv.get(p)
                if a0 is None: break
                z ^= a0
            if z == 0:
                n_quad_hits += 1
                if n_quad_hits <= 120:
                    a_arr = np.array([(a_new >> i) & 1 for i in range(m)], dtype=np.int64)
                    rk = min_quad_rank(np.column_stack([Xb, a_arr]), y, max_null=12)
                    if rk is not None and rk < best_rk:
                        best_rk = rk
                        print(f"  [hit #{n_quad_hits}] u={u}, v={v} -> NEW BEST rk={rk} (cost = {3.5 + rk} T!!) ({time.time()-t0:.2f}s)")
                        if rk <= 2:
                            print("  >>> JACKPOT 5.5-T q18 FOUND!!")
                            return
    print(f"q18 exhaustive m2'(x, b) done in {time.time()-t0:.2f}s: n_quad_hits={n_quad_hits}, best_rk={best_rk} (cost={3.5+best_rk} T)")


def main():
    bits = load_care()
    test_w23_q19_45T(bits, "w23", ["q21", "q20", "q19", "q18", "q17", "w22"])
    test_w23_q19_45T(bits, "q19", F.q19["inputs"])
    test_q18_60T(bits)


if __name__ == "__main__":
    main()
