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
from prefix import solve as gf2_solve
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


def main():
    t0 = time.time()
    bits = load_care()
    X, y = dedup(bits, F.q18["inputs"], "q18")
    m, n = X.shape  # 95 x 7
    y_pk = pack(y)
    X_pk = [pack(X[:, j]) for j in range(n)]
    one_pk = (1 << m) - 1

    # Precompute ALL 127 non-zero linear forms on X (and 254 non-const affine forms)!
    lin_pk = [0] * 128
    for mask in range(1, 128):
        lsb = mask & -mask
        j = lsb.bit_length() - 1
        lin_pk[mask] = lin_pk[mask ^ lsb] ^ X_pk[j]

    # Precompute ALL degree <= 2 columns on X: 1 + 7 + 21 = 29 cols -> RREF quotient!
    quad_base = [one_pk] + X_pk + [X_pk[i] & X_pk[j] for i in range(n) for j in range(i + 1, n)]
    # Precompute ALL degree <= 3 columns on X: 29 + 35 = 64 cols!
    cub_base = quad_base + [X_pk[i] & X_pk[j] & X_pk[k] for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]

    print(f"q18: m={m}, n={n}, in quad_base? {gf2_in_span(quad_base, y_pk)}, in cub_base? {gf2_in_span(cub_base, y_pk)}")

    # === CHECK 1: Which rank-1 quadratics a = L0 & R0 make q18 CUBIC in (x, a) (deg <= 3 on x plus deg <= 2 in x times a)?! ===
    # Wait: if q18 is quadratic in (x, a, b) where b = (L1(x) ^ c*a) & R1(x), then:
    # q18 = Q(x, a) ^ L_b(x, a) & b  ==>  on {b == 0} it is Q(x, a), AND on ALL rows it has deg <= 3 in (x, a) if c=0, or deg <= 4 via a & R1 & L_b!
    # Even better: check FIRST if ANY single product a = L0 & R0 (with affine L0, R0) puts y in span(cub_base + [a * x_i * x_j])? No, wait:
    # Let's test Case 1 (5.0T / 6.0T): a = L0 & R0, b = L1(x, a) & R1(x, a), y quadratic in (x, a, b)!
    # Necessary condition for y to be quadratic in (x, a, b):
    #   On {R1 == 0}: b == 0, so y MUST BE QUADRATIC IN (x, a)!!
    #   WAIT A SECOND!! THAT'S A HUGE EXACT FILTER!!
    #   Check ALL 254 non-const affine forms R1: on {R1 == 0} (47-48 rows!), is y quadratic in (x, a) for SOME a = L0 & R0?!
    #   NO! Even stronger: on {R1 == 0}, if a = L0 & R0, then on {R1 == 0, L0 == 0}, BOTH a == 0 AND b == 0, so y MUST BE QUADRATIC IN x ALONE!!
    #   WAIT A SECOND!! STOP AND CHECK THAT!!
    #   Let's check ALL 254 affine hyperplanes H (dim 6, ~47 rows): on which H is q18 ALREADY degree <= 2 or degree <= 3?!
    print("\n=== SCANNING ALL 254 AFFINE HYPERPLANES H FOR q18 DEGREE ON {H==0} ===")
    deg2_H = []
    deg3_H = []
    for mask in range(1, 256):
        c0 = mask & 1
        v = lin_pk[mask >> 1] ^ (one_pk if c0 else 0)
        z_mask = one_pk ^ v  # bits where H == 0!
        if z_mask == 0 or z_mask == one_pk:
            continue
        if gf2_in_span([col & z_mask for col in quad_base], y_pk & z_mask):
            deg2_H.append((mask, z_mask.bit_count()))
        elif gf2_in_span([col & z_mask for col in cub_base], y_pk & z_mask):
            deg3_H.append((mask, z_mask.bit_count()))
    print(f"Hyperplanes with q18 deg<=2 on {{H==0}}: {len(deg2_H)}: {deg2_H[:10]}")
    print(f"Hyperplanes with q18 deg<=3 on {{H==0}}: {len(deg3_H)}: {deg3_H[:12]}")

    # === CHECK 2: For EVERY (H1, H2) where H1 is in deg3_H (or any deg2_H!), check Case 1: ===
    # If b = L1(x, a) & R1(x) and q18 is quadratic in (x, a, b), then on {R1 == 0}, b == 0 so q18 is quadratic in (x, a)!
    # Notice: if q18 is quadratic in (x, a), then on {R1 == 0}, q18 is in span(quad_base(x), a, a*x_0..a*x_6), which has deg <= 3 in x!!
    # THEREFORE R1 MUST BE IN deg2_H U deg3_H!! (EXACT MATHEMATICAL NECESSARY CONDITION!!)
    cand_R1 = deg2_H + deg3_H
    print(f"\n=== CHECK 1 (EXACT!!): TESTING ALL {len(cand_R1)} POSSIBLE R1 HYPERPLANES FOR 5.0T/6.0T (a, b) -> quad(x,a,b) ===")
    # Wait: what if b = L1(x, a) & R1(x, a) where a is in BOTH factors of b?
    # Note (L1 ^ a) & (R1 ^ a) = L1&R1 ^ a&(1 ^ L1 ^ R1), which STILL has R1' = 1 ^ L1 ^ R1? No, on {L1=0, R1=0} b=a (not 0), wait:
    # (L1 ^ a) & (R1 ^ a) == L1&R1 ^ (a & (1 ^ L1 ^ R1)) — that has deg <= 3 in x, so on {a == 0} it equals L1&R1,
    # Wait: if we write b = f(x, a), ANY 1-product gate b = F1(x, a) & F2(x, a) has:
    # - Case 1a: a not in F2 -> F2 = R1(x) -> on {R1 == 0}, b == 0 -> R1 MUST be in deg2_H U deg3_H!
    # - Case 1b: a in BOTH F1 and F2 -> F1 = L1(x)^a, F2 = R1(x)^a -> F1 & F2 = L1&R1 ^ a&(1^L1^R1) -> on {L1 ^ R1 == 1}, b = L1&R1 (deg 2!), wait: on {a == 0}, b = L1&R1, so q18 is deg 2 in (x, L1&R1) -> deg <= 3 on {a == 0}!!
    # Let's check ALL rank-1 a = L0 & R0 (purely quadratic) on every R1 in cand_R1!
    # Precompute unique rank-1 quadratics a = L0 & R0 (up to affine equivalence? Just all pairs 1<=m1<m2<=127, 8001 pairs!)
    # Actually also allow affine shifts (c0, c1): a = (L0^c0) & (R0^c1) = L0&R0 ^ c1*L0 ^ c0*R0 ^ c0*c1 — linear shift of a DOES NOT CHANGE span(quad(x, a))!!
    # WHOA!! Linear shift of a does NOT change span(quad(x, a))!! So there are ONLY 8,001 distinct a = L0 & R0 to test!!
    # Wait: linear shift of a DOES change a & x_i by linear terms of x_i (already in quad_base!)!
    # YES!! Adding any affine function of x to a ONLY shifts (a, a*x_i) by elements of quad_base!!
    # So testing the 8,001 pairs (m1, m2) with 1 <= m1 < m2 <= 127 is 100% EXHAUSTIVE OVER ALL AFFINE (L0, R0)!!
    hits_case1a = []
    for r1_mask, r1_cnt in cand_R1:
        c0 = r1_mask & 1
        r1_v = lin_pk[r1_mask >> 1] ^ (one_pk if c0 else 0)
        z_m = one_pk ^ r1_v
        # Pre-reduce quad_base on z_m!
        qb_z = [col & z_m for col in quad_base]
        yq_z = y_pk & z_m
        # Check which of the 8001 a = L0 & R0 put yq_z in span(qb_z + [a*1, a*x_0..a*x_6] & z_m)!
        # Pre-build RREF basis for qb_z!
        bpiv = {}
        for w in qb_z:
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
        yr = red(yq_z)
        if yr == 0:
            hits_case1a.append((r1_mask, 0, 0))
            continue
        # Note: testing 8001 pairs per R1 takes ~0.15s per R1! Let's check how many cand_R1 there are first!
        if len(cand_R1) <= 40:
            X_z = [xp & z_m for xp in X_pk]
            for m1 in range(1, 128):
                v1 = lin_pk[m1] & z_m
                if v1 == 0: continue
                for m2 in range(m1 + 1, 128):
                    a_z = v1 & lin_pk[m2]
                    if a_z == 0: continue
                    # Check if yr is in span of red(a_z), red(a_z & X_z[0..6])!
                    # Wait: fast check using local piv dict starting from bpiv? Copy bpiv is slow; better compress to quotient space!
                    # Actually just check in full if <= 8 rows? Wait: RREF quotient takes 10 lines and is 20x faster!
                    piv2 = {}
                    for col_a in [a_z] + [a_z & xz for xz in X_z]:
                        w = red(col_a)
                        while w:
                            p = w.bit_length() - 1
                            a0 = piv2.get(p)
                            if a0 is None:
                                piv2[p] = w
                                break
                            w ^= a0
                    z2 = yr
                    while z2:
                        p = z2.bit_length() - 1
                        a0 = piv2.get(p)
                        if a0 is None:
                            break
                        z2 ^= a0
                    if z2 == 0:
                        hits_case1a.append((r1_mask, m1, m2))
                        if len(hits_case1a) <= 20:
                            print(f"  [CASE 1a FILTER HIT!] R1={r1_mask} (cnt={r1_cnt}), a=lin({m1})&lin({m2}) ({time.time()-t0:.2f}s)")
    print(f"Case 1a filter hits: {len(hits_case1a)} in {time.time()-t0:.2f}s")

    # For each (R1, m1, m2) hit, test ALL L1(x, a) = (lin_mask, c0, use_a) to see if y is quadratic in (x, a, b)!
    if hits_case1a:
        print("\n=== TESTING FULL QUADRATICITY IN (x, a, b) FOR CASE 1a HITS ===")
        tested_a = set()
        for r1_mask, m1, m2 in hits_case1a[:200]:
            c_r1 = r1_mask & 1
            r1_v = lin_pk[r1_mask >> 1] ^ (one_pk if c_r1 else 0)
            a_v = lin_pk[m1] & lin_pk[m2] if m1 else 0
            # Note: adding affine shift to a changes b = (L1 ^ a) & R1 only by (affine & R1), which is ALREADY covered by varying L1!
            # Wait: what if a has affine shift (L0 ^ c1) & (R0 ^ c2) -> changes a & R1 by L0&R1, R0&R1 (already in L1&R1)!
            # So we ONLY need to test L1 = lin(l_mask) ^ a (and lin(l_mask) without a)!
            # Actually, for fixed (a_v, r1_v), b = (L1(x) ^ use_a * a_v) & r1_v.
            # Notice on {r1_v == 1}, b = L1(x) ^ use_a * a_v (LINEAR in (x, a)!!),Wait: NO, q18 can use b & x_i = (L1 & r1_v & x_i) ^ (use_a & a_v & r1_v & x_i)!
            base_xa = quad_base + ([a_v] + [a_v & xp for xp in X_pk] if m1 else [])
            for use_a in (1, 0):
                for l_mask in range(1, 128):
                    b_v = (lin_pk[l_mask] ^ (a_v if use_a else 0)) & r1_v
                    cols_xab = base_xa + [b_v] + [b_v & xp for xp in X_pk] + ([b_v & a_v] if m1 else [])
                    if gf2_in_span(cols_xab, y_pk):
                        # Compute exact symplectic rank!
                        a_arr = np.array([(a_v >> i) & 1 for i in range(m)], dtype=np.int64)
                        b_arr = np.array([(b_v >> i) & 1 for i in range(m)], dtype=np.int64)
                        Xab = np.column_stack([X, a_arr, b_arr]) if m1 else np.column_stack([X, b_arr])
                        rk = min_quad_rank(Xab, y, max_null=12)
                        tot_T = (2 if m1 else 1) + rk
                        print(f">>> CASE 1 HIT!! R1={r1_mask}, a=({m1},{m2}), use_a={use_a}, L1={l_mask} -> rk={rk}, TOTAL={tot_T}.0 T!! ({time.time()-t0:.2f}s)")
                        if tot_T <= 6:
                            print("    BEATS 6.5 T!!")
                            return

    # === CHECK 3: Test Case 2 (6.0 T ZERO-CANDC!!) on q18's OWN m0 (and other m0s):
    # b = m0(x) ^ m1(x) (m1 PURELY QUADRATIC in x, NO m0!), a = m0 ^ m2'(x, b), rk(x, b, a) <= 3 -> 6.0 T!! ===
    print(f"\n=== CHECK 3 (6.0-T ZERO-CANDC!!): b = m0(x) ^ m1(x), a = m0 ^ m2'(x, b) ({time.time()-t0:.2f}s) ===")
    # Note: for ANY fixed (m0, m1) purely quadratic in x, b = m0 ^ m1 is purely quadratic in x!
    # Wait: if b is purely quadratic in x, and a = m0 ^ m2'(x, b), then:
    # - deg(b) <= 2, deg(m2'(x, b)) <= 3 (from b & x_i), deg(a & x_i) <= 4!
    # Wait: in s2e, m2' had factor R2 = [2, 3, 4] (purely in x!) -> on {R2 == 0}, m2' == 0, so a == m0!
    # Let's check for R2 in cand_R1 (where q18 is deg <= 3 on {R2 == 0}):
    # On {R2 == 0}, a == m0, so q18 is quadratic in (x, b, m0) -> actually just check ALL R2 in cand_R1 with q18's own m0 first!
    m0_orig = (X_pk[0] ^ X_pk[1] ^ X_pk[3] ^ X_pk[5]) & X_pk[4]
    # Check if m0_orig ^ m1(x) works for any rank-1 m1(x) and any m2'(x, b) = (L2(x) ^ b) & R2(x)!
    #Wait: on {R2 == 0}, m2' == 0 -> a = m0_orig, b = m0_orig ^ m1 -> span(x, b, a) == span(x, m0_orig, m1)!!
    # So test ALL 254 R2? No, start with R2 in cand_R1!
    print(f"Done in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
