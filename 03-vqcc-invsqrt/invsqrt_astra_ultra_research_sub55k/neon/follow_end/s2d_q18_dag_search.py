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

def min_quad_rank(X, y, max_null=10):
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
            return None, None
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
    best = (symp_rank(part), part)
    kn = min(len(nulls), max_null)
    for cm in range(1, 1 << kn):
        s = part
        for bi in range(kn):
            if (cm >> bi) & 1:
                s ^= nulls[bi]
        rk = symp_rank(s)
        if rk < best[0]:
            best = (rk, s)
    return best

def eval_prog_gates(prog, X):
    vals = [X[:, i].copy() for i in range(X.shape[1])]
    for g in prog["gates"]:
        L = np.zeros(X.shape[0], dtype=np.int64)
        for i in g["left"]:
            if i < 0: L ^= 1
            else: L ^= vals[i]
        R = np.zeros(X.shape[0], dtype=np.int64)
        for i in g["right"]:
            if i < 0: R ^= 1
            else: R ^= vals[i]
        vals.append(L & R)
    return vals

def main():
    bits = load_care()
    X, y = dedup(bits, F.q18["inputs"], "q18")
    m, n = X.shape  # 95 x 7
    vals = eval_prog_gates(F.q18, X)
    m0, m1, m2 = vals[7], vals[8], vals[9]
    print("=== CHECKING Q18 EXISTING m0, m1, m2 AND NEARBY RESTORE_TOP / BUDGET-2 DAGS ===")

    # 1. Check if q18's EXISTING m0, m1 already allow a DIFFERENT m2' = L2(x, b) & R2(x, b) (where b = m1 or b = m0^m1)
    # such that q18 is quadratic of rank <= 3 in (x, b, m0 ^ m2') [restore_top -> 6.5 T!!]
    # OR quadratic of rank <= 3 in (x, m1, m2') + P(x, m0, m1) [budget=2 -> 6.0 T!!]
    for b_name, b_vec in [("m1", m1), ("m0^m1", m0 ^ m1)]:
        Xb = np.column_stack([X, b_vec])  # 95 x 8
        Xb_aug = np.column_stack([np.ones(m, dtype=np.int64), Xb])  # 95 x 9
        # Precompute quadratic basis of Xb (1 + 8 + 28 = 37 cols)
        base_xb = (
            [pack(np.ones(m, dtype=np.int64))]
            + [pack(Xb[:, j]) for j in range(8)]
            + [pack(Xb[:, i] & Xb[:, j]) for i in range(8) for j in range(i + 1, 8)]
        )
        y_pk = pack(y)
        # Build all 256 linear forms of Xb (512 affine)
        lin_xb = [np.zeros(m, dtype=np.int64) for _ in range(512)]
        for mk in range(1, 512):
            lsb = mk & -mk
            bi = lsb.bit_length() - 1
            lin_xb[mk] = lin_xb[mk ^ lsb] ^ Xb_aug[:, bi]
        rng = np.random.default_rng(123)
        t0 = time.time()
        # Test 1: restore_top (a_new = m0 ^ m2'(x, b), check if y is quad of rank <= 3 in (X, b, a_new)!)
        # Test 2: budget=2 (check if y is quad of rank <= 3 in (X, b, m2')!)
        # WAIT: Even better! In restore_top, y = quad(X, b, m0 ^ m2') ->
        # Check if y is deg 2 in (X, b, m0 ^ m2') (ONLY 1 + 9 + 36 = 46 cols vs 95 rows -> 0.05 ms/test!)
        # AND check specifically m2' derived from q18's m2 by dropping m0!
        # Wait: in q18's m2 = (0^1^3^4^5^m0^m1) & (2^3^6^m0):
        # For b = m0^m1, the left factor ALREADY ONLY USES b = m0^m1! Only the right factor had m0!
        # So test ALL 256 right factors R2(x, b) with the EXACT left factor (0^1^3^4^5^b) (and variations)!
        left_exact = X[:, 0] ^ X[:, 1] ^ X[:, 3] ^ X[:, 4] ^ X[:, 5] ^ b_vec
        print(f"\nTesting exact left factor + all 512 right factors for b={b_name}:")
        hits_rt = 0
        hits_b2 = 0
        for r_mk in range(1, 512):
            m2p = left_exact & lin_xb[r_mk]
            # Test restore_top: a_new = m0 ^ m2p
            anew = m0 ^ m2p
            cols_rt = base_xb + [pack(anew)] + [pack(anew & Xb[:, j]) for j in range(8)]
            if gf2_solve(cols_rt, y_pk) is not None:
                hits_rt += 1
                rk, sol = min_quad_rank(np.column_stack([Xb, anew]), y)
                print(f"  >>> RESTORE_TOP HIT!! b={b_name}, r_mk={r_mk}, quad_rk={rk} -> {3.5 + rk} T!!")
            # Test budget-2: pure m2p (no m0 in outputs at all!)
            cols_b2 = base_xb + [pack(m2p)] + [pack(m2p & Xb[:, j]) for j in range(8)]
            if gf2_solve(cols_b2, y_pk) is not None:
                hits_b2 += 1
                rk, sol = min_quad_rank(np.column_stack([Xb, m2p]), y)
                print(f"  >>> BUDGET-2 HIT!! b={b_name}, r_mk={r_mk}, quad_rk={rk} -> {3 + rk} T!!")
        # Also test random 15000 pairs (L2, R2) in Xb for BOTH restore_top and budget-2!
        for tr in range(15000):
            l_mk = int(rng.integers(1, 512))
            r_mk = int(rng.integers(1, 512))
            m2p = lin_xb[l_mk] & lin_xb[r_mk]
            anew = m0 ^ m2p
            cols_rt = base_xb + [pack(anew)] + [pack(anew & Xb[:, j]) for j in range(8)]
            if gf2_solve(cols_rt, y_pk) is not None:
                hits_rt += 1
                rk, sol = min_quad_rank(np.column_stack([Xb, anew]), y)
                print(f"  >>> RANDOM RESTORE_TOP HIT!! b={b_name}, l={l_mk}, r={r_mk}, quad_rk={rk} -> {3.5 + rk} T!!")
                if rk <= 3: break
            cols_b2 = base_xb + [pack(m2p)] + [pack(m2p & Xb[:, j]) for j in range(8)]
            if gf2_solve(cols_b2, y_pk) is not None:
                hits_b2 += 1
                rk, sol = min_quad_rank(np.column_stack([Xb, m2p]), y)
                print(f"  >>> RANDOM BUDGET-2 HIT!! b={b_name}, l={l_mk}, r={r_mk}, quad_rk={rk} -> {3 + rk} T!!")
                if rk <= 3: break
        print(f"  b={b_name}: hits_rt={hits_rt}, hits_b2={hits_b2} ({time.time()-t0:.1f}s)")

    # 2. ALSO CHECK: Can q18 be written as a 6-T budget-2 circuit using THE EXACT SAME m0, m1, m2,
    # Wait: in q18, m2 = (0^1^3^4^5^m0^m1) & (2^3^6^m0).
    # Notice m0 = (0^1^3^5) & 4!
    # Check if q18's m0 can be REPLACED by m0' = P(x) AND m1' = P(x, m0') so that m2' ONLY depends on (x, m0'^m1')!
    # Wait: we can ALSO check w22's EXACT formula symmetry!
    # Remember w22(q21, q20, q19, q18, q17, q16, w21) -> w22 is the FORWARD digit, and q18(q17, w20..w25) is the INVERSE digit!
    # Let's check the exact truth table / ANF of q18 vs w22: how many monomials does q18 have on 95/128?
    print("\n=== CHECKING DIRECT BUDGET-2 SPLIT: y = P_a(x, m0) ^ Q(x, m1, m2) ===")
    # Look! What if we just check if q18 ^ (L_a & R_a) (for ANY rank-1 or deg-3 term) drops to deg-3 or 5 gates?!
    # First check: can q18 be written with ONLY 2 internal gates (m0, m1) + quadratic in (x, m0, m1)?
    # Check if y is deg 2 in (x, m0, m1) for q18's existing m0, m1!
    rk_01, _ = min_quad_rank(np.column_stack([X, m0, m1]), y)
    print("  q18 quad rank in (X, m0, m1):", rk_01)
    rk_012, _ = min_quad_rank(np.column_stack([X, m0, m1, m2]), y)
    print("  q18 quad rank in (X, m0, m1, m2):", rk_012)

    # 3. CHECK ALL 128 SUB-PROBLEMS: What if q18 is computed WITH q21 (already on wire M[0] = w25!!)?
    # No, M[0] holds w25, not q21. What about w19 or q16 or q15?
    # WAIT A SECOND!! DOES q18 BECOME SIMPLER IF WE ALSO PASS q16, q15, w19 (ALL ALREADY LIVE DURING restore()!!)?!
    # Let's check!! (q16 = v[1], q15 = v[0], w19 = word[18] are ALL LIVE during restore()!!)

if __name__ == "__main__":
    main()
