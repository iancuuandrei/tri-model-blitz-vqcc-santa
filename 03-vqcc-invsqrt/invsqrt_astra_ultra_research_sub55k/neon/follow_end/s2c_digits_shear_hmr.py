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

def test_measured_wire_shear(bits, fn_name, in_names, out_name, meas_var):
    """
    Test replacing meas_var by meas_var' = meas_var ^ (L0(rest) & R0(rest)) [1 T, 0 T to uncompute via CZ on HMR!!].
    Check if out_name(meas_var', rest) becomes:
      (a) degree 2 (quadratic of rank <= 3 -> TOTAL 4.0 T vs 5.0 T!!), OR
      (b) has a 1-internal-gate 3-product formula (m1 -> h [1 T], quadratic rank<=2 in (x', m1) [2 T] -> TOTAL 4.0 T!!)!
    """
    print(f"\n=== MEASURED-WIRE NONLINEAR SHEAR ON {fn_name} (meas={meas_var}) ===")
    X, y = dedup(bits, in_names, out_name)
    m, n = X.shape  # 47 x 6
    mi = in_names.index(meas_var)
    rest_idx = [j for j in range(n) if j != mi]
    R = X[:, rest_idx]  # 47 x 5
    R_aug = np.column_stack([np.ones(m, dtype=np.int64), R])  # 47 x 6

    # All 64 affine forms on the 5 rest variables
    aff = []
    for mask in range(64):
        v = np.zeros(m, dtype=np.int64)
        for j in range(6):
            if (mask >> j) & 1:
                v ^= R_aug[:, j]
        aff.append(v)

    # Enumerate ALL distinct rank-1 quadratic forms q0 = L0 & R0 on the 5 rest vars!
    seen_q0 = set()
    q0_list = []
    for l0 in range(2, 64):
        for r0 in range(l0 + 1, 64):
            q0 = aff[l0] & aff[r0]
            pk = pack(q0)
            if pk not in seen_q0:
                seen_q0.add(pk)
                q0_list.append((l0, r0, q0))
    print(f"  Testing all {len(q0_list)} distinct rank-1 shears {meas_var}' = {meas_var} ^ L0&R0...")

    # Also test: does ANY rank-1 shear make y degree-2 in (X', rest)?
    deg2_hits = []
    # Precompute rest quadratic columns (1 + 5 + 10 = 16 cols)
    base_rest = (
        [pack(np.ones(m, dtype=np.int64))]
        + [pack(R[:, j]) for j in range(5)]
        + [pack(R[:, i] & R[:, j]) for i in range(5) for j in range(i + 1, 5)]
    )
    y_pk = pack(y)
    for l0, r0, q0 in q0_list:
        mp = X[:, mi] ^ q0
        cols = base_rest + [pack(mp)] + [pack(mp & R[:, j]) for j in range(5)]
        if gf2_solve(cols, y_pk) is not None:
            Xp = X.copy(); Xp[:, mi] = mp
            rk, sol = min_quad_rank(Xp, y)
            deg2_hits.append((rk, l0, r0, sol))
            print(f"  >>> BOOM!! DEG-2 HIT!! shear=({l0},{r0}), quad_rank={rk} -> TOTAL = {1 + rk} T!!")
    print(f"  Rank-1 shear -> deg-2 hits: {len(deg2_hits)}")

    # ALSO TEST: Rank-1 shear -> 3-product DAG (m1 = P(X') -> y is rank<=2 quadratic in (X', m1) -> 1 + 1 + 2 = 4.0 T!!)!
    # Notice: if y is deg-3 in X', check which shears make y deg-3 in X' FIRST (a necessary condition for 1 internal gate m1 + rank<=2 if m1 is quadratic!)!
    # Wait: a 3-product DAG (m1 = L1(X')&R1(X'), y = quad(X', m1)) CAN have deg-3 in X' (and if m1 is multiplied by m1? No, m1^2=m1; deg(m1)=2, so m1*x has deg 3 -> y MUST BE DEG <= 3 IN X'!!)!
    # CHECK WHICH SHEARS MAKE y DEGREE <= 3 IN X'!! (Super fast: 1 + 6 + 15 + 20 = 42 cols vs 47 rows!)
    base_rest3 = base_rest + [pack(R[:, i] & R[:, j] & R[:, k]) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)]
    pairs5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    deg3_shears = []
    for l0, r0, q0 in q0_list:
        mp = X[:, mi] ^ q0
        cols3 = (
            base_rest3
            + [pack(mp)]
            + [pack(mp & R[:, j]) for j in range(5)]
            + [pack(mp & R[:, i] & R[:, j]) for i, j in pairs5]
        )
        if gf2_solve(cols3, y_pk) is not None:
            deg3_shears.append((l0, r0, q0))
    print(f"  Rank-1 shears making {fn_name} DEGREE <= 3 in ({meas_var}', rest): {len(deg3_shears)} / {len(q0_list)}!!")

    # If ANY shear makes y deg <= 3 in X', test ALL rank-1 m1 = L1(X') & R1(X') to see if y becomes deg-2 (rank <= 2!) in (X', m1)!!
    if deg3_shears:
        t0 = time.time()
        rng = np.random.default_rng(7)
        for idx_s, (l0, r0, q0) in enumerate(deg3_shears[:20]):
            Xp = X.copy(); Xp[:, mi] = X[:, mi] ^ q0
            Xp_aug = np.column_stack([np.ones(m, dtype=np.int64), Xp])
            base_xp = (
                [pack(np.ones(m, dtype=np.int64))]
                + [pack(Xp[:, j]) for j in range(6)]
                + [pack(Xp[:, i] & Xp[:, j]) for i in range(6) for j in range(i + 1, 6)]
            )
            # Build all 64 linear vectors of Xp (128 affine)
            lin_xp = [np.zeros(m, dtype=np.int64) for _ in range(128)]
            for mk in range(1, 128):
                lsb = mk & -mk
                b = lsb.bit_length() - 1
                lin_xp[mk] = lin_xp[mk ^ lsb] ^ Xp_aug[:, b]
            # Test ALL distinct rank-1 quadratic m1 = L1 & R1 on Xp (up to linear: ~1953 pairs)!
            # Actually check random 4000 pairs (or all 63*62/2 = 1953 linear pairs!)
            hits_m1 = 0
            for a1 in range(1, 64):
                va = lin_xp[a1 << 1]
                for b1 in range(a1 + 1, 64):
                    m1 = va & lin_xp[b1 << 1]
                    cols_m1 = base_xp + [pack(m1)] + [pack(m1 & Xp[:, j]) for j in range(6)]
                    if gf2_solve(cols_m1, y_pk) is not None:
                        hits_m1 += 1
                        Xpm = np.column_stack([Xp, m1])
                        rk, sol = min_quad_rank(Xpm, y)
                        if rk is not None and rk <= 2:
                            print(f"  >>> EUREKA 4.0-T {fn_name}!! shear=({l0},{r0}), m1=({a1<<1},{b1<<1}), quad_rank_in_(X',m1)={rk} -> TOTAL = {1 + 1 + rk} T (VS 5.0 T!!)!!")
                            return (l0, r0, a1 << 1, b1 << 1, rk, sol)
            if hits_m1:
                print(f"    shear #{idx_s} ({l0},{r0}): {hits_m1} deg-2 m1 hits (checking if rank<=2...)")
        print(f"  Checked {min(20, len(deg3_shears))} deg-3 shears in {time.time()-t0:.1f}s")

    # ALSO CHECK: What if we allow a RANK-2 shear on meas_var (2 T, 0 T uncompute via 2 CZs!!)?
    # Then y only needs to be QUADRATIC RANK <= 2 in X' (2 + 2 = 4.0 T!!)!
    # Test random 3000 rank-2 shears for deg-2 y(X')!
    rng = np.random.default_rng(99)
    for tr in range(3000):
        i1 = int(rng.integers(len(q0_list)))
        i2 = int(rng.integers(len(q0_list)))
        mp = X[:, mi] ^ q0_list[i1][2] ^ q0_list[i2][2]
        cols = base_rest + [pack(mp)] + [pack(mp & R[:, j]) for j in range(5)]
        if gf2_solve(cols, y_pk) is not None:
            Xp = X.copy(); Xp[:, mi] = mp
            rk, sol = min_quad_rank(Xp, y)
            if rk is not None and rk <= 2:
                print(f"  >>> EUREKA 4.0-T RANK-2 SHEAR {fn_name}!! q0=({q0_list[i1][:2]},{q0_list[i2][:2]}), quad_rk={rk} -> TOTAL={2+rk} T!!")
                return ("rank2", q0_list[i1][:2], q0_list[i2][:2], rk, sol)
    return None

def check_q18_restore_top_or_better(bits):
    """
    Check q18 (95/128 care set, 7 vars, budget=2, currently 7.0 T!):
    Can we find a 6.5-T (restore_top-style) or 6.0-T (budget=2) circuit for q18?!
    Remember how restore_top worked (6.5 T at budget=2):
      1) a = m0 (1 T)
      2) b = m0 ^ m1(a) (1 T)
      3) a ^= m2(b)   [m2 depends ONLY on x and b, NOT a!!] (1 T)
      4) output = lin ^ quad_rank3(x, a, b) [3 T]
      5) HMR(a) [0 T], g=HMR(b) [0.5 T CANDC(m0)]!
    OR EVEN BETTER (6.0 T at budget=2!!):
      1) a = m0 (1 T)
      2) output ^= P1(x, a) (1 T)  [or P1, P2!]
      3) erase a (0 T)  --> NOW BOTH TEMPS ARE FREE AGAIN!
      4) b = m1(x), c = m2(x, b) (2 T)
      5) output ^= P2(x, b, c) + P3(x, b, c) (2 T)
      6) erase c, b (0 T)!!
    Wait: ALSO check if q18's degree on 95/128 care set is 4 or 5, and check if ANY single product m0
    makes q18 deg <= 3 or splits nicely!
    """
    print("\n=== Q18 CARE-SET ALGEBRAIC ANALYSIS (95/128) ===")
    X, y = dedup(bits, F.q18["inputs"], "q18")
    m, n = X.shape  # 95 x 7
    # Check deg 4!
    cols = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)]
    for d in (2, 3, 4):
        from itertools import combinations
        for comb in combinations(range(n), d):
            v = np.ones(m, dtype=np.int64)
            for j in comb: v &= X[:, j]
            cols.append(pack(v))
        sol = gf2_solve(cols, pack(y))
        print(f"  q18 (95/128) deg <= {d}? {sol is not None} (cols={len(cols)})")

    # Check if q18's EXISTING formula (m0..m5) can be evaluated by computing m2 on w22/w23/w24?
    # Wait: earlier we found w22 is in BOTH factors of m2! What about EVERY other variable of q18?
    g2 = F.q18["gates"][2]
    print("  q18 m2 left:", g2["left"], "right:", g2["right"], "inputs:", F.q18["inputs"])
    # Check if we can substitute m0 -> m0' in q18? No, let's check if ANY OTHER 6-gate formula (e.g. w22-like) works!
    # Also check: in q18, restore18 cost 7.0 T = 1(m0) + 1(m1) + 2(plain) + 1(toggle) + 1(ccx) + 1(toggle).
    # WAIT A SECOND!! CHECK IF q18 HAS A *5-GATE* OR *6-GATE WITH 2 TEMPS* FORMULA USING THE FACT THAT
    # m0, m1, m2 in q18 ONLY use q17, w20, w21, w22, w23, w24, w25!
    # Wait: how did w22 (7 vars, 6 gates, SAME carry arithmetic as q18!) get restore_top (6.5 T)?!
    # Let's inspect w22 vs q18!
    print("  w22 gates:")
    for i, g in enumerate(F.w22["gates"]):
        print(f"    m{i}: {g['left']} & {g['right']}")
    print("  w22 outputs:", F.w22["outputs"])
    print("  q18 gates:")
    for i, g in enumerate(F.q18["gates"]):
        print(f"    m{i}: {g['left']} & {g['right']}")
    print("  q18 outputs:", F.q18["outputs"])

def main():
    bits = load_care()
    test_measured_wire_shear(bits, "w23", F.w23["inputs"], "w23", "q18")
    test_measured_wire_shear(bits, "q19", F.q19["inputs"], "q19", "w22")
    check_q18_restore_top_or_better(bits)

if __name__ == "__main__":
    main()
