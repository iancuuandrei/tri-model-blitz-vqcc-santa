# SPDX-License-Identifier: Apache-2.0
"""Test piecewise-linear approximations, ANF degrees, and exact 6+2 vs 6+3 LIFT/RECOVER costs."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def anf_table(vals):
    """Exact Mobius transform (ANF) of a length-2^n binary vector."""
    a = vals.copy().astype(np.uint8)
    n = int(round(np.log2(len(a))))
    for i in range(n):
        step = 1 << i
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
    return a.ravel()

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    A6 = M >> 7
    A6n = M_new >> 7

    # Precompute valid [glo, ghi] on (s, A6)
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()

    # 1. TEST 4-SEGMENT PIECEWISE LINEAR: 4*Q^2 + (2*Q+1)*R/4 - s/2 + off!!
    print("=== 1. TESTING 4-SEGMENT PIECEWISE LINEAR g(s, A6) ===")
    av = np.arange(64, dtype=np.int64)
    Q = av >> 4   # 2 bits (0..3)
    R = av & 15   # 4 bits (0..15)
    for use_a0 in (True, False):
        R_use = R if use_a0 else (R & ~1)
        for cs in (-4, -3, -2, -1, 0):
            for c0 in range(-6, 7):
                bad = 0
                for sv in (0, 1):
                    # Exact: 16*Q^2 + (2*Q+1)*R_use + cs*sv + c0, shifted >> 2!
                    g = (16 * Q * Q + (2 * Q + 1) * R_use + cs * sv + c0) >> 2
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad == 0:
                    print(f"  0-ERROR 4-SEG PWL (use_a0={use_a0}): (16*Q^2 + (2*Q+1)*R + {cs}*s + {c0}) >> 2 !")
                    break
            else:
                continue
            break

    # Test 4-segment PWL with custom slope/intercept per Q in {0,1,2,3} and s in {0,1}:
    # Check max error of ANY linear approx a_Q * R + b_Q on each Q in 0..3!
    print("  Checking optimal linear approx per Q in {0,1,2,3} (with R = A6 & 15):")
    for qv in range(4):
        sl = slice(qv * 16, (qv + 1) * 16)
        # Try g = (slope * R + intercept - cs*s) >> 2
        best = (999, None)
        for slope in range(0, 12):
            for inter in range(-16, 160):
                for cs in (-4, -2, 0):
                    bad = 0
                    for sv in (0, 1):
                        g = (slope * np.arange(16) + inter + cs * sv) >> 2
                        bad += int(np.sum((g < glo[sv, sl]) | (g > ghi[sv, sl])))
                    if bad < best[0]:
                        best = (bad, (slope, inter, cs))
        print(f"    Q={qv}: best bad={best[0]} with slope={best[1][0]}, inter={best[1][1]}, cs={best[1][2]}")

    # 2. TEST 8-SEGMENT PIECEWISE LINEAR: U = A6 >> 3 (3 bits), V = A6 & 7 (3 bits)!
    print("\n=== 2. TESTING 8-SEGMENT PIECEWISE LINEAR g(s, A6) ===")
    U = av >> 3
    V = av & 7
    for drop_v0 in (False, True):
        V_use = (V & ~1) if drop_v0 else V
        found = []
        for cs in (-8, -6, -4, -2, 0):
            for c0 in range(-8, 9):
                bad = 0
                for sv in (0, 1):
                    # Exact: A6^2/64 = U^2 + U*V/4 + V^2/64 ≈ (8*U^2 + (2*U+1)*V + cs*s + c0) >> 3
                    g = (8 * U * U + (2 * U + 1) * V_use + cs * sv + c0) >> 3
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad == 0:
                    found.append((cs, c0))
        print(f"  8-SEG PWL (drop_v0={drop_v0}): 0-error hits = {len(found)}, ex={found[:6]}")
        # Also test dropping the +1 in (2*U+1) -> just (4*U^2 + U*V + cs*s + c0) >> 2!
        found2 = []
        for cs in (-4, -3, -2, -1, 0):
            for c0 in range(-4, 5):
                bad = 0
                for sv in (0, 1):
                    g = (4 * U * U + U * V_use + cs * sv + c0) >> 2
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad == 0:
                    found2.append((cs, c0))
        print(f"  8-SEG SIMPLE (4*U^2 + U*V, drop_v0={drop_v0}): 0-error hits = {len(found2)}, ex={found2[:6]}")

    # 3. CHECK ANF DEGREES OF g(s, A6) = (A6^2 - 32*s) >> 6 (7-bit input -> 6-bit output)!
    print("\n=== 3. ANF ANALYSIS OF g(s, A6) = (A6^2 - 32*s) >> 6 ===")
    idx128 = np.arange(128, dtype=np.int64)
    sv128 = (idx128 >> 6) & 1
    av128 = idx128 & 63
    g128 = np.maximum(0, (av128 * av128 - 32 * sv128) >> 6)
    pop = np.array([i.bit_count() for i in range(128)])
    for b in range(6):
        anf = anf_table((g128 >> b) & 1)
        deg = int(pop[anf == 1].max()) if np.any(anf) else 0
        cnt_by_deg = {d: int(np.sum((anf == 1) & (pop == d))) for d in range(deg + 1)}
        print(f"  g[{b}]: degree={deg}, terms by deg={cnt_by_deg}")

    # 4. CHECK 6+3 INTERFACE (q_mod8 on 3 carry wires, T_new[0..2] on 3 carry wires)!
    print("\n=== 4. CHECKING 6+3 INTERFACE (q_mod8 / (U>>1) mod 512) ===")
    A5 = M >> 8  # ONLY 5 BITS!
    A5n = M_new >> 8
    lo5 = np.full(32, 999, dtype=np.int64)
    hi5 = np.full(32, -999, dtype=np.int64)
    for A5_cur in (A5, A5n):
        for i in range(32):
            m = (A5_cur == i)
            if np.any(m):
                lo5[i] = min(lo5[i], int(q[m].min()))
                hi5[i] = max(hi5[i], int(q[m].max()))
    print(f"  A5 (BOTH T_old and T_new, NO s!!): max_span(q | A5) = {(hi5 - lo5).max()} (<=7 means mod-8 exact!)")
    # Check simple formula for g5(A5) with 0 <= q - g5 <= 7 on BOTH T_old AND T_new!!
    a5v = np.arange(32, dtype=np.int64)
    for c1 in range(-4, 5):
        for c0 in range(-16, 17):
            g5 = np.maximum(0, (a5v * a5v + c1 * a5v + c0) >> 4)
            bad = int(np.sum((lo5 < g5) | (hi5 > g5 + 7)))
            if bad == 0:
                print(f"    EXACT BOTH-SIDES 5-BIT FORMULA: g5 = (A5^2 + {c1}*A5 + {c0}) >> 4 has 0 bad buckets!")
                break
        else:
            continue
        break
    # Check EVEN SIMPLER: can g5(A5) be a MULTIPLE OF 2 (so q_hi3 = (g5 + (7 - q_mod8)) >> 3 drops bit 0 of q_mod8!)?
    # Even better: check if g5(A5) can be a MULTIPLE OF 4 (so q_hi3 ONLY depends on q[2]!!)!
    ok_m2 = all(any(x % 2 == 0 for x in range(hi5[i] - 7, lo5[i] + 1)) for i in range(32))
    ok_m4 = all(any(x % 4 == 0 for x in range(hi5[i] - 7, lo5[i] + 1)) for i in range(32))
    print(f"  A5 BOTH-SIDES: g5 can be multiple of 2? {ok_m2} | multiple of 4? {ok_m4}")
    # Check T_old only (A5, s):
    lo5o = np.full((2, 32), 999, dtype=np.int64)
    hi5o = np.full((2, 32), -999, dtype=np.int64)
    for sv in (0, 1):
        for i in range(32):
            m = (s == sv) & (A5 == i)
            lo5o[sv, i] = q[m].min(); hi5o[sv, i] = q[m].max()
    ok_m4_o = all(any(x % 4 == 0 for x in range(hi5o[sv, i] - 7, lo5o[sv, i] + 1)) for sv in (0, 1) for i in range(32))
    print(f"  (s, A5) T_old only: max_span = {(hi5o - lo5o).max()}, g5 can be multiple of 4? {ok_m4_o}")

    # 5. CHECK HOW MANY INPUTS HAVE q_hi != q_hi_from_4bit_A4!
    # Wait: check A5 (5 bits) for 6+3 interface: q_hi3 = q >> 3 is ONLY 3 BITS (0..7, plus 1-point 8)!
    q_hi3 = q >> 3
    q_mod8 = q & 7
    key256 = (A5 << 3) | q_mod8
    tbl256 = np.full(256, -1, dtype=np.int64)
    for kv in np.unique(key256):
        vs = np.unique(q_hi3[key256 == kv])
        assert len(vs) == 1
        tbl256[kv] = vs[0]
    print(f"  6+3 interface: q>>3 on (A5, q_mod8) care set = {np.sum(tbl256>=0)}/256 (0 ambiguities, NO s, BOTH sides!)")

if __name__ == "__main__":
    main()
