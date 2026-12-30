# SPDX-License-Identifier: Apache-2.0
"""TEST THE 1-CARRY ZERO-RECOVER THEOREM:
  FIVE outputs ONLY L_out + c0 (1 carry bit = C mod 2!):
    - L=6: 6+1 = 7 output bits! (low_sq_astra_7.kmx was ALREADY 85.50 T!)
    - L=7: 7+1 = 8 output bits!
  Then c0 becomes U[0] = T_old[0] via ONE CNOT c.cx(T_new[0], c0) (0.00 T!).
  NO carry[1]! NO RECOVER STAGE (0.00 T!)! 5 CLEAN WIRES FREE IN LIFT!
  Verify:
    1. Exact forward identity: hi1 = (g(T_old) + (1 - c0)) >> 1, where g(T) = H(T) >> L!
    2. Exact reverse uniqueness: is hi1 = C >> 1 100% determined by (T_new, c0) ALONE (ZERO L_out bits!)?
    3. How many top folded bits of T_old / T_new + c0 determine hi1?
    4. Exact algebraic bipolar formula & AND count for BOTH forward g(T_old) AND reverse g_rev(T_new)!
"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(ARCH / "neon58_short"), str(CURVE)]

from short_audit import formula
from verify_full_domain_taps import build_table


def test_one_carry(name, P_u, L_bits, H_arr, T_bits):
    print(f"\n==================== 1-CARRY THEOREM: {name} (L={L_bits}, T={T_bits}) ====================")
    T_off = 1 << (T_bits - 1)
    L_mask = (1 << L_bits) - 1
    T = P_u >> L_bits
    L = P_u & L_mask
    h = H_arr[T + T_off]
    S = L + h
    C = S >> L_bits
    c0 = C & 1
    hi1 = C >> 1
    T_new = T + C

    # 1. Verify exact forward identity: hi1 == ((h >> L_bits) + (1 - c0)) >> 1
    g_fwd = h >> L_bits
    hi1_fwd = (g_fwd + (1 - c0)) >> 1
    assert np.array_equal(hi1, hi1_fwd), "Forward identity failed!"
    print(f"  [PASS] FORWARD IDENTITY EXACT: hi1 = ((H(T_old) >> {L_bits}) + ~c0) >> 1  (hi1 in [{hi1.min()}, {hi1.max()}])!")

    # 2. Check conflicts of hi1(T_new, c0, L_out_top) for l_top = 0, 1, 2
    L_out = S & L_mask
    for l_top in (0, 1, 2):
        key_rev = ((T_new + T_off) << 1) | c0
        if l_top > 0:
            key_rev = (key_rev << l_top) | (L_out >> (L_bits - l_top))
        u_rev = np.unique((key_rev << 7) | (hi1 + 4))
        n_conf_exact = len(u_rev) - len(np.unique(u_rev >> 7))
        print(f"  [REV EXACT l_top={l_top}] Conflicts of hi1(T_new, c0, L_out_top): {n_conf_exact} (unique keys={len(np.unique(key_rev))})")

    # Check if there exists g_rev(T_new, L_out_top) with hi1 == (g_rev + (1 - c0)) >> 1
    s_old = (T < 0).astype(np.int64); m_old = np.where(T < 0, ~T, T)
    s_new = (T_new < 0).astype(np.int64); m_new = np.where(T_new < 0, ~T_new, T_new)
    for inc_s in (False, True):
        for k in range(4, T_bits):
            f = m_old >> (T_bits - 1 - k)
            key = (f << 1) | s_old if inc_s else f
            u = np.unique((key << 8) | (g_fwd + 4))
            nc = len(u) - len(np.unique(u >> 8))
            if nc == 0:
                print(f"    FWD g_fwd(T_old) (s={inc_s}): EXACT at k={k} folded bits ({k+int(inc_s)} vars, {len(u)} cares)!")
                break
            elif k in (6, 7):
                print(f"    FWD g_fwd(T_old) (s={inc_s}): k={k} has {nc} conflicts")

    # 3. Also check directly: how many folded bits of (T_old, c0) and (T_new, c0, L_top) determine hi1 directly!
    for inc_s in (False, True):
        for k in range(4, T_bits):
            f = m_old >> (T_bits - 1 - k)
            key = (f << 1) | c0
            if inc_s: key = (key << 1) | s_old
            u = np.unique((key << 7) | (hi1 + 4))
            nc = len(u) - len(np.unique(u >> 7))
            if nc == 0:
                print(f"    FWD hi1(T_old, c0) (s={inc_s}): EXACT at k={k} folded bits + c0 ({k+1+int(inc_s)} vars, {len(u)} cares)!")
                break
    for l_top in (0, 1, 2):
        for inc_s in (False, True):
            for k in range(4, T_bits):
                f = m_new >> (T_bits - 1 - k)
                key = (f << 1) | c0
                if l_top > 0: key = (key << l_top) | (L_out >> (L_bits - l_top))
                if inc_s: key = (key << 1) | s_new
                u = np.unique((key << 7) | (hi1 + 4))
                nc = len(u) - len(np.unique(u >> 7))
                if nc == 0:
                    print(f"    REV hi1(T_new, c0, l_top={l_top}) (s={inc_s}): EXACT at k={k} ({k+1+l_top+int(inc_s)} vars, {len(u)} cares)!")
                    break


def main():
    db0 = np.load(C58 / "p0.npy", mmap_mode="r")
    p0_u = np.unique(db0["p"].astype(np.int64))
    _, sq0, c30 = formula(0)
    H0 = ((sq0 + np.minimum(c30, 60) + 1) >> 1)
    test_one_carry("council58 L=6 (p0.npy)", p0_u, 6, H0, 14)

    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    p_j61 = np.load(CURVE / "p_j6_1.npy", mmap_mode="r")
    p1_u = np.unique(p_j61["p"].astype(np.int64))
    for name in ("T1_j61_L6_D16h_4q2and", "T1_j61_L7_D16h_4q2and"):
        rec = [r for r in curves if r["name"] == name][0]
        m = rec["meta"]
        res = build_table(m["L"], m["D"], m["keep_half"], m["max_i"], m["cubic"], m["ub"], m["step4"])
        test_one_carry(name, p1_u, m["L"], res[1] >> 1, m["B"])


if __name__ == "__main__":
    main()
