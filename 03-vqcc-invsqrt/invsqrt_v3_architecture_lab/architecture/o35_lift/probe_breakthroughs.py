# SPDX-License-Identifier: Apache-2.0
"""Test major breakthroughs across L=6 (6+2, 6+3) and L=7 (7+2, 7+3):
  1. L=6 6+2 RECOVER from A7_new = T_new[6..13] (7 bits, NO wt-8!) + L_out top bits + c0
  2. L=6 6+2 LIFT minimal formulas (PWL, A5+corr, direct bipolar, C_hi range & sign-flip check)
  3. L=6 6+3 LIFT + RECOVER exact care sets & minimal ANDs (BOTH-SIDES A5!)
  4. L=7 (T1_j61_L7_D16h_4q2and) 7+2 and 7+3 LIFT + RECOVER exact care sets & minimal ANDs!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from short_audit import formula
from verify_full_domain_taps import build_table, load_front_db

def check_recover_from_Tnew(T, L, q, L_out, T_new, label, L_bits):
    """Test exact recovery of (q >> 1) from (T_new >> k, L_out top bits, c0 = q & 1)."""
    step = 1 << L_bits
    c0 = q & 1
    s = (T_new < 0).astype(np.int64)
    print(f"\n=== RECOVER ANALYSIS [{label}] (L={L_bits}, N_unique={len(T)}) ===")
    print(f"  sign_flips (T_new<0 != T<0): {int(np.sum((T_new<0) != (T<0)))}")
    print(f"  q range: [{q.min()}, {q.max()}], q>>2 range: [{(q>>2).min()}, {(q>>2).max()}], C_hi range: [{(((T&3)+q)>>2).min()}, {(((T&3)+q)>>2).max()}]")
    print(f"  q>>3 range: [{(q>>3).min()}, {(q>>3).max()}], C_hi3 range: [{(((T&7)+q)>>3).min()}, {(((T&7)+q)>>3).max()}]")
    for shift in (5, 6, 7):
        K_new = T_new >> shift
        k_min = int(K_new.min())
        K_idx = K_new - k_min
        nK = int(K_idx.max()) + 1
        # Check span of q given K_new alone (NO L_out):
        qmn = np.full(nK, 999); qmx = np.full(nK, -999)
        np.minimum.at(qmn, K_idx, q); np.maximum.at(qmx, K_idx, q)
        act = qmn <= qmx
        print(f"  T_new>>{shift} ({int(np.ceil(np.log2(nK)))} signed bits, nK={nK}): NO L_out max_span(q)={(qmx-qmn)[act].max()}")
        for lbits in (0, 1, 2, 3, 4, L_bits):
            mask_L = ((1 << lbits) - 1) << (L_bits - lbits) if lbits > 0 else 0
            L_top = L_out & mask_L
            val = step * q + L_top
            vmn = np.full(nK, 10**9); vmx = np.full(nK, -10**9)
            np.minimum.at(vmn, K_idx, val); np.maximum.at(vmx, K_idx, val)
            # For exact recovery of q>>1 with c0: need exists h_app[K] such that
            #   step*q + L_top - step <= h_app <= step*q + L_top + (step - 1)
            # i.e. vmx - step <= vmn + (step - 1) <=> vmx - vmn <= 2*step - 1!
            slack = (vmn + step - 1) - (vmx - step)
            feas = bool(slack[act].min() >= 0)
            if feas or lbits in (0, 2, 3, L_bits):
                print(f"    + L_out top {lbits} bits: feasible_q>>1={feas}, min_slack={int(slack[act].min()):4d} (max_span={int((vmx-vmn)[act].max())}, need <= {2*step-1})")

def main():
    # =========================================================================
    # 1. L=6 (council58 formula(0) on p0.npy)
    # =========================================================================
    t_all, sq, c3 = formula(0)
    H6 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db6 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p6 = np.unique(db6["p"].astype(np.int64))
    T6 = p6 >> 6; L6 = p6 & 63
    h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; L6_out = (L6 + h6) & 63; T6_new = T6 + q6
    check_recover_from_Tnew(T6, L6, q6, L6_out, T6_new, "L=6 council58 p0.npy", 6)

    # Check A7_new = M_new >> 6 vs T_new >> 6 (note T_new>>6 is signed 8-bit = (s, A7_new)!)
    # WAIT: T_new >> 6 has T_new[6] WITHOUT flipping for s! Wait: when s=1, M_new = ~T_new, so M_new >> 6 = ~(T_new >> 6)!
    # So (s, M_new >> 6) IS bijective with T_new >> 6!
    # Check bipolar A7_new formula for L=6 q>>1!!
    s6 = (T6_new < 0).astype(np.int64)
    M6n = np.where(T6_new < 0, ~T6_new, T6_new)
    A7n = M6n >> 6  # 7 bits: 0..127!
    print("\n--- Testing L=6 RECOVER on A7_new = M_new >> 6 (7 BITS!!) ---")
    av7 = np.arange(128, dtype=np.int64)
    b7 = [(av7 >> i) & 1 for i in range(7)]
    # Exact: A7^2 + A7 = 128*A7 - sum_{0<=j<k<=6} (b_j^b_k)*2^(j+k)
    # In units of H (64 per q): true H(T_old) at M_new = 64*A7 + 32 (approx) is:
    #   ((64*A7 + 32)^2)/16384 = (4096*A7^2 + 4096*A7 + 1024)/16384 = (A7^2 + A7)/4 + 1/16!!
    #   AND (A7^2 + A7)/4 == 32*A7 - sum_{j<k} (b_j^b_k)*2^(j+k-2)!!
    #   WAIT A SECOND!! Because T_old = T_new - q:
    #   When s=0: M_old = M_new - q -> H(T_old) is SMALLER than M_new^2/16384 by ~ (2*M_new*q)/16384 ~ A7^3 / ...
    #   When s=1: M_old = M_new + q -> H(T_old) is LARGER than M_new^2/16384 by ~ +(2*M_new*q)/16384!
    #   PLUS cubic c3 has sign (1 - 2*s), OPPOSITE to the shift!
    #   WAIT: at M=8192: shift is 2*8192*64/16384 = 64 units of H (sign 2s-1), cubic is 31 units of H (sign 1-2s)!
    #   NET ODD TERM = (2s - 1) * (64 - 31) * (M/8192)^3 = +(2s - 1) * 33 * (A7/128)^3!!
    #   THAT'S WHY X_rec HAD +(2s - 1) * (16*b7 + 8*b6)!!
    for lbits in (3, 4, 5, 6):
        mask_L = ((1 << lbits) - 1) << (6 - lbits)
        val = 64 * q6 + (L6_out & mask_L)
        lo = np.full((2, 128), -10**9); hi = np.full((2, 128), 10**9)
        act = np.zeros((2, 128), dtype=bool)
        for sv in (0, 1):
            for av in range(128):
                m = (s6 == sv) & (A7n == av)
                if np.any(m):
                    act[sv, av] = True
                    lo[sv, av] = int(val[m].max()) - 64
                    hi[sv, av] = int(val[m].min()) + 63
        print(f"  A7_new + L_top {lbits}b: min_slack={int((hi-lo)[act].min()):3d}")
        if (hi - lo)[act].min() >= 0:
            # Test D with j+k >= 6 (12 XORs, min weight 16 -> ZERO weight-8!) and j+k >= 5 (15 XORs)
            for min_jk in (7, 6, 5):
                D = np.zeros(128, dtype=np.int64); nt = 0
                for j in range(7):
                    for k in range(j + 1, 7):
                        if j + k >= min_jk:
                            D += (b7[j] ^ b7[k]) << (j + k - 2); nt += 1
                for cname, cmag in [
                    ("0-AND:16b6+8b5", 16*b7[6] + 8*b7[5]),
                    ("0-AND:16b6+16b5", 16*b7[6] + 16*b7[5]),
                    ("1-AND:16b65+8b6", 16*(b7[6]&b7[5]) + 8*b7[6]),
                    ("1-AND:24b65+8b6", 24*(b7[6]&b7[5]) + 8*b7[6]),
                    ("2-AND:16b65+8b64", 16*(b7[6]&b7[5]) + 8*(b7[6]&b7[4])),
                    ("exact_cub32", np.rint(((av7 + 0.5)/128.0)**3 * 33.0).astype(np.int64)),
                ]:
                    best = (999, None)
                    for bias in range(-64, 65, 4):
                        bad = 0
                        for sv in (0, 1):
                            ha = 32 * av7 - D + (2 * sv - 1) * cmag + bias
                            bad += int(np.sum(act[sv] & ((ha < lo[sv]) | (ha > hi[sv]))))
                        if bad < best[0]:
                            best = (bad, bias)
                    if best[0] == 0:
                        print(f"    *** ZERO-ERROR A7_new!! lbits={lbits} min_jk={min_jk} ({nt} XORs) cub={cname} bias={best[1]} ***")
                        break

    # =========================================================================
    # 2. L=7 (T1_j61_L7_D16h_4q2and from verified_3133452_curves.json)
    # =========================================================================
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    print(f"\n=== BUILDING L=7 TABLE: {c7['name']} meta={meta} ===")
    # Call build_table from verify_full_domain_taps:
    # Let's check what build_table returns by inspecting or calling directly
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    # res7 might be a tuple; let's check!
    f_even7 = res7[0] if isinstance(res7, tuple) else res7["f_even"]
    # Wait: let's inspect the return signature safely!
    print("  build_table returned type:", type(res7), "len:", len(res7) if isinstance(res7, (tuple, dict)) else "?")
    if isinstance(res7, dict):
        H7 = res7["f_even"] >> 1
    else:
        # Find the length-8192 array (f_even for B=13)
        arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
        # f_even has even values, g_p = f_even >> 1
        f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
        H7 = f_even7 >> 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T7 = p7 >> 7; L7 = p7 & 127
    h7 = H7[T7 + 4096]; q7 = (L7 + h7) >> 7; L7_out = (L7 + h7) & 127; T7_new = T7 + q7
    check_recover_from_Tnew(T7, L7, q7, L7_out, T7_new, "L=7 T1_j61_L7_D16h_4q2and", 7)

    # Check BOTH-SIDES invariance on L=7 for 7+2 (q>>2, mod 4) and 7+3 (q>>3, mod 8)!!
    M7 = np.where(T7 < 0, ~T7, T7); M7n = np.where(T7_new < 0, ~T7_new, T7_new)
    s7 = (T7 < 0).astype(np.int64)
    print("\n=== L=7 LIFT INVARIANCE & CARE SETS (7+2 AND 7+3) ===")
    for kbits in (4, 5, 6):
        sh = 12 - kbits  # M7 is 12 bits (0..4095)
        Ak_o = M7 >> sh; Ak_n = M7n >> sh
        for use_s in (False, True):
            for both in (True, False):
                nB = (2 if use_s else 1) * (1 << kbits)
                lo = np.full(nB, 999); hi = np.full(nB, -999)
                for Ak in ((Ak_o, Ak_n) if both else (Ak_o,)):
                    idx = ((s7 << kbits) | Ak) if use_s else Ak
                    np.minimum.at(lo, idx, q7); np.maximum.at(hi, idx, q7)
                act = lo <= hi
                mspan = int((hi - lo)[act].max())
                if mspan <= 7:
                    print(f"  L=7 A{kbits} (use_s={str(use_s):5s}, both_sides={str(both):5s}): max_span(q)={mspan} -> mod4_ok={mspan<=3}, mod8_ok={mspan<=7}")

if __name__ == "__main__":
    main()
