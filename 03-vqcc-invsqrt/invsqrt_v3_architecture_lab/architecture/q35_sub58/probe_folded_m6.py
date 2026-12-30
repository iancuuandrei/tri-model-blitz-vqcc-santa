# SPDX-License-Identifier: Apache-2.0
"""Probe folded.py-style (carry[0..1] = C mod 4, high = C >> 2, single-bit RECOVER of carry[1])
on BOTH:
  (A) m=6, L=6 (council58/p0.npy exact formula(0))
  (B) m=6, L=7 (o35_curve T1_j61_L7_D16h_4q2and, hi <= 8, ctot <= 32, B = 13!)
Compare exact column counts for FIVE, exact input-bit dependence & complexity of high(carry, fold(T)),
and exact input-bit dependence & complexity of carry[1](T_new, L_out, U[0])!
"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(ARCH / "neon58_short")]

from short_audit import formula


def analyze_split(name, P_unique, L_bits, H_table, T_bits):
    print(f"\n==================== {name} (L={L_bits}, T={T_bits}) ====================")
    T_off = 1 << (T_bits - 1)
    L_mask = (1 << L_bits) - 1
    T = P_unique >> L_bits
    L = P_unique & L_mask
    h = H_table[T + T_off]
    S = L + h
    L_out = S & L_mask
    C = S >> L_bits
    T_new = T + C
    U0 = T & 1
    c0 = C & 1
    c1 = (C >> 1) & 1
    hi = C >> 2

    print(f"  Unique P = {len(P_unique):,d}")
    print(f"  H range  = [{h.min()}, {h.max()}], C range = [{C.min()}, {C.max()}], hi=C>>2 range = [{hi.min()}, {hi.max()}]")
    print(f"  Unique hi values: {np.unique(hi).tolist()} (count={len(np.unique(hi))})")
    print(f"  Sign changes (T<0 != T_new<0): {int(np.sum((T < 0) != (T_new < 0)))}")

    # 1. Check minimal folded top bits of T_old (and T_new!) that determine hi = C >> 2 given carry[0..1]!
    # fold(T, k): sign bit s = (T < 0), plus top k bits of |T| (i.e. (T ^ -s) >> (T_bits - 1 - k))
    s_old = (T < 0).astype(np.int64)
    m_old = np.where(T < 0, ~T, T)
    s_new = (T_new < 0).astype(np.int64)
    m_new = np.where(T_new < 0, ~T_new, T_new)
    carry2 = C & 3

    print("  --- Forward LIFT: hi = C >> 2 from (carry[0..1], fold(T_old, k)) ---")
    for include_s in (False, True):
        for k in range(3, 10):
            f_old = m_old >> (T_bits - 1 - k)
            key = (f_old << 2) | carry2
            if include_s:
                key = (key << 1) | s_old
            # Check conflicts
            u_pairs = np.unique((key << 6) | hi)
            keys_u = u_pairs >> 6
            n_conf = len(keys_u) - len(np.unique(keys_u))
            if n_conf == 0:
                print(f"    EXACT (include_s={include_s}): k={k} folded bits + carry[0..1] (total {k+2+int(include_s)} vars, {len(np.unique(keys_u))} cares)!")
                # Also check if the SAME k bits of T_new give the SAME hi (like folded.py's "same high word on both sides"!)
                f_new = m_new >> (T_bits - 1 - k)
                same_f = int(np.sum(f_old != f_new))
                key_n = (f_new << 2) | carry2
                if include_s:
                    key_n = (key_n << 1) | s_new
                u_n = np.unique((key_n << 6) | hi)
                n_conf_n = len(u_n) - len(np.unique(u_n >> 6))
                print(f"      (Same k bits on T_new: f_old!=f_new on {same_f} Ps; conflicts on T_new = {n_conf_n})")
                break
            else:
                if k in (4, 5, 6, 7):
                    print(f"    include_s={include_s}, k={k}: {n_conf} conflicts")

    # 2. Check minimal folded top bits of T_new + top bits of L_out + U0 + T_new[0] that determine carry[1] (1 BIT!!)!
    print("  --- Reverse RECOVER: SINGLE BIT carry[1] from (fold(T_new, k), s_new?, L_out_top, U0, T_new[0]) ---")
    c0_from_U = U0 ^ (T_new & 1)
    assert np.array_equal(c0_from_U, c0)
    for include_s in (False, True):
        for l_top in (0, 1, 2, 3):
            found = False
            for k in range(3, 11):
                f_new = m_new >> (T_bits - 1 - k)
                key = (f_new << 1) | c0_from_U
                if l_top > 0:
                    key = (key << l_top) | (L_out >> (L_bits - l_top))
                if include_s:
                    key = (key << 1) | s_new
                u_pairs = np.unique((key << 1) | c1)
                keys_u = u_pairs >> 1
                n_conf = len(keys_u) - len(np.unique(keys_u))
                if n_conf == 0:
                    nvars = k + 1 + l_top + int(include_s)
                    print(f"    EXACT carry[1] (s={include_s}, l_top={l_top}): k={k} -> total {nvars} vars ({len(np.unique(keys_u))} cares)!")
                    found = True
                    break
            if found and l_top >= 2:
                pass

    # 3. Also check 3-bit carry (carry[0..2] = C mod 8, hi3 = C >> 3) for comparison!
    hi3 = C >> 3
    carry3 = C & 7
    print(f"  --- 3-bit carry option: hi3 = C >> 3 range = [{hi3.min()}, {hi3.max()}] ({len(np.unique(hi3))} values) ---")
    for include_s in (False, True):
        for k in range(2, 9):
            f_old = m_old >> (T_bits - 1 - k)
            key = (f_old << 3) | carry3
            if include_s:
                key = (key << 1) | s_old
            u_pairs = np.unique((key << 5) | hi3)
            keys_u = u_pairs >> 5
            if len(keys_u) == len(np.unique(keys_u)):
                f_new = m_new >> (T_bits - 1 - k)
                same_f = int(np.sum(f_old != f_new))
                print(f"    EXACT hi3 (s={include_s}): k={k} folded bits + carry[0..2] ({k+3+int(include_s)} vars, {len(keys_u)} cares; f_old!=f_new on {same_f})")
                break


def main():
    # (A) council58/p0.npy, L=6, T=14
    db0 = np.load(C58 / "p0.npy", mmap_mode="r")
    p0_u = np.unique(db0["p"].astype(np.int64))
    t0, sq0, c30 = formula(0)
    H0 = ((sq0 + np.minimum(c30, 60) + 1) >> 1)
    analyze_split("council58 L=6 (p0.npy)", p0_u, 6, H0, 14)

    # (B) o35_curve T1_j61_L6_D16h_4q2and and T1_j61_L7_D16h_4q2and!
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    p_j61 = np.load(CURVE / "p_j6_1.npy", mmap_mode="r")
    p1_u = np.unique(p_j61["p"].astype(np.int64))
    sys.path.insert(0, str(CURVE))
    from verify_full_domain_taps import build_table
    for name in ("T1_j61_L6_D16h_4q2and", "T1_j61_L7_D16h_4q2and"):
        rec = [r for r in curves if r["name"] == name][0]
        m = rec["meta"]
        res = build_table(m["L"], m["D"], m["keep_half"], m["max_i"], m["cubic"], m["ub"], m["step4"])
        f_par, f_even = res[0], res[1]
        H_arr = f_even >> 1
        analyze_split(name, p1_u, m["L"], H_arr, m["B"])


if __name__ == "__main__":
    main()
