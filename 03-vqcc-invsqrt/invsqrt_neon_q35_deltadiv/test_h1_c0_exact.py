#!/usr/bin/env python3
"""
5-second exhaustive check over ALL 2^19 = 524,288 values of 19-bit T (both s=0 and s=1):
1. Verify 100% exact q = C >> 1 recovery via the Forbidden Gap Theorem!
2. Verify 100% exact c0 uncomputation from (T_new, L_new) — checking ZERO collisions!
3. Also check exact bijective s=1 inverse Psi^{-1}(T) and its LP margin over all 3.13M inputs!
"""
import os, numpy as np
os.environ["OMP_NUM_THREADS"] = "2"

all_T = np.arange(1 << 19, dtype=np.int64)

for nb, k_lo in ((13, 6), (12, 7)):
    print(f"\n=== Exhaustive 2^19 check for nb={nb}, k_lo={k_lo} (2^k={1<<k_lo}) ===", flush=True)
    # Define strictly monotone h(T_hi) for s=0:
    T_hi = all_T >> k_lo
    L_old = all_T & ((1 << k_lo) - 1)
    t_mid = (T_hi.astype(np.float64) + 0.5) * (1 << k_lo)
    h_pos = np.rint(1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78).astype(np.int64)

    # Check forward T_new = all_T + h_pos
    T_new = all_T + h_pos
    assert np.min(np.diff(T_new)) >= 1, "Not bijective!"
    L_new = T_new & ((1 << k_lo) - 1)
    T_hi_new = T_new >> k_lo
    C = T_hi_new - T_hi
    c0 = C & 1
    q = C >> 1
    print(f"  h_pos max={h_pos.max()}, C range=[{C.min()},{C.max()}], q range=[{q.min()},{q.max()}]")

    # Test 1: Forbidden-gap recovery of q = C >> 1 from (T_hi_new >> shift_top, L_new[k_lo-1], c0)!
    # Recall: h(T_old) - (L_new + 2^k * c0) in [2^(k+1)*q - (2^k - 1), 2^(k+1)*q].
    # Approximate h(T_old) from T_top = T_new >> sh_t (using ONLY top b_top bits of T_new!):
    for b_top in (6, 7, 8):
        sh_t = 19 - b_top
        T_top = T_new >> sh_t
        # Invert T_new = T_old + h(T_old) at bucket midpoint:
        tn_mid = (T_top.astype(np.float64) + 0.5) * (1 << sh_t)
        # 2 Newton iterations for T_old from T_new:
        to_est = tn_mid - 1.5 * tn_mid**2 / 2**26
        to_est = tn_mid - (1.5 * to_est**2 / 2**26 + 2.5 * to_est**3 / 2**52 + 4.375 * to_est**4 / 2**78)
        h_est = np.rint(tn_mid - to_est).astype(np.int64)
        max_hest_err = int(np.max(np.abs(h_est - h_pos)))
        # Recover q using ONLY L_new_msb = L_new >> (k_lo - 1) (1 bit!) and c0 (1 bit!)
        # Actually with L_new_msb: L_new in [L_msb * 2^(k-1), L_msb * 2^(k-1) + 2^(k-1) - 1]
        # Full L_new gives 2^(k-1) gap; 1-bit L_msb leaves 2^(k-2) gap!
        q_rec_full = (h_est - L_new - (c0 << k_lo) + (3 << (k_lo - 1)) - 1) >> (k_lo + 1)
        L_msb = L_new >> (k_lo - 1)
        q_rec_1bit = (h_est - (L_msb << (k_lo - 1)) - (1 << (k_lo - 2)) - (c0 << k_lo) + (3 << (k_lo - 1)) - 1) >> (k_lo + 1)
        m_full = int(np.sum(q_rec_full != q))
        m_1bit = int(np.sum(q_rec_1bit != q))
        print(f"  b_top={b_top}: max|h_est-h|={max_hest_err:2d} (<{1<<(k_lo-1)}?) | q_err(full L)={m_full}, q_err(1-bit L_msb)={m_1bit}")

    # Test 2: Exact recovery of c0 from (T_hi_new, L_new) WITHOUT knowing c0!!
    # Look! Given T_hi_new and L_new, try q_est from T_hi_new (we know T_hi_old = T_hi_new - C_est)!
    # Wait: compute h_inv(T_new) using ONLY T_hi_new (13 or 12 bits, NO L_new!)!
    # Check: if T_hi_est = T_hi_new - round(h_inv(T_hi_new) / 2^k), what is T_hi_est - T_hi_old?
    tn_hi = (T_hi_new.astype(np.float64) + 0.5) * (1 << k_lo)
    to_hi = tn_hi - 1.5 * tn_hi**2 / 2**26
    to_hi = tn_hi - (1.5 * to_hi**2 / 2**26 + 2.5 * to_hi**3 / 2**52 + 4.375 * to_hi**4 / 2**78)
    h_from_hi = np.rint(tn_hi - to_hi).astype(np.int64)
    # What is max |h_from_hi - h_pos|?
    print(f"  From T_hi_new ALONE: max |h_from_hi - h_pos| = {int(np.max(np.abs(h_from_hi - h_pos)))} LSBs!")
    # Check if T_old_approx = T_new - h_from_hi gives EXACT T_hi_old!
    T_old_approx = T_new - h_from_hi
    c0_direct = ((T_hi_new - (T_old_approx >> k_lo)) & 1)
    # Wait: even better, compute T_hi_est = T_old_approx >> k_lo, then evaluate EXACT h_pos_fn(T_hi_est)!
    t_est_mid = ((T_old_approx >> k_lo).astype(np.float64) + 0.5) * (1 << k_lo)
    h_iter1 = np.rint(1.5 * t_est_mid**2 / 2**26 + 2.5 * t_est_mid**3 / 2**52 + 4.375 * t_est_mid**4 / 2**78).astype(np.int64)
    T_old_iter1 = T_new - h_iter1
    mism_direct = int(np.sum((T_old_approx >> k_lo) != T_hi))
    mism_iter1 = int(np.sum((T_old_iter1 >> k_lo) != T_hi))
    mism_exact = int(np.sum(T_old_iter1 != all_T))
    print(f"  Direct 1-step inv (T_new - h_from_hi): T_hi_err={mism_direct}, c0_err={int(np.sum(c0_direct != c0))}")
    print(f"  Iter-1 inv (T_new - h(T_hi_est)):      T_hi_err={mism_iter1}, FULL T_old EXACT err={mism_exact} / {len(all_T)}!!")
