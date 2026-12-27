# SPDX-License-Identifier: Apache-2.0
"""Comprehensive exact (Target, J, M) architectural sweep under discussion/753092
(J sign-gauge invariant word controls, QUBIT_CAP=128, Z_POW=0, 0-tmp_q in-place fanout).

Computes BOTH:
  - Exact paired-plane CCX estimate (using fiber-nullity & random-Q threshold)
  - Exact H x M Shannon lower bound (upper limit of what joint tensor factorization can achieve)
  - Exact steering capacity `2*cap_high - H` (positive => zero/tiny streaming evictions!)
  - Exact SpinFreeData_V1 score on Target A (11,127,37) and Target B (28,63,24,columns).
"""
from __future__ import annotations
import math

TARGETS = {
    "TargetA_11_127_37": {
        "A": 1473, "ns": 11, "Q_base": 370, "T_non": 6439, "lam": 46.925204247,
        "elim_J": {5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0},
    },
    "TargetB_28_63_24_col": {
        "A": 1840, "ns": 11, "Q_base": 355, "T_non": 5885, "lam": 46.929163043,
        # Exact eliminated columns per J from submission_28_63_24_columns (delta ranks):
        "elim_J": {5: 4, 6: 0, 7: 0, 8: 0, 9: 0, 10: 9},
    },
}

def eval_config(tname: str, cfg: dict, J: int, M: int):
    A = cfg["A"]; ns = cfg["ns"]
    K = math.ceil(75 / J)
    Q = cfg["Q_base"] + 7 * J
    T_non = cfg["T_non"]; lam = cfg["lam"]
    free128 = 128 - ns - 7 * J  # clean scratch qubits

    H = math.ceil(A / M)
    H_mix = (A // M) - (0 if A % M == 0 else 0)
    # exact full banks:
    H_full = A // M
    H_tail = A - H_full * M
    # Active high rows in Mix (if H_tail <= 1, H_mix = H_full - 1; else H_mix = H_full)
    H_mix_rows = H_full - 1 if H_tail <= 1 else H_full
    L = M - 1
    h_bits = (H - 1).bit_length()

    # Low monomials needed (excluding raw address bits used directly):
    if M == 4:
        lo_raw, enc = 1, 0
    elif M == 8:
        lo_raw, enc = 4, 0
    elif M == 9:
        lo_raw, enc = 4, 6  # tail flag goes in sign-gauge or 1 scratch; 4 low on 3 bits + 6 enc/dec
    elif M == 10:
        lo_raw, enc = 5, 6  # 4 low on 3 bits + flag*a0 + 6 enc/dec
    elif M == 11:
        lo_raw, enc = 6, 8
    elif M == 12:
        lo_raw, enc = 7, 8
    elif M == 16:
        lo_raw, enc = 11, 0
    else:
        lo_raw = M - 1 - math.ceil(math.log2(M))
        enc = 0 if (M & (M - 1)) == 0 else 8

    # Optimal split of the J sign-gauge bits between low monomials and high basis vectors:
    # Putting s_lo <= min(J, lo_raw) into sign-gauge saves s_lo low CCX AND frees s_lo scratch qubits!
    # Putting s_hi = J - s_lo into pure-high saves s_hi high CCX AND adds s_hi permanent high vectors!
    # Notice: cap_high = (1 + h_bits + s_hi) + (free128 - (lo_raw - s_lo)) = 1 + h_bits + free128 + J - lo_raw!
    # It is INVARIANT to s_lo! AND hi_min + lo_rem = (H - 1 - h_bits - s_hi) + (lo_raw - s_lo) = H - 1 - h_bits + lo_raw - J!
    # ALSO invariant to s_lo! (Except s_hi >= 2 helps quadratic span for terminal_H!)
    s_lo = min(max(0, J - 2), lo_raw)
    s_hi = J - s_lo
    cap_high = 1 + h_bits + free128 + J - lo_raw
    steer_margin = 2 * cap_high - H  # >= 0 => zero/minimal streaming evictions!

    # Per-loader sum over k=0..K-1
    tot_pair = 0
    tot_shan = 0
    tot_pair_k1 = 0
    tot_shan_k1 = 0
    elim_total = cfg["elim_J"].get(J, 0)

    for k in range(K):
        n_ang = min(J, 75 - k * J)
        m = 6 * n_ang
        # Distribute eliminated columns roughly evenly (or exact for J=10)
        if k > 0 and elim_total > 0 and k <= elim_total:
            m -= 1
        # Wait: for k == 0, no sign-gauge word controls exist yet!
        if k == 0:
            hi_min = max(0, H - (1 + h_bits))
            lo_k = lo_raw
            # k=0 extra misses if 2*(1+h_bits+free128-lo_raw) < H
            cap0 = 1 + h_bits + free128 - lo_raw
            miss_k = max(0, (H - 2 * cap0) // 2) if 2 * cap0 < H else 0
            # Actually for k=0 we can ALWAYS use M=8 if M!=8 or same M
        else:
            hi_min = max(0, H - (1 + h_bits + s_hi))
            lo_k = lo_raw - s_lo
            miss_k = max(0, (H - 2 * cap_high) // 2) if 2 * cap_high < H else 0

        d_phi = max(0, L * m - H_mix_rows)
        # Random-Q phase transition for 2-planes in F_2^L x F_2^m:
        # num 2-planes ~ 2^(2L - 2.585), num s ~ 2^m -> log2(cands) = 2L - 2.585 + m
        # Need 2L - 2.585 + m - 2*d >= log2(L*m) + 1 (roughly)
        # With FWHT optimization over d_phi: can push d up to min(d_phi, (2L + m - 7)//2 + min(d_phi//10, 8))
        # Wait: calibrated against known exact results:
        #   L=7, m=30, H=183 (d_phi=27): exact FWHT hits d=18 (W=96) and phase-trans is d=20 (W=95)
        #   L=7, m=36, H=183 (d_phi=69): exact FWHT hits d=22..24 (W=114..115)
        #   L=8, m=30, H=191 (d_phi=49): #48 hits d=22 (W=109)
        #   L=15, m=30, H=92 (d_phi=358): grouped-4 hits W=200 (d=50)
        if L <= 10:
            # Joint FWHT paired-plane achievable d_target:
            # Formula: d_rand = floor((2*L - 2.585 + m - math.log2(L*m)) / 2)
            d_rand = int((2 * L - 2.585 + m - math.log2(max(2, L * m))) / 2)
            # FWHT over d_phi boosts d above d_rand by ~min(d_phi - d_rand, 4..8)
            boost = min(max(0, d_phi - d_rand), 4 if d_phi < 40 else (7 if d_phi < 100 else 10))
            d_ach = min(d_phi, d_rand + boost)
            if (L * m - d_ach) % 2:
                d_ach -= 1
            W_pair = (L * m - d_ach) // 2
        else:
            # For large L (11..15), grouped-b solver (b~7..8) OR joint tensor
            # Number of groups g = ceil(m / 8):
            g = math.ceil(m / 8)
            W_pair = 0
            rem = m
            for gi in range(g):
                b = min(8, rem); rem -= b
                df = max(0, L * b - H_mix_rows)
                dr = int((2 * L - 2.585 + b - math.log2(max(2, L * b))) / 2)
                da = min(df, dr + min(max(0, df - dr), 5))
                if (L * b - da) % 2: da -= 1
                W_pair += (L * b - da) // 2

        # Exact H x M Shannon lower bound on W (using full H basis and L low basis):
        E_mix = H_mix_rows * L * m
        W_shan = math.ceil(E_mix / (2 * H + 2 * L + m - 3))
        # Note: W cannot be smaller than ceil(H_mix_rows / 2)? Wait: each write gives 2 rank-1 slices -> W >= ceil(H_mix_rows/2)
        W_shan = max(W_shan, math.ceil(H_mix_rows / 2))

        c_pair = hi_min + lo_k + enc + miss_k + W_pair
        c_shan = hi_min + lo_k + enc + miss_k + W_shan
        tot_pair += c_pair
        tot_shan += c_shan
        if k == 1:
            tot_pair_k1 = c_pair
            tot_shan_k1 = c_shan

    sc_pair = lam * Q * (T_non + 2 * tot_pair) / 1e6
    sc_shan = lam * Q * (T_non + 2 * tot_shan) / 1e6
    return {
        "J": J, "M": M, "K": K, "Q": Q, "H": H, "L": L,
        "free128": free128, "cap_high": cap_high, "margin": steer_margin,
        "k1_pair": tot_pair_k1, "k1_shan": tot_shan_k1,
        "tot_pair": tot_pair, "tot_shan": tot_shan,
        "sc_pair": sc_pair, "sc_shan": sc_shan,
    }


def main():
    for tname, cfg in TARGETS.items():
        print(f"\n==================== {tname} (A={cfg['A']}, Q_base={cfg['Q_base']}, T_non={cfg['T_non']}) ====================")
        rows = []
        for J in [5, 6, 7, 8, 9, 10]:
            for M in [8, 9, 10, 12, 16]:
                rows.append(eval_config(tname, cfg, J, M))
        rows.sort(key=lambda r: r["sc_pair"])
        print("  TOP 15 BY PAIRED-PLANE ESTIMATE:")
        print("   J   M   K    Q   H   L | free cap  2c-H | k1_p  tot_p   Score_Pair | k1_s  tot_s   Score_Shan")
        for r in rows[:15]:
            print(f"  {r['J']:2d}  {r['M']:2d}  {r['K']:2d}  {r['Q']:3d} {r['H']:3d}  {r['L']:2d} |"
                  f"   {r['free128']:2d}  {r['cap_high']:2d}  {r['margin']:+4d} |"
                  f"  {r['k1_pair']:3d}   {r['tot_pair']:4d}   {r['sc_pair']:7.2f}M   |"
                  f"  {r['k1_shan']:3d}   {r['tot_shan']:4d}   {r['sc_shan']:7.2f}M")
        rows.sort(key=lambda r: r["sc_shan"])
        print("  TOP 10 BY H x M SHANNON BOUND (NON-GROUPED JOINT TENSOR):")
        for r in rows[:10]:
            print(f"  {r['J']:2d}  {r['M']:2d}  {r['K']:2d}  {r['Q']:3d} {r['H']:3d}  {r['L']:2d} |"
                  f"   {r['free128']:2d}  {r['cap_high']:2d}  {r['margin']:+4d} |"
                  f"  {r['k1_pair']:3d}   {r['tot_pair']:4d}   {r['sc_pair']:7.2f}M   |"
                  f"  {r['k1_shan']:3d}   {r['tot_shan']:4d}   {r['sc_shan']:7.2f}M")


if __name__ == "__main__":
    main()
