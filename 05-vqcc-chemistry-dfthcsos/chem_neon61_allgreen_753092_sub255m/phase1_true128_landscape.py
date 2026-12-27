# SPDX-License-Identifier: Apache-2.0
"""TRUE 128-Qubit Streaming-Aware Landscape Audit (fixing the H vs cap thrashing trap!).

Key Mathematical Law (Theorem 8):
  When 2*W > H and cap < H, streaming misses scale as:
    hi_actual ~ (H - n_base) + max(0, 2*W - H) * (1 - cap / H)  [or even worse if unordered!]
  Wait: for random pairs in F_2^H, when you hold `cap` dims out of `H`:
    - First `cap` independent vectors: fit in initial cache -> `cap - n_base` CCX!
    - Remaining `H - cap` independent vectors: `H - cap` CCX (each replaces 1 retired dim)!
    - Once all `H` dims are spanned, EVERY additional pair (r = H/2 .. W) needs 2 vectors in F_2^H.
      Unless a vector lies in the current `cap`-dim subspace (prob 2^{-(H-cap)} ~ 0 when H-cap >= 10!),
      EACH vector triggers 1 eviction + 1 new steer CCX!
    - Wait: with `order_greedy_suf` (packing dependencies into suffix so each vector is used before eviction),
      the number of misses beyond `H - n_base` is STILL AT LEAST `max(0, 2*W - H)` (minus a small ordering bonus
      where pairs share vectors inside the same `cap`-dim window)!
    - Let's compute BOTH:
      (1) Exact True-128q Streaming CCX estimate: hi ~ (H - n_base) + thrash(H, cap, W)
      (2) Exact True-128q Shannon Lower Bound (where every CCX has AT MOST 2*(128 - m_out) + m_out bits!)
          -> Wait: at J, m_out = 6*J (since J sign-gauge bits are INVARIANT controls!), so live non-target qubits
          d_live = 128 - 6*J!
          Each CCX can inject at most `2 * d_live + 6*J - 3 = 256 - 6*J - 3` bits (OR with word controls on all
          active bits: `2 * 128 + 6*J`, wait: we proved non-invariant word bits can't be used without 2x Feistel!).
      (3) Check ALL J in {4, 5, 6, 7, 8, 9, 10} and ALL M in {4, 6, 7, 8, 9, 10, 12, 16}!
"""
from __future__ import annotations
import math

TARGETS = {
    "TargetA_11_127_37": {
        "A": 1473, "ns": 11, "Q_base": 370, "T_non": 6439, "lam": 46.925204247,
    },
    "TargetB_28_63_24_col": {
        "A": 1840, "ns": 11, "Q_base": 355, "T_non": 5885, "lam": 46.929163043,
    },
}


def main():
    for tname, cfg in TARGETS.items():
        A = cfg["A"]; ns = cfg["ns"]; Q_base = cfg["Q_base"]; T_non = cfg["T_non"]; lam = cfg["lam"]
        print(f"\n==================== {tname} (A={A}, Q_base={Q_base}, T_non={T_non}) ====================")
        print("  1. TRUE 128-QUBIT UNRESTRICTED STREAMING SHANNON BOUND BY J (J sign-gauge bits = invariant controls):")
        print("     J   K    Q  free128  d_live=128-6J | bits/CCX | E_pass(M) | LB_CCX/pass | LB_Score")
        for J in [4, 5, 6, 7, 8, 9, 10]:
            K = math.ceil(75 / J)
            Q = Q_base + 7 * J
            free128 = 128 - ns - 7 * J
            d_live = 128 - 6 * J  # 11 addr + J sign-gauge + free128 = 128 - 6*J
            # Wait: in a non-evicting or streaming circuit where each CCX uses d_live controls and fans out to 6J bits:
            # Max bits per CCX = 2 * d_live + 6*J - 3 = 253 - 6*J (wait: + 1 for const -> 255 - 6*J)!
            # Actually for k=0 (no sign-gauge), d_live = 128 - 7*J; for k=K-1, m_last = 6*(75-(K-1)*J)
            tot_lb = 0
            for k in range(K):
                n_ang = min(J, 75 - k * J)
                m = 6 * n_ang
                dl = (128 - 7 * J) if k == 0 else (128 - m - (J - n_ang) * 7)
                bits_per_ccx = 2 * (dl + 1) + m - 3
                # Subtract linear bits from free qubits: m * (ns + 1 + (J if k>0 else 0))
                E_k = m * (A - (ns + 1 + (n_ang if k > 0 else 0)))
                tot_lb += math.ceil(E_k / bits_per_ccx)
            sc_lb = lam * Q * (T_non + 2 * tot_lb) / 1e6
            print(f"    {J:2d}  {K:2d}  {Q:3d}     {free128:2d}        {d_live:3d}      |   {2*(d_live+1)+6*J-3:3d}    |"
                  f"   {450*A/1e6:5.2f}M  |    {tot_lb:4d}     | {sc_lb:6.2f}M")

        print("\n  2. ZERO-THRASHING (2*W <= H + small) & STATIC (cap >= H) PAIRED-PLANE CANDIDATES:")
        print("     J   M   K    Q   H   L | cap  H-cap 2c-H | W_k1  2W-H | hi_est  enc  tot_k1 | pass_est | Score_Est")
        cands = []
        for J in [4, 5, 6, 7]:
            K = math.ceil(75 / J)
            Q = Q_base + 7 * J
            free128 = 128 - ns - 7 * J
            for M in [4, 5, 6, 7, 8, 9, 10, 12, 16]:
                H = math.ceil(A / M)
                L = M - 1
                h_bits = (H - 1).bit_length()
                if M == 4: lo_raw, enc = 1, 0
                elif M == 5: lo_raw, enc = 2, 4
                elif M == 6: lo_raw, enc = 3, 4
                elif M == 7: lo_raw, enc = 4, 4
                elif M == 8: lo_raw, enc = 4, 0
                elif M == 9: lo_raw, enc = 5, 6
                elif M == 10: lo_raw, enc = 6, 6
                elif M == 12: lo_raw, enc = 7, 2 if A == 1473 else 8
                elif M == 16: lo_raw, enc = 11, 0
                s_lo = min(J, lo_raw)
                s_hi = J - s_lo
                cap = 1 + h_bits + free128 + J - lo_raw
                # Realistic W for k=1 (m = 6*J):
                m = 6 * J
                H_mix = (A // M) - 1
                d_phi = max(0, L * m - H_mix)
                # Calibrated d_ach:
                if L <= 9:
                    d_ach = min(d_phi, L - 2 + m // 2)
                    if (L * m - d_ach) % 2: d_ach -= 1
                    W_k1 = (L * m - d_ach) // 2
                else:
                    # SRRE grouped
                    b_g = max(8, math.ceil((H_mix + 20) / L))
                    g = max(1, m // b_g)
                    d_ach = g * min(L - 2 + b_g // 2, 16)
                    if (L * m - d_ach) % 2: d_ach -= 1
                    W_k1 = (L * m - d_ach) // 2

                # REALISTIC THRASHING MODEL (calibrated to #59 J=5 M=8: 2W=192, H=184, cap=86 -> ovh=9;
                # #59 J=6 M=8: 2W=232, H=184, cap=79 -> ovh=52; C6b J=9 M=12: 2W=542, H=128, cap=64 -> ovh=227!):
                hi_min = max(0, H - (1 + h_bits + s_hi))
                if cap >= H:
                    thrash = 0  # STATIC FULL BASIS! ZERO THRASHING!
                else:
                    # Wait: when 2*W <= H, thrash ~ 0 (every dim used once!).
                    # When 2*W > H, extra vectors = 2*W - H. Each pair of extra vectors misses roughly (H - cap)/H * 2?
                    # Calibrate:
                    #   J=5 M=8: 2W-H=8, cap=86/184 -> ovh = 9 (actually 8 + 1!)
                    #   J=6 M=8: 2W-H=48, cap=79/184 -> ovh = 52 (~ 1.0 * (2W - H)!)
                    #   C6b:     2W-H=414, cap=64/128 -> ovh = 227 (~ 0.55 * (2W - H)!)
                    # Actually: when you have `cap` live vectors and need `2W` random vectors,
                    # once you fill `cap` vectors, the remaining `2W - cap` vectors each miss with prob ~ (H - cap)/(H - base)
                    # Wait: if `2W <= H`: you only need `2W` distinct vectors (so at most `2W - base` CCX!! EVEN LESS THAN `H - base` IF `2W < H`!!).
                    # WAIT A SECOND!! CHECK THAT!!
                    # If 2*W < H (e.g. J=4 M=8: m=24, 7*24=168 -> W=80 -> 2W=160 < H=184!!):
                    # YOU STILL NEED PURE-HIGH RESIDUALS (spanning H dims), so hi >= H - n_base!
                    extra = max(0, 2 * W_k1 - H)
                    # Empirical thrash factor ~ 0.65 * extra when cap/H ~ 0.5, or ~ (1 - cap/H) * extra * 1.15
                    thrash = int(round(extra * (1.0 - cap / H) * 1.25)) + (3 if 2 * cap < H else 0)
                if 2 * cap < H - 22:
                    continue  # steering impossible
                hi_est = hi_min + thrash
                lo_rem = lo_raw - s_lo
                tot_k1 = hi_est + lo_rem + enc + W_k1
                # Full K-loader estimate
                n_last = 75 - (K - 1) * J
                c_0 = tot_k1 + J + (4 if cap < H else 0)
                W_last = int(round(W_k1 * (n_last / J)))
                thr_last = 0 if cap >= H else int(round(max(0, 2 * W_last - H) * (1.0 - cap / H) * 1.25))
                c_last = hi_min + thr_last + lo_rem + enc + W_last
                pass_est = c_0 + (K - 2) * tot_k1 + c_last
                sc = lam * Q * (T_non + 2 * pass_est) / 1e6
                cands.append((sc, J, M, K, Q, H, L, cap, H - cap, 2 * cap - H, W_k1, 2 * W_k1 - H, hi_est, enc, tot_k1, pass_est))
        cands.sort()
        for r in cands[:18]:
            sc, J, M, K, Q, H, L, cap, hmc, margin, W_k1, twmh, hi_est, enc, tot_k1, pass_est = r
            print(f"    {J:2d}  {M:2d}  {K:2d}  {Q:3d} {H:3d}  {L:2d} | {cap:3d}  {hmc:+4d} {margin:+4d} |"
                  f"  {W_k1:3d}  {twmh:+4d} |   {hi_est:3d}   {enc:2d}    {tot_k1:3d}  |   {pass_est:4d}   | {sc:6.2f}M")


if __name__ == "__main__":
    main()
