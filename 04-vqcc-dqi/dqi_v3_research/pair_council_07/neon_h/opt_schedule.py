# SPDX-License-Identifier: Apache-2.0
"""Exact DP split-tree optimizer and gate cost model for Block-Padé H architectures.
Uses proven P_len <= 2n - m - 1 bound, block-wise deg-m convolution/deconvolution,
and compares:
  (A) Series(n) -> CF + final Horner merge(n)
  (B) Direct H(n) -> (B, D) (eliminates Merge #1 & separate final merge)
  (C) Monic Q=876 (840b) vs Projective unit-off-diagonal (852b) vs Internal-Projective Monic (Q=876!)
"""
import math
from functools import lru_cache

T_MUL = 42
T_CSWAP = 12
T_CMASK = 12
T_INV_HMR = 75
T_INV_COH = 204
T_SCALE_COND_HMR = 78
T_SCALE_UNCOND_HMR = 42
T_SCALE_COH = 120

@lru_cache(None)
def f_low(n):
    """Exact middle-product count of triangular length-n convolution (0 ancillas, 0 HMR)."""
    if n <= 1:
        return 0
    m = n // 2
    return f_low(m) + f_low(n - m) + (n - 1)

def f_band_tri(L, deg):
    """Exact product count for in-place triangular conv/deconv of length L by polynomial of degree <= deg.
    Split L into ceil(L/deg) blocks of size deg:
      - Each block does f_low(deg) self-triangular
      - Adjacent block cross-product (size deg x deg into size deg) via Vandermonde transpose: (2*deg - 1)
    Also compare against full f_low(L) and schoolbook, take exact minimum!
    """
    if deg <= 0 or L <= 1:
        return 0
    deg = min(deg, L - 1)
    sb = deg * (L - deg) + deg * (deg - 1) // 2
    full = f_low(L)
    if deg >= L // 2:
        return min(sb, full)
    # Block-Toeplitz: B blocks of size deg (last block rem <= deg)
    q, rem = divmod(L, deg)
    # Each full block: f_low(deg); each boundary between block k and k+1: deg x deg -> deg middle product = 2*deg-1
    # Wait: a degree-deg poly acting on block k feeds ONLY into block k+1 (since shift <= deg)!
    # Check: entry r of block k+1 (0 <= r < deg) gets sum_{l=r+1}^{deg-1} block_k[l] * d[deg + r - l] -> upper triangle of deg x deg!
    # Wait: that's a middle product of size deg x deg with deg outputs = (2*deg - 1) products (or deg*(deg+1)//2 schoolbook)!
    blk_cross = min(deg * (deg + 1) // 2, 2 * deg - 1)
    blocked = q * f_low(deg) + max(0, q - 1) * blk_cross
    if rem > 0:
        blocked += f_low(rem) + min(rem * deg, deg + rem - 1)
    return min(sb, full, blocked)

def cost_horner_merge(n, projective=False, hmr=True, k_steps=None):
    """Exact gate breakdown for O(n^2) Horner merge of size n.
    If k_steps is given (partial merge of top k_steps onto an already-merged bottom n-k_steps),
    only j = k_steps-1 down to 0 are executed!
    """
    if n <= 1:
        return dict(total=0, conv=0, swap=0, shift=0, barrel=0, scale=0, inv=0, add=0, ctrl=0)
    ks = n if k_steps is None else min(n, k_steps)
    # Sum of (n - 1 - j) for j = 0 .. ks - 1:
    pairs = sum(n - 1 - j for j in range(ks))
    conv = pairs * T_MUL
    swap = pairs * T_CSWAP
    shift = pairs * T_CSWAP
    barrel_words = 0
    for j in range(ks):
        k = n - j
        if k >= 2:
            nb = (k - 1).bit_length()
            for b in range(nb):
                barrel_words += (k - (1 << b))
    barrel = barrel_words * T_CSWAP
    add = pairs * T_CMASK
    if projective:
        scale = 0
        inv_c = 0
    else:
        scale = pairs * (T_SCALE_COND_HMR if hmr else T_SCALE_COH)
        inv_c = min(ks, n - 1) * (T_INV_HMR if hmr else T_INV_COH)
    # Leading-zero scans on k = n - j words for j = 0 .. ks - 1
    scan_words = sum(n - j for j in range(ks))
    if hmr:
        ctrl = ks * 40 + scan_words * 14
    else:
        ctrl = ks * 80 + scan_words * 44
    total = conv + swap + shift + barrel + add + scale + inv_c + ctrl
    return dict(total=total, conv=conv, swap=swap, shift=shift, barrel=barrel,
                scale=scale, inv=inv_c, add=add, ctrl=ctrl)

@lru_cache(None)
def dc_self_conv(L, step):
    """Unconditional divide-and-conquer self-convolution c <- c * c^step on [1..L]."""
    if L < step:
        return 0
    sb = sum((i - 1) // step for i in range(step, L + 1))
    if L <= 2 * step:
        return sb
    M = L // 2
    cross = step * (math.ceil(M / step) + math.ceil((L - M) / step) - 1)
    high_tri = step * f_low(math.ceil((L - M) / step))
    return min(sb, dc_self_conv(M, step) + cross + high_tri)

def cost_series_inv_bounded(n, m, hmr=True):
    """Exact cost of ONE middle-pivot series inversion 1/c(z) with proven bounds:
      min_P = n - m  (always active when h_next > 0! Zero gating on [1 .. min_P]!)
      max_P = 2*n - m - 1  (NEVER exceeds 2n - m - 1 because d + h_next >= m + 1!)
    If m == 0 (single-step R5 style): min_P = n, max_P = 2*n - 1.
    """
    min_P = n - m if m > 0 else n
    max_P = (2 * n - m - 1) if m > 0 else (2 * n - 1)
    prod_low = 0
    prod_high = 0
    n_p = 0
    for p in (1, 2, 4):
        d = 1 << p
        if d > max_P:
            break
        n_p += 1
        prod_low += dc_self_conv(min_P, d)
        # Second region [min_P + 1 .. max_P]: HMR schoolbook (1 pass if hmr, 2 if coherent)
        sb_high = sum((i - 1) // d for i in range(max(d, min_P + 1), max_P + 1))
        prod_high += sb_high
    mult_factor = 1 if hmr else 2
    t_low = prod_low * T_MUL
    t_high = prod_high * T_MUL * mult_factor
    n_gated = max(0, max_P - min_P)
    t_trunc = n_p * n_gated * T_CMASK
    t_cmp = n_p * n_gated * (10 if hmr else 24)
    return dict(total=t_low + t_high + t_trunc + t_cmp,
                min_P=min_P, max_P=max_P, prod_low=prod_low, prod_high=prod_high)

def dp_optimal_H(N=35, mode="direct_internal_proj", hmr=True):
    """Exact DP over all splits m in 0..n-1 for n=1..N.
    Modes:
      - 'monic_series': Series(n)->CF (monic merges) + final monic merge(N)  [Q=876, 840b]
      - 'internal_proj_monic': Series(n)->CF (projective internal merges, +2m scales to convert CF_1<->proj!) + final monic merge(N) [Q=876, 840b]
      - 'direct_internal_proj': Direct H(n)->(B,D) using projective internal merges [Q=876, 840b]
      - 'full_proj': Series(n)->CF + final projective merge(N) -> (lam*N, lam*D) [852b]
      - 'direct_full_proj': Direct H(n)->(lam*N, lam*D) [852b]
    """
    is_direct = mode.startswith("direct")
    int_proj = ("proj" in mode)
    final_proj = mode in ("full_proj", "direct_full_proj")

    best = {}
    choice = {}
    breakdown = {}

    for n in range(1, N + 1):
        # Option m = 0: direct single-step loop on size n (using bounded inv + HMR + D&C)
        c_inv = T_INV_HMR if hmr else T_INV_COH
        c_sc = T_SCALE_COND_HMR if hmr else T_SCALE_COH
        if n == 1:
            base_ser = dict(inv_series=0, merges=0, lfsr=0, conv=0, scale=c_inv + c_sc, ctrl=22)
            base_ser['total'] = sum(base_ser.values())
            best[1] = base_ser['total']
            choice[1] = 0
            breakdown[1] = base_ser
            continue

        # Base option m = 0: sequential loop of n steps
        b0 = dict(inv_series=0, merges=0, lfsr=0, conv=0, scale=0, ctrl=0)
        for rem in range(n, 0, -1):
            si = cost_series_inv_bounded(rem, 0, hmr)['total']
            sc = (2 * rem - 1) * c_sc + c_inv
            nb = max(1, (2 * rem - 1).bit_length())
            rot = 2 * (2 * rem - 1) * nb * T_CSWAP + rem * (rem - 1) * T_CSWAP // 2
            mrk = 2 * rem * (14 if hmr else 44)
            b0['inv_series'] += si
            b0['scale'] += sc
            b0['ctrl'] += rot + mrk
        if is_direct:
            b0['merges'] += cost_horner_merge(n, projective=final_proj, hmr=hmr)['total']
            if final_proj and not int_proj:
                b0['scale'] += n * c_sc
        b0['total'] = sum(b0.values())
        best[n] = b0['total']
        choice[n] = 0
        breakdown[n] = b0

        # Try ALL splits m = 1 .. n - 1!
        for m in range(1, n):
            rem_right = n - m - 1
            left_b = breakdown[m]
            right_b = breakdown[rem_right] if rem_right > 0 else dict(inv_series=0, merges=0, lfsr=0, conv=0, scale=0, ctrl=0, total=0)

            # Internal merges at level n for prefix m:
            hm_m = cost_horner_merge(m, projective=int_proj, hmr=hmr)['total']
            # Extra cost to convert CF_1 <-> unit-off-diagonal Q_tilde (2*m scales, only if int_proj and not full_proj)
            proj_conv_cost = (2 * m * c_sc + m * c_inv) if (int_proj and not final_proj) else 0
            if is_direct:
                # Left H(m) ALREADY returned (B, D1)!
                # Need: unmerge (B,D1)->CF_1, merge CF_1->(C_hat,D1), unmerge (C_hat,D1)->CF_1  (= 3 merges of size m)
                # PLUS partial merge of top (m+1) steps onto right (N2, D2) of size n!
                partial_m = cost_horner_merge(n, projective=final_proj, hmr=hmr, k_steps=m + 1)['total']
                merges = 3 * hm_m + partial_m
            else:
                # Series(n): 4 merges of size m (forward/unforward + L2R/unL2R)
                merges = 4 * hm_m

            # LFSR tail for prefix m:
            # 2 * low(m) + 2 * (m*m products + m scales + inv) + middle product (2*m - 1)
            lfsr_prod = 2 * f_low(m) + 2 * m * m + max(0, 2 * m - 1)
            lfsr_sc = 2 * m * c_sc + 2 * c_inv
            lfsr = lfsr_prod * T_MUL + lfsr_sc + 4 * m * 16

            # Convolutions/deconvolutions with deg(D1) <= m:
            # 1) u_high: len 2*(n-m), deg m
            # 2) u_tail: len m, deg m
            # 3) 1/D1^* on inv_u: len max_P = 2*n - m - 1, deg m
            # 4) C_hat add: m products
            max_P = 2 * n - m - 1
            conv_prod = f_band_tri(2 * (n - m), m) + f_low(m) + f_band_tri(max_P, m) + m
            conv = conv_prod * T_MUL

            # Middle pivot step: 1 bounded series inversion + 1 pivot scale (max_P words!) + rotations
            si = cost_series_inv_bounded(n, m, hmr)['total']
            sc = max_P * c_sc + c_inv + proj_conv_cost
            nb = max(1, (2 * n - 1).bit_length())
            rot = 2 * (2 * n - 1) * nb * T_CSWAP + 2 * n * (14 if hmr else 44)

            cand = {
                'inv_series': left_b['inv_series'] + right_b['inv_series'] + si,
                'merges': left_b['merges'] + right_b['merges'] + merges,
                'lfsr': left_b['lfsr'] + right_b['lfsr'] + lfsr,
                'conv': left_b['conv'] + right_b['conv'] + conv,
                'scale': left_b['scale'] + right_b['scale'] + sc,
                'ctrl': left_b['ctrl'] + right_b['ctrl'] + rot,
            }
            cand['total'] = sum(cand.values())
            if cand['total'] < best[n]:
                best[n] = cand['total']
                choice[n] = m
                breakdown[n] = cand

    final_merge = 0 if is_direct else cost_horner_merge(N, projective=final_proj, hmr=hmr)['total']
    # Extract split tree
    def tree_str(n):
        if n <= 0:
            return "0"
        m = choice[n]
        if m == 0:
            return f"seq({n})"
        return f"[{n}: {tree_str(m)} | 1 | {tree_str(n - m - 1)}]"
    return best[N] + final_merge, final_merge, breakdown[N], tree_str(N), choice

if __name__ == "__main__":
    print("=== OPTIMAL DP BLOCK-PADE TREES FOR N=35 (vs R5 3,215,440 T/dir) ===")
    for hmr in (True, False):
        print(f"\n--- HMR={hmr} ---")
        for mode in ("monic_series", "internal_proj_monic", "direct_internal_proj", "full_proj", "direct_full_proj"):
            tot, fm, br, tstr, _ = dp_optimal_H(35, mode=mode, hmr=hmr)
            ratio = 3215440 / tot
            print(f"{mode:22s} | {tot:7,d} T/dir ({ratio:5.2f}x) | final_m={fm:7,d} | ser={br} | tree={tstr}")
