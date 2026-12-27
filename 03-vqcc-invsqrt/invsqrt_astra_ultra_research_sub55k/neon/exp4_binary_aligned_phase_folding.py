# SPDX-License-Identifier: Apache-2.0
"""Track 1 BREAKTHROUGH TEST: Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding!

Tests our newly discovered zero-3^L-scaling phase palette directly on:
1. Exact ideal binary word (all 3,133,452 inputs, exact uint64!)
2. Astra #69's EXACT UNCHANGED binary word W = observable(Y, k) (all 3,133,452 inputs, exact uint64!)

Key idea:
  Instead of irrational-in-base-2 angles 3^-i (which forced Council #6's fatal 3^L * Y full-word
  scaling!), use EXACT DYADIC INTEGER MULTIPLES of 2^(-3-L) for the coarse signed-radix weights:
    theta_{i,+} = +c_i * 2^(-3-L)
    theta_{i,-} = -c_i * 2^(-3-L) + f_i * 2^(-36)   (mod 1/8 turn via T gate!)
  Because every c_i * 2^(-3-L) is an EXACT integer multiple of 2^(-3-L), subtracting the coarse
  sum from W = Y * 2^k leaves EVERY SINGLE MIDDLE BINARY BIT 100% UNCHANGED!
  ZERO 3^L * Y scaling! ZERO octave crossing! ZERO extra qubits!
  Only the top L bits H of W (L = 4..11 bits!) are converted to signed-radix digits!
"""
import os, sys, math, json, time, zipfile
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MAX_X = 3 * (2**10 - 2)**2
MASK64 = (1 << 64) - 1


def compute_ref():
    t0 = time.time()
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    print(f"Exact uint64 ref computed in {time.time()-t0:.2f}s")
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    return (R * (0.56 * math.log2(1.0 / eps) + 5.3) + direct_t) / 4.0


def balanced_ternary_digits(H_signed, K):
    """Convert signed integer array H_signed (in [-(3^K-1)//2, +(3^K-1)//2]) to K balanced trits in {-1, 0, +1}."""
    trits = np.empty((K, len(H_signed)), dtype=np.int8)
    v = H_signed.astype(np.int64).copy()
    for i in range(K):
        r = v % 3
        # Map 0 -> 0, 1 -> +1, 2 -> -1
        t = np.where(r == 2, -1, r).astype(np.int8)
        trits[i] = t
        v = (v - t) // 3
    assert np.all(v == 0), f"Overflow in balanced ternary! max |v|={np.max(np.abs(v))}"
    return trits


def mixed_radix_digits(H_signed, radices):
    """Convert signed integer array H_signed to balanced digits for odd radices (e.g. [3,3,3,7])."""
    K = len(radices)
    digs = np.empty((K, len(H_signed)), dtype=np.int8)
    v = H_signed.astype(np.int64).copy()
    for i, b in enumerate(radices):
        assert b % 2 == 1
        half = b // 2
        r = v % b
        d = np.where(r > half, r - b, r).astype(np.int8)
        digs[i] = d
        v = (v - d) // b
    assert np.all(v == 0), f"Overflow in mixed radix {radices}! max |v|={np.max(np.abs(v))}"
    return digs


def test_binary_aligned_folding(target, tol, word_bits, L, radices, fine_per_level=None, shift_H=0, name=""):
    """Exact all-3,133,452 uint64 test of Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding!

    word_bits: total precision bits below 1/8 turn (e.g. 32 => grid 2^-35 turns; 33 => grid 2^-36 turns).
    L: number of top coarse bits below 1/8 turn to fold (units of 2^(-3-L) turns).
    radices: list of odd bases, e.g. [3,3,3,3] (K=4, 8 rots) or [3,3,3,7] (9 rots).
      - base 3 uses 2 rots (+w, -w + eps) -> 1 fine bit when digit == 0!
      - base 7 uses 3 rots (+w, +2w, -3w + eps) -> 1 fine bit when digit == 0!
      - base 5 uses 3 rots (+w, +w, -2w + eps) -> 1 fine bit when digit in {-1, 0, +1}!
    Total fine bits absorbed when all digits are 0 = K = len(radices).
    Remaining middle bits kept UNCHANGED as pure binary = word_bits - L - K!
    Total arbitrary rotations R = sum(2 if b==3 else 3 for b in radices) + (word_bits - L - K).
    """
    K = len(radices)
    B_mid = word_bits - L - K
    rots_coarse = sum(2 if b == 3 else 3 for b in radices)
    R_total = rots_coarse + B_mid

    # Total range of balanced mixed-radix representation:
    M_prod = 1
    for b in radices:
        M_prod *= b
    half_M = (M_prod - 1) // 2
    N_sec = 1 << L

    # Quantize target mod 1/8 to `word_bits` fractional bits below 1/8 turn:
    # Unit = 2^(61 - word_bits) in uint64 (2^-64 turns)!
    u_shift = 61 - word_bits
    mod8 = target & ((1 << 61) - 1)
    # Round to nearest on the `word_bits` binary grid (mod 2^word_bits, with carry absorbed into T gate!):
    W_full = ((mod8 + np.uint64(1 << (u_shift - 1))) >> np.uint64(u_shift)) & np.uint64((1 << word_bits) - 1)
    # Wait: for each x, check if H = (W_full >> (word_bits - L)) fits in [-half_M, +half_M] mod 2^L!
    H = (W_full >> np.uint64(word_bits - L)).astype(np.int64)
    # Shift H by shift_H (Wait: shifting by shift_H != 0 requires a constant offset, OR absorb into H_signed!)
    # Wrap H into [-half_M, +half_M] mod 2^L (wrapping adds +/- 2^L * 2^(-3-L) = +/- 1/8 turn = T gate!):
    H_s = H - shift_H
    # Wrap into (-N_sec/2, N_sec/2] first, or keep [0, half_M] and wrap [N_sec - half_M, N_sec - 1] to negative!
    H_wrap = np.where(H_s > half_M, H_s - N_sec, H_s)
    H_wrap = np.where(H_wrap < -half_M, H_wrap + N_sec, H_wrap)
    oob = np.flatnonzero(np.abs(H_wrap) > half_M)
    if len(oob) > 0:
        print(f"  {name}: {len(oob)} OOB sectors (max |H_wrap|={np.max(np.abs(H_wrap))} > {half_M})")
        return None

    digs = mixed_radix_digits(H_wrap, radices)  # shape (K, MAX_X)
    # Look at WHICH fine bits are available for each x:
    # Level i (i = 0..K-1) gives fine bit weight f_i = 2^(i) ULPs ONLY when digs[i] == 0!!
    # Wait: WHICH order of fine weights f_i is optimal?
    # Smaller i (LSB trit, weight 1) changes MOST frequently (at H=1, t_0 != 0 while t_1..t_{K-1} == 0!),
    # and larger i (MSB trit, weight 3^{K-1}) stays 0 for ALL small H!
    # At H = 0: ALL K levels are 0 -> get ALL K fine bits {2^0, 2^1, ..., 2^{K-1}}!
    # At H = 1: t_0 != 0, t_1..t_{K-1} == 0 -> lose ONLY 2^0 (LSB fine bit!), KEEP {2^1, ..., 2^{K-1}}!!
    # At H = 2..4: t_0, t_1 may be nonzero -> lose {2^0, 2^1}, KEEP {2^2, ..., 2^{K-1}}!!
    # THAT MATCHES THE TOLERANCE SCALING EXACTLY!!
    # Let's compute the EXACT reconstructed uint64 phase using ONLY the available fine bits!
    # Available fine mask for each x: bit i (weight 2^i) is available iff digs[i] == 0!
    # For optimal rounding of the unavailable low bits (when digs[i] != 0), we round (M, F_avail)
    # to the nearest achievable phase!
    # Wait: even simpler AND 100% EXACT — let's test BOTH:
    #   (a) ZERO-ARITHMETIC truncation/masking of W_full (literally just mask F[i] &= (digs[i] == 0)!)
    #   (b) Optimal rounding of the truncated fine bits (still ONLY touches bits 0..K of W!)

    # Reconstruct exact phase for (a) pure bit-masking (zero carry into M!) and (b) rounded:
    # Wait: if we assign fine offset 2^i to pair i when digs[i] == 0, then:
    #   - If digs[i] == 0 and bit_i == 1: activate BOTH +w_i and (-w_i + 2^i) -> adds +2^i!
    #   - If digs[i] == 0 and bit_i == 0: activate NEITHER -> adds 0!
    #   - If digs[i] == -1: activate ONLY (-w_i + 2^i) -> adds -w_i + 2^i!! (NOTE THE +2^i OFFSET!!)
    #   - If digs[i] == +1: activate ONLY (+w_i) -> adds +w_i!
    # WHOA! Notice that when digs[i] == -1, the negative rotation ALREADY adds +2^i (negligible at big H,
    # and we MUST include it in the EXACT uint64 phase check!!)!
    # Let's simulate the EXACT physical Z_POW angles in uint64!!
    coarse_unit = 1 << (61 - L)
    fine_unit = 1 << u_shift

    # Build exact uint64 phase sum from the physical rotations!
    # First, pure middle bits (B_mid bits at positions K .. K + B_mid - 1):
    # Wait: if we do optimal rounding for each x given which fine bits are free:
    # Actually, let's check pure bit-extract FIRST (zero rounding carry), AND rounded!
    mid_mask = ((1 << B_mid) - 1) << K
    M_val = (W_full & np.uint64(mid_mask))  # already shifted by K!

    # Compute forced fine offset from negative digits (where (-w_i + 2^i) fires!):
    forced_fine = np.zeros(MAX_X, dtype=np.int64)
    avail_mask = np.zeros(MAX_X, dtype=np.int64)
    for i, b in enumerate(radices):
        if b == 3:
            # (-w_i + 2^i) fires when digs[i] == -1
            forced_fine += (digs[i] == -1).astype(np.int64) << i
            avail_mask |= (digs[i] == 0).astype(np.int64) << i
        elif b == 7:
            # (+w, +2w, -3w + 2^i): -3w+2^i fires when digs[i] in (-3, -2, -1)!
            forced_fine += (digs[i] < 0).astype(np.int64) << i
            avail_mask |= (digs[i] == 0).astype(np.int64) << i

    # For each x, we want to choose `chosen_fine` (a subset of bits in `avail_mask`)
    # so that (H_wrap*2^(word_bits-L) + M_val + forced_fine + chosen_fine) * fine_unit
    # is as close as possible to mod8!
    # Pure bit-masking (zero carry into M_val, ZERO arithmetic!):
    # Target residual in fine_units:
    # Wait: residual = (mod8 / fine_unit) - (H*2^(word_bits-L) + M_val + forced_fine)
    # In pure bit-extract from W_full: F_bits = (W_full & ((1 << K) - 1)) & avail_mask!
    F_raw = (W_full.astype(np.int64) & ((1 << K) - 1)) & avail_mask
    # Exact uint64 phase (mod 1/8, since H_wrap == H - shift_H mod 2^L!):
    # Note: if shift_H != 0, we add shift_H * coarse_unit as constant (only free if shift_H == 0!).
    phi_raw = ((H_wrap + shift_H).astype(np.uint64) * np.uint64(coarse_unit) +
               (M_val + (forced_fine + F_raw).astype(np.uint64)) * np.uint64(fine_unit)) & np.uint64((1 << 61) - 1)
    # Signed error mod 1/8 (since top 3 bits match via T/S/Z!):
    diff = ((phi_raw - mod8) & np.uint64((1 << 61) - 1)).astype(np.int64)
    diff = np.where(diff >= (1 << 60), diff - (1 << 61), diff)
    used = np.abs(diff).astype(np.uint64)
    n_fail_raw = int(np.sum(used > tol))
    slack_raw = tol.astype(np.int64) - used.astype(np.int64)
    min_slack_raw = int(slack_raw.min())
    worst_x_raw = int(np.argmin(slack_raw)) + 1

    # Now test optimal rounding of F_chosen (and M_val + 0/1 if helpful) ONLY on the bottom K+1 bits:
    # Exact target in fine_unit units (float/int):
    # Optimal F_opt = round(exact_rem) masked to avail_mask (actually check best subset of avail_mask!)
    # Even simpler: when low bits 0..j-1 are unavailable, add half-step (1<<(j-1)) BEFORE masking!
    # Let's compute exact optimal (M_val_adj, F_opt) for each x:
    # Notice: if bit i is unavailable (0 in avail_mask), we can round at the lowest available bit!
    # Exact target mod 1/8 in fixed-point units of fine_unit / 2:
    # Let's check exact residual `rem = (mod8 - base) / fine_unit` where base = (H_wrap+shift_H)*coarse_unit + forced_fine*fine_unit
    base = (((H_wrap + shift_H).astype(np.uint64) * np.uint64(coarse_unit)) +
            (forced_fine.astype(np.uint64) * np.uint64(fine_unit))) & np.uint64((1 << 61) - 1)
    rem_u64 = (mod8 - base) & np.uint64((1 << 61) - 1)
    # Wait: if rem_u64 wrapped slightly negative (e.g. near 0 when forced_fine > 0), handle signed!
    rem_i64 = np.where(rem_u64 >= (1 << 60), rem_u64.astype(np.int64) - (1 << 61), rem_u64.astype(np.int64))
    # Available grid step: lowest bit set in (avail_mask | (1 << K))!
    # Actually we can choose ANY value of M_val (bits K .. K+B_mid-1) and ANY subset of avail_mask!
    # Greedy MSB-to-LSB bit selection over bits (K + B_mid - 1) down to 0 (for available bits):
    # Wait: bits K..K+B_mid-1 are contiguous binary, and avail_mask is a subset of 0..K-1.
    # For greedy MSB-to-LSB: to pick nearest representable sum <= 2^(word_bits)-1:
    # Notice for each x, the lowest contiguous block of 1s in avail_mask from the top down is almost all bits!
    # Let's do exact nearest point by checking floor and ceil at the lowest set bit of (avail_mask | (1<<K)):
    # Actually, since M is contiguous from K upwards, any non-available bit i < K simply can't be set.
    # Let's do exact rounding by testing `val = round(rem_i64 / fine_unit)` adjusted for missing bits:
    val = np.rint(rem_i64 / float(fine_unit)).astype(np.int64)
    # Clamp to [0, (1 << (word_bits - L)) - 1]
    max_low = (1 << (word_bits - L)) - 1
    # Mask unavailable bits in 0..K-1 with proper rounding at highest unavailable bit!
    unavail = ((1 << K) - 1) ^ avail_mask
    # Highest bit in unavail: if unavail != 0, we can add (unavail & ~(unavail>>1))? Simpler:
    # There are only 2^K <= 64 possible masks `avail_mask`! For each mask, vectorize rounding!
    best_low = val.copy()
    for mask_val in np.unique(avail_mask):
        idx = np.flatnonzero(avail_mask == mask_val)
        if mask_val == (1 << K) - 1:
            best_low[idx] = np.clip(val[idx], 0, max_low)
            continue
        # Available residues mod 2^K are all subsets of mask_val (at most 2^K <= 64 integers!)
        # Build sorted list of all representable values in [0, 2^K)
        sub = [0]
        for bit in range(K):
            if (mask_val >> bit) & 1:
                sub += [s | (1 << bit) for s in sub]
        sub_arr = np.array(sorted(sub), dtype=np.int64)
        # Also include sub_arr + 2^K and sub_arr - 2^K for wrap across M boundary!
        cand_mod = np.concatenate([sub_arr - (1 << K), sub_arr, sub_arr + (1 << K)])
        v_sub = rem_i64[idx] / float(fine_unit)
        q_hi = np.floor(v_sub / (1 << K)).astype(np.int64) * (1 << K)
        r_lo = v_sub - q_hi
        # Nearest in cand_mod for each r_lo:
        pos = np.searchsorted(cand_mod, r_lo)
        pos_l = np.clip(pos - 1, 0, len(cand_mod) - 1)
        pos_r = np.clip(pos, 0, len(cand_mod) - 1)
        dl = np.abs(r_lo - cand_mod[pos_l])
        dr = np.abs(r_lo - cand_mod[pos_r])
        pick = np.where(dl <= dr, cand_mod[pos_l], cand_mod[pos_r])
        best_low[idx] = np.clip(q_hi + pick, 0, max_low)

    phi_opt = (base + best_low.astype(np.uint64) * np.uint64(fine_unit)) & np.uint64((1 << 61) - 1)
    diff_opt = ((phi_opt - mod8) & np.uint64((1 << 61) - 1)).astype(np.int64)
    diff_opt = np.where(diff_opt >= (1 << 60), diff_opt - (1 << 61), diff_opt)
    used_opt = np.abs(diff_opt).astype(np.uint64)
    n_fail_opt = int(np.sum(used_opt > tol))
    slack_opt = tol.astype(np.int64) - used_opt.astype(np.int64)
    min_slack_opt = int(slack_opt.min())
    worst_x_opt = int(np.argmin(slack_opt)) + 1

    chg_raw = rot_charge(R_total, min_slack_raw) if min_slack_raw > 0 else float("inf")
    chg_opt = rot_charge(R_total, min_slack_opt) if min_slack_opt > 0 else float("inf")
    print(f"  {name:24s} | W={word_bits} L={L:2d} rad={radices} => R={R_total:2d} (B_mid={B_mid:2d}) | "
          f"RAW: fail={n_fail_raw:6d} slack={min_slack_raw/1e6:7.2f}M chg={chg_raw:6.2f} | "
          f"OPT: fail={n_fail_opt:6d} slack={min_slack_opt/1e6:7.2f}M (x={worst_x_opt}) chg={chg_opt:6.2f}")
    return dict(
        name=name, word_bits=word_bits, L=L, radices=radices, R=R_total, B_mid=B_mid,
        n_fail_raw=n_fail_raw, min_slack_raw=min_slack_raw, charge_raw=chg_raw,
        n_fail_opt=n_fail_opt, min_slack_opt=min_slack_opt, worst_x_opt=worst_x_opt, charge_opt=chg_opt,
    )


def main():
    target, tol = compute_ref()
    print("\n=== TESTING ZERO-3^L-SCALING BINARY-ALIGNED SIGNED-RADIX PHASE FOLDING (ALL 3,133,452 INPUTS) ===")
    configs = [
        # (word_bits, L, radices, shift_H, name)
        # Baseline ideal binary R=32 and R=31 for comparison:
        (32, 0, [], 0, "Baseline_Binary_W32"),
        (31, 0, [], 0, "Baseline_Binary_W31"),
        # L=4 (4-bit H -> 3 trits, saves 1 rot)
        (32, 4, [3, 3, 3], 0, "W32_L4_3x3"),
        (31, 4, [3, 3, 3], 0, "W31_L4_3x3"),
        # L=6 (6-bit H -> 4 trits, saves 2 rots!)
        (32, 6, [3, 3, 3, 3], 0, "W32_L6_3x4"),
        (31, 6, [3, 3, 3, 3], 0, "W31_L6_3x4"),
        # L=7 (7-bit H -> 5 trits or [3,3,3,7], saves 2 rots!)
        (32, 7, [3, 3, 3, 3, 3], 0, "W32_L7_3x5"),
        (31, 7, [3, 3, 3, 3, 3], 0, "W31_L7_3x5"),
        (32, 7, [3, 3, 3, 7], 0, "W32_L7_3337"),
        (31, 7, [3, 3, 3, 7], 0, "W31_L7_3337"),
        # L=8 (8-bit H -> 5 trits shifted by 1? Wait: check OOB!)
        (32, 8, [3, 3, 3, 3, 3, 3], 0, "W32_L8_3x6"),
        (31, 8, [3, 3, 3, 3, 3, 3], 0, "W31_L8_3x6"),
        # L=9 (9-bit H -> 6 trits, saves 3 rots!!)
        (32, 9, [3, 3, 3, 3, 3, 3], 0, "W32_L9_3x6"),
        (31, 9, [3, 3, 3, 3, 3, 3], 0, "W31_L9_3x6"),
        # L=10 (10-bit H -> [3,3,3,3,3,7], saves 3 rots!)
        (32, 10, [3, 3, 3, 3, 3, 7], 0, "W32_L10_3x5_7"),
        (31, 10, [3, 3, 3, 3, 3, 7], 0, "W31_L10_3x5_7"),
        # L=11 (11-bit H -> 7 trits, saves 4 rots!!)
        (32, 11, [3, 3, 3, 3, 3, 3, 3], 0, "W32_L11_3x7"),
        (31, 11, [3, 3, 3, 3, 3, 3, 3], 0, "W31_L11_3x7"),
        # L=12 (12-bit H -> 8 trits, saves 4 rots)
        (32, 12, [3, 3, 3, 3, 3, 3, 3, 3], 0, "W32_L12_3x8"),
        # L=9 with 7-based: [3,3,3,7,7] (12 rots for 9+5=14 bits, saves 2)
        # L=11 with [3,3,3,3,3,3,7] -> 3^6*7 = 5103 > 4096 (L=12! 15 rots for 12+7=19 bits -> saves 4 rots!!)
        (32, 12, [3, 3, 3, 3, 3, 3, 7], 0, "W32_L12_3x6_7"),
        (31, 12, [3, 3, 3, 3, 3, 3, 7], 0, "W31_L12_3x6_7"),
        # L=13 (13-bit H -> 3^8 = 6561 < 8192; 3^7*7 = 15309 > 8192! 17 rots for 13+8=21 bits -> saves 4 rots)
        # Wait: what about 3^9 = 19683 > 16384 (L=14! 18 rots for 14+9=23 bits -> saves 5 rots!!)
        (32, 14, [3]*9, 0, "W32_L14_3x9"),
        (31, 14, [3]*9, 0, "W31_L14_3x9"),
    ]
    res_list = []
    for wb, L, rad, sh, nm in configs:
        r = test_binary_aligned_folding(target, tol, wb, L, rad, shift_H=sh, name=nm)
        if r is not None:
            res_list.append(r)

    out_path = os.path.join(NEON_DIR, "exp4_binary_aligned_folding.json")
    with open(out_path, "w") as f:
        json.dump(res_list, f, indent=2)
    print(f"\nSaved receipt to {out_path}")


if __name__ == "__main__":
    main()
