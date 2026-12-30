# SPDX-License-Identifier: Apache-2.0
"""Strike A Diagnostic 1:
  1. Exact Q<=128 space-bounded counting floors (vs unbounded D-CHEM-0025).
  2. Full #148 leader audit: invariants, degree-2 mixed-quotient invariants, low-weight masks,
     multi-tier split ranks (2+2+7, 3+4+4, 3+3+5, 2+3+6, 4+7, 5+6, 6+5).
  3. Exact Grassmannian / bilinear paired-write thresholds for M=8, M=16 (unsplit & split), M=32.
"""
from __future__ import annotations

import math
import time
import numpy as np
from guard_n4 import INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from verify136 import pack_u1, word_bit_vectors


def gf2_rank_ints(vecs: list[int]) -> int:
    piv = {}
    for v in vecs:
        x = int(v)
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return len(piv)


def log2_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e30
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def log2_fact(n: int) -> float:
    return math.lgamma(n + 1) / math.log(2.0)


def space_bounded_counting_floors(A: int = 1473, m: int = 30, ns: int = 11, g: int = 5, S: int = 82):
    """Compute exact information-theoretic CCX floors under:
      - Unbounded scratch (D-CHEM-0025)
      - Q <= 128 (S=82 scratch) XOR oracle with `g` invariant gauge wires
      - Q <= 128 (S=82 scratch) XOR oracle with `0` gauge wires (B0)
      - Q <= 128 (S=82 scratch) unrestricted involution (all 11+35=46 public wires live)
    """
    target_bits = A * m  # 44,190 bits (30 active bits per row)
    results = {}

    # 1. D-CHEM-0025 unbounded XOR oracle: 2^(T^2 + T + 2*n*T + m*(n + T + 1)) >= 2^(A*m)
    # Tighter (dividing by 6^T for GL(2,2) plane symmetry, or without): check both!
    def unbounded_xor(n_in: int, with_gl2: bool = False):
        for T in range(1, 400):
            # Each gate t=0..T-1 picks 2 affine forms from n_in+t wires (plus const -> n_in+t+1)
            # D-CHEM-0025 exact formula: T^2 + T + 2*n*T + m*(n + T + 1)
            bits = T * T + T + 2 * n_in * T + m * (n_in + T + 1)
            if with_gl2:
                bits -= T * math.log2(6.0)
            if bits >= target_bits:
                return T, round(bits, 1)
        return -1, 0.0

    results["unbounded_xor_n11_dchem0025"] = unbounded_xor(ns, False)
    results["unbounded_xor_n11_gl2"] = unbounded_xor(ns, True)
    results["unbounded_xor_n16_gauge"] = unbounded_xor(ns + g, False)
    results["unbounded_inv_n46_dchem0025"] = unbounded_xor(ns + 35, False)

    # 2. Space-bounded S=82 scratch XOR oracle!
    # At step t (0-indexed), at most n_live(t) = min(n_in + t, n_in + S) linear basis wires + const are live.
    # For a gate:
    #   - Choose two affine forms on n_live(t) wires: 2*(n_live(t)+1) - log2(6) bits (exact GL(2,2) plane count for product)
    #   - Linear fanout into m output bits (if target is scratch or output): at most m bits!
    #     Wait: if a wire is evicted (HMR) before the end, we had to choose which of the S wires to evict (+log2(S) bits)
    #     AND when a wire is created it can fan out to m outputs (+m bits, or if target is an output wire directly, +m bits for output mask).
    #   - Plus initial linear layer from n_in+1 inputs to m outputs: m*(n_in + 1) bits.
    #   - Note: we do NOT even divide by ordering symmetry of commuting gates (conservative LOWER bound!).
    def space_bounded_xor(n_in: int, S_cap: int, include_evict_choice: bool = True, with_gl2: bool = True):
        for T in range(1, 400):
            bits = m * (n_in + 1)
            for t in range(T):
                # Before gate t fires, how many live wires (addr + gauge + scratch)?
                # If gate writes to a NEW scratch qubit, at most S_cap - 1 scratch qubits can already be occupied.
                # If gate writes directly to an output qubit (CCX -> output), all S_cap scratch qubits can be occupied!
                n_live = min(n_in + t, n_in + S_cap)
                # Number of distinct unordered products of two affine forms on n_live vars (modulo affine terms):
                # (2^n_live - 1)(2^n_live - 2) / 6 ~ 2^(2*n_live) / 6. With affine shifts: +2 bits? No, affine shift is absorbed in linear fanout!
                # Wait: (L1 ^ c1)(L2 ^ c2) = L1 L2 ^ c1 L2 ^ c2 L1 ^ c1 c2. Linear terms are ALREADY in live span!
                # So modulo live linear span, product depends ONLY on the 2-dim linear subspace span(L1, L2) -> log2((2^n_live - 1)(2^n_live - 2)/6)
                g_bits = 2.0 * n_live - (math.log2(6.0) if with_gl2 else 0.0)
                # Plus 1 bit: is it a scratch gate or direct output gate? And m bits of output fanout mask.
                # If scratch is full (t >= S_cap) and it replaces a scratch wire, +log2(S_cap) choice of which wire to HMR.
                ev_bits = math.log2(S_cap) if (include_evict_choice and t >= S_cap) else 0.0
                bits += g_bits + m + ev_bits
            if bits >= target_bits:
                return T, round(bits, 1)
        return -1, 0.0

    results["S82_xor_n16_gauge_conservative"] = space_bounded_xor(ns + g, S, include_evict_choice=True, with_gl2=True)
    results["S82_xor_n16_gauge_noev_gl2"] = space_bounded_xor(ns + g, S, include_evict_choice=False, with_gl2=True)
    results["S82_xor_n11_B0_conservative"] = space_bounded_xor(ns, S, include_evict_choice=True, with_gl2=True)
    results["S82_inv_n46_noU2constraint"] = space_bounded_xor(ns + 35, S, include_evict_choice=True, with_gl2=True)
    # Also exact model where output writes are separated from scratch gates (no ev_bits on output writes, only on scratch evictions)
    # Even looser upper bound on capacity (strictest possible LB): add +2 bits/gate for affine shifts + log2(S) every gate after S:
    def space_bounded_loose_lb(n_in: int, S_cap: int):
        for T in range(1, 400):
            bits = m * (n_in + 1)
            for t in range(T):
                n_live = min(n_in + t, n_in + S_cap)
                bits += 2.0 * (n_live + 1) + m + (math.log2(S_cap + 1) if t >= S_cap else 0.0)
            if bits >= target_bits:
                return T, round(bits, 1)
        return -1, 0.0

    results["S82_xor_n16_absolute_loose_LB"] = space_bounded_loose_lb(ns + g, S)
    results["S82_xor_n11_B0_absolute_loose_LB"] = space_bounded_loose_lb(ns, S)
    results["S82_inv_n46_absolute_loose_LB"] = space_bounded_loose_lb(ns + 35, S)

    return results


def check_148_algebra():
    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].copy()
    A, _ = words.shape
    sel_bits = [pack_u1(((np.arange(A) >> b) & 1).astype(np.uint8)) for b in range(11)]
    all1 = (1 << A) - 1

    # 1. Check degree-<=2 invariants AND mixed-quotient invariants on all 8 leaders!
    leaders = [0, 1, 2, 3, 6, 9, 11, 13]
    leader_audit = {}

    # Precompute pure-high (M=16, 93 cols) and pure-low (M=16, 15 cols) basis vectors on A=1473
    h16_ind = []
    for h in range(93):
        arr = np.zeros(A, dtype=np.uint8)
        arr[16 * h : min(A, 16 * (h + 1))] = 1
        h16_ind.append(pack_u1(arr))
    l16_ind = []
    for l in range(1, 16):
        arr = ((np.arange(A) & 15) == l).astype(np.uint8)
        l16_ind.append(pack_u1(arr))
    pure16_basis = h16_ind + l16_ind  # rank = 93 + 15 = 108

    # Build RREF of pure16_basis once for fast quotient projection!
    pure16_piv = {}
    for v in pure16_basis:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in pure16_piv:
                x ^= pure16_piv[p]
            else:
                pure16_piv[p] = x
                break

    def reduce_mod_pure16(v: int) -> int:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in pure16_piv:
                x ^= pure16_piv[p]
            else:
                break
        # Full reduction against all pivots
        # Actually just reduce top-down through all pivot positions present in x!
        res = 0
        while x:
            p = x.bit_length() - 1
            if p in pure16_piv:
                x ^= pure16_piv[p]
            else:
                res |= 1 << p
                x ^= 1 << p
        return res

    # Also pure8_basis (185 + 7 = 192)
    h8_ind = []
    for h in range(185):
        arr = np.zeros(A, dtype=np.uint8)
        arr[8 * h : min(A, 8 * (h + 1))] = 1
        h8_ind.append(pack_u1(arr))
    l8_ind = []
    for l in range(1, 8):
        arr = ((np.arange(A) & 7) == l).astype(np.uint8)
        l8_ind.append(pack_u1(arr))
    pure8_piv = {}
    for v in h8_ind + l8_ind:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in pure8_piv:
                x ^= pure8_piv[p]
            else:
                pure8_piv[p] = x
                break

    def reduce_mod_pure8(v: int) -> int:
        x = v
        res = 0
        while x:
            p = x.bit_length() - 1
            if p in pure8_piv:
                x ^= pure8_piv[p]
            else:
                res |= 1 << p
                x ^= 1 << p
        return res

    for k in leaders:
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else words[:, 5 * (k - 1) : 5 * k]
        nxt = words[:, 5 * k : 5 * (k + 1)]
        vx = word_bit_vectors(prev)
        vy = word_bit_vectors(nxt)

        # Build all 1,015 degree-<=2 monomial differences:
        # 35 linear in w, 595 quadratic w_i*w_j, 385 bilinear w_i*a_b
        diffs = []
        for i in range(35):
            diffs.append(vx[i] ^ vy[i])
        for i in range(35):
            for j in range(i + 1, 35):
                diffs.append((vx[i] & vx[j]) ^ (vy[i] & vy[j]))
        for i in range(35):
            for b in range(11):
                diffs.append((vx[i] & sel_bits[b]) ^ (vy[i] & sel_bits[b]))
        assert len(diffs) == 1015

        rk_exact = gf2_rank_ints(diffs)
        null_exact = 1015 - rk_exact

        # Now reduce all 1,015 diffs modulo PureHigh16 + PureLow16!
        # Wait: any gauge-only monomial (5 + 10 + 55 = 70) is ALREADY 0.
        # What about (w_i & a_b) where w_i is active, or (w_i & w_j)?
        # If there is a NONTRIVIAL combination in the kernel mod Pure16, a 2-CCX conjugation V^-1 X V
        # would eliminate a mixed output bit!
        diffs_mod16 = [reduce_mod_pure16(v) for v in diffs]
        rk_mod16 = gf2_rank_ints(diffs_mod16)
        null_mod16 = 1015 - rk_mod16

        diffs_mod8 = [reduce_mod_pure8(v) for v in diffs]
        rk_mod8 = gf2_rank_ints(diffs_mod8)
        null_mod8 = 1015 - rk_mod8

        # Also check bit-wise Hamming weights of delta (prev ^ nxt) across 30 active bits
        # (canonicalized: b0..b5 per lane)
        act_hw = []
        for j in range(5):
            for b in range(6):
                act_hw.append((vx[7 * j + b] ^ vy[7 * j + b]).bit_count())
        # Check circular angle diff |nxt - prev| mod 128 on active 6-bit value (unwrapped by gauge)
        # Wait: gauge g = b6^b5. If we XOR b6 by g, word is in {0..31, 96..127} (signed -32..31)
        g = ((nxt >> 6) ^ (nxt >> 5)) & 1
        s_prev = ((prev ^ (g << 6)).astype(np.int32) + 32) % 128 - 32 if k > 0 else np.zeros((A, 5), dtype=np.int32)
        s_nxt = ((nxt ^ (g << 6)).astype(np.int32) + 32) % 128 - 32
        abs_diff = np.abs(s_nxt - s_prev)
        eq_word_frac = float(np.mean(prev == nxt))
        eq_row_count = int(np.sum(np.all(prev == nxt, axis=1)))

        leader_audit[f"B{k:02d}"] = dict(
            rk_deg2_exact=rk_exact,
            null_deg2_exact=null_exact,
            rk_deg2_mod_pure16=rk_mod16,
            null_deg2_mod_pure16=null_mod16,
            rk_deg2_mod_pure8=rk_mod8,
            null_deg2_mod_pure8=null_mod8,
            min_active_bit_hw=min(act_hw),
            max_active_bit_hw=max(act_hw),
            mean_active_bit_hw=round(float(np.mean(act_hw)), 1),
            mean_abs_signed_diff=round(float(np.mean(abs_diff)), 2),
            eq_word_frac=round(eq_word_frac, 4),
            eq_row_count=eq_row_count,
        )
        print(
            f"Leader B{k:02d}: deg2_exact={rk_exact} (null={null_exact}), "
            f"mod_pure16={rk_mod16} (null={null_mod16}), mod_pure8={rk_mod8} (null={null_mod8}) | "
            f"hw=[{min(act_hw)}..{max(act_hw)}] eq_rows={eq_row_count}"
        )

    # 2. Multi-tier split analysis on #148 B1!
    prev1 = words[:, 0:5]
    nxt1 = words[:, 5:10]
    delta1 = prev1 ^ nxt1
    dbits1 = np.zeros((A, 30), dtype=np.uint8)
    for j in range(5):
        for b in range(6):
            dbits1[:, 6 * j + b] = (delta1[:, j] >> b) & 1

    # Test ALL 2-way splits (low_bits = 1..6) AND 3-way splits (2+2+7, 3+4+4, 2+3+6, 3+3+5, 4+3+4)!
    splits_2way = {}
    for lb in range(1, 7):
        M = 1 << lb
        H_full = A // M
        t = dbits1[: H_full * M].reshape(H_full, M, 30)
        c = t ^ t[:, :1, :] ^ t[:1, :, :] ^ t[:1, :1, :]
        rH = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.reshape(H_full, -1)])
        rL = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.transpose(1, 0, 2).reshape(M, -1)])
        rM = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.reshape(-1, 30)])
        # Free high functions: 1 const + (11-lb) addr bits + (5 gauge if lb<=4 else 0)
        free_h = 1 + (11 - lb) + (5 if lb <= 4 else 0)
        high_ccx = max(0, (H_full) - free_h)  # with T-lift on rem=1!
        low_ccx = (M - 1) - lb
        # Generic paired-write threshold W for (rH, rL, 30):
        # Need W * (30 + log2((2^rL-1)(2^rL-2)/6)) - log2(W!) >= rH * (rL*30 - 2*W)
        # Wait: more accurately, total bits = rH * rL * 30; each paired write carries
        # log2((2^30-1) * ((2^rH-1)(2^rL-1) + 6*P(rH)*P(rL))) bits!
        log2_P_H = 2 * rH - math.log2(6.0)
        log2_P_L = math.log2((2**rL - 1) * (2**rL - 2) / 6.0) if rL >= 2 else 0.0
        log2_N = 30.0 + (math.log2(6.0) + log2_P_H + log2_P_L if rL >= 2 else (rH + math.log2(max(1, 2**rL - 1))))
        W_thresh = None
        for W in range(1, 1000):
            if W * log2_N - log2_fact(W) >= rH * rL * 30:
                W_thresh = W
                break
        splits_2way[f"{lb}+{11-lb}"] = dict(
            M=M, H_full=H_full, rem=A % M, rH=rH, rL=rL, rM=rM,
            high_ccx_Tlift=high_ccx, low_ccx=low_ccx,
            generic_W_thresh=W_thresh, generic_total=high_ccx + low_ccx + W_thresh,
        )
        print(
            f"Split {lb}+{11-lb} (M={M:2d}, H={H_full:3d}+rem{A%M}): "
            f"ranks=({rH},{rL},{rM}) | hi={high_ccx:3d} lo={low_ccx:2d} W_thr={W_thresh:3d} -> SUM={high_ccx+low_ccx+W_thresh}"
        )

    # 3-way splits (b0 + b1 + b2 = 11): check 3-way tensor flattening ranks AND Lupanov / hierarchical cost!
    splits_3way = {}
    for b0, b1, b2 in [(2, 2, 7), (2, 3, 6), (3, 3, 5), (3, 4, 4), (4, 3, 4), (1, 3, 7), (1, 4, 6)]:
        M0, M1 = 1 << b0, 1 << b1
        M01 = M0 * M1
        H2 = A // M01
        t = dbits1[: H2 * M01].reshape(H2, M1, M0, 30)
        # Fully centered 3-way tensor (remove all lower-order interactions: pure-h, pure-m1, pure-m0, pairwise)
        # Actually just check pure 3-way interaction via Mobius on axes 0,1,2:
        c = t.copy()
        c ^= c[:, :, :1, :]
        c ^= c[:, :1, :, :]
        c ^= c[:1, :, :, :]
        r2 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.reshape(H2, -1)])
        r1 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.transpose(1, 0, 2, 3).reshape(M1, -1)])
        r0 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c.transpose(2, 0, 1, 3).reshape(M0, -1)])
        # Also check rank of EACH (m0_idx) slice as a (H2 x (M1-1)*30) matrix!
        slice_ranks = []
        for s0 in range(1, M0):
            sl = c[:, 1:, s0, :]  # (H2-1?, M1-1, 30)
            sr = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in sl[1:].reshape(H2 - 1, -1)])
            slice_ranks.append(sr)
        # Hierarchical Lupanov cost:
        # Build H2 basis + M1 basis + M0 basis, then combine (H2 x M1) intermediates -> multiply by M0!
        # Wait: if you form intermediates z(h, m1) and multiply by m0 -> s:
        # Each m0-slice needs to span a slice_rank-dim subspace of (H2-1) x (M1-1) x 30!
        splits_3way[f"{b0}+{b1}+{b2}"] = dict(
            dims=[M0, M1, H2],
            ranks_3way=[r0, r1, r2],
            per_m0_slice_ranks=slice_ranks,
            sum_slice_ranks=sum(slice_ranks),
        )
        print(
            f"3-way {b0}+{b1}+{b2} (M0={M0},M1={M1},H2={H2}): 3way_ranks=({r0},{r1},{r2}), "
            f"per_m0_slice_ranks={slice_ranks}"
        )

    return leader_audit, splits_2way, splits_3way


def main():
    t0 = time.monotonic()
    print("=== 1. EXACT SPACE-BOUNDED (Q<=128, S=82) COUNTING FLOORS ===")
    floors = space_bounded_counting_floors()
    for k, v in floors.items():
        print(f"  {k:38s}: CCX >= {v[0]:3d} (capacity={v[1]} / 44190 bits)")

    print("\n=== 2. #148 LEADER ALGEBRAIC AUDIT & MULTI-TIER SPLITS ===")
    leader_audit, splits_2way, splits_3way = check_148_algebra()

    out = dict(
        counting_floors=floors,
        leader_audit=leader_audit,
        splits_2way=splits_2way,
        splits_3way=splits_3way,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "strike_a_diag1.json", out)
    print(f"\nDone in {out['seconds']}s, Peak RSS = {out['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
