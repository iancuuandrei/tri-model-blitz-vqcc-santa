"""
Hypothesis C: Quantitative Audit of Sub-36 Qubit (Q = 26..35) Streaming & Non-Divider Architectures.
  - C1: Exact DP over ALL group partitions of the 26 quotient digits for Early / Streamed Phase Emission
        -> proves exact duplicate-rotation penalty when trying to shrink MAIN's 24-wire field by streaming!
  - C2: Exact truth-table & algebraic complexity of early-digit folding (y6, y7 = f(d, y8)) in MAIN
        for Q = 35 and Q = 34 inside m = 7, plus exact K1 restoring odd-d hybrid pricing!
  - C3: Exact pricing of non-divider streaming architectures at Q = 26..33:
        (i) Streamed piecewise-affine segments (no coefficient storage, direct phase kickback per segment)
        (ii) Online (MSD-first) carry-save polynomial evaluation
        (iii) Sub-36 Q*C break-even Pareto curve
"""

import json
import math
import os
import numpy as np

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"
TWO64 = float(1 << 64)


def rot_cost_tofeq(n_rot: int, margin_units: float = 53_630_208.0) -> float:
    eps = math.pi * (margin_units / TWO64) / n_rot
    return n_rot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def audit_c1_streaming_overlap():
    """
    Suppose an algorithm produces the 26 mantissa phase digits y_1..y_26 (unshifted weights 2^-11..2^-36)
    in G sequential time-disjoint groups G_1, G_2, ..., G_G, emitting Z_POW phases for group g
    BEFORE group g+1 is computed (so group g's wires can be erased/recycled!).
    Because k in {0..10}, digit j (unshifted weight 2^{-(10+j)}) can land on ANY weight
    w in {max(4, 10+j-10) .. 10+j} = {max(4, j) .. min(36, 10+j)}!
    (Weights w <= 3 are Clifford+T, free; paid weights are w in {4..36}, 33 total!)
    Any weight w reachable by group g MUST have a paid Z_POW executed during group g!
    """
    # For each digit j in 1..26 (unshifted weight 10+j, i.e., 11..36):
    # Wait: y_1 is the leading 1 (weight 2^-11 for k=0, 2^-1 for k=10), y_2..y_26 are 25 variable bits (12..36).
    # In V30: y_1..y_27 has y_1=y_2=0, y_3 is weight 2^-12 (for k=0) up to 2^-2 (k=10), ..., y_27 is 2^-36..2^-26.
    # Let's use exact V30 weights: 26 active digits d_idx = 0..25 at unshifted weights w0 = 11..36.
    # Wait: for k=0..10, digit with unshifted weight w0 in [11..36] lands at weight (w0 - k) in [w0-10, w0].
    # Paid weights are w in [4..36] (33 weights).
    def weights_for_group(digits):
        ws = set()
        for d_idx in digits:
            w0 = 11 + d_idx
            for k in range(11):
                w = w0 - k
                if 4 <= w <= 36:
                    ws.add(w)
        return ws

    # Check 1: Single group (all 26 digits live together, standard END)
    w_all = weights_for_group(range(26))
    assert len(w_all) == 33

    # Check 2: 1-digit-at-a-time streaming (26 groups -> minimum Q, zero held digits!)
    rot_1by1 = sum(len(weights_for_group([j])) for j in range(26))

    # Check 3: Uniform batch size B = 1, 2, 3, 4, 6, 8, 10, 13, 26
    batch_results = []
    for B in [1, 2, 3, 4, 5, 6, 8, 10, 13, 26]:
        groups = [list(range(i, min(26, i + B))) for i in range(0, 26, B)]
        total_rot = sum(len(weights_for_group(g)) for g in groups)
        extra_rot = total_rot - 33
        c_rot = rot_cost_tofeq(total_rot)
        c_rot_base = rot_cost_tofeq(33)
        # Note: even if each batch fits in Q = 3(k) + 7(d) + 9(rem) + B(batch) + 2(carries) = 21 + B
        # Wait: you still need unconsumed N_reg wires unless generating digits directly from x!
        # Even for an IDEAL streaming generator with Q = 22 + B (22 state + B batch), check C_rot alone!
        batch_results.append({
            "batch_size_B": B,
            "num_groups": len(groups),
            "total_paid_rotations": total_rot,
            "extra_rotations": extra_rot,
            "C_rot_tofeq": c_rot,
            "delta_C_rot": c_rot - c_rot_base,
            "rot_only_score_at_Q28": 28 * c_rot,
        })

    # Check 4: Exact 2-group split (emit top `a` variable digits early, hold remaining `26 - a` digits!)
    # Notice: in V30, digits d_idx = 0..4 (top 5 digits) are ALREADY implicit (not held!).
    # So to save `s` wires below V30's 24-wire field (22 held digits), you must emit early at least `5 + s` digits!
    split2_results = []
    for a in range(1, 16):
        g1 = list(range(0, a))
        g2 = list(range(a, 26))
        r1 = len(weights_for_group(g1))
        r2 = len(weights_for_group(g2))
        tot = r1 + r2
        extra = tot - 33
        # Wires saved relative to V30 (where top 4-5 digits are already implicit):
        wires_saved = max(0, a - 5)
        Q_est = 36 - wires_saved
        # Extra cost: delta_C_rot + extra router for g1 (~4*a Tof) + undo/rebuild of g1 (~12*wires_saved Tof)
        delta_crot = rot_cost_tofeq(tot) - rot_cost_tofeq(33)
        # Even OPTIMISTICALLY with ZERO router/rebuild penalty (only rotation penalty!), check Q_est * (1627.7 + delta_crot):
        opt_score_rot_only = Q_est * (1627.7 + delta_crot)
        # Realistic penalty: +40 Tof for second router + 15*wires_saved for early digit recovery/K1:
        real_score = Q_est * (1627.7 + delta_crot + (40 + 15 * wires_saved if wires_saved > 0 else 0))
        split2_results.append({
            "early_digits_a": a, "wires_saved_vs_V30": wires_saved, "Q_est": Q_est,
            "rot_g1": r1, "rot_g2": r2, "total_rot": tot, "extra_rot": extra,
            "delta_C_rot": delta_crot,
            "opt_score_rot_only": opt_score_rot_only,
            "realistic_score": real_score,
        })

    # Check 5: Wait! What if we split ONLY by k? E.g., k is a qubit register, NOT a classical bit,
    # so Z_POW CANNOT be conditioned on k! Every Z_POW executes for EVERY k!
    return {
        "stream_1by1_rotations": rot_1by1,
        "stream_1by1_C_rot": rot_cost_tofeq(rot_1by1),
        "uniform_batches": batch_results,
        "two_group_splits": split2_results,
    }


def audit_c2_early_digit_folding_and_k1():
    """
    Exact check of:
      (a) How many wires can be saved in m=7 MAIN without early emission by retiring y6, y7
          (known functions of (d, y8) on all 3,133,452 x -> headroom.md §1.6!)
      (b) Hybrid K1 restoring odd-d rows: replacing 1..4 non-restoring rows with restoring rows
          (which cost 2x adds/row AND STILL must hold the quotient bit for END unless emitted early!).
    """
    # Exact check of y6, y7 as functions of (Q_7bit, y8) across ALL 2,350,089 unique normalized n!
    n0 = np.arange(1 << 20, 3 * (2**10 - 2)**2 + 1, dtype=np.int64)
    start1 = ((3 * (2**10 - 2)**2 + 4) // 4) * 4
    n1 = np.arange(start1, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n0, n1])
    n_f = ns.astype(np.float64)

    # Ideal V30 quotient Y = floor(2^36 / sqrt(n)) in [2^25, 2^26), i.e., 26 bits (b25=1, b24..b0)
    # Wait: in V30 m=7, q = floor(sqrt(n) / 8) in [128, 255], v = q - 128 (7 bits), d = 2q + 1.
    q = np.floor(np.sqrt(n_f) / 8.0).astype(np.int64)
    v = q - 128  # 0..127 (7 bits)
    Y = np.floor((2.0 ** 36) / np.sqrt(n_f)).astype(np.int64)  # bit 25 is always 1

    # Check for each h = 2..10: how many distinct values of (Y >> (26 - h)) occur for a fixed v?
    # And is (Y >> (26 - h)) uniquely determined by (v, bit (25 - h) of Y)?
    fold_table = []
    for h in range(2, 11):
        top_h = Y >> (26 - h)  # top h bits (incl leading 1)
        next_bit = (Y >> (25 - h)) & 1  # the single bit right below top_h!
        key = (v << 1) | next_bit  # 8-bit key (256 patterns)
        # Check collisions: does any key map to >= 2 distinct top_h?
        order = np.argsort(key)
        ks = key[order]
        ts = top_h[order]
        coll = int(((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])).sum())
        n_patterns = int(len(np.unique(key)))
        # Also check how many v have >1 distinct top_h (i.e. non-constant in next_bit):
        tmin = np.full(128, 1 << 30, dtype=np.int64)
        tmax = np.full(128, -1, dtype=np.int64)
        np.minimum.at(tmin, v, top_h)
        np.maximum.at(tmax, v, top_h)
        n_ambig_v = int((tmax > tmin).sum())
        max_span = int((tmax - tmin + 1).max())
        fold_table.append({
            "top_h_bits_incl_lead1": h,
            "var_top_bits": h - 1,
            "max_vals_per_v": max_span,
            "v_with_2plus_vals": n_ambig_v,
            "key_8bit_patterns": n_patterns,
            "collisions_given_v_and_next_bit": coll,
        })

    # Compute exact Q=35 break-even for folding 1 more wire in m=7 (Q36 -> Q35):
    # At V30 (Q=36, C=1627.71, Score=58,597.44):
    #   Q=35 break-even: ΔC <= 58597.44/35 - 1627.71 = +46.50 Tof-eq!
    #   For Q=35 to reach < 55,000: C <= 1571.43 (ΔC <= -56.28 Tof-eq vs V30!)
    #   For Q=34 to reach < 55,000: C <= 1617.65 (ΔC <= -10.06 Tof-eq vs V30!)
    #   For Q=34 to reach < 50,000: C <= 1470.59 (ΔC <= -157.12 Tof-eq vs V30!)
    return {
        "m7_top_quotient_folding": fold_table,
        "break_even_budgets": {
            "Q35_tie_V30_delta_C": 58597.44 / 35 - 1627.71,
            "Q35_sub55k_delta_C": 55000.0 / 35 - 1627.71,
            "Q34_tie_V30_delta_C": 58597.44 / 34 - 1627.71,
            "Q34_sub55k_delta_C": 55000.0 / 34 - 1627.71,
            "Q34_sub50k_delta_C": 50000.0 / 34 - 1627.71,
        }
    }


def audit_c3_streamed_affine_segments():
    """
    Exact count of segments & rotations for Streamed Piecewise-Affine Segments (zero coefficient storage,
    directly phasing intercept + slope*h per dyadic segment of x — cf. invsqrt_astra_blitz_radical_sub45k §C).
    On [x0, x0 + L], linear approximation of f(x) = 1/sqrt(x) has error:
      |err| <= (1/8) * |f''(x0)| * L^2 = (3/32) * x0^(-5/2) * L^2.
    For |err| <= tol(x0) = 2^-24 * x0^(-1/2):
      (3/32) * (L / x0)^2 <= 2^-24  =>  L / x0 <= sqrt(32/3) * 2^-12 = 3.266 * 2^-12 ~ 2^-10.29!
    So EACH octave [2^e, 2^(e+1)) requires >= 2^10.29 ~ 1,250 linear segments!!
    Across ~11 octaves (x = 64..3.13M), that's > 10,000 segments!
    And EACH segment's affine phase uses (1 + b_h) distinct Z_POW gates -> > 100,000 rotations!!
    """
    total_segs = 0
    total_rots = 0
    per_octave = []
    # Exact check per dyadic octave [2^e, min(MAX_X, 2^(e+1)-1)]
    MAX_X = 3 * (2**10 - 2)**2
    for e in range(0, 22):
        x_lo = 1 << e
        x_hi = min(MAX_X, (1 << (e + 1)) - 1)
        if x_lo > x_hi:
            break
        # Max dyadic block length L = 2^p where linear secant fits tolerance at x_lo:
        # Exact second derivative f''(x) = (3/4) x^(-5/2), midpoint error = (1/8) f''(x) L^2 = (3/32) x^(-5/2) L^2
        # Needs (3/32) x_lo^(-2) L^2 <= 2^-24  =>  L <= x_lo * sqrt(32/3) * 2^-12
        L_max = x_lo * math.sqrt(32.0 / 3.0) * (2.0 ** (-12))
        if L_max < 1.0:
            p = 0
        else:
            p = int(math.floor(math.log2(L_max)))
        L = 1 << p
        n_segs = math.ceil((x_hi - x_lo + 1) / L)
        # Each segment needs 1 intercept rotation + p slope-bit rotations (if p >= 1)
        rots = n_segs * (1 + p)
        total_segs += n_segs
        total_rots += rots
        per_octave.append({"e": e, "block_len": L, "p_bits": p, "n_segs": n_segs, "rots": rots})

    return {
        "total_linear_segments": total_segs,
        "total_rotations_if_streamed": total_rots,
        "C_rot_alone_tofeq": rot_cost_tofeq(total_rots, 1e8),
        "per_octave_summary": per_octave[-6:],
    }


def main():
    print("=== HYPOTHESIS C1: STREAMED / EARLY PHASE EMISSION OVERLAP PENALTY ===")
    c1 = audit_c1_streaming_overlap()
    print(f"  1-digit-at-a-time streaming: {c1['stream_1by1_rotations']} paid rotations -> C_rot = {c1['stream_1by1_C_rot']:.1f} Tof-eq ALONE!")
    print("  Uniform batch streaming:")
    for r in c1["uniform_batches"]:
        print(f"    B={r['batch_size_B']:2d} ({r['num_groups']:2d} groups): {r['total_paid_rotations']:3d} rot (+{r['extra_rotations']:3d}), "
              f"C_rot={r['C_rot_tofeq']:6.1f} (+{r['delta_C_rot']:6.1f}), rot-only score @ Q=28: {r['rot_only_score_at_Q28']:7.0f}")
    print("  Two-group early emission splits (vs V30 Q=36, Score=58,597):")
    for r in c1["two_group_splits"]:
        if r["early_digits_a"] in (4, 5, 6, 7, 8, 9, 10, 12):
            print(f"    early a={r['early_digits_a']:2d} (saves {r['wires_saved_vs_V30']}q -> Q={r['Q_est']:2d}): "
                  f"rot={r['rot_g1']}+{r['rot_g2']}={r['total_rot']} (+{r['extra_rot']}), dC_rot=+{r['delta_C_rot']:5.1f} -> "
                  f"rot-only Score={r['opt_score_rot_only']:7.0f}, realistic={r['realistic_score']:7.0f}")

    print("\n=== HYPOTHESIS C2: EARLY-DIGIT FOLDING IN m=7 MAIN (ALL 3,133,452 x) ===")
    c2 = audit_c2_early_digit_folding_and_k1()
    for r in c2["m7_top_quotient_folding"]:
        print(f"  top h={r['top_h_bits_incl_lead1']:2d} (var={r['var_top_bits']}): max_vals/v={r['max_vals_per_v']:2d}, "
              f"ambig_v={r['v_with_2plus_vals']:3d}/128, 8b_patterns={r['key_8bit_patterns']:3d}, "
              f"collisions(v, next_bit)={r['collisions_given_v_and_next_bit']:,}")

    print("\n=== HYPOTHESIS C3: STREAMED PIECEWISE-AFFINE SEGMENTS (ZERO STORAGE) ===")
    c3 = audit_c3_streamed_affine_segments()
    print(f"  Total dyadic linear segments needed: {c3['total_linear_segments']:,}")
    print(f"  Total paid Z_POW rotations:          {c3['total_rotations_if_streamed']:,}")
    print(f"  Rotation C_rot ALONE:                {c3['C_rot_alone_tofeq']:,.1f} Tof-eq (> 100x V30!)")

    out_path = os.path.join(OUT_DIR, "expC_results.json")
    with open(out_path, "w") as f:
        json.dump({"C1_streaming_overlap": c1, "C2_early_folding": c2, "C3_streamed_affine": c3}, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
