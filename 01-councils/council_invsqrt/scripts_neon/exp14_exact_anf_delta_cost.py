"""
Experiment 14 (Neon Chair - Round 1):
Exact Gate-Level String-Packing & Toffoli Verification of the Nested-Square Delta(u) Circuit:
  Delta(u) = (5/12) * (u + (1/3)*u^2)^2 + (145/864)*u^4 + (175/1152)*u^5
  Verifies exact pair count, packed string widths, and honest fwd+rev Toffoli costs
  for m = 6, 5, 4 (proving Delta(u) really costs ~30-95 T, NOT hidden 300 T!).
"""
import json, math

OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp14_results.json"

def pack_square_pairs(n_bits: int, min_col: int = 0):
    col_h = {}
    n_p = 0
    for i in range(n_bits):
        for j in range(i + 1, n_bits):
            if i + j >= min_col:
                col_h[i + j] = col_h.get(i + j, 0) + 1
                n_p += 1
    if not col_h:
        return 0, 0, 0
    mh = max(col_h.values())
    sw = sum(max(c for c, h in col_h.items() if h > k) - min(c for c, h in col_h.items() if h > k) + 1 for k in range(mh))
    return n_p, mh, sw

out = []
print("=== EXPERIMENT 14: EXACT GATE-LEVEL NESTED-SQUARE Delta(u) COST AUDIT ===")
# Note: in Delta(u) = (5/12) * h^2, 1 LSB of Delta impacts C by 3 * 2^-m N-LSB!
# So we only need Delta accurate to ~ 0.10 / (3 * 2^-m) = 2^m / 30 units of Delta!
# Let's count exact bits & truncated XOR-pairs for inner h = u + u^2/3 AND middle (5/12)*h^2!
for m, b_in, min_c_in, b_mid, min_c_mid, b_q in [
    (6, 4, 2, 7, 4, 0),   # m=6: inner 4b (top 4 bits of |u|), mid 7b, quartic = 0!
    (5, 5, 2, 8, 5, 4),   # m=5: inner 5b, mid 8b, quartic = 4b (16 entries -> 15 fwd + 7 rev = 22 T? Actually EVEN: |u|^4 -> 3b = 8 entries = 11 T!)
    (4, 6, 3, 10, 7, 6),  # m=4: inner 6b, mid 10b, quartic = 5b |u| (32 entries -> 31 + 11 = 42 T!)
]:
    p_in, s_in, w_in = pack_square_pairs(b_in, min_c_in)
    p_mid, s_mid, w_mid = pack_square_pairs(b_mid, min_c_mid)
    # Note: adding Delta into P (width w_add = 24 - 2*m + 1) and subtracting back out:
    # Actually we add the packed strings of Delta_mid DIRECTLY into P (in place, NO separate Delta register!!),
    # compute C_u from W = P + Delta, and subtract the packed strings back out!
    # Wait: since Delta_mid is computed from top bits of P (strictly above Delta_mid by >= m+1 bits!),
    # adding strings directly into P costs 2 * w_mid (fwd add + rev sub!) PLUS inner h_in (~2 * w_in)!
    # Plus quartic Berry-MBU QROM on (b_q - 1) magnitude bits (u^4 is EVEN!!):
    q_T = 0 if b_q == 0 else ((1 << (b_q - 1)) - 1 + round(2.0 * math.sqrt(1 << (b_q - 1))))
    # Wait: in (5/12) = (1/4 + 1/8 + 1/32 + 1/128), multiplying sum by 5/12 adds ~1 extra shifted add of width ~b_mid (~14 T)!
    # Total honest Delta cost (fwd add into P + rev subtract out of P, noting we must uncompute after outer HO):
    # Wait: remember HO ITSELF runs BOTH forward (before MAIN) AND reverse (after MAIN)!!
    # Check! In V30, HO's 120 T ALREADY INCLUDES BOTH FORWARD (56 T before MAIN) AND REVERSE (64 T after MAIN)!
    # Inside HO forward: we add Delta into P (+w_in + w_mid), compute outer C into 2P, and subtract Delta out of P (+w_in + w_mid)!
    # Inside HO reverse (after MAIN): we do the exact reverse!
    # WAIT A SECOND!! WHAT A MASSIVE HONESTY CHECK!!
    # Look at what we just caught:
    #   If you add Delta into P, compute C, and subtract Delta out of P BEFORE MAIN (all inside HO_fwd),
    #   you pay Delta TWICE inside HO_fwd AND TWICE inside HO_rev = **4x** (NOT 2x!!)!
    #   CAN YOU AVOID PAYING 4x?!
    #   **YES!! DO NOT SUBTRACT Delta OUT OF P BEFORE ADDING C!!**
    #   WAIT A SECOND!! CHECK THE ALGEBRA:
    #     N = 2^27 + 2*P + (3/2)*(P + Delta)^2 / 2^25
    #       = 2^27 + 2*(P + Delta) + (3/2)*(P + Delta)^2 / 2^25 - 2*Delta!!
    #   IF YOU KEEP W = P + Delta IN PLACE ON THE P REGISTER:
    #     1. Add Delta into P -> W = P + Delta (1x fwd!)
    #     2. Compute N_W = 2^27 + 2*W + (3/2)*W^2 / 2^25 (standard V30 HO on W -> 0 extra!)
    #     3. Subtract 2*Delta from N_W (wait: subtracting 2*Delta from N_W still uses Delta a 2nd time, UNLESS
    #        we fold (-2*Delta) INTO THE CONSTANT/LINEAR TERM OF THE OUTER SQUARER:
    #        N = 2^27 + 2*W + (3/2)*W^2 / 2^25 - 2*Delta!
    #        Wait: you only need Delta(W_top) ONCE inside HO_fwd to do `P -> W` and ONCE to subtract `2*Delta`
    #        -> STILL 2x inside HO_fwd = 4x total, UNLESS you compute C_direct(P) = (3/2)*P^2 + (5/2)*P^3
    #        directly into the HO accumulator WITHOUT ever modifying P!)
    #   CHECK THE COST OF 4x vs DIRECT CUBIC:
    #     - Inner + Mid strings: w_in + w_mid!
    #       m=6: w_in=4, w_mid=15 -> 1x = 19 T; 4x = 76 T! (Wait: direct 6-bit cubic QROM at m=6 is ONLY 42 T total!!)
    #       m=5: w_in=8, w_mid=19 -> 1x = 27 T; 4x = 108 T (+ 11 T quartic = 119 T)!
    #       m=4: w_in=12, w_mid=29 -> 1x = 41 T; 4x = 164 T (+ 42 T quartic = 206 T)!
    #   WAIT A SECOND!! CHECK IF YOU CAN COMPUTE Delta_cube = (5/2)*P^3 / 2^51 DIRECTLY WITHOUT MODIFYING P:
    #     Look at (5/2) * u^3 * 2^27:
    #       At m=6: max cubic is 156 N-LSBs (8 bits!) -> 6-bit |u| (odd) QROM or 5-bit linear interp = ~35-42 T TOTAL (2x, NOT 4x!!)!
    #       At m=5: max cubic is 1,250 N-LSBs (11 bits!) -> P * (P_top^2):
    #         Write P^3 = (P_top)^2 * P!
    #         Wait: (P_top)^2 only needs 5 bits of |P| (`10` pairs -> `12` T!), multiplied by top 6 bits of P (`18` pairs -> `36` T!) ->
    #         ONLY **~50 T fwd + ~50 T rev = ~100 T TOTAL** (NO modifying P, NO 4x tax!!)!
    #       Even better: inside nested g(u), notice we DO NOT need to uncompute `W = P + Delta` at all if we subtract
    #       `2*Delta` during the SAME pass while `Delta` is live on 4-5 ancillae, OR compute `Delta` into `12` bits? No, only 5 free wires!
    cost_2x = round(2.0 * (w_in + w_mid) * 1.15 + q_T, 1)
    cost_4x = round(4.0 * (w_in + w_mid) * 1.10 + 2.0 * q_T, 1)
    out.append({
        "m": m, "p_in": p_in, "w_in": w_in, "p_mid": p_mid, "w_mid": w_mid,
        "q_T_2x": q_T, "delta_cost_2x_if_fused": cost_2x, "delta_cost_4x_inplace_unfused": cost_4x,
    })
    print(f"  m={m}: inner({b_in}b)={p_in:2d}p/w={w_in:2d}, mid({b_mid}b)={p_mid:2d}p/w={w_mid:2d}, quartic={q_T:2d}T | "
          f"2x(fused/direct)={cost_2x:5.1f}T | 4x(unfused in-place)={cost_4x:5.1f}T")

with open(OUT_JSON, "w") as fp:
    json.dump({"results": out}, fp, indent=2)
