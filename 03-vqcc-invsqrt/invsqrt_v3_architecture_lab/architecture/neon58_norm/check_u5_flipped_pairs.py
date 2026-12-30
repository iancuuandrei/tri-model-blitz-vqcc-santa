"""Check rt_F (flipped U5) on BOTH lanes AND check U6 (2-product, -1.0 T vs fusion36!) erasable subspaces!"""
import numpy as np
from solve_u5_exact_erasure import (
    N, xs, k_inv, X_bits, X_out, P_bits, f0, mask_of, rt_N, rt_F,
    sym_diffs, run_lane, P10, f0_10, one_10, erasable_subspace, eval_combo, is_deg2
)

# Use rt_F on EVEN lane too (and test different L5/L6 U5 sols on even vs odd)!
from search_u5_records import sols5, sols6, make_route

Xe = [X_out[2*i] for i in range(11)]
Xo = [X_out[2*i+1] for i in range(11)]
X_list = [X_out[b] for b in range(22)]

b_qodd = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]
b_u6_7 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[7], P10[8]]
b_u6_9 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8], P10[9]]
b_u6_f0 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8], f0_10]

# Test ALL flipped routes F_{i}_{j} for erasable_subspace dim and deg-2 solvability!
f_routes = []
for i in range(min(4, len(sols5))):
    for j in range(min(4, len(sols6))):
        rt = make_route(sols5[i], sols6[j], flip=True)
        xs_s, sw_s = sym_diffs(rt)
        ne = erasable_subspace(xs_s, sw_s, b_qodd)
        f_routes.append((len(ne), f"F_{i}_{j}", rt, xs_s, sw_s, ne))
f_routes.sort(reverse=True, key=lambda z: z[0])
print("Top flipped U5 routes by erasable_subspace dim (under P1,2,4,6,8):", [(z[1], z[0]) for z in f_routes[:6]])

# Test pairing the top flipped route on even lane with another flipped route on odd lane!
for idx_e in range(min(3, len(f_routes))):
    for idx_o in range(idx_e, min(4, len(f_routes))):
        _, ne_nm, rtE, ex_s, es_s, ne_m = f_routes[idx_e]
        _, no_nm, rtO, ox_s, os_s, no_m = f_routes[idx_o]
        ed = run_lane(rtE, 0)
        od = run_lane(rtO, 1)
        ve = [eval_combo(Xe, ed, m) for m in ne_m]
        vo = [eval_combo(Xo, od, m) for m in no_m]
        base = [P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + ve + vo
        hits = [nm for nm, tv in [
            ("P9", P_bits[9]), ("P7", P_bits[7]), ("P5", P_bits[5]),
            ("P3", P_bits[3]), ("q_odd", P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9])
        ] if is_deg2(base, tv)]
        # Also check under b_u6_7 (when P7 is a wire -> U6 = f12, f012 = 2 T!)
        ne7 = erasable_subspace(ex_s, es_s, b_u6_7)
        no7 = erasable_subspace(ox_s, os_s, b_u6_7)
        base7 = [P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[7], P_bits[8]] + X_list + [eval_combo(Xe, ed, m) for m in ne7] + [eval_combo(Xo, od, m) for m in no7]
        hits7 = [nm for nm, tv in [("P9", P_bits[9]), ("P8", P_bits[8]), ("P5", P_bits[5]), ("P3", P_bits[3]), ("P3^5^9", P_bits[3]^P_bits[5]^P_bits[9])] if is_deg2(base7, tv)]
        # Also check P8 after P8 erased (under P1,2,4,6,7)
        ne8 = erasable_subspace(ex_s, es_s, [one_10, P10[1], P10[2], P10[4], P10[6], P10[7]])
        no8 = erasable_subspace(ox_s, os_s, [one_10, P10[1], P10[2], P10[4], P10[6], P10[7]])
        p8_ok = is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[7]] + X_list + [eval_combo(Xe, ed, m) for m in ne8] + [eval_combo(Xo, od, m) for m in no8], P_bits[8])
        # Also check P7 under P1,2,4,6
        ne7b = erasable_subspace(ex_s, es_s, [one_10, P10[1], P10[2], P10[4], P10[6]])
        no7b = erasable_subspace(ox_s, os_s, [one_10, P10[1], P10[2], P10[4], P10[6]])
        p7_ok = is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6]] + X_list + [eval_combo(Xe, ed, m) for m in ne7b] + [eval_combo(Xo, od, m) for m in no7b], P_bits[7])
        print(f"  ({ne_nm}, {no_nm}) [{len(ne_m)}e+{len(no_m)}o]: U5_hits={hits} | U6_7_hits={hits7} | P8@no8={p8_ok} P7@no7={p7_ok}")
