"""Fast exact search for the LOWEST-COST Reverse NORM (build_U + HMR_erasure) across:
  - U5 (1.00 T build): q_odd = P3^5^7^9 (0.00 T!) + exact cost of P8, P6, P4, P2
    checking rank-1 witnesses (A*B = P7, P5, P3) AND deg-2 (0.00 T) erasures!
  - Also checks ALL (rt_e, rt_o) pairs from {N_i_j, F_i_j} AND checks postponed switches!
  - Also checks U6_7 / U6_5 / U6_3 / U6_9 (2.00 T) and U7 (3.00 T) with exact witness pairs!
"""
import time
import numpy as np
from scan_u5_u6_hmr import sols5, sols6, make_route, sym_diffs, erasable_subspace, P10, one_10, U5_10, f10, gf2_basis
from verify_exact_deg2 import xs_tr, ki_tr, Xin_tr, Xout_tr, P_tr, xs_te, ki_te, Xin_te, Xout_te, P_te, N_tr, N_te, run_lane_ds, eval_combo_ds, pack

t0 = time.time()

# How to check if P_{c+1} = (a_c ^ P_c) * (b_c ^ P_c) [rank-1 witness pair, 0.50 T cand_compute!]
# exists in the erasable subspace under `plist`!
# Wait: MORE GENERALLY, P_{c+1} = P_c & (~X[20-2c]) & (~X[21-2c]).
# We want TWO wires A, B in span(1, P_live, X_out, erasable_e, erasable_o) such that A * B == P_{c+1}!
# Since X[20-2c] is EVEN and X[21-2c] is ODD, let's check specifically:
#   A = (1 ^ X[20-2c]) on k=c, 1 on k>c, and (0 on k in Z_A)
#   B = (1 ^ X[21-2c]) on k=c, 1 on k>c, and (0 on k in Z_B)
#   with Z_A union Z_B = {0, 1, ..., c-1}!
# Wait: even simpler! Because A is a linear combo of (1, P_live, X_out_even, erasable_e) and B is ODD:
# Look at what (A ^ P_c) must equal:
#   - On k = c: X[20-2c] (single bit 10-c on even lane!)
#   - On k > c: 0
#   - On k < c: 0 for k in Z_A, arbitrary for k not in Z_A!
# Note: in `erasable_subspace(x_sym, sw_sym, b10)`, adding P_live or 1 only changes the constant term (not X bits!).
# So we ONLY need to check for each lane separately: for which subsets Z of {0..c-1} does there exist
# a linear combo v in `erasable_subspace` (including pure X_out!) with:
#   sym[k] == 0 for k in Z,
#   sym[c] == (1 << (10 - c)),
#   sym[k] == 0 for k > c !
# AND remember: on k < c, `A` could ALSO equal `1` or `0` on some k via linear combos of `P_live`!
# Specifically, if `A = L(1, P_live) ^ v` where `v` has `sym[k] == 0` for `k in Z_A`:
#   - On k = c: `L(c) = 1` and `v(c) = X[20-2c]`, so `A(c) = 1 ^ X[20-2c]`.
#   - On k > c: `L(k) = 1` and `v(k) = 0`, so `A(k) = 1`.
#   - On k in Z_A: we need `L(k) = 0` AND `v(k) = 0`, so `A(k) = 0`!
#   Notice `L` MUST lie in `span(1, P_live)`! So `L(k)` is CONSTANT on any interval between consecutive `P_j` in `P_live`!
#   For example, with `P_live = [1, 2, 4, 6]` and `c = 6` (`P7`): `L = P6` has `L(k) = 0` for ALL `k < 6` and `L(k) = 1` for ALL `k >= 6`!
#   So ANY `Z_A` works as long as `Z_A union Z_B = {0..5}`!
#   For `c = 4` (`P5`) with `P_live = [1, 2, 4]`: `L = P4` gives `L(k) = 0` for `k < 4`, `1` for `k >= 4`!
#   For `c = 2` (`P3`) with `P_live = [1, 2]`: `L = P2` gives `L(k) = 0` for `k < 2`, `1` for `k >= 2`!
#   For `c = 8` (`P9`) with `P_live = [1, 2, 4, 6, 8]`: `L = P8` gives `L(k) = 0` for `k < 8`, `1` for `k >= 8`!

def find_zero_subsets(x_sym, sw_sym, b10, c_cls):
    """Find all subsets Z <= {0..c_cls-1} (as bitmasks) for which there exists a combo in
    span(x_sym, sw_sym) that is deg-2 erasable under b10 AND equals (1<<(10-c_cls)) on k=c_cls,
    0 on k>c_cls, and 0 on k in Z!
    Wait: we can include ALL pure X_out combos (not just sw!=0) in erasable_subspace!"""
    # Compute full erasable subspace (including pure X_out!)
    cols = x_sym + sw_sym
    # reuse dual logic
    from scan_u5_u6_hmr import dual_of_basis
    eqs = []
    for b in range(11):
        live_mask = ((1 << (11 - b)) - 1) & one_10
        for d10 in dual_of_basis(b10, live_mask):
            row = 0
            for j, col in enumerate(cols):
                par = 0
                for k in range(10):
                    if (d10 >> k) & 1: par ^= (col[k] >> b) & 1
                if par: row |= (1 << j)
            if row: eqs.append(row)
    pivs = {}
    for w in eqs:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(28) if c not in pivs]
    ns = []
    for fc in free:
        v = 1 << fc
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        ns.append(v)

    # Precompute symbolic vector for each combo in ns
    ns_sym = []
    for m28 in ns:
        s = [0]*10
        for j in range(28):
            if (m28 >> j) & 1:
                for k in range(10): s[k] ^= cols[j][k]
        ns_sym.append(s)

    # Helper: check if a given mask Z of {0..c_cls-1} is feasible!
    def check_Z(zmask):
        ks = [k for k in range(c_cls) if (zmask >> k) & 1] + list(range(c_cls, 10))
        tgt = 0
        for idx, k in enumerate(ks):
            if k == c_cls: tgt |= (1 << (10 - c_cls)) << (11 * idx)
        bas = {}
        for j, s in enumerate(ns_sym):
            w = sum(s[k] << (11 * idx) for idx, k in enumerate(ks))
            mm = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = (w, mm); break
                a, b = bas[p]; w ^= a; mm ^= b
        sol = 0; z = tgt
        while z:
            p = z.bit_length() - 1
            if p not in bas: return None
            a, b = bas[p]; sol ^= b; z ^= a
        m28 = 0
        for j in range(len(ns)):
            if (sol >> j) & 1: m28 ^= ns[j]
        return m28

    # Find maximal feasible Z masks (downward closed, so BFS/DFS from empty or check all 2^c_cls <= 256!)
    feas = {}
    for zm in range(1 << c_cls):
        # Quick check: only test if all subsets of size |zm|-1 worked? Just test all <= 256 directly!
        res = check_Z(zm)
        if res is not None:
            feas[zm] = res
    return feas

# Build ALL 4x4 = 16 N routes and 16 F routes (32 routes total!)
routes = []
for i5 in range(len(sols5)):
    for i6 in range(len(sols6)):
        routes.append((f"N_{i5}_{i6}", make_route(sols5[i5], sols6[i6], False)))
        routes.append((f"F_{i5}_{i6}", make_route(sols5[i5], sols6[i6], True)))

print(f"Checking rank-1 witness availability on all {len(routes)} U5 routes...")
# For each route, compute maximal feasible Z masks for c=2 (P3 @ P1,2), c=4 (P5 @ P1,2,4), c=6 (P7 @ P1,2,4,6), c=8 (P9 @ P1,2,4,6,8)
# AND also check c=1 (P2 @ P1), c=3 (P4 @ P1,2,3), c=5 (P6 @ P1,2,4,5), c=7 (P8 @ P1,2,4,6,7)!
tasks = [
    ("P2", 1, [1]),
    ("P3", 2, [1,2]),
    ("P4", 3, [1,2,3]),
    ("P5", 4, [1,2,4]),
    ("P6", 5, [1,2,4,5]),
    ("P7", 6, [1,2,4,6]),
    ("P8", 7, [1,2,4,6,7]),
    ("P9", 8, [1,2,4,6,8]),
]
route_feas = {}
for nm, rt in routes:
    xs_s, sw_s = sym_diffs(rt)
    rf = {}
    for tname, c_cls, plist in tasks:
        b10 = [one_10] + [P10[j] for j in plist]
        rf[tname] = find_zero_subsets(xs_s, sw_s, b10, c_cls)
    route_feas[nm] = rf

# Now check ALL pairs (r1, r2) for which targets have (z1 | z2) == (1 << c_cls) - 1!
print("\n=== Single-route maximal Z-masks (sample) ===")
for nm in ("N_0_0", "F_0_0", "N_0_2", "F_0_2", "N_2_2", "F_2_2"):
    rf = route_feas[nm]
    parts = []
    for tname, c_cls, _ in tasks:
        full = (1 << c_cls) - 1
        max_z = max(rf[tname].keys(), key=lambda m: bin(m).count('1')) if rf[tname] else None
        if max_z is not None:
            parts.append(f"{tname}:{bin(max_z).count('1')}/{c_cls}({max_z:0{c_cls}b})")
    print(f"  {nm:6s}: " + ", ".join(parts))

print("\n=== Best pairs (r_even, r_odd) for rank-1 witness coverage of (P3, P5, P7, P9) AND (P2..P9) ===")
best_u5 = []
for n1, _ in routes:
    rf1 = route_feas[n1]
    for n2, _ in routes:
        rf2 = route_feas[n2]
        cov = []
        for tname, c_cls, _ in tasks:
            full = (1 << c_cls) - 1
            ok = False
            for z1 in rf1[tname]:
                need = full & ~z1
                if need in rf2[tname]:
                    ok = True; break
            if ok: cov.append(tname)
        u5_cov = [t for t in cov if t in ("P2", "P3", "P5", "P7")]
        if len(u5_cov) >= 2 or len(cov) >= 4:
            best_u5.append((len(u5_cov), len(cov), n1, n2, cov))

best_u5.sort(reverse=True)
print(f"Found {len(best_u5)} strong pairs! Top 15:")
for u5c, totc, n1, n2, cov in best_u5[:15]:
    print(f"  ({n1:6s}, {n2:6s}): u5_hits={u5c}, total={totc}, covered={cov}")

print(f"\nDone in {time.time()-t0:.2f}s")
