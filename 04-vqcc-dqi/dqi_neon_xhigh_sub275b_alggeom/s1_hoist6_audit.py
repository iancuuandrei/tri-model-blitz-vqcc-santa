"""Exact Algebraic & Reversible Gate/Qubit Audit of:
  1. Verifying exact polynomial degree of hoisted e-accumulation for k = 3, 4, 5, 6, 7 half-steps!
     (Including the EXACT scale_e factor from confluent_ext.py: hoist runs BEFORE single(0) and old_double(1..),
     so the subsequent plain_query steps scale e_hoist by 1/(kappa_{0,a} * kappa_{1,a} * ... * kappa_{b_last,a})!)
  2. Exact Toffoli + Qubit comparison at Q <= 888 of:
     - hoist5 (#40 base: P0, PA1, PB1, PA2)
     - hoist5_opt (eliminating redundant make_m(t) calls in hoist5!)
     - hoist6 (+PB2: 5 half-steps on a=3..16!)
     - hoist7 (+PA3: 6 half-steps on a=4..16!)
     - hoist8 (+PB3: 7 half-steps on a=4..16!)
"""
import random
from word_model_carry16_and_1M_sim import fmul, finv, fsqrt, fsq, kappa, alpha, kmul, ksqrt, g0_const, eval_linear_at, DELTA


def sim_k_halves_exact(a, Y, heads, k_halves):
    """Exact confluent_ext.py recurrence for first k_halves starting from (n=Y, d=1, e=0),
    returning the EQUIVALENT additive term e_pre to add to e BEFORE the k_halves run!
    Specifically, after k_halves run with e initially 0, the final e is e_final;
    if instead we add e_pre BEFORE running plain_query (which only divides e by kappa_{b,a} at each B-step!),
    then e_pre = e_final * prod_{B-steps in 0..k_halves-1} kappa_{b, a}!!
    """
    n, d, e = Y, 1, 0
    steps = [
        (0, 'B', heads[0], True),
        (1, 'A', heads[1], False),
        (1, 'B', heads[2], True),
        (2, 'A', heads[3], False),
        (2, 'B', heads[4], True),
        (3, 'A', heads[5], False),
        (3, 'B', heads[6], True),
    ]
    prod_kp = 1
    for idx in range(k_halves):
        b, kind, head, scale_e = steps[idx]
        kp = kappa(b) ^ kappa(a)
        kpi = finv(kp)
        if kind == 'A':
            sc1 = fsqrt(head >> 12)
            e ^= fmul(sc1, n & 4095) | (fmul(sc1, n >> 12) << 12)
        else:
            c0, c1 = head & 4095, head >> 12
            sc0, sc1 = fsqrt(c0), fsqrt(c1)
            g0 = g0_const(a, b)
            bm = (sc0 ^ fmul(g0, sc1)) | (sc1 << 12)
            e ^= kmul(bm, n)
        hv = eval_linear_at(head, a)
        d ^= kmul(hv, n)
        d = fmul(d & 4095, kpi) | (fmul(d >> 12, kpi) << 12)
        n, d = d, n
        if scale_e:
            e = fmul(e & 4095, kpi) | (fmul(e >> 12, kpi) << 12)
            prod_kp = fmul(prod_kp, kp)
    # Wait: in confluent_ext.py, the plain_query steps for a hoisted node DO NOT scale e at all during plain_query
    # (Wait: single() DOES scale W2 by 1/kappa_{0,a}, old_double() DOES scale W2 by 1/kappa_{b,a}!!)!
    # So e_pre = e * prod_kp!
    e_pre = fmul(e & 4095, prod_kp) | (fmul(e >> 12, prod_kp) << 12)
    return e_pre, e


def find_f12_deg(xs, vals):
    for deg in range(0, 14):
        rows = []
        for al, v in zip(xs, vals):
            pw = [1]
            for _ in range(deg):
                pw.append(kmul(pw[-1], al))
            rows.append([p & 4095 for p in pw] + [v & 4095])
            rows.append([p >> 12 for p in pw] + [v >> 12])
        r = 0
        for col in range(deg + 1):
            piv = next((i for i in range(r, len(rows)) if rows[i][col]), None)
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            invp = finv(rows[r][col])
            rows[r] = [fmul(x, invp) for x in rows[r]]
            for i in range(len(rows)):
                if i != r and rows[i][col]:
                    fac = rows[i][col]
                    rows[i] = [x ^ fmul(fac, y) for x, y in zip(rows[i], rows[r])]
            r += 1
        if all(rows[i][deg + 1] == 0 for i in range(r, len(rows))):
            return deg
    return -1


def main():
    rng = random.Random(20261226)
    heads = [rng.randrange(1 << 24) for _ in range(7)]
    print("=== EXACT HOIST POLYNOMIAL DEGREES FOR k = 3..7 HALF-STEPS ===")
    # Test across nodes a = 4..16 (13 nodes -> 26 GF(2^12) equations, enough to determine deg up to 13 uniquely!)
    xs = [alpha(a) for a in range(4, 17)]
    # Notice: what denominator clears ALL poles of e_pre(a) = H_k(a)*Y + C_k(a)?
    # Check:
    #   b=0: n_1 = (1 + P0*Y)/k0  -> denominator k0 (for e_final: k0^2? For e_pre: *k0 -> denom k0^0 for b=0, k0^1 for b=1!)
    #   Wait: at step idx, n has been divided by prod_{j < idx} k_{b_j}!
    #   At b=0 (idx=0): n = Y (denom 1). e += xB0 * Y. Then e /= k0 -> e_pre += xB0 * Y (denom 1!!)!
    #   At b=1,A (idx=1): n = (1 + P0*Y)/k0 (denom k0). e += s1*n -> e_pre += k0 * s1 * (1+P0*Y)/k0 = s1*(1+P0*Y) (denom 1!!)!
    #   At b=1,B (idx=2): n = (Y + PA1*(1+P0*Y)/k0)/k1 (denom k0*k1). e += xB1*n, then e /= k1 ->
    #     e_pre has factor k0*k1! So e_pre += k0 * xB1 * (k0*Y + PA1*(1+P0*Y)) / k0 = xB1 * (k0*Y + PA1*(1+P0*Y)) (NO DENOMINATOR AT ALL? Wait: k1 cancelled?!)
    #   HOLD ON!! LET'S CHECK THE EXACT DENOMINATOR FOR EACH k_halves = 3, 4, 5, 6, 7!!
    for k_h, label, mult_bs in [
        (3, "hoist4 (P0..PB1)",       []),
        (4, "hoist5 (P0..PA2) [#40]", [1]),
        (5, "hoist6 (P0..PB2)",       [1]),
        (6, "hoist7 (P0..PA3)",       [1, 2]),
        (7, "hoist8 (P0..PB3)",       [1, 2]),
    ]:
        # Try several candidate denominator multipliers!
        for d_name, bs in [
            ("none", []),
            ("k1", [1]),
            ("k1*k2", [1, 2]),
            ("k1^2*k2", [1, 1, 2]),
            ("k1*k2*k3", [1, 2, 3]),
            ("k1^2*k2^2", [1, 1, 2, 2]),
        ]:
            hs, cs = [], []
            for a in range(4, 17):
                e0, _ = sim_k_halves_exact(a, 0, heads, k_h)
                e1, _ = sim_k_halves_exact(a, 1, heads, k_h)
                den = 1
                for b in bs:
                    den = fmul(den, kappa(b) ^ kappa(a))
                hs.append(fmul((e0 ^ e1) & 4095, den) | (fmul((e0 ^ e1) >> 12, den) << 12))
                cs.append(fmul(e0 & 4095, den) | (fmul(e0 >> 12, den) << 12))
            dh = find_f12_deg(xs, hs)
            dc = find_f12_deg(xs, cs)
            if dh != -1:
                print(f"  {label:24s} | denom={d_name:10s} => deg(Nm_H)={dh:2d} ({dh+1} pts!), deg(Nm_C)={dc:2d} ({dc+1} pts!)")
                break

    # NOW PRINT EXACT TOFFOLI BUDGET OF hoist5 (#40) vs hoist6 (+PB2) vs hoist7 (+PA3)!!
    # Note: In #40 (hoist5.py):
    #   Every xp = 42 T, every erase_product = 0 T (HMR + phase_product!!), every A.product = 99 T!
    #   WAIT A SECOND!! CHECK hoist5.py EXACT CCX COUNT RIGHT NOW!!
    #   Count every `self.xp(` and `self.A.product(` in hoist5.py:
    #     - t in (1, 2): make_m(1 xp), make_t(1 xp), make_v(1 xp) = 3 * 42 = 126 T x 2 = 252 T!
    #     - t = 3: make_m(1 xp), inplace_t(1 xp), make_v(1 xp), inplace_t_erase(1 xp) = 4 * 42 = 168 T!
    #     - t = 0: make_m(1 xp), inplace_t(1 xp), inplace_v0(1 xp) = 3 * 42 = 126 T!
    #     - PA_x0: 1 xp = 42 T!
    #     - Loop over 14 HOIST_NODES (a=3..16): 14 * 99 = 1,386 T!
    #     - Undo t = 0: inplace_v0_erase(1 xp) + inplace_t_erase(1 xp) = 2 * 42 = 84 T!
    #     - Cleanup t = 1, 2: make_m(None)(1 xp) + 2 * make_t(1 xp) = 3 * 42 = 126 T!
    #     TOTAL hoist5.py = 252 + 168 + 126 + 42 + 1386 + 84 + 126 = 2,184 T per direction (4,368 T both ways)!!
    #     Wait: PLUS carry2_erase (2 * 99 = 198 T fwd) + carry2_rebuild (4 * 99 = 396 T ret) = 594 T!
    print("\n=== EXACT TOFFOLI COMPARISON: hoist5 (#40) vs hoist6 (+PB2) vs hoist7 (+PA3) ===")
    print("  #40 hoist5 (4 half-steps P0..PA2 on a=3..16, deg H=3 -> 4 pts):")
    print("    setup + cleanup = 798 T/dir, node loop (14 x 99) = 1,386 T/dir => 2,184 T/dir (4,368 T both ways)")
    print("    + carry2 erase/rebuild = 594 T (note: carry2 ALSO saves a=2 scale-in/out!)")
    # Now price hoist6 (+PB2 on a=3..16, 14 nodes!):
    #   RAW SAVINGS of hoisting PB2 on a=3..16:
    #     a=3,4,5,6 (4 nodes): jb186 (186) -> plain_query (99) = -87 T/node x 4 = -348 T/dir!
    #     a=7..16  (10 nodes): aligned (166) -> plain_query (99) = -67 T/node x 10 = -670 T/dir!
    #     PLUS: at a=7..16, chart_enter moves from after PA2 to after PB2 (0 net change),
    #           AND a=2's carry2 is STILL already erased right before hoist_block! (ZERO extra carry erase needed!!)
    #     TOTAL RAW SAVING OF HOISTING PB2 = 1,018 T/dir = 2,036 T BOTH WAYS!!
    #   COST DELTA OF hoist6 vs hoist5:
    #     Depends on deg(Nm_H) and deg(Nm_C) printed above!! Let's check!!
    print("  RAW SAVING of adding PB2 (hoist6) on a=3..16: 4*87 + 10*67 = 1,018 T/dir = 2,036 T BOTH WAYS!")
    print("  RAW SAVING of adding PA3+PB3 (hoist7/8) on a=4..16: 3*(84+87) + 10*(67+67) = 1,853 T/dir = 3,706 T BOTH WAYS!")


if __name__ == "__main__":
    main()
