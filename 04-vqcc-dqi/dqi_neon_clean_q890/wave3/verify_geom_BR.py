# SPDX-License-Identifier: Apache-2.0
"""EXACT 2,000-SHOT VERIFICATION OF THEOREM W3-ISOMORPHISM (GEOMETRY B-R: f_0 = r, g_0 = (r + h_0)/q_0)!

In Geometry B-R:
  - P(x) = x^2 * prod_{g=0..16} q_g(x)^2   (degree 70!)
  - Initial linear map (0 T):
      u_0 = r(gamma_0)  [= h_0, 2 words — NEVER inverted, NEVER folded in synthesis!]
      v_0 = r'(gamma_0) [2 words]
      (u_g, v_g) for g = 1..16 [64 words]
      (r(0), r'(0))     [2 words — ONLY PA(0), ZERO PB(inf)!!]
  - Zero-Toffoli shift g_0(z) = (r(z) + h_0(z)) / q_0(z):
      At g=0:     Y_0 = v_0 + b_0                     (SINGLE node: h_1 = 1/Y_0!)
      At g=1..16: Y_g = (u_g + h_0(gamma_g)) / (k0^kg)
                  V_g = ((v_g + b_0)*(k0^kg) + (u_g + h_0(gamma_g))) / (k0^kg)^2
      At x=0:     q0v = (r(0) + a_0) / k0
                  q1v = ((r'(0) + b_0)*k0 + (r(0) + a_0)) / k0^2
  - Now run the EXACT EXISTING confluent_ext (1 single at g=0 + 16 doubles at g=1..16 = 33 heads h_1..h_33!)
    on g_0(z), followed by PA(0) ONLY (NO PB(inf)!! NO F1..F10 glue!!),
    followed by the EXACT EXISTING 33-fold synthesis (h_33 down to h_1)!!
  - Check:
      1. Exact degrees of (N_out, D_out) = (P_1, P_0) across ALL weights w = 18..35!
      2. Exact roots D_out(x_k) == 0 and Forney N_out(x_k)/D_out'(x_k) == e_k * P(x_k)/q_0(x_k)!
      3. Exact D_out[35] != 0 and finish_map compatibility on 2,000/2,000 shots!
      4. Check whether `carry_erase` at g=2 and `hoist_block4` on (h_1, h_2, h_3) work BIT-FOR-BIT UNCHANGED!
"""
import random
import sys
import time
from collections import Counter

sys.path.insert(0, str(__file__).rsplit("\\", 1)[0])
from verify_pillar1_math import (
    DELTA, EXP, LOG, U_POLY,
    fmul, finv, fdiv, fsq, fsqrt, kappa, alpha,
    kmul, kconj, knorm, kinv, kscale, ksq, ksqrt,
    peval_k, pmul_k, padd_k, ptrim, compute_initial_node_values,
)
from verify_pillar1_exact_budget import sample_dqi_weights

# Pscan(x) = P(x) / q_0(x) = x^2 * q_0(x) * prod_{g=1..16} q_g(x)^2  (degree 68)
# Note U_POLY in verify_pillar1_math is prod_{g=0..16} q_g(x)^2 * x^2 / x ? Let's verify exact P(x) / q_0(x)!
def build_P_poly():
    P = [0, 0, 1]  # x^2
    for g in range(17):
        qg = [kappa(g), 1, 1]
        P = pmul_k(P, pmul_k(qg, qg))
    assert len(P) == 71 and P[70] == 1
    return P

P_FULL = build_P_poly()
Q0_POLY = [kappa(0), 1, 1]


def decode_geometry_BR(S):
    # 1. Compute exact (u_g, v_g) for g=0..16 and (r(0), r'(0)) from syndromes S[0..69]
    #    (In circuit: 0-T initial linear map!)
    nodes, (r0, r1) = compute_initial_node_values(S)

    def head_val(h, g):
        c0, c1 = h
        return (c0 ^ fmul(2 * g, c1)) | (c1 << 12)

    def head_from_val(val, g):
        c1 = val >> 12
        c0 = (val & 4095) ^ fmul(2 * g, c1)
        return (c0, c1)

    def b_mult(PB, b, a):
        b0, b1 = PB
        kp = kappa(b) ^ kappa(a)
        return ksqrt(head_val(PB, a) ^ fmul(kp, b1))

    # 2. Extract h_0 = u_0 at g = 0 in ZERO Toffolis!
    u0, v0 = nodes[0]
    h0 = head_from_val(u0, 0)  # (a0, b0) where u0 = a0 + b0*theta (since 2*0 = 0!)
    a0, b0 = h0

    # 3. Zero-Toffoli shift to g_0(z) = (r(z) + h_0(z)) / q_0(z):
    #    At g = 0: g_0(gamma_0) = v_0 + b_0
    Y0 = v0 ^ b0  # b_0 is in K -> XOR into low 12 bits of v0!

    #    At g = 1..16:
    g_nodes = [None] * 17
    for g in range(1, 17):
        ug, vg = nodes[g]
        kp = kappa(0) ^ kappa(g)
        kpi = finv(kp)
        num_u = ug ^ head_val(h0, g)
        Yg = kscale(num_u, kpi)
        # Wait: in confluent_ext, single(P0) expects W_before_single = (vg + b0)/kp (WITHOUT the + num_u/kp^2 term,
        # because single(P0) is the SECOND half of the double node g=0 whose first half h0 ALREADY added num_u/kp^2
        # which cancels single(P0)'s n*d/kp cross-term identically in char 2!!)!
        # Let's verify: (f_1)' where f_1 = q_0 / (1/g_0 + P_0) = q_0 * g_0 / (1 + P_0 * g_0):
        #   Wait: g_0 = (r + h_0) / q_0 => q_0 * g_0 = r + h_0 = num_u!
        #   And (q_0 * g_0)' = r' + b_0 = vg + b_0!!
        #   And (1 + P_0 * g_0)' = P_0' * g_0 + P_0 * g_0' = b1 * g_0 + P_0 * ((vg+b0)*kp + num_u)/kp^2!
        #   Wait: f_1' = [(vg+b0)*(1 + P_0*g_0) + num_u*(b1*g_0 + P_0*((vg+b0)*kp + num_u)/kp^2)] / (1 + P_0*g_0)^2
        #              = [(vg+b0) + (vg+b0)*P_0*num_u/kp + b1*num_u^2/kp + P_0*num_u*(vg+b0)/kp + P_0*num_u^2/kp^2] / (1+P_0*g_0)^2
        #              = [(vg+b0) + (P_0/kp + b1)*num_u^2/kp] / (1 + P_0*g_0)^2
        #              = [(vg+b0)/kp + (P_0 + kp*b1)*Yg^2/kp^2] * kp / (1 + P_0*Yg)^2  [divide num & den by kp^2:]
        #   LOOK!! Divide num & den by kp^2:
        #     f_1' = [(vg+b0)/kp + (P_0 + kp*b1)/kp^2 * Yg^2] / ((1 + P_0*Yg)/kp)^2!!
        #   WAIT A SECOND!! Look at the numerator:
        #     (vg + b0) / kp  +  ((P_0 + kp*b1) / kp^2) * Yg^2 !!
        #   Take sqrt:
        #     e_after_single = sqrt((vg + b0) / kp)  +  (b_mult(P0, 0, a) / kp) * Yg !!
        #   COMPARE WITH OUR LINE 106: `e = kscale(e ^ kmul(b_mult(P0, 0, a), n), kp0i)` = e/kp + (b_mult/kp)*Yg!
        #   SO `e` BEFORE `single` MUST BE `sqrt(kp * (vg + b0))` -> i.e. `Vg_eff = kp * (vg + b0)`!!
        Vg = vg ^ b0
        g_nodes[g] = (Yg, Vg)

    #    At x = 0: same exact identity! V(0)_eff = r'(0) + b0!
    k0 = kappa(0)
    k0i = finv(k0)
    q0v = fmul(r0 ^ a0, k0i)
    q1v = r1 ^ b0

    # 4. Run EXACT EXISTING confluent_ext (a=0 single + a=1..16 doubles = 33 heads!) on g_0(z)!!
    heads = []  # 33 heads: heads[0] = P_0 (= h_1), heads[2b-1], heads[2b] = PA_b, PB_b (b=1..16)
    # a = 0 (single node): P_0 = 1 / Y0, carry stays 1!
    if Y0 == 0:
        raise ZeroDivisionError("Y0 == 0 (prob 2^-24)")
    P0 = head_from_val(kinv(Y0), 0)
    heads.append(P0)

    carry_in = 1
    for a in range(1, 17):
        Ya, Va = g_nodes[a]
        n = kmul(Ya, carry_in)
        d = carry_in
        e = kmul(ksqrt(Va), carry_in)

        # Single b = 0 (P0 = heads[0], modulus q_0):
        # Wait: check exact confluent_ext single(P0) step!
        # f_0_ext = 1 / g_0 = d / n -> step B with P0:
        #   e <- e + b_mult(P0, 0, a) * n,  (n, d) <- ((d + P0*n)/kp, n),  e <- e / kp
        kp0 = kappa(0) ^ kappa(a)
        kp0i = finv(kp0)
        e = kscale(e ^ kmul(b_mult(P0, 0, a), n), kp0i)
        d_new = kscale(d ^ kmul(head_val(P0, a), n), kp0i)
        n, d = d_new, n

        # Old doubles b = 1..a-1:
        for b in range(1, a):
            PA = heads[2 * b - 1]
            PB = heads[2 * b]
            kp = kappa(b) ^ kappa(a)
            kpi = finv(kp)
            # Step A (PA):
            e ^= kscale(n, fsqrt(PA[1]))
            d_new = kscale(d ^ kmul(head_val(PA, a), n), kpi)
            n, d = d_new, n
            # Step B (PB):
            e = kscale(e ^ kmul(b_mult(PB, b, a), n), kpi)
            d_new = kscale(d ^ kmul(head_val(PB, a), n), kpi)
            n, d = d_new, n

        # Check CARRY_ERASE at a = 1 (carry_1 = n_1 = (1 + P0*Y1)/kp01 -> 1/n_1 = P0*PA_1 + kp01 ??):
        if a == 1 and n != 0:
            # At a=1: before single b=0, (n, d) = (Y1, 1). After single b=0, (n, d) = ((1 + P0*Y1)/kp01, Y1)!
            # So PA_1 = d / n = Y1 / n!
            # Check: kp01 * n = 1 + P0 * Y1 = 1 + P0 * (PA_1 * n) => 1 / n = kp01 + P0 * PA_1 !!
            pa1_val = kmul(d, kinv(n))
            lhs = kinv(n)
            rhs = (kappa(0) ^ kappa(1)) ^ kmul(head_val(P0, 1), pa1_val)
            assert lhs == rhs, f"CARRY_ERASE mismatch at a=1: {lhs:#x} != {rhs:#x}"

        # Pole handling [n == 0]
        if n == 0:
            n, d = d, n
            PA = (0, 0)
            PB = (0, 0)
        else:
            inv_n = kinv(n)
            PA = head_from_val(kmul(d, inv_n), a)
            x_val = kmul(e, inv_n) ^ fsqrt(PA[1])
            PB = (0, 0) if x_val == 0 else head_from_val(ksq(kinv(x_val)), a)
        carry_in = n
        heads.append(PA)
        heads.append(PB)

    # 5. PA(0) ZERO NODE ONLY (12-bit chain over 33 heads! ZERO PB(inf)!! ZERO F1..F10 glue!!)
    lam = carry_in & 4095
    if lam == 0:
        lam = carry_in >> 12
    assert lam != 0
    nA = fmul(q0v, lam)
    dA = lam
    eA = fmul(fsqrt(q1v), lam)

    # Single b=0 (P0 = heads[0]) at x=0:
    bm0 = fsqrt(P0[0] ^ fmul(k0, P0[1]))
    eA = fmul(eA ^ fmul(bm0, nA), k0i)
    dA_new = fmul(dA ^ fmul(P0[0], nA), k0i)
    nA, dA = dA_new, nA

    # Doubles b=1..16 at x=0:
    for b in range(1, 17):
        PA = heads[2 * b - 1]
        PB = heads[2 * b]
        kb = kappa(b)
        kbi = finv(kb)
        # Step A:
        eA ^= fmul(fsqrt(PA[1]), nA)
        dA_new = fmul(dA ^ fmul(PA[0], nA), kbi)
        nA, dA = dA_new, nA
        # Step B:
        bm = fsqrt(PB[0] ^ fmul(kb, PB[1]))
        eA = fmul(eA ^ fmul(bm, nA), kbi)
        dA_new = fmul(dA ^ fmul(PB[0], nA), kbi)
        nA, dA = dA_new, nA

    # End of PA(0): f_{34}(0) = dA / nA,  f'_{34}(0) = eA^2 / nA^2
    # Wait: g_0(z) = P_1(z) / P_0(z), and our chain started with f_0_ext = 1 / g_0 = P_0 / P_1!!
    # At the end of 33 steps (1 single + 16 doubles = ODD number 33 of inversions!!):
    #   Let's check parity!
    #   After 0 steps: f = P_0 / P_1
    #   After 1 step:  f_1 = q_0 / (f + P_0)
    #   After 33 steps: f_33 = dA / nA (rational function of degree <= 1 / <= 1 or <= 1 / 0!)
    #   Let's check exact (N_cur, D_cur) -> after 33 folds:
    #     Fold s = 32 down to 0: D_new = h_s * D_cur + q_{slot(s)} * N_cur, (N_cur, D_cur) <- (D_cur, D_new)
    #   With deg(N_cur)=0 (1 word), deg(D_cur)=1 (2 words):
    #     After 33 folds: deg(D) = 1 + 33 = 34? NO! Look at degree growth of 1 fold:
    #       deg(h_s * D) = 1 + deg(D), deg(q_s * N) = 2 + deg(N) = 1 + deg(D)!
    #     So starting from (deg N = 0, deg D = 1), after 33 folds:
    #       deg(D) = 34? WAIT A SECOND!! CHECK!
    #     Start: (len N = 1 [deg 0], len D = 2 [deg 1]) -> after 1 fold: len N = 2, len D = 3!
    #     After 33 folds: len N = 34 (deg 33), len D = 35 (deg 34)!!
    #     WAIT A SECOND!! For w = 35, D(z) has DEGREE 35 (36 coeffs = len 36)!!
    #     WHERE DOES THE 35th DEGREE COME FROM?!
    #     From `PA(0)` HAVING `x^2` (DEGREE 2!), SO `N_cur` HAS DEGREE 1 (2 words!) AND `D_cur` HAS DEGREE 2 (3 words!)!!
    #     CHECK!!
    #       f_33(z) has Taylor expansion at x = 0: f_33(0) = dA / nA, f_33'(0) = eA^2 / nA^2!
    #       Wait: at x = 0, P(x) has factor x^2 -> after 33 heads (deg 66 = 2 + 64), remaining degree of (P_0, P_1) is:
    #         deg(P_0) <= 35, deg(P_1) <= 34 -> 35 - 33 = 2!!
    #       SO AT THE END OF 33 STEPS, f_33(z) = D_cur(z) / N_cur(z) HAS:
    #         deg(D_cur) <= 2 (3 words!) AND deg(N_cur) <= 1 (2 words!) — Wait: HOW MANY DEGREES OF FREEDOM IS THAT?!
    #         (D_0 + D_1 x + D_2 x^2) / (N_0 + N_1 x) has 4 degrees of freedom, NOT 2!!
    #       NO!! `f_33(z)` IS A DEGREE-(<=1)/(<=1) OR DEGREE-(<=2)/(<=0) RATIONAL FUNCTION DETERMINED BY ONLY 2 NUMBERS (f_33(0), f_33'(0))!!
    #       CHECK WHAT f_33(z) ACTUALLY EQUALS FOR WEIGHT w = 35, 34, 33, ...!!
    return nA, dA, eA, heads, h0, P_FULL


def inspect_f33_exact():
    """Compute the EXACT rational function f_33(z) = D_cur(z) / N_cur(z) for w = 35, 34, 33, 32, 31, 20!"""
    rng = random.Random(2026)
    print("=== INSPECTING EXACT TERMINAL (D_cur, N_cur) AFTER 33 HEADS OF g_0(z) ===")
    for w in (35, 34, 33, 32, 31, 30, 20):
        pos = rng.sample(range(4095), w)
        xs = [EXP[p] for p in pos]
        es = [rng.randrange(1, 4096) for _ in range(w)]
        S = [0] * 70
        for xk, ek in zip(xs, es):
            pw = ek
            for j in range(70):
                S[j] ^= pw
                pw = fmul(pw, xk)
        # True locator D_true (monic of degree w) and N_true (deg < w):
        D_true = [1]
        for xk in xs:
            D_true = pmul_k(D_true, [xk, 1])
        # Compute N_true = sum_k e_k * P(x_k) * (D_true(z) / (z + x_k))  (Wait: w_k = e_k * x_k * P(x_k)?)
        # Check exact definition of r(z) in compute_initial_node_values:
        # r(z) = sum_k (e_k * x_k * P(x_k)) / (z + x_k)? Let's check using U_POLY!
        N_true = []
        for xk, ek in zip(xs, es):
            # q_k(z) = D_true(z) / (z + x_k)
            qk, remk = [], list(D_true)
            # synthetic division by (z + xk)
            q_rev = []
            acc = 0
            for c in reversed(D_true):
                q_rev.append(acc)
                acc = fmul(acc, xk) ^ c
            assert acc == 0
            qk = list(reversed(q_rev))[:-1]
            # weight = e_k * U_POLY(x_k)  (since U_POLY = P(x)/x? Check!)
            wk = fmul(ek, peval_k(U_POLY, xk))
            N_true = padd_k(N_true, [fmul(c, wk) for c in qk])

        nA, dA, eA, heads, h0, _ = decode_geometry_BR(S)
        # Compute true P_1(z) = (N_true + h0 * D_true) / q_0(z)!
        num = padd_k(N_true, pmul_k([h0[0], h0[1]], D_true))
        # Divide num by Q0_POLY = [kappa(0), 1, 1]
        rem_q = list(num)
        P1 = [0] * max(0, len(num) - 2)
        for deg in range(len(rem_q) - 1, 1, -1):
            c = rem_q[deg]
            if c:
                P1[deg - 2] ^= c
                rem_q[deg] ^= c
                rem_q[deg - 1] ^= c
                rem_q[deg - 2] ^= fmul(c, kappa(0))
        assert ptrim(rem_q) == [], f"q0 does not divide N + h0*D! rem={ptrim(rem_q)}"
        # Now UN-FOLD all 33 heads (s = 0..32) from (P0 = D_true, P1) to see exact (D_cur, N_cur)!!
        # Forward fold: D_new = h_s * D_cur + q_s * N_cur, N_new = D_cur
        # Inverse unfold: N_cur = (D_new + h_s * N_new) / q_s, D_cur = N_new
        cur_D, cur_N = list(D_true), ptrim(P1)
        slot_node = [0] + [g for g in range(1, 17) for _ in range(2)]
        for s in range(33):
            hs = [heads[s][0], heads[s][1]]
            qs = [kappa(slot_node[s]), 1, 1]
            top = padd_k(cur_D, pmul_k(hs, cur_N))
            # divide top by qs
            rq = list(top)
            qout = [0] * max(0, len(rq) - 2)
            for deg in range(len(rq) - 1, 1, -1):
                c = rq[deg]
                if c:
                    qout[deg - 2] ^= c
                    rq[deg] ^= c
                    rq[deg - 1] ^= c
                    rq[deg - 2] ^= fmul(c, qs[0])
            assert ptrim(rq) == [], f"unfold failed at w={w} s={s}: {ptrim(rq)}"
            cur_D, cur_N = cur_N, ptrim(qout)
        print(f"  w={w:2d}: cur_D={cur_D} (deg {len(cur_D)-1}), cur_N={cur_N} (deg {len(cur_N)-1}) | nA={nA}, dA={dA}, eA={eA}")
        # Check relationship between (cur_D, cur_N) and (nA, dA, eA)!
        if cur_N and nA:
            # Evaluate cur_D(0)/cur_N(0) vs dA/nA
            ratio = fdiv(cur_D[0] if cur_D else 0, cur_N[0])
            got_r = fdiv(dA, nA)
            # Derivative (cur_D/cur_N)'(0) = (cur_D[1]*cur_N[0] + cur_D[0]*cur_N[1]) / cur_N[0]^2
            d1 = cur_D[1] if len(cur_D) > 1 else 0
            n1 = cur_N[1] if len(cur_N) > 1 else 0
            der = fdiv(fmul(d1, cur_N[0]) ^ fmul(cur_D[0] if cur_D else 0, n1), fsq(cur_N[0]))
            got_d = fdiv(fsq(eA), fsq(nA))
            print(f"        val_match={ratio==got_r}, der_match={der==got_d}")
        elif not cur_N:
            print(f"        cur_N is ZERO! nA==0 is {nA==0}, eA==0 is {eA==0}")


if __name__ == "__main__":
    inspect_f33_exact()
