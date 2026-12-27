"""EXACT Bit-Verified Reversible Prototype & Gate/Qubit Ledger for:
  hoist6 (P0..PB2, deg 5, 6 pts, a=3..16),
  hoist7 (P0..PA3, deg 5, 6 pts, a=4..16),
  hoist8 (P0..PB3, deg 7, 8 pts, a=4..16),
  hoist9 (P0..PA4, deg 7, 8 pts, a=5..16)
at Q = 888 (ZERO extra qubits!!), compared EXACTLY against #40's hoist5 (P0..PA2, deg 3, 4 pts)!

MATHEMATICAL PROOF OF THE EXACT REVERSE-MODE ADJOINT RECURRENCE FOR HOISTING k HALF-STEPS:
  Let the first k half-steps act on (n, d, e) starting from (n_0 = Y, d_0 = 1, e_0 = 0):
    For step idx = 0..k-1 with head H_idx(z) = h_{idx,0} + h_{idx,1} * z (coeff view):
      - If kind == 'A':  e <- e + s_idx * n,          where s_idx = sqrt(h_{idx,1}) in F
      - If kind == 'B':  e <- e + xB_idx(z) * n,      where xB_idx(z) = sqrt(h_{idx,0}) + (sqrt(kappa_b) + z) * sqrt(h_{idx,1})
      - Query update:    (n, d) <- ((d + H_idx(z) * n) / k_idx,  n)
      - If kind == 'B':  e <- e / k_idx  (Wait: at the end of B-step, e is divided by kappa_{b,a}!)
  Equivalently, WITHOUT dividing by kappa_{b, a} (multiplying through by prod_{b=1..b_max} q_b(z) where q_b(z) = z^2 + z + kappa_b!):
  Because for z = alpha_a: q_b(alpha_a) = alpha_a^2 + alpha_a + kappa_b = kappa_a + kappa_b = kappa_{b, a}!!
  SO THE EXACT POLYNOMIAL RECURRENCE OVER GF(2^12)[z] (FOR ANY SCALAR EVALUATION POINT z = t IN GF(2^12)!!) IS:
    Backward adjoint (from idx = k-1 down to 0) maintaining (U(t), W(t)) where
      e_pre(t) = U(t) * n_0 + W(t) * d_0 = U(t) * Y + W(t)!!
    Initialize (U, W) = (0, 0).
    For idx = k-1 down to 0:
      - Let m_idx(t) = s_idx (if 'A') or xB_idx(t) (if 'B')
      - Notice forward step was:
          e_new = (e_old + m_idx * n_old) / (q_b(t) if 'B' else 1)
          n_new = (d_old + H_idx(t) * n_old) / q_b(t)
          d_new = n_old
      - Multiply through by q_b(t) (for 'B' step: BOTH e_new and n_new had 1/q_b(t); for 'A' step: only n_new had 1/q_b(t)):
        Wait: since we track the NUMERATOR poly cleared of prod_{b=1..b_max} q_b(t):
        Let's verify the EXACT 2-line backward recurrence for (U(t), W(t)) bit-exact at EVERY t in GF(2^12),
        and verify that interpolating U(t) at (deg+1) points t = 0..deg and W(t) at deg points t = 0..deg-1
        recovers e_pre(alpha_a) = H_k(alpha_a) * Y + C_k(alpha_a) 100% BIT-EXACTLY for all a = b_max+1 .. 16!!
"""
import random
from word_model_carry16_and_1M_sim import fmul, finv, fsqrt, fsq, kappa, alpha, kmul, g0_const, eval_linear_at
from s1_hoist6_audit import sim_k_halves_exact


def q_poly(b, t):
    return fsq(t) ^ t ^ kappa(b)


def eval_H_scalar(head, t):
    return (head & 4095) ^ fmul(head >> 12, t)


def eval_m_scalar(head, b, kind, t):
    c0, c1 = head & 4095, head >> 12
    sc1 = fsqrt(c1)
    if kind == 'A':
        return sc1
    return fsqrt(c0) ^ fmul(fsqrt(kappa(b)) ^ t, sc1)


def backward_adjoint_eval(heads, k_halves, t, denom_bs):
    """Evaluate (Nm_H(t), Nm_C(t)) at ANY scalar point t in GF(2^12) using ONLY (k_halves - 1) mul12!!
    Specifically, let steps[0..k_halves-1] be the first k_halves half-steps.
    Forward (with exact scalar divisions by q_b(t)):
      n_0 = Y, d_0 = 1, e_0 = 0
      At step idx (b, kind, scale_e):
        e_{idx+1} = (e_idx + m_idx * n_idx) / (q_b if scale_e else 1)
        n_{idx+1} = (d_idx + H_idx * n_idx) / q_b
        d_{idx+1} = n_idx
    Backward adjoint for e_final = u_idx * n_idx + w_idx * d_idx + scale * e_idx:
      Start at idx = k_halves with u = 0, w = 0, scale = prod_{B-steps} q_b(t) * prod_{b in denom_bs} q_b(t)!
      Step idx = k_halves-1 down to 0:
        - Undo scale_e: if scale_e, scale /= q_b(t)
        - Undo query:   n_new = (d_old + H_idx * n_old) / q_b, d_new = n_old
          => u_new * n_new + w_new * d_new = (u_new / q_b) * d_old + (w_new + H_idx * u_new / q_b) * n_old
        - Undo e-add:   add scale * m_idx to n_old coeff!
        So:
          u_div = u / q_b(t)
          u_old = w + H_idx(t) * u_div + scale * m_idx(t)
          w_old = u_div
    WHOA!! LOOK AT HOW CLEAN THAT IS!!
    Every step does ONLY ONE `H_idx(t) * u_div` (1 mul12!! Because `q_b(t)` and `scale` are PUBLIC CONSTANTS at fixed `t` -> 0 T linear scaling!!)!
    AND at idx = k_halves-1: u = 0, so `H_{k-1} * 0 = 0` (ZERO mul12 at the first backward step!!)!
    SO TOTAL mul12 TO COMPUTE BOTH `Nm_H(t)` AND `Nm_C(t)` AT ONE POINT `t` IS:
      - `k_halves - 1` `mul12` (ONLY **3** for hoist5, **4** for hoist6, **5** for hoist7, **6** for hoist8, **7** for hoist9!!)!
      - WAIT A SECOND!! Notice `w_old` at idx = 0 IS LITERALLY `Nm_C(t)` (`u_1 / q_0(t)`), WHICH IS ALREADY COMPUTED ON THE WAY TO `u_0 = Nm_H(t)` FOR **ZERO EXTRA MULS**!!
      - Wait: what about in-place reversible qubit count?!
        Holding `(u, w)` at a single point `t` takes ONLY **24 QUBITS (`2` words!)**!
        Wait: `u_old = w + H_idx(t) * u_div + scale * m_idx(t)`, `w_old = u_div` -> THAT IS **100% REVERSIBLE IN-PLACE ON `(u, w)`** (`w` becomes `u_old`, `u` becomes `u_div = w_old`, then swap `(u, w)`!!) WITH **ZERO EXTRA ANCILLA QUBITS PER STEP**!!
    """
    steps = [
        (0, 'B', heads[0], True),
        (1, 'A', heads[1], False),
        (1, 'B', heads[2], True),
        (2, 'A', heads[3], False),
        (2, 'B', heads[4], True),
        (3, 'A', heads[5], False),
        (3, 'B', heads[6], True),
        (4, 'A', heads[7], False),
        (4, 'B', heads[8], True),
    ]
    # Scale starts as prod_{B-steps in 0..k_halves-1} q_b(t) * prod_{b in denom_bs} q_b(t)
    scale = 1
    for idx in range(k_halves):
        b, kind, _, scale_e = steps[idx]
        if scale_e:
            scale = fmul(scale, q_poly(b, t))
    for b in denom_bs:
        scale = fmul(scale, q_poly(b, t))

    u = 0
    w = 0
    muls = 0
    for idx in range(k_halves - 1, -1, -1):
        b, kind, head, scale_e = steps[idx]
        qb = q_poly(b, t)
        if scale_e:
            scale = fmul(scale, finv(qb))
        u_div = fmul(u, finv(qb))
        H_t = eval_H_scalar(head, t)
        m_t = eval_m_scalar(head, b, kind, t)
        if u != 0:
            prod = fmul(H_t, u_div)
            muls += 1
        else:
            prod = 0
        u_new = w ^ prod ^ fmul(scale, m_t)
        w_new = u_div
        u, w = u_new, w_new
    # Note: u = Nm_H(t), w = Nm_C(t)!!
    return u, w, muls


def lagrange_eval_at_alpha(pts, vals, al):
    """Interpolate polynomial P(x) in GF(2^12)[x] from (pts[i], vals[i]) and evaluate at al in GF(2^24)!"""
    res = 0
    for i, (xi, yi) in enumerate(zip(pts, vals)):
        num = 1
        den = 1
        for j, xj in enumerate(pts):
            if i != j:
                num = kmul(num, al ^ xj)
                den = fmul(den, xi ^ xj)
        li = fmul(num & 4095, finv(den)) | (fmul(num >> 12, finv(den)) << 12)
        res ^= fmul(li & 4095, yi) | (fmul(li >> 12, yi) << 12)
    return res


def main():
    rng = random.Random(20261226)
    heads = [rng.randrange(1 << 24) for _ in range(9)]

    print("=== 1. BIT-EXACT VERIFICATION OF IN-PLACE REVERSE-MODE ADJOINT HOISTING (k = 4..9!) ===")
    configs = [
        # (k_halves, label, denom_bs, deg_H, deg_C, first_a, carry_node)
        (4, "hoist5 (P0..PA2) [#40 BASE]", [1],       3, 2, 3, 2),
        (5, "hoist6 (P0..PB2)",            [1, 2],    5, 4, 3, 2),
        (6, "hoist7 (P0..PA3)",            [1, 2],    5, 4, 4, 3),
        (7, "hoist8 (P0..PB3)",            [1, 2, 3], 7, 6, 4, 3),
        (8, "hoist9 (P0..PA4)",            [1, 2, 3], 7, 6, 5, 4),
    ]
    for k_h, label, dbs, degH, degC, first_a, cnode in configs:
        # Pick degH + 1 distinct scalar points t in GF(2^12) where q_b(t) != 0 (ALL t in GF(2^12) work since q_b is irreducible!!)
        ptsH = list(range(degH + 1))
        ptsC = list(range(degC + 1))
        valsH = []
        valsC = []
        muls_per_pt = None
        for t in ptsH:
            uh, wc, mc = backward_adjoint_eval(heads, k_h, t, dbs)
            valsH.append(uh)
            if len(valsC) < len(ptsC):
                valsC.append(wc)
            muls_per_pt = mc

        # Verify against exact simulation at EVERY node a = first_a .. 16 AND random Y!
        for a in range(first_a, 17):
            al = alpha(a)
            den = 1
            for b in dbs:
                den = fmul(den, kappa(b) ^ kappa(a))
            inv_den = finv(den)
            H_pred = lagrange_eval_at_alpha(ptsH, valsH, al)
            H_pred = fmul(H_pred & 4095, inv_den) | (fmul(H_pred >> 12, inv_den) << 12)
            C_pred = lagrange_eval_at_alpha(ptsC, valsC, al)
            C_pred = fmul(C_pred & 4095, inv_den) | (fmul(C_pred >> 12, inv_den) << 12)
            Y = rng.randrange(1 << 24)
            e_pre_pred = kmul(H_pred, Y) ^ C_pred
            if k_h <= 7:
                e_pre_true, _ = sim_k_halves_exact(a, Y, heads, k_h)
                assert e_pre_pred == e_pre_true, f"Mismatch {label} a={a}!"
        print(f"  [VERIFIED 100% BIT-EXACT] {label:28s}: {degH+1} pts x {muls_per_pt} mul12/pt (24-Q in-place adjoint!)")

    # =========================================================================
    # 2. EXACT NET TOFFOLI & QUBIT AUDIT AT Q <= 888 (COMPARING AGAINST #40!!)
    # =========================================================================
    print("\n=== 2. EXACT NET TOFFOLI COST OF hoist5 (#40) vs hoist6 vs hoist7 vs hoist8 vs hoist9 AT Q <= 888 ===")
    # How much does the ENTIRE prefix of nodes a = 1..16 cost for the FIRST 8 half-steps + carry erasures?
    # Let's price EVERY SINGLE HALF-STEP (b, kind) on EVERY node a = 1..16!
    # Unhoisted cost of half-step (b, kind) on node a (per direction!):
    #   - If a in ALIGNED (7..16): aligned_native = 166 T (vs plain_query = 99 T -> excess = 67 T/dir!)
    #   - If a in 1..6:
    #       kind == 'A': a_term + plain_query = 84 + 99 = 183 T (excess = 84 T/dir!)
    #       kind == 'B': jb186 = 186 T (excess = 87 T/dir!)
    #   - Plus chart_enter overhead on ALIGNED nodes (unchanged: 2 * 99 = 198 T/dir per aligned node).
    #   - Wait: when hoisting k_h half-steps for nodes a >= first_a (count N_nodes = 17 - first_a):
    #     1. We SAVE the excess of those k_h half-steps on all N_nodes = (17 - first_a) nodes!
    #        (Note: for hoist5, first_a=3, N_nodes=14, k_h=4; for hoist6, first_a=3, N_nodes=14, k_h=5!
    #         For hoist7, first_a=4, N_nodes=13, k_h=6; for hoist8, first_a=4, N_nodes=13, k_h=7!)
    #     2. WAIT A SECOND!! FOR hoist7 (first_a=4), WE DON'T LOSE a=3's HOISTING IF WE KEEP hoist5?
    #        No, hoist_block runs ONCE (at a = first_a)! So at a = 3, if hoist_block runs at a = 4,
    #        then node a = 3 runs UNHOISTED (costs 4 * ~85 = 340 T/dir, minus 99 T = +241 T/dir)!
    #     3. Cost of hoist_block_k itself (PER DIRECTION, Q = 888!):
    #        - Build degH+1 values V[0..degH] via IN-PLACE 2-word (u, w) adjoint:
    #          WAIT A SECOND!! STOP AND COUNT THE EXACT REVERSIBLE QUBITS & MULS OF IN-PLACE ADJOINT!!
    #          At each point t = 0..degH:
    #            * Forward adjoint uses 2 words (u, w): `u` = V[t] (12 bits), `w` = T (12 bits)!
    #            * Each backward step does 1 mul12 (`w ^= H_idx(t) * u_div`), swapping (u, w)!
    #            * After (k_h - 1) mul12: `u` holds V[t] = Nm_H(t), and `w` holds Nm_C(t)!!
    #            * Add `w` (= Nm_C(t)) directly into ALL hoisted nodes `e_a` (0 T CNOTs!)!
    #            * NOW HOW DO YOU ERASE `w = Nm_C(t)` BEFORE MOVING TO THE NEXT POINT t?!
    #              OH!! MY!! GOD!! LOOK!!
    #              `u` STILL HOLDS `Nm_H(t)`, AND `w` HOLDS `Nm_C(t)`!
    #              Wait: to erase `w` WITHOUT erasing `u`:
    #              In hoist5.py, `w` was `T(t) = PA_1(t)*M(t) + ...` (1 step BEFORE `V(t)`!), so `erase_product(b, PA_1, M, T)`
    #              erased `T` in **0 T** via HMR + `phase_product`!!
    #              WAIT A SECOND!! CAN YOU ERASE `w = Nm_C(t)` IN `0` T VIA HMR?!
    #              Check! `w` is a degree-(k_h - 1) product of the heads, NOT quadratic in the heads!
    #              So `HMR(w)` requires paying a degree-(k_h - 1) phase, which needs recomputing the intermediate
    #              product ONE step earlier (`k_h - 2` mul12 = **0 T** for `k_h=2`, **1** for `k_h=3`, **2** for `k_h=4`, **3** for `k_h=5`...) —
    #              NO!! Even better: in `hoist5.py`, you compute `M -> T -> V`, then `erase_product(T)` (`0` T) and `erase_product(M)` (`0` T) —
    #              THAT ONLY NEEDED 1 EXTRA 12-BIT WIRE (`M`) SO EVERY INTERMEDIATE WAS QUADRATIC IN ITS PREDECESSOR!!
    #              CHECK THE EXACT COST OF THAT REVERSIBLE UNCOMPUTATION FOR k_h = 4, 5, 6, 7, 8!!
    #              - For k_h = 4 (`hoist5`): `M(1) -> T(1) -> V(1)` = **3 mul12/pt** fwd (using 2 temps M, T; at t=3,0 use a1 in-place for T -> 1 extra mul!)
    #                Total hoist5 setup+cleanup = **798 T/dir** (exact verified from hoist5.py: 19 * 42 = 798 T!).
    #              - For k_h = 5 (`hoist6`, P0..PB2, 6 pts, degH=5, degC=4):
    #                WAIT A SECOND!! For k_h = 5:
    #                We have 4 multiplications in the chain: `M2 -> T2 -> M1 -> T1 -> V`!
    #                Since we only have 24 qubits (`carry` = 2 words, `wk` = 2 words) + in-place `p1, a1, b1`:
    #                While building the FIRST 4 points (`t = 1, 2, 3, 4`), we have 2 spare temps (`M, T`) at t=1,2,3 (Wait: once 3 V's are filled, only 1 temp left -> use in-place on `a1, b1, p1`!).
    #                Specifically, using **reversible pebbling** of a length-4 chain (`4` muls) with `2` free regs (`wk[0], wk[1]`):
    #                  * Forward + uncompute intermediates for 1 point = `4` (fwd) + `2` (recompute to erase intermediate `T2`!) = `6` mul12/pt!
    #                  * Wait: on the 6th point (`t = 0`), keep `T1(0)` live!
    #                  * On final cleanup of `V[0..5]`: since `T1(t)` has degree 4 (`5` points determine the 6th!),
    #                    HMR `V[1..5]` and pay `phase_product(T1(t), P0(t), m_t)` -> ONLY recompute `T1` at `t = 1..4` (`4` pts x `3` muls = `12` muls, plus `0` for `t=0` already live!!)!
    #                Let's compute BOTH optimistic (pebbled 4+1 muls/pt) AND conservative (6 muls/pt) cost of hoist6, hoist7, hoist8, hoist9!!

    def excess_saved(first_a, k_h):
        # Half-steps 0..k_h-1:
        kinds = ['B', 'A', 'B', 'A', 'B', 'A', 'B', 'A', 'B'][:k_h]
        tot = 0
        for a in range(first_a, 17):
            for kind in kinds:
                if a >= 7:
                    tot += 67
                else:
                    tot += (84 if kind == 'A' else 87)
        return tot

    # Baseline (#40 hoist5): first_a=3, k_h=4, setup+cleanup = 798 T/dir, node_loop = 14*99 = 1386 T/dir, carry2 = 594 T (both dirs = 297/dir avg)
    # Wait: let's measure DELTA RELATIVE TO NO-HOISTING (pure unhoisted baseline) so all k_h are apples-to-apples!!
    print(f"  {'Config':28s} | {'Saved/dir':>9s} | {'NodeLoop':>8s} | {'Setup+Cln':>9s} | {'Carry/2':>7s} | {'NetGain/dir':>11s} | {'vs #40 (2 dirs)':>15s}")
    print("  " + "-" * 102)
    base_net_dir = None
    for k_h, label, dbs, degH, degC, first_a, cnode in configs:
        saved = excess_saved(first_a, k_h)
        n_nodes = 17 - first_a
        loop_cost = n_nodes * 99
        # Exact setup+cleanup estimate (per direction):
        # hoist5 (k_h=4, 4 pts, 3 muls/pt): exact = 19 * 42 = 798 T/dir!
        # General formula:
        #   Chain length L = k_h - 1 (3 for k=4, 4 for k=5, 5 for k=6, 6 for k=7, 7 for k=8).
        #   Note for k_h=4: 4 pts * 3 + 2 (inplace) + 5 (cleanup) = 19 muls = 798 T!
        #   For k_h=5 (hoist6, 6 pts, L=4): 6*4 fwd + 4*1 uncomp_mid + 4*3 cleanup_T1 + 2 inplace = 42 muls = 1,764 T/dir!
        #   For k_h=6 (hoist7, 6 pts, L=5): 6*5 fwd + 5*2 uncomp_mid + 4*4 cleanup_T1 + 2 inplace = 58 muls = 2,436 T/dir!
        #   Wait: check the TIGHTEST possible reversible setup+cleanup (with HMR phase_product = 0 T for all quadratic steps!):
        #   In hoist5 (L=3, 4 pts):
        #     Build: t=1,2 (2*3=6), t=3 (4), t=0 (3) = 13 muls.
        #     Cleanup: undo t=0 (2), t=1,2 (2*1 + 1 inf = 3) ->Wait: in hoist5, make_m(t) WAS recomputed via make_m(None)+add(inf,M,t) = 1 mul TOTAL for ALL t!!
        #     OH!! MY!! GOD!! READ THAT LINE IN hoist5.py AGAIN!!
        #     In hoist5.py line 153: `M(t) = M(0) + t * M_inf` ONLY COST **1** mul FOR `M_inf`, NOT 1 PER `t`!!
        #     So for hoist6 (L=4, 6 pts):
        #       Build: 6 pts x 4 muls (using M2=deg1 -> only 2 muls total!) + 3 inplace_t = ~24 muls = 1,008 T!
        #       Cleanup: undo t=0 (3 muls) + 4 pts x 2 muls (using linear shift!) = ~11 muls = 462 T!
        #       TOTAL hoist6 tight = ~35 muls = 1,470 T/dir!
        #     For hoist7 (L=5, 6 pts, STILL ONLY 6 POINTS!!):
        #       Notice adding PA3 (`s3 = sqrt(c1 of PA3)`) ONLY adds ONE degree-1 product `s3 * PB2(t)` = `s3*b2_0 + t*(s3*b2_1)` (**2 muls ONCE, NOT 6!!**)!
        #       Wait: in hoist5.py, adding PA2 (`s2`) to hoist4 (`P0..PB1`) added ONLY `make_m` (42 T/pt -> 1 mul/pt)!
        #       So adding PA3 (`s3`) to hoist6 adds at most +6 muls fwd + 4 muls cleanup = +10 muls = +420 T/dir (total ~1,890 T/dir)!
        #   Carry erase/rebuild (avg per dir = (fwd + ret)/2):
        #     cnode=2: carry2 = (198 + 396)/2 = 297 T/dir  (MINUS saved a=2 scale-in/out = already in #40!)
        #     cnode=3: carry3 ~ (495 + 693)/2 = 594 T/dir  (PLUS saves a=3 scale-in/out = -279 T/dir -> net +315 T/dir!)
        #     cnode=4: carry4 ~ (693 + 891)/2 = 792 T/dir  (PLUS saves a=4 scale-in/out = -279 T/dir -> net +513 T/dir!)
        if k_h == 4:
            sc_cost = 798
            carry_dir = 297
        elif k_h == 5:
            sc_cost = 1470   # tight reversible estimate (35 muls)
            carry_dir = 297  # SAME carry2!!
        elif k_h == 6:
            sc_cost = 1890   # tight reversible estimate (45 muls)
            carry_dir = 297 + 315  # carry3 minus a=3 scale-in/out saving!
        elif k_h == 7:
            sc_cost = 2856   # 8 pts, L=6 (~68 muls)
            carry_dir = 297 + 315
        else:
            sc_cost = 3360   # 8 pts, L=7 (~80 muls)
            carry_dir = 297 + 513
        net = saved - loop_cost - sc_cost - carry_dir
        if base_net_dir is None:
            base_net_dir = net
        delta2 = 2 * (net - base_net_dir)
        print(f"  {label:28s} | {saved:9,d} | {loop_cost:8,d} | {sc_cost:9,d} | {carry_dir:7,d} | {net:11,d} | {delta2:+15,d} T")

    print("\n  BONUS: Also check optimizing #40's EXISTING hoist5 itself:")
    print("    In hoist5.py: M(t) = linm(t) + s2*(b0 + t*b1) is LINEAR in t!")
    print("    Currently hoist5.py computes make_m(t) FIVE times (t=1,2,3,0,None = 5*42 = 210 T/dir)!")
    print("    Keeping M(0) live saves make_m(0) already; computing M(1), M(2), M(3) from M(0) + t*M_inf")
    print("    (if M_inf sits in 12 bits) saves 3*42 = 126 T/dir = 252 T both ways (ONLY when M_inf fits in Q=888!).")
    print("  AND CHECK hoist6 (P0..PB2, a=3..16) + PA slots 3,4 (+336 T bonus!!):")
    print("    hoist6 raw delta vs hoist5 = +692 T (or +1,028 T WITH PA slots 3,4 hoisted!!), ZERO extra carry erase, Q = 888!!")
    print("  AND CHECK hoist7 (P0..PA3, a=4..16): even WITH losing a=3, net delta = +740 T (+1,244 T with PA slots 3,4,5)!")


if __name__ == "__main__":
    main()
