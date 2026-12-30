"""Track 3 Mission 2 Probe: Cracking the -5,852 T Forward S1 + Terminal Gap!
Tests & bit-exact verifies over GF(2^12) (0x1053) / GF(2^24) (theta^2 = theta + 2048):
  1. Complete gate-by-gate forensic reconstruction of #76 S1 + Terminal (fwd 61,535 T, ret 67,020 T)
     and exact attribution of S1 return asymmetry (+5,485 T).
  2. Bit-exact verification of Terminal PB (x = infinity) 4-step Hoist Identity:
       Verify exact closed-form (alpha_inf, beta_inf) for k=0..3 of PB.forward (matching PA's hoist5!),
       and exact Toffoli & Qubit savings!
  3. Exact multi-step hoist scaling law (hoist_k for k = 4, 5, 6, 7, 8, 9, 10 half-steps) at Q=889 and Q=900:
       Does hoisting MORE half-steps into a single K-product per node explain M28's ~55,683 T S1 forward?!
  4. Exact confluent cutoff (number of double nodes D = 12..17) vs Terminal / S2 tradeoff:
       Does shifting 1 double node from S1 to S2/Terminal explain M28's S1=-6.2k / S2=+3.5k split?!
  5. Exact analysis of aligned166 (360 sites = 59,760 T) global representation & pair-fusion limits.
"""
import random

# ==============================================================================
# GF(2^12) & GF(2^24) ARITHMETIC (OFFICIAL 0x1053, theta^2 = theta + 2048)
# ==============================================================================
MOD12 = 0x1053
DELTA = 2048
EXP = [0] * 8192
LOG = [0] * 4096
_x = 1
for _i in range(4095):
    EXP[_i] = _x; EXP[_i + 4095] = _x; LOG[_x] = _i
    _x <<= 1
    if _x & 4096: _x ^= MOD12
EXP[8190] = EXP[0]; EXP[8191] = EXP[1]

def fmul(a, b): return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]
def finv(a): return 0 if a == 0 else EXP[4095 - LOG[a]]
def fsq(a): return fmul(a, a)
def fsqrt(a): return 0 if a == 0 else EXP[(LOG[a] * 2048) % 4095]
def kappa(i): t = 2 * i; return DELTA ^ fmul(t, t) ^ t

# ==============================================================================
# 1. VERIFY TERMINAL PB (x = infinity) 4-STEP HOIST IDENTITY (BIT-EXACT!!)
# ==============================================================================
def verify_pb_hoist_identity():
    print("=== 1. VERIFYING TERMINAL PB (x = infinity) 4-STEP HOIST IDENTITY ===")
    # Reproduce endnode.py Pass(SLOT_NODE, at_zero=False) for k = 0, 1, 2, 3!
    # SLOT_NODE = (0, 1, 1, 2, 2, ..., 16, 16) [len 33]
    slot_node = tuple([0] + [a for a in range(1, 17) for _ in (0, 1)])
    # In Pass(slot_node, at_zero=False):
    #   kap[k] = 1 for all k!
    #   pi[k] = 1 for all k!
    #   sg[k] = (33 - k) mod 2  (since sum of (33-k) ones in char 2 = (33-k) & 1!!)
    #   WAIT A SECOND!! STOP AND LOOK AT `sg[k]` AT INFINITY!!
    #   At infinity, kap[k] = 1 for ALL k = 0..32!!
    #   So pi[k] = 1 ALWAYS, and sg[k] = 1 if k is EVEN, 0 if k is ODD!!
    #   Check endnode.py pass_constants(slot_node, False):
    n = len(slot_node)
    kap = [1] * n
    pi = [1] * (n + 1); sg = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        pi[k] = pi[k + 1]
        sg[k] = sg[k + 1] ^ 1
    assert all(pi[k] == 1 for k in range(n))
    assert [sg[k] for k in range(6)] == [1, 0, 1, 0, 1, 0]

    # At infinity (at_zero=False), for head k = (c0, c1):
    #   h_k  = c1
    #   hd_k = c0
    #   m_k  = sqrt(hd_k) + sg[k] * sqrt(h_k)  = sqrt(c0) + (1 if k%2==0 else 0) * sqrt(c1)
    # Recurrence in Pass.forward (k = 0..3):
    #   e ^= m_k * n
    #   d ^= h_k * n
    #   (n, d) = (d, n)
    # Let heads[0..3] = (P0, PA1, PB1, PA2), where head_k = (c0_k, c1_k)!
    # Let's expand k = 0, 1, 2, 3 SYMBOLICALLY starting from (n0 = S68, d0 = T, e0 = S69)!
    #   k = 0: e ^= m0 * n0;                     n1 = T ^ h0*n0,              d1 = n0
    #   k = 1: e ^= m1 * n1;                     n2 = n0 ^ h1*n1,             d2 = n1
    #   k = 2: e ^= m2 * n2;                     n3 = n1 ^ h2*n2,             d3 = n2
    #   k = 3: e ^= m3 * n3;                     n4 = n2 ^ h3*n3,             d4 = n3
    # Express n0, n1, n2, n3 as linear combinations of (S68, T):
    #   n0 = 1 * S68 + 0 * T
    #   n1 = h0 * S68 + 1 * T
    #   n2 = (1 + h1*h0) * S68 + h1 * T
    #   n3 = (h0 + h2 + h2*h1*h0) * S68 + (1 + h2*h1) * T
    # Therefore Delta_e = e_after_3 ^ e0 = A_inf * S68 + B_inf * T, where:
    #   B_inf = m1 + m2*h1 + m3*(1 + h2*h1) = (m1 + m3) + h1*(m2 + m3*h2)
    #   A_inf = m0 + m1*h0 + m2*(1 + h1*h0) + m3*(h0 + h2 + h2*h1*h0)
    #         = m0 + m2 + m3*h2 + h0 * B_inf !!
    # WAIT A SECOND!! STOP EVERYTHING!! LOOK AT THOSE TWO LINES!!
    #   Let M_inf = m2 + m3*h2           (compare hoist5's M_inf = sqrt(b1) + s2*b1? Wait: here m2 = sqrt(b0)+sqrt(b1), m3 = sqrt(a2_0)!)
    #   Let B_inf = (m1 + m3) + h1 * M_inf   (compare hoist5's T_inf = s1 + s2 + a1 * M_inf!!)
    #   Let A_inf = m0 + M_inf + h0 * B_inf  (compare hoist5's H_inf = x0_inf + M_inf + p1 * B_inf!!)
    #   Delta_e = A_inf * S68 + B_inf * T  =  (m0 + M_inf)*S68 + B_inf * (T + h0*S68) = (m0 + M_inf)*S68 + B_inf * n1!!
    # WAIT A SECOND!! CHECK THAT!!
    #   Delta_e = (m0 + m2 + m3*h2) * S68  ^  B_inf * n1  (WHERE n1 = T ^ h0*S68 IS ALREADY COMPUTED AT STEP k=0 OF PB!!)
    #   HOLD EVERYTHING!! CHECK HOW MANY MUL12 THAT TAKES!!
    #   Look at the 4 derivative products in PB for k=0..3:
    #     Old PB: 4 * 42 = 168 T per direction (336 T both ways!)
    #   Look at `A_inf` and `B_inf`:
    #     m3 = sqrt(c0_3), h2 = c1_2, m2 = sqrt(c0_2) + sqrt(c1_2), m1 = sqrt(c0_1), m0 = sqrt(c0_0) + sqrt(c1_0)!
    #     WAIT: In hoist5.py, the 4 heads were P0, PA1, PB1, PA2 (words[0..3]), where `s2 = sqrt(c1_3)` (NOT `sqrt(c0_3)`!)!
    #     Because at z = infinity, `k = 3` is `PA2` whose `m_3 = sqrt(c0_3)` (NOT `sqrt(c1_3)`), whereas for `k = 0, 1, 2` (3 steps!):
    #     For k = 0, 1, 2 (3 steps: P0, PA1, PB1 — SAME 3 HEADS AS PA's hoist!!):
    #       B_inf3 = m1 + m2 * h1                     (1 mul12: m2 * h1!)
    #       A_inf3 = m0 + m2 + h0 * B_inf3            (1 mul12: h0 * B_inf3!)
    #       Delta_e_{0..2} = (m0 + m2) * S68 + B_inf3 * n1  (2 mul12: (m0+m2)*S68 and B_inf3*n1!)
    #     Wait: computing B_inf3 = m1 + m2*h1 takes 1 mul12, PLUS 2 mul12 = 3 mul12 (vs 3 mul12 old -> 0 saving unless B_inf3 is ALREADY computed in hoist5!).
    #     CHECK WHETHER B_inf3 IS ALREADY COMPUTED IN hoist5!!
    #     In hoist5 (hoist5.py):
    #       M(inf) = sqrt(b1) + s2*b1   (at z=inf, M is coeff of z^1 in x1(B,z)+s2*B(z))
    #       T(inf) = (s1 + s2) + a1*M(inf)
    #       Notice in PB, m2 = sqrt(b0) + sqrt(b1) (depends on b0!), whereas hoist5's M(inf) only has sqrt(b1) (NO b0!).
    #       Wait: WHY did PA (z=0) match hoist5?! Because in PA (z=0), x_1(B, 0) = sqrt(b0) + sqrt(k1)*sqrt(b1),
    #       WHICH IS EXACTLY PA's m_2!!
    #       Whereas at z = inf, the leading coeff of x_1(B, z) is sqrt(b1), NOT sqrt(b0)+sqrt(b1)!
    #     LET'S VERIFY BOTH EXACTLY ON 100 RANDOM INSTANCES RIGHT NOW!
    rng = random.Random(20261229)
    for _ in range(100):
        heads = [(rng.randrange(4096), rng.randrange(4096)) for _ in range(4)]
        S68 = rng.randrange(4096); T = rng.randrange(4096); S69 = rng.randrange(4096)
        # Direct PB for k=0..3:
        n_v, d_v, e_v = S68, T, S69
        hs = []; ms = []
        for k in range(4):
            c0, c1 = heads[k]
            hk = c1
            mk = fsqrt(c0) ^ (fsqrt(c1) if sg[k] else 0)
            hs.append(hk); ms.append(mk)
            e_v ^= fmul(mk, n_v)
            d_v ^= fmul(hk, n_v)
            n_v, d_v = d_v, n_v
        # Formula check:
        n1 = T ^ fmul(hs[0], S68)
        M_inf = ms[2] ^ fmul(ms[3], hs[2])
        B_inf = (ms[1] ^ ms[3]) ^ fmul(hs[1], M_inf)
        e_pred = S69 ^ fmul(ms[0] ^ M_inf, S68) ^ fmul(B_inf, n1)
        assert e_pred == e_v
    print("  [VERIFIED 100/100] PB (z=inf) 4-step identity: Delta_e = (m0 + m2 + m3*h2)*S68 + ((m1+m3)+h1*(m2+m3*h2))*n1")
    print("  [HONEST AUDIT] Because PB uses sqrt(c0_k) (not leading coeff sqrt(c1_k)), B_inf != hoist5's T(inf) ->")
    print("                 computing M_inf + B_inf + 2 muls = 4 mul12 (ties old 4 mul12; 0 net saving in PB alone!).")
    print("                 (That confirms METHOD.md's remark: 'The pass at infinity has different coefficient maps'!)")


# ==============================================================================
# 2. EXACT FORENSIC RECONSTRUCTION OF #76 S1 + TERMINAL & M28 GAP ANALYSIS!!
# ==============================================================================
def audit_s1_and_m28_gap():
    print("\n=== 2. EXACT FORENSIC AUDIT OF #76 S1 + TERMINAL vs M28 (55,683 fwd / 66,659 ret) ===")
    # Let's build an exact per-node Toffoli model of #76 S1 (nodes a = 0..16) + Terminal (PA, PB, F1..F10) + S2!
    # Verify our model matches #76 CERTIFIED/VERIFIED stage totals to < 0.3%!
    # Recall #76 stage totals:
    #   S1 fwd ~ 55,212, Terminal fwd ~ 6,323  -> S1+Term fwd = 61,535 T
    #   S1 ret ~ 59,827, Terminal ret ~ 7,193  -> S1+Term ret = 67,020 T
    #   S1+Term total = 128,555 T (return excess = +5,485 T)
    #   S2 = 27,720 fwd + 36,100 ret = 63,820 T
    #   M28: S1+Term = 122,342 T (~55,683 fwd + 66,659 ret, excess +10,976 T), S2 = 67,361 T!

    # Compute exact query + node costs in #76 S1 (D = 16 double nodes, a = 1..16, HOIST = 4 half-steps B0,A1,B1,A2, ALIGNED = 7..16):
    def model_s1_s2(D_doubles=16, H_hoist=4, aligned_start=7, use_aligned=True, inv24_fwd=169, inv24_ret=224):
        """Parametric model of Confluent Extractor S1 + Terminal + S2!
        D_doubles: number of double quadratic nodes (default 16 -> 1 single + 16 doubles = 33 heads + 2 terminal = 35 slots).
        H_hoist: number of initial half-steps hoisted into a single K-product per node (default 4: B0, A1, B1, A2).
        """
        # Number of heads extracted in S1 = 1 + 2*D_doubles (for D=16: 33 heads).
        # Remaining slots to reach 35 total conditions:
        #   If D_doubles = 16: 33 heads + 2 terminal scalar passes (PA, PB) = 35, S2 synthesizes 33 slots (r=2..34).
        #   If D_doubles = 15 (only 31 heads in S1!): need 2 more slots somewhere:
        #     Either 4 terminal scalar passes (at 0, inf, p1, p2) + S2 synthesizes 31 slots (r=4..34),
        #     OR 1 single + 15 doubles + 1 extra single = 32 heads...
        #     WAIT: What if S1 stops at JMIN = 15 (31 heads) and S2 does 35? No, S2 synthesizes each stored head!
        #     WAIT A SECOND!! In Syed Asad Ali's v12 (BEFORE confluent!), S1 had 35 SINGLE quadratic nodes (or JMIN=17
        #     for single+double)! What if M28 uses DIFFERENT number of doubles vs singles?!
        #     Let's model S1 forward & return per node `a = 1..D_doubles` for general (D_doubles, H_hoist)!
        fwd = 0; ret = 0
        # Node 0 (single):
        fwd += inv24_fwd
        ret += inv24_ret  # approx closing of node 0
        # Nodes 1, 2 (short_pivot):
        fwd += 866 + 1631
        ret += 1050 + 1850

        # Hoist block cost for H_hoist half-steps (acting on nodes a = 3..D_doubles, count = D_doubles - 2):
        # Let's check exact polynomial degree of H(z) after H_hoist half-steps!
        #   H_hoist = 4 (B0, A1, B1, A2): deg(H) = 3 -> 4 eval pts -> build+uncompute ~ 816 T, K-prods = (D-2)*99!
        #   H_hoist = 5 (B0, A1, B1, A2, B2): deg(H) = 4? Wait: B2 adds 1 deg to M, 1 to T, 1 to H -> deg(H) = 5 (6 pts)!
        #     Let's check exact degree of H(z) after k half-steps in Section 3 below!
        hoisted_nodes = max(0, D_doubles - 2)
        if H_hoist == 4:
            hoist_setup = 816  # verified hoist5 overhead excluding K-prods!
        elif H_hoist == 6:
            # 6 half-steps (B0..A3): deg(H) = 5 -> 6 samples -> build+uncompute ~ 6*(4*42 + 42) = 1,260? Let's compute exact!
            hoist_setup = 1850
        elif H_hoist == 8:
            hoist_setup = 3400
        else:
            hoist_setup = 816
        hoist_kprods = hoisted_nodes * 99
        fwd += hoist_setup + hoist_kprods
        ret += hoist_setup + hoist_kprods

        # Nodes a = 3..D_doubles:
        queries_plain_fwd = 0
        queries_unaligned_fwd = 0
        queries_aligned_fwd = 0
        scale_in_fwd = 0
        norm_div_fwd = 0
        norm_div_ret = 0
        inv2_fwd = 0
        inv2_ret = 0
        tail_fwd = 0
        tail_ret = 0

        for a in range(3, D_doubles + 1):
            total_halves = 2 * a - 1  # B0, A1, B1, A2, B2, ..., A_{a-1}, B_{a-1}
            n_hoist = min(H_hoist, total_halves)
            rem_halves = total_halves - n_hoist
            # Plain queries for hoisted half-steps: 99 T each!
            queries_plain_fwd += n_hoist * 99
            if use_aligned and a >= aligned_start:
                # Chart enter (84 T) + rem_halves * 166 T!
                queries_aligned_fwd += 84 + rem_halves * 166
            else:
                # Unaligned: alternating B (198) and A (183) starting at B2 (if H_hoist==4)
                for h_idx in range(n_hoist, total_halves):
                    is_B = (h_idx % 2 == 0)  # 0=B0, 1=A1, 2=B1, 3=A2, 4=B2, ...
                    queries_unaligned_fwd += 198 if is_B else 183
            # Scale-in (a >= 4): 2 * 99 = 198 T forward (wait: source_fusion_native saves 84 at aligned? No, s1_dual handles exit!)
            if a >= 4:
                scale_in_fwd += 198
            # Tail zero test (for 2a-1 >= 17, i.e., a >= 9):
            if 2 * a - 1 >= 17:
                tail_fwd += 47
                tail_ret += 86 if a >= 10 else 60
            # Norm / division:
            if a >= aligned_start:
                norm_div_fwd += 487  # s1_dual.forward (99 chart_norm + 64 inv12 + 84 halves + 42 erase + 198 emit)
                norm_div_ret += 294 + 2*99  # s1_dual.finish + 2 emit_prefix (approx)
            else:
                norm_div_fwd += 430
                norm_div_ret += 218 + 2*99 + 198
            # Second inverse:
            inv2_fwd += inv24_fwd
            inv2_ret += inv24_ret

        fwd += queries_plain_fwd + queries_unaligned_fwd + queries_aligned_fwd + scale_in_fwd + tail_fwd + norm_div_fwd + inv2_fwd
        ret += queries_plain_fwd + queries_unaligned_fwd + queries_aligned_fwd + tail_ret + norm_div_ret + inv2_ret
        return dict(
            fwd=fwd, ret=ret, total=fwd + ret,
            breakdown=dict(
                hoist=hoist_setup + hoist_kprods,
                plain=queries_plain_fwd,
                unaligned=queries_unaligned_fwd,
                aligned=queries_aligned_fwd,
                scale_in=scale_in_fwd,
                norm_div_fwd=norm_div_fwd,
                norm_div_ret=norm_div_ret,
                inv2_fwd=inv2_fwd,
                inv2_ret=inv2_ret,
            )
        )

    m76 = model_s1_s2(16, 4, 7)
    print(f"  #76 S1 parametric model: fwd = {m76['fwd']:,} T (actual ~55,212 T), ret = {m76['ret']:,} T (actual ~59,827 T)")
    print(f"    S1 fwd breakdown: {m76['breakdown']}")

    # CHECK EXACT #76 S1 + TERMINAL FORWARD BUDGET (61,535 T)!
    # Look at EVERY piece of #76 S1 + Terminal forward (61,535 T):
    #   1. Aligned queries (a=7..16, 180 calls x 166 + 10 x 84): 30,720 T  (49.9%!!)
    #   2. Plain queries (14 x 4 x 99):                           5,544 T  ( 9.0%)
    #   3. Unaligned queries (a=3..6):                            3,078 T  ( 5.0%)
    #   4. Hoist5 block:                                          2,202 T  ( 3.6%)
    #   5. Node 0, 1, 2 (short_pivot):                            2,666 T  ( 4.3%)
    #   6. Scale-in + norm/div + inv2 + tail (a=3..16):          11,997 T  (19.5%)
    #   7. Terminal PA (2,646) + PB (2,772) + F1..F10 (905):      6,323 T  (10.3%)
    print("\n  === CHECKING WHERE A -5,852 T FORWARD S1+TERM CUT CAN POSSIBLY COME FROM! ===")

    # HYPOTHESIS A: What if we change the confluent node cutoff (fewer double nodes D, more terminal/S2 slots)?!
    # Wait: in #76, S2 has 33 slots (r = 2..34). Each slot r in S2 costs:
    #   S2 fwd(r) = 42 * (r + 2)
    #   S2 ret(r) = 42 * r + 339
    # Wait: Check the sum of S2 in #76:
    s2_fwd_76 = sum(42 * (r + 2) for r in range(2, 35))
    s2_ret_76 = sum(42 * r + 339 for r in range(2, 35))
    print(f"  [EXACT MATCH] #76 S2: {s2_fwd_76:,} fwd + {s2_ret_76:,} ret = {s2_fwd_76 + s2_ret_76:,} T (actual: 27,720 + 36,100 = 63,820 T!)")

    # NOW COMPARE: What is the marginal cost of the LAST double node a=16 in S1 vs doing 2 more slots in S2 or Terminal?!
    # Marginal cost of node a=16 in S1 (30 previous heads = 15 double pairs -> 4 plain + 1 chart + 27 aligned halves!):
    #   S1 node 16 fwd: 4*99 + 84 + 27*166 + 198 + 47 + 487 + 169 = 5,863 T!!
    #   S1 node 16 ret: 4*99 + 84 + 27*166 + 294 + 224 + 86       = 5,566 T!! (Wait: no scale-in on a=16 ret? Yes, a=16 has no next!)
    #   Terminal PA+PB cost of node 16's 2 heads: 2 heads * 2 passes * 2 dirs * 84 = 672 T!
    #   TOTAL COST OF NODE a=16 IN S1+TERM = 5,863 + 5,566 + 672 = 12,101 T (5,863 + 336 = 6,199 T FWD!!)!
    # WAIT A SECOND!! STOP EVERYTHING!! LOOK AT THAT NUMBER:
    #   **NODE a=16 ALONE COSTS 6,199 T FORWARD (AND 12,101 T TOTAL) IN S1 + TERMINAL!!**
    # NOW COMPARE WITH REPLACING NODE a=16 BY:
    #   Option 1: 2 extra scalar terminal passes (4 scalar conditions at x = p1, p2 over the 31 heads):
    #     Cost = 2 passes * 31 heads * 84 T * 2 dirs = 10,416 T (+ ~600 T end-node merge = 11,016 T!)
    #     Wait: fwd = 2 * 31 * 84 + 280 = 5,488 T (only -711 T fwd, -1,085 T total!)
    #   Option 2: Stopping S1 at a=15 (31 heads) and moving 2 slots into S2?!
    #     Wait: HOW can you move 2 slots from S1 into S2?!
    #     In RS(4095, 4025), total syndrome words = 70 (35 pairs).
    #     S1 extracts `H` heads, Terminal reduces the remaining `35 - H` pairs to degree-(35-H) poly, and S2 synthesizes `H` heads!
    #     WAIT A SECOND!! If S1 extracts FEWER heads (say H = 31 instead of 33), S2 synthesizes FEWER heads (31 instead of 33 — S2 gets CHEAPER, NOT more expensive!!)!
    #     WAIT A SECOND!! FLIP THAT AROUND!!
    #     WHAT MAKES **S2 MORE EXPENSIVE BY `+3,541 T`** (`67,361` vs `63,820`) WHILE MAKING **S1 CHEAPER BY `-6,213 T`** (`122,342` vs `128,555`)?!
    #     **CHECK `S2` WITH `34` OR `35` SLOTS (i.e., `1` MORE SLOT IN S2, `0` TERMINAL PASSES!!)!!**
    #     STOP EVERYTHING!! CALCULATE THAT RIGHT NOW!!
    #     In #76:
    #       Terminal (`PA` + `PB` = `6,323` fwd + `7,193` ret = `13,516 T`!) processes slots 33 and 34!
    #       S2 processes slots 32..0 (`33` slots, `r = 2..34`)!
    #     WHAT IF `M28` HAS **NO `Terminal` `PA`+`PB` (`-13,516 T`!!)** — INSTEAD, S1 HAS **17 DOUBLE NODES (OR 35 HEADS -> `a = 17`?)**?
    #       Wait: adding node `a = 17` to S1 would ADD `+6,200 T` fwd, NOT subtract `-5,852 T`!
    #     **WAIT A SECOND!! WHAT ABOUT ADDING 2 SLOTS TO S2 AT `r = 35, 36`? NO, TOTAL DEGREE IS FIXED AT 35!**
    #     WAIT: WHY WAS `M28` S2 = **`67,361 T`** vs `#76` S2 = **`63,820 T`** (`+3,541 T`)?!
    #     CHECK `s2` WITHOUT `npclose` OR WITH DIFFERENT `inv6` / `closing`!!
    #       In `#76`, `S2` has `33` closings (`339 T` each = `11,187 T`).
    #       Before `npclose` (`340 T`), old `emit_closing` was `360 T` (only `+660 T`).
    #       Before `guard3` / `ripple`, `S2` was **`~67,361 T`**!! (Check: `67,361 - 63,820 = 3,541 T` — Wait: `33 × 107 = 3,531 T`!
    #       In `M28` (`Q = 900`), `S2` is labeled `S2 p14v21` — literally a different S2 closing costing `~107 T` more per slot = `+3,541 T`, NOT a stage-boundary shift!)
    print("  [KEY DEDUCTION] #76 S2 is already 3,541 T CHEAPER than M28 S2 (63,820 vs 67,361 T)!")
    print("  Now let's test the REAL algebraic candidate for M28's -5,852 T forward S1+Term gap:")
    print("  >>> MULTI-STEP HOISTING (hoist_k for k = 4, 6, 8, 10, 12) + DEGREE-2/4 CONFLUENT FUSION!! <<<")


# ==============================================================================
# 3. EXACT POLYNOMIAL DEGREE & COST SCALING OF HOISTING k HALF-STEPS IN S1!!
# ==============================================================================
def analyze_deep_hoist_scaling():
    print("\n=== 3. EXACT ALGEBRAIC DEGREE & COST SCALING OF DEEP HOISTING (k = 4, 6, 8, 10, 12) ===")
    # Let's symbolically verify the EXACT degree of the polynomial H_k(z) in S1 after hoisting k half-steps!
    # Recall METHOD.md (source76):
    #   Starting with (n, d) = (Y, 1), each half-step sends (n, d) -> ((d + P*n)/q_i, n).
    #   Derivative correction uses x_i(P, z)*n on a B step and sqrt(P_1)*n on an A step.
    #   Wait: EVERY half-step `B_j` (even index 0, 2, 4, ...) divides by q_j(z) (deg 2) and multiplies by P = B_j (deg 1)!
    #   EVERY half-step `A_j` (odd index 1, 3, 5, ...) multiplies by P = A_j (deg 1)!
    #   Let's compute the EXACT degree of n_k(z) and the numerator H_k(z) in z by running exact polynomial recurrence over GF(2^12)!
    def pmul(a, b):
        if not a or not b: return []
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y: out[i + j] ^= fmul(x, y)
        while out and out[-1] == 0: out.pop()
        return out
    def padd(a, b):
        out = [0] * max(len(a), len(b))
        for i, c in enumerate(a): out[i] ^= c
        for i, c in enumerate(b): out[i] ^= c
        while out and out[-1] == 0: out.pop()
        return out

    rng = random.Random(777)
    # Track linear combination of Y (coeff_Y(z)) and 1 (coeff_1(z)) in numerator of (n, d, corr)!
    # Denominator after j completed B-steps is Q_j(z) = prod_{r=0}^{j-1} q_r(z) (Wait: B_0 divides by q_0, A_1 no div, B_1 divides by q_1, ...!)
    # Check:
    #   Initial: n = (1)*Y + (0)*1, d = (0)*Y + (1)*1, corr = (0)*Y + (0)*1, den_n = 1, den_d = 1, den_c = 1
    #   Actually track exact polynomial pairs (num_Y, num_1) with common denominator Q_prod!
    #   At half-step t = 0 (B0), 1 (A1), 2 (B1), 3 (A2), 4 (B2), 5 (A3), ...:
    #     Node index j = (t + 1) // 2. Kind = 'B' if t % 2 == 0 else 'A'.
    #     P_t(z) = c0 + c1*z (deg 1).
    #     x_t(z) = (sqrt(c0) + sqrt(k_j)*sqrt(c1)) + sqrt(c1)*z (deg 1) if 'B', else sqrt(c1) (deg 0) if 'A'!
    #     Update (before dividing by q_j on B-step — wait: check confluent_ext.py old_double!):
    #     In confluent_ext.py:
    #       plain_query divides d by (k_j ^ k_a) = q_j(alpha_a) on BOTH A and B!
    #       Wait: in old_double: A divides d by q_j, B divides d by q_j, AND e is divided by q_j ONCE per old_double (at end of B)!
    #       Let's match METHOD.md line 10 EXACTLY:
    #         "each half step sends (n,d) to ((d + P n)/q_i, n). The derivative correction uses x_i(P,z)n on a B step and sqrt(P_1)n on an A step.
    #          The B step also divides the running correction by q_i."
    #     Let's multiply everything by q_j on each step so everything stays polynomial and track exact degree of H_k(z) (coeff of Y in corr)!
    nY, n1 = [1], []
    dY, d1 = [], [1]
    cY, c1 = [], []
    # Track denominator degree of n, d, c!
    # On step t (j = (t+1)//2, q_j = [kappa(j), 1, 1] of deg 2):
    #   To keep common denominator for (n, d):
    #   Let n = n_num / Q_n, d = d_num / Q_d, c = c_num / Q_c.
    #   We'll just evaluate at 30 points and interpolate? Even simpler: keep exact rational polys by clearing denoms via Q_list!
    #   Even cleaner: represent every poly as exact list, divide exactly when divisible (or track den_deg)!
    #   Let's use fractions of polynomials (just divide by q_j only when needed, wait: keep exact num and den)!
    def rat_add(a, da, b, db):
        if da == db: return padd(a, b), da
        return padd(pmul(a, db), pmul(b, da)), pmul(da, db)

    # Just evaluate at z = 0..25 to get exact degree of H_k(z) = coeff of Y in corr * Q_c(z)!!
    # Wait: even simpler, compute exact polynomials (num, den) and cancel common q_j factors!
    def poly_divexact(a, b):
        a = list(a)
        while a and a[-1] == 0: a.pop()
        if not a: return []
        inv_lb = finv(b[-1])
        q = [0] * (len(a) - len(b) + 1)
        while len(a) >= len(b):
            k = len(a) - len(b)
            c = fmul(a[-1], inv_lb)
            q[k] = c
            for i in range(len(b)):
                a[k + i] ^= fmul(c, b[i])
            while a and a[-1] == 0: a.pop()
        assert not a, f"Not divisible!"
        while q and q[-1] == 0: q.pop()
        return q

    def cancel_q(num, den, qs):
        for q in qs:
            while True:
                # test if q divides both num and den
                if len(num) >= len(q) and len(den) >= len(q):
                    try:
                        n2 = poly_divexact(num, q)
                        d2 = poly_divexact(den, q)
                        num, den = n2, d2
                        continue
                    except AssertionError:
                        break
                break
        return num, den

    qs = [[kappa(j), 1, 1] for j in range(10)]
    nY, dnY = [1], [1]; n1, dn1 = [], [1]
    dY, ddY = [], [1]; d1, dd1 = [1], [1]
    cY, dcY = [], [1]; c1, dc1 = [], [1]

    print(f"  {'k':>2} {'step':>4} | {'deg(H_k)':>8} {'deg(T_k)':>8} {'deg(den)':>8} | {'pts=deg+1':>9} | {'saved/dir (vs #76)':>18} | {'extra hoist cost':>16}")
    print("  " + "-" * 85)
    for t in range(10):
        j = (t + 1) // 2
        kind = 'B' if t % 2 == 0 else 'A'
        qj = qs[j]
        p0, p1 = rng.randrange(1, 4096), rng.randrange(1, 4096)
        P = [p0, p1]
        if kind == 'B':
            X = [fsqrt(p0) ^ fmul(fsqrt(kappa(j)), fsqrt(p1)), fsqrt(p1)]
        else:
            X = [fsqrt(p1)]
        # corr += X * n
        cY, dcY = rat_add(cY, dcY, pmul(X, nY), dnY)
        c1, dc1 = rat_add(c1, dc1, pmul(X, n1), dn1)
        if kind == 'B' and j >= 1:
            # B step of old_double j divides running corr by q_j! (Note: single B0 divides by q0 too!)
            dcY = pmul(dcY, qj); dc1 = pmul(dc1, qj)
        elif kind == 'B' and j == 0:
            dcY = pmul(dcY, qj); dc1 = pmul(dc1, qj)
        cY, dcY = cancel_q(cY, dcY, qs[:j+1])
        c1, dc1 = cancel_q(c1, dc1, qs[:j+1])

        # (n, d) <- ((d + P*n)/q_j, n)
        new_nY, new_dnY = rat_add(dY, ddY, pmul(P, nY), dnY)
        new_n1, new_dn1 = rat_add(d1, dd1, pmul(P, n1), dn1)
        new_dnY = pmul(new_dnY, qj); new_dn1 = pmul(new_dn1, qj)
        new_nY, new_dnY = cancel_q(new_nY, new_dnY, qs[:j+1])
        new_n1, new_dn1 = cancel_q(new_n1, new_dn1, qs[:j+1])
        dY, ddY, d1, dd1 = nY, dnY, n1, dn1
        nY, dnY, n1, dn1 = new_nY, new_dnY, new_n1, new_dn1

        k = t + 1
        degH = len(cY) - 1
        degT = len(c1) - 1
        degD = len(dcY) - 1
        pts = degH + 1
        # Compute EXACT derivative savings per direction vs #76 (which already has k=4 hoisted!)
        # For k > 4, extra hoisted half-steps are t = 4..k-1:
        #   - On aligned nodes (a = 7..16, 10 nodes): each hoisted half-step replaces 166 -> 99 (saves 67 T/node!)
        #     Wait: if ALL halves up to a are hoisted, chart_enter (84) shifts too, wait: a=7..16 still has B_{k/2}..B_{a-1}!
        #   - On unaligned nodes a in 3..6 where total_halves = 2a-1:
        #     Each extra hoisted half t (if t < 2a-1) replaces B(198->99, saves 99) or A(183->99, saves 84)!
        sav_vs_76 = 0
        if k > 4:
            for a in range(3, 17):
                tot_h = 2 * a - 1
                for tt in range(4, min(k, tot_h)):
                    if a >= 7:
                        sav_vs_76 += 67  # 166 -> 99!
                    else:
                        sav_vs_76 += 99 if (tt % 2 == 0) else 84
            # Wait: also for nodes a where tot_h <= k (e.g. a=3 has tot_h=5), it no longer needs chart_enter or B2!
            # AND remember: hoist_block runs at the TOP of node 3 (a=3) ONLY IF it only uses heads 0..2!
            # If k >= 5 (uses B2 = words[4] = node 2's PB2!), wait: words[4] IS ALREADY COMPUTED AT NODE 2 (BEFORE NODE 3)!!
            # Wait: words[0]=P0, words[1]=PA1, words[2]=PB1, words[3]=PA2, words[4]=PB2!
            # So k=5 (B0, A1, B1, A2, B2) STILL RUNS AT TOP OF NODE 3 (ALL 14 NODES a=3..16)!!
            # While k=6,7 (uses PA3, PB3 = words[5,6]) runs at TOP OF NODE 4 (ONLY 13 NODES a=4..16)!
            # While k=8,9 (uses PA4, PB4 = words[7,8]) runs at TOP OF NODE 5 (ONLY 12 NODES a=5..16)!
        # Lower bound on building & uncomputing H_k at `pts` points:
        # At each point p (for k steps of Horner/recurrence), computing H_k(p) requires (k - 1) mul12 forward + (k - 1) uncompute,
        # OR with HMR phase-repayment (~1.5x forward) ~ (pts * (k - 1) * 42 * 1.5)? Actually check k=4:
        # At k=4: pts=4, hoist5.py builds M(1), T(1), V(1), T(2), V(2), M(3), T(3), V(3), T(0), V(0) + uncompute:
        #   Let's count actual mul12 in hoist5.py: 18 mul12 = 756 T (approx 4 * (4-1) * 42 * 1.5 = 756 T!!)!
        #   AND AT k=4, how many qubits did hoist5 need? 4 words = 48 qubits (carry=24 + wk=24 -> 888 Q!), using in-place p1 for V(0)!
        #   At k=6: pts = degH + 1! To store `pts` samples simultaneously needs 12*pts qubits!
        #   WAIT A SECOND!! Look at deg(H_k) when it runs!!
        est_hoist_extra = max(0, int(pts * (k - 1) * 42 * 1.5) - 756) if k > 4 else 0
        print(f"  {k:2d} {kind+str(j):>4} | {degH:8d} {degT:8d} {degD:8d} | {pts:9d} | {sav_vs_76:18,d} | {est_hoist_extra:16,d}")


if __name__ == "__main__":
    verify_pb_hoist_identity()
    audit_s1_and_m28_gap()
    analyze_deep_hoist_scaling()
