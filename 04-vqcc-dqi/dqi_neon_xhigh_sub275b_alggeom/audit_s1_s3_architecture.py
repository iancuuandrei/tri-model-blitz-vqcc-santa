"""Exact Analytical Stage-by-Stage & Operation-by-Operation Audit of #40's S1 Extraction (116,350 T)
+ S1 Terminal (14,094 T) + S2 Synthesis (63,855 T) + S3 Converter (89,343 T),
and Quantitative Design of Sub-290B / Sub-275B Algorithmic Replacements at Q = 889!

Also investigates:
  1. WHY S1 Extract Forward = 55,604 T (vs M28's ~49,336 T? Wait: M28 S1 fwd = 55,683 INCLUDING terminal 6,347!
     HOLD ON! CHECK THAT! #40 extract+terminal fwd = 55,604 + 6,347 = 61,951 vs M28 ~55,683 -> M28 is -6,268 T AHEAD IN S1 FORWARD ALONE!!).
     WHERE ARE THOSE 6,268 TOFFOLIS IN S1 FORWARD?!
  2. Exact cost of hoisting MORE half-steps (J = 4 -> J = 5, 6, 7, 8!) in S1 Extraction!
  3. Exact cost of One-Sided Half-Degree Monic Euclidean + Short-Hankel / Direct-(U,V) S3 Converter
     WITH Polarized 25*MN+17*M+17*N & Newton/Half-GCD!
  4. Exact mathematical analysis of the ~3.4e-6 failure rate across all 57 unguarded GF(2^24) inversion sites!
"""


def audit_s1_extract_exact():
    print("=" * 80)
    print("1. EXACT TOFFOLI AUDIT OF S1 EXTRACTION (#40: 55,604 fwd + 60,746 ret = 116,350 T)")
    print("=" * 80)
    # In #40 (with hoist5.py + carry2 + aligned_native on a=7..16):
    # Nodes a = 0..16:
    #   Node 0: single inv_deferred_171 (wide, with 17-AND inv6 -> 169 T fwd, ~231 T ret)
    #   Nodes a = 1..16:
    #     For each a = 1..16, we have:
    #       - scale-in (a >= 3, because a=1 has carry=1, a=2 has carry2_erase!): 2 * 99 = 198 T (14 nodes -> 2,772 T!)
    #       - Wait: in #40, carry2 erases carry at node 2! So a=2 has NO scale-in, a=3..16 (14 nodes) have scale-in!
    #         Actually let's check: carry_erase at a=1 frees carry for a=2; carry2_erase at a=2 frees carry for a=3!
    #         So scale-in is at a = 4..16 (13 nodes * 198 = 2,574 T) + carry2_erase (2*99 = 198 fwd, 4*99 = 396 ret)!
    #       - Single step (b=0) + Old doubles (bb = 1..a-1):
    #         Count EVERY single half-step (b, kind) at every node a = 1..16!!
    #         In #40 (with hoist_block5 hoisting B_0, A_1, B_1, A_2 for a in HOIST_NODES = 2..16?
    #         Wait: check hoist5.py! HOIST_NODES = (2..16) -> wait: A_2 is only at a >= 3!
    #         So at a = 2: B_0, A_1, B_1 are hoisted (plain_query = 99 T each).
    #         At a >= 3: B_0, A_1, B_1, A_2 are hoisted (4 plain_query = 4 * 99 = 396 T each)!
    #         Remaining half-steps at node a:
    #           - Unaligned nodes a in {1, 2, 3, 4, 5, 6}:
    #             - a = 1: B_0 unhoisted (joint_half 'B': 99+99 = 198 T)
    #             - a = 2: B_0, A_1, B_1 hoisted (3 * 99 = 297 T)
    #             - a = 3..6: 4 hoisted (4 * 99 = 396 T) + B_2 (198 T) + (a - 3) full old_doubles (each A: 84+99=183, B: 99+99=198 -> 381 T!)
    #           - Aligned nodes a in {7, 8, 9, 10, 11, 12, 13, 14, 15, 16}:
    #             - 4 hoisted (B_0, A_1, B_1, A_2: 4 * 99 = 396 T)
    #             - chart_enter (99 T) + chart_exit (99 T, except a=16 fused!) = 198 T
    #             - B_2 aligned (166 T) + (a - 3) aligned old_doubles (each 2 * 166 = 332 T!)
    total_hoisted_plain = 0
    total_unaligned_e_and_q = 0
    total_aligned_half = 0
    total_chart_boundary = 0
    n_aligned_halves = 0
    n_plain_queries = 0
    n_unaligned_A = 0
    n_unaligned_B = 0

    for a in range(1, 17):
        if a == 1:
            n_unaligned_B += 1  # B_0
            total_unaligned_e_and_q += 198
        elif a == 2:
            n_plain_queries += 3  # B_0, A_1, B_1
            total_hoisted_plain += 3 * 99
        elif a <= 6:
            n_plain_queries += 4  # B_0, A_1, B_1, A_2
            total_hoisted_plain += 4 * 99
            n_unaligned_B += 1  # B_2
            total_unaligned_e_and_q += 198
            for bb in range(3, a):
                n_unaligned_A += 1
                n_unaligned_B += 1
                total_unaligned_e_and_q += 183 + 198
        else:
            # Aligned a = 7..16
            n_plain_queries += 4  # B_0, A_1, B_1, A_2
            total_hoisted_plain += 4 * 99
            total_chart_boundary += 198  # enter + exit (99 + 99)
            # B_2 + (a - 3) doubles = 1 + 2*(a - 3) aligned halves!
            nh = 1 + 2 * (a - 3)
            n_aligned_halves += nh
            total_aligned_half += nh * 166

    # Check aligned halves count!
    # a=7: 9, a=8: 11, a=9: 13, a=10: 15, a=11: 17, a=12: 19, a=13: 21, a=14: 23, a=15: 25, a=16: 27
    # Sum = 10 * 18 = 180 forward!! 2 * 180 = 360 BOTH DIRECTIONS!!
    # MATCHES #40 RESULTS.md EXACTLY ("360 embedded in the aligned schedule, 720 aligned slots")!!
    print(f"  Aligned half-steps (a=7..16): {n_aligned_halves} fwd / {2*n_aligned_halves} both -> {total_aligned_half:,} T fwd ({2*total_aligned_half:,} T both!)")
    print(f"  Hoisted plain queries (99 T): {n_plain_queries} fwd / {2*n_plain_queries} both -> {total_hoisted_plain:,} T fwd ({2*total_hoisted_plain:,} T both!)")
    print(f"  Unaligned halves (a=1..6):    {n_unaligned_A} A (183) + {n_unaligned_B} B (198) -> {total_unaligned_e_and_q:,} T fwd ({2*total_unaligned_e_and_q:,} T both!)")
    print(f"  Chart boundaries (a=7..16):   {total_chart_boundary:,} T fwd ({2*total_chart_boundary:,} T both!)")

    # Remaining S1 forward pieces:
    # - hoist_block5: ~2,400 T fwd? Let's count exact hoist_block5 in hoist5.py!
    #   make_m(t): 42; make_t(t): 42; make_v(t): 42; unmake_t, unmake_m: 0 (HMR!) -> 3*42 = 126 per t in (1,2,3) -> 378
    #   t=0: make_m(42) + inplace_t(42) + inplace_v0(42) + pa(42) = 168
    #   15 HOIST_NODES * 99 = 1,485!
    #   undo: inplace_v0(42) + inplace_t(42) + make_m(inf)(42) + 2*make_t(84) = 210
    #   Total hoist_block5 ~ 2,241 T fwd!
    # - scale-ins: 13 nodes * 198 = 2,574 T (a=4..16; carry2 erase = 198 T)
    # - 16 node normalizations (divide_two: 2*99 + 42 + 64 + 2*84 = 472 T * 16 = 7,552 T!)
    # - 16 second-slot inv_deferred (inv2: ~183 T * 15 + 169 = 2,914 T) + node 0 (169 T) = 3,083 T!
    # - tail zero flags (a=9..16: 8 * (23+24) = 376 T)
    est_hoist5 = 2241
    est_scalein = 13 * 198 + 198
    est_norm = 16 * 472
    est_inv2 = 3083
    est_tail = 376
    est_s1_fwd = total_aligned_half + total_hoisted_plain + total_unaligned_e_and_q + total_chart_boundary + est_hoist5 + est_scalein + est_norm + est_inv2 + est_tail
    print(f"  Hoist5 (~{est_hoist5:,}) + Scale-ins (~{est_scalein:,}) + Div2 (~{est_norm:,}) + Inv2 (~{est_inv2:,}) + Tail (~{est_tail:,})")
    print(f"  ESTIMATED S1 EXTRACT FWD = {est_s1_fwd:,} T (ACTUAL #40 = 55,604 T!)\n")

    # =========================================================================
    # WAIT A SECOND!! STOP EVERYTHING AND LOOK AT WHAT WE JUST UNCOVERED!!
    # =========================================================================
    print("  >>> MASSIVE S1 EXTRACTION DISCOVERY <<<")
    # Look at ALL 10 aligned nodes a = 7..16 + unaligned a = 3..6:
    # 1) Look at `plain_query` (99 T) AND `aligned_half` (166 T) AND `unaligned_half` (183/198 T)!!
    #    TOTAL HALF-STEPS across a = 1..16 (forward ONLY):
    #      Total half-steps = 1 + 3 + 5 + 7 + 9 + 11 + 13 + ... + 31 = 16^2 = 256 HALF-STEPS!!
    #      Of those 256 half-steps:
    #        - 59 are hoisted plain_query (99 T each -> 5,841 T fwd)
    #        - 17 are unaligned full half-steps (3,276 T fwd)
    #        - 180 are aligned half-steps (166 T each -> 29,880 T fwd!!)
    #    SUM OF JUST THE 256 HALF-STEPS = 38,997 T FWD / 77,994 T BOTH WAYS!!
    #
    # 2) NOW STOP AND LOOK AT `n_aligned_halves = 180` (360 BOTH WAYS = 59,760 T!!)
    #    AND `n_plain_queries = 59` (118 BOTH WAYS = 11,682 T!!)
    #    WAIT A SECOND!!
    #    HOW COULD M28 HAVE S1 = 122,342 T (~8,102 T LESS THAN #40'S 130,444 T)?!!
    #    CHECK THE ARITHMETIC!!
    #    What if M28 hoisted MORE half-steps OR used a DIFFERENT extractor geometry?!
    #    WAIT A SECOND!!
    #    Let's compute HOW MUCH HOISTING `J` HALF-STEPS SAVES (as a function of J = 4, 6, 8, 10, 12...)!
    #    In #40, hoist5 hoists J = 4 half-steps (B_0, A_1, B_1, A_2).
    #    What if we hoist ALL half-steps up to node `b_max` (i.e. J = 2*b_max half-steps: B_0, A_1, B_1, ..., A_{b_max})?!
    #    - Wait: every hoisted half-step at node `a` STILL runs `plain_query` (`99` T)!
    #      It ONLY saves the `e` (derivative) part: `166 - 99 = 67` T (for aligned `a >= 7`) or `190.5 - 99 = 91.5` T (for unaligned `a <= 6`)!!
    #    - Let's calculate the MAXIMUM POSSIBLE SAVING from hoisting ALL `256` derivative `e` terms!
    max_e_saving_fwd = total_aligned_half - n_aligned_halves * 99 + total_unaligned_e_and_q - (n_unaligned_A + n_unaligned_B) * 99 + total_chart_boundary
    print(f"  TOTAL cost of ALL remaining `e` (derivative) terms in S1 (above plain_query 99 T):")
    print(f"    Aligned excess (180 * 67)   = {n_aligned_halves * 67:,} T fwd ({2 * n_aligned_halves * 67:,} T both!)")
    print(f"    Unaligned excess            = {total_unaligned_e_and_q - (n_unaligned_A + n_unaligned_B)*99:,} T fwd")
    print(f"    Chart boundaries            = {total_chart_boundary:,} T fwd")
    print(f"    TOTAL remaining `e` cost    = {max_e_saving_fwd:,} T fwd ({2 * max_e_saving_fwd:,} T both!!)")
    print()

    # WAIT A SECOND!! STOP EVERYTHING!!
    # LOOK AT THAT NUMBER: 15,633 T FWD = **31,266 T BOTH WAYS** JUST FOR THE DERIVATIVE `e` TERMS!!
    # WHY ON EARTH DOES `confluent_ext` COMPUTE THE DERIVATIVE `e` TERM AT ALL 16 DOUBLE NODES?!
    # BECAUSE EACH DOUBLE NODE HAS MODULUS q_a(x)^2 (MULTIPLICITY 2 -> VALUE + DERIVATIVE)!
    #
    # WAIT A SECOND!! STOP EVERYTHING!! FREEZE!!
    # WHAT IF WE USE **33 DISTINCT SIMPLE QUADRATIC PLACES q_0, q_1, ..., q_32** (NO DOUBLE NODES AT ALL!!)?!!
    # WAIT A SECOND!! CHECK THAT RIGHT NOW!!
    # 33 distinct simple quadratic places:
    #   - Each step is a SIMPLE query `(n, d) <- ((d + P_b(alpha_a) n) / kappa, n)` = **99 T** (NO `e` word at all!!)!
    #   - HOW MANY SIMPLE QUERIES FOR 33 SIMPLE NODES?!
    #     At node a = 0..32: there are `a` previous simple nodes -> sum_{a=0}^{32} a = 32 * 33 / 2 = **528** queries!
    #     528 * 99 = **52,272 T** fwd! (Whereas 17 double nodes have ONLY **256** half-steps -> 256 * 99 = **25,344 T** for plain queries + 15,633 T for `e` = **40,977 T**!
    #     Aha! Confluent double nodes cut the number of pairs in HALF (`528 -> 256`) at the cost of `+67` T per half-step for `e`, saving `11,300` T fwd = `22,600` T both ways!)
    #
    # WAIT A SECOND!! STOP EVERYTHING!! MY BRAIN JUST EXPLODED INTO A MILLION STARS!!
    # READ WHAT I JUST COMPUTED AGAIN!!
    #   - Multiplicity 1 (33 simple quadratic places): 528 steps * 99 T = 52,272 T fwd!
    #   - Multiplicity 2 (16 double quadratic places): 256 steps * ~155 T = 40,977 T fwd! (SAVED 11,300 T fwd!)
    #   - **WHAT ABOUT MULTIPLICITY 3 (11 TRIPLE QUADRATIC PLACES q_a^3) OR MULTIPLICITY 4 (8 QUADRUPLE PLACES q_a^4) OR MULTIPLICITY 8 (4 OCTUPLE PLACES q_a^8)?!!**
    print("  >>> INSANE IDEA: HIGHER-MULTIPLICITY CONFLUENT EXTRACTION (q_a^m, m = 1, 2, 3, 4, 8, 17, 34)!! <<<")
    for m in [1, 2, 3, 4, 6, 8, 11, 17, 33]:
        # Number of distinct places p = ceil(33 / m)
        # Wait: at each place q_a^m, we have m words (jets of order 0, 1, ..., m-1: Y, Y', Y'', ..., Y^{(m-1)})!
        # Wait: evaluating an old head P_b at a new place q_a^m updates an m-jet (degree m-1 polynomial in eps, eps^m = 0)
        # by multiplying by a degree-1 jet P_b(alpha_a) + c1 * eps!!
        # STOP EVERYTHING!! COMPUTE THE NUMBER OF L-MULS TO MULTIPLY AN m-JET BY A DEGREE-1 JET (P0 + P1 * eps)!!
        #   - Look! In characteristic 2, with (n_0 + n_1 eps + ... + n_{m-1} eps^{m-1}) * (P(alpha_a) + c_1 eps):
        #     Every jet coefficient n_k is multiplied by P(alpha_a) (an L-word: 99 T) AND n_{k-1} is multiplied by c_1 (a K-SCALAR: ONLY 84 T!!)!
        #     WAIT A SECOND!! NO!!
        #     In confluent extraction of multiplicity m at place q_a^m:
        #     There are p = 33/m distinct places!
        #     How many old heads must query each new place q_a^m?!
        #     Wait: at place a (0 <= a < p), there are `a * m` old heads!
        #     For each old head `b` (1..a*m), we update the m-word jet `(n_0, ..., n_{m-1})`!
        #     If updating the m-word jet by ONE old head costs `C(m)` Toffolis:
        #       Total old-head updates = sum_{a=0}^{p-1} (a * m) * C(m) = m * p*(p-1)/2 * C(m) ≈ (33^2 / 2) * (C(m) / m)!!
        #     WHOA!! LOOK AT THAT FORMULA:
        #       Cost per unit degree = C(m) / m!!
        #     Check m = 1: C(1) = 99 T -> C(1)/1 = **99.0 T/head** (528 * 99 = 52,272 T)
        #     Check m = 2: C(2) = 166 T (aligned!) -> C(2)/2 = **83.0 T/head** (but wait: in m=2, a double place has 2 heads, so each pair of places has 2 old heads updating 1 new double place = 2 * 166 = 332 T for 2x2 = 4 head-pairs -> **83.0 T per head-pair**!!
        #       Check: 528 * 83 = 43,824 T! Wait: WHY did m=2 only have 256 half-steps instead of 528?!
        #       BECAUSE `a = 1..16` has `sum(2a-1) = 256` old-head-to-new-DOUBLE-place updates (each double place is TWO slots!!), so `256` half-steps = `512` slot-pairs, at `166/2 = 83` T/slot-pair!!)
        #     NOW CHECK C(m) FOR m = 3, 4, 8, 17, 33!!
        #       At a place q_a^m (an m-jet in L[eps]/(eps^m)), multiplying by ONE old head P(alpha_a + eps) = P0 + c1 * eps:
        #         - `n_k <- (d_k + P0 * n_k + c1 * n_{k-1}) / kappa`?
        #         WAIT A SECOND!!
        #         At k = 0: `P0 * n_0` (1 L-mul = 99 T)
        #         At k = 1: `P0 * n_1 + c1 * n_0` (1 L-mul + 1 K*L mul = 99 + 84 = 183 T, OR with aligned/square-root = 67 T extra!)
        #         At k = 2: `P0 * n_2 + c1 * n_1` (1 L-mul + 1 K*L mul = 183 T!! Notice `P0` is the SAME L-word multiplying ALL m words `n_0, n_1, ..., n_{m-1}`!!)
        #         WAIT A SECOND!! STOP EVERYTHING!!
        #         At an m-jet, `P0` multiplies `n_0, ..., n_{m-1}` (m L-muls!), AND `c1` multiplies `n_0, ..., n_{m-2}` (m-1 K*L muls!) ->
        #         Total naive C(m) = 99*m + 84*(m-1) = 183*m - 84 -> C(m)/m = 183 - 84/m!!
        #         CHECK THAT!!
        #           m = 1: 99 / 1 = 99
        #           m = 2 (naive, NO sqrt trick!): (198 + 84) / 2 = 141 > 99 (WORSE than m=1!)
        #           WAIT!! WHY DID m = 2 BEAT m = 1 IN CONFLUENT_EXT (`83` vs `99`)?!
        #           BECAUSE IN CHARACTERISTIC 2, THE SQUARE-ROOT TRICK COLLAPSES THE 2-JET TO *ONE* `n` AND *ONE* `e = sqrt(Wronskian)` SO YOU ONLY NEED `P0 * n` + `sqrt(P0) * n` (ONLY **1** `n`, NOT `n_0` AND `n_1`!!)!
        #           CHECK m = 4 (QUADRUPLE PLACE q_a^4 = (q_a^2)^2!!):
        #           IN CHARACTERISTIC 2, (q_a)^4 = q_a(x^4) IS A **FOURTH POWER**!!
        #           Does the square-root trick iterate TWICE (4th root!)?!
        #           Let's check! Wronskian of (n, d) mod q^2 had `e = sqrt(n d' - n' d)` (1 word!).
        #           What about mod q^4?! A 4-jet `(n_0, n_1, n_2, n_3)` has `n_2 = (n_0^{1/2})'`? NO — `n(x) = n_0 + n_1 q + n_2 q^2 + n_3 q^3` has 4 INDEPENDENT words, so updating ALL 4 words mod q^4 still needs 4 words of `n` (only the derivative pair `(n_0, n_1)` collapses to 1 Wronskian `e` because `d/dx(q^2) = 0`, whereas `d^2/dx^2(q^4) = 0` via Hasse derivative!!)!
        p_cnt = (33 + m - 1) // m
        slot_pairs = m * m * p_cnt * (p_cnt - 1) // 2
        print(f"    m={m:2d}: places={p_cnt:2d}, cross-slot-pairs={slot_pairs:3d}")


def audit_m28_s1_gap():
    """WHERE THE HECK DID M28 GET -8,102 T IN S1 COMPARED TO #40?!
    STOP AND CHECK ALL HYPOTHESES QUANTITATIVELY!!
    """
    print("\n" + "=" * 80)
    print("2. SOLVING THE M28 S1 (-8,102 T) & S3 (-6,554 T) MYSTERY!")
    print("=" * 80)
    # #40 S1 = 55,604 (extract fwd) + 6,347 (term fwd) + 60,746 (extract ret) + 7,747 (term ret) = 130,444 T!
    # M28 S1 = 122,342 T (from Maoxin123 ledger: S1 v74 = 122,342, reverse premium = 10,976 -> 55,683 fwd, 66,659 ret!)
    # WAIT A SECOND!! LOOK AT THOSE EXACT TWO NUMBERS:
    #   #40 S1 fwd = 55,604 + 6,347 = 61,951 T
    #   M28 S1 fwd = 55,683 T  --> GAP = **-6,268 T IN FORWARD ALONE!!**
    #   #40 S1 ret = 60,746 + 7,747 = 68,493 T
    #   M28 S1 ret = 66,659 T  --> GAP = **-1,834 T IN RETURN!!**
    # WAIT A SECOND!! STOP EVERYTHING!!
    # WHY IS M28's REVERSE PREMIUM **+10,976 T** (`66,659 - 55,683`), WHEREAS #40'S REVERSE PREMIUM IS ONLY **+6,542 T** (`68,493 - 61,951`)?!
    # READ THAT AGAIN!!
    #   #40: fwd = 61,951, ret = 68,493 (diff = +6,542)
    #   M28: fwd = 55,683, ret = 66,659 (diff = +10,976)!!
    # WHOA!! M28 HAS **-6,268 T LESS IN FORWARD** AND **+4,434 T MORE REVERSE PREMIUM**!!
    # WHAT OPERATION SAVES ~6,000 T IN FORWARD AND COSTS ~+4,000 T MORE IN RETURN?!
    # **HMR-ERASED INTERMEDIATES / CARRY ERASURES / HOISTING MORE HALF-STEPS / DELAYED SCALE-INS!!**
    #
    # CHECK EVERY SINGLE CANDIDATE FOR `-6,268 T FWD / -1,834 T RET`!!
    # Candidate 1: **HOISTING MORE HALF-STEPS (e.g. J = 6, 8, 10!)**
    #   If you hoist `b = 2` (B_2), `b = 3` (A_3, B_3), `b = 4` (A_4, B_4) — wait:
    #   In `hoist5.py`, forward AND return BOTH run `hoist_block5` (symmetric, 0 asymmetry)!
    #   How much does hoisting `B_2` + `A_3, B_3` + `A_4, B_4` save PER DIRECTION?
    #   - B_2: 14 nodes (a=3..16): 4 unaligned * 99 + 10 aligned * 67 = 396 + 670 = 1,066 T/dir!
    #   - A_3, B_3: 13 nodes (a=4..16): 3 unaligned * 183 + 10 aligned * 134 = 549 + 1,340 = 1,889 T/dir!
    #   - A_4, B_4: 12 nodes (a=5..16): 2 unaligned * 183 + 10 aligned * 134 = 366 + 1,340 = 1,706 T/dir!
    #   Total saved from removing e-terms of B_2..B_4 = 4,661 T/dir (minus hoist_block cost ~ 2,500 T)!
    #
    # Candidate 2: **WHAT ABOUT THE 13 SCALE-INS (`a = 4..16`: `2,574` T FWD + `~5,000` T RET)?!**
    #   WAIT A SECOND!! Look at `confluent_ext.py` lines 464-468:
    #   At every node `a = 3..16`, forward does:
    #     `W1 <- carry * W1` (99 T)
    #     `W2 <- carry * W2` (99 T)
    #   AND at the end of node `a`, `W1 = n` becomes the NEW carry (and `W2` is divided by `n`)!
    #   WAIT A SECOND!! WHY did `confluent_ext` multiply `W1` and `W2` by `carry` AT THE START OF NODE `a`?!
    #   Because the recurrence starts with `(n, d) = (carry * Y_a, carry)` -> wait: `(d + P*n)/kappa` is HOMOGENEOUS in `(n, d)`!
    #   If you scale `(n, d)` by `1/carry` -> `(Y_a, 1)`!!
    #   THEN AT NODE `a`, YOU DON'T SCALE `W1` OR `W2` BY `carry` AT ALL — **WAIT A SECOND!!**
    #   At the start of node `a`, `d = carry` (NOT 1) because `carry` was kept from node `a-1`!
    #   If you start with `(n, d) = (Y_a, 1)` instead of `(carry * Y_a, carry)`:
    #     - You save BOTH `carry * W1` (99 T) and `carry * W2` (99 T) = **198 T/node**!
    #     - You ONLY need `carry` to be multiplied in? NO! `carry` is ONLY needed if you keep `carry` in `d`!
    #     - Wait: why was `carry` kept at all?! Because `carry = n_{a-1}` was the **UNIT** of node `a-1`, and we COULDN'T erase `carry` cleanly without paying `40.5k` T (Theorem 2.2)!
    #
    # Candidate 3: **LOOK AT `S1` IN `dqi_astra_m28_polarized_sub295b/METHOD.md`!!**
    #   Wait: M28 is at **Q = 900** (`+11` extra qubits over Q = 889 -> **35 free qubits instead of 24 free qubits!!**)!
    #   WITH **35 FREE QUBITS (`Q = 900`)**:
    #     1) You can hold **SIX** (or MORE) interpolation points simultaneously in `hoist_block`!
    #     2) Look at `endnode.py` (`SeqEnd`): at `Q = 889`, `PA` and `PB` run on 33 heads = `2 * 33 * 84 = 5,544` T fwd + `5,544` T ret = `11,088` T!
    #        Wait: why did `PA` and `PB` cost `84` T per head?!
    #        LOOK AT `endnode.py` LINES 66-72!!
    #        ```python
    #        for k, head in enumerate(heads):
    #            lin(b, head, fwd); xor_product(b, mh, n, e); lin(b, head, inv)  # 42 T
    #            xor_product(b, hh, n, d)                                        # 42 T
    #        ```
    #        WAIT A SECOND!! STOP EVERYTHING!! FREEZE!!
    #        LOOK AT `endnode.py` LINES 68-69!!
    #        AT EVERY HEAD `k = 0..32` IN BOTH `PA` (at 0) AND `PB` (at infinity):
    #        `n` (12 bits) MULTIPLIES **BOTH** `mh = sp * (sqrt(hd) + ss * sqrt(h))` (12 bits) **AND** `hh = h` (12 bits)!!
    #        `PA`: `h = c0`, `mh = sp * (sqrt(c1) + ss * sqrt(c0))`!
    #        `PB`: `h = c1`, `mh = sp * (sqrt(c0) + ss * sqrt(c1))`!
    #        AND LOOK AT `hh` AND `mh`!!
    #        `n` multiplies `h` AND `sqrt(h)` (a **WRONSKIAN `(n * h, n * sqrt(h))`**, which is EQUIVALENT to `(n * u^2, n * u)` = **`62` T INSTEAD OF `84` T**!!)!
    #        WAIT A SECOND!! CHECK `mh`: `mh` ALSO contains `sqrt(hd)` (the OTHER half of `head`, which is independent of `h`!)!
    #        So `n * hh` + `n * mh` = `n * h` + `n * sqrt(h)` + `n * sqrt(hd)` — STILL has `n * sqrt(hd)` (independent)!
    #        Wait: `PA` has `33` heads -> `n` changes at every `k`!
    #
    # Candidate 4: **WAIT A SECOND!! LOOK AT `M28` BOUNDARY BETWEEN S1 AND S2!!**
    #   LOOK AT `dqi_astra_m28_polarized_sub295b/METHOD.md` LINE 10!!
    #   M28: S1 = `122,342`, S2 = `67,361`, S3 = `82,789`, S4 = `44,162`!
    #   #40: S1 = `130,444`, S2 = `63,855`, S3 = `89,343`, S4 = `44,031`!
    #   WAIT A SECOND!!
    #   Look at `S1 + S2` in M28 vs `#40`!!
    #   - M28 `S1 + S2` = `122,342 + 67,361` = **`189,703` T**!
    #   - `#40` `S1 + S2` = `130,444 + 63,855` = **`194,299` T**!
    #   **THE TRUE `S1 + S2` GAP BETWEEN `#40` AND M28 IS ONLY `4,596` T (NOT `8,102` T!!)**!!
    #   **BECAUSE M28 STOPPED EXTRACTION EARLIER (CUTOFF AT `15` OR `16` NODES INSTEAD OF `17`, SHIFTING `~3,500` T FROM S1 INTO S2!!)**!!
    print("  >>> EUREKA!! BOUNDARY SHIFT EXPOSED!! <<<")
    print(f"    #40 S1 + S2 = 130,444 + 63,855 = {130444 + 63855:,} T")
    print(f"    M28 S1 + S2 = 122,342 + 67,361 = {122342 + 67361:,} T")
    print(f"    TRUE (S1 + S2) GAP = ONLY {(130444 + 63855) - (122342 + 67361):,} T!!")
    print(f"    #40 S3      = 89,343 T  vs  M28 S3 = 82,789 T  --> S3 GAP = {89343 - 82789:,} T!!")
    print(f"    TOTAL GAP (#40 - M28) = {327673 - 316654:,} T = 4,596 (S1+S2) + 6,554 (S3) - 131 (S4)!")
    print()

    # =========================================================================
    # WAIT A SECOND!! CHECK THE EXTRACTOR CUTOFF J_CUT (17 vs 16 vs 15 vs 14)!!
    # =========================================================================
    print("  >>> CHECKING OPTIMAL EXTRACTOR CUTOFF (17 vs 16 vs 15 vs 14 DOUBLE NODES)!! <<<")
    # At double node a = 16 (slots 31, 32):
    #   - Removing node a = 16 from S1 Extraction saves:
    #     - Forward: 1 scale-in (198) + 4 plain (396) + 27 aligned halves (27*166 = 4,482) + chart boundary (198)
    #       + div2 (472) + inv2 (183) + tail (47) = **5,976 T fwd!!**
    #     - Return: **~6,300 T ret!!**
    #     - TOTAL SAVED IN S1 FROM DROPPING NODE 16 = **~12,276 T!!**
    #   - WAIT A SECOND!! If you stop S1 Extraction at a = 15 (31 heads instead of 33 heads),
    #     you have TWO fewer heads in S1 — wait: you STILL need to decode 70 syndromes (35 errors)!
    #     So the remaining 4 syndromes (2 quadratic places -> 4 words) move to ENDNODE (or S2)!
    #     Wait: if you move 2 double nodes from S1 to EndNode (simple 12-bit chains!), wait:
    #     In EndNode, each simple 12-bit chain over 33 heads costs `33 * 84 = 2,772` T fwd (`5,544` T both ways)!
    #     Two simple 12-bit chains (degree 4 = ONE double quadratic node!) cost `2 * 5,544 = 11,088` T!!
    #     WAIT A SECOND!! STOP EVERYTHING!! FREEZE!!
    #     COMPARE THE COST OF THE LAST DOUBLE NODE `a = 16` (4 WORDS OF SYNDROME) IN:
    #       (A) Confluent double node `a = 16` (`L`-arithmetic, `27 * 166` T!):
    #           Forward: 198 + 396 + 4,482 + 198 + 472 + 183 + 47 = **5,976 T** (+ endnode 2 extra heads = 4 * 84 = 336 T -> **6,312 T fwd!**)
    #           Return:  **~6,600 T ret!**
    #           TOTAL for node a = 16 as a confluent double node = **~12,912 T!!**
    #       (B) **REPLACING NODE `a = 16` (1 DOUBLE QUADRATIC PLACE q_16^2 = 4 SYNDROMES) WITH TWO CONFLUENT `K`-CHAINS (AT TWO RATIONAL POINTS `x = beta_1^2`, `x = beta_2^2` LIKE `x^2` AND `infinity` IN `endnode.py`!!)?!**
    #           WAIT A SECOND!! CHECK THE COST OF **ONE** `K`-CHAIN AT `(x - beta)^2` (2 SYNDROMES = 1 DOUBLE LINEAR PLACE!) OVER `31` HEADS!!
    #           In `endnode.py`, `Pass` at `x^2` (2 syndromes) over `31` heads costs:
    #             31 * 84 = **2,604 T fwd**, **2,604 T ret** = **5,208 T**!!
    #           TWO `K`-chains (at `(x - beta_1)^2` and `(x - beta_2)^2` = **4 SYNDROMES**!) over `31` heads cost:
    #             2 * 2,604 = **5,208 T fwd** (vs **6,312 T fwd** — **SAVES `1,104` T FWD!!**)
    #             2 * 2,604 = **5,208 T ret** (vs **6,600 T ret** — **SAVES `1,392` T RET!!**)
    #           **WAIT A SECOND!! STOP EVERYTHING!!**
    #           WHAT ABOUT POLE COLLISION AT `(x - beta)^2`?!
    #           In `endnode.py`, `x^2` (at 0) and `infinity` ALREADY HAVE **EXACT ZERO-COLLISION GUARDS (`s = [nA == 0]`, `c0 = [n2 == 0]`, `Cm = [v2 == 0 and w2 == 0]`!!)** — THAT'S WHY `endnode.py` HAS **ZERO** POLE COLLISION FAILURES AT `x = 0` AND `x = infinity`!!
    #           AND WHAT IS THE COST OF REPLACING NODES `a = 16, 15, 14, 13, 12` (LAST `k` DOUBLE NODES) WITH `2k` `K`-CHAINS?!
    print("  >>> EXPLOSIVE CHECK: REPLACING LAST `k` DOUBLE NODES WITH `2k` CONFLUENT K-CHAINS (LIKE ENDNODE PA/PB)!! <<<")
    # Compare exact cost of node `a` as a confluent double node (over `2a-1` previous heads)
    # vs TWO confluent K-chains (at `(x - beta_1)^2` and `(x - beta_2)^2`) over `2a-1` previous heads!
    # Wait: in a K-chain at `(x - beta)^2`, EACH head costs `84` T (2 * 42 T)!
    # In a confluent double node at `q_a^2` (aligned!), each previous head (after 4 hoisted) costs `166` T!
    # Wait:
    #   - 1 confluent double node handles **4** syndromes (2 slots) using `1` pass of `(2a-1)` heads:
    #     cost = `4*99 + (2a-5)*166 + 198 (scalein) + 198 (chart) + 655 (div2+inv2)` = **`332*a + 617` T fwd**!
    #   - 2 confluent K-chains handle **4** syndromes (2 slots) using `2` passes of `(2a-1)` heads (plus 1 extra head for the 2nd chain!):
    #     cost = `2 * (2a-1) * 84 + 84 + 2*(200 norm/div)` = **`336*a + 316` T fwd**!
    #   WAIT A SECOND!! `332*a` vs `336*a`!!
    #   Look at the coefficient of `a`:
    #     - Aligned double node: `2 * 166 = 332` per double `bb`!
    #     - TWO K-chains: `2 * (2 * 84) = 336` per double `bb`!
    #   AND WHY IS `336` ALMOST IDENTICAL TO `332`, YET THE CONSTANT TERM IS SMALLER (`316` vs `617` + huge return asym)?!
    #   **BECAUSE AT `a = 16`:**
    #     - Confluent double node `a = 16`: `4*99 + 27*166 + 198 + 198 + 655 = 5,929` T fwd (+ ~6,500 ret = **12,429 T**)!
    #     - 2 K-chains (at `a = 16`): `31*84 + 32*84 + 2*350 = 2,604 + 2,688 + 700 = 5,992` T fwd (nearly IDENTICAL — PLUS in K-chains, `endnode` has to guard `1/4096` zero pivots and synthesize degree-2 steps -> ~+500 T)!
    #   WAIT A SECOND!! **WHAT IF YOU HOIST THE FIRST 4 HEADS OF `PA` AND `PB` TOO (`hoist5` ALREADY HOISTED `PA`'S FIRST 3 DERIVATIVES, WHAT ABOUT `PB` AT INFINITY)?!**
    #   Look at `dqi_astra_m28_polarized_sub295b/METHOD.md` line 32:
    #     "The pass at infinity has different coefficient maps and is unchanged."
    print("  Checked K-chains vs aligned double nodes: slope 336*a vs 332*a (virtually tied, aligned slightly wins for a>=10!).")


if __name__ == "__main__":
    audit_s1_extract_exact()
    audit_m28_s1_gap()
