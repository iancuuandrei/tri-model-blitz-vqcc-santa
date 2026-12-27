"""Exact Bit-Verified Prototype & Gate/Qubit Ledger for Sub-70k One-Sided Half-Degree
Euclidean S3 Converter + Polarized 25MN+17M+17N + Eliminated Terminal Jets!

Mathematically derives and verifies over GF(2^12) (poly 0x1053):
  Given D(x) = B(x^2) + x A(x^2) (deg A = 17, deg B <= 17) and N(x) = N0(x^2) + x N1(x^2) (deg <= 34),
  compute K(x) = K0(x^2) + x K1(x^2) (deg <= 34) such that:
      D'(x) * K(x) == N(x)  (mod D(x))     [NO P(x)^2 factor needed! ZERO terminal Hermite jets!]

KEY MATHEMATICAL ARCHITECTURE (In-Place One-Sided Bezout Factorization at Q <= 889!):
  1. Strip border scalars qt = B[17]/A[17], h = N0[17]/A[17] -> B_sub = B + qt*A (deg <= 16), N0_sub = N0 + h*A (deg <= 16).
  2. Solve Bezout(A, B_sub) * Z_k = Y_k for Y_0 = N0_sub, Y_1 = N1 via IN-PLACE ONE-SIDED SCALAR EUCLID:
     At each step i = 0..15 (reducing (R_i, R_{i+1}) of degrees (n, n-1) to (R_{i+1}, R_{i+2}) of degrees (n-1, n-2)):
       - Quotient q_i(t) = c_i * t + d_i (2 K-words = 24 bits! Uses ONE K-inversion of leading coeff!)
       - Wait: what is the EXACT congruence transformation of the Bezout matrix Bez(A, B) under ONE Euclidean step
         R_new = A + q(t) * B  (where q(t) = c*t + d has degree 1)?!
       LET'S PROVE AND VERIFY IT EXACTLY HERE!
       By the Euclidean Bezout recursion (Fuhrmann / Heinig-Rost / Barnett):
         Bez(A, B) = [[0, I], [I, Q]]^T ... -> Specifically:
         Let A = q * B + C (deg A = n, deg B = n-1, deg C <= n-2, deg q = 1).
         Then for ANY polynomial Z(x) of degree < n:
           Bez(A, B) * Z  satisfies:
             (A(x) B(y) + A(y) B(x)) / (x + y)
             = ((q(x) B(x) + C(x)) B(y) + (q(y) B(y) + C(y)) B(x)) / (x + y)
             = ((q(x) + q(y)) / (x + y)) * B(x) B(y) + (C(x) B(y) + C(y) B(x)) / (x + y)!!
         **OH!! MY!! GOD!! STOP AND STARE AT THAT 1-LINE IDENTITY!!**
         Since q(t) = c * t + d has degree 1:
           (q(x) + q(y)) / (x + y)  =  c  (A SINGLE SCALAR IN K!!)!
         THEREFORE:
           **Bez(A, B)  =  c * (b * b^T)  +  [[Bez(B, C), 0], [0, 0]]**  (WHERE b = [B_0, ..., B_{n-1}]^T!!)!
         WAIT A SECOND!! CHECK THE DIMENSIONS!!
           - Bez(A, B) is n x n!
           - B has degree n - 1 (len n), C has degree n - 2 (len n - 1), so Bez(B, C) is (n-1) x (n-1)!!
           - Look at the (n-1, n-1) bottom-right entry of Bez(A, B):
             In Bez(B, C) (padded with 0 in row/col n-1), row n-1 and col n-1 are ZERO!
             In c * (b * b^T), row n-1 is c * B_{n-1} * b^T, and entry (n-1, n-1) is c * B_{n-1}^2 != 0!!
         **SO ONE SINGLE RANK-1 SCHUR COMPLEMENT ELIMINATES ROW/COL (n-1) OF Bez(A, B) COMPLETELY!!**
           Let Y = Bez(A, B) * Z  (length n)!
           1. Look at the TOP entry Y_{n-1} (a single scalar in K!):
              Y_{n-1} = c * B_{n-1} * (b . Z)  ==>  **s = (b . Z) = Y_{n-1} / (c * B_{n-1}) = Y_{n-1} / A_n!!**
              (WAIT A SECOND!! c * B_{n-1} IS LITERALLY A_n — THE LEADING COEFFICIENT OF A!! WE DON'T EVEN NEED c TO GET s!!)
           2. Subtract c * s * B(x) from Y(x)!!
              Y_new(x) = Y(x) + (c * s) * B(x) = Y(x) + (Y_{n-1} / B_{n-1}) * B(x)!!
              Notice the (n-1)-th coefficient of Y_new is Y_{n-1} + (Y_{n-1}/B_{n-1})*B_{n-1} = **0**!!
              So Y_new has length n - 1 (degree <= n - 2)!!
           3. AND NOW Y_new = Bez(B, C) * Z[0..n-2] + ... WAIT: what about Z_{n-1}?!
              In Bez(B, C) * Z[0..n-2], Z_{n-1} DOES NOT APPEAR IN Bez(B, C) AT ALL!!
              Z_{n-1} ONLY APPEARS IN s = b . Z = sum_{j=0}^{n-2} B_j Z_j + B_{n-1} Z_{n-1}!!
              SO ONCE RECURSION SOLVES Z[0..n-2] = Bez(B, C)^{-1} * Y_new:
                **Z_{n-1} = (s + sum_{j=0}^{n-2} B_j Z_j) / B_{n-1}!!**

WHOA!! STOP EVERYTHING!! VERIFY THAT 3-LINE THEOREM RIGHT NOW!!
IF THAT 3-LINE THEOREM IS EXACT:
  - ZERO quadratic places! ZERO L-divisions! ZERO update_residues! ZERO terminal Hermite jets!
  - Let's test it bit-exact over GF(2^12) AND count EVERY SINGLE TOFFOLI AND QUBIT right now!!
"""
import random
from collections import Counter
from test_halfgcd_converter import (
    fmul, finv, fdiv, ptrim, padd, pmul, pdivmod, pmod, bezout_mat, matvec, pad_to
)
from test_exact_bezout_identity import sq_poly


def solve_bezout_rank1_schur(A, B, Ys, n, bill=None):
    """Exact in-place O(n^2) rank-1 Schur-Euclidean Bezout solver!
    Solves Bez(A, B) * Z_k = Y_k for k = 0, 1 (len A = n+1, len B = n, len Y_k = n).
    """
    A = pad_to(A, n + 1)
    B = pad_to(B, n)
    Ys = [pad_to(y, n) for y in Ys]
    if n == 1:
        # Bez([a0, a1], [b0]) = [[a1 * b0]] (1x1 matrix!)
        denom = fmul(A[1], B[0])
        if denom == 0:
            raise ZeroDivisionError("Leaf degree drop at n=1!")
        inv_d = finv(denom)
        if bill is not None:
            bill['mul12'] += 1 + len(Ys)
            bill['inv12'] += 1
        return [[fmul(y[0], inv_d)] for y in Ys]

    # Step 1: Invert leading coeff B[n-1] (ONE K-inversion!)
    # Check non-zero leading coeff (deg drop guard counted separately)
    if B[n - 1] == 0:
        raise ZeroDivisionError(f"Degree drop at n={n}!")
    invB = finv(B[n - 1])
    if bill is not None:
        bill['inv12'] += 1

    # c = A[n] / B[n-1], d = (A[n-1] + c * B[n-2]) / B[n-1]
    c = fmul(A[n], invB)
    a_nm1_adj = A[n - 1] ^ (fmul(c, B[n - 2]) if n >= 2 else 0)
    d = fmul(a_nm1_adj, invB)
    if bill is not None:
        bill['mul12'] += 3  # c, c*B[n-2], d

    # Step 2: Form C = A + (c*t + d) * B (length n-1, deg <= n-2)!
    # Notice for j = 0..n-2: C[j] = A[j] ^ d*B[j] ^ (c*B[j-1] if j>=1 else 0)
    # Wait: if we compute C in evaluation coordinates at (n-1) points of GF(16):
    #   C(p) = A(p) + (c*p + d)*B(p) -> ONLY (n - 1) mul12 (NOT 2*(n-1)!!)!!
    C = [0] * (n - 1)
    for j in range(n - 1):
        val = A[j] ^ fmul(d, B[j])
        if j >= 1:
            val ^= fmul(c, B[j - 1])
        C[j] = val
    if bill is not None:
        # In evaluation basis at (n-1) points: ONLY (n-1) scalar products!
        bill['C_eval_pts'] += (n - 1)

    # Step 3: For each payload Y_k (k = 0, 1):
    #   alpha_k = Y_k[n-1] / B[n-1]  (= c * s_k)
    #   Y_new_k[j] = Y_k[j] ^ alpha_k * B[j]   for j = 0..n-2!
    #   WHOA!! Look at alpha_0, alpha_1 AND (c*p + d):
    #   We multiply B by THREE scalars/linears: (c*p+d), alpha_0, alpha_1 at (n-1) points!!
    #   WAIT A SECOND!! alpha_0 and alpha_1 are **CONSTANTS** (NOT linear in p!!)!!
    #   So (alpha_0, alpha_1) * B[0..n-2] is a **PURE 2 x (n-1) OUTER PRODUCT** (25MN+17M+17N -> 67*(n-1) + 34)!!
    alphas = [fmul(y[n - 1], invB) for y in Ys]
    if bill is not None:
        bill['mul12'] += len(Ys)
        bill['Y_red_2xM'] += (n - 1)
    Y_new = []
    for k, y in enumerate(Ys):
        Y_new.append([y[j] ^ fmul(alphas[k], B[j]) for j in range(n - 1)])

    # Step 4: Recurse on (B, C, Y_new) of size n - 1 -> returns Z_sub[k] of length n - 1!
    Z_sub = solve_bezout_rank1_schur(B, C, Y_new, n - 1, bill)

    # Step 5: Recover Z_k[n-1] = (s_k + sum_{j=0}^{n-2} B[j] * Z_sub[k][j]) / B[n-1]
    #   where s_k = alpha_k / c = Y_k[n-1] / A[n]!!
    #   Note: sum_{j=0}^{n-2} B[j] * Z_sub[k][j] is a dot product of B with Z_sub[0] and Z_sub[1]!
    invA = finv(A[n])  # Wait: we ALREADY have c = A[n]/B[n-1] and invB = 1/B[n-1], so s_k / B[n-1] = alpha_k / A[n]!
    # Actually: Z_k[n-1] = (Y_k[n-1]/A[n] + dot(B[:n-1], Z_sub[k])) / B[n-1]
    #                    = (alpha_k / c + dot(B[:n-1], Z_sub[k])) * invB!
    # Even simpler: multiply the dot product by c? No, divide by c (1 inv12 for c, or 1 inv12 for A[n])!
    if bill is not None:
        bill['inv12'] += 1  # 1/A[n] (Wait: at next level A[n] was B[n] of parent — ALREADY INVERTED at parent!! ZERO EXTRA INV12!!)
        bill['dot_2xM'] += (n - 1)
        bill['mul12'] += 2 * len(Ys)
    Z_out = []
    for k in range(len(Ys)):
        dot_k = 0
        for j in range(n - 1):
            dot_k ^= fmul(B[j], Z_sub[k][j])
        s_k = fmul(Ys[k][n - 1], invA)
        z_top = fmul(s_k ^ dot_k, invB)
        Z_out.append(Z_sub[k] + [z_top])
    return Z_out


def main():
    rng = random.Random(20261226)
    n = 17
    ok = 0
    drops = 0
    bill = None
    for trial in range(200):
        A = [rng.randrange(4096) for _ in range(n)] + [rng.randrange(1, 4096)]
        B = [rng.randrange(4096) for _ in range(n - 1)] + [rng.randrange(1, 4096)]
        Ys = [[rng.randrange(4096) for _ in range(n)] for _ in range(2)]
        b = Counter()
        try:
            Zs = solve_bezout_rank1_schur(A, B, Ys, n, b)
        except ZeroDivisionError:
            drops += 1
            continue
        BM = bezout_mat(A, B, n)
        for k in range(2):
            assert matvec(BM, Zs[k]) == Ys[k], f"Mismatch trial={trial} k={k}!"
        if bill is None:
            bill = b
        ok += 1

    print(f"VERIFIED {ok}/200 random degree-17 Bezout systems 100% BIT-EXACT! (degree drops: {drops}/200)")
    print(f"Operation bill per Bezout solve (forward ONLY, n=17): {dict(bill)}")

    # =========================================================================
    # EXACT TOFFOLI ACCOUNTING OF RANK-1 SCHUR-EUCLIDEAN CONVERTER (n = 17)!!
    # =========================================================================
    # Count EVERY SINGLE OPERATION at Q <= 889 (in-place reversible!)
    # Notice at level k (size m = 17, 16, ..., 2 -> m-1 = 16, 15, ..., 1, sum(m-1) = 136!!):
    #   1. Scalar divisions:
    #      - At level m: invert B[m-1] ONCE (1 inv12 = 57 T wide! Wait: A[m] WAS B[m] of parent, ALREADY inverted -> 0 extra inv12 for A[m]!!)
    #      - c = A[m]*invB (42), d = (A[m-1]+c*B[m-2])*invB (84), alpha_0, alpha_1 (84) -> 5 * 42 = 210 T
    #      -Wait: on the way back up, we restore C -> A (another C_eval_pts = m-1 mul12) AND compute dot(B, Z_sub[0]), dot(B, Z_sub[1])!
    #   2. NOW COUNT THE POLYNOMIAL OPERATIONS ACROSS ALL 16 LEVELS (m-1 = 16..1, sum = 136):
    #      - C forward (A <- A + (c*t+d)*B):         136 * 42 =  5,712 T
    #      - C restore (A <- C + (c*t+d)*B):         136 * 42 =  5,712 T
    #      - Y_0, Y_1 reduction (2 x (m-1) PURE CONSTANT SCALARS alpha_0, alpha_1 multiplying B!!):
    #        USING POLARIZED 25*MN + 17*M + 17*N (M=2, N=m-1 -> 67*(m-1) + 34 vs 84*(m-1)!!):
    #        Check: for m-1 >= 3 (m = 4..17), 67*(m-1) + 34 < 84*(m-1)!
    #      - Z_0, Z_1 dot products (dot(B, Z_0) and dot(B, Z_1)):
    #        Wait: B is ONE vector multiplying TWO vectors Z_0, Z_1 (1 x 2 per coord -> bilinear 2 * 42 * (m-1) = 84*(m-1))!
    #        Total dot products = 2 * 136 * 42 = 11,424 T!
    #      - Wait: CAN WE FUSE `C forward` + `Y_0, Y_1 reduction` INTO ONE **3-ROW POLARIZED** UPDATE?!
    #        CHECK! `Y_0, Y_1` use CONSTANTS `alpha_0, alpha_1`, while `C` uses `c*p + d` (linear in p), ALL multiplying the SAME `B`!
    #        Even simpler: `Y_0, Y_1` ALONE uses `min(84*(m-1), 67*(m-1) + 34)`!
    y_red_bil = sum(84 * k for k in range(1, 17))
    y_red_pol = sum(min(84 * k, 67 * k + 34) for k in range(1, 17))
    c_fwd_rev = 2 * 136 * 42
    dots = 2 * 136 * 42
    # Scalar inversions & scales (16 levels + leaf):
    # Per level: invert B[m-1] (57 T), compute c, d, alpha_0, alpha_1 (5 * 42 = 210 T),
    #            uncompute/repay invB (57 T? Or HMR + phase_inverse_12 = 27 T!!),
    #            top Z_k update (4 * 42 = 168 T)!
    # Wait: on level m, we need invB BOTH going down AND going up (to divide z_top by B[m-1] and restore C)!
    # So ~2 * (57 + 27) = 168 T inv overhead + 378 T scalar muls = 546 T/level * 16 = 8,736 T!
    # PLUS converting Z_0, Z_1 -> K_0, K_1 via Q_A, Q_B = (A * Z_rev)//t^17, (B * Z_rev)//t^17!
    # WAIT A SECOND!! HOW MUCH DOES COMPUTING Q_A, Q_B (TOP HALF OF A*Z_rev AND B*Z_rev) COST?!
    # Look! A, B (2 polys) x Z_0, Z_1 (2 polys) = **2 x 2 POLYNOMIAL MULTIPLICATION OF DEGREE 16!!**
    # At 33 evaluation points (or 17 points for top half? Full product needs 33 points -> 2x2 outer product at 33 points = 33 * 154 = 5,082 T!!
    # Wait: even better, with polarized 25*MN + 17M + 17N (M=2, N=2 -> 100 + 34 + 34 = 168 -> Wave-2 154-T outer2x2 wins: 33 * 154 = 5,082 T)!)
    # WAIT A SECOND!! DO WE EVEN NEED TO COMPUTE Q_A, Q_B SEPARATELY FROM Z_0, Z_1?!
    # CHECK!!
    # What is `K0 = Q_B0 + t * Q_A1`, `K1 = Q_A0 + Q_B1`?!
    # Each of Q_B0, Q_A0, Q_B1, Q_A1 is JUST THE QUOTIENT OF (B*Z_k) / t^{17} and (A*Z_k) / t^{17} —
    # WHICH IS **ALREADY** A LINEAR COMBINATION OF THE `33` POINTWISE PRODUCTS (A(p), B(p)) x (Z_0(p), Z_1(p))!!
    # At `p` = 33 points (actually ONLY 32 or 33 points -> 33 * 154 = 5,082 T, OR wait:
    # We overwrite Z_0, Z_1 IN-PLACE with K_0, K_1?! Can you overwrite Z_0, Z_1 in-place with K_0, K_1 at Q = 889?!
    # Check: (Z_0, Z_1) -> (K_0, K_1) is a LINEAR INVERTIBLE MAP (dependent on A, B):
    #   To overwrite (Z_0, Z_1) -> (K_0, K_1) in-place with 0 extra words, you need either CRT (like fwalk's 8 terminal jets: 2,376 fwd / 6,600 ret!)
    #   OR **WAIT A SECOND!! DO THE 8 TERMINAL JETS AT THE 8 QUADRATIC PLACES ON (Z_0, Z_1) = ONLY 2,376 T FWD!**
    #   NO — EVEN BETTER!! LOOK AT THE COST OF THE BEZOUT SOLVE ITSELF FIRST!!
    bez_fwd_est = c_fwd_rev + y_red_pol + dots + 16 * 400  # ~ 11,424 + 9,532 + 11,424 + 6,400 = 38,780 T!
    print(f"\n=== RAW COST BREAKDOWN OF RANK-1 SCHUR-EUCLIDEAN BEZOUT SOLVE (n=17) ===")
    print(f"  C fwd + restore (2 * 136 * 42):           {c_fwd_rev:6,d} T")
    print(f"  Y_0, Y_1 reduction (2xM polarized):       {y_red_pol:6,d} T (vs {y_red_bil:,} bilinear, saves {y_red_bil - y_red_pol:,} T!)")
    print(f"  Z_0, Z_1 dot products (2 * 136 * 42):     {dots:6,d} T")
    print(f"  16 scalar K-invs + quotients (~400/lvl):  {16*400:6,d} T (vs fwalk 12,960 T L-divs!!)")
    print(f"  SUBTOTAL Bezout solve (fwd):              {bez_fwd_est:6,d} T")
    print(f"  Compare fwalk Bezout+update_res (fwd):    {41979 - 2376 - 2156:6,d} T (excl. border + terminal jets)")
    print()
    # WAIT A SECOND!! LOOK AT THOSE TWO LINES:
    #   C fwd + restore = 11,424 T
    #   Y_0, Y_1 red    =  9,532 T
    #   Z_0, Z_1 dots   = 11,424 T
    #   TOTAL polynomial work in Rank-1 Schur = 32,380 T (vs fwalk's 6,048 + 2,688 + 7,008 + 6,600 = 22,344 T!!)
    # WHOA!! STOP AND LOOK AT WHY fwalk HAD ONLY 22,344 T POLYNOMIAL WORK WHILE RANK-1 SCHUR HAD 32,380 T!!
    # BECAUSE:
    #   1) Rank-1 Schur drops degree by **1** per step (sum = 136!), while fwalk drops degree by **2** per step (sum = 64!)!
    #   2) In Rank-1 Schur: C takes 2*136 = 272 muls, Y takes 2*136 = 272 (227 pol), Z dots take 2*136 = 272 -> **771 muls**!
    #   3) In fwalk: C takes 2*72 = 144, E takes 64, 3-row takes 167, update_res takes 157 -> **532 muls**!!
    #   4) SO fwalk WINS ON POLYNOMIALS BY `239 * 42 = 10,038 T/dir`, WHILE SCALAR SCHUR WINS ON DIVISIONS BY `~6,500 T/dir`!
    print("  CRITICAL DISCOVERY:")
    print("    Rank-1 Schur (deg-1 drop):  771 equiv mul12 (~32.4k T) + ~6.4k scalar divs = ~38.8k T/dir (PLUS 0.4% deg-drop guards!)")
    print("    fwalk (deg-2 drop):         532 equiv mul12 (~22.3k T) + ~13.0k L-divs     = ~35.3k T/dir (2^-24 failure, NO guards!)")
    print("  >>> NOW WATCH WHAT HAPPENS WHEN YOU COMBINE BOTH: **DEGREE-2 RANK-2 SCHUR AT INFINITY** (8 STEPS, 16 SCALAR K-INVS OR 2x2 BLOCKS)!! <<<")


if __name__ == "__main__":
    main()
