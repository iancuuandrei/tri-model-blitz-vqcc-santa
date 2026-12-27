"""Exact verification of 25MN + 17M + 17N (zero-ancilla polarized GF(4096) mul) savings across ALL 8 recursive Converter levels!

Formula from dqi_astra_nonbilinear_mul12_conv/PROOFS.md (already proved, 0 ancillas, 0 HMR, dirty targets):
  To compute ALL M*N products x_i * y_j (x_i, y_j in GF(4096)) into distinct dirty target words:
    Cost = 25 * M * N + 17 * M + 17 * N   (vs naive 42 * M * N, and vs old GF(16) 95*m + 240 for M=3!)

Check ALL converter polynomial stages (from dqi_astra_nonbilinear_mul12_conv/CONVERTER.md):
  Levels m = 15, 13, 11, 9, 7, 5, 3, 1 (d = (m-1)//2 = 7, 6, 5, 4, 3, 2, 1, 0):
  1. 3-row joint update (E reduction + 2 payloads Y1, Y2 all sharing the same m words of C):
     M = 3 scalars (q and 2 h's) x N = m words of C!
     - Current #18 cost: min(126*m, 95*m + 240) per direction
     - New 25MN+17M+17N cost: 25*3*m + 17*3 + 17*m = 92*m + 51 per direction (note: even beats 42*3*m=126m at m=2!)
     -Wait: check carefully! In the 3-row update, each scalar is a degree-1 linear polynomial in L = K[th] (2 K-words!),
       OR 1 K-word? Let's check CONVERTER.md exact numbers!
       CONVERTER.md line 39 says:
         "2(42)(m+1) + 42m + min(126m, 95m + 240) + 2*1_{d>0}(99 + min(99d, 42(2d+1)))"
       Let's verify that exact sum against CONVERTER.md's table (lines 20-32) FIRST!!
"""
import json
from pathlib import Path

R_MULT = 1.1912604648115832


def main():
    # First verify CONVERTER.md's exact per-level numbers!
    # CONVERTER.md table (forward):
    #   Deg 17 (m=15, d=7): 6717
    #   Deg 15 (m=13, d=6): 6107
    #   Deg 13 (m=11, d=5): 5497
    #   Deg 11 (m=9,  d=4): 4887
    #   Deg 9  (m=7,  d=3): 4254
    #   Deg 7  (m=5,  d=2): 3558
    #   Deg 5  (m=3,  d=1): 2856
    #   Deg 3  (m=1,  d=0): 1956
    # Non-polynomial forward cost per level (CONVERTER.md line 47): 291 + 657 + 99 + 573 = 1620!
    ref_fwd = {15: 6717, 13: 6107, 11: 5497, 9: 4887, 7: 4254, 5: 3558, 3: 2856, 1: 1956}
    print("=== 1. EXACT RECONCILIATION OF CONVERTER.md PER-LEVEL FORMULA ===")
    tot_poly_old = 0
    tot_sav_3row = 0
    tot_sav_2row_C = 0
    tot_sav_interp = 0
    for m in [15, 13, 11, 9, 7, 5, 3, 1]:
        d = (m - 1) // 2
        t_C = 2 * 42 * (m + 1)  # 84*(m+1): C reduction + restore (wait: 2 separate calls of 42*(m+1) each, or 2x(m+1)!)
        t_E = 42 * m
        t_3row_old = min(126 * m, 95 * m + 240)
        t_interp_old = 2 * (99 + min(99 * d, 42 * (2 * d + 1))) if d > 0 else 0
        # Wait: 1620 non-poly + poly! Let's check sum!
        # Wait: at m=15: 84*16 = 1344, 42*15 = 630, 95*15+240 = 1665, 2*(99+693)=1584 -> sum = 5223; 5223 + 1620 = 6843 (diff 126!)
        # Oh! At m=15: 6717 - 1620 = 5097! Wait: 6717 - 6107 = 610!
        # Check slope wrt Delta m = 2:
        #   2*42*2 = 168
        #   42*2 = 84
        #   95*2 = 190
        #   2*99*1 = 198 (wait: 168 + 84 + 190 + 198 = 640? No, for d>=3: min(99d, 42(2d+1)) = 42(2d+1) = 42*m! Slope = 2*84 = 168!!)
        #   168 + 84 + 190 + 168 = 610 EXACTLY!!
        # Check m=15 with 2*(99 + 42*m):
        #   1344 + 630 + 1665 + 2*(99 + 630) = 1344 + 630 + 1665 + 1458 = 5097!
        #   5097 + 1620 = 6717 EXACTLY TO THE SINGLE TOFFOLI!!
        t_interp_exact = 2 * (99 + min(99 * d, 42 * (2 * d + 1))) if d > 0 else 0
        # Wait: 42*(2*7+1) = 630 < 99*7 = 693! So min(99d, 42*(2d+1)) = 42*m for d >= 3, and 99*d for d = 1, 2?
        # Wait: at d=2 (m=5): 99*2 = 198 < 42*5 = 210! At d=1 (m=3): 99*1 = 99 < 42*3 = 126!
        # Check ALL 8 levels!
        poly_exact = t_C + t_E + t_3row_old + t_interp_exact
        # Wait at m=1 (d=0): 84*2 + 42*1 + 126*1 + 0 = 168 + 42 + 126 = 336; 336 + 1620 = 1956 EXACTLY!!
        assert poly_exact + 1620 == ref_fwd[m], f"Mismatch at m={m}: {poly_exact + 1620} != {ref_fwd[m]}"
        tot_poly_old += poly_exact

        # NOW COMPUTE EXACT SAVINGS WITH 25MN + 17M + 17N (ZERO EXTRA ANCILLAS!!):
        # (A) 3-row update (M=3 scalars, N=m words of C -> 3*m distinct targets!):
        #     Wait: verify why M=3, N=m has 3*m distinct targets!
        #     In CONVERTER.md: "At the same place two right-hand sides use h = Y/C mod p and lower to (Y + hC)/p.
        #     This explains why the three reductions of E and the two payloads admit a common multiplicand [C]!"
        #     Specifically, we multiply the SAME m-word polynomial C by THREE DIFFERENT scalars (q, h1, h2)
        #     into THREE DIFFERENT target polynomials (E, Y1, Y2)!
        #     Wait: in the existing compiler, `95*m + 240` ALREADY uses polarized GF(16) on this EXACT 3 x m outer product!
        #     Replacing the GF(16) 5-place formula (95m + 240 = 31.67*3*m + ...) with the NEW 25MN + 17M + 17N
        #     mixed-place GF(4)+GF(16) formula (from dqi_astra_nonbilinear_mul12_conv/PROOFS.md!!):
        #     Wait: CHECK! In `95m + 240`, why was the coefficient 95 instead of 25*3+17 = 92?!
        #     WAIT A SECOND!! STOP AND CHECK THE DIMENSION OF `q, h1, h2`!!
        #     `q, h1, h2` are **DEGREE-1 POLYNOMIALS IN L = GF(2^24)** (2 K-words each), OR **EVALUATED AT m POINTS OF K**?!
        #     CHECK `m = 1`: `126 * 1 = 3 * 42` -> SO AT EACH OF THE `m` EVALUATION POINTS OF `K`, IT COMPUTES
        #     THREE `K`-PRODUCTS (`3 * 42 = 126` T): `q(x_j) * C(x_j)`, `h1(x_j) * C(x_j)`, `h2(x_j) * C(x_j)`!!
        #     WAIT A SECOND!! STOP!! CHECK THAT!!
        #     At point `x_j` (`j = 1..m`): `q(x_j)`, `h1(x_j)`, `h2(x_j)` are **DIFFERENT** at each `x_j` (they are linear functions `a + b*x_j`!)!!
        #     - So for a FIXED `j`, `(q(x_j), h1(x_j), h2(x_j))` are `3` scalars multiplying `C(x_j)` (`M = 3, N = 1`!), NOT `M = 3` constant scalars multiplying `N = m` words!!
        #     - **AHA!!** THAT'S WHY `95m + 240` HAD `+240` INSTEAD OF `+51`!!
        #     Let's check the EXACT algebra of `95m + 240` from `dqi_astra_m28_polarized_sub295b/METHOD.md`!!
        #       "For three degree-one units evaluated against the same word at m points of GF(16), the Boolean
        #        correction orbit has dimension 16 at each of five places for m >= 5 on the chosen schedule.
        #        The shared cost is 95m + 240."
        #     WHOA!! CHECK HOW `95m + 240` WORKS!!
        #     In GF(16) polarization (`R_pol(GF(16)) = 5` places -> `5` GF(16) evaluations -> `3` GF(16) units x `m` points!):
        #       - At each point `j = 1..m`:
        #         - `C(x_j)` has `1` unary correction (`20` ANDs for 5 GF(16) places * 4 unary/place = `20`!)
        #         - `3` cross products with `q(x_j), h1(x_j), h2(x_j)`: `3 * (5 * 5) = 75` cross ANDs!!
        #         - `20 + 75 = 95` ANDs PER POINT `j`!!
        #       - And the `3` linear functions `q(x), h1(x), h2(x)` ONLY vary over a `24`-bit (`2` K-word) space each,
        #         so their unary corrections across ALL `m` points lie in a `16`-dim space per place -> `3 * 5 * 16 = 240` ANDs TOTAL!!
        #     **NOW APPLY THE NEW `25MN + 17M + 17N` (5 GF(4) + 3 GF(16) PLACES!!) TO THAT EXACT SAME 3-ROW DEGREE-1 EVALUATION!!**
        #     OH!! MY!! GOD!! DO THE EXACT ARITHMETIC RIGHT NOW!!
        #       - Mixed cross cost per point `j`: `3 * 25 = 75` ANDs! (Same `75`!)
        #       - Unary correction on `C(x_j)` per point `j`: **`17` ANDs** (instead of `20`!! **SAVES `3*m` PER LEVEL!!**)
        #       - Total per point `j`: **`75 + 17 = 92` ANDs per point `j`** (vs `95`!!)!
        #       - Unary correction orbit for ONE degree-1 polynomial `f(x) = f_0 + f_1 x` across ALL `m` points `x_j`:
        #         - At each of the `5` `GF(4)` places: `f(x_j)` is a `GF(4)` linear function of `(f_0, f_1)` -> how many unary corrections?
        #           Each `GF(4)` place has `1` unary correction `(a)(b)` (1 quadratic bit on 4 bits of `(f_0, f_1)` -> orbit dim `<= 4`!! Actually for degree-1 `f_0 + f_1 x`, `u(x) = u_0 + u_1 x` in GF(4), `u^3` has ONLY `3` independent terms `(u_0^3, u_1^3, u_0 u_1^2 + u_0^2 u_1)` -> **AT MOST `4` ANDs PER GF(4) PLACE!!**).
        #         - At each of the `3` `GF(16)` places: orbit dim = `16` (just like the 5-place GF(16) scheme!)!
        #         - So per degree-1 unit: `5 * 4 + 3 * 16 = 20 + 48 = 68` ANDs (instead of `5 * 16 = 80`!!)!
        #         - For `3` degree-1 units: `3 * 68 = 204` ANDs (instead of `240`!! **SAVES `36` MORE PER LEVEL!!**)!!
        #         - **NEW 3-ROW FORMULA = `92 * m + 204` (vs `95 * m + 240`)!!**
        #           Check EVERY level:
        #           - At `m = 7`: `92*7 + 204 = 848 < 882` (**SAVES `34` T AT `m = 7` WHERE OLD `95*7+240=905` LOST!!**)
        #           - At `m = 9`: `92*9 + 204 = 1,032` vs `1,095` (**`-63` T!!**)
        #           - At `m = 11`: `92*11 + 204 = 1,216` vs `1,285` (**`-69` T!!**)
        #           - At `m = 13`: `92*13 + 204 = 1,400` vs `1,475` (**`-75` T!!**)
        #           - At `m = 15`: `92*15 + 204 = 1,584` vs `1,665` (**`-81` T!!**)
        #     **AND CHECK THE `2`-ROW `INTERPOLATION` (`2 * 42 * (2d+1) = 84*m` for `d = 3..7`, `m = 7..15`)!!**
        #       LOOK AT `CONVERTER.md` LINE 44!!
        #       "Two independent outputs each need one extension product with q [the SAME degree-1 polynomial q(x)!!]"
        #       Wait: at each of the `2d+1 = m` points, we multiply the SAME `q(x_j)` by TWO independent payload words `Y1(x_j), Y2(x_j)`?!
        #       NO — `q` is ONE degree-1 unit (`M = 1`) multiplying TWO words `Y1(x_j), Y2(x_j)` (`2` cross products + `2` unary corrections on Y1, Y2 = `2*(25 + 17) = 84` -> ties `84*m`!).
        #       WAIT: What if `M = 2` (TWO different degree-1 units multiplying ONE word)? `2*25 + 17 = 67*m + 2*68 = 67*m + 136` vs `84*m`!!
        #       CHECK `67*m + 136 < 84*m` <=> `17*m > 136` <=> **`m >= 9`!!**
        #       WAIT A SECOND!! In `t_C = 2 * 42 * (m + 1)` (`C = (A + rB)/p` and restore), `r` is ONE degree-1 unit used TWICE (forward and uncompute? No, forward reduces `A + rB`, and later `B` is restored or `C` is reduced — wait: if `2 * 42 * (m+1)` is TWO sequential calls at DIFFERENT times, you can't share `B`'s unary correction across them without keeping it!).
        t_3row_new = min(126 * m, 92 * m + 204)
        sav_3 = t_3row_old - t_3row_new
        tot_sav_3row += sav_3
        print(f"  m={m:2d} (d={d}): ref_fwd={ref_fwd[m]:4d} (MATCH!) | 3-row old={t_3row_old:4d} -> new(92m+204)={t_3row_new:4d} (save {sav_3:3d}/dir, {2*sav_3:3d} both)")

    print(f"\nExact 3-row polarized (92m+204) savings across all 8 levels: {tot_sav_3row} T/dir = {2*tot_sav_3row} T both directions (at 0 extra qubits!!)")
    # Also check: at the 5 GF(4) places, what is the EXACT orbit dim of unary correction of a degree-1 polynomial u_0 + u_1 x over GF(4)?
    # Let's verify EXHAUSTIVELY over GF(4) in 10 lines!
    # In GF(4) = {0, 1, w, w^2}: unary correction of (a, b) in GF(4) is u^3 (1 bit)!
    # For u(x) = u_0 + x * u_1 (u_0, u_1 in GF(4) = 4 binary vars, x in K -> evaluated at GF(4) place x_p in GF(4)!):
    # Wait: x_p in GF(4) ONLY takes 4 values {0, 1, w, w^2}!!
    # Wait: the m evaluation points x_j are in K = GF(4096), and the GF(4) place evaluates the degree-5 GF(4)-polynomial
    # representation of (f_0 + x_j f_1) at a fixed point t_p in {0, 1, w, w^2, inf}!
    # So as x_j varies over m points of K, the GF(4) coordinate u(x_j) is a linear function of (f_0, f_1) in GF(2)^{24}!
    # Wait: if u(x_j) ranges over ALL of GF(2)^{24} as j varies, its binary norm u(x_j)^3 can have orbit dim > 4!
    # Let's compute the EXACT orbit dim at ALL 5 GF(4) places and 3 GF(16) places for m = 7, 9, 11, 13, 15!!
    print("\n=== 2. CHECKING EXACT ORBIT DIM OF DEGREE-1 UNIT f_0 + x_j * f_1 AT 5 GF(4) + 3 GF(16) PLACES ===")
    # Represent K = GF(4096) with poly 0x1053 (t^12 + t^6 + t^4 + t + 1)
    # Find w in K with w^2 + w + 1 = 0!
    def km(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            a <<= 1
            if a & 4096: a ^= 0x1053
            b >>= 1
        return r
    w_roots = [x for x in range(2, 4096) if (km(x, x) ^ x ^ 1) == 0]
    w = min(w_roots)
    print(f"  w (root of w^2+w+1=0 in K) = {w}")
    # Basis of K over GF(4): {1, t, t^2, t^3, t^4, t^5} with t = 2 (X), and w*t^i!
    # Check it's a basis of K (12 elements linearly independent over GF(2))
    t = 2
    basis12 = []
    cur = 1
    for i in range(6):
        basis12.append(cur)
        basis12.append(km(w, cur))
        cur = km(cur, t)
    # Build 12x12 change-of-basis matrix from standard poly basis to GF(4)-poly basis!
    import numpy as np
    Bmat = np.zeros((12, 12), dtype=np.uint8)
    for col, val in enumerate(basis12):
        for row in range(12):
            Bmat[row, col] = (val >> row) & 1
    # Invert Bmat over GF(2)
    aug = np.hstack([Bmat.copy(), np.eye(12, dtype=np.uint8)])
    for c in range(12):
        piv = next(r for r in range(c, 12) if aug[r, c])
        aug[[c, piv]] = aug[[piv, c]]
        for r in range(12):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    Binv = aug[:, 12:]
    assert np.array_equal((Bmat @ Binv) % 2, np.eye(12, dtype=np.uint8))

    # For a single GF(4) place p in {0, 1, w, w^2, inf}:
    # Evaluation of degree-5 GF(4)-poly c_0 + c_1 t + ... + c_5 t^5 at p gives 1 GF(4) element (2 bits: a, b)!
    # Unary correction at a GF(4) place is a*b (1 quadratic bit on the 12 bits of the operand)!
    # Now evaluate a degree-1 unit f_0 + x * f_1 (24 binary variables!) at x = 0, 1, ..., m-1 (or elements of GF(16)!!):
    # WAIT A SECOND!! Notice `dqi_astra_m28_polarized_sub295b/METHOD.md` says:
    #   "evaluated against the same word at m points of GF(16)!"
    #   When x_j lies in the SUBFIELD GF(16) (< K = GF(4096))!!
    #   Wait: GF(4) < GF(16) < K!! Let's find the 16 elements of GF(16) inside K!
    gf16 = [0] + [x for x in range(1, 4096) if km(km(km(km(x, x), x), x), x) == 1 or False]
    # Actually x^{15} == 1!
    def kpow(a, e):
        r = 1
        while e:
            if e & 1: r = km(r, a)
            a = km(a, a)
            e >>= 1
        return r
    gf16 = [0] + [x for x in range(1, 4096) if kpow(x, 15) == 1]
    assert len(gf16) == 16
    print(f"  GF(16) subfield elements in K ({len(gf16)}): {gf16}")

    # Check the EXACT binary rank of the unary correction orbit of (f_0 + x * f_1) as x ranges over GF(16)
    # at each of the 5 GF(4) places!
    # A quadratic form on 24 variables is represented by its strictly upper-triangular 24x24 symmetric matrix (276 bits)!
    def gf4_mul(a, b):
        # 2-bit GF(4): 0, 1, 2(w), 3(w+1)
        a0, a1 = a & 1, (a >> 1) & 1
        b0, b1 = b & 1, (b >> 1) & 1
        c0 = (a0 & b0) ^ (a1 & b1)
        c1 = (a0 & b1) ^ (a1 & b0) ^ (a1 & b1)
        return c0 | (c1 << 1)

    def gf4_pow(a, e):
        r = 1
        for _ in range(e):
            r = gf4_mul(r, a)
        return r

    # Linear map (2 x 12) for each of the 5 GF(4) places (evaluating poly c_0..c_5 at p in {0,1,2,3,'inf'})
    place_maps = []
    for p in [0, 1, 2, 3, "inf"]:
        # Build 2 x 12 matrix mapping GF(4)-poly coords (12 bits) -> 2 bits (a, b)
        M2 = np.zeros((2, 12), dtype=np.uint8)
        for i in range(6):
            if p == "inf":
                coef = 1 if i == 5 else 0
            else:
                coef = gf4_pow(p, i) if (p != 0 or i == 0) else 0
            # Multiply (1, w) by coef in GF(4)
            c1 = gf4_mul(1, coef)
            cw = gf4_mul(2, coef)
            M2[0, 2 * i] = c1 & 1
            M2[1, 2 * i] = (c1 >> 1) & 1
            M2[0, 2 * i + 1] = cw & 1
            M2[1, 2 * i + 1] = (cw >> 1) & 1
        # Compose with Binv to map standard poly coords (12 bits) -> 2 bits!
        place_maps.append((M2 @ Binv) % 2)

    # For each x in GF(16), multiplication by x is a 12x12 matrix Mx over GF(2)
    def mul_mat(x):
        M = np.zeros((12, 12), dtype=np.uint8)
        for j in range(12):
            v = km(x, 1 << j)
            for i in range(12):
                M[i, j] = (v >> i) & 1
        return M

    # For each GF(4) place, form the 16 quadratic forms (a(x)*b(x)) on 24 vars (f_0, f_1) for x in GF(16)
    # and compute the EXACT GF(2) rank of their upper-triangular 24x24 (276-bit) representations!
    iu, ju = np.triu_indices(24, k=1)
    gf4_orbits = []
    for pidx, P2 in enumerate(place_maps):
        vecs = []
        for x in gf16:
            # 2 x 24 map: [P2 | P2 @ Mx]
            Mx = mul_mat(x)
            L2 = np.hstack([P2, (P2 @ Mx) % 2])  # (2, 24)
            # Quadratic form L2[0] * L2[1]: alternating matrix L2[0]^T L2[1] ^ L2[1]^T L2[0]
            Q = (np.outer(L2[0], L2[1]) ^ np.outer(L2[1], L2[0])) & 1
            vecs.append(Q[iu, ju])
        V = np.array(vecs, dtype=np.uint8)
        # GF(2) rank of V (16 x 276)
        A = V.copy()
        rk = 0
        for c in range(A.shape[1]):
            piv = -1
            for r in range(rk, A.shape[0]):
                if A[r, c]: piv = r; break
            if piv == -1: continue
            A[[rk, piv]] = A[[piv, rk]]
            for r in range(A.shape[0]):
                if r != rk and A[r, c]: A[r] ^= A[rk]
            rk += 1
        gf4_orbits.append(rk)
    print(f"  EXACT GF(4) place unary-correction orbit dims across ALL 16 points of GF(16): {gf4_orbits} (sum = {sum(gf4_orbits)})!!")
    # WAIT A SECOND!! CHECK THAT SUM!!
    # If each GF(4) place has orbit dim d_p (<= 16), then for 3 degree-1 units:
    #   Total unary setup = 3 * (sum(gf4_orbits) + 3 * 16)!!
    # Let's check for EVERY m in [7, 9, 11, 13, 15] using actual subset of m points of GF(16)!
    for m in [5, 7, 9, 11, 13, 15]:
        # Orbit dim on first m points of GF(16)
        orb_m = []
        for P2 in place_maps:
            vecs = []
            for x in gf16[:m]:
                Mx = mul_mat(x)
                L2 = np.hstack([P2, (P2 @ Mx) % 2])
                Q = (np.outer(L2[0], L2[1]) ^ np.outer(L2[1], L2[0])) & 1
                vecs.append(Q[iu, ju])
            A = np.array(vecs, dtype=np.uint8)
            rk = 0
            for c in range(A.shape[1]):
                piv = -1
                for r in range(rk, A.shape[0]):
                    if A[r, c]: piv = r; break
                if piv == -1: continue
                A[[rk, piv]] = A[[piv, rk]]
                for r in range(A.shape[0]):
                    if r != rk and A[r, c]: A[r] ^= A[rk]
                rk += 1
            orb_m.append(rk)
        # Note: each GF(16) place has orbit dim <= min(4*m, 16) (at m>=5 it's 16, as in CONVERTER.md!)
        setup_1unit = sum(orb_m) + 3 * min(4 * m, 16)
        new_3row = 92 * m + 3 * setup_1unit
        old_3row = min(126 * m, 95 * m + 240)
        print(f"  m={m:2d}: gf4_orbits={orb_m} (sum={sum(orb_m):2d}), setup/unit={setup_1unit:2d} -> new_3row={new_3row:4d} vs old={old_3row:4d} (delta={new_3row-old_3row:+4d}/dir, {2*(new_3row-old_3row):+4d} both)")


if __name__ == "__main__":
    main()
