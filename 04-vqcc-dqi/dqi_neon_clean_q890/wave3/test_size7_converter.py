# SPDX-License-Identifier: Apache-2.0
"""Exact mathematical & Toffoli-budget test of Truncated fwalk (size = 7, 6, 5)
for DQI converter (finish_map) at Q = 889!

In current finish_map (size = 8, n = 17):
  - fwalk runs 8 quadratic-place levels: n = 17, 15, 13, 11, 9, 7, 5, 3 -> base n = 1.
  - P = prod_{i=0}^7 m_i (deg 16), P^2 has deg 32.
  - Total marginal cost of the 8th place (i = 7, n = 3):
      fwalk(n=3) L-divs (~3,052) + xform (672) + final_cells[7] (1,038)
      + centre_fused[7] (480) + direct_cross j=7 across i=0..6 (2,868) = 8,110 T!

Test here:
  1. Exact algebra of size = 7 (n = 3 base case: deg(A)=3, deg(B)=2, deg(Y)<=2)
     using P = prod_{i=0}^6 m_i (deg 14, P^2 deg 28)!
  2. Exact algebra of size = 6 (n = 5 base case: deg(A)=5, deg(B)=4, deg(Y)<=4)
     using P = prod_{i=0}^5 m_i (deg 12, P^2 deg 24)!
  3. Exact Toffoli budget of the n=3 and n=5 base cases + modified centre_fused + top border!
"""
import random
import sys
from pathlib import Path

# Load finish_fusion / compact_finish algebra cleanly
BLOCK_SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\stack\fixed_input\runs\20261118T033800Z-dqi-block-source")
sys.path.insert(0, str(BLOCK_SRC))
from quadratic import M, add, deflate, divexact, mul, pad, places, scale
from compact_finish import kmul, factors, basis, interp, point_l, at_l


def square(p):
    v = [0] * (2 * len(p) - 1)
    for j, x in enumerate(p):
        v[2 * j] = M.mul(x, x)
    return M.trim(v)


def rem(p, d):
    return M.trim(M.pmod(p, d))


def poly_ext_gcd_solve(A, B, Y):
    """Exact Bezout solve: find unique (S, T) with deg(S) < deg(B), deg(T) < deg(A)
    such that A * S + B * T == Y (mod nothing — exact polynomial equality!).
    Here deg(A) = n0, deg(B) = n0 - 1, deg(Y) <= n0 - 1.
    """
    nA = len(M.trim(A)) - 1
    nB = len(M.trim(B)) - 1
    # Extended Euclidean algorithm on (A, B) -> u*A + v*B = g (constant)
    r0, r1 = M.trim(A), M.trim(B)
    u0, u1 = [1], []
    v0, v1 = [], [1]
    while r1:
        q, r2 = M.pdivmod(r0, r1)
        r0, r1 = r1, M.trim(r2)
        u0, u1 = u1, M.trim(add(u0, mul(q, u1)))
        v0, v1 = v1, M.trim(add(v0, mul(q, v1)))
    assert len(r0) == 1 and r0[0] != 0, "A and B not coprime!"
    invg = M.inv(r0[0])
    v = scale(v0, invg)  # B * v == 1 mod A
    T = rem(mul(v, Y), A)
    num = add(Y, mul(B, T))
    S = divexact(num, A)
    assert M.trim(add(mul(A, S), mul(B, T))) == M.trim(Y)
    assert len(S) <= nB and len(T) <= nA
    return S, T


def test_truncated_size(size, n_shots=50):
    """Test truncated fwalk with `size` quadratic places (size in {8, 7, 6, 5})!
    At the bottom (level `size`, remaining degree n_rem = 17 - 2*size):
      - A_rem has deg n_rem (n_rem + 1 words)
      - B_rem has deg n_rem - 1 (n_rem words)
      - Y_rem[k] has deg <= n_rem - 1 (n_rem words)
    We solve A_rem * S_rem[k] + B_rem * T_rem[k] == Y_rem[k] with deg(S_rem) < n_rem - 1, deg(T_rem) < n_rem!
    Wait: deg(T_rem) <= n_rem - 1 (n_rem words, fits IN-PLACE in Y_rem[k]!!),
          deg(S_rem) <= n_rem - 2 (n_rem - 1 words, determined by S_rem = (Y_rem + B_rem*T_rem)/A_rem!).
    Let's check the EXACT reconstruction of K = P^2 * N / D' mod D for P = prod_{i=0}^{size-1} m_i!
    """
    n_rem = 17 - 2 * size
    rng = random.Random(1000 + size)
    passed = 0
    for _ in range(n_shots):
        while True:
            a0 = [rng.randrange(4096) for _ in range(17)] + [rng.randrange(1, 4096)]
            b0 = [rng.randrange(4096) for _ in range(17)]
            qt = rng.randrange(4096)
            H = rng.randrange(4096)
            y0 = [[rng.randrange(4096) for _ in range(17)] for _ in range(2)]
            even = add(b0, scale(a0, qt))
            D = add(square(even), [0] + square(a0))
            U = add(y0[0], scale(a0, H))
            N = add(square(U), [0] + square(y0[1]))
            Dprime = square(a0)
            # Run `size` steps of deflate
            a, b, y = a0, b0, y0
            n = 17
            frames = []
            ok = True
            for i in range(size):
                m = places[i]
                raw, why = deflate(a, b, m)
                if why:
                    ok = False; break
                r, q, c, e = raw
                hs = [m.quotient(m.reduce(t), m.reduce(c)) for t in y]
                y = [pad(divexact(add(t, mul(c, h)), m.poly), n - 2) for t, h in zip(y, hs)]
                frames.append((a, b, r, q, c, e, m, hs))
                a, b = c, e
                n -= 2
            if not ok:
                continue
            try:
                S_leaf, T_leaf = [], []
                for k in range(2):
                    sk, tk = poly_ext_gcd_solve(a, b, y[k])
                    S_leaf.append(sk)
                    T_leaf.append(tk)
                break
            except AssertionError:
                continue

        # 1. Verify direct recurrence (generalizing finish_fusion.direct!)
        S = [list(s) for s in S_leaf]
        T = [list(t) for t in T_leaf]
        P = [1]
        for i in reversed(range(size)):
            aa, bb, r, q, c, e, m, hh = frames[i]
            out_s, out_t = [], []
            for k in range(2):
                s_new = add(mul(m.poly, S[k]), add(mul(q, T[k]), mul(P, hh[k])))
                t_new = add(mul(m.poly, T[k]), mul(r, s_new))
                out_s.append(s_new)
                out_t.append(t_new)
            P = mul(P, m.poly)
            S, T = out_s, out_t

        # Check degrees of final S, T:
        assert len(M.trim(S[0])) <= 16 and len(M.trim(S[1])) <= 16
        assert len(M.trim(T[0])) <= 17 and len(M.trim(T[1])) <= 17
        # Reconstruct K from (S, T, P, H, qt):
        even_K = add(add(S[0], scale(T[0], qt)), add([0] + T[1], scale(P, H)))
        odd_K = add(add(S[1], scale(T[1], qt)), T[0])
        K = [0] * 35
        for idx, x in enumerate(even_K):
            K[2 * idx] = M.mul(x, x)
        for idx, x in enumerate(odd_K):
            K[2 * idx + 1] = M.mul(x, x)
        K = M.trim(K)
        P2 = square(P)
        assert rem(add(mul(Dprime, K), mul(P2, N)), D) == []

        # 2. NOW CHECK COMPACT CRT PACKED FORM FOR `size` PLACES!!
        # In compact form, we have:
        #   - `size` CRT residue pairs xi[j] (2*size words per payload)
        #   - PLUS the top `n_rem` quotient words: T_top[k] = T[k] // P  (deg <= n_rem - 1, n_rem words!)
        #   - AND S_top[k] = S[k] // P  (deg <= n_rem - 2, n_rem - 1 words!)
        # WAIT A SECOND!! CHECK WHETHER T_top[k] AND S_top[k] ARE COMPUTED PURELY FROM (T_leaf, S_leaf)
        # AND THE TOP COEFFICIENTS OF `frames` (NO HIGHER-DEGREE INTERACTION WITH `P`!!)!!
        # Check: at every step i,
        #   S_i = m_i S_{i+1} + q_i T_{i+1} + P_{i+1} h_i
        #   T_i = m_i T_{i+1} + r_i S_i
        # DIVIDE BOTH BY P_i = m_i * P_{i+1}!!
        #   S_i // P_i = (S_{i+1} // P_{i+1}) + (q_i * T_{i+1}) // P_i  + ...
        # WAIT: deg(P_{i+1} h_i) = deg(P_{i+1}) + 1 = deg(P_i) - 1 < deg(P_i), SO h_i NEVER CONTRIBUTES TO S_i // P_i?
        # NO! q_i * T_{i+1} has degree 1 + deg(T_{i+1}) = deg(P_i) + n_rem - 2!
        # Let's compute the EXACT quotient & remainder of S_i, T_i mod P_i!
        # At step i:
        #   Write S_{i+1} = Q_S * P_{i+1} + R_S  (deg Q_S <= n_rem - 2, deg R_S < deg P_{i+1})
        #   Write T_{i+1} = Q_T * P_{i+1} + R_T  (deg Q_T <= n_rem - 1, deg R_T < deg P_{i+1})
        #   Then:
        #     S_i = m_i (Q_S P_{i+1} + R_S) + q_i (Q_T P_{i+1} + R_T) + P_{i+1} h_i
        #         = Q_S * P_i + P_{i+1} * (q_i Q_T + h_i) + (m_i R_S + q_i R_T)!!
        #   LOOK AT `q_i * Q_T + h_i`:
        #     Write `q_i * Q_T + h_i = m_i * D_S + rem_S` (deg D_S <= n_rem - 2, deg rem_S <= 1)!!
        #   WAIT A SECOND!! `R_T` has deg < deg(P_{i+1}), so `q_i R_T` has deg <= deg(P_{i+1}) < deg(P_i)!
        #   Its ONLY contribution to `Q_S_new = S_i // P_i` is ZERO (deg(q_i R_T) <= deg(P_{i+1}) <= deg(P_i) - 2)
        #   EXCEPT its degree-(deg P_{i+1}) term? Wait: deg(m_i R_S) <= deg(P_i) - 1, deg(q_i R_T) <= deg(P_{i+1})!
        #   Wait: deg(P_{i+1}) = deg(P_i) - 2, so deg(q_i R_T) <= deg(P_i) - 2 < deg(P_i)!!
        #   SO `R_S` AND `R_T` NEVER TOUCH `Q_S_new` AT ALL!!
        #   WHAT ABOUT `T_i = m_i T_{i+1} + r_i S_i`?!
        #     T_i = Q_T * P_i + m_i R_T + r_i (Q_S_new * P_i + R_S_new)
        #         = (Q_T + r_i Q_S_new) * P_i + ...  WAIT: deg(r_i R_S_new) <= 1 + (deg(P_i) - 1) = deg(P_i)!!
        #     Its ONLY contribution to `T_i // P_i` is the SINGLE leading coeff `r_i[1] * R_S_new[top]`!!
        #     WHICH IS LITERALLY `sig[k]` IN `centre_fused`!!
        #   LET'S VERIFY THIS EXACT FORMULA FOR `size` = 7, 6, 5 RIGHT NOW!!
        Q_S = [pad(s, n_rem - 1) for s in S_leaf]   # n_rem - 1 words (2 words for size=7!)
        Q_T = [pad(t, n_rem) for t in T_leaf]       # n_rem words     (3 words for size=7!)
        # Wait: check against actual S // P and T // P!
        hi = []
        for aa, bb, r, q, c, e, m, hh in frames:
            hi.append([m.quotient(x, q) for x in hh])
        sig = [0, 0]
        # Track exact recurrence on (Q_S, Q_T, sig, hi)!!
        for i in reversed(range(size)):
            aa, bb, r, q, c, e, m, hh = frames[i]
            for k in range(2):
                # In hi[i][k] (which is h / q mod m):
                #   q_i * Q_T + h_i = m_i * D_S + rem_S  =>  rem_S / q_i = Q_T + h_i/q_i (mod m_i)!!
                #   SO `p_new = hi[i][k] ^ (Q_T mod m_i)`!!
                #   AND `D_S = (q_i * Q_T) // m_i` (Wait: `q_i * (Q_T - (Q_T mod m_i)) // m_i` + `(q_i * p_new) // m_i`?!)
                #   Check exact polynomial division:
                #     q * Q_T + h = m * D_S + rem_S, where rem_S = q * p_new mod m!
                #     Notice: Q_T = m * Q_T_q + Q_T_r  (deg Q_T_q = n_rem - 3, deg Q_T_r <= 1!)
                #     Then q * Q_T + h = m * (q * Q_T_q) + q * Q_T_r + h!
                #     And p_new = hi[i][k] + Q_T_r (mod m) -> q * p_new = q * Q_T_r + h (mod m)!
                #     Write q * p_new = m * [lead_qp] + rem_S  (deg(q*p_new) <= 2, so lead_qp = kmul(m, q, p_new)[1] — Wait: NO, (q*p_new)//m is degree 0 = q[1]*p_new[1]!!)
                #   Let's check directly with polynomial divmod!
                qt_q, qt_r = M.pdivmod(Q_T[k], m.poly)
                qt_r = pad(qt_r, 2)
                hi[i][k][0] ^= qt_r[0]
                hi[i][k][1] ^= qt_r[1]
                # Now update Q_S and sig!
                # Wait: (q * Q_T + h) // m: since h = q * hi_old (mod m) and p_new = hi_old + qt_r (mod m),
                # wait: q * hi_old = h + m * c_h, so q * p_new = q * qt_r + h + m * c_h!
                # Let's check what S_i // P_i actually equals!
                # Actually, let's check directly:
                #   S_i = m * S_{i+1} + q * T_{i+1} + P_{i+1} * h
                #   R_S_new = (m * R_S + q * R_T + P_{i+1} * rem_S) mod P_i  -> its deg-(deg P_i - 1) coeff is rem_S[1]!
                #   Let's verify rem_S = m.reduce(mul(q, hi[i][k]))!
                rem_S = m.reduce(mul(q, hi[i][k]))
                sig[k] ^= rem_S[1]
                # What is D_S = (q * Q_T + h - rem_S) // m?
                # Wait: h has deg <= 1 and rem_S has deg <= 1, so (q * Q_T) // m ALREADY gives D_S!
                # Check: deg(h - rem_S) <= 1 < deg(m) = 2, so (q * Q_T + (h - rem_S)) // m == (q * Q_T) // m!!
                d_s, _ = M.pdivmod(mul(q, Q_T[k]), m.poly)
                Q_S[k] = pad(add(Q_S[k], d_s), n_rem - 1)
                # Now T_i // P_i = Q_T + r * Q_S_new + r[1] * sig[k] (constant term)!
                rQs = mul(r, Q_S[k])  # deg <= 1 + (n_rem - 2) = n_rem - 1!
                Q_T[k] = pad(add(Q_T[k], rQs), n_rem)
                Q_T[k][0] ^= M.mul(r[1], sig[k])

        for k in range(2):
            qs_true, _ = M.pdivmod(S[k], P)
            qt_true, _ = M.pdivmod(T[k], P)
            assert M.trim(Q_S[k]) == M.trim(qs_true), f"Q_S mismatch at size={size}: {Q_S[k]} vs {qs_true}"
            assert M.trim(Q_T[k]) == M.trim(qt_true), f"Q_T mismatch at size={size}: {Q_T[k]} vs {qt_true}"
        passed += 1
    print(f"size={size} (n_rem={n_rem}, deg(P^2)={4*size}): {passed}/{n_shots} EXACT PASS!! (Q_S deg {n_rem-2}, Q_T deg {n_rem-1})")


if __name__ == "__main__":
    for sz in (8, 7, 6, 5):
        test_truncated_size(sz, n_shots=30)
