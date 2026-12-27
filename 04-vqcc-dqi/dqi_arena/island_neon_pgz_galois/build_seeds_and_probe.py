"""Build diverse analytic bilinear seeds for GF(2^8) and GF(2^12),
and test non-bilinear quadratic complexity & truncated polynomial mult ranks."""
import numpy as np


def gf_mul(a, b, n, mod):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << n):
            a ^= mod
        b >>= 1
    return res


def gf_pow(a, e, n, mod):
    res = 1
    while e:
        if e & 1:
            res = gf_mul(res, a, n, mod)
        a = gf_mul(a, a, n, mod)
        e >>= 1
    return res


def gf_inv(a, n, mod):
    if a == 0:
        return 0
    return gf_pow(a, (1 << n) - 2, n, mod)


def gf2_mat_inv(cols, n):
    """cols[j] is an n-bit int representing column j of M. Return M^{-1} as columns."""
    # Build rows of M augmented with I
    rows = [0] * n
    for i in range(n):
        r = 0
        for j in range(n):
            if (cols[j] >> i) & 1:
                r |= (1 << j)
        rows[i] = r | (1 << (n + i))
    for col in range(n):
        piv = next((r for r in range(col, n) if (rows[r] >> col) & 1), None)
        if piv is None:
            return None
        rows[col], rows[piv] = rows[piv], rows[col]
        for r in range(n):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
    inv_rows = [rows[i] >> n for i in range(n)]
    inv_cols = [0] * n
    for j in range(n):
        c = 0
        for i in range(n):
            if (inv_rows[i] >> j) & 1:
                c |= (1 << i)
        inv_cols[j] = c
    return inv_cols


def mat_T_vec(cols, v, n):
    """Given M with columns `cols`, compute M^T * v (dot product of each col with v)."""
    out = 0
    for j in range(n):
        if (cols[j] & v).bit_count() & 1:
            out |= (1 << j)
    return out


def mat_vec(cols, v, n):
    """Given M with columns `cols`, compute M * v."""
    out = 0
    for j in range(n):
        if (v >> j) & 1:
            out ^= cols[j]
    return out


def verify_terms(terms, n, mod):
    T = [[gf_mul(1 << i, 1 << j, n, mod) for j in range(n)] for i in range(n)]
    G = [[0] * n for _ in range(n)]
    for u, v, w in terms:
        for i in range(n):
            if (u >> i) & 1:
                for j in range(n):
                    if (v >> j) & 1:
                        G[i][j] ^= w
    return G == T


def save_terms(path, terms):
    with open(path, "w") as f:
        for u, v, w in terms:
            f.write(f"{u:03x} {v:03x} {w:03x}\n")


def load_terms(path):
    terms = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                terms.append(tuple(int(x, 16) for x in parts))
    return terms


def change_basis_terms(terms_src, basis_cols, n):
    """If basis_cols[j] is the target-field element corresponding to src basis bit j,
    so x_target = M * x_src (where M has columns basis_cols),
    then x_src = M^{-1} * x_target.
    For term (u_s, v_s, w_s) in src coords:
      <u_s, M^{-1} a> = <(M^{-1})^T u_s, a>
      output contribution = M * w_s
    """
    Minv = gf2_mat_inv(basis_cols, n)
    assert Minv is not None
    # (M^{-1})^T * u_s: rows of M^{-1} are cols of (M^{-1})^T, wait:
    # <u_s, M^{-1} a> = sum_i u_{s,i} (M^{-1} a)_i = sum_j a_j * <u_s, Minv_col_j> = mat_T_vec(Minv, u_s, n)
    out = []
    for u, v, w in terms_src:
        u2 = mat_T_vec(Minv, u, n)
        v2 = mat_T_vec(Minv, v, n)
        w2 = mat_vec(basis_cols, w, n)
        out.append((u2, v2, w2))
    return out


# 1. Build GF(2^4) rank-9 Karatsuba and GF(2^6) rank-15 (from best_gf6.txt)
# GF(4) mod x^2+x+1 (0x7): rank 3
GF4_MOD = 0x7
GF4_TERMS = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
assert verify_terms(GF4_TERMS, 2, GF4_MOD)

# GF(8) mod x^3+x+1 (0xb): rank 6
GF8_MOD = 0xB
GF8_TERMS = [(1, 1, 7), (2, 2, 5), (4, 4, 1), (3, 3, 2), (5, 5, 4), (6, 6, 3)]
# Wait check GF8_TERMS!
if not verify_terms(GF8_TERMS, 3, GF8_MOD):
    # Standard Karatsuba mod x^3+x+1:
    # c0=a0b0, c1=a0b1+a1b0, c2=a0b2+a1b1+a2b0, c3=a1b2+a2b1, c4=a2b2
    # mod x^3+x+1: x^3=x+1 (3), x^4=x^2+x (6)
    # p00 = a0b0 -> c0 (1)
    # p11 = a1b1 -> c2 (4)
    # p22 = a2b2 -> c4 -> 6
    # p01 = (a0+a1)(b0+b1) = a0b0+a1b1+c1 -> contributes 2 to c1, wait:
    # c0 = p00, c1 = p01^p00^p11, c2 = p02^p00^p22^p11, c3 = p12^p11^p22, c4 = p22
    # output = c0*1 ^ c1*2 ^ c2*4 ^ c3*3 ^ c4*6
    # coeff of p00: 1 ^ 2 ^ 4 = 7
    # coeff of p11: 2 ^ 4 ^ 3 = 5
    # coeff of p22: 4 ^ 3 ^ 6 = 1
    # coeff of p01: 2
    # coeff of p02: 4
    # coeff of p12: 3
    GF8_TERMS = [(1, 1, 7), (2, 2, 5), (4, 4, 1), (3, 3, 2), (5, 5, 4), (6, 6, 3)]
assert verify_terms(GF8_TERMS, 3, GF8_MOD)

# GF(16) = GF(4)[y]/(y^2+y+w) -> Karatsuba 3x3 = 9
# Standard GF(16) mod 0x13 (x^4+x+1): find embedding of GF(4)
def find_root(poly_fn, n, mod):
    for x in range(1, 1 << n):
        if poly_fn(x) == 0:
            return x
    return None


# Build GF(2^8) mod 0x11b rank-24 via P^1(GF(4)) CRT:
# Over GF(4), GF(2^8) = GF(4)[t]/(P_4(t)) where deg P_4 = 4.
# Product A(t)B(t) has deg <= 6 (7 coeffs over GF(4)).
# Use 5 places of deg 1: t=0, 1, w, w^2, inf (5 * 3 = 15 mults)
# + 1 irreducible quadratic over GF(4): q(t) = t^2 + t + w (1 * 9 = 9 mults)
# Total = 15 + 9 = 24 mults!
def build_crt_over_gf4(n_ext, target_mod, name_prefix):
    """Build bilinear multiplier for GF(2^{2*n_ext}) via CRT over GF(4)."""
    N = 2 * n_ext
    # Find w in GF(2^N) with w^2 + w + 1 = 0
    w = find_root(lambda x: gf_mul(x, x, N, target_mod) ^ x ^ 1, N, target_mod)
    assert w is not None
    w2 = gf_mul(w, w, N, target_mod)
    gf4_elems = [0, 1, w, w2]  # map 0..3 -> target field (0, 1, w, w+1)
    assert w2 == (w ^ 1)

    # Pick t = alpha (2) in GF(2^N); check {t^j, w*t^j for j=0..n_ext-1} is a basis
    t = 2
    basis = []
    p = 1
    for j in range(n_ext):
        basis.append(p)
        basis.append(gf_mul(w, p, N, target_mod))
        p = gf_mul(p, t, N, target_mod)
    assert gf2_mat_inv(basis, N) is not None, "basis singular"

    # Express t^k in GF(4) poly basis? Actually we can work directly in GF(4)[X]!
    # GF(4) arithmetic on 2-bit ints 0,1,2,3 mod 0x7:
    def f4_mul(a, b):
        return gf_mul(a, b, 2, 0x7)

    def f4_inv(a):
        return [0, 1, 3, 2][a]

    # Polynomial arithmetic over GF(4), list of coeffs [c0, c1, ...]
    def p_add(A, B):
        L = max(len(A), len(B))
        out = [(A[i] if i < len(A) else 0) ^ (B[i] if i < len(B) else 0) for i in range(L)]
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    def p_mul(A, B):
        out = [0] * (len(A) + len(B) - 1)
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                out[i + j] ^= f4_mul(a, b)
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    def p_divmod(A, B):
        A = list(A)
        db = len(B) - 1
        inv_lb = f4_inv(B[-1])
        q = [0] * max(1, len(A) - db)
        while len(A) - 1 >= db and not (len(A) == 1 and A[0] == 0):
            shift = len(A) - 1 - db
            coef = f4_mul(A[-1], inv_lb)
            q[shift] ^= coef
            for i in range(db + 1):
                A[shift + i] ^= f4_mul(coef, B[i])
            while len(A) > 1 and A[-1] == 0:
                A.pop()
        while len(q) > 1 and q[-1] == 0:
            q.pop()
        return q, A

    def p_egcd(A, B):
        r0, r1 = A, B
        s0, s1 = [1], [0]
        t0, t1 = [0], [1]
        while not (len(r1) == 1 and r1[0] == 0):
            q, r2 = p_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, p_add(s0, p_mul(q, s1))
            t0, t1 = t1, p_add(t0, p_mul(q, t1))
        inv = f4_inv(r0[-1])
        return [f4_mul(c, inv) for c in r0], [f4_mul(c, inv) for c in s0], [f4_mul(c, inv) for c in t0]

    # Product of two deg <= n_ext-1 polys has deg <= 2*n_ext - 2 (2*n_ext - 1 coeffs).
    # Taking inf handles leading coeff c_{2*n_ext-2} = a_{n_ext-1} * b_{n_ext-1}.
    # Remaining polynomial A(X)B(X) - c_{top} * M(X) has deg < 2*n_ext - 2 = deg(M),
    # so we need coprime finite moduli M_1..M_k with sum deg(M_i) = 2*n_ext - 2!
    # All 4 linear moduli: X, X+1, X+2, X+3 (deg 4)
    # Irreducible quadratics over GF(4): X^2 + b X + c with no roots in GF(4)
    irred_quads = []
    for b in range(4):
        for c in range(1, 4):
            # check roots
            has_root = any((f4_mul(x, x) ^ f4_mul(b, x) ^ c) == 0 for x in range(4))
            if not has_root:
                irred_quads.append([c, b, 1])
    assert len(irred_quads) == 6

    need_finite = 2 * n_ext - 2
    moduli = [[0, 1], [1, 1], [2, 1], [3, 1]]  # deg 4
    n_quads = (need_finite - 4) // 2
    assert 4 + 2 * n_quads == need_finite
    moduli += irred_quads[:n_quads]

    # Compute M = prod moduli (monic of deg need_finite)
    M = [1]
    for mi in moduli:
        M = p_mul(M, mi)
    assert len(M) - 1 == need_finite

    # CRT reconstruction polynomials E_i such that E_i == 1 mod M_i and 0 mod M_j (j!=i)
    E_polys = []
    for mi in moduli:
        Q, rem = p_divmod(M, mi)
        assert rem == [0]
        g, invQ, _ = p_egcd(Q, mi)
        assert g == [1]
        E_polys.append(p_mul(Q, invQ))

    # Helper to evaluate poly over GF(4) at t in target field GF(2^N)
    def eval_poly_target(P):
        res = 0
        tp = 1
        for c in P:
            if c:
                res ^= gf_mul(gf4_elems[c], tp, N, target_mod)
            tp = gf_mul(tp, t, N, target_mod)
        return res

    # Now build rank-1 terms in the basis `basis` (2*n_ext bits: bit 2*j + k is coeff of w^k * t^j)
    # Then convert back to target polynomial basis!
    terms_basis = []

    # Helper: for a GF(4)[X]/(M_i) of deg d (d=1 or 2), compute bit-level reduction map & mult terms
    # Actually: A(X) = sum_{j=0}^{n_ext-1} (a_{2j} + a_{2j+1} w) X^j.
    # For linear M_i = X + s: A(s) = sum_j (a_{2j} + a_{2j+1} w) s^j in GF(4) (2 bits).
    # For quadratic M_i = X^2 + b X + c: A(X) mod M_i = r_0 + r_1 X in GF(4)[X]/(M_i) (4 bits),
    #   multiplication in GF(4)[X]/(M_i) uses Karatsuba over GF(4):
    #   (r0 + r1 X)(s0 + s1 X) = r0 s0 + ((r0+r1)(s0+s1) - r0 s0 - r1 s1) X + r1 s1 X^2
    #   with X^2 = c + b X => 3 mults in GF(4) = 9 mults in GF(2)!
    def add_gf4_mult(u_f4, v_f4, out_poly_fn):
        """u_f4 = (u0, u1) bitmasks in N-bit input A giving the 2 bits of element in GF(4);
        v_f4 = (v0, v1) bitmasks in N-bit input B;
        out_poly_fn(bit_idx) returns target-field value when result in GF(4) is (1 << bit_idx)."""
        # GF4_TERMS: (1,1,1), (2,2,3), (3,3,2)
        for tu, tv, tw in GF4_TERMS:
            um = (u_f4[0] if (tu & 1) else 0) ^ (u_f4[1] if (tu & 2) else 0)
            vm = (v_f4[0] if (tv & 1) else 0) ^ (v_f4[1] if (tv & 2) else 0)
            wm = (out_poly_fn(0) if (tw & 1) else 0) ^ (out_poly_fn(1) if (tw & 2) else 0)
            terms_basis.append((um, vm, wm))

    # 1) Infinity place: c_top = a_{n_ext-1} * b_{n_ext-1}, contributes c_top * M(X) (wait: A*B = (A*B mod M) + c_top * M!)
    # Check! A*B has deg <= 2*n_ext - 2 = deg(M), and M is monic!
    # So A*B - c_top * M has deg < deg(M), and equals A*B mod M!
    # Wait: (A*B) = (A*B mod M) + c_top * M!
    # Because M == 0 mod M_i, CRT of (A*B mod M_i) recovers (A*B mod M) = A*B - c_top * M!!
    # So A*B = sum_i CRT_i + c_top * M!!
    u_top = (1 << (2 * (n_ext - 1)), 1 << (2 * (n_ext - 1) + 1))
    M_val_0 = eval_poly_target(M)
    M_val_1 = eval_poly_target([f4_mul(2, c) for c in M])
    add_gf4_mult(u_top, u_top, lambda b: M_val_1 if b else M_val_0)

    # 2) Finite moduli M_i
    for mi, Ei in zip(moduli, E_polys):
        d = len(mi) - 1
        # Compute X^j mod mi for j = 0..n_ext-1
        rem_pow = []
        cur = [1]
        for j in range(n_ext):
            _, r = p_divmod(cur, mi)
            r = r + [0] * (d - len(r))
            rem_pow.append(r)
            cur = [0] + cur
        if d == 1:
            # Evaluation at root s = mi[0]: bitmasks for 2 bits of A(s)
            u0 = u1 = 0
            for j in range(n_ext):
                c = rem_pow[j][0]  # in GF(4)
                # (a_{2j} + w a_{2j+1}) * c
                for k in range(2):
                    prod = f4_mul(1 << k, c)
                    if prod & 1:
                        u0 |= (1 << (2 * j + k))
                    if prod & 2:
                        u1 |= (1 << (2 * j + k))
            e0 = eval_poly_target(Ei)
            e1 = eval_poly_target([f4_mul(2, x) for x in Ei])
            add_gf4_mult((u0, u1), (u0, u1), lambda b, e0=e0, e1=e1: e1 if b else e0)
        else:
            # d == 2: mi = [c, b, 1], X^2 = c + b X
            c_mi, b_mi = mi[0], mi[1]
            # Extract bitmasks for r0 (2 bits) and r1 (2 bits) of A(X) mod mi
            u_r = [[0, 0], [0, 0]]
            for j in range(n_ext):
                for coeff_idx in range(2):
                    c = rem_pow[j][coeff_idx]
                    for k in range(2):
                        prod = f4_mul(1 << k, c)
                        if prod & 1:
                            u_r[coeff_idx][0] |= (1 << (2 * j + k))
                        if prod & 2:
                            u_r[coeff_idx][1] |= (1 << (2 * j + k))
            # Karatsuba in GF(4)[X]/(X^2 + b X + c):
            # p0 = r0 * s0 -> contributes (1 + X) * p0? Wait:
            # r0 s0 + ( (r0+r1)(s0+s1) + r0 s0 + r1 s1 ) X + r1 s1 (c + b X)
            # = [1 + X] * p0  +  [c + (1 + b) X] * p1  +  [X] * p01
            # Multiply each weight polynomial by Ei, reduce mod M, evaluate at t!
            def weight_eval(wpoly, bit):
                wp = [f4_mul(1 << bit, x) for x in wpoly]
                _, full = p_divmod(p_mul(wp, Ei), M)
                return eval_poly_target(full)

            # p0 = r0 * s0, weight = [1, 1]
            add_gf4_mult(tuple(u_r[0]), tuple(u_r[0]), lambda bit: weight_eval([1, 1], bit))
            # p1 = r1 * s1, weight = [c_mi, 1 ^ b_mi]
            add_gf4_mult(tuple(u_r[1]), tuple(u_r[1]), lambda bit: weight_eval([c_mi, 1 ^ b_mi], bit))
            # p01 = (r0+r1)*(s0+s1), weight = [0, 1]
            u01 = (u_r[0][0] ^ u_r[1][0], u_r[0][1] ^ u_r[1][1])
            add_gf4_mult(u01, u01, lambda bit: weight_eval([0, 1], bit))

    # Convert input masks from `basis` coords to target polynomial coords!
    # Wait: outputs wm are ALREADY in target polynomial coords!
    # Inputs u, v are currently masks on x_basis = M^{-1} x_target, so u_target = (M^{-1})^T u_basis!
    Minv = gf2_mat_inv(basis, N)
    terms_target = [(mat_T_vec(Minv, u, N), mat_T_vec(Minv, v, N), w) for u, v, w in terms_basis]
    assert verify_terms(terms_target, N, target_mod), f"FAILED {name_prefix}!"
    print(f"Built {name_prefix}: GF(2^{N}) mod {hex(target_mod)} -> rank = {len(terms_target)} (VERIFIED!)")
    return terms_target


# Build GF(2^8) rank-24 seed and GF(2^12) P^1(GF(4)) rank-42 seed
t8 = build_crt_over_gf4(4, 0x11B, "gf8_p1_gf4")
save_terms("seed_gf8_24.txt", t8)

t12_gf4 = build_crt_over_gf4(6, 0x1053, "gf12_p1_gf4")
save_terms("seed_gf12_42_gf4.txt", t12_gf4)

# Build GF(2^12) = GF(64)[w]/(w^2 + w + v) Karatsuba rank 3 * 15 = 45 using best_gf6.txt!
gf6_terms = load_terms("best_gf6.txt")
assert len(gf6_terms) == 15 and verify_terms(gf6_terms, 6, 0x43)

# Find embedding of GF(2^6) mod 0x43 inside GF(2^12) mod 0x1053:
# Need g in GF(2^12) with g^6 + g + 1 = 0
def gf12_mul(a, b): return gf_mul(a, b, 12, 0x1053)
g6 = find_root(lambda x: gf_pow(x, 6, 12, 0x1053) ^ x ^ 1, 12, 0x1053)
assert g6 is not None
# Check g6 powers 1, g6, ..., g6^5 span GF(64)
g6_pows = [gf_pow(g6, i, 12, 0x1053) for i in range(6)]
# Pick w in GF(2^12) \ GF(64), e.g., w = 2 (alpha). Check w^2 = c0 + c1 * w with c0, c1 in GF(64)
# Actually any w not in GF(64) satisfies w^2 + (w + w^64) w + w * w^64 = 0!
w12 = 2
w12_conj = gf_pow(w12, 64, 12, 0x1053)
tr_w = w12 ^ w12_conj
nm_w = gf12_mul(w12, w12_conj)
basis_64_2 = g6_pows + [gf12_mul(p, w12, ) for p in g6_pows]
Minv_64_2 = gf2_mat_inv(basis_64_2, 12)
assert Minv_64_2 is not None

# Karatsuba in GF(64)[w]/(w^2 + tr_w * w + nm_w):
# (a0 + a1 w)(b0 + b1 w) = a0 b0 + ((a0+a1)(b0+b1) + a0 b0 + a1 b1) w + a1 b1 (nm_w + tr_w w)
# = (1 + w) * (a0 b0) + (nm_w + (1 + tr_w) w) * (a1 b1) + w * ((a0+a1)(b0+b1))
def lift_gf6_to_gf12(x6):
    res = 0
    for i in range(6):
        if (x6 >> i) & 1:
            res ^= g6_pows[i]
    return res

terms_45_karat = []
for u6, v6, w6 in gf6_terms:
    w_elem = lift_gf6_to_gf12(w6)
    # p0 = a0 * b0 -> weight (1 + w12)
    terms_45_karat.append((u6, v6, gf12_mul(w_elem, 1 ^ w12)))
    # p1 = a1 * b1 -> weight (nm_w + (1 + tr_w)*w12)
    terms_45_karat.append((u6 << 6, v6 << 6, gf12_mul(w_elem, nm_w ^ gf12_mul(1 ^ tr_w, w12))))
    # p01 = (a0+a1)*(b0+b1) -> weight w12
    terms_45_karat.append((u6 | (u6 << 6), v6 | (v6 << 6), gf12_mul(w_elem, w12)))

terms_45_target = [(mat_T_vec(Minv_64_2, u, 12), mat_T_vec(Minv_64_2, v, 12), w) for u, v, w in terms_45_karat]
assert verify_terms(terms_45_target, 12, 0x1053)
save_terms("seed_gf12_45_gf64.txt", terms_45_target)
print(f"Built gf12_karat_gf64: rank = {len(terms_45_target)} (VERIFIED!)")
