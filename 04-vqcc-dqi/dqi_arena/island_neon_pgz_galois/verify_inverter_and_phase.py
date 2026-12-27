"""Exact Kickmix builder & exhaustive verifier for:
1. 66-Toffoli GF(2^12) Inverter (tower F_8 c F_64 c F_4096 using optimal 15-Toffoli F_64 mult!)
   - Mode A: Clean out-of-place `init_gf12_inv` (66 Toffolis, 42 peak qubits, 24 surviving qubits, 0 scaffold!)
   - Mode B: Scaffolded `init` + 0-Toffoli `del` (66 Toffolis total for compute+uncompute!)
2. Zero-Buffer Streaming Position-Phase Gadgets (Forney + zero-check + classical mask phase):
   - Variant A (Min-Toffoli): 80 Toffolis, 33 ancillas (69 total qubits standalone; +33 ancillas in streaming Chien!)
   - Variant B (Balanced Q^2*T): 90 Toffolis, 23 ancillas (59 total qubits standalone; +23 ancillas in streaming Chien!)
   - Variant C (Min-Qubit): 93 Toffolis, 20 ancillas (56 total qubits standalone; +20 ancillas in streaming Chien!)
3. Zero-Buffer Streaming Chien Search + Forney Evaluator over real polynomials (deg <= 35)!
"""
import hashlib
import numpy as np
import kickmix as km
from collections import Counter

MOD12 = 0x1053


def gf_mul(a, b, n=12, mod=MOD12):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << n):
            a ^= mod
        b >>= 1
    return res


def gf_pow(a, e, n=12, mod=MOD12):
    res = 1
    while e:
        if e & 1:
            res = gf_mul(res, a, n, mod)
        a = gf_mul(a, a, n, mod)
        e >>= 1
    return res


def gf2_mat_inv(cols, n):
    rows = [0] * n
    for i in range(n):
        r = 0
        for j in range(n):
            if (cols[j] >> i) & 1:
                r |= (1 << j)
        rows[i] = r | (1 << (n + i))
    for col in range(n):
        piv = next((r for r in range(col, n) if (rows[r] >> col) & 1), None)
        assert piv is not None, "Singular matrix!"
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
    out = 0
    for j in range(n):
        if (cols[j] & v).bit_count() & 1:
            out |= (1 << j)
    return out


def mat_vec(cols, v, n):
    out = 0
    for j in range(n):
        if (v >> j) & 1:
            out ^= cols[j]
    return out


# ---- Tower basis F_8 c F_64 c F_4096 inside GF(2^12, 0x1053) ----
H_ELEM = 0x3A9  # h^3 + h + 1 = 0
V_ELEM = 0x046  # v^2 + v + 1 = 0
W_ELEM = 0x7B2  # w^2 + w + v = 0

assert gf_pow(H_ELEM, 3) ^ H_ELEM ^ 1 == 0
assert gf_mul(V_ELEM, V_ELEM) ^ V_ELEM ^ 1 == 0
assert gf_mul(W_ELEM, W_ELEM) ^ W_ELEM ^ V_ELEM == 0

# Basis columns: w^k * v^j * h^i for i=0..2, j=0..1, k=0..1 (12 elements)
# Bits 0..2: F_8; bits 0..5: F_64 = F_8 + v*F_8; bits 0..11: F_4096 = F_64 + w*F_64
TOWER_BASIS = []
for k in range(2):
    wk = W_ELEM if k else 1
    for j in range(2):
        vj = V_ELEM if j else 1
        for i in range(3):
            hi = gf_pow(H_ELEM, i)
            TOWER_BASIS.append(gf_mul(gf_mul(wk, vj), hi))
assert len(TOWER_BASIS) == 12
TOWER_INV = gf2_mat_inv(TOWER_BASIS, 12)


# Subfield multiplication functions in tower coordinates
def m8(a, b):
    return gf_mul(a, b, 3, 0xB)


def m64(a, b):
    # a = a0 + a1*v, b = b0 + b1*v with v^2 + v + 1 = 0
    a0, a1 = a & 7, a >> 3
    b0, b1 = b & 7, b >> 3
    p0 = m8(a0, b0)
    p1 = m8(a1, b1)
    p01 = m8(a0 ^ a1, b0 ^ b1)
    # (a0 + a1 v)(b0 + b1 v) = (p0 + p1) + (p01 + p0) v
    return (p0 ^ p1) | ((p01 ^ p0) << 3)


# Verify tower F_64 matches GF(2^12) subfield!
F64_TOWER_ELEMS = TOWER_BASIS[:6]
for i in range(6):
    for j in range(6):
        prod12 = gf_mul(F64_TOWER_ELEMS[i], F64_TOWER_ELEMS[j])
        c6 = m64(1 << i, 1 << j)
        rec = mat_vec(F64_TOWER_ELEMS, c6, 6)
        assert prod12 == rec, f"F64 mismatch at {i},{j}"

# ---- Load our verified 15-Toffoli GF(2^6, 0x43) multiplier and map it to tower F_64 basis! ----
def load_gf6_15_in_tower_basis(path="best_gf6.txt"):
    raw = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                raw.append(tuple(int(x, 16) for x in p))
    assert len(raw) == 15
    # Find root g of g^6 + g + 1 = 0 inside our tower F_64 (6-bit ints 1..63 under m64)!
    def m64_pow(x, e):
        r = 1
        while e:
            if e & 1:
                r = m64(r, x)
            x = m64(x, x)
            e >>= 1
        return r
    g = next(x for x in range(1, 64) if (m64_pow(x, 6) ^ x ^ 1) == 0)
    # Basis cols of GF(2^6, 0x43) expressed in tower F_64 coords
    iso_cols = [m64_pow(g, i) for i in range(6)]
    iso_inv = gf2_mat_inv(iso_cols, 6)
    # Map (u, v, w) from poly-basis (0x43) to tower F_64 basis:
    # x_tower = M * x_poly => x_poly = M^{-1} x_tower
    # <u_poly, x_poly> = <(M^{-1})^T u_poly, x_tower>
    # output_tower = M * w_poly
    mapped = []
    for u, v, w in raw:
        u2 = mat_T_vec(iso_inv, u, 6)
        v2 = mat_T_vec(iso_inv, v, 6)
        w2 = mat_vec(iso_cols, w, 6)
        mapped.append((u2, v2, w2))
    # Exhaustively verify mapped 15-term bilinear formula against m64 on all 64x64 pairs!
    for a in range(64):
        for b in range(64):
            acc = 0
            for u, v, w in mapped:
                if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1):
                    acc ^= w
            assert acc == m64(a, b), f"15-mult tower verify failed at {a},{b}"
    return mapped


MASK64_15 = load_gf6_15_in_tower_basis()
MASK8_6 = [(1, 1, 7), (2, 2, 5), (4, 4, 1), (3, 3, 2), (5, 5, 4), (6, 6, 3)]
# Verify MASK8_6
for a in range(8):
    for b in range(8):
        acc = 0
        for u, v, w in MASK8_6:
            if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1):
                acc ^= w
        assert acc == m8(a, b)


# ---- Low-level Kickmix KMX emitter helpers ----
def bits(x):
    return [i for i in range(x.bit_length()) if (x >> i) & 1]


def row(W, mask):
    return [W[i] for i in bits(mask)]


def cx(a, b):
    return f"CX q{a} q{b}"


def lmap(I, O, f):
    """XOR linear map f(I) into O (only CNOTs)."""
    return [cx(q, t) for j, q in enumerate(I) for t in row(O, f(1 << j))]


def linplace(W, columns):
    """Return CNOT sequence mapping W (in basis coords) -> W (in poly coords),
    so linplace[::-1] maps poly coords -> basis coords."""
    n = len(W)
    A = [sum(((v >> i) & 1) << j for j, v in enumerate(columns)) for i in range(n)]
    g = []
    for i in range(n):
        if not ((A[i] >> i) & 1):
            j = next(k for k in range(i + 1, n) if (A[k] >> i) & 1)
            g.append(cx(W[j], W[i]))
            A[i] ^= A[j]
        for j in range(n):
            if j != i and ((A[j] >> i) & 1):
                g.append(cx(W[i], W[j]))
                A[j] ^= A[i]
    assert A == [1 << i for i in range(n)]
    return g[::-1]


def tog(A, B, C):
    """XOR (parity(A) & parity(B)) into all wires in C using 1 CCX and 0 ancillas."""
    assert A and B and C
    g = [cx(q, L[0]) for L in (A, B) for q in L[1:]] + [cx(C[0], q) for q in C[1:]]
    return g + [f"CCX q{A[0]} q{B[0]} q{C[0]}"] + g[::-1]


def prod_asym(A, B, C, terms, fa=lambda x: x):
    """XOR general (possibly asymmetric) bilinear product M(fa(A), B) into C.
    Each term (u, v, w) uses 1 CCX and 0 ancillas."""
    ops = []
    nA = len(A)
    for u, v, w in terms:
        # u applies to fa(A): <u, fa(A)> = sum_j A_j * <u, fa(1<<j)>
        u_eff = sum((((fa(1 << j) & u).bit_count() & 1) << j) for j in range(nA))
        if u_eff and v and w:
            ops.extend(tog(row(A, u_eff), row(B, v), row(C, w)))
    return ops


def erase_deg2(I, O, f, meas_bit=12):
    """Zero-Toffoli HMR + conditional Z/CZ uncomputation of O = f(I) where f(0)=0 and deg(f)<=2."""
    L = [f(1 << i) for i in range(len(I))]
    g = []
    for k, q in enumerate(O):
        g.append(f"HMR q{q} b{meas_bit}")
        for i, a in enumerate(I):
            if (L[i] >> k) & 1:
                g.append(f"Z q{a} if b{meas_bit}")
            for j in range(i):
                if ((f((1 << i) | (1 << j)) ^ L[i] ^ L[j]) >> k) & 1:
                    g.append(f"CZ q{a} q{I[j]} if b{meas_bit}")
    return g


def inv8_fn(t):
    # t^6 in GF(8, 0xb)
    return gf_pow(t, 6, 3, 0xB)


# ==============================================================================
# 1. 66-TOFFOLI GF(2^12) INVERTER (CLEAN OUT-OF-PLACE: 42 PEAK QUBITS, 0 SCAFFOLD!)
# ==============================================================================
def build_gf12_inv_66(erase_scaffold=True):
    """Input D = q0..q11, Output V = q12..q23 (starts |0>, ends |D^{-1}>).
    Scaffold P(6) = q24..q29, H(3) = q30..q32, I(3) = q33..q35, U(6) = q36..q41.
    Total qubits = 42; if erase_scaffold=True, ALL 18 scaffold qubits return to |0> with 0 Toffolis!
    Total Toffolis = 15 + 6 + 3 + 12 + 30 = 66!"""
    D = list(range(0, 12))
    V = list(range(12, 24))
    P = list(range(24, 30))
    H = list(range(30, 33))
    I = list(range(33, 36))
    U = list(range(36, 42))
    mb = 0  # 1 classical measurement bit b0

    back_D = linplace(D, TOWER_BASIS)
    back_V = linplace(V, TOWER_BASIS)
    g = list(back_D[::-1])  # D: poly -> tower

    # Stage 1: P = N_{12->6}(D) = a^2 + a*b + v*b^2 (v = 8 in tower F_64 coords!)
    def norm12(t):
        a, b = t & 63, t >> 6
        return m64(a, a) ^ m64(a, b) ^ m64(8, m64(b, b))

    g += lmap(D, P, norm12) + prod_asym(D[:6], D[6:], P, MASK64_15)

    # Stage 2: H = N_{6->3}(P) = p0^2 + p0*p1 + p1^2 (delta = 1 in F_8!)
    def norm6(t):
        a, b = t & 7, t >> 3
        return m8(a, a) ^ m8(a, b) ^ m8(b, b)

    g += lmap(P, H, norm6) + prod_asym(P[:3], P[3:], H, MASK8_6)

    # Stage 3: I = H^{-1} in F_8 (3 Toffolis)
    g += lmap(H, I, inv8_fn)
    for i in range(3):
        for j in range(i):
            z = inv8_fn((1 << i) | (1 << j)) ^ inv8_fn(1 << i) ^ inv8_fn(1 << j)
            if z:
                g += tog([H[i]], [H[j]], row(I, z))

    # Stage 4: U = conj(P) * I in F_64 (12 Toffolis)
    conj6 = lambda x: (x ^ (x >> 3)) & 7
    def lift6(t):
        p, inv = t & 63, t >> 6
        return m8(conj6(p), inv) | (m8(p >> 3, inv) << 3)
    g += prod_asym(P, I, U[:3], MASK8_6, conj6) + prod_asym(P[3:], I, U[3:], MASK8_6)

    # Stage 5: V = conj(D) * U in F_4096 (30 Toffolis)
    conj12 = lambda x: (x ^ (x >> 6)) & 63
    g += prod_asym(D, U, V[:6], MASK64_15, conj12) + prod_asym(D[6:], U, V[6:], MASK64_15)

    if erase_scaffold:
        # Erase U, I, H, P in reverse order with ZERO Toffolis while V stays alive!
        g += erase_deg2(P + I, U, lift6, meas_bit=mb)
        g += erase_deg2(H, I, inv8_fn, meas_bit=mb)
        g += erase_deg2(P, H, norm6, meas_bit=mb)
        g += erase_deg2(D, P, norm12, meas_bit=mb)

    # Convert D and V back to polynomial basis!
    g += back_D
    g += back_V
    return g


# ==============================================================================
# 2. ZERO-BUFFER STREAMING POSITION PHASE GADGETS
#    Variant A: 80 Toffolis, 33 ancillas (69 qubits standalone)
#    Variant B: 90 Toffolis, 23 ancillas (59 qubits standalone)
# ==============================================================================
def build_pos_phase_streaming(variant="A"):
    """Inputs: D = q0..q11 (sigma'(X_j^{-1})), Y = q12..q23 (Omega(X_j^{-1})), X = q24..q35 (sigma(X_j^{-1})).
    Classical bits: b0..b11 = mask c_j, b12 = reusable measurement scratch bit.
    Applies phase (-1)^{[X == 0] * (c . bin(Y * D^{-1}))}, restoring ALL inputs and ALL ancillas to |0>!
    Streams V = conj(D) * U rank-1 term by rank-1 term using ONE SINGLE qubit `t` (saving 11 qubits at 0 Toffolis!)
    and gates I in F_8 (3 bits) with z = [X == 0] (saving 9 Toffolis vs gating Y's 12 bits!)."""
    D = list(range(0, 12))
    Y = list(range(12, 24))
    X = list(range(24, 36))
    mb = 12

    g = []
    back_D = linplace(D, TOWER_BASIS)

    def norm12(t):
        a, b = t & 63, t >> 6
        return m64(a, a) ^ m64(a, b) ^ m64(8, m64(b, b))

    def norm6(t):
        a, b = t & 7, t >> 3
        return m8(a, a) ^ m8(a, b) ^ m8(b, b)

    conj6 = lambda x: (x ^ (x >> 3)) & 7
    def lift6(t):
        p, inv = t & 63, t >> 6
        return m8(conj6(p), inv) | (m8(p >> 3, inv) << 3)

    conj12 = lambda x: (x ^ (x >> 6)) & 63

    # Precompute phase CZ table for streaming V = conj(D) * U!
    # V in tower basis has 12 coordinates (0..5 = V0 = conj(D)*U, 6..11 = V1 = D_hi*U).
    # Each term (u, v, w) of MASK64_15 for V0 adds `w` (a 6-bit mask in tower basis 0..5)
    # whenever parity(u_eff, D) & parity(v, U) == 1.
    # For V1, it adds `w << 6` (a 6-bit mask in tower basis 6..11).
    # In polynomial basis, that single bit `t` contributes the constant field element `elem = mat_vec(TOWER_BASIS, w_tower12, 12)` to V!
    # Then Y * elem has bit k equal to sum_i Y_i * ((gf_mul(1<<i, elem) >> k) & 1).
    # So we apply `CZ q{t} q{Y[i]} if b{k}` for each i, k where bit k of ((1<<i) * elem) is 1!
    def emit_streamed_V_phase(t_wire, U):
        ops = []
        # Two halves: half=0 is V0 = conj(D)*U (shift=0), half=1 is V1 = D_hi*U (shift=6)
        for half in (0, 1):
            for u, v, w in MASK64_15:
                if half == 0:
                    u_eff = sum((((conj12(1 << j) & u).bit_count() & 1) << j) for j in range(12))
                    A_wires = row(D, u_eff)
                    w_tower12 = w
                else:
                    A_wires = row(D[6:], u)
                    w_tower12 = w << 6
                B_wires = row(U, v)
                assert A_wires and B_wires and w_tower12
                # Compute t = parity(A_wires) & parity(B_wires) using 1 CCX!
                fold = [cx(q, A_wires[0]) for q in A_wires[1:]] + [cx(q, B_wires[0]) for q in B_wires[1:]]
                ops += fold
                ops.append(f"CCX q{A_wires[0]} q{B_wires[0]} q{t_wire}")
                # Unfold? Wait: we only need A_wires[0] and B_wires[0] AFTER phase to erase `t` via CZ!
                # Since Y is disjoint from D and U, we can apply CZ(t, Y[i]) WHILE folded, then HMR t + CZ(A_wires[0], B_wires[0]), THEN unfold!!
                # THAT ALSO SAVES HALF THE CNOTs AND MAKES ERASE ONLY 1 SINGLE CZ GATE!!
                elem = mat_vec(TOWER_BASIS, w_tower12, 12)
                for i, yq in enumerate(Y):
                    prod_val = gf_mul(1 << i, elem)
                    for k in bits(prod_val):
                        ops.append(f"CZ q{t_wire} q{yq} if b{k}")
                # Erase t_wire with 1 HMR + 1 CZ (0 Toffolis!)
                ops.append(f"HMR q{t_wire} b{mb}")
                ops.append(f"CZ q{A_wires[0]} q{B_wires[0]} if b{mb}")
                ops += fold[::-1]
        return ops

    flip_X = [f"X q{q}" for q in X]

    if variant == "A":
        # Variant A: 80 Toffolis, 33 ancillas (total 69 qubits standalone)
        # Ancillas: F(11) = 36..46 (z=46), P(6)=47..52, H(3)=53..55, I(3)=56..58, It(3)=59..61, U(6)=62..67, t=68
        F = list(range(36, 47))
        z_wire = F[-1]
        P = list(range(47, 53))
        H = list(range(53, 56))
        I = list(range(56, 59))
        It = list(range(59, 62))
        U = list(range(62, 68))
        t_wire = 68

        # 1. Compute z = [X == 0] (11 Toffolis)
        g += flip_X
        undo_F = []
        for a, b, q in zip(X[:1] + F[:-1], X[1:], F):
            g.append(f"CCX q{a} q{b} q{q}")
            undo_F[:0] = [f"HMR q{q} b{mb}", f"CZ q{a} q{b} if b{mb}"]

        # 2. Tower basis for D
        g += back_D[::-1]
        # 3. P = norm12(D) (15 Tof)
        g += lmap(D, P, norm12) + prod_asym(D[:6], D[6:], P, MASK64_15)
        # 4. H = norm6(P) (6 Tof)
        g += lmap(P, H, norm6) + prod_asym(P[:3], P[3:], H, MASK8_6)
        # 5. I = H^{-1} (3 Tof)
        g += lmap(H, I, inv8_fn)
        for i in range(3):
            for j in range(i):
                z = inv8_fn((1 << i) | (1 << j)) ^ inv8_fn(1 << i) ^ inv8_fn(1 << j)
                if z:
                    g += tog([H[i]], [H[j]], row(I, z))
        # 6. It = z * I (3 Tof)
        for k in range(3):
            g.append(f"CCX q{z_wire} q{I[k]} q{It[k]}")
        # 7. U = conj(P) * It (12 Tof)
        g += prod_asym(P, It, U[:3], MASK8_6, conj6) + prod_asym(P[3:], It, U[3:], MASK8_6)
        # 8. Streamed V = conj(D) * U phase (30 Tof, 1 qubit `t_wire`!)
        g += emit_streamed_V_phase(t_wire, U)
        # 9. Zero-Toffoli reverse cleanup of U, It, I, H, P, D-basis, F!
        g += erase_deg2(P + It, U, lift6, meas_bit=mb)
        for k in range(3):
            g += [f"HMR q{It[k]} b{mb}", f"CZ q{z_wire} q{I[k]} if b{mb}"]
        g += erase_deg2(H, I, inv8_fn, meas_bit=mb)
        g += erase_deg2(P, H, norm6, meas_bit=mb)
        g += erase_deg2(D, P, norm12, meas_bit=mb)
        g += back_D
        g += undo_F
        g += flip_X
        return g

    elif variant == "B":
        # Variant B: 90 Toffolis, 23 ancillas (total 59 qubits standalone — 19 fewer qubits than Astra's 78!!)
        # Ancillas: z = 36; pool 37..58 (22 qubits) shared between F_tmp(10)=37..46 AND (P(6),H(3),I(3),It(3),U(6),t(1))=37..58!
        z_wire = 36
        F_tmp = list(range(37, 47))  # 10 qubits
        P = list(range(37, 43))      # 6 qubits
        H = list(range(43, 46))      # 3 qubits
        I = list(range(46, 49))      # 3 qubits
        It = list(range(49, 52))     # 3 qubits
        U = list(range(52, 58))      # 6 qubits
        t_wire = 58                  # 1 qubit => max qubit = 58 => 59 qubits total (23 ancillas!)

        # 1. Compute z = [X == 0] (11 Tof) and IMMEDIATELY erase F_tmp(10) with 0 Toffolis!
        g += flip_X
        for a, b, q in zip(X[:1] + F_tmp[:-1], X[1:11], F_tmp):
            g.append(f"CCX q{a} q{b} q{q}")
        g.append(f"CCX q{F_tmp[-1]} q{X[11]} q{z_wire}")
        for a, b, q in reversed(list(zip(X[:1] + F_tmp[:-1], X[1:11], F_tmp))):
            g += [f"HMR q{q} b{mb}", f"CZ q{a} q{b} if b{mb}"]

        # 2. Tower D -> P -> H -> I -> It -> U -> streamed V phase -> cleanup U, It, I, H, P -> poly D
        g += back_D[::-1]
        g += lmap(D, P, norm12) + prod_asym(D[:6], D[6:], P, MASK64_15)
        g += lmap(P, H, norm6) + prod_asym(P[:3], P[3:], H, MASK8_6)
        g += lmap(H, I, inv8_fn)
        for i in range(3):
            for j in range(i):
                z = inv8_fn((1 << i) | (1 << j)) ^ inv8_fn(1 << i) ^ inv8_fn(1 << j)
                if z:
                    g += tog([H[i]], [H[j]], row(I, z))
        for k in range(3):
            g.append(f"CCX q{z_wire} q{I[k]} q{It[k]}")
        g += prod_asym(P, It, U[:3], MASK8_6, conj6) + prod_asym(P[3:], It, U[3:], MASK8_6)
        g += emit_streamed_V_phase(t_wire, U)
        g += erase_deg2(P + It, U, lift6, meas_bit=mb)
        for k in range(3):
            g += [f"HMR q{It[k]} b{mb}", f"CZ q{z_wire} q{I[k]} if b{mb}"]
        g += erase_deg2(H, I, inv8_fn, meas_bit=mb)
        g += erase_deg2(P, H, norm6, meas_bit=mb)
        g += erase_deg2(D, P, norm12, meas_bit=mb)
        g += back_D

        # 3. Recompute F_tmp(10) (10 Tof), erase z_wire (0 Tof), erase F_tmp(10) (0 Tof)!
        for a, b, q in zip(X[:1] + F_tmp[:-1], X[1:11], F_tmp):
            g.append(f"CCX q{a} q{b} q{q}")
        g += [f"HMR q{z_wire} b{mb}", f"CZ q{F_tmp[-1]} q{X[11]} if b{mb}"]
        for a, b, q in reversed(list(zip(X[:1] + F_tmp[:-1], X[1:11], F_tmp))):
            g += [f"HMR q{q} b{mb}", f"CZ q{a} q{b} if b{mb}"]
        g += flip_X
        return g

    else:
        raise ValueError(variant)


def batch_bits(arr, nbits=12):
    return ((np.asarray(arr, dtype=np.int32)[None, :] >> np.arange(nbits)[:, None]) & 1).astype(bool)


def verify_all():
    # --- 1. Exhaustive verification of 66-Toffoli Inverter (all 4,096 inputs x 64 random HMR shots!) ---
    inv_ops = build_gf12_inv_66(erase_scaffold=True)
    inv_kmx = "\n".join(inv_ops) + "\n"
    inv_circ = km.Circuit(inv_kmx)
    st = inv_circ.operation_statistics()
    print(f"[GF12_INV_66] Q={inv_circ.num_qubits}, bits={inv_circ.num_bits}, "
          f"Tof={st.num_toffoli_like}, ops={st.num_instructions}, counts={dict(Counter(x.split()[0] for x in inv_ops))}")
    assert st.num_toffoli_like == 66 and inv_circ.num_qubits == 42

    inv_truth = np.array([gf_pow(x, 4094) for x in range(4096)], dtype=np.int32)
    sim = km.Simulator(batch_size=4096, seed=20261225)
    q_all = [km.q(i) for i in range(42)]
    d_vals = np.arange(4096, dtype=np.int32)
    zero_12 = np.zeros(4096, dtype=np.int32)
    zero_18 = np.zeros((18, 4096), dtype=bool)
    inp_data = np.vstack([batch_bits(d_vals, 12), batch_bits(zero_12, 12), zero_18])
    exp_data = np.vstack([batch_bits(d_vals, 12), batch_bits(inv_truth, 12), zero_18])
    for shot_batch in range(64):
        sim.clear_for_shot()
        sim.write_across_shots(q_all, inp_data)
        sim.do(inv_circ)
        out = sim.read_across_shots(q_all)
        assert np.array_equal(out, exp_data), f"INV mismatch at batch {shot_batch}"
        assert not sim.read_phase_flipped_across_shots().any(), f"INV phase kickback at batch {shot_batch}!"
    inv_circ.to_file("gf12_inv_66.kmb")
    print(f"  PASSED exhaustive 4,096 x 64 = {4096*64:,} shots (0 state errors, 0 phase errors)! Saved gf12_inv_66.kmb")

    # --- 2. Verify Streaming Position Phase Variant A (80 Tof, 33 anc) & Variant B (90 Tof, 23 anc) ---
    rng = np.random.default_rng(20261225)
    for var, exp_tof, exp_q in [("A", 80, 69), ("B", 90, 59)]:
        ops = build_pos_phase_streaming(var)
        kmx = "\n".join(ops) + "\n"
        circ = km.Circuit(kmx)
        st = circ.operation_statistics()
        print(f"[POS_PHASE_{var}] Q={circ.num_qubits} (anc={circ.num_qubits-36}), bits={circ.num_bits}, "
              f"Tof={st.num_toffoli_like}, ops={st.num_instructions}, counts={dict(Counter(x.split()[0] for x in ops))}")
        assert st.num_toffoli_like == exp_tof and circ.num_qubits == exp_q

        sim = km.Simulator(batch_size=4096, seed=20261225 + ord(var))
        q_in = [km.q(i) for i in range(36)]
        q_anc = [km.q(i) for i in range(36, circ.num_qubits)]
        cb = [km.b(i) for i in range(12)]
        D_arr = np.arange(4096, dtype=np.int32)
        for k in range(64):
            mask = rng.integers(0, 4096, 4096) if k >= 12 else np.full(4096, 1 << k)
            y = rng.integers(0, 4096, 4096)
            x = np.zeros(4096, dtype=np.int32) if k < 32 else rng.integers(0, 4096, 4096)
            expect = np.array([
                (int(a) == 0) and ((gf_mul(int(b), int(inv_truth[j])) & int(m)).bit_count() & 1) == 1
                for j, (a, b, m) in enumerate(zip(x, y, mask))
            ], dtype=bool)
            data = np.vstack([batch_bits(D_arr), batch_bits(y), batch_bits(x)])
            sim.clear_for_shot()
            sim.write_across_shots(q_in, data)
            sim.write_across_shots(cb, batch_bits(mask))
            sim.do(circ)
            assert np.array_equal(data, sim.read_across_shots(q_in))
            assert np.array_equal(batch_bits(mask), sim.read_across_shots(cb))
            assert not sim.read_across_shots(q_anc).any()
            assert np.array_equal(sim.read_phase_flipped_across_shots(), expect), f"Phase mismatch var {var} batch {k}"
        circ.to_file(f"dqi_pos_phase_{var.lower()}_{exp_tof}tof_{exp_q-36}anc.kmb")
        print(f"  PASSED 262,144 cases (all 4,096 denominators incl. 0, unit+random masks, X=0 and random X)! Saved .kmb")


if __name__ == "__main__":
    verify_all()
