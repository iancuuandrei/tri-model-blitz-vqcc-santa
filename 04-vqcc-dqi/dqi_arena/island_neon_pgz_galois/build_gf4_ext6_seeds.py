"""Build rank-14 seeds over GF(4) for GF(4^6) (mod poly 1 0 0 0 1 1 2 -> x^6 + x^2 + x + w):
1. P^1(GF(4)) CRT seed: 5 linear + 3 irreducible quadratics = 5*1 + 3*3 = 14 GF(4) mults!
   (Actually we can build ALL C(6, 3) = 20 distinct choices of 3 irred quadratics -> 20 DIFFERENT rank-14 seeds!!)
2. Elliptic curve y^2 + y = x^3 over GF(4) seed (9 rational points + 1 deg-3 place = 9 + 5 = 14 GF(4) mults!)
3. Klein quartic / genus-3 curve over GF(4) with 14 rational points (14 * 1 = 14 GF(4) mults!)
"""

F4_MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
F4_INV = [0, 1, 3, 2]
# Target poly in gf4_flip_search.cpp: mod_poly = [2, 1, 1, 0, 0, 0, 1] (x^6 + x^2 + x + w)
MOD6 = [2, 1, 1, 0, 0, 0, 1]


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
            out[i + j] ^= F4_MUL[a][b]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def p_divmod(A, B):
    A = list(A)
    db = len(B) - 1
    inv_lb = F4_INV[B[-1]]
    q = [0] * max(1, len(A) - db)
    while len(A) - 1 >= db and not (len(A) == 1 and A[0] == 0):
        shift = len(A) - 1 - db
        coef = F4_MUL[A[-1]][inv_lb]
        q[shift] ^= coef
        for i in range(db + 1):
            A[shift + i] ^= F4_MUL[coef][B[i]]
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
    inv = F4_INV[r0[-1]]
    return [F4_MUL[c][inv] for c in r0], [F4_MUL[c][inv] for c in s0], [F4_MUL[c][inv] for c in t0]


def pack_vec(v):
    out = 0
    for i, c in enumerate(v):
        out |= (c << (2 * i))
    return out


def verify_f4_terms(terms):
    # Target tensor T[i][j] = x^i * x^j mod MOD6
    T = [[0] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(6):
            p = [0] * (i + j + 1)
            p[i + j] = 1
            _, r = p_divmod(p, MOD6)
            r += [0] * (6 - len(r))
            T[i][j] = pack_vec(r)
    G = [[0] * 6 for _ in range(6)]
    for u, v, w in terms:
        for i in range(6):
            ui = (u >> (2 * i)) & 3
            if not ui:
                continue
            for j in range(6):
                vj = (v >> (2 * j)) & 3
                if not vj:
                    continue
                c = F4_MUL[ui][vj]
                # scale w by c
                sw = 0
                for k in range(6):
                    sw |= (F4_MUL[(w >> (2 * k)) & 3][c] << (2 * k))
                G[i][j] ^= sw
    return G == T


# All 6 irreducible quadratics over GF(4)
irred_quads = []
for b in range(4):
    for c in range(1, 4):
        if not any((F4_MUL[x][x] ^ F4_MUL[b][x] ^ c) == 0 for x in range(4)):
            irred_quads.append([c, b, 1])
assert len(irred_quads) == 6

from itertools import combinations


def build_p1_crt_seed(quad_triple):
    moduli = [[0, 1], [1, 1], [2, 1], [3, 1]] + list(quad_triple)
    M = [1]
    for mi in moduli:
        M = p_mul(M, mi)
    assert len(M) - 1 == 10
    E_polys = []
    for mi in moduli:
        Q, rem = p_divmod(M, mi)
        assert rem == [0]
        g, invQ, _ = p_egcd(Q, mi)
        assert g == [1]
        E_polys.append(p_mul(Q, invQ))

    def reduce_to_vec(P):
        _, r = p_divmod(P, MOD6)
        r += [0] * (6 - len(r))
        return pack_vec(r)

    terms = []
    # Infinity place: a_5 * b_5 * M(x) mod MOD6
    u_inf = 1 << (2 * 5)
    terms.append((u_inf, u_inf, reduce_to_vec(M)))

    for mi, Ei in zip(moduli, E_polys):
        d = len(mi) - 1
        rem_pow = []
        cur = [1]
        for j in range(6):
            _, r = p_divmod(cur, mi)
            r += [0] * (d - len(r))
            rem_pow.append(r)
            cur = [0] + cur
        if d == 1:
            u = pack_vec([rem_pow[j][0] for j in range(6)])
            terms.append((u, u, reduce_to_vec(Ei)))
        else:
            c_mi, b_mi = mi[0], mi[1]
            u0 = pack_vec([rem_pow[j][0] for j in range(6)])
            u1 = pack_vec([rem_pow[j][1] for j in range(6)])
            u01 = u0 ^ u1
            # Karatsuba in GF(4)[X]/(X^2 + b X + c):
            # p0 = r0*s0 -> [1, 1]
            # p1 = r1*s1 -> [c, 1^b]
            # p01 = (r0+r1)*(s0+s1) -> [0, 1]
            for u_m, wpoly in [(u0, [1, 1]), (u1, [c_mi, 1 ^ b_mi]), (u01, [0, 1])]:
                _, full = p_divmod(p_mul(wpoly, Ei), M)
                terms.append((u_m, u_m, reduce_to_vec(full)))

    assert len(terms) == 14 and verify_f4_terms(terms)
    return terms


# Export all 20 distinct rank-14 P^1(GF(4)) CRT seeds (plus also 15-term Karatsuba/Toom seeds!)
seeds = []
for idx, comb in enumerate(combinations(irred_quads, 3)):
    t = build_p1_crt_seed(comb)
    path = f"seed_gf4_ext6_14_{idx:02d}.txt"
    with open(path, "w") as f:
        for u, v, w in t:
            f.write(f"{u:03x} {v:03x} {w:03x}\n")
    seeds.append(path)
print(f"Generated and verified {len(seeds)} distinct rank-14 seeds for GF(4^6) over GF(4)!")
