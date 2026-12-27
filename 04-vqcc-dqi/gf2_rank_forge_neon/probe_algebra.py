#!/usr/bin/env python3
"""Quick algebraic probe of GF(2^6) inversion, normal bases, subfunctions, and GF(2^5) mul."""
import numpy as np


def gf_mul(a, b, mod, deg):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & (1 << deg):
            a ^= mod
    return r


def gf_pow(a, e, mod, deg):
    r = 1
    while e:
        if e & 1:
            r = gf_mul(r, a, mod, deg)
        a = gf_mul(a, a, mod, deg)
        e >>= 1
    return r


def gf2_rank(rows):
    piv = {}
    for v in rows:
        while v:
            b = v.bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    return len(piv)


def anf_6(tt):
    """6-var Mobius transform on 64-bit truth table int -> 64-bit ANF int."""
    f = [(tt >> x) & 1 for x in range(64)]
    for i in range(6):
        step = 1 << i
        for m in range(64):
            if m & step:
                f[m] ^= f[m ^ step]
    return sum(f[m] << m for m in range(64))


def quad_alt_rank(anf, n=6):
    """Alternating bilinear form rank of degree-2 part of ANF."""
    rows = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if (anf >> ((1 << i) | (1 << j))) & 1:
                rows[i] ^= 1 << j
                rows[j] ^= 1 << i
    return gf2_rank(rows)


def main():
    mod6 = 0x43  # x^6 + x + 1
    # Check primitive
    assert len({gf_pow(2, k, mod6, 6) for k in range(63)}) == 63

    # Find ALL normal bases of GF(2^6) over GF(2)
    nb_list = []
    for g in range(1, 64):
        cols = [gf_pow(g, 1 << i, mod6, 6) for i in range(6)]
        if gf2_rank(cols) == 6:
            # Check multiplication table complexity of normal basis (C_N)
            # Represent g * g^{2^i} in basis cols
            # Build change of basis matrix
            M = np.array([[(c >> r) & 1 for c in cols] for r in range(6)], dtype=np.uint8)
            # Invert M over GF(2)
            A = np.hstack([M, np.eye(6, dtype=np.uint8)])
            for c in range(6):
                p = next(r for r in range(c, 6) if A[r, c])
                A[[c, p]] = A[[p, c]]
                for r in range(6):
                    if r != c and A[r, c]:
                        A[r] ^= A[c]
            Minv = A[:, 6:]
            # Complexity C_N = total 1s in multiplication matrix of g * g^{2^i}
            cn = 0
            for i in range(6):
                prod = gf_mul(cols[0], cols[i], mod6, 6)
                vec = np.array([(prod >> r) & 1 for r in range(6)], dtype=np.uint8)
                coords = (Minv @ vec) & 1
                cn += int(coords.sum())
            nb_list.append((cn, g, cols, M, Minv))
    nb_list.sort(key=lambda x: x[0])
    print(f"Found {len(nb_list)} normal basis generators; optimal C_N = {nb_list[0][0]} (g={nb_list[0][1]})")
    cn, g, cols, M, Minv = nb_list[0]

    # Map x in normal basis -> standard basis -> x^e -> normal basis
    to_std = [0] * 64
    to_nb = [0] * 64
    for x in range(64):
        v = 0
        for i in range(6):
            if (x >> i) & 1:
                v ^= cols[i]
        to_std[x] = v
        to_nb[v] = x

    for name, exp in [("x^3", 3), ("x^5", 5), ("x^9 (norm->GF8)", 9), ("x^20 (adj)", 20),
                      ("x^21 (norm->GF4)", 21), ("x^31", 31), ("x^62 (inv6)", 62)]:
        tts = [0] * 6
        for x in range(64):
            sx = to_std[x]
            sy = gf_pow(sx, exp, mod6, 6) if sx else 0
            y = to_nb[sy]
            for b in range(6):
                if (y >> b) & 1:
                    tts[b] |= 1 << x
        anfs = [anf_6(tt) for tt in tts]
        degs = [max((m.bit_count() for m in range(64) if (a >> m) & 1), default=0) for a in anfs]
        # Count distinct degree-2 monomials and rank of output bits
        out_rank = gf2_rank(tts)
        # Check degree-2 component dimension
        deg2_masks = [sum(((a >> m) & 1) << idx for idx, m in enumerate(
            [m for m in range(64) if m.bit_count() == 2])) for a in anfs]
        print(f"  {name:18s}: out_rank={out_rank}, degs={degs}, deg2_span_dim={gf2_rank(deg2_masks)}, q_rank0={quad_alt_rank(anfs[0])}")

    # Check degree-2 multiplication matrix of x^3 in optimal normal basis!
    # In normal basis with C_N=11 (optimal Type-I normal basis for GF(2^6), since 2*6+1=13 is prime!):
    print("\nOptimal Type-I Normal Basis (C_N=11) multiplication matrix (g * g^{2^i}):")
    for i in range(6):
        prod = gf_mul(cols[0], cols[i], mod6, 6)
        coords = to_nb[prod]
        print(f"  b_0 * b_{i} = {[j for j in range(6) if (coords >> j) & 1]}")

    # Check x^5 = x * x^4 in normal basis (6 quadratic bits) -> what is its minimal quadratic MC?
    # Print the 6 quadratic forms of x^3 and x^5 and x^9!
    for name, exp in [("x^3", 3), ("x^5", 5), ("x^9", 9)]:
        print(f"\nANF of bit 0 of {name} in optimal normal basis:")
        tt0 = 0
        for x in range(64):
            sx = to_std[x]
            y = to_nb[gf_pow(sx, exp, mod6, 6) if sx else 0]
            if y & 1:
                tt0 |= 1 << x
        a0 = anf_6(tt0)
        terms = ["".join(f"x{i}" for i in range(6) if (m >> i) & 1) or "1"
                 for m in range(64) if (a0 >> m) & 1]
        print("  y0 =", " ^ ".join(terms))

    # Also check GF(2^6) -> GF(2^6) x^31 / x^62 symmetry!
    # Wait: in optimal normal basis, x^2 is rotl(x, 1)! Verify!
    for x in range(64):
        sx = to_std[x]
        sq = to_nb[gf_mul(sx, sx, mod6, 6)]
        rot = ((x << 1) | (x >> 5)) & 63
        assert sq == rot, f"Failed rot at {x}: {sq} vs {rot}"
    print("\nVERIFIED: In optimal normal basis (g=%d), squaring x->x^2 is EXACTLY cyclic bit shift rotl6(x,1)!" % g)

    # Verify Trace(x^-1) truth table in optimal normal basis!
    tr_inv = 0
    for x in range(64):
        sx = to_std[x]
        sy = gf_pow(sx, 62, mod6, 6) if sx else 0
        # In normal basis, Trace(y) is simply XOR of all 6 bits of y!
        if to_nb[sy].bit_count() & 1:
            tr_inv |= 1 << x
    print(f"Tr(x^-1) in normal basis: hex={tr_inv:#018x}, popcount={tr_inv.bit_count()}, deg={max(m.bit_count() for m in range(64) if (anf_6(tr_inv)>>m)&1)}")
    # Verify Trace(y) == popcount(to_nb[y]) & 1
    for x in range(64):
        t = 0
        cur = to_std[x]
        for _ in range(6):
            t ^= cur
            cur = gf_mul(cur, cur, mod6, 6)
        assert t == (x.bit_count() & 1)
    print("VERIFIED: Tr(x) = popcount(x) & 1 in optimal normal basis!")


if __name__ == "__main__":
    main()
