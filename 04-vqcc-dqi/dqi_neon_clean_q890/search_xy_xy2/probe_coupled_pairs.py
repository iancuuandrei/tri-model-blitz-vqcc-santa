# SPDX-License-Identifier: Apache-2.0
"""Fast SAT + algebraic probe for:
  1. GF(8) coupled pair (d1*g, d2*g) + raw(d1, d2) at M=9, 10 (gives 7*M = 63 or 70 Tof/pair in GF(2^12)!)
  2. GF(16) coupled pair (d1*g, d2*g) + raw(d1, d2) at M=13, 14 (gives 25 + 3*M = 64 or 67 Tof/pair!)
  3. GF(2^8) (x*y, x^16*y) seed export for flip_forge_dqi (gives 5*R for GF(2^24) (x*y, conj(x)*y)!)
  4. Small-field canonical aligned_native (GF(4), GF(8)) export to test if 2*pair+mul is tight!
"""
import subprocess
import sys
import time
from pathlib import Path

def gf_mul(a, b, d, poly):
    r = 0
    hi = 1 << (d - 1)
    mask = (1 << d) - 1
    red = poly & mask
    for _ in range(d):
        if b & 1: r ^= a
        c = a & hi
        a = (a << 1) & mask
        if c: a ^= red
        b >>= 1
    return r

def test_coupled_pair_sat(d, poly, M, timeout_s=20.0):
    """Test via CaDiCaL whether there exist M AND gates:
         p_k = (a_k.d1 ^ b_k.d2 ^ c_k.g) * (a'_k.d1 ^ b'_k.d2 ^ c'_k.g)
       and output linear combinations W1[0..d-1], W2[0..d-1] of p_0..p_{M-1}
       such that ALL (d1*g) and (d2*g) bilinear terms match (d1*g, d2*g) in GF(2^d),
       AND all (g*g) terms are 0 (or linear in g -> absorbed into free linear terms),
       while (d1*d1), (d2*d2), (d1*d2) terms are COMPLETELY FREE (cancelled ONCE across M_words)!
    """
    from pysat.solvers import Cadical195
    # Notice: each AND gate p_k = L_k * R_k on inputs (d1:d, d2:d, g:d) (3d bits).
    # What is the coefficient of d1_i * g_j in p_k?
    #   (L_d1[i] & R_g[j]) ^ (L_g[j] & R_d1[i])
    # What is the coefficient of d2_i * g_j in p_k?
    #   (L_d2[i] & R_g[j]) ^ (L_g[j] & R_d2[i])
    # What is the coefficient of g_i * g_j (i < j) in p_k?
    #   (L_g[i] & R_g[j]) ^ (L_g[j] & R_g[i])  (MUST BE 0 in every output!)
    # Notice (d1_i * d1_j, d2_i * d2_j, d1_i * d2_j) are 100% UNCONSTRAINED!
    # Wait: even simpler! Every term p_k's g-part is a 2-plane (L_g, R_g) in GF(2)^d!
    # If L_g == R_g (or one is 0), then g_i*g_j (i<j) is AUTOMATICALLY 0!!
    # Wait: in our GF(4) M=5 solution:
    #   (g0 ^ ..., g1 ^ ...) HAS L_g = f1, R_g = f0 (DIFFERENT!), and g0*g1 cancels across the 5 terms!
    # So we MUST allow arbitrary L_g, R_g and enforce sum_k W[out][k] * (L_g[i]*R_g[j] ^ L_g[j]*R_g[i]) == 0!

    t0 = time.monotonic()
    nxt = 1
    def nv():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    cnf = []
    def add_and(x, y):
        z = nv()
        cnf.append([-z, x])
        cnf.append([-z, y])
        cnf.append([z, -x, -y])
        return z

    def add_xor(lits, rhs=0):
        # Tseitin XOR chain
        if not lits:
            if rhs: cnf.append([])
            return
        cur = lits[0]
        for lit in lits[1:]:
            z = nv()
            cnf.append([-cur, -lit, -z])
            cnf.append([-cur, lit, z])
            cnf.append([cur, -lit, z])
            cnf.append([cur, lit, -z])
            cur = z
        cnf.append([cur] if rhs else [-cur])

    La = [[nv() for _ in range(d)] for _ in range(M)]
    Lb = [[nv() for _ in range(d)] for _ in range(M)]
    Lg = [[nv() for _ in range(d)] for _ in range(M)]
    Ra = [[nv() for _ in range(d)] for _ in range(M)]
    Rb = [[nv() for _ in range(d)] for _ in range(M)]
    Rg = [[nv() for _ in range(d)] for _ in range(M)]
    W  = [[nv() for _ in range(M)] for _ in range(2 * d)]

    # Symmetry breaking: force W[:,0] non-zero, etc. (light)
    # Bilinear terms in p_k:
    # A_ij[k] = (La[k][i] & Rg[k][j]) ^ (Lg[k][j] & Ra[k][i])
    # B_ij[k] = (Lb[k][i] & Rg[k][j]) ^ (Lg[k][j] & Rb[k][i])
    # G_ij[k] = (Lg[k][i] & Rg[k][j]) ^ (Lg[k][j] & Rg[k][i]) for i < j
    for i in range(d):
        for j in range(d):
            prod = gf_mul(1 << i, 1 << j, d, poly)
            A_k = []
            B_k = []
            for k in range(M):
                t1 = add_and(La[k][i], Rg[k][j])
                t2 = add_and(Lg[k][j], Ra[k][i])
                zA = nv()
                cnf.append([-t1, -t2, -zA]); cnf.append([-t1, t2, zA])
                cnf.append([t1, -t2, zA]); cnf.append([t1, t2, -zA])
                A_k.append(zA)

                u1 = add_and(Lb[k][i], Rg[k][j])
                u2 = add_and(Lg[k][j], Rb[k][i])
                zB = nv()
                cnf.append([-u1, -u2, -zB]); cnf.append([-u1, u2, zB])
                cnf.append([u1, -u2, zB]); cnf.append([u1, u2, -zB])
                B_k.append(zB)
            for out in range(2 * d):
                # Output 0..d-1 is d1*g, output d..2d-1 is d2*g
                rhsA = ((prod >> out) & 1) if out < d else 0
                rhsB = ((prod >> (out - d)) & 1) if out >= d else 0
                litsA = [add_and(W[out][k], A_k[k]) for k in range(M)]
                litsB = [add_and(W[out][k], B_k[k]) for k in range(M)]
                add_xor(litsA, rhsA)
                add_xor(litsB, rhsB)

    for i in range(d):
        for j in range(i + 1, d):
            G_k = []
            for k in range(M):
                g1 = add_and(Lg[k][i], Rg[k][j])
                g2 = add_and(Lg[k][j], Rg[k][i])
                zG = nv()
                cnf.append([-g1, -g2, -zG]); cnf.append([-g1, g2, zG])
                cnf.append([g1, -g2, zG]); cnf.append([g1, g2, -zG])
                G_k.append(zG)
            for out in range(2 * d):
                litsG = [add_and(W[out][k], G_k[k]) for k in range(M)]
                add_xor(litsG, 0)

    s = Cadical195(bootstrap_with=cnf)
    s.conf_budget(200000)
    res = s.solve_limited()
    dt = time.monotonic() - t0
    status = "SAT" if res is True else ("UNSAT" if res is False else "BUDGET")
    print(f"[SAT coupled pair GF(2^{d}) M={M}] {status} in {dt:.2f}s (vars={nxt-1}, clauses={len(cnf)})", flush=True)
    if res is True:
        mdl = set(s.get_model())
        val = lambda v: 1 if v in mdl else 0
        terms = []
        for k in range(M):
            la = sum(val(La[k][i]) << i for i in range(d))
            lb = sum(val(Lb[k][i]) << i for i in range(d))
            lg = sum(val(Lg[k][i]) << i for i in range(d))
            ra = sum(val(Ra[k][i]) << i for i in range(d))
            rb = sum(val(Rb[k][i]) << i for i in range(d))
            rg = sum(val(Rg[k][i]) << i for i in range(d))
            w  = sum(val(W[o][k]) << o for o in range(2 * d))
            u = la | (lb << d) | (lg << (2 * d))
            v = ra | (rb << d) | (rg << (2 * d))
            terms.append((u, v, w))
        # Exhaustive check: for ALL (d1, d2, g), out(d1, d2, g) ^ out(d1, d2, 0) ^ lin(g) == (d1*g, d2*g)!
        lin_g = [0] * (1 << d)
        for g in range(1 << d):
            out0 = 0
            for u, v, w in terms:
                x = g << (2 * d)
                if ((u & x).bit_count() & 1) and ((v & x).bit_count() & 1):
                    out0 ^= w
            lin_g[g] = out0
        # Check lin_g is linear in g!
        for g in range(1 << d):
            chk = 0
            for i in range(d):
                if (g >> i) & 1: chk ^= lin_g[1 << i]
            assert lin_g[g] == chk, "g-part not linear!"
        # Check ALL (d1, d2, g)!
        for d1 in range(1 << d):
            for d2 in range(1 << d):
                raw = 0
                x0 = d1 | (d2 << d)
                for u, v, w in terms:
                    if ((u & x0).bit_count() & 1) and ((v & x0).bit_count() & 1):
                        raw ^= w
                for g in range(1 << d):
                    x = x0 | (g << (2 * d))
                    got = raw ^ lin_g[g]
                    for u, v, w in terms:
                        if ((u & x).bit_count() & 1) and ((v & x).bit_count() & 1):
                            got ^= w
                    exp = gf_mul(d1, g, d, poly) | (gf_mul(d2, g, d, poly) << d)
                    assert got == exp, f"Mismatch at ({d1},{d2},{g})"
        # Count rank of raw(d1, d2) quadratic forms!
        print(f"  -> EXHAUSTIVE {(1<<(3*d))}/{(1<<(3*d))} VERIFIED! terms={terms}", flush=True)
        Path(f"/tmp/neon_q890_run/seeds/coupled_gf{1<<d}_M{M}.txt").write_text(str(terms) + "\n")
    s.delete()
    return res

def export_small_flip_seeds():
    OUT = Path("/tmp/neon_q890_run/seeds")
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. GF(2^8) mod 0x11b (x*y, x^16*y) schoolbook seed (for flip_forge_dqi)
    d, poly = 8, 0x11b
    frob4 = [0] * d
    for i in range(d):
        cur = 1 << i
        for _ in range(4): cur = gf_mul(cur, cur, d, poly)
        frob4[i] = cur
    terms = []
    for i in range(d):
        for j in range(d):
            x, y = 1 << i, 1 << j
            w = gf_mul(x, y, d, poly) | (gf_mul(frob4[i], y, d, poly) << d)
            terms.append((1 << i, 1 << j, w))
    p = OUT / "gf256_xy_x16y.txt"
    with p.open("w") as f:
        f.write(f"# gf256 (x*y, x^16*y)\n8 8 16\n")
        for u, v, w in terms: f.write(f"{u} {v} {w}\n")

    # 2. Small canonical aligned_native over GF(2^2) (poly=0x7) and GF(2^3) (poly=0xb)
    # O0=X*U, O1=Y*V, O2=X^2*U + Y^2*V, O3=X^2*V + Y^2*U + lam*X^2*U
    for d2, p2, lam in ((2, 0x7, 2), (3, 0xb, 1)):
        al_terms = []
        for i in range(2 * d2):
            for j in range(2 * d2):
                X = (1 << i) if i < d2 else 0
                Y = (1 << (i - d2)) if i >= d2 else 0
                U = (1 << j) if j < d2 else 0
                V = (1 << (j - d2)) if j >= d2 else 0
                X2 = gf_mul(X, X, d2, p2); Y2 = gf_mul(Y, Y, d2, p2)
                o0 = gf_mul(X, U, d2, p2)
                o1 = gf_mul(Y, V, d2, p2)
                o2 = gf_mul(X2, U, d2, p2) ^ gf_mul(Y2, V, d2, p2)
                o3 = gf_mul(X2, V, d2, p2) ^ gf_mul(Y2, U, d2, p2) ^ gf_mul(lam, gf_mul(X2, U, d2, p2), d2, p2)
                w = o0 | (o1 << d2) | (o2 << (2 * d2)) | (o3 << (3 * d2))
                if w: al_terms.append((1 << i, 1 << j, w))
        p = OUT / f"aligned_canon_gf{1<<d2}.txt"
        with p.open("w") as f:
            f.write(f"# aligned_canon GF(2^{d2}) lam={lam}\n{2*d2} {2*d2} {4*d2}\n")
            for u, v, w in al_terms: f.write(f"{u} {v} {w}\n")

if __name__ == "__main__":
    export_small_flip_seeds()
    for name in ("gf256_xy_x16y", "aligned_canon_gf4", "aligned_canon_gf8"):
        subprocess.run(["/tmp/neon_q890_run/flip_forge_dqi",
                        f"/tmp/neon_q890_run/seeds/{name}.txt",
                        f"/tmp/neon_q890_run/seeds/{name}_best.txt",
                        "3", "10", "3", "7"], check=True)
    # Sanity check GF(4) M=5 first (must be instant SAT!)
    test_coupled_pair_sat(2, 0x7, 5)
    # Test GF(8) M=9 and M=8!
    test_coupled_pair_sat(3, 0xb, 10)
    test_coupled_pair_sat(3, 0xb, 9)
    test_coupled_pair_sat(3, 0xb, 8)
