#!/usr/bin/env python3
"""
1. Compute exact orbits of gate 0 = {L0, R0} under Aut(GF(8) mul) (order 294).
2. Run exact CaDiCaL195 SAT solver on EVERY orbit for GF(8) mul at M=5 (unrestricted depth!)
   using proper solve_limited with conflict budget (never hangs!).
3. Also test whether depth-2 cancellation of deg>=3 terms can EVER beat depth-1 on random/structured quadratic systems!
"""
import time
from pysat.solvers import Cadical195

POLY8 = 0b1011  # x^3 + x + 1

def gf8_mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1:
            r ^= POLY8 << (i - 3)
    return r

def parity(x):
    return bin(x).count("1") & 1

# Build all 294 automorphisms of GF(8) multiplication:
# (x, y) -> (a*F^k(x), b*F^k(y)) or swapped (a*F^k(y), b*F^k(x))
# Induced dual action on 6-bit linear functional (lx, ly) where val = <lx, x> ^ <ly, y>
def build_automorphisms():
    # Precompute matrices on 3-bit vectors
    frob = [[0, 1, 2], None, None]
    # F(x) = x^2
    f1 = [gf8_mul(1 << j, 1 << j) for j in range(3)]
    f2 = [gf8_mul(f1[j], f1[j]) for j in range(3)]
    frobs = [[1, 2, 4], f1, f2]
    auts = []
    for k in range(3):
        fk = frobs[k]
        for a in range(1, 8):
            # M_a * fk maps basis j -> a * fk[j]
            cols_a = [gf8_mul(a, fk[j]) for j in range(3)]
            for b in range(1, 8):
                cols_b = [gf8_mul(b, fk[j]) for j in range(3)]
                for sw in (0, 1):
                    # Action on 6-bit functional mask m (bits 0..2 = x, 3..5 = y):
                    # New functional m' satisfies <m', (x, y)> = <m, phi(x, y)>
                    # Basis e_j (j=0..2) -> phi(e_j, 0) = (cols_a[j], 0) if sw==0 else (0, cols_b[j]) ... wait:
                    # phi(x, y) = (A x, B y) if sw==0 else (A y, B x)
                    # Wait: (A y)*(B x) = A B F^k(x y), which is an invertible linear map of x*y!
                    # Compute 6-bit image of each basis vector e_0..e_5 under phi:
                    imgs = []
                    for j in range(3):
                        if sw == 0:
                            imgs.append(cols_a[j])          # x_j -> (A e_j, 0)
                        else:
                            imgs.append(cols_b[j] << 3)     # x_j -> (0, B e_j)
                    for j in range(3):
                        if sw == 0:
                            imgs.append(cols_b[j] << 3)     # y_j -> (0, B e_j)
                        else:
                            imgs.append(cols_a[j])          # y_j -> (A e_j, 0)
                    # Dual map on functional m: bit j of m' is parity(m & imgs[j])
                    auts.append(imgs)
    return auts

def apply_dual(imgs, m):
    out = 0
    for j in range(6):
        if parity(m & imgs[j]):
            out |= 1 << j
    return out

def get_gate0_orbits():
    auts = build_automorphisms()
    print(f"Automorphism group size: {len(auts)}")
    seen = set()
    orbits = []
    for l0 in range(1, 64):
        for r0 in range(l0 + 1, 64):
            pair = (l0, r0)
            if pair in seen:
                continue
            orb = set()
            for imgs in auts:
                nl = apply_dual(imgs, l0)
                nr = apply_dual(imgs, r0)
                if nl > nr:
                    nl, nr = nr, nl
                orb.add((nl, nr))
            seen |= orb
            orbits.append((min(orb), len(orb)))
    print(f"Total unordered pairs {{L0, R0}}: {len(seen)}, distinct orbits: {len(orbits)}")
    for idx, (rep, sz) in enumerate(orbits):
        l0, r0 = rep
        print(f"  Orbit {idx:2d}: L0=({l0&7},{l0>>3}) R0=({r0&7},{r0>>3}) size={sz}")
    return orbits

def solve_gf8_m5_orbit(l0, r0, max_depth=None, conf_limit=2000000):
    M = 5
    n_in = 6
    O = 3
    truth = [[] for _ in range(3)]
    for t in range(64):
        p = gf8_mul(t & 7, t >> 3)
        for k in range(3):
            truth[k].append((p >> k) & 1)

    v_cnt = 0
    def new_var():
        nonlocal v_cnt
        v_cnt += 1
        return v_cnt

    clauses = []
    def add_xor2(a, b, out):
        clauses.append([-a, -b, -out])
        clauses.append([a, b, -out])
        clauses.append([a, -b, out])
        clauses.append([-a, b, out])

    def add_and2(a, b, out):
        clauses.append([-out, a])
        clauses.append([-out, b])
        clauses.append([-a, -b, out])

    def add_xor_chain(vl):
        cur = vl[0]
        for nxt in vl[1:]:
            o = new_var()
            add_xor2(cur, nxt, o)
            cur = o
        return cur

    def add_lex_lt(xs, ys):
        eq = None
        for k in range(len(xs)):
            x, y = xs[k], ys[k]
            if eq is None:
                clauses.append([-x, y])
                if k < len(xs) - 1:
                    en = new_var()
                    clauses.append([-en, -x, y]); clauses.append([-en, x, -y])
                    clauses.append([en, x, y]); clauses.append([en, -x, -y])
                    eq = en
                else:
                    clauses.append([-x]); clauses.append([y])
            else:
                clauses.append([-eq, -x, y])
                if k < len(xs) - 1:
                    en = new_var()
                    clauses.append([-en, eq]); clauses.append([-en, -x, y]); clauses.append([-en, x, -y])
                    clauses.append([en, -eq, x, y]); clauses.append([en, -eq, -x, -y])
                    eq = en
                else:
                    clauses.append([-eq, -x]); clauses.append([-eq, y])

    # Gate 0 is FIXED to (l0, r0)! So its value g0(t) is a KNOWN CONSTANT!
    a_vars = [None]
    b_vars = [None]
    prev_counts = [0]
    for i in range(1, M):
        pc = 0 if max_depth == 1 else i
        prev_counts.append(pc)
        av = [new_var() for _ in range(n_in + pc)]
        bv = [new_var() for _ in range(n_in + pc)]
        a_vars.append(av)
        b_vars.append(bv)
        clauses.append(list(av))
        add_lex_lt(av, bv)

    u_vars = [[new_var() for _ in range(n_in + M)] for _ in range(O)]

    # Symmetry breaking between independent depth-1 gates (if max_depth==1)
    if max_depth == 1:
        for i in range(1, M - 1):
            add_lex_lt(a_vars[i], a_vars[i + 1])

    # Also enforce at least one gate uses an earlier gate when testing strictly depth>=2? No, test all!
    for t in range(1, 64):
        in_bits = [(t >> j) & 1 for j in range(6)]
        g0_val = parity(l0 & t) & parity(r0 & t)
        g_t = [g0_val]  # int 0/1 for gate 0, SAT var for gates 1..4
        for i in range(1, M):
            pc = prev_counts[i]
            l_terms = [a_vars[i][j] for j in range(6) if in_bits[j]]
            r_terms = [b_vars[i][j] for j in range(6) if in_bits[j]]
            if pc >= 1 and g0_val == 1:
                l_terms.append(a_vars[i][6])
                r_terms.append(b_vars[i][6])
            for k in range(1, pc):
                la = new_var(); add_and2(a_vars[i][6 + k], g_t[k], la); l_terms.append(la)
                rb = new_var(); add_and2(b_vars[i][6 + k], g_t[k], rb); r_terms.append(rb)
            lv = add_xor_chain(l_terms)
            rv = add_xor_chain(r_terms)
            gv = new_var(); add_and2(lv, rv, gv)
            g_t.append(gv)
        for o in range(O):
            target = truth[o][t]
            o_terms = [u_vars[o][j] for j in range(6) if in_bits[j]]
            if g0_val == 1:
                o_terms.append(u_vars[o][6])
            for k in range(1, M):
                ug = new_var(); add_and2(u_vars[o][6 + k], g_t[k], ug); o_terms.append(ug)
            cur = o_terms[0]
            for nxt in o_terms[1:-1]:
                nv = new_var(); add_xor2(cur, nxt, nv); cur = nv
            last = o_terms[-1]
            if target == 1:
                clauses.append([cur, last]); clauses.append([-cur, -last])
            else:
                clauses.append([cur, -last]); clauses.append([-cur, last])

    t0 = time.time()
    solver = Cadical195(bootstrap_with=clauses)
    solver.conf_budget(conf_limit)
    res = solver.solve_limited()
    dt = time.time() - t0
    status = "SAT" if res is True else ("UNSAT" if res is False else "BUDGET")
    stats = solver.accum_stats()
    solver.delete()
    return status, dt, stats.get('conflicts', 0)

if __name__ == "__main__":
    orbits = get_gate0_orbits()
    print("\n--- Testing ALL orbits at depth=1 (sanity: should all be UNSAT fast!) ---")
    t_all = time.time()
    for idx, ((l0, r0), sz) in enumerate(orbits):
        st, dt, conf = solve_gf8_m5_orbit(l0, r0, max_depth=1, conf_limit=200000)
        print(f"  depth=1 Orbit {idx:2d} ({l0},{r0}): {st} in {dt:.2f}s (conf={conf})", flush=True)
    print(f"All depth=1 orbits done in {time.time()-t_all:.2f}s\n", flush=True)

    print("--- Testing ALL orbits at UNRESTRICTED DEPTH (budget=150k conf per orbit) ---")
    for idx, ((l0, r0), sz) in enumerate(orbits):
        st, dt, conf = solve_gf8_m5_orbit(l0, r0, max_depth=None, conf_limit=150000)
        print(f"  UNRESTR Orbit {idx:2d} ({l0},{r0}): {st} in {dt:.2f}s (conf={conf})", flush=True)
