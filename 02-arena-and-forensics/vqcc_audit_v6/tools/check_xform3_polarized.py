# SPDX-License-Identifier: Apache-2.0
"""Independent exact check of the `xform3_polarized` algebra used by the 310.896B DQI circuit.

The object under test is the data emitted by the champion's own generator module
(`polarized_gf16_kernels.gf16_polarized_lift_data()` and `CROSS_GF16_5`), loaded read-only with
bytecode writing disabled. Every check below uses this file's own field arithmetic, not the
module's helpers.

Exactness argument: for a fixed point label p, the lifted formula F_p(u0, u1, g) is a sum of
linear terms and products of two GF(2)-linear forms in the 36 input bits, hence a quadratic
polynomial over GF(2). The target (u0 + phi(p) u1) * g is bilinear, hence also quadratic.
Two quadratic polynomials over GF(2) agree everywhere iff they agree on the zero vector, all
36 unit vectors and all C(36, 2) = 630 weight-2 vectors (these 667 values determine the
constant, linear and quadratic coefficients). So checking 667 inputs per p is a proof.

usage: python -B check_xform3_polarized.py MODULE_DIR OUT_JSON
"""
import importlib, json, random, sys, time
from itertools import combinations

MOD12 = 0x1053  # x^12 + x^6 + x^4 + x + 1 (task statement)
MOD4 = 0x13     # x^4 + x + 1


def gfmul(a, b, deg, mod):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> deg & 1:
            a ^= mod
    return r


def m12(a, b):
    return gfmul(a, b, 12, MOD12)


def m16(a, b):
    return gfmul(a, b, 4, MOD4)


def par(x):
    return x.bit_count() & 1


def main(mod_dir, out_json):
    t0 = time.time()
    sys.dont_write_bytecode = True
    sys.path.insert(0, mod_dir)
    W = importlib.import_module('polarized_gf16_kernels')
    import kickmix as km
    rep = {'module_file': W.__file__}

    # 0. Which field does the generator use? Compare kickmix GF2Field(12) with x^12+x^6+x^4+x+1.
    F12 = km.GF2Field(12)
    rng = random.Random(768065)
    ok = all(F12.mul(a, b) == m12(a, b) for a, b in ((rng.randrange(4096), rng.randrange(4096)) for _ in range(20000)))
    rep['kickmix_GF2Field12_equals_0x1053'] = ok
    assert ok

    # 1. The 5-AND polarized GF(16) identity, exhaustively over all 256 (u, g).
    cross5 = W.CROSS_GF16_5
    Qu = [0] * 16
    Qg = [0] * 16
    for u in range(16):          # diagonal part with g = 0
        for a, b, c, d, w in cross5:
            if par(a & u) and par(c & u):
                Qu[u] ^= w
    for g in range(16):          # diagonal part with u = 0
        for a, b, c, d, w in cross5:
            if par(b & g) and par(d & g):
                Qg[g] ^= w
    bad = 0
    for u in range(16):
        for g in range(16):
            s = Qu[u] ^ Qg[g]
            for a, b, c, d, w in cross5:
                if par(a & u ^ b & g) and par(c & u ^ d & g):
                    s ^= w
            bad += s != m16(u, g)
    rep['gf16_5and_identity_failures_of_256'] = bad
    assert bad == 0

    # 2. Subfield embedding phi: GF(16) -> GF(2^12) is a ring homomorphism (exhaustive).
    g0, phi, pts, plabels = W.gf16_subfield_embedding()
    assert phi[0] == 0 and phi[1] == 1
    hom_bad = sum(m12(phi[a], phi[b]) != phi[m16(a, b)] or phi[a ^ b] != phi[a] ^ phi[b]
                  for a in range(16) for b in range(16))
    rep['embedding_homomorphism_failures_of_256'] = hom_bad
    assert hom_bad == 0
    rep['first16_points_are_subfield'] = sorted(pts[:16]) == sorted(phi)
    assert rep['first16_points_are_subfield']
    assert [pts[i] for i in range(16)] == [phi[plabels[i]] for i in range(16)]

    # 3. Exact proof of the lifted GF(2^12) formula for every p in GF(16), via 667 inputs each.
    ld = W.gf16_polarized_lift_data()
    cross, gcan, glin = ld['cross_terms'], ld['g_cancel'], ld['g_lin_cols']
    ucan, ulin = ld['u_cancel'], ld['u_lin_cols_by_p']

    def lifted(p, u0, u1, gv):
        u01 = u0 | (u1 << 12)
        uv = u0 ^ m12(phi[p], u1)
        ug = uv | (gv << 12)
        r = 0
        for bit in range(12):
            if gv >> bit & 1:
                r ^= glin[bit]
        for U, V, O in gcan:
            if par(U & gv) and par(V & gv):
                r ^= O
        for U, V, O in cross:
            if par(U & ug) and par(V & ug):
                r ^= O
        for bit in range(24):
            if u01 >> bit & 1:
                r ^= ulin[p][bit]
        for U, V, outs in ucan:
            if par(U & u01) and par(V & u01):
                r ^= outs[p]
        return r

    def target(p, u0, u1, gv):
        return m12(u0 ^ m12(phi[p], u1), gv)

    vecs = [0] + [1 << i for i in range(36)] + [(1 << i) | (1 << j) for i, j in combinations(range(36), 2)]
    assert len(vecs) == 667
    exact_fail = {}
    for p in range(16):
        f = 0
        for v in vecs:
            u0, u1, gv = v & 4095, v >> 12 & 4095, v >> 24
            f += lifted(p, u0, u1, gv) != target(p, u0, u1, gv)
        exact_fail[p] = f
    rep['lifted_formula_exact_failures_by_p'] = exact_fail
    assert not any(exact_fail.values())

    # 4. Extra random agreement (redundant with 3, catches a wrong exactness argument).
    rbad = 0
    for _ in range(30000):
        p = rng.randrange(16)
        u0, u1, gv = rng.randrange(4096), rng.randrange(4096), rng.randrange(4096)
        rbad += lifted(p, u0, u1, gv) != target(p, u0, u1, gv)
    rep['random_failures_of_30000'] = rbad
    assert rbad == 0

    # 5. AND-count accounting of xform3_polarized: 3 units share u-cancel over all m points;
    #    each point shares g-cancel over the 3 targets; cross terms are per (unit, point).
    nu, ng, nc = len(ucan), len(gcan), len(cross)
    rep['and_counts'] = {'u_cancel_per_unit': nu, 'g_cancel_per_point': ng, 'cross_per_unit_point': nc}
    rep['cost_formula'] = f'{3 * nu} + m*({ng} + 3*{nc}) = {3 * nu} + {ng + 3 * nc}*m'
    rep['baseline_formula'] = '3 * 42 * m = 126*m (three independent 42-AND GF(2^12) products per point)'
    saved = {m: 126 * m - (3 * nu + (ng + 3 * nc) * m) for m in (9, 11, 13, 15, 16)}
    rep['saving_by_m'] = saved
    census = {'xform3_m15': 2, 'xform3_m13': 2, 'xform3_m11': 2, 'xform3_m9': 2}  # from emission.log
    rep['census_from_emission_log'] = census
    rep['census_saving'] = sum(c * saved[int(k.split('m')[-1])] for k, c in census.items())
    rep['census_saving_matches_reported_1056'] = rep['census_saving'] == 1056
    rep['seconds'] = round(time.time() - t0, 1)
    json.dump(rep, open(out_json, 'w'), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
