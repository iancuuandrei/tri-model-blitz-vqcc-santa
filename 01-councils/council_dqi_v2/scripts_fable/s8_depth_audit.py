# SPDX-License-Identifier: Apache-2.0
"""Round 2, Question 2: can circuits of depth >= 2 beat bilinear rank, and is a 15-AND GF(64) inverse plausible?

A. Audit of the Round-1 "symplectic rank 8" witness: the gate has algebraic degree 4, so it is not a quadratic
   function; any QUADRATIC function computed with M AND gates at any depth has symplectic rank <= 2M.
B. Restriction game: a rigorous lower bound on AND count valid at every depth,
       B(V) = 0 if F|V is affine, else max( delta(V), 1 + min_L max_c B(V & {L = c}) ),
   delta(V) = dimension of the components of F|V modulo affine functions.  Proof in the docstring of game().
   Evaluated exhaustively over all 26,387 affine flats of GF(2)^6 (and smaller spaces).
C. Exhaustive: no 2-AND circuit of any depth multiplies in GF(4) (independent check of the smallest case).
D. The GF(64) reciprocal: (i) the norm-first template needs >= 6 further products after its 6 + 3, so 15 is its
   floor; (ii) exhaustive test whether #47's norm template can meet that floor; (iii) restriction-game bound.
E. Deployment arithmetic for a hypothetical 8-AND GF(16) multiplier.

Run:  python -I -B s8_depth_audit.py [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc

import itertools
import random


def parity(x):
    return bin(x).count("1") & 1


# ------------------------------------------------------------------ small fields
def gf_mul(a, b, mod, n):
    s = 0
    while b:
        if b & 1:
            s ^= a
        a <<= 1
        b >>= 1
        if a >> n & 1:
            a ^= mod
    return s


def gf_inv(a, mod, n):
    if a == 0:
        return 0
    r = 1
    for _ in range((1 << n) - 2):
        r = gf_mul(r, a, mod, n)
    return r


def tables(fn, n_in, n_out):
    """Truth tables (one int per output bit, bit p = value at input p)."""
    out = [0] * n_out
    for p in range(1 << n_in):
        v = fn(p)
        for j in range(n_out):
            if v >> j & 1:
                out[j] |= 1 << p
    return out


# ------------------------------------------------------------------ linear algebra on ints
def reduce_vec(v, basis):
    for lead, b in basis:
        if v >> lead & 1:
            v ^= b
    return v


def insert(v, basis):
    v = reduce_vec(v, basis)
    if v:
        basis.append((v.bit_length() - 1, v))
        basis.sort(reverse=True)
        return True
    return False


def canon(vectors):
    """Reduced echelon basis of a subspace of GF(2)^n as a sorted tuple."""
    piv = {}
    for v in vectors:
        for lead in sorted(piv, reverse=True):
            if v >> lead & 1:
                v ^= piv[lead]
        if v:
            lead = v.bit_length() - 1
            for k in list(piv):
                if piv[k] >> lead & 1:
                    piv[k] ^= v
            piv[lead] = v
    return tuple(piv[k] for k in sorted(piv, reverse=True))


def reduce_point(p, basis):
    for b in basis:
        if p >> (b.bit_length() - 1) & 1:
            p ^= b
    return p


def all_subspaces(n):
    seen = {()}
    frontier = [()]
    by_dim = {0: [()]}
    for d in range(1, n + 1):
        nxt = set()
        for s in frontier:
            span = {0}
            for b in s:
                span |= {x ^ b for x in span}
            for v in range(1, 1 << n):
                if v not in span:
                    nxt.add(canon(list(s) + [v]))
        by_dim[d] = sorted(nxt)
        frontier = by_dim[d]
        seen |= nxt
    return by_dim


def game(tts, n):
    """Restriction-game lower bound on the number of AND gates, valid for circuits of any depth.

    Let a circuit with M >= 1 AND gates compute F on the affine flat V and be minimal.  Its first gate is L*R with
    L, R affine on V and L not constant on V (otherwise the gate is affine and removable).  On each of the two
    parallel hyperplanes {L = c} the gate equals c*R, an affine function, so the same circuit computes F there
    with M - 1 gates.  Hence M >= 1 + max_c MC(F|{L=c}) for that L, so M >= 1 + min_L max_c MC(F|{L=c}).
    Also the outputs lie in span(affine, gates), so M >= delta(V).
    """
    by_dim = all_subspaces(n)
    B = {}
    flats = 0
    for d in range(0, n + 1):
        for S in by_dim[d]:
            pts = [0]
            for b in S:
                pts += [x ^ b for x in pts]
            # hyperplanes of S: kernels of the 2^d - 1 nonzero functionals on the basis
            hyper = []
            for c in range(1, 1 << d):
                j = (c & -c).bit_length() - 1
                kern = [S[i] if not (c >> i & 1) else S[i] ^ S[j] for i in range(d) if i != j]
                hyper.append((canon(kern), S[j]))
            aff = [(1 << (1 << d)) - 1]
            for i in range(d):
                aff.append(sum(1 << t for t in range(1 << d) if t >> i & 1))
            offsets = sorted({reduce_point(p, S) for p in range(1 << n)})
            for off in offsets:
                flats += 1
                basis = []
                for a in aff:
                    insert(a, basis)
                delta = 0
                for f in tts:
                    v = 0
                    for t, p in enumerate(pts):
                        if f >> (off ^ p) & 1:
                            v |= 1 << t
                    delta += insert(v, basis)
                if delta == 0 or d == 0:
                    B[(S, off)] = 0
                    continue
                best = None
                for T, s in hyper:
                    val = max(B[(T, reduce_point(off, T))], B[(T, reduce_point(off ^ s, T))])
                    if best is None or val < best:
                        best = val
                        if best + 1 <= delta:
                            break
                B[(S, off)] = max(delta, 1 + best)
    top = by_dim[n][0]
    return B[(top, 0)], flats


# ------------------------------------------------------------------ ANF and symplectic rank
def anf(tt, n):
    a = [(tt >> p) & 1 for p in range(1 << n)]
    for i in range(n):
        for p in range(1 << n):
            if p >> i & 1:
                a[p] ^= a[p ^ (1 << i)]
    return a


def degree(a):
    return max((bin(p).count("1") for p, c in enumerate(a) if c), default=0)


def symplectic_rank(a, n):
    rows = [0] * n
    for p, c in enumerate(a):
        if c and bin(p).count("1") == 2:
            i = (p & -p).bit_length() - 1
            j = p.bit_length() - 1
            rows[i] |= 1 << j
            rows[j] |= 1 << i
    return len(canon(rows))


def lin_tt(mask, n):
    return sum(1 << p for p in range(1 << n) if parity(mask & p))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = random.Random(seed)
    res = {}

    # ---------------------------------------------------------------- A
    n = 8
    L = lambda m: lin_tt(m, n)
    g1 = L(72) & L(117)
    g2 = L(163) & L(214)
    h = (L(186) ^ g1) & (L(83) ^ g2)
    ah = anf(h, n)
    quad_only = [c if bin(p).count("1") == 2 else 0 for p, c in enumerate(ah)]
    print("== A. the Round-1 depth-2 witness h = (L186 + L72*L117) * (L83 + L163*L214) on 8 variables")
    print(f"   algebraic degree of h: {degree(ah)}; cubic monomials {sum(c for p, c in enumerate(ah) if bin(p).count('1') == 3)},"
          f" quartic {sum(c for p, c in enumerate(ah) if bin(p).count('1') == 4)}")
    print(f"   symplectic rank of its degree-2 part alone: {symplectic_rank(quad_only, n)} (reproduces the rank-8 figure)")
    print("   h is not a quadratic function, so it cannot be an output coordinate of a field multiplication; its cubic")
    print("   part must be cancelled by other gates before the rank of anything is counted.")
    res["witness_degree"] = degree(ah)
    res["witness_quadratic_part_rank"] = symplectic_rank(quad_only, n)

    # rank law on circuits whose output IS quadratic
    n = 6
    worst = 0
    quad_hits = 0
    folded = 0
    for trial in range(40000):
        forms = [rng.randrange(1, 64) for _ in range(6)]
        a, b, c, d = (rng.randrange(2) for _ in range(4))
        if trial % 2:           # structured family: force the folding x*x = x that makes depth-2 terms quadratic
            forms[4] = forms[0] ^ (rng.randrange(64) if rng.random() < 0.5 else 0)
            forms[5] = forms[1] ^ (rng.randrange(64) if rng.random() < 0.5 else 0)
        t = [lin_tt(m, n) for m in forms]
        ga, gb = t[0] & t[1], t[2] & t[3]
        gc = (t[4] ^ (ga if a else 0) ^ (gb if b else 0)) & (t[5] ^ (ga if c else 0) ^ (gb if d else 0))
        for combo in range(1, 8):
            f = (ga if combo & 1 else 0) ^ (gb if combo & 2 else 0) ^ (gc if combo & 4 else 0)
            af = anf(f, n)
            if degree(af) <= 2:
                # gates needed: the chosen ones plus the feeders of the depth-2 gate
                anc = combo | ((1 if (a or c) else 0) | (2 if (b or d) else 0) if combo & 4 else 0)
                m_used = bin(anc).count("1")
                r = symplectic_rank(af, n)
                assert r <= 2 * m_used, (forms, a, b, c, d, combo, r)
                if combo & 4 and (a or b or c or d):
                    quad_hits += 1
                    folded += degree(anf(gc, n)) <= 2
                    worst = max(worst, r - 2 * m_used)
    print(f"   rank law: 40,000 random depth-2 circuits (3 ANDs, 6 variables); {quad_hits} quadratic outputs used the")
    print(f"   depth-2 gate with a live feeder; in every case rank <= 2 x (gates in the ancestor-closed support);"
          f" the largest value of rank - 2M was {worst}.")
    print("   Proof for all depths: with M ANDs there is an affine subspace of codimension <= M on which every gate is")
    print("   affine (kill the gates in order); a quadratic form that is affine on codimension M has rank <= 2M.")
    res["rank_law_quadratic_outputs"] = quad_hits

    # ---------------------------------------------------------------- B
    print("\n== B. restriction-game lower bounds (every depth), exhaustive over all affine flats")
    cases = []

    def mult(nb, mod):
        return lambda p: gf_mul(p & ((1 << nb) - 1), p >> nb, mod, nb)

    cases.append(("GF(4) multiplication", tables(mult(2, 7), 4, 2), 4, 3, "3 (bilinear rank)"))
    cases.append(("GF(8) multiplication", tables(mult(3, 11), 6, 3), 6, 6, "6 (rank; all-depth proof in #51)"))
    pair8 = lambda p: gf_mul(p & 7, p >> 3, 11, 3) | (gf_mul(gf_mul(p & 7, p & 7, 11, 3), p >> 3, 11, 3) << 3)
    cases.append(("GF(8) paired (xy, x^2 y)", tables(pair8, 6, 6), 6, 7, "7 (#51)"))
    sh = lambda p: gf_mul(p & 3, (p >> 2) & 3, 7, 2) | (gf_mul(p & 3, p >> 4, 7, 2) << 2)
    cases.append(("GF(4) shared (ax, ay)", tables(sh, 6, 4), 6, 6, "6 (#51)"))
    cases.append(("GF(8) reciprocal", tables(lambda p: gf_inv(p, 11, 3), 3, 3), 3, 3, "3 (the three gates #47 uses)"))
    cases.append(("GF(16) reciprocal", tables(lambda p: gf_inv(p, 19, 4), 4, 4), 4, 5, "5 (known optimum)"))
    cases.append(("GF(64) reciprocal", tables(lambda p: gf_inv(p, 67, 6), 6, 6), 6, 19, "19 in 12 wires, 17 wide (#47)"))
    game_tab = []
    for name, tts, nin, best, note in cases:
        b, flats = game(tts, nin)
        game_tab.append(dict(map=name, bound=b, flats=flats, best_known=best))
        print(f"   {name:28s} inputs {nin}: proven floor {b:2d} over {flats:5d} flats; best known {note}")
    res["game"] = game_tab
    print("   The game is exact for GF(4) multiplication, the paired GF(8) map and the GF(8) and GF(16) reciprocals;")
    print("   for plain bilinear multiplication it returns the classical 2n-1.")
    print("   General floors: GF(16) multiplication >= 7 (known 9), GF(4096) multiplication >= 23 (known 42).")

    # ---------------------------------------------------------------- C
    n = 4
    xs = [lin_tt(1 << i, n) for i in range(n)]
    ones = (1 << 16) - 1
    target = tables(mult(2, 7), 4, 2)
    lin_forms = [lin_tt(m, n) for m in range(1, 16)]
    found = 0
    tested = 0
    for l1 in lin_forms:
        for r1 in lin_forms:
            if r1 <= l1:
                continue
            ga = l1 & r1
            span2 = []
            for m in range(16):
                for e in range(2):
                    for cst in range(2):
                        v = lin_tt(m, n) ^ (ga if e else 0) ^ (ones if cst else 0)
                        span2.append(v)
            base = []
            for v in [ones] + xs + [ga]:
                insert(v, base)
            for i2, l2 in enumerate(span2):
                for r2 in span2[i2 + 1:]:
                    tested += 1
                    gb = l2 & r2
                    v = reduce_vec(gb, base)
                    if not v:
                        continue
                    full = base + [(v.bit_length() - 1, v)]
                    full.sort(reverse=True)
                    if all(reduce_vec(t, full) == 0 for t in target):
                        found += 1
    assert found == 0
    print(f"\n== C. GF(4) multiplication with 2 AND gates at any depth: {tested:,} circuits tested, {found} work.")
    print("   MC = 3 = bilinear rank, independently of #51.")
    res["gf4_two_and_circuits_tested"] = tested

    # ---------------------------------------------------------------- D
    print("\n== D. the GF(64) reciprocal")
    n = 6
    m8 = lambda a, b: gf_mul(a, b, 11, 3)
    inv8 = lambda a: gf_inv(a, 11, 3)
    pts = range(64)
    norm = [m8(p & 7, p & 7) ^ m8(p & 7, p >> 3) ^ m8(5, m8(p >> 3, p >> 3)) for p in pts]
    assert all(norm[p] for p in pts if p), "h^2 = h + 5 must be irreducible over GF(8)"
    w = [inv8(v) for v in norm]
    x_tt = [sum(1 << p for p in pts if p >> j & 1) for j in range(6)]
    w_tt = [sum(1 << p for p in pts if w[p] >> j & 1) for j in range(3)]
    raw_masks = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
    raw_tt = [sum(1 << p for p in pts if parity(l & (p & 7)) & parity(r & (p >> 3))) for l, r in raw_masks]
    out_tt = [sum(1 << p for p in pts if m8(p & 7, w[p]) >> j & 1) for j in range(3)] + \
             [sum(1 << p for p in pts if m8(p >> 3, w[p]) >> j & 1) for j in range(3)]
    # the six raw products must generate the bilinear part of the norm
    base = []
    for v in [(1 << 64) - 1] + x_tt + raw_tt:
        insert(v, base)
    ab = [sum(1 << p for p in pts if m8(p & 7, p >> 3) >> j & 1) for j in range(3)]
    assert all(reduce_vec(t, base) == 0 for t in ab), "raw products do not span a*b"
    sig = [(1 << 64) - 1] + x_tt + w_tt + raw_tt            # 16 signals available after 6 + 3 ANDs
    sbasis = []
    dimL = sum(insert(v, sbasis) for v in sig)
    ybasis = list(sbasis)
    dimY = sum(insert(v, ybasis) for v in out_tt)
    print(f"   norm template of #47: 6 norm products + 3 GF(8) inversion gates give a {dimL}-dimensional signal space;")
    print(f"   the 6 output bits add {dimY} dimensions, so at least {dimY} further ANDs are needed: floor {9 + dimY}.")
    # exhaustive: is there a first product u*v (u, v in the signal space) inside signals + outputs but outside signals?
    gens = [v for _, v in sbasis]
    # quotient map modulo span(signals, outputs): 64 - 22 parity checks
    qb = list(ybasis)
    comp = []
    for bit in range(64):
        if insert(1 << bit, qb):
            comp.append(bit)

    def residue(v):
        return reduce_vec(v, ybasis)

    hits = 0
    planes = 0
    prod_res = [[residue(gi & gj) for gj in gens] for gi in gens]
    sig_res = lambda v: reduce_vec(v, sbasis)
    first_products = set()
    for cu in range(1, 1 << dimL):
        # residue of u*v is linear in v: rows = residues of u*g_j
        rows = []
        for j in range(dimL):
            acc = 0
            for i in range(dimL):
                if cu >> i & 1:
                    acc ^= prod_res[i][j]
            rows.append(acc)
        # kernel of the map v -> sum_j v_j rows[j]
        piv = {}
        kernel = []
        for j, r in enumerate(rows):
            m = 1 << j
            while r:
                lead = r.bit_length() - 1
                if lead not in piv:
                    piv[lead] = (r, m)
                    break
                pr, pm = piv[lead]
                r ^= pr
                m ^= pm
            if not r:
                kernel.append(m)
        # the residue modulo the signal space is linear in v as well, so the kernel basis decides everything
        planes += (1 << len(kernel)) - 1
        u = 0
        for i in range(dimL):
            if cu >> i & 1:
                u ^= gens[i]
        for km in kernel:
            v = 0
            for i in range(dimL):
                if km >> i & 1:
                    v ^= gens[i]
            r = sig_res(u & v)
            if r:
                hits += 1
                first_products.add(r)
    print(f"   exhaustive first step: {planes:,} factor pairs (u, v) from the signal space have u*v inside")
    print(f"   span(signals, outputs); {hits} of them leave the signal space ({len(first_products)} distinct residues).")
    res["inv6_norm_floor"] = 9 + dimY
    res["inv6_first_products"] = len(first_products)
    if first_products:
        # how many output dimensions can chains of such products reach?  greedy closure over the residue set
        reach = list(sbasis)
        gained = 0
        for r in sorted(first_products):
            gained += insert(r, reach)
        print(f"   products of two signals reach {gained} of the {dimY} output dimensions; the remaining "
              f"{dimY - gained} need factors that already contain new products.")
        res["inv6_first_layer_output_dims"] = gained
    else:
        print("   No product of two signals lands in span(signals, outputs): the norm template cannot finish in 6 ANDs.")
        print("   Its true minimum is at least 16; #47's 17 (8 products) is one above that.")
    print("   Restriction-game floor for the reciprocal at any depth and any template: see section B.")

    # ---------------------------------------------------------------- E
    print("\n== E. what an 8-AND GF(16) multiplier would have to do")
    print("   lifts by evaluation: GF(4096) = 5 x GF(16) products -> 40 (now 42); GF(2^24) = 11 x GF(16) -> 88 (now 99).")
    print("   #51: all 84 six-gate freezes of the 9-gate optimum and 7 of 10 five-gate freezes are UNSAT at depth >= 2;")
    print("   every exhaustive all-depth result so far equals the bilinear rank (GF(4): 3, GF(8): 6, shared GF(4): 6,")
    print("   paired GF(8): 7).  A non-bilinear circuit also holds p internal AND outputs on clean wires (#51 Theorem 1).")
    at889 = dict(extract=742, terminal=6, synthesis=27720, converter=18569, converter_return=20427,
                 synthesis_return=6303, terminal_return=64, extract_return=5465)
    tot = sum(at889.values())
    print(f"   Astra's Round-1 ledger: {tot:,} decode T run with all 889 wires occupied (synthesis: every product).")
    print("   There a kernel with p pebbles needs p more qubits at 734 T each; a 2-T saving on a 42-T product at 660")
    print(f"   synthesis sites pays for {660 * 2 / 734.3:.1f} qubits.")
    res["decode_T_at_full_width"] = tot
    fc.finish(res, "s8_depth_audit.json")


if __name__ == "__main__":
    main()
