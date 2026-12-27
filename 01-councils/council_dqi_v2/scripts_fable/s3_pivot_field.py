# SPDX-License-Identifier: Apache-2.0
"""Q1: the pivot-field law.  Why every competitive decoder lives in GF(2^24), and why Q ~ 889 follows.

A word-level model of the in-place Thiele (continued-fraction rational interpolation) key-equation chain
is run for two families of 35 quadratic places q_i(z):

  K      q_i irreducible over F = GF(2^12): residue algebra F[z]/q_i = GF(2^24)        (the #47 lineage)
  FxF    q_i = (z - b)(z - b') split, both roots chosen among the 70 code positions whose masks are
         killed by the syndrome-linear gauge: residue algebra F x F, all arithmetic 12-bit   (pure GF(2^12))

Measured per family on weight-35 errors (the chain itself is weight independent; lower weights only add the
structural tail zeros handled by the published tail logic):
  * correctness of the locator and of the Forney numerator, including errors sitting ON a split node;
  * rate of non-invertible pivots (the failure floor);
  * number of quantum-by-quantum lifting products and scaling events.

Run:  python -I -B s3_pivot_field.py [shots_K] [shots_split] [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import EXP, LOG, ORDER, div, inv, mul, pderiv, peval, pmod, pmul, padd, trace, trim

import math
import random

T_ERR = 35
N_SYN = 70
SHOTS_PER_DRAW = 102400


class ZeroPivot(Exception):
    pass


class Place:
    """Residue algebra F[z]/(z^2 + s z + p); elements are pairs (a0, a1) = a0 + a1 z."""
    __slots__ = ("s", "p", "roots")

    def __init__(self, s, p, roots=()):
        self.s, self.p, self.roots = s, p, tuple(roots)

    def poly(self):
        return [self.p, self.s, 1]

    def mul(self, x, y):
        a0, a1 = x
        b0, b1 = y
        t = mul(a1, b1)
        return (mul(a0, b0) ^ mul(self.p, t), mul(a0, b1) ^ mul(a1, b0) ^ mul(self.s, t))

    def norm(self, x):
        a0, a1 = x
        return mul(a0, a0) ^ mul(self.s, mul(a0, a1)) ^ mul(self.p, mul(a1, a1))

    def inv(self, x):
        n = self.norm(x)
        if n == 0:
            raise ZeroPivot()
        r = inv(n)
        a0, a1 = x
        return (mul(a0 ^ mul(self.s, a1), r), mul(a1, r))


def irreducible_places():
    """q_i = z^2 + z + kappa_i, kappa_i = 2048 + t^2 + t, t = 2i (the public node family)."""
    out = []
    for i in range(T_ERR):
        t = 2 * i
        kappa = 2048 ^ mul(t, t) ^ t
        assert trace(kappa) == 1, "z^2+z+kappa must have no root in F"
        out.append(Place(1, kappa))
    return out


def split_places(node_positions):
    """q_i = (z - b)(z - b') with b, b' locators of two gauge-killed code positions."""
    out = []
    for i in range(T_ERR):
        b, b2 = EXP[node_positions[2 * i]], EXP[node_positions[2 * i + 1]]
        out.append(Place(b ^ b2, mul(b, b2), (b, b2)))
    return out


def prepare(places):
    U = [1]
    for pl in places:
        U = pmul(U, pl.poly())
    assert len(U) == 71
    # classical constants: inverse of q_old modulo q_i, as an element of A_i
    qinv = {}
    for i, pi in enumerate(places):
        for old in range(i):
            po = places[old]
            qinv[(old, i)] = pi.inv((po.p ^ pi.p, po.s ^ pi.s))
    return U, qinv


def syndromes(err):
    S = [0] * (N_SYN + 1)
    for X, e in err.items():
        lx, le = LOG[X], LOG[e]
        for r in range(1, N_SYN + 1):
            S[r] ^= EXP[(le + lx * r) % ORDER]
    return S


def node_values(S, U, places):
    """Y_i = G mod q_i with G = polynomial part of U(z) * sum_r S_r z^-r (a fixed linear map of the syndromes)."""
    G = [0] * N_SYN
    for r in range(1, N_SYN + 1):
        s = S[r]
        if s:
            ls = LOG[s]
            for j in range(N_SYN + 1 - r):
                u = U[j + r]
                if u:
                    G[j] ^= EXP[ls + LOG[u]]
    out = []
    for pl in places:
        rem = pmod(G, pl.poly()) + [0, 0]
        out.append((rem[0], rem[1]))
    return out


def chain(Y, places, qinv, counters):
    """In-place projective Thiele chain: one lifting product per (node, earlier level)."""
    P = [None] * T_ERR
    for i, pl in enumerate(places):
        n, d = Y[i], (1, 0)
        for old in range(i):
            t = pl.mul(P[old], n)                       # quantum x quantum lifting product
            counters["lifts"] += 1
            n, d = pl.mul((d[0] ^ t[0], d[1] ^ t[1]), qinv[(old, i)]), n   # classical scaling: free
        P[i] = pl.mul(d, pl.inv(n))                     # head = v/u : one scaling (division) event
        counters["pivots"] += 1
    return P


def synthesis(P, places, counters):
    N, D = [1], list(P[T_ERR - 1])
    for i in range(T_ERR - 2, -1, -1):
        counters["synth_products"] += len(N) + 2        # (r+2) pointwise GF(2^12) products
        N, D = D, padd(pmul(places[i].poly(), N), pmul(list(P[i]), D))
    return trim(N), trim(D)


def run_family(name, places, shots, rng, node_positions=None, force_on_node=0):
    U, qinv = prepare(places)
    stats = dict(shots=0, zero_pivot=0, wrong=0, ok=0, on_node_shots=0, on_node_ok=0, root_checks=0,
                 zero_pivot_on_node=0, natural_shots=0, natural_zero_pivot=0, natural_on_node=0)
    counters = dict(lifts=0, pivots=0, synth_products=0)
    node_set = set(node_positions or ())
    for shot in range(shots):
        pos = rng.sample(range(ORDER), T_ERR)
        if node_positions and shot < force_on_node:      # plant 1..3 errors on split nodes
            k = 1 + shot % 3
            pos[:k] = rng.sample(sorted(node_set), k)
            pos = list(dict.fromkeys(pos))
            while len(pos) < T_ERR:
                c = rng.randrange(ORDER)
                if c not in pos:
                    pos.append(c)
        err = {EXP[p]: rng.randrange(1, 4096) for p in pos}
        on_node = sum(1 for p in pos if p in node_set)
        natural = not (node_positions and shot < force_on_node)
        stats["shots"] += 1
        stats["on_node_shots"] += on_node > 0
        stats["natural_shots"] += natural
        stats["natural_on_node"] += natural and on_node > 0
        S = syndromes(err)
        Y = node_values(S, U, places)
        try:
            P = chain(Y, places, qinv, counters)
        except ZeroPivot:
            stats["zero_pivot"] += 1
            stats["zero_pivot_on_node"] += on_node > 0
            stats["natural_zero_pivot"] += natural
            continue
        N, D = synthesis(P, places, counters)
        Dp = pderiv(D)
        good = len(D) == T_ERR + 1
        for X, e in err.items():
            if not good:
                break
            if peval(D, X) != 0:
                good = False
                break
            ux = peval(U, X)
            # Forney: N(X) = X U(X) e D'(X)   (for an error on a node U(X) = 0 and N(X) must vanish)
            if peval(N, X) != mul(mul(X, ux), mul(e, peval(Dp, X))):
                good = False
        if good and shot % 40 == 0:                      # full root census on a subsample
            roots = sum(1 for a in range(1, 4096) if peval(D, a) == 0)
            good = roots == T_ERR
            stats["root_checks"] += 1
        if good:
            stats["ok"] += 1
            stats["on_node_ok"] += on_node > 0
        else:
            stats["wrong"] += 1
    done = stats["shots"] - stats["zero_pivot"]
    stats["lifts_per_shot"] = counters["lifts"] / max(1, stats["shots"])
    stats["synth_products_per_shot"] = counters["synth_products"] / max(1, done)
    stats["name"] = name
    return stats


def repetition_overhead(eps):
    return 1.0 if eps == 0 else math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def main():
    shots_k = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    shots_s = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261227
    rng = random.Random(seed)
    res = {}

    print("== family K: 35 irreducible quadratic places, residue field GF(2^24)")
    k = run_family("K", irreducible_places(), shots_k, rng)
    print(f"   shots {k['shots']}  correct {k['ok']}  wrong {k['wrong']}  non-invertible pivots {k['zero_pivot']}"
          f"  (full root census on {k['root_checks']} shots)")
    print(f"   lifting products per shot {k['lifts_per_shot']:.0f} (= 35*34/2), "
          f"synthesis products {k['synth_products_per_shot']:.0f}, pivots 35")
    res["K"] = k

    node_positions = list(range(70))                    # any 70 distinct positions can be gauge-killed (see s5)
    print("\n== family FxF: 35 split places on 70 gauge-killed code positions, all arithmetic in GF(2^12)")
    s = run_family("FxF", split_places(node_positions), shots_s, rng, node_positions, force_on_node=600)
    rate = s["natural_zero_pivot"] / max(1, s["natural_shots"])
    clean_shots = s["shots"] - s["on_node_shots"]
    clean_fail = s["zero_pivot"] - s["zero_pivot_on_node"]
    print(f"   shots {s['shots']} (first 600 with 1..3 errors planted on nodes)  correct {s['ok']}  wrong {s['wrong']}"
          f"  non-invertible pivots {s['zero_pivot']}")
    print(f"   uniformly drawn positions: {s['natural_shots']} shots, {s['natural_on_node']} with an error on a node,"
          f" {s['natural_zero_pivot']} non-invertible pivots -> failure rate {rate:.4f}")
    print(f"   no error on a node : {clean_shots} shots, {clean_fail} failures ({clean_fail / max(1, clean_shots):.4f})")
    print(f"   error(s) on a node : {s['on_node_shots']} shots, {s['zero_pivot_on_node']} failures "
          f"({s['zero_pivot_on_node'] / max(1, s['on_node_shots']):.4f}); the {s['on_node_ok']} completed ones are all"
          f" correct (locator keeps the node root, numerator vanishes there)")
    print(f"   lifting products per shot {s['lifts_per_shot']:.0f}; each is 2 independent GF(2^12) products (84 T) "
          f"instead of one GF(2^24) product (99 T)")
    assert s["wrong"] == 0 and k["wrong"] == 0
    res["FxF"] = s
    exp_rate = 1 - (1 - 1 / 4096) ** 70
    p_on = 1 - math.comb(ORDER - 70, T_ERR) / math.comb(ORDER, T_ERR)
    print(f"   model: 70 twelve-bit pivot components, each zero with probability 2^-12 -> {exp_rate:.4f} per shot"
          f" without node hits; P(some error on one of 70 nodes) = {p_on:.4f}")
    res["FxF_natural_failure_rate"] = rate
    r_meas = repetition_overhead(rate) if 0 < rate < 1 / 16 else float("inf")
    print(f"   measured {rate:.4f} failures per shot -> R(eps) >= {r_meas:.3f}, i.e. the score is multiplied by"
          f" >= {r_meas / 1.191260464812:.2f} relative to a zero-failure circuit")
    res["FxF_score_factor"] = r_meas / 1.191260464812

    # ------------------------------------------------------------------ the law
    print("\n== pivot-field law: failures per 102,400-shot draw and price (R(eps+) from s1_objective.py)")
    try:
        import json
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "receipts", "s1_objective.json")) as fh:
            s1 = json.load(fh)
        r0 = s1["R0"]
        slope = s1["R_table"][1]["t_equiv"]
    except Exception:
        r0, slope = 1.191260464812, 1499.9
    law = []
    print("    pivot bits   unguarded pivots   failures/draw      R/R0        verdict")
    for bits, piv in ((12, 70), (12, 140), (18, 70), (24, 57), (24, 150), (36, 57)):
        pf = piv * 2.0 ** -bits
        mu = SHOTS_PER_DRAW * pf
        if mu > 50:
            # Clopper-Pearson at delta = 2^-128 exceeds the empirical rate; use the rate as a floor
            rr = repetition_overhead(pf) / r0 if pf < 1 / 16 else float("inf")
            verdict = "catastrophic"
        else:
            rr = 1 + mu * slope / 326578.2
            verdict = "affordable" if mu < 2 else "expensive"
        law.append(dict(bits=bits, pivots=piv, failures_per_draw=mu, score_factor=rr))
        print(f"      {bits:2d}          {piv:4d}          {mu:12.4f}     >= {rr:7.4f}    {verdict}")
    res["law"] = law
    budget = 0.5 / SHOTS_PER_DRAW
    print(f"   failure budget of ~0.5 failures/draw = {budget:.2e} per shot allows "
          f"{budget * 2 ** 12:.3f} unguarded 12-bit pivots or {budget * 2 ** 24:.0f} unguarded 24-bit pivots.")
    print("   => pivots must be >= 24 bits; the rolling pivot (carry) and the product replacing a pivot-sized word")
    print("      are then atomic 24-bit objects, and a 24-bit reciprocal needs a 12-bit norm plus its 12-bit inverse.")
    print("      840 + 24 (carry) + 12 (norm) + 12..13 (reciprocal) = 888..889.")
    fc.finish(res, "s3_pivot_field.json")


if __name__ == "__main__":
    main()
