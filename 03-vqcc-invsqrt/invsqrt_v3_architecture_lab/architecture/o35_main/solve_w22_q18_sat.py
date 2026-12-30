# SPDX-License-Identifier: Apache-2.0
"""Targeted CaDiCaL SAT solver (fixed dynamic-var encoding + verified known-SAT sanity checks!) for:
  1. END restore q18 overwrite-shear at 5.5 T (a=m0(x), b=m0^m1(x,a), a'=a^m2'(x,b), 2 output ANDs -> 5.5 T!).
     First sanity-checked at 6.5 T (n_out=3, seeded m0,m1 -> MUST BE SAT and bitvec-verified!).
  2. HEAD rev w22 at 5.0 T (3 internal ANDs + 2 output ANDs, MC=5).
     First sanity-checked at 6.0 T (n_out=3, seeded m0,m1 -> MUST BE SAT and bitvec-verified!).
  3. HEAD rev w22 at 5.5 T (4-internal overwrite-shear + 1 output AND).
"""
import sys, time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs
from solve_rot14_gr5 import CNF


def eval_aff_bits(aff_sol, ones, ws):
    c0, idxs = aff_sol
    v = ones if c0 else 0
    for i in idxs:
        v ^= ws[i]
    return v


def verify_sol(mode, sol, ones, xs, yt):
    if mode == "q18_2wire":
        a = eval_aff_bits(sol['g0'][0], ones, xs) & eval_aff_bits(sol['g0'][1], ones, xs)
        m1 = eval_aff_bits(sol['g1'][0], ones, xs + [a]) & eval_aff_bits(sol['g1'][1], ones, xs)
        b = a ^ m1
        m2 = eval_aff_bits(sol['g2'][0], ones, xs + [b]) & eval_aff_bits(sol['g2'][1], ones, xs + [b])
        ap = a ^ m2
        ow = xs + [b, ap]
    elif mode == "w22_3int":
        v0 = eval_aff_bits(sol['g0'][0], ones, xs) & eval_aff_bits(sol['g0'][1], ones, xs)
        v1 = eval_aff_bits(sol['g1'][0], ones, xs + [v0]) & eval_aff_bits(sol['g1'][1], ones, xs + [v0])
        v2 = eval_aff_bits(sol['g2'][0], ones, xs + [v0, v1]) & eval_aff_bits(sol['g2'][1], ones, xs + [v0, v1])
        ow = xs + [v0, v1, v2]
    elif mode == "w22_4int":
        a = eval_aff_bits(sol['g0'][0], ones, xs) & eval_aff_bits(sol['g0'][1], ones, xs)
        b = eval_aff_bits(sol['g1'][0], ones, xs + [a]) & eval_aff_bits(sol['g1'][1], ones, xs)
        c = eval_aff_bits(sol['g2'][0], ones, xs + [b]) & eval_aff_bits(sol['g2'][1], ones, xs + [b])
        m3 = eval_aff_bits(sol['g3'][0], ones, xs + [b, c]) & eval_aff_bits(sol['g3'][1], ones, xs + [b, c])
        ap = a ^ m3
        ow = xs + [b, c, ap]
    out = eval_aff_bits(sol['out_aff'], ones, ow)
    for og in sol['out_gates']:
        out ^= eval_aff_bits(og[0], ones, ow) & eval_aff_bits(og[1], ones, ow)
    return out == yt


def solve_shear_sat(name, M, ones, xs_bv, yt_bv, xs_bits, y_bits, n, n_out, mode="q18_2wire",
                    conf_limit=200000, pin_gates=None):
    t0 = time.time()
    cnf = CNF()

    def mk_aff(k_wires):
        return cnf.var(), [cnf.var() for _ in range(k_wires)]

    def eval_aff_row(c0, vs, xr, dyn_vars):
        # First n entries of vs correspond to constant bits xr[0..n-1];
        # remaining entries correspond to SAT vars dyn_vars!
        assert len(vs) == len(xr) + len(dyn_vars)
        lits = [c0]
        for i, bit in enumerate(xr):
            if bit:
                lits.append(vs[i])
        for j, dv in enumerate(dyn_vars):
            lits.append(cnf.eq_and(vs[n + j], dv))
        return cnf.eq_xor_list(lits)

    def mk_gate(k_l, k_r):
        return mk_aff(k_l), mk_aff(k_r)

    def pin_gate(g, spec):
        # spec = (lc, l_idxs, rc, r_idxs)
        lc, li, rc, ri = spec
        cnf.add(g[0][0] if lc else -g[0][0])
        cnf.add(g[1][0] if rc else -g[1][0])
        li_s, ri_s = set(li), set(ri)
        for i, v in enumerate(g[0][1]):
            cnf.add(v if i in li_s else -v)
        for i, v in enumerate(g[1][1]):
            cnf.add(v if i in ri_s else -v)

    if mode == "q18_2wire":
        g0 = mk_gate(n, n)
        g1 = mk_gate(n + 1, n)       # L1(x, a) & R1(x)
        g2 = mk_gate(n + 1, n + 1)   # L2(x, b) & R2(x, b)
        out_k = n + 2
        out_gates = [mk_gate(out_k, out_k) for _ in range(n_out)]
        out_aff = mk_aff(out_k)
        vd = dict(g0=g0, g1=g1, g2=g2, out_gates=out_gates, out_aff=out_aff)
        if pin_gates:
            for k, spec in pin_gates.items():
                pin_gate(vd[k], spec)
        for r in range(M):
            xr = xs_bits[r]
            a = cnf.eq_and(eval_aff_row(*g0[0], xr, []), eval_aff_row(*g0[1], xr, []))
            m1 = cnf.eq_and(eval_aff_row(*g1[0], xr, [a]), eval_aff_row(*g1[1], xr, []))
            b = cnf.eq_xor_list([a, m1])
            m2 = cnf.eq_and(eval_aff_row(*g2[0], xr, [b]), eval_aff_row(*g2[1], xr, [b]))
            ap = cnf.eq_xor_list([a, m2])
            dyn = [b, ap]
            terms = [eval_aff_row(*out_aff, xr, dyn)]
            for og in out_gates:
                terms.append(cnf.eq_and(eval_aff_row(*og[0], xr, dyn), eval_aff_row(*og[1], xr, dyn)))
            cnf.force_xor(terms, int(y_bits[r]))

    elif mode == "w22_3int":
        g0 = mk_gate(n, n)
        g1 = mk_gate(n + 1, n + 1)
        g2 = mk_gate(n + 2, n + 2)
        out_k = n + 3
        out_gates = [mk_gate(out_k, out_k) for _ in range(n_out)]
        out_aff = mk_aff(out_k)
        vd = dict(g0=g0, g1=g1, g2=g2, out_gates=out_gates, out_aff=out_aff)
        if pin_gates:
            for k, spec in pin_gates.items():
                pin_gate(vd[k], spec)
        for r in range(M):
            xr = xs_bits[r]
            v0 = cnf.eq_and(eval_aff_row(*g0[0], xr, []), eval_aff_row(*g0[1], xr, []))
            v1 = cnf.eq_and(eval_aff_row(*g1[0], xr, [v0]), eval_aff_row(*g1[1], xr, [v0]))
            v2 = cnf.eq_and(eval_aff_row(*g2[0], xr, [v0, v1]), eval_aff_row(*g2[1], xr, [v0, v1]))
            dyn = [v0, v1, v2]
            terms = [eval_aff_row(*out_aff, xr, dyn)]
            for og in out_gates:
                terms.append(cnf.eq_and(eval_aff_row(*og[0], xr, dyn), eval_aff_row(*og[1], xr, dyn)))
            cnf.force_xor(terms, int(y_bits[r]))

    elif mode == "w22_4int":
        g0 = mk_gate(n, n)
        g1 = mk_gate(n + 1, n)
        g2 = mk_gate(n + 1, n + 1)
        g3 = mk_gate(n + 2, n + 2)
        out_k = n + 3
        out_gates = [mk_gate(out_k, out_k) for _ in range(n_out)]
        out_aff = mk_aff(out_k)
        vd = dict(g0=g0, g1=g1, g2=g2, g3=g3, out_gates=out_gates, out_aff=out_aff)
        if pin_gates:
            for k, spec in pin_gates.items():
                pin_gate(vd[k], spec)
        for r in range(M):
            xr = xs_bits[r]
            a = cnf.eq_and(eval_aff_row(*g0[0], xr, []), eval_aff_row(*g0[1], xr, []))
            b = cnf.eq_and(eval_aff_row(*g1[0], xr, [a]), eval_aff_row(*g1[1], xr, []))
            c = cnf.eq_and(eval_aff_row(*g2[0], xr, [b]), eval_aff_row(*g2[1], xr, [b]))
            m3 = cnf.eq_and(eval_aff_row(*g3[0], xr, [b, c]), eval_aff_row(*g3[1], xr, [b, c]))
            ap = cnf.eq_xor_list([a, m3])
            dyn = [b, c, ap]
            terms = [eval_aff_row(*out_aff, xr, dyn)]
            for og in out_gates:
                terms.append(cnf.eq_and(eval_aff_row(*og[0], xr, dyn), eval_aff_row(*og[1], xr, dyn)))
            cnf.force_xor(terms, int(y_bits[r]))

    with Cadical195(bootstrap_with=cnf.cl) as s:
        s.conf_budget(conf_limit)
        res = s.solve_limited()
        dt = time.time() - t0
        if res is True:
            mset = set(l for l in s.get_model() if l > 0)
            def dec_aff(aff):
                c0, vs = aff
                return (1 if c0 in mset else 0), [i for i, v in enumerate(vs) if v in mset]
            def dec_g(g):
                return dec_aff(g[0]), dec_aff(g[1])
            sol = {k: (dec_g(v) if k.startswith('g') else ([dec_g(og) for og in v] if k == 'out_gates' else dec_aff(v)))
                   for k, v in vd.items()}
            ok = verify_sol(mode, sol, ones, xs_bv, yt_bv)
            print(f"  *** SAT!! {name} ({mode}, n_out={n_out}) verified={ok} in {dt:.2f}s ***", flush=True)
            print(f"      sol = {sol}", flush=True)
            assert ok
            return sol
        elif res is False:
            print(f"  UNSAT: {name} ({mode}, n_out={n_out}) in {dt:.2f}s", flush=True)
        else:
            print(f"  BUDGET ({conf_limit}): {name} ({mode}, n_out={n_out}) in {dt:.2f}s", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13
    R13_13 = (16384 + u13s) - (2 * h + 1) * d * 2 - (1 - 2 * s13) * d
    w20 = 1 - (R13_13 < 0).astype(np.int64)

    ins_w22 = [vbits[5], vbits[4], vbits[3], vbits[2], vbits[1], vbits[0], w21]
    ins_q18 = [vbits[1], w20, w21, w22, w23, w24, w25]

    Mw, ones_w, xsw, ytw = care_bitvecs(ins_w22, w22)
    xb_w = [[(xsw[i] >> r) & 1 for i in range(7)] for r in range(Mw)]
    yb_w = [(ytw >> r) & 1 for r in range(Mw)]

    Mq, ones_q, xsq, ytq = care_bitvecs(ins_q18, vbits[2])
    xb_q = [[(xsq[i] >> r) & 1 for i in range(7)] for r in range(Mq)]
    yb_q = [(ytq >> r) & 1 for r in range(Mq)]

    # Known pins from shear.restore18 and formulae.w22
    q18_m0 = (0, [0, 1, 3, 5], 0, [4])
    q18_m1 = (0, [0, 1, 2, 4, 6, 7], 0, [5, 6])
    w22_m0 = (0, [0, 1, 2, 4, 5, 6], 0, [3, 5, 6])
    w22_m1 = (0, [0, 1], 0, [2, 4, 7])

    print("=== 0. Mandatory Known-SAT Sanity Checks (must return SAT + verified=True!) ===", flush=True)
    solve_shear_sat("SANITY_q18_6.5T", Mq, ones_q, xsq, ytq, xb_q, yb_q, 7, 3, mode="q18_2wire",
                    conf_limit=50000, pin_gates={'g0': q18_m0, 'g1': q18_m1})
    solve_shear_sat("SANITY_w22_6.0T", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 3, mode="w22_3int",
                    conf_limit=50000, pin_gates={'g0': w22_m0, 'g1': w22_m1})

    print("\n=== 1. q18 2-wire shear (5.5 T target: 3 int + 2 out + 0.5 CCZ) ===", flush=True)
    solve_shear_sat("q18_5.5T_pin_m0m1", Mq, ones_q, xsq, ytq, xb_q, yb_q, 7, 2, mode="q18_2wire",
                    conf_limit=150000, pin_gates={'g0': q18_m0, 'g1': q18_m1})
    solve_shear_sat("q18_5.5T_pin_m0", Mq, ones_q, xsq, ytq, xb_q, yb_q, 7, 2, mode="q18_2wire",
                    conf_limit=200000, pin_gates={'g0': q18_m0})
    solve_shear_sat("q18_5.5T_free", Mq, ones_q, xsq, ytq, xb_q, yb_q, 7, 2, mode="q18_2wire",
                    conf_limit=250000)

    print("\n=== 2. w22 3-int + 2-out (5.0 T target) ===", flush=True)
    solve_shear_sat("w22_5.0T_pin_m0m1", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 2, mode="w22_3int",
                    conf_limit=150000, pin_gates={'g0': w22_m0, 'g1': w22_m1})
    solve_shear_sat("w22_5.0T_pin_m0", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 2, mode="w22_3int",
                    conf_limit=200000, pin_gates={'g0': w22_m0})
    solve_shear_sat("w22_5.0T_free", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 2, mode="w22_3int",
                    conf_limit=250000)

    print("\n=== 3. w22 4-int overwrite-shear + 1-out (5.5 T target) ===", flush=True)
    solve_shear_sat("w22_5.5T_pin_m0m1", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 1, mode="w22_4int",
                    conf_limit=150000, pin_gates={'g0': w22_m0, 'g1': (0, [2, 4, 7], 0, [0, 1])})
    solve_shear_sat("w22_5.5T_free", Mw, ones_w, xsw, ytw, xb_w, yb_w, 7, 1, mode="w22_4int",
                    conf_limit=250000)


if __name__ == "__main__":
    main()
