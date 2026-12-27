# SPDX-License-Identifier: Apache-2.0
"""Direct SAT synthesis of zero-ancilla in-place reversible CCX circuits for:
1) END.digits recode(): (q21,q20,q19,q18,q17,w22, z=0, w=0) -> (q21->w25, z->w23, w->w24) in K=5,6 T!
   (Currently 8.0 T -> saves -2.0 to -3.0 T!)
2) END.undigits restore(): (q17,w20,w21,w22,w23,w24,w25, q18=0,q19=0,q20=0) -> (q18,q19,q20) in K<=11 T!
   (Currently 14.0 T before q21 ccx -> saves -3.0 to -6.0 T!)
Every SAT model compiles 1-to-1 to EXACTLY K CCX gates + CX/X with 0 extra ancillas!"""
import time, random, numpy as np
from pysat.formula import IDPool
from pysat.solvers import Solver

def build_bits():
    v = np.repeat(np.arange(128, dtype=np.int64), 256)
    u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d = 257 + 2 * v
    use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
    v, d, u = v[use], d[use], u[use]
    bits = {f'q{15+i}': (v >> i) & 1 for i in range(7)}
    acc = (1 << 27) + u
    for t in range(18, 10, -1):
        bits[f'w{t+9}'] = (acc >= 0).astype(np.int64)
        acc -= np.where(acc >= 0, d << t, -(d << t))
    return bits, len(v)

def solve_inplace(label, pats, n_in, n_zero, targets, init_zero_targets, out_wire_idx,
                  allow_const=True, conf_limit=250000, seed=1):
    """
    Total wires W = n_in + n_zero.
    Inputs sit on wires 0..n_in-1; zero ancillas sit on wires n_in..W-1.
    `targets`: list of length K giving target wire index for each CCX gate t=0..K-1.
    `out_wire_idx`: list of M wire indices whose final values (plus optional linear combo of
                    read-only + earlier finished outputs) must match pats[p][0..M-1].
    Wait: simplest & cleanest: each output o=0..M-1 is `wire[out_wire_idx[o]] ^ affine(other wires)`!
    Actually, any final CX(other, out_wire) is reversible (0 T) as long as we apply them in order
    (or `out_wire[o]` only adds read-only inputs + outputs j < o, which is triangular & 100% invertible!).
    """
    t0 = time.time()
    W = n_in + n_zero
    K = len(targets)
    M = len(out_wire_idx)
    out_set = set(out_wire_idx)

    pool = IDPool()
    base = []
    T = pool.id("T")
    base.append([T])
    F = -T

    def xor2(cls, a, b):
        if a == F: return b
        if b == F: return a
        if a == T: return -b
        if b == T: return -a
        c = pool.id()
        cls.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c

    def and2(cls, a, b):
        if a == F or b == F: return F
        if a == T: return b
        if b == T: return a
        c = pool.id()
        cls.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c

    def xor_list(cls, lits):
        acc = F
        for x in lits:
            acc = xor2(cls, acc, x)
        return acc

    # Gate coefficients: for gate t, side L/R, linear mask over all wires != targets[t] (+ optional const)
    # Note: if wire w is a zero wire that has NEVER been targeted yet before step t, it is identically 0,
    # so skip it to massively shrink SAT search space!
    ever_written = set(range(n_in))
    gate_avail = []
    coef = {}
    for t in range(K):
        tgt = targets[t]
        avail = sorted(w for w in ever_written if w != tgt)
        gate_avail.append(avail)
        for side in "LR":
            if allow_const:
                coef[(t, side, -1)] = pool.id(("c", t, side, -1))
            for w in avail:
                coef[(t, side, w)] = pool.id(("c", t, side, w))
        # Also allow optional linear pre-XOR? Actually if target is zero wire first time, no pre-XOR needed;
        # Wait: pre-XOR before a gate onto tgt can be useful if a later gate reads tgt!
        # Let's allow affine mix into tgt ONLY if it's a zero wire at its FIRST write? Even simpler:
        # allow `pre[(t, w)]` into tgt right BEFORE gate t? No, that blows up vars.
        # Better: allow final triangular affine mix on outputs, AND remember constant+linear terms
        # in L/R already handle affine transforms of inputs!
        ever_written.add(tgt)

    # Output affine correction: wire[out_wire_idx[o]] ^= const ^ sum_{w in allowed_out[o]} coef_o * wire[w]
    # To guarantee 100% reversibility (triangular CX network at the end):
    # output o can XOR from any wire NOT in out_wire_idx[o:] (i.e. all read-only wires + out_wire_idx[:o]!).
    out_avail = []
    for o in range(M):
        forbidden = set(out_wire_idx[o:])
        av = sorted(w for w in range(W) if w not in forbidden)
        out_avail.append(av)
        coef[("o", o, -1)] = pool.id(("o", o, -1))
        for w in av:
            coef[("o", o, w)] = pool.id(("o", o, w))

    def row_clauses(p, ys):
        cls = []
        wires = [T if p[i] else F for i in range(n_in)] + [F] * n_zero
        for t in range(K):
            tgt = targets[t]
            vals = []
            for side in "LR":
                terms = []
                if allow_const:
                    terms.append(coef[(t, side, -1)])
                for w in gate_avail[t]:
                    if wires[w] == T:
                        terms.append(coef[(t, side, w)])
                    elif wires[w] != F:
                        terms.append(and2(cls, coef[(t, side, w)], wires[w]))
                vals.append(xor_list(cls, terms))
            prod = and2(cls, vals[0], vals[1])
            wires[tgt] = xor2(cls, wires[tgt], prod)
        # Apply final triangular affine corrections sequentially!
        for o in range(M):
            ow = out_wire_idx[o]
            terms = [wires[ow], coef[("o", o, -1)]]
            for w in out_avail[o]:
                if wires[w] == T:
                    terms.append(coef[("o", o, w)])
                elif wires[w] != F:
                    terms.append(and2(cls, coef[("o", o, w)], wires[w]))
            v_out = xor_list(cls, terms)
            wires[ow] = v_out
            cls.append([v_out] if ys[o] else [-v_out])
        return cls

    def eval_prog(prog, p):
        wires = list(p) + [0] * n_zero
        for g in prog['gates']:
            tgt = g['tgt']
            a = g['lc']
            for w in g['left']: a ^= wires[w]
            b = g['rc']
            for w in g['right']: b ^= wires[w]
            wires[tgt] ^= a & b
        outs = []
        for o, fix in enumerate(prog['out_fix']):
            ow = out_wire_idx[o]
            val = wires[ow] ^ fix['c']
            for w in fix['xs']: val ^= wires[w]
            wires[ow] = val
            outs.append(val)
        return tuple(outs)

    def extract_prog(mdl):
        gates = []
        for t in range(K):
            gates.append(dict(
                tgt=targets[t],
                lc=int(allow_const and coef[(t, "L", -1)] in mdl),
                left=[w for w in gate_avail[t] if coef[(t, "L", w)] in mdl],
                rc=int(allow_const and coef[(t, "R", -1)] in mdl),
                right=[w for w in gate_avail[t] if coef[(t, "R", w)] in mdl],
            ))
        out_fix = []
        for o in range(M):
            out_fix.append(dict(
                wire=out_wire_idx[o],
                c=int(coef[("o", o, -1)] in mdl),
                xs=[w for w in out_avail[o] if coef[("o", o, w)] in mdl],
            ))
        return dict(targets=targets, gates=gates, out_fix=out_fix)

    rnd = random.Random(seed)
    keys = list(pats)
    rnd.shuffle(keys)
    used = set()
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(32, len(keys))]:
            s.append_formula(row_clauses(p, pats[p]))
            used.add(p)
        while True:
            s.conf_budget(conf_limit)
            res = s.solve_limited()
            dt = time.time() - t0
            if res is None:
                print(f"{label:38s}: TIMEOUT ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return None
            if not res:
                print(f"{label:38s}: UNSAT   ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return False
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract_prog(mdl)
            bad = [p for p in keys if p not in used and eval_prog(prog, p) != pats[p]]
            if not bad:
                print(f"{label:38s}: *** SAT *** ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                print("   PROG:", prog, flush=True)
                return prog
            for p in bad[:10]:
                s.append_formula(row_clauses(p, pats[p]))
                used.add(p)

def main():
    bits, n_pts = build_bits()

    # 1. END.digits recode(): inputs=[q21(0), q20(1), q19(2), q18(3), q17(4), w22(5)], zeros=[z(6), w(7)]
    # Outputs: wire 6=w23, wire 7=w24, wire 0=w25!
    in_fwd = ['q21', 'q20', 'q19', 'q18', 'q17', 'w22']
    out_fwd = ['w23', 'w24', 'w25']
    pats_fwd = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_fwd)
        y0 = tuple(int(bits[nm][i]) for nm in out_fwd)
        pats_fwd[k0] = y0
    print(f"=== 1. END.digits in-place recode (keys={len(pats_fwd)}) ===", flush=True)
    # Try K=6 schedules onto {z=6, w=7, q21=0}!
    # Note: w25 = 1 ^ q21 ^ (q20 & w24), so putting q21=0 LAST lets gate 5 just be q20 & w24!
    # That means gates 0..4 compute (w23, w24) in 5 T onto (6, 7), and gate 5 does w25 onto 0!
    for lbl, tgts in [
        ("recode K=6 [6,7,6,7,6,0]", [6, 7, 6, 7, 6, 0]),
        ("recode K=6 [6,7,6,7,7,0]", [6, 7, 6, 7, 7, 0]),
        ("recode K=6 [7,6,7,6,7,0]", [7, 6, 7, 6, 7, 0]),
        ("recode K=6 [6,7,6,0,7,6]", [6, 7, 6, 0, 7, 6]),
        ("recode K=7 [6,7,6,7,6,7,0]", [6, 7, 6, 7, 6, 7, 0]),
    ]:
        res = solve_inplace(lbl, pats_fwd, 6, 2, tgts, True, [6, 7, 0], allow_const=True, conf_limit=200000)
        if isinstance(res, dict):
            break

    # 2. END.undigits restore(): inputs=[q17(0), w20(1), w21(2), w22(3), w23(4), w24(5), w25(6)],
    #    zeros=[q18(7), q19(8), q20(9)]!
    #    Outputs: wire 7=q18, wire 8=q19, wire 9=q20! (Then q21 = 1^w25^(q20&w24) costs +1 T!)
    in_rev = ['q17', 'w20', 'w21', 'w22', 'w23', 'w24', 'w25']
    out_rev = ['q18', 'q19', 'q20']
    pats_rev = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_rev)
        y0 = tuple(int(bits[nm][i]) for nm in out_rev)
        pats_rev[k0] = y0
    print(f"\n=== 2. END.undigits in-place restore (keys={len(pats_rev)}) ===", flush=True)
    # Try K=8, 9, 10, 11 round-robin on [7, 8, 9]!
    for K in (8, 9, 10, 11):
        tgts = [7 + (t % 3) for t in range(K)]
        res = solve_inplace(f"restore K={K} rr[7,8,9]", pats_rev, 7, 3, tgts, True, [7, 8, 9],
                            allow_const=True, conf_limit=250000)
        if isinstance(res, dict):
            break

if __name__ == '__main__':
    main()
