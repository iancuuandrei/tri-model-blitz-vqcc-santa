# SPDX-License-Identifier: Apache-2.0
"""Symmetry-broken (Reduction 1 + Reduction 2 echelon) zero-ancilla in-place CCX SAT synthesis!
Targets:
1) END.digits: (w23, w24) on [z, w] in K=5 or K=6 (+1 T for w25 = 6T or 7T vs 8.0T!)
2) END.undigits: (q19, q20) on [q19, q20] from (q18, w21..w25) in K=4, 5, 6 (vs 7.0T!)
3) END.undigits: (q19, q20, q21) on [q19, q20, w25] from (q18, w21..w25) in K=5, 6, 7 (vs 8.0T!)
4) END.undigits: (q18, q19, q20) on [q18, q19, q20] from (q17, w20..w25) in K=8, 9, 10 (vs 14.0T!)"""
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

def solve_inplace_sb(label, pats, n_in, n_zero, targets, out_wire_idx,
                     conf_limit=250000, seed=1):
    """Exact in-place CCX synthesis with Reduction 1 (no constants in L, R) +
    Reduction 2 (reduced echelon L, R per gate) + exact triangular CX/X finalization!
    WAIT: if gate t overwrites wire w (e.g. w = w ^ L&R), can we drop c_L, c_R on gate t?
    Wait: (c_L^L)&(c_R^R) = c_L*c_R ^ c_R*L ^ c_L*R ^ (L&R). Adding an affine term A(other wires)
    to tgt is reversible ONLY IF we also emit `cx(other, tgt)` right after gate t!
    So to stay 100% lossless with c_L=c_R=0, we only have to note: if `c_L=c_R=0`, each gate
    computes pure `L & R` onto `tgt` without mid-circuit CXs onto `tgt`; adding optional mid-circuit
    CXs wouldn't even be needed if we check with c_L=c_R=0 first (it's a strict subset, super fast,
    and ANY SAT solution is 100% valid with 0 extra gates!!)."""
    t0 = time.time()
    W = n_in + n_zero
    K = len(targets)
    M = len(out_wire_idx)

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

    ever_written = set(range(n_in))
    gate_avail = []
    coef = {}
    for t in range(K):
        tgt = targets[t]
        avail = sorted(w for w in ever_written if w != tgt)
        gate_avail.append(avail)
        for side in "LR":
            for j, w in enumerate(avail):
                coef[(t, side, j)] = pool.id(("c", t, side, j))
        # Reduction 2: reduced echelon pair per gate on avail[0..len(avail)-1]
        M_av = len(avail)
        piv = {}
        for side in "LR":
            seen = None
            for j in range(M_av):
                x = coef[(t, side, j)]
                p = pool.id(("p", t, side, j))
                if seen is None:
                    base.extend([[-p, x], [p, -x]])
                else:
                    base.extend([[-p, x], [-p, -seen], [p, -x, seen]])
                ns = pool.id(("s", t, side, j))
                if seen is None:
                    base.extend([[-ns, x], [ns, -x]])
                else:
                    base.extend([[-ns, seen, x], [ns, -seen], [ns, -x]])
                seen = ns
                piv[(side, j)] = p
            base.append([seen])
        sL = None
        for j in range(M_av):
            pl, pr = piv[("L", j)], piv[("R", j)]
            if sL is None:
                base.append([-pr])
            else:
                base.append([-pr, sL])
            base.append([-pl, -coef[(t, "R", j)]])
            base.append([-pr, -coef[(t, "L", j)]])
            nsl = pool.id(("sl", t, j))
            if sL is None:
                base.extend([[-nsl, pl], [nsl, -pl]])
            else:
                base.extend([[-nsl, sL, pl], [nsl, -sL], [nsl, -pl]])
            sL = nsl
        ever_written.add(tgt)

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
            avail = gate_avail[t]
            vals = []
            for side in "LR":
                terms = []
                for j, w in enumerate(avail):
                    if wires[w] == T:
                        terms.append(coef[(t, side, j)])
                    elif wires[w] != F:
                        terms.append(and2(cls, coef[(t, side, j)], wires[w]))
                vals.append(xor_list(cls, terms))
            prod = and2(cls, vals[0], vals[1])
            wires[tgt] = xor2(cls, wires[tgt], prod)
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
            a = 0
            for w in g['left']: a ^= wires[w]
            b = 0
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
            avail = gate_avail[t]
            gates.append(dict(
                tgt=targets[t],
                left=[avail[j] for j in range(len(avail)) if coef[(t, "L", j)] in mdl],
                right=[avail[j] for j in range(len(avail)) if coef[(t, "R", j)] in mdl],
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
                print(f"{label:42s}: TIMEOUT ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return None
            if not res:
                print(f"{label:42s}: UNSAT   ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return False
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract_prog(mdl)
            bad = [p for p in keys if p not in used and eval_prog(prog, p) != pats[p]]
            if not bad:
                print(f"{label:42s}: *** SAT *** ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                print("   PROG:", prog, flush=True)
                return prog
            for p in bad[:10]:
                s.append_formula(row_clauses(p, pats[p]))
                used.add(p)

def main():
    bits, n_pts = build_bits()

    # 1. END.undigits (q19, q20) from (q18, w21, w22, w23, w24, w25) -> 6 inputs, 2 zero targets [6=q19, 7=q20]!
    # Currently 5 + 2 = 7.0 T! If K=5 or K=6 SAT -> instant -1.0 to -2.0 T!!
    in_1920 = ['q18', 'w21', 'w22', 'w23', 'w24', 'w25']
    pats_1920 = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_1920)
        y0 = (int(bits['q19'][i]), int(bits['q20'][i]))
        pats_1920[k0] = y0
    print(f"=== 1. restore(q19, q20) in-place (keys={len(pats_1920)}) ===", flush=True)
    for lbl, tgts in [
        ("q19_q20 K=4 [6,7,6,7]", [6, 7, 6, 7]),
        ("q19_q20 K=5 [6,7,6,7,6]", [6, 7, 6, 7, 6]),
        ("q19_q20 K=5 [7,6,7,6,7]", [7, 6, 7, 6, 7]),
        ("q19_q20 K=6 [6,7,6,7,6,7]", [6, 7, 6, 7, 6, 7]),
        ("q19_q20 K=6 [7,6,7,6,7,6]", [7, 6, 7, 6, 7, 6]),
    ]:
        res = solve_inplace_sb(lbl, pats_1920, 6, 2, tgts, [6, 7], conf_limit=250000)
        if isinstance(res, dict):
            break

    # 2. END.undigits (q19, q20, q21) from (q18, w21, w22, w23, w24, w25) -> targets [6=q19, 7=q20, 5=w25->q21]!
    # Currently 5 + 2 + 1 = 8.0 T!
    pats_192021 = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_1920)
        y0 = (int(bits['q19'][i]), int(bits['q20'][i]), int(bits['q21'][i]))
        pats_192021[k0] = y0
    print(f"\n=== 2. restore(q19, q20, q21) in-place (keys={len(pats_192021)}) ===", flush=True)
    for lbl, tgts in [
        ("q19_20_21 K=5 [6,7,6,7,5]", [6, 7, 6, 7, 5]),
        ("q19_20_21 K=6 [6,7,6,7,6,5]", [6, 7, 6, 7, 6, 5]),
        ("q19_20_21 K=6 [7,6,7,6,7,5]", [7, 6, 7, 6, 7, 5]),
    ]:
        res = solve_inplace_sb(lbl, pats_192021, 6, 2, tgts, [6, 7, 5], conf_limit=250000)
        if isinstance(res, dict):
            break

    # 3. END.digits (w23, w24) from (q21, q20, q19, q18, q17, w22) -> targets [6=z, 7=w]!
    # Currently 5 + 2 = 7.0 T (before +1 T for w25)!
    in_fwd = ['q21', 'q20', 'q19', 'q18', 'q17', 'w22']
    pats_2324 = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_fwd)
        y0 = (int(bits['w23'][i]), int(bits['w24'][i]))
        pats_2324[k0] = y0
    print(f"\n=== 3. recode(w23, w24) in-place (keys={len(pats_2324)}) ===", flush=True)
    for lbl, tgts in [
        ("w23_w24 K=5 [6,7,6,7,6]", [6, 7, 6, 7, 6]),
        ("w23_w24 K=5 [7,6,7,6,7]", [7, 6, 7, 6, 7]),
        ("w23_w24 K=6 [6,7,6,7,6,7]", [6, 7, 6, 7, 6, 7]),
        ("w23_w24 K=6 [7,6,7,6,7,6]", [7, 6, 7, 6, 7, 6]),
    ]:
        res = solve_inplace_sb(lbl, pats_2324, 6, 2, tgts, [6, 7], conf_limit=250000)
        if isinstance(res, dict):
            break

    # 4. END.digits (w23, w24, w25) directly onto [6=z, 7=w, 0=q21]!
    pats_232425 = {}
    for i in range(n_pts):
        k0 = tuple(int(bits[nm][i]) for nm in in_fwd)
        y0 = (int(bits['w23'][i]), int(bits['w24'][i]), int(bits['w25'][i]))
        pats_232425[k0] = y0
    print(f"\n=== 4. recode(w23, w24, w25) in-place (keys={len(pats_232425)}) ===", flush=True)
    for lbl, tgts in [
        ("w23_24_25 K=6 [6,7,6,7,6,0]", [6, 7, 6, 7, 6, 0]),
        ("w23_24_25 K=6 [6,7,0,6,7,0]", [6, 7, 0, 6, 7, 0]),
        ("w23_24_25 K=7 [6,7,6,7,6,7,0]", [6, 7, 6, 7, 6, 7, 0]),
    ]:
        res = solve_inplace_sb(lbl, pats_232425, 6, 2, tgts, [6, 7, 0], conf_limit=250000)
        if isinstance(res, dict):
            break

if __name__ == '__main__':
    main()
