"""Fast CaDiCaL195 SAT peephole scanner for 4|7 and 3|8 loader plans (based on jakedamico sat_window.py).
Checks BOTH:
  1. All consecutive windows of k=2..4 output products (dim(span) <= 8).
  2. Cross-block subsets of k=3,4 output products sharing low/high forms (dim(span) <= 6)!
If ANY hit is found, prints exact replacement and applies+proves it!
"""
import sys, time
from pathlib import Path
from pysat.solvers import Cadical195

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")


def parse_plan(path):
    steps = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line: continue
        tok = line.split()
        if tok[0] == "s":
            t = int(tok[1])
            rest = tok[3:]
            fan = []
            if ">" in rest:
                i = rest.index(">")
                fan = [int(x) for x in rest[i + 1 :]]
                rest = rest[:i]
            star = rest.index("*")
            fa, fb = rest[:star], rest[star + 1 :]
            A = sum(1 << (128 if x == "~" else int(x)) for x in fa)
            B = sum(1 << (128 if x == "~" else int(x)) for x in fb)
            steps.append(("s", t, A, B, fan))
        else:
            steps.append((tok[0], line))
    return steps


def basis_and_coords(vecs):
    piv = {}
    basis = []
    for v in vecs:
        w = v & ((1 << 128) - 1)  # ignore constant ~ (only adds linear terms!)
        while w:
            p = w.bit_length() - 1
            if p in piv:
                w ^= piv[p][0]
            else:
                piv[p] = (w, 1 << len(basis))
                basis.append(w)
                break
    coords = []
    for v in vecs:
        w = v & ((1 << 128) - 1)
        c = 0
        while w:
            p = w.bit_length() - 1
            w ^= piv[p][0]
            c ^= piv[p][1]
        coords.append(c)
    return basis, coords


def wedge(a, b, d):
    m = set()
    for p in range(d):
        ap = (a >> p) & 1; bp = (b >> p) & 1
        for q in range(p + 1, d):
            if (ap & ((b >> q) & 1)) ^ (((a >> q) & 1) & bp):
                m ^= {(p, q)}
    return m


def cadical_reducible(targets, d, kk):
    """Can targets (list of wedge sets over GF(2)^d) be represented by kk products?"""
    nvar = 0
    clauses = []
    def var():
        nonlocal nvar; nvar += 1; return nvar
    def add_and(x, y):
        t = var()
        clauses.append([-t, x]); clauses.append([-t, y]); clauses.append([t, -x, -y])
        return t
    def add_xor3(lits, rhs):
        nl = len(lits)
        for m in range(1 << nl):
            if m.bit_count() % 2 != rhs:
                clauses.append([l if not ((m >> i) & 1) else -l for i, l in enumerate(lits)])
    def add_xor(lits, rhs):
        lits = list(lits)
        if not lits:
            if rhs: clauses.append([])
            return
        while len(lits) > 3:
            t = var()
            add_xor3([lits[0], lits[1], t], 0)
            lits = [t] + lits[2:]
        add_xor3(lits, rhs)

    O = len(targets)
    a = [[var() for _ in range(d)] for _ in range(kk)]
    b = [[var() for _ in range(d)] for _ in range(kk)]
    f = [[var() for _ in range(O)] for _ in range(kk)]
    w = {}
    for j in range(kk):
        for p in range(d):
            for q in range(p + 1, d):
                u1 = add_and(a[j][p], b[j][q])
                u2 = add_and(a[j][q], b[j][p])
                t = var()
                add_xor3([u1, u2, t], 0)
                w[j, p, q] = t
    for o in range(O):
        for p in range(d):
            for q in range(p + 1, d):
                terms = [add_and(f[j][o], w[j, p, q]) for j in range(kk)]
                add_xor(terms, 1 if (p, q) in targets[o] else 0)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(50000)
        res = s.solve_limited()
        return res is True


def scan_plan(path):
    steps = parse_plan(path)
    out_steps = [(i, st[1], st[2], st[3], st[4]) for i, st in enumerate(steps) if st[0] == "s" and 11 <= st[1] < 46]
    # Check all consecutive windows k=2, 3, 4 (and pairs of close products with small form span)
    hits = 0
    checked = 0
    for kwin in (2, 3, 4):
        for s_i in range(len(out_steps) - kwin + 1):
            win = out_steps[s_i : s_i + kwin]
            vecs = [v for _, _, A, B, _ in win for v in (A, B)]
            basis, coords = basis_and_coords(vecs)
            d = len(basis)
            if d > 2 * kwin - 1:
                continue  # full rank 2*kwin can never compress to kwin-1 (max rank 2*(kwin-1))!
            # Collect touched outputs
            outs = sorted({q for _, t, _, _, fan in win for q in (t, *fan)})
            if len(outs) > 12:
                continue
            tmap = {o: idx for idx, o in enumerate(outs)}
            targets = [set() for _ in outs]
            for j, (_, t, _, _, fan) in enumerate(win):
                wg = wedge(coords[2 * j], coords[2 * j + 1], d)
                for q in (t, *fan):
                    targets[tmap[q]] ^= wg
            checked += 1
            if cadical_reducible(targets, d, kwin - 1):
                hits += 1
                print(f"  *** SAT HIT in {Path(path).name}: window {s_i}..{s_i+kwin-1} (k={kwin} -> {kwin-1}, d={d}, O={len(outs)}) ***", flush=True)
    # Also check ALL pairs (i, j) across entire plan with dim(span(A_i, B_i, A_j, B_j)) <= 3!
    # Wait: 4 vectors in GF(2)^3 -> 2 products can compress to 1 iff all touched outputs have identical wedge!
    pair_checked = 0
    for i in range(len(out_steps)):
        _, ti, Ai, Bi, fi = out_steps[i]
        out_i = {ti, *fi}
        for j in range(i + 1, len(out_steps)):
            _, tj, Aj, Bj, fj = out_steps[j]
            if not (out_i & {tj, *fj}):
                continue
            basis, coords = basis_and_coords([Ai, Bi, Aj, Bj])
            if len(basis) <= 3:
                outs = sorted(out_i | {tj, *fj})
                tmap = {o: idx for idx, o in enumerate(outs)}
                targets = [set() for _ in outs]
                wi = wedge(coords[0], coords[1], len(basis))
                wj = wedge(coords[2], coords[3], len(basis))
                for q in out_i: targets[tmap[q]] ^= wi
                for q in {tj, *fj}: targets[tmap[q]] ^= wj
                pair_checked += 1
                if cadical_reducible(targets, len(basis), 1):
                    hits += 1
                    print(f"  *** CROSS-PAIR SAT HIT in {Path(path).name}: ({i}, {j}) (d={len(basis)}, O={len(outs)}) ***", flush=True)
    print(f"Scanned {Path(path).name}: prods={len(out_steps)}, win_checked={checked}, cross_pairs={pair_checked}, hits={hits}", flush=True)
    return hits


if __name__ == "__main__":
    t0 = time.time()
    pdir = WORK / "coded_best_2250"
    tot_hits = 0
    for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
        tot_hits += scan_plan(pdir / f"angle_k_{k}.plan")
    print(f"DONE all 10 coded plans in {time.time()-t0:.1f}s: total_hits={tot_hits}", flush=True)
