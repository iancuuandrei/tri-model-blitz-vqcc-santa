# SPDX-License-Identifier: Apache-2.0
"""Test ALL forward orders for (w23, w24, w25) and ALL 6 reverse orders for (q18, q19, q20)
with full available signal sets (including q15, q16, q17, w20, w21, w22)!"""
import time, numpy as np
from pysat.solvers import Solver
from minand_struct import encode, extract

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

def sat_min_and(bits, n_pts, label, ins, tgt_nm, ks=(1,2,3,4,5), conf=120000):
    pats = {}
    bad = 0
    for i in range(n_pts):
        k0 = tuple(int(bits[x][i]) for x in ins)
        y0 = (int(bits[tgt_nm][i]),)
        if k0 in pats:
            if pats[k0] != y0: bad += 1
        else: pats[k0] = y0
    if bad:
        print(f"{label:42s}: COLLISIONS={bad}")
        return None
    print(f"{label:42s}: DET n={len(ins)}, keys={len(pats)}/{1<<len(ins)}", flush=True)
    for k in ks:
        t0 = time.time()
        base, coef, rc = encode(pats, len(ins), 1, k, ret_rows=True)
        with Solver(name='cadical195', bootstrap_with=base) as s:
            for pk, pv in pats.items(): s.append_formula(rc(pk, pv))
            s.conf_budget(conf)
            res = s.solve_limited()
            st = 'SAT' if res is True else ('UNSAT' if res is False else 'TIMEOUT')
            print(f"   k={k}: {st} ({time.time()-t0:.2f}s)", flush=True)
            if res is True:
                mdl = set(l for l in s.get_model() if l > 0)
                prog = extract(mdl, coef, len(ins), 1, k)
                print(f"   PROG: {prog}", flush=True)
                return k, prog
    return None

def main():
    bits, n_pts = build_bits()
    print("=== FORWARD RECODE ALTERNATIVES ===")
    # Can w24 be computed FIRST (before w23), and then w23 from (q21..q17, w22, w24)?
    sat_min_and(bits, n_pts, "w24(q21,q20,q19,q18,q17,w22)", ['q21','q20','q19','q18','q17','w22'], 'w24', (2,3,4))
    sat_min_and(bits, n_pts, "w23(q21,q20,q19,q18,q17,w22,w24)", ['q21','q20','q19','q18','q17','w22','w24'], 'w23', (2,3,4))
    sat_min_and(bits, n_pts, "w23(q21,q20,q19,q18,q17,w22,w24,w25)", ['q21','q20','q19','q18','q17','w22','w24','w25'], 'w23', (2,3))
    # What if w25 is computed FIRST? (need q21^w25 = 1 ^ (q20 & w24) -> wait w25 depends on q21,q20,q19,q18,q17,w22!)
    sat_min_and(bits, n_pts, "w25(q21,q20,q19,q18,q17,w22)", ['q21','q20','q19','q18','q17','w22'], 'w25', (1,2,3))
    # What if we also allow w21 in w23 or w24?! (w21 IS LIVE in recode!!)
    sat_min_and(bits, n_pts, "w23(q21,q20,q19,q18,q17,w22,w21)", ['q21','q20','q19','q18','q17','w22','w21'], 'w23', (2,3))
    sat_min_and(bits, n_pts, "w24(q21,q20,q19,q18,w22,w21)", ['q21','q20','q19','q18','w22','w21'], 'w24', (1,2,3))

    print("\n=== REVERSE RESTORE ALTERNATIVES (ALL ORDERS + w20,w21,q17,q16,q15!) ===")
    # First check: which of q18, q19, q20 can be restored FIRST from (q17, w20..w25)?
    # We already know q18 = 6 ANDs (7T), q20 > 3 ANDs. What about q19 FIRST?!
    sat_min_and(bits, n_pts, "FIRST q19(q17,w20,w21,w22,w23,w24,w25)", ['q17','w20','w21','w22','w23','w24','w25'], 'q19', (2,3,4,5))
    sat_min_and(bits, n_pts, "FIRST q20(q17,w20,w21,w22,w23,w24,w25)", ['q17','w20','w21','w22','w23','w24','w25'], 'q20', (4,5))
    # What if q19 is restored FIRST, then q20 from (q19, w21..w25) or (q19, w22..w25)?
    sat_min_and(bits, n_pts, "q20(q19,w22,w23,w24,w25)", ['q19','w22','w23','w24','w25'], 'q20', (1,2,3))
    sat_min_and(bits, n_pts, "q20(q19,w21,w22,w23,w24,w25)", ['q19','w21','w22','w23','w24','w25'], 'q20', (1,2,3))
    sat_min_and(bits, n_pts, "q20(q19,q17,w20,w21,w22,w23,w24,w25)", ['q19','q17','w20','w21','w22','w23','w24','w25'], 'q20', (2,3))
    # What if q20 AND q21 are restored FIRST, then q19 from (q21,q20,q17,w20..w24)?
    sat_min_and(bits, n_pts, "q19(q21,q20,q17,w20,w21,w22,w23,w24)", ['q21','q20','q17','w20','w21','w22','w23','w24'], 'q19', (2,3,4))
    sat_min_and(bits, n_pts, "q19(q21,q20,w20,w21,w22,w23,w24)", ['q21','q20','w20','w21','w22','w23','w24'], 'q19', (2,3,4))
    # And q18 LAST from (q21,q20,q19,q17,w20,w21,w22,w23) or smaller!
    sat_min_and(bits, n_pts, "q18(q21,q20,q19,q17,w22,w23,w24)", ['q21','q20','q19','q17','w22','w23','w24'], 'q18', (1,2,3,4))
    sat_min_and(bits, n_pts, "q18(q21,q20,q19,q17,w20,w21,w22,w23)", ['q21','q20','q19','q17','w20','w21','w22','w23'], 'q18', (1,2,3,4))
    # Also check: can q18 use q16 or w19?! (q16, q15, w19 ARE ALL LIVE in restore()!!)
    sat_min_and(bits, n_pts, "q18(q16,q17,w20,w21,w22,w23,w24,w25)", ['q16','q17','w20','w21','w22','w23','w24','w25'], 'q18', (3,4,5))

if __name__ == '__main__':
    main()
