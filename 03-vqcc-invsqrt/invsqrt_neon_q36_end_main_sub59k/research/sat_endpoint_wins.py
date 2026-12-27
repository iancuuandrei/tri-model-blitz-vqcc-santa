# SPDX-License-Identifier: Apache-2.0
"""Bounded-conflict SAT sweep for lower-cost w23, q19, q18, w22 circuits."""
import time
import numpy as np
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate
import formulae as F

def build_care_sets():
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
    out = {}
    for name in ['w23', 'q19', 'q18', 'w22', 'w24b', 'q20']:
        spec = getattr(F, name)
        in_names = spec['inputs']
        tgt = 'w24' if name == 'w24b' else name
        pats = {}
        cols = [bits[k] for k in in_names]
        ys = bits[tgt]
        for idx in range(len(v)):
            key = tuple(int(c[idx]) for c in cols)
            val = (int(ys[idx]),)
            if key in pats:
                assert pats[key] == val
            else:
                pats[key] = val
        out[name] = (len(in_names), in_names, pats)
    return out

def try_solve(label, pats, n, k, allowed, forbid_out=(), conf_limit=200000, seed=1):
    import random
    t0 = time.time()
    rnd = random.Random(seed)
    keys = list(pats)
    rnd.shuffle(keys)
    base, coef, row_clauses = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
    for g_idx in forbid_out:
        base.append([-coef[('o', 0, 1 + n + g_idx)]])
    # Also forbid direct constant or allow it? Already allowed in encode.
    used = set()
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(32, len(keys))]:
            s.append_formula(row_clauses(p, pats[p]))
            used.add(p)
        rem_conf = conf_limit
        while True:
            s.conf_budget(rem_conf)
            res = s.solve_limited()
            dt = time.time() - t0
            if res is None:
                print(f"{label:28s}: TIMEOUT ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return None
            if not res:
                print(f"{label:28s}: UNSAT   ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                return False
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract(mdl, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(prog, n, p) != pats[p]]
            if not bad:
                print(f"{label:28s}: *** SAT *** ({dt:.2f}s, rows={len(used)}/{len(keys)})", flush=True)
                print("   PROG:", prog, flush=True)
                return prog
            for p in bad[:12]:
                s.append_formula(row_clauses(p, pats[p]))
                used.add(p)

def main():
    cs = build_care_sets()
    for name, (n, ins, pats) in cs.items():
        print(f"{name}: n={n}, care_keys={len(pats)}/{1<<n}, inputs={ins}", flush=True)

    tests = [
        # 1. w23 (currently 5.0T in endpoint, 4.0T in BM_HEAD)
        ("w23_k3_free (3T)", "w23", 3, {0:set(), 1:{0}, 2:{0,1}}, (), 150000),
        ("w23_k4_1hid (4.0T!)", "w23", 4, {0:set(), 1:{0}, 2:{0}, 3:{0}}, (), 200000),
        ("w23_k4_chain (4.5T!)", "w23", 4, {0:set(), 1:{0}, 2:{1}, 3:{1}}, (0,), 250000),

        # 2. q19 (currently 5.0T in endpoint)
        ("q19_k3_free (3T)", "q19", 3, {0:set(), 1:{0}, 2:{0,1}}, (), 150000),
        ("q19_k4_1hid (4.0T!)", "q19", 4, {0:set(), 1:{0}, 2:{0}, 3:{0}}, (), 200000),
        ("q19_k4_chain (4.5T!)", "q19", 4, {0:set(), 1:{0}, 2:{1}, 3:{1}}, (0,), 250000),

        # 3. q18 (currently 7.0T in endpoint with 2 free wires)
        ("q18_k5_2hid (5.0T!)", "q18", 5, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1}, 4:{0,1}}, (), 150000),
        ("q18_k5_chain (5.5T!)", "q18", 5, {0:set(), 1:{0}, 2:{1}, 3:{1,2}, 4:{1,2}}, (0,), 200000),
        ("q18_k6_2hid (6.0T!)", "q18", 6, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1}, 4:{0,1}, 5:{0,1}}, (), 250000),
        ("q18_k6_chain (6.5T!)", "q18", 6, {0:set(), 1:{0}, 2:{1}, 3:{1,2}, 4:{1,2}, 5:{1,2}}, (0,), 300000),

        # 4. w22 (currently 6.5T in BM with 2 free wires)
        ("w22_k5_2hid (5.0T!)", "w22", 5, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1}, 4:{0,1}}, (), 150000),
        ("w22_k6_2hid (6.0T!)", "w22", 6, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1}, 4:{0,1}, 5:{0,1}}, (), 250000),
        ("w22_k6_chain (6.5T check)", "w22", 6, {0:set(), 1:{0}, 2:{1}, 3:{1,2}, 4:{1,2}, 5:{1,2}}, (0,), 200000),
    ]
    for label, name, k, allowed, forbid_out, lim in tests:
        n, _, pats = cs[name]
        try_solve(label, pats, n, k, allowed, forbid_out=forbid_out, conf_limit=lim)

if __name__ == '__main__':
    main()
