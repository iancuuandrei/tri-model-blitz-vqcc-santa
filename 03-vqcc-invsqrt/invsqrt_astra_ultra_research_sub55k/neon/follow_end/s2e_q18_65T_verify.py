import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from prefix import solve as gf2_solve
import formulae as F
from logic import factors, evaluate
from core import Tape, ONE, K

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def load_care():
    cache = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\care95.npy")
    states = np.load(cache)
    names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
    return {nm: (states >> i) & 1 for i, nm in enumerate(names)}

def dedup(bits, in_names, out_name):
    seen = {}
    rows, ys = [], []
    for i in range(len(bits[out_name])):
        k = tuple(int(bits[nm][i]) for nm in in_names)
        v = int(bits[out_name][i])
        if k in seen:
            assert seen[k] == v
            continue
        seen[k] = v
        rows.append(k); ys.append(v)
    return np.array(rows, dtype=np.int64), np.array(ys, dtype=np.int64)

def min_quad_rank_with_terms(X, y, max_null=12):
    m, n = X.shape
    cols = [pack(np.ones(m, dtype=np.int64))] + [pack(X[:, j]) for j in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    cols += [pack(X[:, i] & X[:, j]) for i, j in pairs]
    basis = {}
    nulls = []
    for j, w in enumerate(cols):
        mask = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mask)
                break
            a, b = basis[p]
            w ^= a; mask ^= b
        else:
            nulls.append(mask)
    part = 0
    z = pack(y)
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None, None
        a, b = basis[p]
        part ^= b; z ^= a
    offset = 1 + n
    def symp_rank(sol):
        qm = sol >> offset
        rows = [0] * n
        mm = qm
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        return len(pivs) // 2
    best = (symp_rank(part), part)
    kn = min(len(nulls), max_null)
    for cm in range(1, 1 << kn):
        s = part
        for bi in range(kn):
            if (cm >> bi) & 1:
                s ^= nulls[bi]
        rk = symp_rank(s)
        if rk < best[0]:
            best = (rk, s)
    rk, sol = best
    terms = []
    if sol & 1: terms.append(())
    for j in range(n):
        if (sol >> (1 + j)) & 1: terms.append((j,))
    for idx, p_ij in enumerate(pairs):
        if (sol >> (offset + idx)) & 1: terms.append(p_ij)
    lin, prods = factors(terms)
    return rk, lin, prods

def extract_and_verify_q18_65T():
    bits = load_care()
    X, y = dedup(bits, F.q18["inputs"], "q18")
    m, n = X.shape  # 95 x 7: [q17, w20, w21, w22, w23, w24, w25]
    # q18 existing m0 and m1:
    # m0: [0, 1, 3, 5] & [4]
    # m1: [0, 1, 2, 4, 6, 7] & [5, 6]
    m0 = (X[:, 0] ^ X[:, 1] ^ X[:, 3] ^ X[:, 5]) & X[:, 4]
    m1 = (X[:, 0] ^ X[:, 1] ^ X[:, 2] ^ X[:, 4] ^ X[:, 6] ^ m0) & (X[:, 5] ^ X[:, 6])
    b = m0 ^ m1
    Xb = np.column_stack([X, b])  # cols 0..6 = inputs, col 7 = b
    Xb_aug = np.column_stack([np.ones(m, dtype=np.int64), Xb])

    # Check r_mk in [56, 184, 246, 334, 384, 462] (the even ones -> no constant 1!)
    left_idx = [0, 1, 3, 4, 5, 7]
    left_vec = np.bitwise_xor.reduce([Xb[:, j] for j in left_idx], axis=0)

    best_spec = None
    for r_mk in [56, 184, 246, 334, 384, 462]:
        r_idx = [j for j in range(8) if (r_mk >> (j + 1)) & 1]
        r_vec = np.bitwise_xor.reduce([Xb[:, j] for j in r_idx], axis=0)
        m2p = left_vec & r_vec
        a_new = m0 ^ m2p
        # cols: 0..6=inputs, 7=b(=m0^m1), 8=a_new(=m0^m2p)
        Xba = np.column_stack([Xb, a_new])
        rk, lin, prods = min_quad_rank_with_terms(Xba, y)
        # Check if all products have disjoint factors or non-empty A-B/B-A for evaluate()!
        ok_eval = all(bool(set(A) - set(B)) or bool(set(B) - set(A)) for A, B in prods)
        # Check no constant -1 in products (factors() only puts -1 in lin!)
        print(f"r_mk={r_mk:3d} (r_idx={r_idx}): rk={rk}, ok_eval={ok_eval}, lin={lin}, prods={prods}")
        if rk == 3 and ok_eval and best_spec is None:
            best_spec = (left_idx, r_idx, lin, prods)

    assert best_spec is not None
    left_idx, r_idx, lin, prods = best_spec
    print("\n=== VERIFYING SELECTED 6.5-T q18 IN REAL K.Sim ON ALL 95 CARE STATES (16 HMR SEEDS!) ===")
    # Build exact Tape circuit for restore18_hmr(c, xs, target) with 2 clean temps!
    def restore18_hmr(c, x, t):
        a, b_w = c.alloc(2)
        def term(xs_w, A, B, tgt=None, phase=None):
            if phase is None:
                evaluate(c, xs_w, A, B, lambda u, v: c.ccx(u, v, tgt))
            else:
                evaluate(c, xs_w, A, B, lambda u, v: c.cz(u, v, phase))
        m0_A, m0_B = [0, 1, 3, 5], [4]
        m1_A, m1_B = [0, 1, 2, 4, 6, 7], [5, 6]
        # 1. a = m0 (1.0 T)
        term(x, m0_A, m0_B, a)
        # 2. b_w = m1(x, a) (1.0 T)
        term(x + [a], m1_A, m1_B, b_w)
        # b_w = m0 ^ m1
        c.cx(a, b_w)
        # 3. a ^= m2'(x, b_w) (1.0 T) -> a holds m0 ^ m2'
        term(x + [b_w], left_idx, r_idx, a)
        # 4. Output products P1, P2, P3 into t (3.0 T)
        for A_p, B_p in prods:
            term(x + [b_w, a], A_p, B_p, t)
        for j in lin:
            if j < 0: c.x(t)
            else: c.cx((x + [b_w, a])[j], t)
        # 5. Uncompute a = m0 ^ m2'(x, b_w) via HMR (0.0 T!)
        p = c.hmr(a)
        term(x, m0_A, m0_B, phase=p)
        term(x + [b_w], left_idx, r_idx, phase=p)
        # 6. Uncompute b_w = m0 ^ m1(x, m0) via HMR + CANDC(m0) (0.5 T!)
        g = c.hmr(b_w)
        term(x, m0_A, m0_B, phase=g)
        evaluate(c, x, m0_A, m0_B, lambda u, v: c.cand_compute(u, v, a, g))
        term(x + [a], m1_A, m1_B, phase=g)
        evaluate(c, x, m0_A, m0_B, lambda u, v: c.cand_erase(u, v, a, g))
        c.free_([a, b_w])

    c = Tape(10)
    c.free = [8, 9]  # 2 clean temps!
    c.live = 8
    xs = list(range(7))
    tgt = 7
    restore18_hmr(c, xs, tgt)
    print(f"restore18_hmr expected Toffolis = {c.toffolis_exp()} (baseline restore18 = 7.0 T -> DELTA = {c.toffolis_exp() - 7.0:+.4f} T!!)")
    for seed in range(16):
        s = K.Sim(m, 10, seed=seed)
        for j in range(7):
            s.q[j] = X[:, j].astype(np.uint8)
        s.run(c.ops)
        assert np.array_equal(s.q[7], y.astype(np.uint8)), f"seed {seed} output mismatch!"
        for j in range(7):
            assert np.array_equal(s.q[j], X[:, j].astype(np.uint8)), f"seed {seed} input {j} corrupted!"
        assert not np.any(s.q[8:]), f"seed {seed} ancilla dirty!"
        assert not np.any(s.sign), f"seed {seed} sign error!"
    print("UNIT K.Sim PASSED 16/16 RANDOM HMR SEEDS ON ALL 95 CARE STATES (0 output err, 0 sign err, 0 ancilla err)!!")

if __name__ == "__main__":
    extract_and_verify_q18_65T()
