# SPDX-License-Identifier: Apache-2.0
"""Fast synthesis & exact structural analysis of:
  1. L=7 7+3 q>>3 on (A4[0..3], c1, c2) [6 vars, 67 care pts, BOTH sides, NO s!]
  2. L=7 7+2 g(s, A5) [6 vars, 64 rows w/ DC] and hi_A7 - 6 [4 vars -> 4 bits]
  3. L=6 6+3 g5(A5) [5 vars, 32 rows w/ DC, BOTH sides, NO s!]
  4. L=7 & L=6 RECOVER carry[1] = base(s, A_new, c0) ^ (~L_top & delta(s, A_new, c0)): how sparse is delta?!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from short_audit import formula
from verify_full_domain_taps import build_table, load_front_db
from logic import factors

def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v

def gf2_solve(basis, target, mask):
    piv = {}
    for i, v in enumerate(basis):
        x = v & mask; cm = 1 << i
        while x:
            b = x.bit_length() - 1
            if b not in piv: piv[b] = (x, cm); break
            px, pm = piv[b]; x ^= px; cm ^= pm
    x = target & mask; am = 0
    while x:
        b = x.bit_length() - 1
        if b not in piv: return None
        px, pm = piv[b]; x ^= px; am ^= pm
    return am

def check_deg2(inps, target, mask):
    n = len(inps)
    cols = [mask] + [v & mask for v in inps]
    names = [()] + [(i,) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            cols.append(inps[i] & inps[j] & mask)
            names.append((i, j))
    am = gf2_solve(cols, target, mask)
    if am is None: return None
    terms = [names[i] for i in range(len(cols)) if (am >> i) & 1]
    return factors(terms)

def synth_greedy_dag(inps, targets, mask, max_g=8, seed=0):
    """Exact 1-step & randomized beam XOR-AND DAG search for small multi-output functions with DC."""
    rng = np.random.default_rng(seed)
    n = len(inps)
    # Enumerate ALL linear combinations of inputs (for n <= 7: <= 128!)
    assert n <= 7
    def lin_pool(cur):
        k = len(cur)
        if k <= 9:
            out = []
            for m in range(1, 1 << k):
                v = 0
                for i in range(k):
                    if (m >> i) & 1: v ^= cur[i]
                out.append((m, v))
            return out
        return None

    # Check if all targets already in span:
    def unsolved(cur):
        return [t for t in targets if gf2_solve(cur, t, mask) is None]

    # Try exact BFS/DFS with pruning for tiny DAGs (depth/size <= 5) on n <= 6!
    cur = [mask] + [v & mask for v in inps]
    rem = unsolved(cur)
    if not rem: return []
    # Check 1-gate solvability for each target:
    for ti, t in enumerate(targets):
        # Find all L such that t is solvable with 1 AND gate (L & R):
        pool = lin_pool(cur)
        hits = []
        for mL, vL in pool:
            invL = mask ^ vL
            if invL == 0 or vL == 0: continue
            am = gf2_solve(cur, t, invL)
            if am is None: continue
            A = 0
            for i in range(len(cur)):
                if (am >> i) & 1: A ^= cur[i]
            bm = gf2_solve(cur, t ^ A, vL)
            if bm is not None:
                hits.append((mL, bm, am))
                break
        print(f"    target[{ti}]: 1-AND solvable? {len(hits) > 0}")
    return None

def main():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7_pos = (f_even7 >> 1) + 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127
    h = H7_pos[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)

    # 1. Check L=7 7+3 q>>3 on (A4[0..3], c1, c2) [6 bits, BOTH sides, NO s!]
    print("=== 1. L=7 7+3 q>>3 on (A4[0..3], c1, c2) [6 bits, BOTH SIDES, NO s!] ===")
    A4o = M >> 8; A4n = Mn >> 8
    c12 = (C >> 1) & 3
    q3 = C >> 3
    keys = np.concatenate([(A4o << 2) | c12, (A4n << 2) | c12])
    vals = np.concatenate([q3, q3])
    order = np.argsort(keys, kind="mergesort")
    assert not np.any((keys[order[1:]] == keys[order[:-1]]) & (vals[order[1:]] != vals[order[:-1]]))
    uk, idx = np.unique(keys, return_index=True)
    qu = vals[idx]
    care = (1 << len(uk)) - 1
    inps6 = [pack_bits(((uk >> b) & 1) != 0) for b in range(6)]  # c1, c2, a0, a1, a2, a3
    targs3 = [pack_bits(((qu >> b) & 1) != 0) for b in range(3)]
    print(f"  care={len(uk)}/64:")
    for b in range(3):
        d2 = check_deg2(inps6, targs3[b], care)
        print(f"  q3[{b}] deg<=2? {d2}")
    synth_greedy_dag(inps6, targs3, care)

    # Also check g4_even(A4) (16 rows, 4 vars a0..a3 -> 4-bit g4_even/2!)
    lo4 = np.full(16, 999); hi4 = np.full(16, -999)
    for Ac in (A4o, A4n):
        for av in range(16):
            m = (Ac == av)
            if np.any(m):
                lo4[av] = min(lo4[av], int(C[m].min())); hi4[av] = max(hi4[av], int(C[m].max()))
    print("  L=7 7+3 g4(A4)/2 (4 vars a0..a3 -> 4 bits!):")
    inps4 = [pack_bits(((np.arange(16) >> b) & 1) != 0) for b in range(4)]
    for bit in range(1, 5):
        m0 = np.array([all(((v >> bit) & 1) == 0 for v in range(hi4[i] - 7, lo4[i] + 1) if v % 2 == 0) for i in range(16)])
        m1 = np.array([all(((v >> bit) & 1) == 1 for v in range(hi4[i] - 7, lo4[i] + 1) if v % 2 == 0) for i in range(16)])
        d2 = check_deg2(inps4, pack_bits(m1), pack_bits(m0 | m1))
        print(f"    g4[{bit}] (care={int((m0|m1).sum()):2d}/16) deg<=2? {d2}")

    # 2. Check hi_A7 - 6 mod 16 (4 vars b3, b4, b5, b6 -> 4 outputs!)
    print("\n=== 2. L=7 hi_A7 - 6 mod 16 (4 vars b3, b4, b5, b6 -> 4 bits!) ===")
    av4 = np.arange(16)
    b3, b4, b5, b6 = (av4 & 1), ((av4 >> 1) & 1), ((av4 >> 2) & 1), ((av4 >> 3) & 1)
    hval = (av4 + (1 - (b4 ^ b6)) + 2 * (1 - (b5 ^ b6)) - 6) & 15
    care16 = (1 << 16) - 1
    for bit in range(4):
        yb = pack_bits(((hval >> bit) & 1) != 0)
        d2 = check_deg2(inps4, yb, care16)
        print(f"  H[{bit}] deg<=2? {d2}")

    # 3. Check L=7 RECOVER C[1] = base(s, A7_new, c0) ^ (~L_out[6] & delta(s, A7_new, c0))!
    print("\n=== 3. L=7 RECOVER C[1] DECOMPOSITION: base ^ (~L_out[6] & delta) ===")
    A7n = Mn >> 5
    c0 = C & 1; c1 = (C >> 1) & 1; l6 = (L_out >> 6) & 1
    k9 = (s << 8) | (A7n << 1) | c0
    n_tot = 0; n_dep_l6 = 0; n_both_l6 = 0
    for kv in range(512):
        m = (k9 == kv)
        if not np.any(m): continue
        n_tot += 1
        m0 = m & (l6 == 0); m1 = m & (l6 == 1)
        v0 = np.unique(c1[m0]) if np.any(m0) else []
        v1 = np.unique(c1[m1]) if np.any(m1) else []
        assert len(v0) <= 1 and len(v1) <= 1
        if len(v0) == 1 and len(v1) == 1:
            n_both_l6 += 1
            if v0[0] != v1[0]:
                n_dep_l6 += 1
    print(f"  L=7 (s, A7_new, c0): active={n_tot}/512, both_l6={n_both_l6}, actually_depends_on_L6={n_dep_l6}!!")

    # 4. Check L=6 6+3 g5(A5)/2 (5 vars a0..a4 -> 5 bits, BOTH SIDES, NO s!)
    t_all, sq, c3 = formula(0)
    H6 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db6 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p6 = np.unique(db6["p"].astype(np.int64))
    T6 = p6 >> 6; L6 = p6 & 63
    h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; T6n = T6 + q6
    M6 = np.where(T6 < 0, ~T6, T6); M6n = np.where(T6n < 0, ~T6n, T6n)
    A5o = M6 >> 8; A5n = M6n >> 8
    lo5 = np.full(32, 999); hi5 = np.full(32, -999)
    for Ac in (A5o, A5n):
        for av in range(32):
            m = (Ac == av)
            if np.any(m):
                lo5[av] = min(lo5[av], int(q6[m].min())); hi5[av] = max(hi5[av], int(q6[m].max()))
    print("\n=== 4. L=6 6+3 g5(A5)/2 (5 vars a0..a4 -> 5 bits, BOTH SIDES, NO s!) ===")
    inps5 = [pack_bits(((np.arange(32) >> b) & 1) != 0) for b in range(5)]
    for bit in range(1, 6):
        m0 = np.array([all(((v >> bit) & 1) == 0 for v in range(hi5[i] - 7, lo5[i] + 1) if v % 2 == 0) for i in range(32)])
        m1 = np.array([all(((v >> bit) & 1) == 1 for v in range(hi5[i] - 7, lo5[i] + 1) if v % 2 == 0) for i in range(32)])
        d2 = check_deg2(inps5, pack_bits(m1), pack_bits(m0 | m1))
        print(f"  g5[{bit}] (care={int((m0|m1).sum()):2d}/32) deg<=2? {d2}")

    # 5. Check L=6 hi_A8 - 11 mod 32!
    print("\n=== 5. L=6 hi_A8 - 11 mod 32 (5 vars b3..b7 -> 5 bits!) ===")
    av5 = np.arange(32)
    b3, b4, b5, b6, b7 = [(av5 >> i) & 1 for i in range(5)]
    h8 = (av5 + (1-(b4^b7)) + (1-(b5^b6)) + 2*(1-(b5^b7)) + 4*(1-(b6^b7)) - 11) & 31
    care32 = (1 << 32) - 1
    for bit in range(5):
        d2 = check_deg2(inps5, pack_bits(((h8 >> bit) & 1) != 0), care32)
        print(f"  H8[{bit}] deg<=2? {d2}")

if __name__ == "__main__":
    main()
