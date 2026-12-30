# SPDX-License-Identifier: Apache-2.0
"""Synthesize ultra-compact shared-AND circuits for:
  1. `m5_ex(A,B,D,E,F) -> (M_P[0..3], m_h)` (5 -> 5 bits!) using greedy/branch-and-bound multiplicative complexity search!
  2. `Q_rem(x2, x1, x0, mh)` for s14_full (b16=+2) -> 2 bits!
  3. `L = 6` POPULATE (5b + c0,c1 -> h[0..2]) AND `L = 6` RECOVER (6b + c0,L3..5 -> c1,h[0..2])!
  4. `L = 5` POPULATE (6b + c0,c1 -> h[0..3]) AND `L = 5` RECOVER (7b + s + c0,L3..4 -> c1,h[0..3])!
"""
from __future__ import annotations

import os, sys, random
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from prefix import solve as gf2_solve
from screen_front import norm_root_m7_full, div2_m7_from_D19, MAX_X
from screen_sandwich_3m import div1_f5_dm1


def bitvec_to_int(arr):
    v = 0
    for i, b in enumerate(arr):
        if b:
            v |= (1 << i)
    return v


def synth_shared_and(inputs_bits, targets_bits, care_mask=None, max_ands=12, n_restarts=40, seed=7):
    """Randomized Boyar-Peralta / greedy GF(2) shared-AND circuit synthesizer for multi-output Boolean functions!
    inputs_bits: list of ints (bitmasks of length N)
    targets_bits: list of ints (bitmasks of length N)
    care_mask: int bitmask of care rows (default all N bits = (1<<N)-1)
    Returns (gates, out_masks) where each gate is (L_mask, R_mask) over [1, x0..xn-1, g0..g_{k-1}].
    """
    N = max(x.bit_length() for x in inputs_bits + targets_bits)
    if care_mask is None:
        care_mask = (1 << N) - 1
    base_cols = [care_mask] + [x & care_mask for x in inputs_bits]
    targs = [t & care_mask for t in targets_bits]

    def can_solve(cols, t):
        return gf2_solve(cols, t)

    def remaining(cols):
        rem = []
        sols = {}
        for ti, t in enumerate(targs):
            s = can_solve(cols, t)
            if s is not None:
                sols[ti] = s
            else:
                rem.append(ti)
        return rem, sols

    def degree_dist(cols, t):
        # Quick heuristic: check if t is solvable by adding 1 product of two linear combos of cols!
        # Return 0 if already linear, 1 if 1 product suffices (via random probing / exact small check)
        if can_solve(cols, t) is not None:
            return 0
        return 1

    # Actually let's use exact pair-scoring for small basis (<= 14 cols) + random linear combos!
    rng = random.Random(seed)
    best = None

    for restart in range(n_restarts):
        cols = list(base_cols)
        gates = []
        rem, sols = remaining(cols)
        while rem and len(gates) < max_ands:
            if best is not None and len(gates) >= len(best[0]):
                break
            D = len(cols)
            # First check if ANY single remaining target can be solved in 1 AND (rank-1: L0 ^ (La & Lb))!
            # Sample candidate La masks (all basis vectors + pairwise XORs + random combos!)
            cands_a = [1 << j for j in range(1, D)]
            if D <= 12:
                for i in range(1, D):
                    for j in range(i + 1, D):
                        cands_a.append((1 << i) | (1 << j))
            for _ in range(120):
                m = rng.randrange(2, 1 << D)
                cands_a.append(m)
            # Deduplicate
            cands_a = list(dict.fromkeys(cands_a))
            rng.shuffle(cands_a)

            best_step = None  # (n_solved_now, score, lm, rm, val)
            for am in cands_a[:180]:
                # Evaluate A
                av = 0; m = am
                while m:
                    lsb = m & -m; av ^= cols[lsb.bit_length() - 1]; m ^= lsb
                if av == 0 or av == care_mask:
                    continue
                # Check if ANY remaining target t_idx can be written as linear(cols) ^ (av & linear(cols))!
                aug = cols + [av & c for c in cols]
                for ti in rem:
                    s = gf2_solve(aug, targs[ti])
                    if s is not None:
                        rm = (s >> D) & ((1 << D) - 1)
                        if rm <= 1:
                            continue
                        # Evaluate B
                        bv = 0; m2 = rm
                        while m2:
                            lsb = m2 & -m2; bv ^= cols[lsb.bit_length() - 1]; m2 ^= lsb
                        pv = av & bv
                        # Count how many remaining targets are solved by adding pv!
                        cols_new = cols + [pv]
                        rem2, _ = remaining(cols_new)
                        gain = len(rem) - len(rem2)
                        cand = (gain, 1000 - am.bit_count() - rm.bit_count(), am, rm, pv)
                        if best_step is None or cand[:2] > best_step[:2]:
                            best_step = cand
                        if gain >= 2:
                            break
                if best_step is not None and best_step[0] >= 2:
                    break

            if best_step is not None:
                _, _, am, rm, pv = best_step
                gates.append((am, rm))
                cols.append(pv)
                rem, sols = remaining(cols)
                continue

            # Otherwise no single AND finishes a target -> pick a product `av & bv` that MAXIMIZES
            # how many remaining targets become 1-AND-solvable (or reduces GF(2) distance / Hamming weight of residual)!
            # Fast heuristic: find a pair (am, rm) such that `cols + [av&bv]` minimizes min residual weight!
            # Even better: test products of existing basis/pairs AND check if 2nd step solves a target!
            best_p = None
            for _ in range(90):
                am = rng.randrange(2, 1 << D) if rng.random() < 0.7 else (1 << rng.randrange(1, D))
                rm = rng.randrange(2, 1 << D) if rng.random() < 0.7 else (1 << rng.randrange(1, D))
                if am == rm or (am ^ rm) == 1:
                    continue
                av = 0; m = am
                while m: lsb = m & -m; av ^= cols[lsb.bit_length() - 1]; m ^= lsb
                bv = 0; m = rm
                while m: lsb = m & -m; bv ^= cols[lsb.bit_length() - 1]; m ^= lsb
                pv = av & bv
                if pv == 0 or pv == care_mask:
                    continue
                # Quick check: does pv increase rank AND help solve any target in 1 more step?
                if gf2_solve(cols, pv) is not None:
                    continue
                cols2 = cols + [pv]
                # Probe 8 random A2 masks on first remaining target!
                hits = 0
                D2 = len(cols2)
                for _ in range(12):
                    a2 = rng.randrange(2, 1 << D2)
                    a2v = 0; m2 = a2
                    while m2: lsb = m2 & -m2; a2v ^= cols2[lsb.bit_length() - 1]; m2 ^= lsb
                    if a2v == 0 or a2v == care_mask: continue
                    aug2 = cols2 + [a2v & c for c in cols2]
                    for ti in rem:
                        if gf2_solve(aug2, targs[ti]) is not None:
                            hits += 1
                sc = (hits, rng.random())
                if best_p is None or sc > best_p[0]:
                    best_p = (sc, am, rm, pv)
            if best_p is None:
                break
            _, am, rm, pv = best_p
            gates.append((am, rm))
            cols.append(pv)
            rem, sols = remaining(cols)

        if not rem:
            if best is None or len(gates) < len(best[0]):
                best = (gates, sols)
                if len(gates) <= 5:
                    break
    return best


def verify_dag(inputs_bits, targets_bits, care_mask, gates, sols):
    cols = [care_mask] + [x & care_mask for x in inputs_bits]
    for am, rm in gates:
        av = 0; m = am
        while m: lsb = m & -m; av ^= cols[lsb.bit_length() - 1]; m ^= lsb
        bv = 0; m = rm
        while m: lsb = m & -m; bv ^= cols[lsb.bit_length() - 1]; m ^= lsb
        cols.append(av & bv)
    for ti, t in enumerate(targets_bits):
        out = 0; m = sols[ti]
        while m: lsb = m & -m; out ^= cols[lsb.bit_length() - 1]; m ^= lsb
        assert (out & care_mask) == (t & care_mask), f"Target {ti} mismatch!"


def main():
    # 1. Synthesize `Q_rem(x2, x1, x0, mh)` for s14_full (b16=+2) -> 2 bits!
    idx4 = np.arange(16, dtype=np.int64)
    x2 = (idx4 >> 3) & 1; x1 = (idx4 >> 2) & 1; x0 = (idx4 >> 1) & 1; mh = idx4 & 1
    q_s14 = (24 * x2 + 12 * x1 + 6 * x0 + 8 * mh + 2) >> 4
    in4 = [bitvec_to_int(x2), bitvec_to_int(x1), bitvec_to_int(x0), bitvec_to_int(mh)]
    t_q14 = [bitvec_to_int((q_s14 >> 0) & 1), bitvec_to_int((q_s14 >> 1) & 1)]
    res_q = synth_shared_and(in4, t_q14, (1 << 16) - 1, max_ands=6, n_restarts=60, seed=1)
    if res_q:
        verify_dag(in4, t_q14, (1 << 16) - 1, *res_q)
        print(f"SYNTH Q_rem(s14_full, b16=+2) [4b -> 2b]: {len(res_q[0])} ANDs!!", flush=True)

    # 2. Synthesize `m5_ex(A, B, D, E, F) -> (M_P[0..3], m_h)` (5 -> 5 bits)!
    b5 = np.arange(32, dtype=np.int64)
    A = (b5 >> 4) & 1; Bb = (b5 >> 3) & 1; D = (b5 >> 2) & 1; E = (b5 >> 1) & 1; F = b5 & 1
    m5_ex = np.minimum(17, np.rint(20.0 * (((b5 + 0.5) / 32.0)**3)).astype(np.int64))
    in5 = [bitvec_to_int(A), bitvec_to_int(Bb), bitvec_to_int(D), bitvec_to_int(E), bitvec_to_int(F)]
    t_m5 = [bitvec_to_int((m5_ex >> j) & 1) for j in range(5)]  # bit 0 = m_h, bits 1..4 = M_P[0..3]!
    res_m5 = synth_shared_and(in5, t_m5, (1 << 32) - 1, max_ands=12, n_restarts=80, seed=2)
    if res_m5:
        verify_dag(in5, t_m5, (1 << 32) - 1, *res_m5)
        print(f"SYNTH m5_ex [5b -> 5b (M_P+m_h)]: {len(res_m5[0])} ANDs!!", flush=True)
    # Also MP_ex alone (5b -> 4b)!
    MP_ex = np.minimum(8, np.rint(10.0 * (((b5 + 0.5) / 32.0)**3)).astype(np.int64))
    t_mp = [bitvec_to_int((MP_ex >> j) & 1) for j in range(4)]
    res_mp = synth_shared_and(in5, t_mp, (1 << 32) - 1, max_ands=10, n_restarts=80, seed=3)
    if res_mp:
        verify_dag(in5, t_mp, (1 << 32) - 1, *res_mp)
        print(f"SYNTH MP_ex [5b -> 4b]: {len(res_mp[0])} ANDs!!", flush=True)

    # 3. Synthesize L=6 POPULATE (kb=5 + c0, c1 -> h[0..2], care set on ALL 447,461 P!)
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, q, dl = norm_root_m7_full(x)
    D_v = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D_v, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P_uniq = np.unique(P)

    for L in (6, 5):
        B = 19 - L; half = 1 << (B - 1); t = np.arange(-half, half, dtype=np.int64)
        zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        q16 = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i + j <= 15: q16 += 3 * (1 << (15 - i - j)) * (1 - (zb(i) ^ zb(j)))
        q16 -= q16[half]
        sgn = 1 - 2 * (t < 0).astype(np.int64); mag = np.where(t < 0, ~t, t)
        bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
        hP = (q16 + sgn * m5_ex[bin5] * 8 + 2) >> 4
        T_old = P_uniq >> L; L_in = P_uniq & ((1 << L) - 1)
        A_sum = L_in + hP[T_old + half]
        C_val = A_sum >> L; T_new = T_old + C_val
        mag_o = np.where(T_old < 0, ~T_old, T_old); mag_n = np.where(T_new < 0, ~T_new, T_new)
        c_lo = C_val & 3; h_true = C_val >> 2

        kb = 5 if L == 6 else 6
        nb_h = 3 if L == 6 else 4
        sh = (B - 1) - kb
        keys_all = np.concatenate([((mag_o >> sh) << 2) | c_lo, ((mag_n >> sh) << 2) | c_lo])
        vals_all = np.concatenate([h_true, h_true])
        # Build deduplicated care table!
        mp = {}
        for kk, vv in zip(keys_all.tolist(), vals_all.tolist()):
            assert kk not in mp or mp[kk] == vv
            mp[kk] = vv
        u_keys = sorted(mp.keys())
        n_rows = len(u_keys)
        u_vals = [mp[kk] for kk in u_keys]
        n_in = kb + 2
        in_pop = [bitvec_to_int([(kk >> j) & 1 for kk in u_keys]) for j in range(n_in)]
        t_pop = [bitvec_to_int([(vv >> j) & 1 for vv in u_vals]) for j in range(nb_h)]
        cm = (1 << n_rows) - 1
        res_p = synth_shared_and(in_pop, t_pop, cm, max_ands=14, n_restarts=50, seed=10 + L)
        if res_p:
            verify_dag(in_pop, t_pop, cm, *res_p)
            print(f"SYNTH L={L} POPULATE ({n_in}b -> {nb_h}b, {n_rows} care rows): {len(res_p[0])} ANDs!!", flush=True)
        else:
            print(f"SYNTH L={L} POPULATE ({n_in}b -> {nb_h}b, {n_rows} care rows): >14 ANDs", flush=True)


if __name__ == "__main__":
    main()
