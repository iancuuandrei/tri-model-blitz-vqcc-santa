# SPDX-License-Identifier: Apache-2.0
"""1. Summarize all 11 verified curves in verified_3133452_curves.json.
2. Optimize SCALE hi classifier rank on j6_1, j6_2s, j6_1_j17 fronts (can front drop below 798.0 T?!).
3. Test NEW ultra-clean P-integer (even-in-U, ZERO cap circuit needed!) 4qP cubics,
   partial-h (nh=3 -> ONLY ONE maj gate!), and Track 0 (unchanged p0.npy) replacements!
"""
import os, sys, json, time, random
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
import test_tapered_a0 as A0
from short_parity import lp, apply, objective, N, S
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc, eval_relaxed_lp
from screen_v3_comprehensive import div1_param
from centre_bound import bits as cb_bits
from prefix import solve as gf2_solve
from logic import factors
from class_opt import one_product
from verify_full_domain_taps import load_front_db, check_backend_scale, batches, SPECS, SN0, BASE_CFG

def summarize_v2():
    print("=== 11 FULL-DOMAIN VERIFIED CURVES (from verified_3133452_curves.json) ===")
    d = json.loads((HERE / "verified_3133452_curves.json").read_text())
    for r in d:
        m = r["meta"]
        print(f"  {r['name']:32s} | L={m['L']} B={m['B']} sq=({m['sq_int_pairs']:2d},{m['sq_half_pairs']}) | "
              f"M={r['physical_margin']:10,d} | ph={r['phase']:7.3f} | BUD={r['budget_P_to_U_for_58k']:6.2f} | "
              f"ctot<={m['max_ctot']:2d} hi<={m['max_high_4bit']:2d} fold={m['min_fold_bits_for_high']} | "
              f"flips={m['sign_flips']} sep={m['min_interval_sep']}>{m['required_sep_gt']} | ratio={r['max_error_ratio']:.4f}")

def optimize_front_scale_rank():
    print("\n=== FRONT-END SCALE HI CLASSIFIER RANK OPTIMIZATION (random low-dim factor search) ===")
    xs255 = np.arange(1, 256, dtype=np.int64)
    k255, n255, q255, dr255 = FD.norm_root_full_m(xs255, 6, small_n=SN0)
    results = {}
    for mode, (j6, j7, tm), base_d1 in [
        ("j6_1",     ("1",  "s", "adapt"),     370.5),
        ("j6_2s",    ("2s", "s", "adapt"),     370.5),
        ("j6_1_j17", ("1",  "s", "adapt_j17"), 373.5),
    ]:
        s1, _, _ = div1_param(q255, dr255, j6, j7, tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, _ = A0.tapered_odd_div(q255, D, 6, K=11, rows=19, F=1)
        p255 = -(z2[1] << 19)
        for jj in range(2, 21): p255 += (1 - z2[jj]) << (20 - jj)
        p255 ^= np.where(k255 <= 7, 0, k255 - 7)
        cols = [(w >> b) & 1 for w, nb in [(p255, 20), (q255, 6)] for b in range(nb)]
        n = len(cols)
        basis = [cb_bits(x) for x in cols]
        rhs = cb_bits(k255 >= 8)
        lo_res = one_product([x[:63] for x in cols], (k255[:63] == 9).astype(int))
        lo_rk = len(factors(lo_res[1])[1]) if lo_res else 99
        # First try unrestricted full degree-2 solve (exact baseline, like test_div1_j6_1_gates.py):
        from centre_bound import combinations
        all_terms = [()] + [(i,) for i in range(n)] + list(combinations(range(n), 2))
        all_arr = [(1 << 255) - 1] + basis + [basis[i] & basis[j] for i, j in combinations(range(n), 2)]
        s0 = gf2_solve(all_arr, rhs)
        assert s0 is not None
        t0_terms = [tm for i, tm in enumerate(all_terms) if (s0 >> i) & 1]
        best = dict(rank=len(factors(t0_terms)[1]), dim=n, trial=-1, terms=t0_terms)
        rng = random.Random(2026)
        for dim in (8, 9, 10):
            if best["rank"] <= dim:
                continue
            for z in range(1500):
                m = [rng.getrandbits(n) for _ in range(dim)]
                Ls = [[i for i in range(n) if (w >> i) & 1] for w in m]
                left = []
                for block in Ls:
                    bb = 0
                    for i in block: bb ^= basis[i]
                    left.append(bb)
                s = gf2_solve([(1 << 255) - 1] + basis + [x & y for x in left for y in basis], rhs)
                if s is None: continue
                terms = set()
                if s & 1: terms.add(())
                for i in range(n):
                    if (s >> (1 + i)) & 1: terms.add((i,))
                for a_i, b_l in enumerate(Ls):
                    for i in range(n):
                        if (s >> (1 + n + n * a_i + i)) & 1:
                            for pp in b_l: terms ^= {tuple(sorted({i, pp}))}
                terms = sorted(terms)
                rk = len(factors(terms)[1])
                if rk < best["rank"]:
                    best = dict(rank=rk, dim=dim, trial=z, terms=terms)
                    break
        # Note: in test_div1_j6_1_gates.py, rank 9 gave SCALE = 16.0 T, total = 798.0 T (for base_d1=370.5)
        front_tot = (798.0 + (base_d1 - 370.5)) + (best["rank"] - 9)
        print(f"  {mode:10s}: best hi rank = {best['rank']} (lo={lo_rk}, found at dim={best['dim']}, trial={best['trial']}) -> est U5 front = {front_tot:.2f} T!", flush=True)
        results[mode] = dict(hi=best, lo_terms=lo_res[1], front_tot=front_tot)
    (HERE / "front_scale_ranks.json").write_text(json.dumps(results, indent=2) + "\n")
    return results

def folded_square_partial_h(Z, B, shift_out, nh_keep, max_i=7):
    """Folded square keeping all int pairs (i+j <= 15, i <= max_i) and ONLY the first `nh_keep` half-bits
    (i+j == 16, sorted by i ascending, i <= max_i)!"""
    top_exp = 2 * B + 2 - shift_out
    const_exact = ((1 << B) - 1) ** 2 / float(1 << shift_out)
    int_sum = np.zeros_like(Z[1])
    h_terms = []
    dropped_mean = 0.0
    ni = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            sh = top_exp - i - j
            if i <= max_i and sh >= 0:
                int_sum += (Z[i] ^ Z[j]) << sh
                ni += 1
            elif i <= max_i and sh == -1:
                h_terms.append((i, j))
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    kept_h = h_terms[:nh_keep]
    dropped_h = h_terms[nh_keep:]
    dropped_mean += 0.25 * len(dropped_h)
    half_sum = np.zeros_like(Z[1])
    for i, j in kept_h:
        half_sum += (Z[i] ^ Z[j])
    nh = len(kept_h)
    c0 = const_exact - dropped_mean + (0.25 if nh > 0 else 0.0)
    return int(round(c0)) - int_sum - (half_sum >> 1), ni, nh, kept_h

def eval_new_cubic(Z, name):
    """Zero-LUT algebraic cubics including EVEN-in-U (P-integer, auto-capped <= 30 in P!) and centered 4q!"""
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5; p45 = m4 & m5
    W = 16 * m3 + 8 * m4 + 4 * m5 + 2 * m6 + m7
    p = 2 * p34 + p35

    if name == "4qP_2and_nocap":
        # EVEN-in-U (c3 = 2 * c3_P), ZERO half-bit in B, ONLY 2 inner ANDs (p34, p35),
        # AUTOMATICALLY <= 30 in P (<= 60 in U) at T=8128 -> ZERO CAP CIRCUIT NEEDED!!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2 * m3 + m4 + p34,
               np.where(q == 2, 4 + 4 * m3 + 2 * m4 + m5 + p34 + p35,
                                13 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + p34 + p35)))
        return 2 * sgn * magP

    if name == "4qP_2and_v2":
        # Slightly better q=1 (1+m3+m4+p34 -> 1..4) and q=3 (13+9*m3+4*m4+2*m5+m6+p34 <= 30 auto!)
        # Wait: at m3=m4=m5=m6=1: 13 + 9 + 4 + 2 + 1 + 1 = 30! AUTO-CAPPED <= 30!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 1 + 2 * m3 + m4,
               np.where(q == 2, 4 + 4 * m3 + 2 * m4 + m5 + p34 + p35,
                                13 + 9 * m3 + 4 * m4 + 2 * m5 + m6 + p34)))
        return 2 * sgn * magP

    if name == "4qP_1and_nocap":
        # ONLY 1 INNER AND (p34 = m3&m4)!! EVEN-in-U! AUTO-CAPPED <= 30 in P!!
        # q=0: 0
        # q=1: 2*m3 + m4 + p34 (range 0..4)
        # q=2: 4 + 4*m3 + 2*m4 + m5 + m6 + p34 (range 4..13)
        # q=3: 13 + 9*m3 + 4*m4 + 2*m5 + m6 + p34 (range 13..30!)
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2 * m3 + m4 + p34,
               np.where(q == 2, 4 + 4 * m3 + 2 * m4 + m5 + m6 + p34,
                                13 + 9 * m3 + 4 * m4 + 2 * m5 + m6 + p34)))
        return 2 * sgn * magP

    if name == "4qP_lin_nocap":
        # ZERO INNER ANDs!! EVEN-in-U! AUTO-CAPPED <= 30 in P!!
        magP = np.where(q == 0, 0,
               np.where(q == 1, 2 * m3 + m4 + m5,
               np.where(q == 2, 4 + 5 * m3 + 2 * m4 + m5 + m6,
                                13 + 10 * m3 + 4 * m4 + 2 * m5 + m6)))
        return 2 * sgn * magP

    if name == "4q_2and_centered":
        # Centered 4q_2and (+1 on q=1,2,3 magnitude -> reduces negative bias on p0.npy!)
        # Wait: exact (q+w)^3: q=0: 0..1; q=1: 1..8; q=2: 8..27; q=3: 27..64.
        # In 4q_2and, q=3 had 27+W+m3+p which was 27..62 (at w=31/32, exact 60.12 vs 62 -> +1.88? No, W=31, m3=1, p=3 -> 62!).
        # Wait: check exact error of 4q_2and!
        mag = np.where(q == 0, m3,
              np.where(q == 1, 1 + 3 * m3 + 2 * m4 + m5 + p34,
              np.where(q == 2, 8 + (W >> 1) + m3 + p34 + p35 + m4,
                               27 + W + m3 + 2 * p34 + p35 + p45)))
        return sgn * mag

    if name == "4q_lin":
        # Our already-verified 4q_lin (0 inner ANDs!)
        mag = np.where(q == 0, 0,
              np.where(q == 1, 4 * m3 + 2 * m4 + m5 + m6,
              np.where(q == 2, 7 + 10 * m3 + 5 * m4 + 2 * m5 + m6 + m7,
                               26 + 19 * m3 + 10 * m4 + 4 * m5 + 2 * m6 + m7)))
        return sgn * mag

    if name == "4q_2and_exact":
        # Our already-verified 4q_2and
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3 * m3 + m4 + m5 + p34,
              np.where(q == 2, 8 + (W >> 1) + p,
                               27 + W + m3 + p)))
        return sgn * mag

    raise ValueError(name)

def diagnose_p0_vs_binom7():
    """Check WHY 4q_2and had 3.75M on p0.npy while binom7_cap60 had 28.96M!"""
    from verify_a1_pass import binom_cubic_a1_m6_7bit
    B = 14
    t_grid = np.arange(-(1 << 13), 1 << 13, dtype=np.int64)
    Z = z_bits(t_grid, B)
    c_bin = np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)
    leg = np.abs(t_grid) <= 8128
    print("\n=== DIAGNOSTIC: CUBIC COMPARISON VS binom7_cap60 ON LEGAL T in [-8128, 8128] ===")
    for nm in ["4q_2and_exact", "4qP_2and_nocap", "4qP_2and_v2", "4qP_1and_nocap", "4qP_lin_nocap", "4q_2and_centered"]:
        c = np.minimum(eval_new_cubic(Z, nm), 60)
        d = c[leg] - c_bin[leg]
        t_real = t_grid[leg] / 1048576.0  # t = T / 2^20? Wait: P = 64*T, t = P / 2^26 = T / 2^20 -> wait 8128/2^20 = 1/129!
        c3_ex = 2.0 * (2**26) * (t_real ** 3) * (1.0) # wait exact formula in U: f_ex = 2^27 * (t^2 + t^3 + t^4 ...)
        # Wait: t = (T + 0.5) / 2^20!
        t_mid = (t_grid[leg] + 0.5) / (1 << 20)
        c3_true = (1 << 27) * (t_mid ** 3)
        err = c[leg] - c3_true
        print(f"  {nm:18s} | max_c={int(c[leg].max()):2d} min_c={int(c[leg].min()):3d} | vs binom7: [{int(d.min()):+d}, {int(d.max()):+d}] std={np.std(d):.2f} | vs exact c3: [{err.min():+.2f}, {err.max():+.2f}] span={np.ptp(err):.2f} std={np.std(err):.2f}")

def run_full_verify_extras(front_ranks):
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    print("\n=== FULL 3,133,452-INPUT VERIFICATION OF SWEET-SPOT CANDIDATES ===")
    # Test:
    # A. Partial h (nh=3 -> ONLY ONE maj gate!!, nh=4 -> 2 maj) + max_i=6 (NO row 7!)
    # B. P-integer auto-capped 4qP cubics (ZERO cap circuit, EVEN in U -> ZERO half-bit in B!)
    # C. L=7 with 4qP_2and_v2 / 4qP_1and_nocap + nh=3 or nh=5!
    # D. Track 0 (unchanged p0.npy) with 4qP_2and_v2 / 4q_2and_centered!
    f_j61 = front_ranks["j6_1"]["front_tot"]
    f_j62s = front_ranks["j6_2s"]["front_tot"]
    f_j17 = front_ranks["j6_1_j17"]["front_tot"]

    cands = [
        # (name, front_mode, front_cost, L, nh_keep, max_i, cubic_name, ub_list)
        # Track 0 unchanged p0.npy (with o35_div1 + o35_div2 = 769.75 T):
        ("T0_p0_L6_h6_4qP2nocap",       "p0_base",  769.75, 6, 6, 7, "4qP_2and_nocap",   [0, 1, 2]),
        ("T0_p0_L6_h6_4qP2v2",          "p0_base",  769.75, 6, 6, 7, "4qP_2and_v2",      [0, 1, 2]),
        ("T0_p0_L6_h6_4q2cent",         "p0_base",  769.75, 6, 6, 7, "4q_2and_centered", [0, 1, 2]),
        ("T0_p0_L6_h6_4qP1nocap",       "p0_base",  769.75, 6, 6, 7, "4qP_1and_nocap",   [0, 1, 2]),
        ("T0_p0_L6_h6_4qPlin",          "p0_base",  769.75, 6, 6, 7, "4qP_lin_nocap",    [0, 1, 2]),
        ("T0_p0_L6_h4_4qP2nocap",       "p0_base",  769.75, 6, 4, 7, "4qP_2and_nocap",   [0, 1, 2]),
        ("T0_p0_L7_h5_4qP2nocap",       "p0_base",  769.75, 7, 5, 7, "4qP_2and_nocap",   [0, 1, 2]),
        ("T0_p0_L7_h5_4qP2v2",          "p0_base",  769.75, 7, 5, 7, "4qP_2and_v2",      [0, 1, 2]),
        # Track 1 j6_1 (with DIV1_j61_S5b 345.75 + DIV2_SCALE 251.00 = 761.75 T!):
        ("T1_j61_L6_h6_4qP2nocap",      "j6_1",     761.75, 6, 6, 7, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h6_4qP2v2",         "j6_1",     761.75, 6, 6, 7, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L6_h6_4qP1nocap",      "j6_1",     761.75, 6, 6, 7, "4qP_1and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h6_4qPlin",         "j6_1",     761.75, 6, 6, 7, "4qP_lin_nocap",    [-1, 0, 1]),
        ("T1_j61_L6_h4_i7_4qP2nocap",   "j6_1",     761.75, 6, 4, 7, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h4_i7_4qP2v2",      "j6_1",     761.75, 6, 4, 7, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L6_h4_i6_4qP2nocap",   "j6_1",     761.75, 6, 4, 6, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h3_i6_4qP2nocap",   "j6_1",     761.75, 6, 3, 6, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h3_i7_4qP2nocap",   "j6_1",     761.75, 6, 3, 7, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h3_i6_4qP2v2",      "j6_1",     761.75, 6, 3, 6, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L6_h3_i7_4qP2v2",      "j6_1",     761.75, 6, 3, 7, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L6_h3_i6_4qP1",        "j6_1",     761.75, 6, 3, 6, "4qP_1and_nocap",   [-1, 0, 1]),
        ("T1_j61_L6_h0_i6_4qP2v2",      "j6_1",     761.75, 6, 0, 6, "4qP_2and_v2",      [-1, 0, 1]),
        # L=7 (13-bit T, 12-bit LIFT, high <= 8, ONLY 5 h bits max!)
        ("T1_j61_L7_h5_4qP2nocap",      "j6_1",     761.75, 7, 5, 7, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L7_h5_4qP2v2",         "j6_1",     761.75, 7, 5, 7, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L7_h5_4qP1nocap",      "j6_1",     761.75, 7, 5, 7, "4qP_1and_nocap",   [-1, 0, 1]),
        ("T1_j61_L7_h5_4qPlin",         "j6_1",     761.75, 7, 5, 7, "4qP_lin_nocap",    [-1, 0, 1]),
        ("T1_j61_L7_h5_4qlin",          "j6_1",     761.75, 7, 5, 7, "4q_lin",           [-1, 0, 1]),
        ("T1_j61_L7_h4_i7_4qP2nocap",   "j6_1",     761.75, 7, 4, 7, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L7_h4_i7_4qP2v2",      "j6_1",     761.75, 7, 4, 7, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L7_h3_i6_4qP2nocap",   "j6_1",     761.75, 7, 3, 6, "4qP_2and_nocap",   [-1, 0, 1]),
        ("T1_j61_L7_h3_i6_4qP2v2",      "j6_1",     761.75, 7, 3, 6, "4qP_2and_v2",      [-1, 0, 1]),
        ("T1_j61_L7_h3_i7_4qP2v2",      "j6_1",     761.75, 7, 3, 7, "4qP_2and_v2",      [-1, 0, 1]),
    ]

    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 37)])
    verified = []
    for name, fmode, fcost, L, nh_k, max_i, cname, ub_list in cands:
        t0 = time.perf_counter()
        db = load_front_db(fmode)
        p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
        B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
        t_grid = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(t_grid, B)
        sq, ni, nh, kept_h = folded_square_partial_h(Z, B, so, nh_k, max_i=max_i)
        c3_raw = eval_new_cubic(Z, cname)
        t_top = 520223 >> L
        sq_top = int(sq[t_top + half_n])
        old = (p >> L) & 1

        # Quick probe for ub:
        best_ub = ub_list[0]; best_sc = -1e30
        for ub_try in ub_list:
            c3_cap = min(60, 8129 - sq_top - ub_try)
            f_even = (sq + np.minimum(c3_raw, c3_cap) + ub_try) & ~1
            _, mr, _ = eval_relaxed_lp(q[p_idx], k[p_idx], p[p_idx], f_even[(p[p_idx] >> L) + half_n],
                                       ref["ref"][p_idx], ref["tol"][p_idx], BASE_CFG["delta"])
            if mr > best_sc: best_sc = mr; best_ub = ub_try
        if best_sc <= -1.5e7:
            print(f"  [SKIP] {name:28s} | probe={best_sc:10.0f} at ub={best_ub:+d}", flush=True)
            continue

        c3_cap = min(60, 8129 - sq_top - best_ub)
        c3 = np.minimum(c3_raw, c3_cap)
        n_capped = int(np.sum(c3_raw[np.abs(t_grid) <= t_top] > c3_cap))
        f_even = (sq + c3 + best_ub) & ~1
        f_par = f_even + (t_grid & 1)
        u_even = 2 * p + f_even[(p >> L) + half_n]
        umin = int((u_even | old).min()); umax = int((u_even | old).max())
        if not (umin >= -(1 << 20) and umax < (1 << 20)):
            print(f"  [OVF]  {name:28s} | U=[{umin}, {umax}]", flush=True)
            continue

        w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
        h_ok = True
        for sl in batches():
            qs = q[sl]; ks = k[sl]; us = u_even[sl]
            y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
            y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
            ds = 2 * qs + 1
            for uu, yy in ((us, y0), (us | 1, y1)):
                h_true = ((1 << 27) + uu) // (ds << 15)
                ell = (yy >> 20) & 1
                if not (np.all((h_true >= 16) & (h_true <= 31)) and np.array_equal(h_true, ((1 << 14) + ds * (1 - 2 * ell)) // (4 * ds))):
                    h_ok = False
        if not h_ok:
            print(f"  [H_ERR] {name:28s}", flush=True); continue

        er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
        tol = ref["tol"]
        sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
        m_rel = int(sol_rel["margin"])
        if m_rel <= 0:
            print(f"  [FAIL] {name:28s} | rel={m_rel:,}", flush=True); continue

        mins = both.min(0); lim = int(both.max(0).min())
        ix = np.flatnonzero(mins < lim)
        order_all = np.argsort(mins[ix])
        if len(order_all) > 4000:
            ix = ix[order_all[:4000]]; order = np.arange(len(ix))
        else:
            order = order_all
        keys, A_mat = body_inputs(db[ix], u_even[ix])
        target = both[:, ix].argmax(0) ^ old[ix]
        lo_b = 0; hi_b = len(order) + 1
        while hi_b - lo_b > 1:
            mid = (lo_b + hi_b) // 2
            if analyze(A_mat[order[:mid]], target[order[:mid]])[1] is not None: lo_b = mid
            else: hi_b = mid
        lim_adj = int(mins[ix[order[lo_b]]]) if lo_b < len(order) else lim
        t0_sub = order[mins[ix[order]] < lim_adj]
        rank, s_mask, null = analyze(A_mat[t0_sub], target[t0_sub])
        for nv in sorted(null, key=lambda z: z.bit_count()):
            if (s_mask ^ nv).bit_count() < s_mask.bit_count(): s_mask ^= nv
        used = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
        used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.copy()
        if used_idx:
            for sl in batches():
                _, A1 = body_inputs(db[sl], u_even[sl])
                decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
        w_fin = np.where(decision, w1, w0)
        final_fit = lp(w_fin, sol_rel, ref, 0)
        m_fin = final_fit.get("margin", -1)
        if m_fin <= 0 or final_fit.get("failures", 1) != 0:
            print(f"  [TAP_FAIL] {name:24s} | rel={m_rel:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
            continue

        e_fin = ((w_fin.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_fin, final_fit["delta"]) + final_fit["bias"]
        assert int((tol - np.abs(e_fin)).min()) == m_fin and final_fit["bias"] == 0
        max_ratio = float(np.max(np.abs(e_fin) / tol))
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)
        back_cost = 500.50 if (sc_rank is not None and sc_rank <= 9 and sc_lo) else 500.50 + (sc_rank - 9)
        ph = float(final_fit["phase"])
        bud = 58000.0 / 35.0 - fcost - back_cost - ph

        # Injectivity & LIFT check:
        step_T = 1 << (L + 1)
        intervals = step_T * t_grid + f_par
        min_sep = int(np.min(intervals[2:] - intervals[:-2]))
        g_p = f_even >> 1
        t_leg = np.arange(-t_top - 1, t_top + 2, dtype=np.int64)
        c_max = (((1 << L) - 1) + g_p[t_leg + half_n]) >> L
        c_min = g_p[t_leg + half_n] >> L
        flips = int(np.sum((t_leg < 0) & ((t_leg + c_max) >= 0))) + int(np.sum((t_leg >= 0) & ((t_leg + c_min) < 0)))
        print(f"  [PASS] {name:28s} | ub={best_ub:+d} cap={c3_cap:2d}(n={n_capped:2d}) | M={m_fin:10,d} | ph={ph:7.3f} | sc={sc_rank} | BUD={bud:6.2f} T (f={fcost:.1f}) | ctot<={int(c_max.max()):2d} flips={flips} ({time.perf_counter()-t0:.1f}s)", flush=True)
        verified.append(dict(
            name=name, front_mode=fmode, front_cost=fcost, back_cost=back_cost,
            L=L, B=B, nh_keep=nh, kept_h=kept_h, max_i=max_i, sq_int=ni, cubic=cname,
            ub=best_ub, c3_cap=c3_cap, n_capped=n_capped,
            u_range=[umin, umax], grid_injective=(min_sep > step_T - 2), min_sep=min_sep,
            max_ctot=int(c_max.max()), sign_flips=flips,
            physical_margin=m_fin, worst_x=final_fit["worst_x"], max_error_ratio=max_ratio,
            phase=ph, budget_P_to_U_for_58k=bud,
            cnot_count=sum(tag != "const" for tag, _ in used),
            x_count=sum(tag == "const" for tag, _ in used),
            cnot=[[tag, int(b)] for tag, b in used],
            backend_scale_hi_rank=sc_rank, backend_scale_lo_rank1=sc_lo,
            phase_fit=final_fit,
        ))
        (HERE / "verified_sweet_spots.json").write_text(json.dumps(verified, indent=2) + "\n")
    print(f"\nSweet-spot verified: {len(verified)} / {len(cands)}")

if __name__ == "__main__":
    summarize_v2()
    fr_path = HERE / "front_scale_ranks.json"
    fr = json.loads(fr_path.read_text()) if fr_path.exists() else optimize_front_scale_rank()
    diagnose_p0_vs_binom7()
    run_full_verify_extras(fr)
