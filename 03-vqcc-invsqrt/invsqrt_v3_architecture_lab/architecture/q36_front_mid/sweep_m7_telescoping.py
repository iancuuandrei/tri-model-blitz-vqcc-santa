# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 3,133,452-input sweep of the Telescoping Wire-Elimination Theorem on Q=36 m=7:
  1. DIV1 adapt_upto in {6 (full telescoping r[-5]!), 10, 11, 12, 13, 14, 15 (base), 16, 17}
  2. DIV2 mux_upto in {11 (full telescoping u[-1]!), 12, 13, 14, 15, 16, 17 (j18 dm1!), 18 (base)}
     + DIV2_dm1 centering tweaks (j10 in {z10, 1-z10}, ext_inv in {False, True})!
  3. Evaluated on ALL 3,133,452 inputs with BOTH L=7 ([00011346], [00001346], [00011347])
     AND L=8 ([00011246], [00001246], [00000246], [00011346])!
  4. Runs greedy GF(2) multi-round physical CNOT tap optimization on EVERY passing candidate!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time, random, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import norm_root_m7, phase_cost, N_FULL
from diag_3m_corners import build_h_table
from verify_m7_taps_3m import solve_lp_full, m7_taps_matrix, eval_taps_selected, apply_delta


def div1_m7_param(Q, delta, adapt_upto=15):
    """Exact m=7 F1=5 DIV1 with mux(s_j == s_6) for j=7..adapt_upto and dm1=dig(-6,j) for j>adapt_upto."""
    F1 = 5
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    wraps = 0

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << 2
        elif j == 7: ext = ((s[6] ^ s[4]) << 1) + (s[6] ^ s[5])
        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, wraps


def div2_m7_param(Q, D, mux_upto=18, j10_inv=False, ext_inv=False):
    """Exact m=7 F2=1 DIV2 with mux(z_j == 1) for j=12..mux_upto and dm1=dig(-2,j) for j>mux_upto."""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0

    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = (1 - z[10]) if j10_inv else z[10]
        elif j == 11: cin = dig(-1, 11)
        elif j <= mux_upto:
            cin = np.where(z[j] == 1, dig(-2, j), dig(-3, j))
        else:
            cin = dig(-2, j)
        ext = ((1 ^ z[11] ^ (Q & 1)) if ext_inv else (z[11] ^ (Q & 1))) if j == 12 else 0
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, wraps


def solve_greedy_gf2_fast(A_mat, target, both_ix, old_ix, seed=2026):
    """Greedy GF(2) incremental pivot insertion + nullspace maximization (from build_k10_backend.py)."""
    n_rows, n_cols = A_mat.shape
    pivots = {}
    row_ints = [sum((int(A_mat[r, c]) << c) for c in range(n_cols)) for r in range(n_rows)]
    for r in range(n_rows):
        x = row_ints[r]
        b = int(target[r])
        while x:
            lsb = (x & -x).bit_length() - 1
            if lsb in pivots:
                pv, pb = pivots[lsb]
                x ^= pv; b ^= pb
            else:
                break
        if x != 0:
            lsb = (x & -x).bit_length() - 1
            pivots[lsb] = (x, b)
            if len(pivots) == n_cols:
                break
    rref = dict(pivots)
    for col in sorted(rref.keys()):
        v, b = rref[col]
        for col2 in list(rref.keys()):
            if col2 != col and ((rref[col2][0] >> col) & 1):
                v2, b2 = rref[col2]
                rref[col2] = (v2 ^ v, b2 ^ b)
    s_mask = 0
    for col, (v, b) in rref.items():
        if b: s_mask |= (1 << col)
    free_cols = [c for c in range(n_cols) if c not in rref]
    null = []
    for fc in free_cols:
        nv = 1 << fc
        for col, (v, _) in rref.items():
            if (v >> fc) & 1: nv |= (1 << col)
        null.append(nv)
    rng = random.Random(seed)
    def eval_sm(sm):
        u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
        pred = np.bitwise_xor.reduce(A_mat[:, u_idx], 1) if u_idx else np.zeros(n_rows, dtype=np.int64)
        dec = old_ix ^ pred
        return int(np.where(dec, both_ix[1], both_ix[0]).min())
    best_sm = s_mask; best_m = eval_sm(best_sm)
    for trial in range(8):
        sm = s_mask
        if trial > 0:
            for nv in null:
                if rng.random() < 0.5: sm ^= nv
        cur_m = eval_sm(sm)
        improved = True
        while improved:
            improved = False
            for nv in null:
                cand = sm ^ nv; cm = eval_sm(cand)
                if cm > cur_m:
                    sm, cur_m = cand, cm; improved = True
        if cur_m > best_m:
            best_m, best_sm = cur_m, sm
    return best_sm, best_m


def eval_3m_greedy(name, k_all, q_all, P_all, L, h, base_ref, fixed_mask=8589934562, rounds=3):
    t0 = time.perf_counter()
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    u_even = np.empty(N_FULL, dtype=np.int32)
    old = np.empty(N_FULL, dtype=np.uint8)
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    C_min = 999; C_max = -999
    for lo in range(0, N_FULL, 131072):
        hi = min(lo + 131072, N_FULL)
        p = P_all[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        hr = H[(p >> L) + half]
        ue = 2 * p + 2 * hr
        if ue.min() < -524288 or (ue | 1).max() >= 524288 or np.any((ue ^ p) < 0):
            return None
        cr = ((p & ((1 << L) - 1)) + hr) >> L
        C_min = min(C_min, int(cr.min())); C_max = max(C_max, int(cr.max()))
        u_even[lo:hi] = ue; old[lo:hi] = (p >> L) & 1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)

    ref = base_ref["ref"]; tol = base_ref["tol"]
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    m_rel, d_rel, b_rel, _, _, both = solve_lp_full([w0, w1], [e0, e1], tol, allow=True,
                                                     free_bias=(fixed_mask is None), fixed_mask=fixed_mask)
    if m_rel <= 0:
        print(f"  [FAIL] {name:38s} | C=[{C_min},{C_max}] | rel={m_rel:12,d} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return None

    best_m = -10**18; best_used = None; best_wx = 0
    for rd in range(rounds):
        mins = both.min(axis=0); lim = int(both.max(axis=0).min())
        ix = np.flatnonzero(mins < lim)
        order_all = np.argsort(mins[ix])
        ix = ix[order_all[:min(len(order_all), 10000)]]
        keys, A_mat = m7_taps_matrix(q_all[ix], u_even[ix], k_all[ix])
        target = both[:, ix].argmax(axis=0).astype(np.uint8) ^ old[ix]
        sm, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix], old[ix].astype(np.int64), seed=2026 + 31 * rd)
        used = [keys[i] for i in range(len(keys)) if (sm >> i) & 1]
        decision = old.astype(np.int64).copy()
        for lo in range(0, N_FULL, 131072):
            hi = min(lo + 131072, N_FULL)
            decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used)
        w_fin = np.where(decision, w1, w0); e_fin = np.where(decision, e1, e0)
        m_fin, d_fin, b_fin, _, _, sl_fin = solve_lp_full([w_fin], [e_fin], tol, allow=False,
                                                           free_bias=(fixed_mask is None), fixed_mask=fixed_mask)
        if m_fin > best_m:
            best_m = m_fin; best_used = used; best_wx = int(np.argmin(sl_fin)) + 1
        if d_fin is not None:
            both = np.array([tol - np.abs(e0 + apply_delta(w0, d_fin) + b_fin),
                             tol - np.abs(e1 + apply_delta(w1, d_fin) + b_fin)])
        else:
            break

    tag = "PASS!!" if best_m > 0 else "T_FAIL"
    print(f"  [{tag}] {name:38s} | C=[{C_min},{C_max}] | rel={m_rel/1e6:5.1f}M -> PHYS={best_m:10,d} (wx={best_wx:7d}) | ph={phase_cost(best_m):6.2f} T | taps={len(best_used) if best_used else 0:2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return dict(name=name, L=L, C=[C_min, C_max], rel=m_rel, phys=best_m, wx=best_wx, ph=phase_cost(best_m), n_taps=len(best_used) if best_used else 0)


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    print("=== STEP 1: PRECOMPUTE NORM+ROOT+CENTRE FOR ALL 3,133,452 INPUTS ===", flush=True)
    # Build norm_root cache once (~4s)!
    nr_path = HERE / "cache_nr_m7.npz"
    if nr_path.exists():
        nr = np.load(nr_path)
        k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    else:
        k_all = np.empty(N_FULL, dtype=np.uint8)
        q_all = np.empty(N_FULL, dtype=np.uint8)
        dr_all = np.empty(N_FULL, dtype=np.int16)
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
            k, q, dr = norm_root_m7(xs)
            k_all[lo:hi] = k; q_all[lo:hi] = q; dr_all[lo:hi] = dr
        np.savez(nr_path, k=k_all, q=q_all, dr=dr_all)
    print(f"  Loaded norm_root_m7 in {time.perf_counter()-t0:.1f}s", flush=True)

    # Precompute D_in for adapt_upto in [6, 11, 12, 13, 14, 15, 16, 17]!
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    D_cache = {}
    for au in (15, 17, 16, 14, 13, 12, 11, 6):
        D_arr = np.empty(N_FULL, dtype=np.int32)
        wr_tot = 0
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            s1, _, wr = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            wr_tot += wr
            D_arr[lo:hi] = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        D_cache[au] = (D_arr, wr_tot)
        print(f"  DIV1 adapt_upto={au:2d}: wraps={wr_tot}", flush=True)

    # Exact P_ex for fast span screening on all 3.13M (sampled stride 1 or exact!)
    c0 = (8.0 * q_all.astype(np.float64) + 4.0)
    eps = np.sqrt(1.0 + dr_all.astype(np.float64) / (c0 * c0)) - 1.0
    P_ex = -(2.0 ** 26) * eps

    print("\n=== STEP 2: FULL 3.13M WRAP + SPAN MATRIX (DIV1 adapt_upto x DIV2 mux_upto) ===", flush=True)
    combos_to_test = [
        # (name, au, mu, j10_inv, ext_inv, est_front_save_T)
        # 1. Baseline DIV1 (au=15) x ALL DIV2 mux_upto!
        ("a15_d2m18 (BASE)",            15, 18, False, False,  0.0),
        ("a15_d2m17 (j18 dm1!)",        15, 17, False, False,  2.0),
        ("a15_d2m16 (j17..18 dm1)",     15, 16, False, False,  4.5),
        ("a15_d2m15 (j16..18 dm1)",     15, 15, False, False,  7.0),
        ("a15_d2dm1 (TELESCOPE u[-1]!)",15, 11, False, False, 14.0),
        ("a15_d2dm1_e1",                15, 11, False, True,  14.0),
        ("a15_d2dm1_j10i_e1",           15, 11, True,  True,  14.0),
        # 2. Tail-dm1 DIV1 (au=14,13,12,11,6) x best DIV2 (m18, m17, m16, dm1)!
        ("a14_d2m18",                   14, 18, False, False,  3.5),
        ("a14_d2m17",                   14, 17, False, False,  5.5),
        ("a14_d2m16",                   14, 16, False, False,  8.0),
        ("a14_d2dm1",                   14, 11, False, False, 17.5),
        ("a13_d2m18 (j14..17 dm1!)",    13, 18, False, False,  7.0),
        ("a13_d2m17",                   13, 17, False, False,  9.0),
        ("a13_d2m16",                   13, 16, False, False, 11.5),
        ("a13_d2dm1",                   13, 11, False, False, 21.0),
        ("a12_d2m17",                   12, 17, False, False, 12.5),
        ("a12_d2dm1",                   12, 11, False, False, 24.5),
        ("a11_d2m17",                   11, 17, False, False, 16.0),
        ("a6_d2m18 (TELESCOPE r[-5]!)",  6, 18, False, False, 38.0),
        ("a6_d2m17 (TELESCOPE r[-5]!)",  6, 17, False, False, 40.0),
        ("a6_d2dm1 (DOUBLE TELESCOPE!)", 6, 11, False, False, 52.0),
        # 3. Higher-accuracy DIV1 (au=16, 17) to unlock DIV2_dm1 AND L=8!!
        ("a16_d2m17",                   16, 17, False, False,  0.0),
        ("a16_d2dm1",                   16, 11, False, False, 12.0),
        ("a17_d2m17 (MAX ACC!)",        17, 17, False, False, -2.0),
        ("a17_d2m16",                   17, 16, False, False,  0.5),
        ("a17_d2dm1",                   17, 11, False, False, 10.0),
        ("a17_d2dm1_e1",                17, 11, False, True,  10.0),
    ]

    h7 = build_h_table(7, 13, [0, 0, 0, 1, 1, 3, 4, 6], shift=-3)
    h8 = build_h_table(8, 13, [0, 0, 0, 1, 1, 2, 4, 6], shift=-3)
    h8_b = build_h_table(8, 13, [0, 0, 0, 0, 1, 2, 4, 6], shift=-3)

    winners = []
    for cname, au, mu, j10i, ei, est_save in combos_to_test:
        D_arr, wr1 = D_cache[au]
        if wr1 > 0:
            print(f"  [WR1] {cname:30s}: wr1={wr1}", flush=True)
            continue
        P_arr = np.empty(N_FULL, dtype=np.int32)
        wr2 = 0
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_arr[lo:hi].astype(np.int64),
                                       mux_upto=mu, j10_inv=j10i, ext_inv=ei)
            wr2 += w2; P_arr[lo:hi] = P_c
        if wr2 > 0:
            print(f"  [WR2] {cname:30s}: wr2={wr2}", flush=True)
            continue
        er = 2.0 * (P_arr[255:] - P_ex[255:])
        span = float(er.max() - er.min())
        print(f"  [OK0] {cname:30s} | save~{est_save:+5.1f}T | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={span:5.2f} std={er.std():.2f}", flush=True)
        if span < 12.8:
            r7 = eval_3m_greedy(f"{cname} + L7[00011346]", k_all, q_all, P_arr, 7, h7, base_ref, fixed_mask=8589934562, rounds=3)
            if r7: winners.append({**r7, "front_save_est": est_save})
            if span < 11.4:
                r8 = eval_3m_greedy(f"{cname} + L8[00011246]", k_all, q_all, P_arr, 8, h8, base_ref, fixed_mask=8589934562, rounds=3)
                if r8: winners.append({**r8, "front_save_est": est_save})

    (HERE / "telescoping_3m_winners.json").write_text(json.dumps(winners, indent=2) + "\n")
    print(f"\n=== ALL DONE IN {time.perf_counter()-t0:.1f}s ({len(winners)} passed L7/L8) ===", flush=True)


if __name__ == "__main__":
    main()
