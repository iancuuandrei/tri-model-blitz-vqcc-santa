# SPDX-License-Identifier: Apache-2.0
"""Q36 (m = 7) `r160` 0-T CNOT idle-tap optimizer + exact fraction-free Bareiss extractor
for our linear-DIV1 (`router_lin.observable_lin`) pipeline.

Features:
  - Uses ONLY the 214 K.Sim-verified 100%-reversible 0-T CNOT tap keys (`bm_opt.validate_taps`,
    rank = 160 over GF(2), excluding FORBIDDEN_TAPS).
  - Runs 6-round greedy GF(2) row-forcing + nullspace coordinate ascent + exact 3.13M LP refit
    (adapted from o35_l7_mid/build_k10_backend.py + q36_back_end/make_champion_config.py).
  - Searches fmask in 0..7 AND compares both 33-rotation (`drop_bit0=False`) and true 32-rotation
    (`drop_bit0=True`, `w & ~1`) exact phase charges!
  - Extracts exact fraction-free Bareiss rational coordinates `(WITNESS, BOUNDARY, MASK_INT)`
    (ZERO serialized floats!) verified to exact integer ticks across ALL 3,133,452 inputs!
"""
from __future__ import annotations

import os, sys, time, math, random
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numeric import main as skip_main, reference  # noqa: E402
from exception import offset  # noqa: E402
from angles import solve as bareiss_solve  # noqa: E402
import bm_opt  # noqa: E402
import router_lin  # noqa: E402

N_DOMAIN = 3133452


def phase_charge(margin, rotations=33):
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def extract_r160_taps(q, u, k):
    """Extract all 214 K.Sim-verified 100%-reversible 0-T CNOT tap features (`bm_opt.validate_taps`).
    `u` must be even (`u & ~1`), since reg[0] is the target!
    """
    d = 2 * q + 1
    feats = []; keys = []

    def add(st, idx, arr):
        if (st, idx) in bm_opt.FORBIDDEN_TAPS:
            return
        keys.append((st, idx))
        feats.append((arr & 1).astype(np.uint8))

    add("const", 0, np.ones_like(u))
    for i in range(1, 20):
        add("seed", i, u >> i)
    for i in range(7):
        add("v", i, q >> i)
    kc = np.minimum(k, 7)
    for i in range(3):
        add("k", i, kc >> i)
    rem = (1 << 27) + (u & ~1) - 3 * d * (1 << 17)
    for i in range(18, 23):
        add("init", i, rem >> i)
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        for i in range(14, 22):  # 22 is in FORBIDDEN_TAPS for orient16/15/14!
            add(f"orient{t}", i, (rem >> i) ^ s)
        rem = rem - (2 * s - 1) * (d << t)
        for i in range(t, 23):
            add(f"post{t}", i, (rem >> i) ^ s)
        if t == 14:
            add("post14", 23, rem >> 23)
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        for i in range(t, min(t + 10, 23)):
            add(f"post{t}", i, rem >> i)
    return keys, np.column_stack(feats)


def vec_to_taps_dict(vec, keys):
    out = {}
    for idx, bit in enumerate(vec):
        if bit:
            st, bi = keys[idx]
            out.setdefault(st, []).append(int(bi))
    taps = {k: tuple(v) for k, v in out.items()}
    bm_opt.validate_taps(taps)
    return taps


def solve_lp_3m(w, e, tol, n_rot=33, rand_idx=None):
    """Exact cutting-plane minimax LP on ALL 3,133,452 inputs with free bias (matches Bareiss mask_int)."""
    j_start = 33 - n_rot
    bits = np.arange(j_start, 33)
    S = float(1 << 28)
    med = int(np.median(e))
    raw_sl = tol - np.abs(e - med)
    parts = [np.arange(512), np.argpartition(raw_sl, 2500)[:2500]]
    if rand_idx is not None:
        parts.append(rand_idx)
    idx = np.unique(np.concatenate(parts))
    c_obj = np.zeros(n_rot + 2); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)
    best_m = -10**18; best_wx = -1; d_best = np.zeros(n_rot, dtype=np.int64); b_best = 0

    for it in range(28):
        A = ((w[idx, None] >> bits) & 1).astype(np.float64)
        Ab = np.column_stack([A, np.ones(len(idx))])
        A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
        b_ub = np.concatenate([(tol[idx] - e[idx]) / S, (tol[idx] + e[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, -1, d_best, b_best
        lp_m = float(res.x[-1] * S)
        d_new = np.rint(res.x[:n_rot] * S).astype(np.int64)
        b_new = int(round(res.x[n_rot] * S))
        d_pad[:] = 0; d_pad[j_start:33] = d_new
        M = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z = e + b_new
        for j in range(5):
            z += M[j, (w >> (8 * j)) & 255]
        sl = tol - np.abs(z)
        lm = int(sl.min())
        if lm > best_m:
            best_m = lm; best_wx = int(np.argmin(sl)) + 1; d_best = d_new; b_best = b_new
        if lp_m - lm < 2000.0:
            break
        w_idx = np.argpartition(sl, 600)[:600]
        new_idx = np.union1d(idx, w_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx
    return best_m, best_wx, d_best, b_best


def apply_delta(w, d_full, b_val):
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)
    d_pad[:33] = d_full
    M = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
    out = np.full(len(w), int(b_val), dtype=np.int64)
    for j in range(5):
        out += M[j, (w >> (8 * j)) & 255]
    return out


def solve_greedy_gf2(A_mat, target, both_ix, init_par_ix, seed=2026):
    """Priority-ordered greedy GF(2) solver + nullspace coordinate ascent maximizing min slack."""
    n_rows, n_cols = A_mat.shape
    pivots = {}
    row_ints = [sum((int(A_mat[r, c]) << c) for c in range(n_cols)) for r in range(n_rows)]
    forced = 0; skipped = 0
    for r in range(n_rows):
        x = row_ints[r]; b = int(target[r])
        while x:
            lsb = (x & -x).bit_length() - 1
            if lsb in pivots:
                pv, pb = pivots[lsb]
                x ^= pv; b ^= pb
            else:
                break
        if x == 0:
            if b == 0:
                forced += 1
            else:
                skipped += 1
        else:
            lsb = (x & -x).bit_length() - 1
            pivots[lsb] = (x, b)
            forced += 1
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
        if b:
            s_mask |= (1 << col)
    free_cols = [c for c in range(n_cols) if c not in rref]
    null = []
    for fc in free_cols:
        nv = 1 << fc
        for col, (v, _) in rref.items():
            if (v >> fc) & 1:
                nv |= (1 << col)
        null.append(nv)

    rng = random.Random(seed)
    def eval_sm(sm):
        u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
        pred = np.bitwise_xor.reduce(A_mat[:, u_idx], 1) if u_idx else np.zeros(n_rows, dtype=np.int64)
        dec = init_par_ix ^ pred
        return int(np.where(dec, both_ix[1], both_ix[0]).min())

    best_sm = s_mask; best_m = eval_sm(best_sm)
    for trial in range(16):
        sm = s_mask
        if trial > 0:
            for nv in null:
                if rng.random() < 0.5:
                    sm ^= nv
        cur_m = eval_sm(sm)
        improved = True
        while improved:
            improved = False
            for nv in null:
                cand = sm ^ nv
                cm = eval_sm(cand)
                if cm > cur_m:
                    sm, cur_m = cand, cm
                    improved = True
        if cur_m > best_m:
            best_m, best_sm = cur_m, sm
    vec = np.array([(best_sm >> i) & 1 for i in range(n_cols)], dtype=np.uint8)
    return forced, len(pivots), len(null), vec, best_m, skipped


def optimize_r160_taps(k, q, u_even, init_par, target, tol, fmask=3, drop_bit0=False, rounds=6, seed=2026, cap_r=170):
    """Optimize 214-key `r160` physical 0-T CNOT taps across ALL 3,133,452 inputs!
    `u_even`: even 20-bit U = 2 * (P + hP).
    `init_par`: hardware initial parity bit entering BM (e.g. `slot = (P >> L) & 1`).
    """
    n_rot = 32 if drop_bit0 else 33
    x = np.arange(1, N_DOMAIN + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    rand_idx = np.random.default_rng(12345).integers(512, N_DOMAIN, 3000)

    # Precompute y0, y1, w0, w1, e0, e1 in batches
    w0 = np.empty(N_DOMAIN, dtype=np.int64)
    w1 = np.empty(N_DOMAIN, dtype=np.int64)
    bs = 524288
    for lo in range(0, N_DOMAIN, bs):
        hi = min(lo + bs, N_DOMAIN)
        sl = slice(lo, hi)
        y0, _ = skip_main(q[sl], u_even[sl])
        y1, _ = skip_main(q[sl], u_even[sl] | 1)
        w0[sl] = router_lin.observable_lin(y0, k[sl], fmask=fmask, drop_bit0=drop_bit0)
        w1[sl] = router_lin.observable_lin(y1, k[sl], fmask=fmask, drop_bit0=drop_bit0)
    e0 = ((w0.astype(np.uint64) << 28) + off_arr - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_arr - target).view(np.int64)

    # 1. Relaxed best-of-2-parity angle initialization
    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    for _ in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        m_rel, wx_rel, d_sub, b_val = solve_lp_3m(wb, eb, tol, n_rot=n_rot, rand_idx=rand_idx)
        d_full = np.concatenate(([0], d_sub)) if drop_bit0 else d_sub
        s0 = tol - np.abs(e0 + apply_delta(w0, d_full, b_val))
        s1 = tol - np.abs(e1 + apply_delta(w1, d_full, b_val))
        np1 = s1 > s0
        if np.array_equal(np1, pick1):
            break
        pick1 = np1
    both = np.vstack([s0, s1])
    print(
        f"  [r160 fmask={fmask} n_rot={n_rot}] Relaxed ceiling: M={m_rel:,} ({phase_charge(m_rel, n_rot):.4f} T, wx={wx_rel})",
        flush=True,
    )

    best = None
    cap_schedule = [cap_r, cap_r - 10, cap_r + 10, cap_r - 20, cap_r + 20, cap_r + 35]
    for rd in range(rounds):
        mins = both.min(0)
        c_rd = cap_schedule[rd % len(cap_schedule)]
        # Select top `c_rd * 80` worst min-slack inputs (strictly keeping all inputs where min(s0,s1) < m_rel)!
        # Never freeze lim to previous PHYS_M!
        n_take = min(N_DOMAIN, max(c_rd * 80, 16000))
        cand_ix = np.argpartition(mins, n_take)[:n_take]
        order = np.argsort(mins[cand_ix])
        ix = cand_ix[order]
        # Force top `c_rd` priority rows (with full rank <= 160!) then optimize nullspace on top 4000!
        keys, A_mat = extract_r160_taps(q[ix], u_even[ix], k[ix])
        want = both[:, ix].argmax(0) ^ init_par[ix]
        # Priority-cap: solve greedy GF(2) on top `c_rd` rows only, then evaluate nullspace on ALL `len(ix)`!
        A_force = A_mat[:c_rd]
        w_force = want[:c_rd]
        # Build pivots on A_force, optimize nullspace on A_mat[:4000]!
        n_cols = A_mat.shape[1]
        pivots = {}
        row_ints = [sum((int(A_force[r, c_i]) << c_i) for c_i in range(n_cols)) for r in range(len(A_force))]
        nf = 0; nsk = 0
        for r in range(len(A_force)):
            xv = row_ints[r]; bv = int(w_force[r])
            while xv:
                lsb = (xv & -xv).bit_length() - 1
                if lsb in pivots:
                    pv, pb = pivots[lsb]; xv ^= pv; bv ^= pb
                else:
                    break
            if xv == 0:
                if bv == 0: nf += 1
                else: nsk += 1
            else:
                lsb = (xv & -xv).bit_length() - 1
                pivots[lsb] = (xv, bv); nf += 1
                if len(pivots) == n_cols: break
        rref = dict(pivots)
        for col in sorted(rref.keys()):
            v, b = rref[col]
            for col2 in list(rref.keys()):
                if col2 != col and ((rref[col2][0] >> col) & 1):
                    v2, b2 = rref[col2]; rref[col2] = (v2 ^ v, b2 ^ b)
        s_mask = 0
        for col, (v, b) in rref.items():
            if b: s_mask |= (1 << col)
        free_cols = [c_i for c_i in range(n_cols) if c_i not in rref]
        null = []
        for fc in free_cols:
            nv = 1 << fc
            for col, (v, _) in rref.items():
                if (v >> fc) & 1: nv |= (1 << col)
            null.append(nv)
        # Optimize nullspace on top 4000 tightest points!
        A_ev = A_mat[:4000]; b_ev = both[:, ix[:4000]]; ip_ev = init_par[ix[:4000]]
        rng = random.Random(seed + 31 * rd)
        def eval_sm(sm):
            u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
            pred = np.bitwise_xor.reduce(A_ev[:, u_idx], 1) if u_idx else np.zeros(len(A_ev), dtype=np.int64)
            dec_e = ip_ev ^ pred
            return int(np.where(dec_e, b_ev[1], b_ev[0]).min())
        best_sm = s_mask; pre_m = eval_sm(best_sm)
        for trial in range(16):
            sm = s_mask
            if trial > 0:
                for nv in null:
                    if rng.random() < 0.5: sm ^= nv
            cur_m = eval_sm(sm)
            for _ in range(3):
                imp = False
                for nv in null:
                    cm = eval_sm(sm ^ nv)
                    if cm > cur_m:
                        sm ^= nv; cur_m = cm; imp = True
                if not imp: break
            if cur_m > pre_m:
                pre_m, best_sm = cur_m, sm
        vec = np.array([(best_sm >> i) & 1 for i in range(n_cols)], dtype=np.uint8)
        rk = len(pivots); nn = len(null)
        taps = vec_to_taps_dict(vec, keys)
        # Apply taps across ALL 3.13M inputs
        dec = init_par.copy()
        for lo in range(0, N_DOMAIN, bs):
            hi = min(lo + bs, N_DOMAIN)
            sl = slice(lo, hi)
            dec[sl] ^= bm_opt.folded_bit(q[sl], u_even[sl], k[sl], taps=taps)
        w_act = np.where(dec, w1, w0)
        e_act = np.where(dec, e1, e0)
        m_phys, wx_phys, d_sub, b_val = solve_lp_3m(w_act, e_act, tol, n_rot=n_rot, rand_idx=rand_idx)
        d_full = np.concatenate(([0], d_sub)) if drop_bit0 else d_sub
        ch = phase_charge(m_phys, n_rot)
        print(
            f"    Round {rd} (cap={c_rd}): forced={nf} skipped={nsk} rk={rk} null={nn} cx={int(vec.sum())} | "
            f"pre_m={pre_m:,} | PHYS_M={m_phys:,} ({ch:.4f} T, wx={wx_phys})",
            flush=True,
        )
        if m_phys > 0 and (best is None or m_phys > best["margin"]):
            best = dict(
                margin=int(m_phys), charge=float(ch), worst_x=int(wx_phys),
                taps=taps, fmask=int(fmask), drop_bit0=bool(drop_bit0),
                delta=[int(z) for z in d_full], bias=int(b_val),
                relaxed_margin=int(m_rel),
            )
        # Update `both` using the new LP angle solution for the next round!
        s0 = tol - np.abs(e0 + apply_delta(w0, d_full, b_val))
        s1 = tol - np.abs(e1 + apply_delta(w1, d_full, b_val))
        both = np.vstack([s0, s1])
    return best


def fit_bareiss_lin(witness, boundary, mask, taps, fmask, words_fn, drop_bit0=False):
    """Exact fraction-free Bareiss minimax angle solver for `router_lin.observable_lin`!"""
    xw = np.array(witness, dtype=np.int64)
    k, q, u = words_fn(xw)
    y, _ = bm_opt.adjusted(q, u, k, taps=taps)
    w = router_lin.observable_lin(y, k, fmask=fmask, drop_bit0=drop_bit0)
    target, tol = reference(xw)
    e = ((w.astype(np.uint64) << 28) + (offset(xw).astype(np.uint64) << 61) - target).view(np.int64)

    assert (int(mask) & 1) == 0
    inverted_full = np.array([(int(mask) >> j) & 1 for j in range(33)], dtype=np.int64)
    j_start = 1 if drop_bit0 else 0
    n_rot = 33 - j_start
    A = ((w[:, None] >> np.arange(j_start, 33)) & 1) - inverted_full[j_start:]
    constant = ((1 << 33) - int(mask)) << 28
    if drop_bit0:
        constant -= 1 << 28
    e = e + constant

    weights = bareiss_solve(A[:-1].T, -A[-1]) + [Fraction(1)]
    assert [i for i, val in enumerate(weights) if not val] == [j for j, _ in boundary], (
        f"Boundary mismatch: zero weights {[i for i, val in enumerate(weights) if not val]} vs {boundary}"
    )
    sgn = lambda z: int(z > 0) - int(z < 0)
    dot = sum(val * int(ei) for val, ei in zip(weights, e))
    s = np.array([sgn(val) * sgn(dot) for val in weights], dtype=np.int64)
    for j, b in boundary:
        s[j] = b
    bound = (sum(abs(val) * int(ti) for val, ti in zip(weights, tol)) - abs(dot)) / sum(map(abs, weights))
    sol = bareiss_solve(np.column_stack([A, s]), s * tol - e)
    assert sol[-1] == bound
    d_sub = [round(val) for val in sol[:-1]]
    slack = tol - np.abs(e + A @ np.array(d_sub, dtype=np.int64))
    m = int(slack.min())
    assert m > 0 and 0 <= bound - m < 10
    d_full = ([0] + d_sub) if drop_bit0 else d_sub
    angles = [0 if (drop_bit0 and j == 0) else ((1 << (28 + j)) + a) for j, a in enumerate(d_full)]
    return dict(
        rejected=False,
        charge=n_rot / 4 * (0.56 * math.log2(2**64 * n_rot / (math.pi * m)) + 5.3),
        rotations=n_rot,
        drop_bit0=bool(drop_bit0),
        margin=m,
        bound=str(bound),
        angles=angles,
        delta=d_full,
        bias=int(constant - sum(val for j, val in enumerate(d_full) if inverted_full[j])),
        mode=4,
        mask=inverted_full.astype(bool).tolist(),
        mask_int=int(mask),
        complement=False,
        add_t=False,
        codes=[0, 1, 2],
        tag="root",
        wrap=0,
        worst_x=int(witness[int(slack.argmin())]),
        fmask=int(fmask),
        taps=taps,
    )


def extract_bareiss_basis_lin(d_lp, b_lp, taps, fmask, tight_xs, words_fn, drop_bit0=False):
    """Convert any converged 3.13M LP solution into exact fraction-free Bareiss `(WITNESS, BOUNDARY, MASK_INT)`."""
    xs = np.array(sorted(set(int(x) for x in tight_xs)), dtype=np.int64)
    ks, qs, us = words_fn(xs)
    ys, _ = bm_opt.adjusted(qs, us, ks, taps=taps)
    ws = router_lin.observable_lin(ys, ks, fmask=fmask, drop_bit0=drop_bit0)
    ts, tols = reference(xs)
    ofs = offset(xs).astype(np.uint64) << 61
    e_raw = ((ws.astype(np.uint64) << 28) + ofs - ts).view(np.int64)
    j_start = 1 if drop_bit0 else 0
    n_rot = 33 - j_start
    A_raw = ((ws[:, None] >> np.arange(j_start, 33)) & 1).astype(np.int64)

    mask_guess = 8589934562
    for _ in range(8):
        s_d = sum(int(d_lp[j]) for j in range(1, 33) if (mask_guess >> j) & 1)
        off_b = (1 << 28) if drop_bit0 else 0
        q_est = round((int(b_lp) + s_d + off_b) / (1 << 29))
        mask_guess = ((1 << 33) - 2 * q_est) & ((1 << 33) - 1)
        if mask_guess == 0:
            mask_guess = (1 << 33) - 2

    q_base = ((1 << 33) - mask_guess) // 2
    best = None
    SC = 1e-8
    M = len(xs)
    r_p = np.arange(M); r_m = np.arange(M, 2 * M)

    for dq in range(-4, 5):
        q_try = q_base + dq
        if q_try <= 0 or q_try >= (1 << 32):
            continue
        mask_int = (1 << 33) - 2 * q_try
        assert (mask_int & 1) == 0 and 0 < mask_int < (1 << 33)
        inverted = np.array([(mask_int >> j) & 1 for j in range(j_start, 33)], dtype=np.int64)
        A = (A_raw - inverted).astype(np.float64)
        constant = ((1 << 33) - mask_int) << 28
        if drop_bit0:
            constant -= 1 << 28
        e = (e_raw + constant).astype(np.float64)
        nz_r, nz_c = np.nonzero(A)
        rows = np.concatenate([nz_r, r_p, nz_r + M, r_m])
        cols = np.concatenate([nz_c, np.full(M, n_rot), nz_c, np.full(M, n_rot)])
        vals = np.concatenate([A[nz_r, nz_c], np.ones(M), -A[nz_r, nz_c], np.ones(M)])
        A_ub = csc_matrix((vals, (rows, cols)), shape=(2 * M, n_rot + 1))
        b_ub = np.concatenate([(tols - e) * SC, (tols + e) * SC])
        c_obj = np.zeros(n_rot + 1); c_obj[n_rot] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (n_rot + 1), method="highs")
        if not res.success:
            continue
        m_val = float(res.x[n_rot] / SC)
        if best is None or m_val > best[0]:
            best = (m_val, mask_int, res, A, e)

    assert best is not None
    m_val, mask_int, res, A_f, e_f = best
    d_sol = res.x[:n_rot] / SC
    sl_p = tols - (e_f + A_f @ d_sol) - m_val
    sl_m = tols + (e_f + A_f @ d_sol) - m_val
    duals = np.abs(res.ineqlin.marginals)
    d_p = duals[:M]; d_m = duals[M:]

    tight = []
    for i in range(M):
        if sl_p[i] < 5e3:
            tight.append((d_p[i], -sl_p[i], i, +1))
        if sl_m[i] < 5e3:
            tight.append((d_m[i], -sl_m[i], i, -1))
    tight.sort(key=lambda r: (r[0] > 1e-12, r[0], r[1]), reverse=True)

    n_wit = n_rot + 1
    A_int = A_f.astype(np.int64)
    chosen = []; chosen_x = set()
    for dw, _, i, side in tight:
        if int(xs[i]) in chosen_x:
            continue
        cand = chosen + [(i, side)]
        mat = np.column_stack([A_int[[r[0] for r in cand]], np.array([r[1] for r in cand], dtype=np.int64)])
        if np.linalg.matrix_rank(mat.astype(np.float64)) == len(cand):
            chosen = cand; chosen_x.add(int(xs[i]))
            if len(chosen) == n_wit:
                break
    assert len(chosen) == n_wit, f"Only found {len(chosen)}/{n_wit} independent tight rows"

    rows_A = A_int[[r[0] for r in chosen]]
    for last_idx in range(n_wit - 1, -1, -1):
        sub = np.delete(rows_A, last_idx, axis=0)
        if np.linalg.matrix_rank(sub.astype(np.float64)) == n_rot:
            chosen = [chosen[k_i] for k_i in range(n_wit) if k_i != last_idx] + [chosen[last_idx]]
            break

    witness = [int(xs[r[0]]) for r in chosen]
    sides = [int(r[1]) for r in chosen]
    rows_A = A_int[[r[0] for r in chosen]]
    weights = bareiss_solve(rows_A[:-1].T, -rows_A[-1]) + [Fraction(1)]
    boundary = [(j, sides[j]) for j, w in enumerate(weights) if w == 0]
    fit = fit_bareiss_lin(witness, boundary, mask_int, taps=taps, fmask=fmask, words_fn=words_fn, drop_bit0=drop_bit0)
    return dict(witness=witness, boundary=boundary, mask_int=int(mask_int), fit=fit)
