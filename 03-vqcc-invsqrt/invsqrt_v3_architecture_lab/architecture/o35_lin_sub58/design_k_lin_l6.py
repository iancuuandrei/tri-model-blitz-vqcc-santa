# SPDX-License-Identifier: Apache-2.0
"""Design & 3,133,452-input physical-tap verify ZERO-CUBIC-AND Walsh-Hadamard curves
for Q=35 m=6 DIV1_lin + DIV2:
  - Track A (L=6, 6+3, FRONT = 630.50 T): F1=5_dm1_s + D2_dm1_s
  - Track B (L=7, 7+3, FRONT = 649.00 T): F1=5_mux_s + D2_dm1_s
  - Track C (L=7, 7+3, FRONT = 646.00 T): F1=5_dm1_1ms + D2_mux19_s

Structure of H(T) = 3 * Q_0(T) + H_cub_rem(T):
  - Q_0(T) = const0 - sum_{i+j<=13} 2^{13-i-j} (Z_i ^ Z_j) - q_b(i+j=14)
    (ONLY 5 square rows row(1..5) + Z6^Z7 cin + 3 MAJs for i+j=14!)
  - H_cub_rem(T) = MILP-fitted zero-cubic-AND Walsh-Hadamard linear + triplet sum + r_b + optional i+j=15!
    Runs BEFORE DIV3 on 8-bit accumulator (C=4..5, 0 ghosts, Astra #69 stash on row 1)!
"""
from __future__ import annotations

import os, sys, time, json, random
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scipy.optimize as _sopt
_orig_lp = _sopt.linprog
def _clean_lp(*a, **kw):
    kw.pop("options", None)
    return _orig_lp(*a, **kw)
import short_parity, round_lp
short_parity.linprog = _clean_lp
round_lp.linprog = _clean_lp

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from short_parity import lp, apply, N, objective
from round_lp import fit
from short_body import inputs as body_inputs
from verify_full_domain_taps import batches, BASE_CFG, check_backend_scale
from screen_v2 import z_bits
from phase1_screen import check_o35_end_invariants, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param, div2_m6_param


def build_or_load_front_db(tag, F1, d1mu, jp1, d2mu, j12):
    p_file = HERE / f"db_{tag}.npy"
    if p_file.exists():
        return np.load(p_file, mmap_mode="r")
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    sx = np.where(k <= 7, 0, k - 7)
    _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=d1mu, jpre1_mode=jp1)
    _, Pr, w2 = div2_m6_param(q, D, 20, 0, F2=1, mux_upto=d2mu, j12_mode=j12)
    assert not w1 and not w2
    P = Pr ^ sx
    db = np.empty(MAX_X, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    db["q"] = q; db["k"] = k; db["p"] = P
    np.save(p_file, db)
    return np.load(p_file, mmap_mode="r")


def compute_exact_q0_and_target(L, keep_14=6, keep_15=0):
    """For L in {6, 7} (B = 20 - L):
    Decomposes H_exact(T) = 2^26 * (1/sqrt(1-2p) - 1 - p) into:
      3 * Q0(T)  (where Q0 has ONLY i+j <= 13 plus q_b = sum_{i+j=14} >> 1!)
      + H_rem_exact(T) = H_exact(T) - 3 * Q0(T)  (to be fitted by zero-AND Walsh-Hadamard!)
    Wait: check exact const of 3/2 * H_sq_1(T)!
    """
    B = 20 - L
    hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)  # Z[1..B]

    # Sum of integer terms i+j <= 13 in Q0: sum_{i<j, i+j<=13} 2^{13-i-j} (Z[i] ^ Z[j])
    q0_neg = np.zeros(len(t_grid), dtype=np.int64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                q0_neg += (Z[i] ^ Z[j]) << (13 - i - j)
    # Pairs at i+j == 14: (1,13), (2,12), (3,11), (4,10), (5,9), (6,8)
    p14 = [(i, 14 - i) for i in range(1, 7) if 14 - i <= B][:keep_14]
    s14 = np.zeros(len(t_grid), dtype=np.int64)
    for i, j in p14:
        s14 += (Z[i] ^ Z[j])
    # Exact split: s14 = 2 * q_b + r_b! (3/2 * s14 = 3 * q_b + 1.5 * r_b!)
    q_b = s14 >> 1
    r_b = s14 & 1

    # Optional pairs at i+j == 15: (1,14), (2,13), (3,12), (4,11), (5,10), (6,9), (7,8)
    p15 = [(i, 15 - i) for i in range(1, 8) if 15 - i <= B][:keep_15]
    s15 = np.zeros(len(t_grid), dtype=np.int64)
    for i, j in p15:
        s15 += (Z[i] ^ Z[j])

    # Q0 = const0 - q0_neg - q_b; pick const0 = 2048 so 3 * const0 = 6144 (~max H_sq = 6144!)
    Q0 = 2048 - q0_neg - q_b

    # Exact H_lin(T)
    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_exact = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)

    # Remainder after 3 * Q0 AND (-r_b - s15 * 0.75) -> fit cubic + small residual!
    # Notice: -1.5 * r_b = -2*r_b + 0.5*r_b or -r_b - 0.5*r_b! Let MILP choose integer weight of r_b & s15 too!
    rem_exact = H_exact - 3.0 * Q0
    return t_grid, Z, Q0, r_b, s15, H_exact, rem_exact


def fit_walsh_cubic_milp(t_grid, Z, rem_exact, r_b, s15, t_max_leg, n_lin=9, max_tri_sum=10, use_rb=True, use_s15=False):
    """Exact MILP fitting `rem_exact` on legal bins `|T| <= t_max_leg` using ONLY:
      - constant c0
      - linear Z[1..n_lin]
      - parity triplets Z[i]^Z[j]^Z[k] with 1 <= i < j < k and i+j+k <= max_tri_sum (ZERO cubic ANDs!)
      - optional r_b (1 affine bit!) and s15 (sum of i+j=15 pairs!)
    Returns exact integer weights and worst-case error in H-units!
    """
    B = len(Z) - 1
    hn = 1 << (B - 1)
    # Use ONLY legal T bins (and subsample to speed up MILP: 2048 worst/uniform + exact check on all!)
    leg_mask = np.abs(t_grid) <= t_max_leg
    # Build feature list
    feats = [("const", np.ones(len(t_grid), dtype=np.int64))]
    for k in range(1, min(n_lin, B) + 1):
        feats.append((f"Z{k}", Z[k]))
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            for k in range(j + 1, B + 1):
                if i + j + k <= max_tri_sum and k <= B:
                    feats.append((f"t{i}_{j}_{k}", Z[i] ^ Z[j] ^ Z[k]))
    if use_rb:
        feats.append(("r_b", r_b))
    if use_s15:
        feats.append(("s15", s15))

    names = [f[0] for f in feats]
    X_full = np.column_stack([f[1].astype(np.float64) for f in feats])
    nf = len(feats)

    # First solve continuous L_inf (LP) on ALL legal bins to get tight initial support, then MILP on active set!
    idx_leg = np.flatnonzero(leg_mask)
    # Notice rem_exact is nearly smooth except for r_b (which depends on Z[1..13]) and s15!
    # Actually: because rem_exact = (cubic + quartic of T) - 1.5*r_b - 0.75*s15_all + O(0.1),
    # if we subtract (-1.5*r_b - 0.75*s15_true) first, the cubic part ONLY depends on top 9 bits of T!
    # Even better: solve MILP directly on a stratified 600-bin sample + cutting-plane refinement (3 rounds, <3s total!)
    rng = np.random.default_rng(2026)
    sub = np.unique(np.r_[
        idx_leg[:64], idx_leg[-64:],
        idx_leg[::max(1, len(idx_leg) // 500)],
        rng.choice(idx_leg, min(300, len(idx_leg)), replace=False),
    ])

    best_w = None
    for rnd in range(4):
        Xs = X_full[sub]; ys = rem_exact[sub]
        m_sub = len(sub)
        A = np.vstack([
            np.column_stack([Xs, -np.ones(m_sub)]),
            np.column_stack([-Xs, -np.ones(m_sub)]),
        ])
        ub_c = np.concatenate([ys, -ys])
        lb_c = np.full(2 * m_sub, -np.inf)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integ = np.ones(nf + 1); integ[-1] = 0
        vlo = np.full(nf + 1, -200.0); vhi = np.full(nf + 1, 200.0)
        vlo[-1] = 0.0; vhi[-1] = 50.0
        # Constrain r_b to [-2, 0] and s15 to [-1, 0] if present
        for fi, nm in enumerate(names):
            if nm == "r_b": vlo[fi], vhi[fi] = -2.0, 0.0
            if nm == "s15": vlo[fi], vhi[fi] = -1.0, 0.0
        res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi),
                   constraints=LinearConstraint(A, lb_c, ub_c),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-3))
        assert res.x is not None
        w_int = np.rint(res.x[:nf]).astype(np.int64)
        pred_all = (X_full[idx_leg] @ w_int)
        err_all = np.abs(pred_all - rem_exact[idx_leg])
        worst_err = float(err_all.max())
        best_w = w_int
        if worst_err - float(res.x[-1]) < 0.05:
            break
        add = idx_leg[np.argsort(-err_all)[:80]]
        sub = np.union1d(sub, add)

    H_rem = (X_full @ best_w).astype(np.int64)
    terms = {names[i]: int(best_w[i]) for i in range(nf) if best_w[i] != 0}
    return H_rem, terms, worst_err


def solve_greedy_gf2(A_mat, target, both_ix, old_ix, seed=2026):
    n_rows, n_cols = A_mat.shape
    pivots = {}
    row_ints = [sum((int(A_mat[r, c]) << c) for c in range(n_cols)) for r in range(n_rows)]
    for r in range(n_rows):
        x = row_ints[r]; b = int(target[r])
        while x:
            lsb = (x & -x).bit_length() - 1
            if lsb in pivots:
                pv, pb = pivots[lsb]; x ^= pv; b ^= pb
            else:
                break
        if x != 0:
            pivots[(x & -x).bit_length() - 1] = (x, b)
            if len(pivots) == n_cols: break
    rref = dict(pivots)
    for col in sorted(rref.keys()):
        v, b = rref[col]
        for col2 in list(rref.keys()):
            if col2 != col and ((rref[col2][0] >> col) & 1):
                v2, b2 = rref[col2]; rref[col2] = (v2 ^ v, b2 ^ b)
    s_mask = sum((1 << col) for col, (_, b) in rref.items() if b)
    null = []
    for fc in [c for c in range(n_cols) if c not in rref]:
        nv = (1 << fc) | sum((1 << col) for col, (v, _) in rref.items() if (v >> fc) & 1)
        null.append(nv)
    rng = random.Random(seed)
    def eval_sm(sm):
        u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
        pred = np.bitwise_xor.reduce(A_mat[:, u_idx], 1) if u_idx else np.zeros(n_rows, dtype=np.int64)
        return int(np.where(old_ix ^ pred, both_ix[1], both_ix[0]).min())
    best_sm = s_mask; best_m = eval_sm(s_mask)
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
                cm = eval_sm(sm ^ nv)
                if cm > cur_m: sm ^= nv; cur_m = cm; improved = True
        if cur_m > best_m: best_m, best_sm = cur_m, sm
    return best_sm, best_m


def check_lift_decodability(P, H_tab, L, c_bits=3):
    """Check how many top magnitude bits of T uniquely determine (C >> c_bits) given (C & ((1<<c_bits)-1))!"""
    B = 20 - L; hn = 1 << (B - 1)
    T = P >> L
    L_val = P & ((1 << L) - 1)
    H_val = H_tab[T + hn]
    C = (L_val + H_val) >> L
    c_mod = C & ((1 << c_bits) - 1)
    c_hi = C >> c_bits
    # Also check over ALL legal T_new = T + C (for reverse recovery!)
    T_new = T + C
    sign_flips = int(np.sum((T < 0) != (T_new < 0)))
    mag_T = np.where(T < 0, ~T, T)
    mag_Tn = np.where(T_new < 0, ~T_new, T_new)
    res = dict(C_range=[int(C.min()), int(C.max())], c_hi_range=[int(c_hi.min()), int(c_hi.max())], sign_flips=sign_flips)
    for nm, mg in [("fwd_T", mag_T), ("rev_Tnew", mag_Tn)]:
        for k_bits in range(3, 9):
            top = mg >> (B - 1 - k_bits)
            keys = (top << c_bits) | c_mod
            # Check conflicts via sorting unique pairs (key, c_hi)
            pairs = np.unique((keys << 8) | (c_hi + 16))
            uniq_keys = pairs >> 8
            if len(np.unique(uniq_keys)) == len(pairs):
                res[f"{nm}_min_k"] = k_bits
                res[f"{nm}_states"] = len(pairs)
                break
        else:
            res[f"{nm}_min_k"] = None
    return res


def full_physical_verify(name, db, front_T, L, H_tab, ref):
    t0 = time.perf_counter()
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; hn = 1 << (B - 1); old = (p >> L) & 1
    fe = 2 * H_tab[(p >> L) + hn]
    u_even = 2 * p + fe
    umin, umax = int(u_even.min()), int((u_even | 1).max())
    if umin < -(1 << 20) or umax >= (1 << 20):
        print(f"  [OVF] {name}: U=[{umin},{umax}]", flush=True)
        return None
    inv_bad = check_o35_end_invariants(q, u_even)
    if inv_bad:
        print(f"  [INV_BAD] {name}: {inv_bad}", flush=True)
        return None

    lift_info = check_lift_decodability(p, H_tab, L, c_bits=3)

    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T_mod.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T_mod.obs_standard(y1, ks)
    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    sol_rel, both = fit([w0, w1], er, ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [REL FAIL] {name}: m_rel={m_rel:,}", flush=True)
        return None

    best_fit = None; best_used = None; best_dec = None
    for rnd in range(4):
        mins = both.min(0); lim = int(both.max(0).min())
        ix = np.flatnonzero(mins < lim)
        ord_a = np.argsort(mins[ix])
        ix = ix[ord_a[:min(len(ord_a), 10000)]]
        keys, A_mat = body_inputs(db[ix], u_even[ix])
        tgt = both[:, ix].argmax(0) ^ old[ix]
        sm, _ = solve_greedy_gf2(A_mat, tgt, both[:, ix], old[ix], seed=2026 + 13 * rnd)
        used = [keys[i] for i in range(len(keys)) if (sm >> i) & 1]
        u_idx = [i for i in range(len(keys)) if (sm >> i) & 1]
        dec = old.copy()
        if u_idx:
            for sl in batches():
                _, A1 = body_inputs(db[sl], u_even[sl])
                dec[sl] ^= np.bitwise_xor.reduce(A1[:, u_idx], 1)
        w_fin = np.where(dec, w1, w0)
        ff = lp(w_fin, sol_rel, ref, 0)
        if ff.get("margin", -1) > 0 and ff.get("failures", 1) == 0 and ff.get("bias", 1) == 0:
            if best_fit is None or ff["phase"] < best_fit["phase"]:
                best_fit = ff; best_used = used; best_dec = dec
        if "delta" in ff:
            dc = ff["delta"]
            both = np.array([ref["tol"] - np.abs(er[b] + apply(w, dc)) for b, w in enumerate((w0, w1))])
        else:
            break

    if best_fit is None:
        print(f"  [PHYS FAIL] {name}: rel={m_rel:,}", flush=True)
        return None

    y255, r255 = E.main_m(q[:255], u_even[:255] | best_dec[:255], 6)
    sc_rk, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)
    ph = float(best_fit["phase"])
    outer = front_T + 500.50 + ph
    bud = 58000.0 / 35.0 - outer
    print(
        f"  [PHYS PASS!] {name:34s} | REL={m_rel/1e6:+5.1f}M -> PHYS={best_fit['margin']/1e6:+5.1f}M (ph={ph:7.3f}T, cx={len(best_used):2d}, sc={sc_rk}) | "
        f"OUT={outer:7.2f}T | BUD={bud:6.2f}T | LIFT={lift_info} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        name=name, front_T=front_T, L=L, rel_margin=m_rel, phys_margin=int(best_fit["margin"]),
        phase=ph, outer_T=outer, bud_58k=bud, cx=len(best_used), sc_rk=sc_rk, sc_lo=sc_lo,
        lift_info=lift_info, cnot=[[t, int(b)] for t, b in best_used], phase_fit=best_fit,
    )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    print("=== 1. Building / loading exact 3.13M frontend databases ===", flush=True)
    db_630 = build_or_load_front_db("f5dm1s_d2dm1s",    5, 0,  "s",   0,  "s")
    db_649 = build_or_load_front_db("f5muxs_d2dm1s",    5, 19, "s",   0,  "s")
    db_646 = build_or_load_front_db("f5dm1_1ms_d2m19",  5, 0,  "1ms", 19, "s")

    results = []
    for L, db, fT, tag_f in [
        (6, db_630, 630.50, "630T_L6"),
        (7, db_649, 649.00, "649T_L7"),
        (7, db_646, 646.00, "646T_L7"),
    ]:
        p = db["p"].astype(np.int64)
        t_max_leg = int(np.max(np.abs(p >> L)))
        print(f"\n=== 2. Fitting Zero-Cubic-AND Walsh-Hadamard Curves for {tag_f} (L={L}, |T|<={t_max_leg}) ===", flush=True)
        for keep15, max_ts, n_lin in [
            (0, 10, 8),
            (0, 11, 9),
            (6 if L == 6 else 5, 11, 9),
        ]:
            t_grid, Z, Q0, r_b, s15, H_ex, rem_ex = compute_exact_q0_and_target(L, keep_14=6, keep_15=keep15)
            H_rem, terms, w_err = fit_walsh_cubic_milp(
                t_grid, Z, rem_ex, r_b, s15, t_max_leg,
                n_lin=n_lin, max_tri_sum=max_ts, use_rb=True, use_s15=(keep15 > 0),
            )
            H_tot = 3 * Q0 + H_rem
            # Check top-bin overflow and shift c0 by -1 if needed
            hn = 1 << (20 - L - 1)
            umax = int((2 * p + 2 * H_tot[(p >> L) + hn]).max())
            if umax > 1048574:
                shift_h = -((umax - 1048574 + 1) // 2)
                H_tot = H_tot + shift_h
                terms["const"] = terms.get("const", 0) + shift_h
            n_tri = sum(1 for k in terms if k.startswith("t"))
            print(f"  MILP {tag_f}_k15={keep15}_ts{max_ts}: max|err|={w_err:.3f} H | n_terms={len(terms)} (n_tri={n_tri}) | terms={terms}", flush=True)
            nm = f"{tag_f}_k15_{keep15}_ts{max_ts}"
            r = full_physical_verify(nm, db, fT, L, H_tot, ref)
            if r is not None:
                r["terms"] = terms; r["w_err_H"] = round(w_err, 4); r["keep15"] = keep15
                np.save(HERE / f"H_{nm}.npy", H_tot)
                results.append(r)

    (HERE / "k_lin_physical_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s. {len(results)} curves passed FULL 3.13M physical tap verification!", flush=True)


if __name__ == "__main__":
    main()
