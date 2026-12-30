# SPDX-License-Identifier: Apache-2.0
"""FIXED full 3,133,452-input physical-tap verification of Mod-3x Sandwiched curves:
  Fixes TWO critical bugs from v1:
    1. `full_physical_verify` now seeds `coef` via `eval_relaxed_m6` (NOT stale continued-root `BASE_CFG`!)
       before calling `round_lp.fit` + greedy GF(2) physical CNOT taps!
    2. Adds `m8` (0 extra ANDs!) and `scale_mul = 2` (half-H precision -> NO double-rounding!)
       to `4q_2and`, `4q_3and`, `oct8`, PLUS tests zero-AND Walsh-Hadamard `ts=11, 12`!
"""
from __future__ import annotations

import os, sys, time, json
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
from short_parity import lp, apply, N
from round_lp import fit
from short_body import inputs as body_inputs
from verify_full_domain_taps import batches, check_backend_scale
from screen_v2 import z_bits
from phase1_screen import check_o35_end_invariants, solve_lp_m6
from design_k_lin_l6 import build_or_load_front_db, check_lift_decodability, solve_greedy_gf2


def fit_4q_m8(n_and=2, scale_mul=2):
    """Exact per-quarter MILP with m3..m8 (256 bins!) + n_and inner ANDs at `scale_mul` (1=H, 2=half-H)."""
    fnames = ["1", "m3", "m4", "m5", "m6", "m7", "m8"]
    if n_and >= 1: fnames.append("p34")
    if n_and >= 2: fnames.append("p35")
    if n_and >= 3: fnames.append("p45")
    nf = len(fnames)
    out = {}; worst = 0.0
    for q in (0, 1, 2, 3):
        rows, lo_t, hi_t = [], [], []
        for w in range(64):
            b = 64 * q + w
            x0 = b / 256.0
            x1 = min((b + 1) / 256.0, 520224.0 / 524288.0)
            if x0 > x1: continue
            m3 = (w >> 5) & 1; m4 = (w >> 4) & 1; m5 = (w >> 3) & 1; m6 = (w >> 2) & 1; m7 = (w >> 1) & 1; m8 = w & 1
            feat = [1, m3, m4, m5, m6, m7, m8]
            if n_and >= 1: feat.append(m3 & m4)
            if n_and >= 2: feat.append(m3 & m5)
            if n_and >= 3: feat.append(m4 & m5)
            rows.append(feat)
            lo_t.append(scale_mul * 80.0 * (x0 ** 3))
            hi_t.append(scale_mul * 80.0 * (x1 ** 3))
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t); nb = len(rows)
        A = np.vstack([np.column_stack([X, -np.ones(nb)]), np.column_stack([-X, -np.ones(nb)])])
        ub = np.concatenate([lo_t, -hi_t]); lb = np.full(2 * nb, -np.inf)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integ = np.ones(nf + 1); integ[-1] = 0
        vlo = np.full(nf + 1, -2.0 * scale_mul); vhi = np.full(nf + 1, 60.0 * scale_mul)
        vlo[-1] = 0.0; vhi[-1] = 10.0 * scale_mul
        res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None
        c_int = np.rint(res.x[:nf]).astype(int)
        worst = max(worst, float(res.x[-1]) / scale_mul)
        out[q] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst


def fit_oct8_m8(scale_mul=2):
    """Exact 8-octant PURELY PIECEWISE-LINEAR MILP with m4..m8 (256 bins, 0 inner ANDs!)."""
    fnames = ["1", "m4", "m5", "m6", "m7", "m8"]
    nf = len(fnames)
    out = {}; worst = 0.0
    for oc in range(8):
        rows, lo_t, hi_t = [], [], []
        for w in range(32):
            b = 32 * oc + w
            x0 = b / 256.0
            x1 = min((b + 1) / 256.0, 520224.0 / 524288.0)
            if x0 > x1: continue
            m4 = (w >> 4) & 1; m5 = (w >> 3) & 1; m6 = (w >> 2) & 1; m7 = (w >> 1) & 1; m8 = w & 1
            rows.append([1, m4, m5, m6, m7, m8])
            lo_t.append(scale_mul * 80.0 * (x0 ** 3))
            hi_t.append(scale_mul * 80.0 * (x1 ** 3))
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t); nb = len(rows)
        A = np.vstack([np.column_stack([X, -np.ones(nb)]), np.column_stack([-X, -np.ones(nb)])])
        ub = np.concatenate([lo_t, -hi_t]); lb = np.full(2 * nb, -np.inf)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integ = np.ones(nf + 1); integ[-1] = 0
        vlo = np.full(nf + 1, -2.0 * scale_mul); vhi = np.full(nf + 1, 70.0 * scale_mul)
        vlo[-1] = 0.0; vhi[-1] = 10.0 * scale_mul
        res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None
        c_int = np.rint(res.x[:nf]).astype(int)
        worst = max(worst, float(res.x[-1]) / scale_mul)
        out[oc] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst


def build_curve_v2(L, keep_14, keep_15, keep_16, ctype, spec=None, scale_mul=2, off_shift=0, use_q4=True):
    B = 20 - L; hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)

    q0_neg = np.zeros(len(t_grid), dtype=np.int64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                q0_neg += (Z[i] ^ Z[j]) << (13 - i - j)

    p14 = [(i, 14 - i) for i in range(1, 7) if 14 - i <= B][:keep_14]
    s14 = sum((Z[i] ^ Z[j]) for i, j in p14) if p14 else np.zeros(len(t_grid), dtype=np.int64)
    p15 = [(i, 15 - i) for i in range(1, 8) if 15 - i <= B][:keep_15]
    s15 = sum((Z[i] ^ Z[j]) for i, j in p15) if p15 else np.zeros(len(t_grid), dtype=np.int64)
    p16 = [(i, 16 - i) for i in range(1, 8) if 16 - i <= B][:keep_16]
    s16 = sum((Z[i] ^ Z[j]) for i, j in p16) if p16 else np.zeros(len(t_grid), dtype=np.int64)

    q_b = s14 >> 1; r_b = s14 & 1
    Q0 = 2048 - q0_neg - q_b

    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_exact = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)

    # Cubic in quarter-H units (4 * H_cubic)!
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 10)]
    q4_qH = (4 * (m[1] & m[2] & m[3])) if use_q4 else 0

    if ctype == "walsh11" or ctype == "walsh12":
        max_ts = 11 if ctype == "walsh11" else 12
        lw = {1: 160, 2: 140, 3: 78, 4: 40, 5: 20, 6: 10, 7: 5, 8: 2, 9: 1}
        tw = {6: 60, 7: 30, 8: 15, 9: 8, 10: 4, 11: 2, 12: 1}
        C_qH = np.zeros(len(t_grid), dtype=np.int64)
        for j, w in lw.items():
            if j <= B: C_qH -= w * Z[j]
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                for k in range(j + 1, B + 1):
                    s = i + j + k
                    if s <= max_ts and k <= B and s in tw:
                        C_qH -= tw[s] * (Z[i] ^ Z[j] ^ Z[k])
        C_qH = C_qH + q4_qH
    elif ctype.startswith("4q"):
        q_idx = 2 * m[1] + m[2]
        p34 = m[3] & m[4]; p35 = m[3] & m[5]; p45 = m[4] & m[5]
        mag = np.zeros_like(z1)
        for qv in (0, 1, 2, 3):
            d = spec[qv]
            expr = (d["1"] + d["m3"] * m[3] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6]
                    + d["m7"] * m[7] + d["m8"] * m[8]
                    + d.get("p34", 0) * p34 + d.get("p35", 0) * p35 + d.get("p45", 0) * p45)
            mag = np.where(q_idx == qv, expr, mag)
        C_qH = (4 // scale_mul) * sgn * mag + q4_qH
    elif ctype == "oct8":
        oc_idx = 4 * m[1] + 2 * m[2] + m[3]
        mag = np.zeros_like(z1)
        for oc in range(8):
            d = spec[oc]
            expr = d["1"] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6] + d["m7"] * m[7] + d["m8"] * m[8]
            mag = np.where(oc_idx == oc, expr, mag)
        C_qH = (4 // scale_mul) * sgn * mag + q4_qH
    else:
        raise ValueError(ctype)

    raw_qH = C_qH - 6 * r_b - 3 * s15 - (s16 + (s16 >> 1))
    leg = np.abs(t_grid) <= (520224 >> L)
    diff_qH = 4.0 * (H_exact[leg] - 3.0 * Q0[leg]) - raw_qH[leg]
    c0 = int(round(0.5 * (diff_qH.min() + diff_qH.max()) + 1.5)) + off_shift
    H_rem = (raw_qH + c0) >> 2
    H_tot = 3 * Q0 + H_rem
    err = H_tot[leg] - H_exact[leg]
    return H_tot, dict(
        c0=c0, k14=keep_14, k15=keep_15, k16=keep_16, ctype=ctype,
        max_abs_err=round(float(np.abs(err).max()), 4),
        err_range=[round(float(err.min()), 4), round(float(err.max()), 4)],
        rms=round(float(np.sqrt(np.mean(err**2))), 4),
    )


def verify_physical_fixed(name, db, front_T, L, H_tab, ref):
    """FIXED full 3.13M physical-tap verifier: seeds coef from fresh zero-bias LP (NOT stale BASE_CFG!)."""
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

    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T_mod.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T_mod.obs_standard(y1, ks)
    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    tol = ref["tol"]

    # Seed coef freshly using median-picked parity + 3 rounds of relaxed LP!
    wb = np.where(np.abs(er[1]) < np.abs(er[0]), w1, w0)
    m_seed, _, _, d_seed, _ = solve_lp_m6(wb, ref["ref"], tol, n_rot=33, bias_zero=True)
    if d_seed is None:
        print(f"  [SEED FAIL] {name}: m_seed={m_seed:,}", flush=True)
        return None
    init_cfg = dict(delta=d_seed.tolist(), bias=0, mask=0)
    # 2 rounds of round_lp.fit to get exact global relaxed optimum!
    sol_rel, both = fit([w0, w1], er, tol, init_cfg, allow=True, mask=0)
    sol_rel, both = fit([w0, w1], er, tol, sol_rel, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [REL FAIL] {name}: m_rel={m_rel:,}", flush=True)
        return None

    # Physical CNOT tap solve (4 rounds greedy GF(2) + nullspace + LP refit)!
    best_fit = None; best_used = None; best_dec = None
    for rnd in range(4):
        mins = both.min(0); lim = int(both.max(0).min())
        ix = np.flatnonzero(mins < lim)
        ord_a = np.argsort(mins[ix])
        ix = ix[ord_a[:min(len(ord_a), 12000)]]
        keys, A_mat = body_inputs(db[ix], u_even[ix])
        tgt = both[:, ix].argmax(0) ^ old[ix]
        sm, _ = solve_greedy_gf2(A_mat, tgt, both[:, ix], old[ix], seed=2026 + 17 * rnd)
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
            both = np.array([tol - np.abs(er[b] + apply(w, dc)) for b, w in enumerate((w0, w1))])
        else:
            break

    if best_fit is None:
        print(f"  [PHYS FAIL] {name}: rel={m_rel:,}", flush=True)
        return None

    lift3 = check_lift_decodability(p, H_tab, L, c_bits=3)
    lift2 = check_lift_decodability(p, H_tab, L, c_bits=2) if L == 7 else None
    y255, r255 = E.main_m(q[:255], u_even[:255] | best_dec[:255], 6)
    sc_rk, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)
    ph = float(best_fit["phase"])
    outer = front_T + 500.50 + ph
    bud = 58000.0 / 35.0 - outer
    print(
        f"  [PHYS PASS!] {name:34s} | REL={m_rel/1e6:+5.1f}M -> PHYS={best_fit['margin']/1e6:+5.1f}M (ph={ph:7.3f}T, cx={len(best_used):2d}, sc={sc_rk}) | "
        f"OUT={outer:7.2f}T | BUD={bud:6.2f}T! ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    print(f"      LIFT(+3): {lift3}" + (f" | LIFT(+2): {lift2}" if lift2 else ""), flush=True)
    return dict(
        name=name, front_T=front_T, L=L, rel_margin=m_rel, phys_margin=int(best_fit["margin"]),
        phase=ph, outer_T=outer, bud_58k=bud, cx=len(best_used), sc_rk=sc_rk, sc_lo=sc_lo,
        lift3=lift3, lift2=lift2, cnot=[[t, int(b)] for t, b in best_used], phase_fit=best_fit,
    )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    print("=== 1. FIT HALF-H (`scale_mul=2`) m8 CUBICS ===", flush=True)
    s_4q2, w_4q2 = fit_4q_m8(n_and=2, scale_mul=2)
    s_4q3, w_4q3 = fit_4q_m8(n_and=3, scale_mul=2)
    s_oct8, w_oct8 = fit_oct8_m8(scale_mul=2)
    print(f"  4q_2and (m8, 1/2H): max_err={w_4q2:.3f} H", flush=True)
    print(f"  4q_3and (m8, 1/2H): max_err={w_4q3:.3f} H", flush=True)
    print(f"  oct8    (m8, 1/2H): max_err={w_oct8:.3f} H", flush=True)
    bank = {"4q_2and": s_4q2, "4q_3and": s_4q3, "oct8": s_oct8, "walsh11": None, "walsh12": None}

    print("\n=== 2. CHECK APPROXIMATION ERROR ===", flush=True)
    for L in (7, 6):
        for k15, k16, ct in [
            (6 if L == 7 else 7, 0, "oct8"),
            (6 if L == 7 else 7, 5, "oct8"),
            (6 if L == 7 else 7, 5, "4q_2and"),
            (6 if L == 7 else 7, 5, "4q_3and"),
            (6 if L == 7 else 7, 5, "walsh11"),
            (6 if L == 7 else 7, 5, "walsh12"),
        ]:
            _, info = build_curve_v2(L, 6, k15, k16, ct, bank[ct])
            print(f"  L={L} k15={k15} k16={k16} {ct:8s}: max|err|={info['max_abs_err']:.3f} H {info['err_range']} rms={info['rms']:.3f} H", flush=True)

    print("\n=== 3. FULL 3,133,452-INPUT PHYSICAL CNOT TAP VERIFICATION (FIXED SEED!) ===", flush=True)
    db_630 = build_or_load_front_db("f5dm1s_d2dm1s",   5, 0,  "s",   0,  "s")
    db_641 = build_or_load_front_db("f5m17s_d2dm1s",   5, 17, "s",   0,  "s")
    db_644 = build_or_load_front_db("f5dm1_1ms_d2m18", 5, 0,  "1ms", 18, "s")
    db_646 = build_or_load_front_db("f5dm1_1ms_d2m19", 5, 0,  "1ms", 19, "s")
    db_649 = build_or_load_front_db("f5muxs_d2dm1s",   5, 19, "s",   0,  "s")
    db_664 = build_or_load_front_db("f5muxs_d2m19s",   5, 19, "s",   19, "s")

    tests = [
        ("646T_L7", db_646, 646.00, 7, 6, 5, "oct8"),
        ("646T_L7", db_646, 646.00, 7, 6, 5, "4q_2and"),
        ("646T_L7", db_646, 646.00, 7, 6, 5, "walsh11"),
        ("644T_L7", db_644, 644.00, 7, 6, 5, "oct8"),
        ("641T_L7", db_641, 641.50, 7, 6, 5, "oct8"),
        ("649T_L7", db_649, 649.00, 7, 6, 5, "oct8"),
        ("649T_L7", db_649, 649.00, 7, 6, 5, "4q_2and"),
        ("649T_L7", db_649, 649.00, 7, 6, 5, "walsh11"),
        ("649T_L7", db_649, 649.00, 7, 6, 0, "oct8"),
        ("664T_L7", db_664, 664.50, 7, 6, 5, "walsh11"),
        ("664T_L7", db_664, 664.50, 7, 6, 0, "walsh11"),
        ("630T_L6", db_630, 630.50, 6, 7, 5, "oct8"),
        ("630T_L6", db_630, 630.50, 6, 7, 5, "walsh11"),
    ]

    results = []
    for tag_f, db, fT, L, k15, k16, ct in tests:
        p = db["p"].astype(np.int64); hn = 1 << (20 - L - 1)
        H_tot, info = build_curve_v2(L, 6, k15, k16, ct, bank[ct])
        if int((2 * p + 2 * H_tot[(p >> L) + hn]).max()) > 1048574:
            for sh in (-2, -4, -6, -8):
                H_tot, info = build_curve_v2(L, 6, k15, k16, ct, bank[ct], off_shift=sh)
                if int((2 * p + 2 * H_tot[(p >> L) + hn]).max()) <= 1048574:
                    break
        nm = f"{tag_f}_k16_{k16}_{ct}"
        r = verify_physical_fixed(nm, db, fT, L, H_tot, ref)
        if r is not None:
            r["curve_info"] = info
            if bank[ct] is not None:
                r["cubic_spec"] = bank[ct]
            np.save(HERE / f"H_{nm}.npy", H_tot)
            results.append(r)

    (HERE / "tight_v2_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s. {len(results)} / {len(tests)} PASSED FULL 3.13M PHYSICAL TAPS!!", flush=True)


if __name__ == "__main__":
    main()
