# SPDX-License-Identifier: Apache-2.0
"""Part 1: Test multi-delta / centered-delta / iterated CNOT tap solving on our top rel-margin champions
          to see if the 49M rel->fin gap on f5_aall_d2dm1 (69.18M -> 22.68M) and f22_L8 (48.13M -> -6.77M)
          is a tap-solver artifact or true GF(2) rank saturation!
Part 2: Test D2_mux18 (-2.0 T in DIV2) and D2_mux17 (-4.5 T in DIV2) on aall, a17, j61, a15, a14
        for BOTH L=6 and L=7 (H >= 0, unchanged SCALE_fwd)!
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, test_centered as T, full_domain_verify as FD
from short_parity import lp, apply, N
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, SN0, BASE_CFG
from diag_and_pareto import div2_partial

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def solve_taps_multi(db_arr, p, q, k, u_even, w0, w1, e0, e1, sol_rel, L):
    """Try multiple delta centers (sol_rel, BASE_CFG, sol_fixed_w0, sol_fixed_w1, average,
    plus iterated refinement!) AND also greedy drop-bad-row GF(2) solve!"""
    tol = ref["tol"]
    old = (p >> L) & 1
    deltas = [("rel", sol_rel["delta"]), ("base", BASE_CFG["delta"])]
    # Also compute sol_fixed on u_even (allow=False) and on u_even|1!
    for nm, ww, ee in [("fix0", w0, e0), ("fix1", w1, e1)]:
        try:
            sf = lp(ww, BASE_CFG, ref, 0)
            if "delta" in sf:
                deltas.append((nm, sf["delta"]))
        except Exception:
            pass
    # Also average of rel and base
    d_avg = [int(round(0.5 * (a + b))) for a, b in zip(sol_rel["delta"], BASE_CFG["delta"])]
    deltas.append(("avg_rb", d_avg))
    # Also zero delta!
    deltas.append(("zero", [0] * len(BASE_CFG["delta"])))

    best = (-1 << 62, None, None, None)
    for dname, delt in deltas:
        both = np.array([tol - np.abs(e + apply(w, delt)) for w, e in ((w0, e0), (w1, e1))])
        mins = both.min(0); lim = int(both.max(0).min())
        n_mand0 = int(np.sum(mins < 0))
        ix = np.flatnonzero(mins < max(lim, 20_000_000))
        order_all = np.argsort(mins[ix])
        if len(order_all) > 4000:
            ix = ix[order_all[:4000]]; order = np.arange(len(ix))
        else:
            order = order_all
        if len(ix) == 0:
            w_fin = np.where(old, w1, w0)
            ff = lp(w_fin, dict(delta=delt, bias=0, mask=0), ref, 0)
            mf = ff.get("margin", -1 << 62)
            if mf > best[0]:
                best = (mf, dname, [], ff)
            continue
        keys, A_mat = body_inputs(db_arr[ix], u_even[ix])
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
        used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.copy()
        if used_idx:
            for sl in batches():
                _, A1 = body_inputs(db_arr[sl], u_even[sl])
                decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
        w_fin = np.where(decision, w1, w0)
        ff = lp(w_fin, dict(delta=delt, bias=0, mask=0), ref, 0)
        mf = ff.get("margin", -1 << 62) if ff.get("failures", 1) == 0 else -1 << 62
        print(f"      delta={dname:7s}: lim={lim/1e6:+6.2f}M mand0={n_mand0:4d} lo_b={lo_b:3d} lim_adj={lim_adj/1e6:+6.2f}M -> fin={mf/1e6 if mf>-1e15 else -99:+6.2f}M", flush=True)
        if mf > best[0]:
            best = (mf, dname, [keys[i] for i in used_idx], ff)
    return best


print("=" * 95)
print("PART 1: MULTI-DELTA CENTERED TAP SOLVING ON HIGH-REL CHAMPIONS")
print("=" * 95, flush=True)

def run_part1(label, db_path, front_T, L, ub, clamp0=False, use_fex=False, swap_mask=None):
    db = np.load(db_path, mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    if swap_mask is not None:
        Praw = p ^ np.where(k == 8, 1, np.where(k == 9, 2, 0))
        bit = np.full(N, swap_mask & 1, dtype=np.int64)
        v = q - 64
        for c in range(1, 7):
            if (swap_mask >> c) & 1: bit ^= (v >> (c - 1)) & 1
        for c in range(7, 25):
            if (swap_mask >> c) & 1: bit ^= (Praw >> (c - 5)) & 1
        p = Praw ^ np.where(k == 8, np.where(bit == 0, 1, 2), np.where(k == 9, np.where(bit == 0, 2, 1), 0))
    db_arr = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    db_arr["q"] = q.astype(np.uint8); db_arr["k"] = k.astype(np.uint8); db_arr["p"] = p.astype(np.int32)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    if use_fex:
        tf = (2.0 * tg + 1.0) * (2.0 ** (L - 27))
        fe = (np.rint((1 << 27) * (tf**2 / (1.0 - tf)) + ub).astype(np.int64)) & ~1
        t_idx = (p >> L) + half_n
        pmax_b = np.full(1 << B, -(1 << 30), dtype=np.int64)
        np.maximum.at(pmax_b, t_idx, p)
        fe = np.minimum(fe, (((1 << 20) - 2) - 2 * pmax_b) & ~1)
    else:
        sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
        c3_g = eval_cubic_unclamped(Zg, "4q_2and")
        p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
        c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
        fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
        if clamp0: fe = np.maximum(fe, 0)
    t_idx = (p >> L) + half_n
    u_even = 2 * p + fe[t_idx]
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol_rel, _ = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    print(f"\n  [{label}] L={L} ub={ub} front={front_T:.2f} | rel={sol_rel['margin']/1e6:+.2f}M", flush=True)
    mf, dname, taps, ff = solve_taps_multi(db_arr, p, q, k, u_even, w0, w1, e0, e1, sol_rel, L)
    if mf > 0:
        ph = float(ff["phase"])
        out_T = front_T + BACK_T + ph
        print(f"    ==> BEST {label}: delta={dname} M={mf/1e6:.2f}M ph={ph:.3f} OUT={out_T:.3f} BUD={TARGET_C-out_T:.3f} T!", flush=True)

run_part1("aall_dm1_sw19_L6u0c1",  HERE / "p_f5_aall_d2dm1.npy",              751.75, 6, 0, clamp0=True,  swap_mask=(1 << 24))
run_part1("aall_dm1_s1ms_L6u0",    HERE / "p_aall_dm1_s_1ms_n13v0_e13.npy",   749.75, 6, 0, clamp0=False, swap_mask=None)
run_part1("j61_dm1_swH_L6u1",      HERE / "p_f5_j61_d2dm1.npy",               749.75, 6, 1, clamp0=False, swap_mask=1312)
run_part1("aall_dm1_swV5_L7u0",    HERE / "p_f5_aall_d2dm1.npy",              751.75, 7, 0, clamp0=False, swap_mask=64)
run_part1("aall_f22_L8_fex4",      HERE / "p_f5_aall_f22.npy",                775.00, 8, 4.0, use_fex=True)


print("\n" + "=" * 95)
print("PART 2: D2_mux18 (-2.0 T) AND D2_mux17 (-4.5 T) ON aall / a17 / j61 / a15 / a14 (L=6 & L=7)")
print("=" * 95, flush=True)

def div1_mask(Q, delta, adapt_js):
    U = delta.astype(np.int64) << 5
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    for j in range(1, 19):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5)); cin = 0
        else:
            B_full = (B_acc << 1) | bj; rsh = -(sq_pos + 7)
            if rsh == -1: T_val = B_full << 1; cin = 1
            elif rsh == 1: T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U = E._wrap(U - (1 - 2 * sj) * (T_val + cin), 21 - j)
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s

p2_res = []
for d1n, ajs, d1d in [
    ("aall", set(range(8, 19)), +2.00),
    ("a17",  set(range(8, 18)), +1.00),
    ("j61",  set(range(8, 17)),  0.00),
    ("a15",  set(range(8, 16)), -3.00),
    ("a14",  set(range(8, 15)), -6.50),
]:
    for mux_u, d2s in [(18, -2.00), (17, -4.50)]:
        p_all = np.empty(N, np.int64); q_all = np.empty(N, np.int64); k_all = np.empty(N, np.int64)
        w2_t = 0
        for sl in batches():
            xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
            s1 = div1_mask(q, dr, ajs)
            D = E.div2_dividend_m(s1, 18)
            z2, _, w2 = div2_partial(q, D, F2=1, mux_upto=mux_u)
            w2_t += w2
            P = -(z2[1] << 19)
            for jj in range(2, 21): P += (1 - z2[jj]) << (20 - jj)
            P ^= np.where(k <= 7, 0, k - 7)
            p_all[sl] = P; q_all[sl] = q; k_all[sl] = k
        fT = 761.75 + d1d + d2s
        if w2_t > 0:
            print(f"  SKIP {d1n}_d2m{mux_u} wraps={w2_t}", flush=True)
            continue
        db_arr = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
        db_arr["q"] = q_all.astype(np.uint8); db_arr["k"] = k_all.astype(np.uint8); db_arr["p"] = p_all.astype(np.int32)
        for L in (6, 7):
            B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
            tg = np.arange(-half_n, half_n, dtype=np.int64); Zg = z_bits(tg, B)
            sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
            c3_g = eval_cubic_unclamped(Zg, "4q_2and")
            p_max = int(p_all.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
            c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - 1)
            fe = (sq_g + np.minimum(c3_g, c3_cap) + 1) & ~1
            t_idx = (p_all >> L) + half_n; old = (p_all >> L) & 1
            u_even = 2 * p_all + fe[t_idx]
            w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
            for sl in batches():
                qs = q_all[sl]; ks = k_all[sl]; us = u_even[sl]
                y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
                y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
            e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
            sol_rel, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
            m_rel = int(sol_rel["margin"])
            if m_rel <= 0:
                print(f"  [REL_FAIL] {d1n}_d2m{mux_u:2d} L={L} | f={fT:6.2f} rel={m_rel/1e6:+.2f}M", flush=True)
                continue
            mins = both.min(0); lim = int(both.max(0).min())
            ix = np.flatnonzero(mins < lim)
            order_all = np.argsort(mins[ix])
            if len(order_all) > 4000: ix = ix[order_all[:4000]]; order = np.arange(len(ix))
            else: order = order_all
            keys, A_mat = body_inputs(db_arr[ix], u_even[ix])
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
            used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
            decision = old.copy()
            if used_idx:
                for sl in batches():
                    _, A1 = body_inputs(db_arr[sl], u_even[sl])
                    decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
            w_fin = np.where(decision, w1, w0)
            ff = lp(w_fin, sol_rel, ref, 0)
            mf = ff.get("margin", -1)
            if mf > 0 and ff.get("failures", 1) == 0:
                ph = float(ff["phase"]); out_T = fT + BACK_T + ph; bud = TARGET_C - out_T
                y255, r255 = E.main_m(q_all[:255], u_even[:255] | decision[:255], 6)
                sc_rank, _ = check_backend_scale(q_all[:255], k_all[:255], y255, r255)
                print(f"  [PASS_3M!!] {d1n}_d2m{mux_u:2d} L={L} | f={fT:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | rel={m_rel/1e6:5.2f}M fin={mf/1e6:5.2f}M sc={sc_rank}", flush=True)
                p2_res.append(dict(tag=f"{d1n}_d2m{mux_u}", L=L, f=fT, ph=round(ph,4), out=round(out_T,4), bud=round(bud,4), rel=m_rel, fin=int(mf), sc=int(sc_rank)))
                if out_T < 1499.0:
                    np.save(HERE / f"p_{d1n}_d2m{mux_u}.npy", db_arr)
            else:
                print(f"  [TAP_FAIL ] {d1n}_d2m{mux_u:2d} L={L} | f={fT:6.2f} rel={m_rel/1e6:+.2f}M fin={ff.get('negative_screen', mf)}", flush=True)
