# SPDX-License-Identifier: Apache-2.0
"""UNLOCK SUB-1485 T!
Part A: Check ALL zero-T (j12=s, j13=v0, ext) tweaks on f5_aall_d2dm1 for wraps=(0,0) across ALL 3.13M inputs.
Part B: Test ALL 6 single-CCX (+2.00 T, 100% collision-free!) SCALE_fwd families A..F over all 25 wires
        (v[0..5], p[2..19]) x {pos, neg} on:
          - f5_aall_d2dm1  (751.75 T front! M~+69M on L=6, +14M on L=7!)
          - f5_a17_d2dm1   (750.75 T front!)
          - f5_j61_d2dm1   (749.75 T front!)
          - f5_k9_18_d2dm1 (~749.75 T front!)
          - f5_k10_18_d2dm1(~745.75 T front!)
          - f5_a13_d2base  (754.25 T front! M~+52M on L=6, +17M on L=7!)
        Verify ALL winners across ALL 3,133,452 inputs with FULL physical CNOT taps!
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
from screen_track_ab import div2_gen

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def div1_mask(Q, delta, adapt_js):
    U = delta.astype(np.int64) << 5
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    wraps = 0
    for j in range(1, 19):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 7)
            if rsh == -1: T_val = B_full << 1; cin = 1
            elif rsh == 1: T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        U_w = E._wrap(U_next, 21 - j)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, wraps


def div2_dm1_ext(Q, V_in, ext_mode="s13_v0"):
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, 20):
        sj = s[j]; sh = 11 - j
        if sh >= 0: T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1: T_val = (d >> 1) << 1; cin = sj << 1; ext = 0
        elif sh == -2: T_val = (d >> 2) << 1; cin = (Q & 1) << 1; ext = 0
        else:
            rsh = -(sh + 1); T_val = d >> rsh; cin = (d >> (rsh - 1)) & 1
            if sh == -3:
                s13 = s[13]; v0 = Q & 1
                if ext_mode == "s13_v0": ext = s13 ^ v0
                elif ext_mode == "1_s13_v0": ext = 1 ^ s13 ^ v0
                elif ext_mode == "0": ext = 0
                elif ext_mode == "1": ext = 1
                elif ext_mode == "s13": ext = s13
                elif ext_mode == "1_s13": ext = 1 ^ s13
                elif ext_mode == "v0": ext = v0
                elif ext_mode == "nv0": ext = 1 ^ v0
            else:
                ext = 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        V_w = E._wrap(V_next, max(1, 10 + sh))
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, wraps


def p_raw_from_z2(z2):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    return P


# 100% collision-free 1-CCX SCALE_fwd families:
# Given (Praw, q, k), bit_idx in 0..23: 0..5 -> v[0..5], 6..23 -> p_raw[2..19]
FAMILIES = {
    "A_13_31": ((1, 3), (3, 1)),   # p[0]^=h; p[1]^=t^(h&b)
    "B_23_32": ((2, 3), (3, 2)),   # p[1]^=h; p[0]^=t^(h&b)
    "C_12_13": ((1, 2), (1, 3)),   # p[0]^=h^t^(t&b); p[1]^=t
    "D_12_32": ((1, 2), (3, 2)),   # p[0]^=h^t; p[1]^=t^((h^t)&b)
    "E_21_31": ((2, 1), (3, 1)),   # p[0]^=t^((h^t)&b); p[1]^=h^t
    "F_21_23": ((2, 1), (2, 3)),   # p[0]^=t; p[1]^=h^t^(t&b)
}

def get_bit(Praw, q, idx, inv):
    if idx < 6:
        b = ((q - 64) >> idx) & 1
    else:
        b = (Praw >> (idx - 4)) & 1  # idx=6 -> p[2], ..., idx=23 -> p[19]
    return (b ^ 1) if inv else b

def apply_scale_1ccx(Praw, q, k, fam_name, idx, inv):
    (a0, b0), (a1, b1) = FAMILIES[fam_name]
    bit = get_bit(Praw, q, idx, inv)
    a8 = np.where(bit == 0, a0, a1)
    b9 = np.where(bit == 0, b0, b1)
    return Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))

def wire_name(idx, inv):
    nm = f"v[{idx}]" if idx < 6 else f"p[{idx-4}]"
    return ("~" + nm) if inv else nm


def find_best_scale_x63(Praw63, q63, k63, L, ub):
    """Find best 0-T (a8,b9) or 1-CCX (fam, idx, inv) on x=1..63 minimizing max |e|/tol."""
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    fe_g = (sq_g + c3_g + ub) & ~1
    tol63 = ref["tol"][:63]

    def score_P(P):
        u0 = 2 * P + fe_g[(P >> L) + half_n]
        y0, _ = E.main_m(q63, u0, 6); w0 = T.obs_standard(y0, k63)
        y1, _ = E.main_m(q63, u0 | 1, 6); w1 = T.obs_standard(y1, k63)
        e0 = ((w0.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w0, BASE_CFG["delta"])
        e1 = ((w1.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w1, BASE_CFG["delta"])
        rat = np.max(np.minimum(np.abs(e0), np.abs(e1)) / tol63)
        return float(rat)

    # First check 0-T encodings
    best0 = (99.0, None)
    for a8, b9 in [(1,2),(1,3),(2,1),(2,3),(3,1),(3,2)]:
        P = Praw63 ^ np.where(k63 == 8, a8, np.where(k63 == 9, b9, 0))
        r = score_P(P)
        if r < best0[0]:
            best0 = (r, ("0T", a8, b9))
    # Then check all 1-CCX encodings (6 * 24 * 2 = 288)
    best1 = (99.0, None)
    for fn in FAMILIES:
        for idx in range(24):
            for inv in (0, 1):
                P = apply_scale_1ccx(Praw63, q63, k63, fn, idx, inv)
                r = score_P(P)
                if r < best1[0]:
                    best1 = (r, ("1CCX", fn, idx, inv))
    return best0, best1


def verify_full_3m(tag, front_T, p, q, k, L, ub, results_list):
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    # Also test clamped H >= 0 if ub == 0!
    t_idx = (p >> L) + half_n
    old = (p >> L) & 1
    u_even = 2 * p + fe[t_idx]
    H_real = (fe >> 1)[t_idx]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    if m_rel <= 0:
        print(f"    [REL_FAIL] {tag:34s} L={L} ub={ub:+d} | rel={m_rel:+13,d}", flush=True)
        return None
    db_arr = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    db_arr["q"] = q.astype(np.uint8); db_arr["k"] = k.astype(np.uint8); db_arr["p"] = p.astype(np.int32)
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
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
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        f_par_g = fe + (tg & 1)
        step_T = 1 << (L + 1)
        min_sep = int(np.min((step_T * tg + f_par_g)[2:] - (step_T * tg + f_par_g)[:-2]))
        inj = (min_sep > step_T - 2)
        out_T = front_T + BACK_T + ph
        bud = TARGET_C - out_T
        rec = dict(tag=tag, L=L, ub=ub, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4),
                   rel_M=m_rel, fin_M=int(m_fin), inj=bool(inj), sc=int(sc_rank),
                   c3_cap=int(c3_cap), H_real=[int(H_real.min()), int(H_real.max())],
                   C_real=[int(C_real.min()), int(C_real.max())], ntaps=len(used_idx))
        print(f"    [PASS_3M!] {tag:34s} L={L} ub={ub:+d} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | M={m_fin/1e6:5.2f}M inj={inj} sc={sc_rank}", flush=True)
        results_list.append(rec)
        return rec
    else:
        print(f"    [TAP_FAIL] {tag:34s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None


print("=" * 95)
print("PART A: CHECK ZERO-T ext MODES ON f5_aall_d2dm1 (j12=s, j13=v0) ACROSS ALL 3.13M INPUTS")
print("=" * 95, flush=True)
for em in ("s13_v0", "1_s13_v0", "0", "1", "s13", "1_s13", "v0", "nv0"):
    w2_t = 0
    for sl in batches():
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, _ = div1_mask(q, dr, set(range(8, 19)))
        D = E.div2_dividend_m(s1, 18)
        _, w2 = div2_dm1_ext(q, D, ext_mode=em)
        w2_t += w2
    print(f"  aall + D2_dm1(j12=s, j13=v0, ext={em:8s}): wraps={w2_t}", flush=True)

print("\n" + "=" * 95)
print("PART B: 1-CCX SCALE_FWD (+2.00 T) UNLOCK ON TOP D2_DM1 & A13 FRONTENDS (ALL 3,133,452 INPUTS!)")
print("=" * 95, flush=True)

results = []
# Cached DBs have default enc=(1,2) applied -> invert enc=(1,2) on k=8,9 to recover exact Praw!
CACHED = [
    ("f5_aall_d2dm1",  749.75, [(6, 0), (6, 1), (7, 0), (7, 2)]),
    ("f5_a17_d2dm1",   748.75, [(6, 1), (6, 0)]),
    ("f5_j61_d2dm1",   747.75, [(6, 1), (6, 0)]),
    ("f5_a13_d2base",  752.25, [(6, 1), (6, 0), (7, 1)]),
]

for base_tag, base_fT, tests in CACHED:
    db = np.load(HERE / f"p_{base_tag}.npy", mmap_mode="r")
    p_orig = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    # Undo default enc=(1,2) to get exact Praw:
    Praw = p_orig ^ np.where(k == 8, 1, np.where(k == 9, 2, 0))
    print(f"\n--- {base_tag} (base_front={base_fT:.2f} T) ---", flush=True)
    # Find best 0-T and 1-CCX encoding on x=1..63 that passes ALL requested (L, ub)!
    for L, ub in tests:
        b0, b1 = find_best_scale_x63(Praw[:63], q[:63], k[:63], L, ub)
        print(f"  x=1..63 L={L} ub={ub:+d}: best0T={b0[0]:.3f} {b0[1]} | best1CCX={b1[0]:.3f} {b1[1][1]}({wire_name(b1[1][2], b1[1][3])})", flush=True)
        # Verify best0 if < 0.99, else verify best1 if < 0.99!
        if b0[0] < 0.99:
            _, a8, b9 = b0[1]
            p_new = Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))
            verify_full_3m(f"{base_tag}_0T_{a8}{b9}", base_fT, p_new, q, k, L, ub, results)
        if b1[0] < 0.99:
            _, fn, idx, inv = b1[1]
            p_new = apply_scale_1ccx(Praw, q, k, fn, idx, inv)
            tag_new = f"{base_tag}_{fn}_{wire_name(idx, inv)}"
            rec = verify_full_3m(tag_new, base_fT + 2.00, p_new, q, k, L, ub, results)
            if rec is not None and rec["outer_T"] < 1490.0:
                out = np.empty(N, dtype=[("k", "u1"), ("q", "u1"), ("p", "<i4")])
                out["k"] = k.astype(np.uint8); out["q"] = q.astype(np.uint8); out["p"] = p_new.astype(np.int32)
                np.save(HERE / f"p_{base_tag}_1ccx_{fn}_{idx}_{inv}.npy", out)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 95)
print(f"ALL SUB-1485 / 1-CCX VERIFIED CHAMPIONS ({len(results)} passed)")
print("=" * 95)
for r in results:
    print(f"  L={r['L']} ub={r['ub']:+d} | {r['tag']:34s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} inj={r['inj']} sc={r['sc']}")

(HERE / "unlocked_sub1485.json").write_text(json.dumps(results, indent=2))
