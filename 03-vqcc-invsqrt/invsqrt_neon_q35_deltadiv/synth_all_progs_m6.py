#!/usr/bin/env python3
"""
synth_all_progs_m6.py — Lock in ZERO-HELD-WIRE F4_L7_L7 (lvl1) (FE=701.0, live_at_U=30)
+ H1(k6, 32-piece Joint PWL on T[8..12] + r2=T[6..7] + t5=T[5], ZERO 7-bit LUT!)
+ Step 2 0-error H2(T8) + MAIN(bt=4) + ALL Boolean programs synthesized via synthesize_fast!
Saves verified programs to progs_m6.json.
"""
import json, os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26
from bool_synth import synthesize_fast, eval_prog_vec

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m6.json")

t0 = time.time()
target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v6 = Q - 64
delta = n - 64 * d * d

# 1. Exact ZERO-HELD-WIRE F4_L7_L7 (lvl1) — 100% bit-identical to div_stages.py (701.0 Tof, live_at_U=30)!
s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
T_hi_u = T_u >> 6
print(f"[1] F4_L7_L7 lvl1 U range: [{U.min()}, {U.max()}] ({time.time()-t0:.1f}s)", flush=True)

# 2. H1 Step 1: hq = (3*S13 + 2*S12 + 1*S11 + t6 + 1) >> 1
T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13): S13 += ((T >> i) & 1) << (2 * i - 14)
S12 = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T >> j) & 1
    for i in range(j):
        ti = (T >> i) & 1
        if i + j >= 13: S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12: S12 += (ti & tj)
        elif i + j == 11: S11 += (ti & tj)
hq = (3 * S13 + 2 * S12 + 1 * S11 + ((T >> 6) & 1) + 1) >> 1

# 32-piece Joint PWL on kk5 = T[8..12] (5 bits!) + r2 = T[6..7] (2 bits!) + t5 = T[5] (1 bit!)
# Wait: on each 1/32 interval, true cubic changes by at most 6.7 LSBs across r2 = 0,1,2,3!
# So slope = a * T[7] + b * T[6] + u5 * T[5] (where a in {0,1,2,3}, b in {0,1,2}, u5 in {0,1})
# Notice a * T[7] + b * T[6] + u5 * T[5] is JUST adding 3 SINGLE-BIT/2-BIT TERMS — SUPER CHEAP!!
# Even better: write a*T[7] + b*T[6] + u5*T[5] as:
#   w7_hi * (2*T[7]) + w7_lo * T[7] + w6_hi * (2*T[6]) + w6_lo * T[6] + u5 * T[5]!
#   Wait: EVEN CLEANER! Pack [u5 & T[5], (w6_lo & T[6]), (w6_hi & T[6]) + (w7_lo & T[7])...] into ONE 4-bit add,
#   OR just keep a*(2*T[7]+T[6]) + b*T[7] + u5*T[5] (ONLY 3 bits: a in {0,1,2}, b in {-1,0,1}, u5 in {0,1})!
kk5 = (T >> 8) & 31
t7 = (T >> 7) & 1
t6 = (T >> 6) & 1
t5 = (T >> 5) & 1
r2 = (t7 << 1) | t6  # 0, 1, 2, 3

EV32 = np.zeros(32, dtype=np.int64)
B32  = np.zeros(32, dtype=np.int64)
A32  = np.zeros(32, dtype=np.int64)  # multiplies r2 = T[6..7] (in {0, 1, 2})
b32  = np.zeros(32, dtype=np.int64)  # multiplies T[7] (in {-1, 0, 1})
u5_32 = np.zeros(32, dtype=np.int64) # multiplies T[5] (in {0, 1})
h_pwl = np.zeros((2, 1 << 13), dtype=np.int64)

for k_i in range(32):
    msk = (kk5 == k_i)
    r_sub = r2[msk]
    t7_sub = t7[msk]
    t5_sub = t5[msk]
    res0 = h_id_0[msk] - hq[msk].astype(np.float64)
    res1 = h_id_1[msk] - hq[msk].astype(np.float64)
    best_e = 999.0
    best_p = None
    for a in (0, 1, 2):
        for bb in (-1, 0, 1):
            if a == 0 and bb < 0: continue
            for u5 in (0, 1):
                sl = a * r_sub + bb * t7_sub + u5 * t5_sub
                b_f = 0.5 * (res0 - res1) - sl
                ev_cands = (0,) if k_i == 0 else (0, 1, 2)
                b_mid = int(np.rint(0.5 * (b_f.min() + b_f.max())))
                for ev in ev_cands:
                    for B in (0,) if k_i == 0 else range(b_mid - 1, b_mid + 2):
                        e = max(float(np.max(np.abs(res0 - (ev + B + sl)))),
                                float(np.max(np.abs(res1 - (ev - B - sl)))))
                        if e < best_e - 1e-9:
                            best_e = e
                            best_p = (ev, B, a, bb, u5)
    ev, B, a, bb, u5 = best_p
    EV32[k_i], B32[k_i], A32[k_i], b32[k_i], u5_32[k_i] = best_p
    sl = a * r_sub + bb * t7_sub + u5 * t5_sub
    h_pwl[0, msk] = hq[msk] + ev + B + sl
    h_pwl[1, msk] = hq[msk] + ev - B - sl

merr = max(float(np.max(np.abs(h_pwl[0] - h_id_0))), float(np.max(np.abs(h_pwl[1] - h_id_1))))
U_tot = U + h_pwl[s_u, T_hi_u]
n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
print(f"[2] 32-piece Joint PWL+T5 (F4_L7_L7 lvl1, held1=0, held2=0):", flush=True)
print(f"    EV32={EV32.tolist()}", flush=True)
print(f"    B32={B32.tolist()}", flush=True)
print(f"    A32={A32.tolist()}, b32={b32.tolist()}, u5={u5_32.tolist()}", flush=True)
print(f"    h_pwl min=({h_pwl[0].min()},{h_pwl[1].min()}), max|h-h_id|={merr:.3f} LSBs, U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}", flush=True)

for bt in (3, 4):
    Y_bt, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y_bt, k, target, tol, n_tun_wraps=7, free_offset=True)
    print(f"    LP (bt={bt}, free_offset): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# 3. Verify Step 2 H2(T8) has 0 / 1,040,417 errors for h_pwl on exact reachable domain!
u_lo, u_hi = int(U.min()) - 50, int(U.max())
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_pwl[s_all, T_all >> 6]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 19)) & (U_new < (1 << 19))), f"wrap! max={U_new.max()}"
assert np.array_equal((U_new < 0).astype(np.int64), s_all), "sign flip!"
C = (U_new >> 6) - (all_U >> 6)
c0, q = C & 1, C >> 1
L_new = U_new & 63
T_new = np.where(s_all == 0, U_new, ~U_new)

def hw_H2_T8(T8):
    S6 = np.zeros_like(T8)
    for i in (4, 5, 6, 7): S6 += ((T8 >> i) & 1) << (2 * i - 7)
    S5 = np.zeros_like(T8)
    S4 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 6: S6 += (ti & tj) << (i + j - 6)
            elif i + j == 5: S5 += (ti & tj)
            elif i + j == 4: S4 += (ti & tj)
    lin = 3 * ((T8 >> 7) & 1) + 2 * ((T8 >> 6) & 1) + 1 * ((T8 >> 5) & 1) + 2 * ((T8 >> 3) & 1)
    return 3 * S6 + 2 * S5 + 1 * S4 + lin

step2_info = {}
for tag, T8, coeff in (("pre", T_all >> 11, +2.5), ("post", T_new >> 11, -2.0)):
    k4 = T8 >> 4
    c4_16 = np.rint(coeff * (((np.arange(16) + 0.5) * 16.0 * 2048.0)**3 / 2**52) / 4.0).astype(np.int64)
    H2 = hw_H2_T8(T8) + np.where(s_all == 0, c4_16[k4], -c4_16[k4])
    L4 = (L_new >> 2) << 2
    best_e, best_b = 999999999, None
    for b4 in range(14, 30):
        q_rec = (4 * H2 + 4 * b4 - L4 - (c0 << 6)) >> 7
        e = int(np.sum(q_rec != q))
        if e < best_e: best_e, best_b = e, b4
    print(f"[3] Step 2 H2({tag}) L4: bias_4={best_b}, q_err={best_e}/{len(all_U)}, c4={c4_16.tolist()}", flush=True)
    assert best_e == 0, f"Step 2 {tag} had {best_e} errors!"
    step2_info[tag] = dict(bias_4=int(best_b), c4_16=c4_16.tolist())

# 4. Synthesize ALL Boolean programs via synthesize_fast!
print("\n[4] Synthesizing ALL Boolean programs via synthesize_fast (Shannon + CEGAR CaDiCaL)...", flush=True)
progs = {}

def synth_from_samples(name: str, feat_list: list[tuple[str, np.ndarray]], y_arr: np.ndarray,
                       max_and: int = 12, prune: bool = True):
    names = [nm for nm, _ in feat_list]
    cols = [arr.astype(np.uint8) for _, arr in feat_list]
    keep = list(range(len(cols)))
    if prune:
        for idx_drop in range(len(cols) - 1, -1, -1):
            cand = [c_i for c_i in keep if c_i != idx_drop]
            if not cand: continue
            key = np.zeros(len(y_arr), dtype=np.int64)
            for b_i, c_i in enumerate(cand):
                key |= cols[c_i].astype(np.int64) << b_i
            order = np.argsort(key)
            ks, ys = key[order], y_arr[order]
            if not np.any((ks[1:] == ks[:-1]) & (ys[1:] != ys[:-1])):
                keep = cand
    key = np.zeros(len(y_arr), dtype=np.int64)
    for b_i, c_i in enumerate(keep):
        key |= cols[c_i].astype(np.int64) << b_i
    ukeys, first_idx = np.unique(key, return_index=True)
    order = np.argsort(key)
    ks, ys = key[order], y_arr[order]
    assert not np.any((ks[1:] == ks[:-1]) & (ys[1:] != ys[:-1])), f"{name}: ambiguous!"

    X_uniq = np.stack([cols[c_i][first_idx] for c_i in keep], axis=1)
    y_uniq = y_arr[first_idx].astype(np.uint8)
    kept_names = [names[c_i] for c_i in keep]
    ts = time.time()
    prog = synthesize_fast(X_uniq, y_uniq, max_and=max_and, conf_budget=15000)
    prog["inputs"] = kept_names
    pred_u = eval_prog_vec(prog, X_uniq)[:, 0]
    assert np.array_equal(pred_u, y_uniq)
    print(f"  {name:16s}: {len(kept_names):2d} inputs {kept_names} ({len(ukeys):4d} rows) -> r = {prog['r']} ANDs ({time.time()-ts:.2f}s)", flush=True)
    progs[name] = prog

# 4a. H1 5-input (T[8..12]) functions!
k5_arr = np.arange(32, dtype=np.int64)
k5_feats = [(f"T{8+b}", (k5_arr >> b) & 1) for b in range(5)]
synth_from_samples("h1_A1", k5_feats, (A32 == 1).astype(np.int64))
synth_from_samples("h1_A2", k5_feats, (A32 == 2).astype(np.int64))
synth_from_samples("h1_bp", k5_feats, (b32 == 1).astype(np.int64))
synth_from_samples("h1_bm", k5_feats, (b32 == -1).astype(np.int64))
synth_from_samples("h1_u5", k5_feats, u5_32)
for bj in range(2):
    synth_from_samples(f"h1_EV_{bj}", k5_feats, ((EV32 >> bj) & 1))
for bj in range(7):
    synth_from_samples(f"h1_B_{bj}", k5_feats, ((B32 >> bj) & 1))

# Step 2 4-input cubic functions (T[9..12] = T8[4..7])
k4_arr = np.arange(16, dtype=np.int64)
k4_feats = [(f"T{9+b}", (k4_arr >> b) & 1) for b in range(4)]
for tag in ("pre", "post"):
    mag = np.abs(np.array(step2_info[tag]["c4_16"], dtype=np.int64))
    for bj in range(5):
        synth_from_samples(f"s2_{tag}_c{bj}", k4_feats, ((mag >> bj) & 1))

# 4b. MAIN (bt=4) BM_init signs, w[21..24], and cascade v6[5..1]
Y4, sigs4, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
R_mod = (U_tot >> 14) & 511
R24 = (R_mod - 24 * d) & 511
R23 = (R24 - np.where(sigs4[23] == 0, 1, -1) * 4 * d) & 511
R22 = (R23 - np.where(sigs4[22] == 0, 1, -1) * 2 * d) & 511
R21 = (R22 - np.where(sigs4[21] == 0, 1, -1) * 1 * d) & 511
v_feats = [(f"v{i}", (v6 >> i) & 1) for i in range(6)]
w = [(Y4 >> j) & 1 for j in range(26)]

synth_from_samples("s23_bef", v_feats + [("R24_8", (R24 >> 8) & 1)], sigs4[23])
synth_from_samples("s23_aft", v_feats + [("R23_8", (R23 >> 8) & 1)], sigs4[23])
synth_from_samples("s22_bef", v_feats + [("R23_8", (R23 >> 8) & 1)], sigs4[22])
synth_from_samples("s22_aft", v_feats + [(f"R22_{b}", (R22 >> b) & 1) for b in (4, 5, 7, 8)], sigs4[22])
synth_from_samples("s21_bef", v_feats + [(f"R22_{b}", (R22 >> b) & 1) for b in (4, 5, 7, 8)], sigs4[21])
synth_from_samples("s21_aft", v_feats + [("R21_8", (R21 >> 8) & 1)], sigs4[21])

synth_from_samples("w21", v_feats + [("w20", w[20])], w[21])
synth_from_samples("w22", v_feats + [("w21", w[21])], w[22])
synth_from_samples("w23", v_feats + [("w21", w[21])], w[23])
synth_from_samples("w24", v_feats + [("w21", w[21])], w[24])

synth_from_samples("v5", v_feats[:5] + [(f"w{j}", w[j]) for j in range(22, 25)], (v6 >> 5) & 1)
synth_from_samples("v4", v_feats[:4] + [(f"w{j}", w[j]) for j in range(22, 25)], (v6 >> 4) & 1)
synth_from_samples("v3", v_feats[:3] + [(f"w{j}", w[j]) for j in range(20, 25)], (v6 >> 3) & 1)
synth_from_samples("v2", v_feats[:2] + [(f"w{j}", w[j]) for j in range(18, 25)], (v6 >> 2) & 1)
synth_from_samples("v1", v_feats[:1] + [(f"w{j}", w[j]) for j in range(18, 25)], (v6 >> 1) & 1)

payload = dict(
    EV32=EV32.tolist(),
    B32=B32.tolist(),
    A32=A32.tolist(),
    b32=b32.tolist(),
    u5_32=u5_32.tolist(),
    step2=step2_info,
    progs=progs,
)
with open(OUT_JSON, "w") as f:
    json.dump(payload, f, indent=2)
print(f"\nSaved ALL verified programs to {OUT_JSON} ({time.time()-t0:.1f}s)!", flush=True)
