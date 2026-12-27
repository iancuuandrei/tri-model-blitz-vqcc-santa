#!/usr/bin/env python3
"""Find smallest exact Boolean classifier for k3 = [k >= 8] (63 inputs, gated by F[2] == 0!)
on BOTH:
  (A) Pre-MAIN state: (F0, F1, v0..v6, U0..U19) [where U has U[0] ^= k3!]
  (B) Post-MAIN (END) state: (F0, F1, v0..v6, y3..y27, rem0..rem1)
Greedy feature selection over ALL 3,133,452 inputs!
"""
import json
import sys
import time
import numpy as np

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel

WORK = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools"
z = np.load(WORK + "/m7_cr_cache.npz")
P19 = z["P19"].astype(np.int64); Q = z["Q"].astype(np.int64); k = z["k"].astype(np.int64)
T = P19 >> 7; s = (T < 0).astype(np.int64); Tf = np.where(s == 1, ~T, T) & 2047
A_u = Tf.copy(); P10 = np.zeros_like(Tf)
for j in range(11):
    for i in range(j):
        xij = ((Tf >> i) ^ (Tf >> j)) & 1
        if i + j >= 11: A_u -= xij << (i + j - 11)
        elif i + j == 10: P10 += xij
cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
sl = (Tf & 1) ^ s
U_ref = 2 * (P19 + ((A_u - ((P10 + 1) >> 1) + sl + np.where(s == 1, -1, 1) * cub4_u[Tf >> 7]) >> 1)) + ((T & 1) ^ 1)
k3 = (k >= 8).astype(np.int64)
U_fold = imodel._wrap(U_ref ^ k3, 20)
y_f, V_f = imodel.main_div(Q, U_fold, tail=7, top=18)
v = Q - 128

# Restrict to F[2] == 0 (k in {0, 1, 2, 3, 8, 9, 10})!
m0 = ((k >> 2) & 1) == 0
k3_m = k3[m0]
idx_pos = np.flatnonzero(k3_m == 1)  # ONLY 63 inputs!
idx_neg = np.flatnonzero(k3_m == 0)
print(f"F[2]==0 subset: {len(k3_m):,d} total, {len(idx_pos)} positive (k>=8), {len(idx_neg):,d} negative (k<4)", flush=True)


def greedy_select(name, feat_names, feat_mat):
    """Find minimal subset of columns separating all 63 positive rows from all negative rows!"""
    # feat_mat shape (N_m0, D), uint8
    F_pos = feat_mat[idx_pos]  # (63, D)
    F_neg = feat_mat[idx_neg]  # (~3M, D)
    chosen = []
    # Maintain remaining negative rows that still collide with at least one positive row on chosen cols!
    rem_neg = F_neg
    pos_keys = np.zeros(len(idx_pos), dtype=np.int64)
    neg_keys = np.zeros(len(rem_neg), dtype=np.int64)
    for step in range(25):
        # Check which negatives still collide with positives
        pk_set = np.unique(pos_keys)
        alive = np.isin(neg_keys, pk_set)
        rem_neg = rem_neg[alive]
        neg_keys = neg_keys[alive]
        if len(rem_neg) == 0:
            print(f"[{name}] SEPARATED in {len(chosen)} bits: {[feat_names[c] for c in chosen]}", flush=True)
            return [feat_names[c] for c in chosen]
        # Pick column minimizing number of surviving colliding negatives!
        best_c = -1; best_surv = 10**18
        for c in range(feat_mat.shape[1]):
            if c in chosen: continue
            pk2 = (pos_keys << 1) | F_pos[:, c]
            nk2 = (neg_keys << 1) | rem_neg[:, c]
            surv = int(np.isin(nk2, np.unique(pk2)).sum())
            if surv < best_surv:
                best_surv = surv; best_c = c
                if surv == 0: break
        chosen.append(best_c)
        pos_keys = (pos_keys << 1) | F_pos[:, best_c]
        neg_keys = (neg_keys << 1) | rem_neg[:, best_c]
        print(f"  [{name}] step {step+1:2d}: +{feat_names[best_c]:5s} -> {best_surv:7d} colliding negs left", flush=True)
        if best_surv == 0:
            print(f"[{name}] SEPARATED in {len(chosen)} bits: {[feat_names[c] for c in chosen]}", flush=True)
            return [feat_names[c] for c in chosen]
    return None


# (A) Pre-MAIN: (F0, F1, v0..v6, U0..U19)
fn_A = ["F0", "F1"] + [f"v{i}" for i in range(7)] + [f"U{i}" for i in range(20)]
cols_A = [((k[m0] >> 0) & 1), ((k[m0] >> 1) & 1)] + [((v[m0] >> i) & 1) for i in range(7)] + [((U_fold[m0] >> i) & 1) for i in range(20)]
mat_A = np.stack(cols_A, axis=1).astype(np.uint8)
greedy_select("Pre-MAIN(U)", fn_A, mat_A)

# (B) Post-MAIN (END): (F0, F1, v0..v6, rem0..1, y3..y27)
fn_B = ["F0", "F1"] + [f"v{i}" for i in range(7)] + ["r0", "r1"] + [f"y{j}" for j in range(3, 28)]
cols_B = [((k[m0] >> 0) & 1), ((k[m0] >> 1) & 1)] + [((v[m0] >> i) & 1) for i in range(7)] + [(V_f[m0] & 1), ((V_f[m0] >> 1) & 1)] + [y_f[j][m0] for j in range(3, 28)]
mat_B = np.stack(cols_B, axis=1).astype(np.uint8)
greedy_select("Post-MAIN(END)", fn_B, mat_B)

# (C) Also check Post-MAIN(END) WITHOUT v[4..6] (after END_Y35, so we can use live Y25 + v0..v3 + r0..1 + F0..1!)
fn_C = ["F0", "F1"] + [f"v{i}" for i in range(4)] + ["r0", "r1"] + [f"y{j}" for j in range(3, 28)]
cols_C = [((k[m0] >> 0) & 1), ((k[m0] >> 1) & 1)] + [((v[m0] >> i) & 1) for i in range(4)] + [(V_f[m0] & 1), ((V_f[m0] >> 1) & 1)] + [y_f[j][m0] for j in range(3, 28)]
mat_C = np.stack(cols_C, axis=1).astype(np.uint8)
greedy_select("Post-Y35(END)", fn_C, mat_C)
