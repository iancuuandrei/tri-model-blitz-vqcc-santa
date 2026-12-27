#!/usr/bin/env python3
"""Verify all m7_progs across ALL 3,133,452 inputs on exact H1_CR_Q36 U, and synth v5_xor_y5 + y6_y78."""
import json
import sys
import time
import numpy as np

WORK = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools"
sys.path.insert(0, WORK)
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from synth_m7_all_progs import synth_fast

t0 = time.time()
z = np.load(WORK + "/m7_cr_cache.npz")
P19 = z["P19"].astype(np.int64)
Q = z["Q"].astype(np.int64)

T = P19 >> 7
L = P19 & 127
s = (T < 0).astype(np.int64)
Tf = np.where(s == 1, ~T, T) & 2047
A_u = Tf.copy()
P10 = np.zeros_like(Tf)
for j in range(11):
    for i in range(j):
        xij = ((Tf >> i) ^ (Tf >> j)) & 1
        if i + j >= 11:
            A_u -= xij << (i + j - 11)
        elif i + j == 10:
            P10 += xij
A_u -= (P10 + 1) >> 1
cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
slot = (T & 1) ^ 1
tot_u = A_u + (1 - slot) + np.where(s == 1, -1, 1) * cub4_u[Tf >> 7]
U = 2 * (P19 + (tot_u >> 1)) + slot

y_m, V_rem = imodel.main_div(Q, U, tail=7, top=18)
v = Q - 128
v5 = (v >> 5) & 1
v6 = (v >> 6) & 1
print(f"[{time.time()-t0:.1f}s] ALL 3.13M 1-CCX y3 == v6 ^ (v5 & ~y4) err:", int((y_m[3] != (v6 ^ (v5 & (1 - y_m[4])))).sum()), flush=True)


def eval_prog_vec(prog, xs_mat):
    n = xs_mat.shape[0]
    vals = [xs_mat[i] for i in range(n)]
    for gt in prog["gates"]:
        lv = np.zeros(xs_mat.shape[1], dtype=np.int64)
        for x in gt["left"]:
            lv ^= 1 if x == -1 else vals[x]
        rv = np.zeros(xs_mat.shape[1], dtype=np.int64)
        for x in gt["right"]:
            rv ^= 1 if x == -1 else vals[x]
        vals.append(lv & rv)
    out = np.zeros(xs_mat.shape[1], dtype=np.int64)
    for x in prog["outputs"][0]:
        out ^= 1 if x == -1 else vals[x]
    return out


sgn = (U >> 19) & 1
F24 = (U & ((1 << 20) - 1)) | (sgn * (0xF << 20))
hi7 = ((F24 >> 17) + (253 - 6 * v)) & 127
F24 = (F24 & ((1 << 17) - 1)) | (hi7 << 17)
f16 = (F24 >> 23) & 1

mask14_22 = ((1 << 9) - 1) << 14
F24 = np.where(y_m[3] == 0, F24 ^ mask14_22, F24)
hi8 = ((F24 >> 16) + (1 + 2 * v)) & 255
F24 = (F24 & ((1 << 16) - 1)) | (hi8 << 16)
f15 = (F24 >> 23) & 1

F24 = np.where((y_m[3] ^ y_m[4]) == 1, F24 ^ mask14_22, F24)
hi9 = ((F24 >> 15) + (257 + 2 * v)) & 511
F24 = (F24 & ((1 << 15) - 1)) | (hi9 << 15)
f14 = (F24 >> 23) & 1

F24 = np.where((y_m[4] ^ y_m[5]) == 1, F24 ^ mask14_22, F24)
s14 = ((F24 >> 14) & 511) + (257 + 2 * v)
c14 = (s14 >> 9) & 1
F24 = (F24 & ((1 << 14) - 1)) | ((s14 & 511) << 14) | ((((F24 >> 23) ^ c14) & 1) << 23)
fp = (F24 >> 23) & 1
print(f"[{time.time()-t0:.1f}s] ALL 3.13M fp == y[6] err:", int((fp != y_m[6]).sum()), flush=True)

env = {f"v{i}": (v >> i) & 1 for i in range(7)}
env.update({
    "f16": f16, "f15": f15, "f14": f14, "fp": fp,
    "y3": y_m[3], "y4": y_m[4], "y5": y_m[5], "y6": y_m[6], "y7": y_m[7], "y8": y_m[8],
})
specs = json.load(open(WORK + "/m7_progs/main_specs.json"))
for nm, tgt in [
    ("y3_pre16", y_m[3]),
    ("y3_xor_y4_pre15", y_m[3] ^ y_m[4]),
    ("y4_xor_y5_pre14", y_m[4] ^ y_m[5]),
    ("y5_post14", y_m[5]),
    ("y4_end", y_m[4]),
    ("ret_v4", (v >> 4) & 1),
]:
    pr = json.load(open(WORK + f"/m7_progs/{nm}.prog.json"))
    mat = np.stack([env[x] for x in specs[nm]["inputs"]], axis=0)
    err = int((eval_prog_vec(pr, mat) != tgt).sum())
    print(f"  {nm} ({len(pr['gates'])} ANDs): ALL 3.13M err={err}", flush=True)

for b in (0, 1):
    nm = f"y6_v6_{b}"
    pr = json.load(open(WORK + f"/m7_progs/{nm}.prog.json"))
    m = v6 == b
    mat = np.stack([env[x][m] for x in specs[nm]["inputs"]], axis=0)
    err = int((eval_prog_vec(pr, mat) != y_m[6][m]).sum())
    print(f"  {nm} ({len(pr['gates'])} ANDs): ALL 3.13M err={err}", flush=True)


def fast_care(in_names, vals):
    keys = np.zeros(len(Q), dtype=np.int64)
    for ii, nm in enumerate(in_names):
        keys |= env[nm] << ii
    n_k = 1 << len(in_names)
    seen0 = np.bincount(keys[vals == 0], minlength=n_k)
    seen1 = np.bincount(keys[vals == 1], minlength=n_k)
    conf = int(((seen0 > 0) & (seen1 > 0)).sum())
    care = {}
    for k in range(n_k):
        if seen0[k] > 0 and seen1[k] == 0:
            care[k] = 0
        elif seen1[k] > 0 and seen0[k] == 0:
            care[k] = 1
    return care, conf


# Synth v5_xor_y5(y3, y4, y6, v4, v3, v2)
in_v5 = ["y3", "y4", "y6", "v4", "v3", "v2"]
care_v5, conf_v5 = fast_care(in_v5, v5 ^ y_m[5])
print(f"[{time.time()-t0:.1f}s] v5_xor_y5 care={len(care_v5)}/64 conf={conf_v5}", flush=True)
assert conf_v5 == 0
pr_v5y5 = synth_fast(6, care_v5)
mat = np.stack([env[x] for x in in_v5], axis=0)
err = int((eval_prog_vec(pr_v5y5, mat) != (v5 ^ y_m[5])).sum())
print(f"  SYNTH v5_xor_y5: {len(pr_v5y5['gates'])} ANDs! ALL 3.13M err={err}", flush=True)
assert err == 0
pr_v5y5["inputs"] = in_v5
json.dump(pr_v5y5, open(WORK + "/m7_progs/v5_xor_y5.prog.json", "w"))

# Check y6 candidates too!
for cand in [
    ["v2", "v3", "v4", "v5", "v6", "y7"],
    ["v1", "v2", "v3", "v4", "v5", "v6", "y7"],
    ["v2", "v3", "v4", "v5", "v6", "y7", "y8"],
]:
    cd, cf = fast_care(cand, y_m[6])
    print(f"  y6 from {cand}: care={len(cd)}/{1<<len(cand)}, conf={cf}", flush=True)
    if cf == 0 and len(cand) == 6:
        pr_y6 = synth_fast(6, cd)
        print(f"    SYNTH y6_6in: {len(pr_y6['gates'])} ANDs!", flush=True)
        pr_y6["inputs"] = cand
        json.dump(pr_y6, open(WORK + "/m7_progs/y6_6in.prog.json", "w"))
