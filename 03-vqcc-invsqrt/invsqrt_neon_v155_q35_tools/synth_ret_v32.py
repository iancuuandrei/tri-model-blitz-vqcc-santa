#!/usr/bin/env python3
"""Synthesize min-AND ret_v3, ret_v2 (for EPN.emit_ring cap=4 lanes!) and y6_diff."""
import json
import sys
import time
from pathlib import Path
import numpy as np

WORK = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools")
sys.path.insert(0, str(WORK))
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from synth_m7_all_progs import synth_fast, eval_prog

t0 = time.time()
z = np.load(WORK / "m7_cr_cache.npz")
P19 = z["P19"].astype(np.int64); Q = z["Q"].astype(np.int64)
T = P19 >> 7; s = (T < 0).astype(np.int64); Tf = np.where(s == 1, ~T, T) & 2047
A_u = Tf.copy(); P10 = np.zeros_like(Tf)
for j in range(11):
    for i in range(j):
        xij = ((Tf >> i) ^ (Tf >> j)) & 1
        if i + j >= 11: A_u -= xij << (i + j - 11)
        elif i + j == 10: P10 += xij
A_u -= (P10 + 1) >> 1
cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
slot = (T & 1) ^ 1
tot_u = A_u + (1 - slot) + np.where(s == 1, -1, 1) * cub4_u[Tf >> 7]
U = 2 * (P19 + (tot_u >> 1)) + slot
y_m, _ = imodel.main_div(Q, U, tail=7, top=18)
v = Q - 128
env = {f"v{i}": (v >> i) & 1 for i in range(7)}
for j in range(3, 15):
    env[f"y{j}"] = y_m[j]


def get_care(ins, tgt, mask=None):
    if mask is None: mask = np.ones(len(Q), dtype=bool)
    keys = np.zeros(int(mask.sum()), dtype=np.int64)
    for ii, nm in enumerate(ins): keys |= env[nm][mask] << ii
    vv = tgt[mask]; nk = 1 << len(ins)
    s0 = np.bincount(keys[vv == 0], minlength=nk)
    s1 = np.bincount(keys[vv == 1], minlength=nk)
    assert not ((s0 > 0) & (s1 > 0)).any()
    return {k: (0 if s0[k] else 1) for k in range(nk) if (s0[k] or s1[k])}


# 1. ret_v3 from ['y3','y4','y5','y6','y7','y8','v2'] (7 inputs, care=95/128)
ins3 = ["y3", "y4", "y5", "y6", "y7", "y8", "v2"]
cd3 = get_care(ins3, env["v3"])
print(f"[{time.time()-t0:.1f}s] Synthesizing ret_v3 (7 in, care={len(cd3)})...", flush=True)
pr3 = synth_fast(7, cd3)
if pr3:
    pr3["inputs"] = ins3
    json.dump(pr3, open(WORK / "m7_progs/ret_v3.prog.json", "w"))
    print(f"  ret_v3: {len(pr3['gates'])} ANDs!", flush=True)
else:
    print("  ret_v3: synth_fast returned None, trying Shannon split on y3...", flush=True)
    # Split on y3 (bit 0) -> two 6-input subproblems!
    for y3v in (0, 1):
        cd3s = get_care(ins3[1:], env["v3"], env["y3"] == y3v)
        prs = synth_fast(6, cd3s)
        print(f"    ret_v3 (y3={y3v}): {len(prs['gates']) if prs else None} ANDs", flush=True)
        if prs:
            prs["inputs"] = ins3[1:]
            json.dump(prs, open(WORK / f"m7_progs/ret_v3_y3_{y3v}.prog.json", "w"))

# 2. ret_v2 from ['y3','y4','y5','y6','y7','y8','y9','v1'] split on (y3, y4) or y3!
ins2 = ["y3", "y4", "y5", "y6", "y7", "y8", "y9", "v1"]
# Check if y3 alone or (y3, y4) simplifies ret_v2!
for y3v in (0, 1):
    for y4v in (0, 1):
        m = (env["y3"] == y3v) & (env["y4"] == y4v)
        if not m.any(): continue
        cd2s = get_care(ins2[2:], env["v2"], m)
        prs = synth_fast(6, cd2s)
        print(f"    ret_v2 (y3={y3v},y4={y4v}, care={len(cd2s)}): {len(prs['gates']) if prs else None} ANDs", flush=True)

# 3. y6_diff = y6(v6=1) ^ y6_v6_0(v1..v5, y7) on v6==1!
pr0 = json.load(open(WORK / "m7_progs/y6_v6_0.prog.json"))
ins6 = ["v1", "v2", "v3", "v4", "v5", "y7"]
m1 = env["v6"] == 1
vals0 = [env[nm][m1] for nm in ins6]
for gt in pr0["gates"]:
    lv = np.zeros(int(m1.sum()), dtype=np.int64)
    for x in gt["left"]: lv ^= (1 if x == -1 else vals0[x])
    rv = np.zeros(int(m1.sum()), dtype=np.int64)
    for x in gt["right"]: rv ^= (1 if x == -1 else vals0[x])
    vals0.append(lv & rv)
f0_m1 = np.zeros(int(m1.sum()), dtype=np.int64)
for x in pr0["outputs"][0]: f0_m1 ^= (1 if x == -1 else vals0[x])
diff_v = np.zeros(len(Q), dtype=np.int64)
diff_v[m1] = env["y6"][m1] ^ f0_m1
cd_d = get_care(ins6, diff_v, m1)
pr_d = synth_fast(6, cd_d)
print(f"[{time.time()-t0:.1f}s] y6_diff (care={len(cd_d)}): {len(pr_d['gates']) if pr_d else None} ANDs!", flush=True)
if pr_d:
    pr_d["inputs"] = ins6
    json.dump(pr_d, open(WORK / "m7_progs/y6_diff.prog.json", "w"))
