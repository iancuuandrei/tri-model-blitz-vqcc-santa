# SPDX-License-Identifier: Apache-2.0
"""Explore exact algebraic bipolar cubic / folded-square designs and phase margins."""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA
from round_lp import cache, apply, objective, N
from short_end import inputs

t, sq, c3 = SA.formula(0)
c3c = np.minimum(c3, 60)
H_base = (sq + c3c + 1) >> 1
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]
D = np.zeros_like(t)
for i in range(1, 15):
    for j in range(i + 1, 15):
        if i + j <= 16:
            D += (Z[i] ^ Z[j]) << (16 - i - j)

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64)
q = db["q"].astype(np.int64)
k = db["k"].astype(np.int64)
pt = p >> 6
idx = pt + 8192

for xi in range(8):
    print(f"x={xi+1}: q={q[xi]} k={k[xi]} P={p[xi]} T={pt[xi]} c3c={c3c[pt[xi]+8192]} H_base={H_base[pt[xi]+8192]}")

probe = np.r_[np.arange(0, 1024), np.arange(1024, N, 45)]
d_p = db[probe]
q_p = d_p["q"].astype(np.int64)
k_p = d_p["k"].astype(np.int64)
ref_p = ref["ref"][probe]
tol_p = ref["tol"][probe]

def eval_cand(name, H_arr, run_lp=True):
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    u_p = u[probe]
    keys, A = inputs(d_p, u_p & ~1)
    sel = [keys.index(tuple(bb)) for bb in cfg["cnot"]]
    act_p = u_p ^ np.bitwise_xor.reduce(A[:, sel], 1)
    y_p, _ = SA.E.main_m(q_p, act_p, 6)
    w_p = SA.T.obs_standard(y_p, k_p)
    err_p = ((w_p.astype(np.uint64) << 28) - ref_p).view(np.int64)
    sl_old = tol_p - np.abs(err_p + apply(w_p, cfg["phase_fit"]["delta"]))
    bad = np.argsort(sl_old)[:3]
    m_lp = -1e18
    if run_lp:
        bits = np.arange(33, dtype=np.int64)
        S_sc = float(1 << 28)
        sl_cur = sl_old.copy()
        ix = np.argpartition(sl_cur, 700)[:700]
        for _ in range(15):
            A_m = ((w_p[ix, None] >> bits) & 1).astype(np.float64)
            a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
            b_ub = np.r_[(tol_p[ix] - err_p[ix]) / S_sc, (tol_p[ix] + err_p[ix]) / S_sc]
            lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
            if not lp.success:
                break
            d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
            sl_cur = tol_p - np.abs(err_p + apply(w_p, d_new))
            m_lp = int(sl_cur.min())
            if m_lp >= lp.x[-1] * S_sc - 100:
                break
            ix = np.union1d(ix, np.argpartition(sl_cur, 700)[:700])
    print(f"{name:34s} | dups={dups} ovf={ovf} U=[{umin:8d},{umax:8d}] H=[{int(h_main.min())},{int(h_main.max())}] "
          f"| old={int(sl_old.min()):11d} (x>3:{int(sl_old[3:].min()):11d}) | LP={int(m_lp):11d} | bad_x={(probe[bad]+1).tolist()}")

eval_cand("baseline_c3c", H_base)

# Check pure bipolar with varying offsets and exact/clean weights!
def build_bipolar(K_cut, lin_w=None, triple_w=None, quartic=False):
    if lin_w is None:
        lin_w = {1: 64, 2: 56, 3: 31, 4: 16, 5: 8, 6: 4, 7: 2, 8: 1}
    Dc = np.zeros_like(t)
    wsum = 0
    for j, wt in lin_w.items():
        Dc += wt * Z[j]
        wsum += wt
    for i in range(1, 15):
        for j in range(i + 1, 15):
            for kk in range(j + 1, 15):
                s3 = i + j + kk
                if s3 <= K_cut:
                    if triple_w is not None:
                        wt = triple_w.get(s3, 0)
                    else:
                        wt = (3 << (9 - s3)) if s3 <= 9 else (2 if s3 == 10 else 1)
                    if wt:
                        Dc += wt * (Z[i] ^ Z[j] ^ Z[kk])
                        wsum += wt
    if quartic:
        # quartic +1 in c => -2 in D when H==7 (i.e. all Z[2..4] == Z[1] -> wait: |T|>=7/8 => Z1^Z2=Z1^Z3=Z1^Z4=0)
        q4 = ((Z[1] ^ Z[2] ^ 1) & (Z[1] ^ Z[3] ^ 1) & (Z[1] ^ Z[4] ^ 1))
        Dc -= 2 * q4
    return Dc, wsum

for K_cut in (8, 9, 10, 11):
    Dc, wsum = build_bipolar(K_cut)
    # Check offsets around wsum//2 - 2 .. wsum//2 + 2
    for delta_off in (-4, -2, 0, 2):
        off = wsum // 2 + delta_off
        H_c = 4095 - ((D + Dc - off) >> 2)
        eval_cand(f"bip_K{K_cut}_off{off}", H_c, run_lp=(delta_off in (-2, 0)))

# Also check with exact 3*2^(9-s3) scaled or with quartic or with exact cap!
for K_cut in (9, 10, 11):
    Dc, wsum = build_bipolar(K_cut, lin_w={1: 64, 2: 56, 3: 32, 4: 16, 5: 8, 6: 4, 7: 2, 8: 1},
                             triple_w={6: 24, 7: 12, 8: 6, 9: 3, 10: 1, 11: 1}, quartic=False)
    # Wait: what is max H at T=+8128? Let's cap via offset so U_max < 2^20!
    off = min(wsum // 2, 120)
    H_c = 4095 - ((D + Dc - off) >> 2)
    eval_cand(f"bip_clean_K{K_cut}_off{off}", H_c)
    Dc_q, wsum_q = build_bipolar(K_cut, lin_w={1: 64, 2: 56, 3: 32, 4: 16, 5: 8, 6: 4, 7: 2, 8: 1},
                                 triple_w={6: 24, 7: 12, 8: 6, 9: 3, 10: 2, 11: 1}, quartic=True)
    H_cq = 4095 - ((D + Dc_q - 120) >> 2)
    eval_cand(f"bip_quart_K{K_cut}_off120", H_cq)
