# SPDX-License-Identifier: Apache-2.0
import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S
import router_lin, endpoint_opt

x = np.arange(1, 20, dtype=np.int64)
k, n, q, dr = S.M.norm_root(x)
kr = k.copy(); qi = q.copy(); dri = dr.copy()
_, _, q3, dr3 = S.M.norm_root(np.array(S.SMALL_N, dtype=np.int64))
for j in range(1, 4):
    kr[j - 1] = 8; qi[j - 1] = q3[j - 1]; dri[j - 1] = dr3[j - 1]
t, tol = S.reference(x)
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()

s_sk, _ = S.M.div1(qi, dri)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(kr)) ^ cx
P_sk, _ = S.div2_hw(qi, D_sk, mode="skip")
U_sk = 2 * P_sk + h[(P_sk >> 7) + 2048]
y0, _ = S.skip_main(qi, U_sk & ~1)
y1, _ = S.skip_main(qi, U_sk | 1)

for name, fn in [("endpoint_opt (skip)", endpoint_opt.observable), ("router_lin (clean)", router_lin.observable_lin)]:
    print(f"\n=== {name} on SKIP x=1..19 ===")
    w0 = fn(y0, kr); w1 = fn(y1, kr)
    e0 = ((w0.astype(np.uint64) << 28) + off - t).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off - t).view(np.int64)
    for i in range(len(x)):
        print(f"  x={x[i]:2d} k={kr[i]} | e0={e0[i]:+15,d} e1={e1[i]:+15,d} | tol={tol[i]:14,d} | ok={min(abs(e0[i]),abs(e1[i])) < tol[i]}")

# NOW check K=4 F1=5 (1ms bu=0, 1ms bu=-1, s bu=0, s bu=-1) + skip under BOTH observables on x=1..19!
for cm, bu in [("1ms", 0), ("1ms", -1), ("s", 0), ("s", -1)]:
    _, D, _ = S.div1_hyb_exact_hw(qi, dri, K=4, F1=5, cut_mode=cm, bias_uK=bu)
    P, _ = S.div2_hw(qi, D ^ cx, mode="skip")
    U = 2 * P + h[(P >> 7) + 2048]
    y0, _ = S.skip_main(qi, U & ~1); y1, _ = S.skip_main(qi, U | 1)
    for name, fn in [("skip_obs", endpoint_opt.observable), ("clean_obs", router_lin.observable_lin)]:
        w0 = fn(y0, kr); w1 = fn(y1, kr)
        e0 = ((w0.astype(np.uint64) << 28) + off - t).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + off - t).view(np.int64)
        sl = tol - np.minimum(np.abs(e0), np.abs(e1))
        bad = [int(x[i]) for i in range(3, 19) if sl[i] < 0]
        print(f"K=4 {cm:3s} bu={bu:+d} {name:9s} | x=4..19 bad={bad} min_sl(4..19)={sl[3:].min():+14,d}")
