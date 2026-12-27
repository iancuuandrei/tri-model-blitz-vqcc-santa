import os, sys, numpy as np
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel, wordlib
from compare_q35_champions import MAX_X, norm_root_m
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from fast_b35_d36 import div2_clean
from solve_d36a_wordlib import eval_t37_clamped, build_exact_wordlib_word

xs = np.arange(1, MAX_X + 1, dtype=np.int64)
k7, n7, Q7, d7, delta7 = norm_root_m(xs, m=7)
f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)
s1, Q1, _ = div1_delta_d_trunc(Q7, delta7, rows=18, F1=4, rule="1and")
z2, P19, _, _ = div2_clean(Q7, Q1, np.where(f8 == 1, 8, 0), rows1=18, rows2=18, F2=1, fold_k8=True)
raw_N, _ = eval_t37_clamped(P19)
N20 = _wrap(raw_N ^ f9, 20)
y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
W = imodel.end_word(k7, y_m, digits=26, junk=True)
wd = build_exact_wordlib_word(xs, W, n_rots=33)
err = wd.error_units().astype(np.int64)
marg = wd.tol.astype(np.int64) - np.abs(err)
print("=== TOP 15 WORST MARGIN AT ROUND 0 ===")
for i in np.argsort(marg)[:15]:
    print(f"x={xs[i]:7d} k={k7[i]:2d} Q={Q7[i]:3d} P19={P19[i]:8d} err={err[i]:+15,d} tol={int(wd.tol[i]):13,d} ratio={abs(err[i])/int(wd.tol[i]):.4f} marg={marg[i]:+15,d}")
print("=== TOP 10 WORST RATIO AT ROUND 0 ===")
rat = np.abs(err).astype(np.float64) / wd.tol.astype(np.float64)
for i in np.argsort(rat)[-10:][::-1]:
    print(f"x={xs[i]:7d} k={k7[i]:2d} Q={Q7[i]:3d} P19={P19[i]:8d} err={err[i]:+15,d} tol={int(wd.tol[i]):13,d} ratio={rat[i]:.4f} marg={marg[i]:+15,d}")
print("=== CHECK x=1..20 ===")
for i in range(20):
    print(f"x={xs[i]:7d} k={k7[i]:2d} err={err[i]:+15,d} tol={int(wd.tol[i]):13,d} ratio={rat[i]:.4f} rest={wd.rest[i]}")
