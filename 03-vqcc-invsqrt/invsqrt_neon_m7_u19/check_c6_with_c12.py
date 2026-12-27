"""check_c6_with_c12.py — 3-second check of c_6 == ((eh6'==0) & (c_12 | (H8==0 & lo6'==29))) | (lo6' < Dza_s(H8, eh6'))!"""
import sys, numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_undo_3m import eval_2zone_ho_h4_local
sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel

xs = np.arange(1, MAX_X + 1, dtype=np.int64)
k, n, Q, d, delta = norm_root_m(xs, m=7)
f8 = ((k == 8) | (k == 9)).astype(np.int64)
s1, _ = imodel.div1(Q, delta, rows=17)
D2 = (1 - s1[1]) << 17
for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
D2 = imodel._wrap(D2 + (s1[18] ^ f8), 18)
z2, _ = imodel.div2(Q, D2, rows=18)
_, P19 = imodel.quotient(z2)
u_P = np.unique(P19)

P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
raw_N_all, C_all, Dza_all, Dzb_all, _ = eval_2zone_ho_h4_local(P_all, 0, 2)
Dza_s = Dza_all + 14; Dzb_s = Dzb_all - 14
c12 = (((2 * (u_P & 2047)) + C_all[u_P + (1 << 18)]) >> 12) & 1
Dza_u = Dza_s[u_P + (1 << 18)]
c6_t = ((2 * (u_P & 31) + Dza_u) >> 6) & 1
lo6_p = (2 * (u_P & 31) + Dza_u) & 63
eh6 = (u_P >> 5) & 63
eh6_p = (eh6 + c6_t) & 63
H8 = u_P >> 11
Dza_g = Dza_s[((H8 << 11) | (eh6_p << 5)) + (1 << 18)]

c6_r1 = ((eh6_p == 0) & (c12 == 1)).astype(np.int64) | (lo6_p < Dza_g).astype(np.int64)
bad1 = np.nonzero(c6_r1 != c6_t)[0]
print(f"Rule 1 ((eh6'==0 & c12) | (lo6' < Dza_g)): errors = {len(bad1)}")
for i in bad1[:10]:
    print(f"  P19={u_P[i]} H8={H8[i]} eh6={eh6[i]} eh6'={eh6_p[i]} lo6'={lo6_p[i]} Dza_g={Dza_g[i]} c12={c12[i]} c6_t={c6_t[i]}")
# Check Rule 2: include H8==0!
c6_r2 = ((eh6_p == 0) & ((c12 == 1) | ((H8 == 0) & (lo6_p == 29)))).astype(np.int64) | (lo6_p < Dza_g).astype(np.int64)
print(f"Rule 2 (+ (H8==0 & lo6'==29)): errors = {int(np.count_nonzero(c6_r2 != c6_t))}")
# Check Rule 3: what if we compare lo6' < Dza_g + (eh6'==0 & H8==0)?
c6_r3 = ((eh6_p == 0) & (c12 == 1)).astype(np.int64) | (lo6_p < Dza_g + ((eh6_p == 0) & (H8 == 0)).astype(np.int64)).astype(np.int64)
print(f"Rule 3 (+1 at eh6'==0 & H8==0): errors = {int(np.count_nonzero(c6_r3 != c6_t))}")
