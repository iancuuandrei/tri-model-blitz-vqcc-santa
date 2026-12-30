import sys, numpy as np
sys.path.insert(0, "architecture/council58"); sys.path.insert(0, "architecture/council58/engine"); sys.path.insert(0, "architecture/council58/engine/vendor"); sys.path.insert(0, "architecture/neon58_short"); sys.path.insert(0, "architecture/o35_curve"); sys.path.insert(0, "architecture/o35_front_v2")
import explore_short as E, test_centered as T, full_domain_verify as FD
from screen_winners import div1_ext
from diag_and_pareto import div2_partial
from screen_track_ab import p_from_z2
from verify_full_domain_taps import SN0, BASE_CFG, eval_cubic_unclamped
from screen_v2 import z_bits, folded_square_trunc
from round_lp import fit as round_lp_fit

base = np.load("architecture/council58/base.npy", mmap_mode="r")
xs = np.arange(1, 100001, dtype=np.int64)
k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
s1, _, _ = div1_ext(q, dr, F1=5, j6_mode="1", j7_mode="s", tail_mode="adapt_all")
D = E.div2_dividend_m(s1, 18)
z2, _, _ = div2_partial(q, D, F2=1, mux_upto=13)
P = p_from_z2(z2, k)

c = (2 * q + 1) * 8.0
u_ex = (1 << 27) * (c / np.sqrt(n.astype(np.float64)) - 1.0)

for L in (6, 7):
    B = 20 - L; so = 27 - 2 * L
    TL = P >> L; ZL = z_bits(TL, B)
    sq, _, _ = folded_square_trunc(ZL, B, so, 16, keep_half=True)
    c3 = np.minimum(eval_cubic_unclamped(ZL, "4q_2and"), 60)
    fe = (sq + c3) & ~1
    u0 = 2 * P + fe; u1 = u0 | 1
    y0, _ = E.main_m(q, u0, 6); w0 = T.obs_standard(y0, k)
    y1, _ = E.main_m(q, u1, 6); w1 = T.obs_standard(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - base["ref"][:100000]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - base["ref"][:100000]).view(np.int64)
    du = u0 - u_ex
    print(f"\n=== L={L} du=[{du.min():+.2f}, {du.max():+.2f}] (x>=4: [{du[3:].min():+.2f}, {du[3:].max():+.2f}]) ===")
    for xi in (1, 2, 3, 11, 552, 85177):
        i = xi - 1
        print(f"  x={xi:6d} k={k[i]} q={q[i]} P={P[i]:8d} u0={u0[i]:8d} u_ex={u_ex[i]:10.2f} du={u0[i]-u_ex[i]:+7.2f} e0/tol={e0[i]/base['tol'][i]:+8.4f} e1/tol={e1[i]/base['tol'][i]:+8.4f}")
    # Check max |e0/tol| across ALL 100,000!
    r0 = np.abs(e0) / base["tol"][:100000]; r1 = np.abs(e1) / base["tol"][:100000]
    rmin = np.minimum(r0, r1)
    top5 = np.argsort(-rmin)[:5]
    print(f"  Top 5 raw |e|/tol (before delta): {[(int(xs[i]), round(float(r0[i]),3), round(float(r1[i]),3), round(float(u0[i]-u_ex[i]),2)) for i in top5]}")
