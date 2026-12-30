import sys, numpy as np
sys.path.insert(0, "architecture/council58"); sys.path.insert(0, "architecture/council58/engine"); sys.path.insert(0, "architecture/council58/engine/vendor"); sys.path.insert(0, "architecture/neon58_short"); sys.path.insert(0, "architecture/o35_curve"); sys.path.insert(0, "architecture/o35_front_v2")
import explore_short as E, test_centered as T, full_domain_verify as FD
from screen_winners import div1_ext
from screen_track_ab import div2_gen
from test_scale_enc import p_from_z2_enc
from verify_full_domain_taps import SN0, BASE_CFG, eval_cubic_unclamped
from screen_v2 import z_bits, folded_square_trunc
from short_parity import apply

base = np.load("architecture/council58/base.npy", mmap_mode="r")
xs = np.arange(1, 64, dtype=np.int64)
k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)

for name, f1, j6m, j7m, tm, f2, d2m in [
    ("F1=5 j6_1 (REF)",          5, "1", "s",     "adapt",      1, "baseline"),
    ("F1=5 D1_dm1 + D2_dm1",     5, "1", "s",     "dm1",        1, "dm1"),
    ("F1=5 adapt_all + D2_dm1",  5, "1", "s",     "adapt_all",  1, "dm1"),
    ("F1=4 s_to16 + base",       4, "s", "sym_s", "sym_s_to16", 1, "baseline"),
]:
    s1, _, _ = div1_ext(q, dr, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
    D = E.div2_dividend_m(s1, 18)
    z2, _, _ = div2_gen(q, D, F2=f2, mode=d2m)
    print(f"\n=== {name} (x=1..63, L=6) ===")
    for a8, b9 in [(0, 0), (1, 2), (1, 3), (2, 1)]:
        P = p_from_z2_enc(z2, k, a8=a8, b9=b9)
        T6 = P >> 6; Z6 = z_bits(T6, 14)
        sq, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
        c3 = np.minimum(eval_cubic_unclamped(Z6, "4q_2and"), 60)
        fe = (sq + c3) & ~1
        u0 = 2 * P + fe; u1 = u0 | 1
        y0, _ = E.main_m(q, u0, 6); w0 = T.obs_standard(y0, k)
        y1, _ = E.main_m(q, u1, 6); w1 = T.obs_standard(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) - base["ref"][:63]).view(np.int64) + apply(w0, BASE_CFG["delta"])
        e1 = ((w1.astype(np.uint64) << 28) - base["ref"][:63]).view(np.int64) + apply(w1, BASE_CFG["delta"])
        tol63 = base["tol"][:63]
        s0 = tol63 - np.abs(e0); s1_s = tol63 - np.abs(e1)
        sb = np.maximum(s0, s1_s)
        bad = np.flatnonzero(sb < 0)
        items = [(int(xs[i]), int(k[i]), int(P[i]), round(float(min(abs(e0[i]), abs(e1[i])) / tol63[i]), 3)) for i in np.argsort(sb)[:5]]
        print(f"  ENC({a8},{b9}): n_bad={len(bad):2d} | worst(x,k,P,|e|/tol)={items}")
