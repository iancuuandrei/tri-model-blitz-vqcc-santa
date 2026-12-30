import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor", ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
import explore_short as E, test_centered as T
from short_parity import N
from round_lp import fit
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")

def diag(tag, L, ub, cmode="4q_2and", drop_x63=False):
    db = np.load(HERE / f"p_{tag}.npy", mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, cmode)
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fg = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    u_even = 2 * p + fg[(p >> L) + half_n]
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    tol = ref["tol"]
    sl_use = slice(63, N) if drop_x63 else slice(0, N)
    sol, both = fit([w0[sl_use], w1[sl_use]], [e0[sl_use], e1[sl_use]], tol[sl_use], BASE_CFG, allow=True, mask=0)
    best = both.max(0)
    off = 63 if drop_x63 else 0
    bad = np.argsort(best)[:6]
    # Also check how many x < 64 are negative!
    n_neg_lo = int(np.sum(best[:63] < 0)) if not drop_x63 else 0
    n_neg_hi = int(np.sum(best[63:] < 0)) if not drop_x63 else int(np.sum(best < 0))
    print(f"  {tag:16s} L={L} ub={ub:+d} drop63={str(drop_x63):5s} | M={sol['margin']:13,d} | neg(<=63)={n_neg_lo:2d} neg(>63)={n_neg_hi:4d} | worst={[(int(i+1+off), int(k[i+off]), int(q[i+off]), int(best[i])) for i in bad[:4]]}", flush=True)

for tag, L, ub in [
    ("f5_aall_d2dm1", 6, +1),
    ("f5_aall_d2dm1", 6,  0),
    ("f5_aall_d2dm1", 7, +1),
    ("f5_aall_f22",   8, +1),
    ("f5_a13_d2base", 6, +1),
]:
    diag(tag, L, ub, drop_x63=False)
    diag(tag, L, ub, drop_x63=True)
