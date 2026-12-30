import os, sys, time, math
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
for p in (
    ROOT / "architecture" / "q36_hybrid_div1",
    ROOT / "architecture" / "q35_m7_div12",
    ROOT / "architecture" / "q35_q36_u19",
    ROOT / "architecture" / "q36_back_end",
    ROOT / "architecture" / "council58" / "skip",
    ROOT / "architecture" / "council58" / "skip" / "vendor",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from folded import correction
from exception import offset
from numeric import reference
import endpoint_opt
import main_opt_q36
import exact_lp_3m
from opt_taps_hyb import adjust_pre_div2_hyb

def phase_t(m):
    if m <= 0:
        return 999.0
    eps = math.pi * m / (2**64) / 33.0
    return 33.0 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

N = 3133452
xs = np.arange(1, N + 1, dtype=np.int64)
t0 = time.time()
target, tol = reference(xs)
ofs = offset(xs).astype(np.uint64) << np.uint64(61)
h_cor = correction()
k_route, q_in, P, _, _ = adjust_pre_div2_hyb(xs)
U = 2 * P + h_cor[(P >> 7) + 2048]
print(f"Prepared K5_F6_s_dc15 (316.50 T) on 3.13M in {time.time()-t0:.1f}s", flush=True)

for j3m, j6l, bm_delta in [("mux", 0, 0.0), ("dm1", 0, -2.5), ("mux", 1, -2.0), ("dm1", 1, -4.5)]:
    t1 = time.time()
    y0, _ = main_opt_q36.bm_tail_oracle(q_in, U, j3_mode=j3m, j6_low=j6l)
    y1, _ = main_opt_q36.bm_tail_oracle(q_in, U ^ 1, j3_mode=j3m, j6_low=j6l)
    w0 = endpoint_opt.observable(y0, k_route, fmask=3)
    w1 = endpoint_opt.observable(y1, k_route, fmask=3)
    m_fix, wx_fix, d_fix, b_fix, _, _ = exact_lp_3m.solve_lp_3m_exact(w0, k_route, target, tol, off_units=ofs)
    inv = (w0 == w1)
    m_inv, wx_inv, d_inv, b_inv, _, _ = exact_lp_3m.solve_lp_3m_exact(w0[inv], k_route[inv], target[inv], tol[inv], off_units=ofs[inv])
    wx_fix = int(wx_fix) + 1
    wx_inv = int(xs[inv][wx_inv])
    # Count how many inputs fail at d_inv on BOTH parities? No, check how many inputs violate y0 or y1 at d_inv!
    # Wait: compute exact slack on w0 and w1 using d_inv, b_inv!
    lut = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    L0 = lut @ d_inv[0:11]; L1 = lut @ d_inv[11:22]; L2 = lut @ d_inv[22:33]
    def slack_of(w):
        e = ((w.astype(np.uint64) << 28) + ofs - target).view(np.int64)
        c0 = (w & 0x7FF).astype(np.int32); c1 = ((w >> 11) & 0x7FF).astype(np.int32); c2 = ((w >> 22) & 0x7FF).astype(np.int32)
        return tol - np.abs(e + b_inv + L0[c0] + L1[c1] + L2[c2])
    s0 = slack_of(w0); s1 = slack_of(w1)
    mand0 = int(np.sum((s0 <= 0) ^ (s1 <= 0)))
    both_bad = int(np.sum((s0 <= 0) & (s1 <= 0)))
    mand_25m = int(np.sum((s0 < 25_000_000) ^ (s1 < 25_000_000)))
    arith = 1416.00 + bm_delta
    print(
        f"j3={j3m:3s} j6={j6l} (arith={arith:.2f}T, {bm_delta:+.1f}T) | "
        f"M_fix={m_fix:+12,d} (wx={wx_fix:7d}) | M_inv={m_inv:+12,d} (wx={wx_inv:7d}) | "
        f"both_bad={both_bad}, mand(<=0)={mand0}, mand(<25M)={mand_25m} [{time.time()-t1:.1f}s]",
        flush=True,
    )
