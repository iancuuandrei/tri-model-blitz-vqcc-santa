import sys, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from numeric import reference, main
from exception import adjust_pre_div2, offset
from folded import correction
from router import observable
from idle import adjusted
from angles import fit

cfg = fit()
h_cor = correction()

# Build a comprehensive test set: all x<=1024, dyadic boundaries, witnesses, and 50k stratified randoms
rng = np.random.default_rng(20261229)
xs = [np.arange(1, 1025, dtype=np.int64)]
for p in range(10, 22):
    lo = max(1, (1 << p) - 64)
    hi = min(3133452, (1 << p) + 64)
    xs.append(np.arange(lo, hi + 1, dtype=np.int64))
xs.append(np.arange(3133452 - 256, 3133453, dtype=np.int64))
xs.append(rng.integers(1, 3133453, 50000, dtype=np.int64))
x = np.unique(np.concatenate(xs))
print(f"Testing N={len(x)} points")

k, q, P, D_in, k_orig = adjust_pre_div2(x)
d = 2 * q + 1
u_true = 2 * P + h_cor[(P >> 7) + 2048]
y_true, r_true = adjusted(q, u_true, k)
y_true_noidle, _ = main(q, u_true)
y_lin, r_lin = main(q, 2 * P)

target, tol = reference(x)
# Target phase in units of y (before << (28 + k))
# Note: target is mod 2^64, and offset(x) << 61 is for x=1,2,3
# For x >= 4, target ≈ (2^64 / sqrt(x)) = (2^64 * 2^k / sqrt(n))
mask4 = x >= 4
x4, k4, q4, d4, P4 = x[mask4], k[mask4], q[mask4], d[mask4], P[mask4]
y_true4 = y_true[mask4]
y_lin4 = y_lin[mask4]
target4 = target[mask4]
tol4 = tol[mask4]

# Compute exact continuous y_exact from target4:
# phase_approx = (y << (28 + k)) mod 2^64
err_true = ((y_true4.astype(np.uint64) << (28 + k4.astype(np.uint64))) - target4).view(np.int64)
err_lin = ((y_lin4.astype(np.uint64) << (28 + k4.astype(np.uint64))) - target4).view(np.int64)

# Convert to units of y (divide by 2^(28+k))
scale_y = (2.0 ** (28 + k4))
dy_true_vs_exact = -err_true / scale_y
dy_lin_vs_exact = -err_lin / scale_y
tol_y = tol4 / scale_y
dy_diff = y_true_noidle[mask4] - y_lin4

print(f"P range: [{P4.min()}, {P4.max()}]")
print(f"h(P) range: [{h_cor[(P4>>7)+2048].min()}, {h_cor[(P4>>7)+2048].max()}]")
print(f"y_true range: [{y_true4.min()}, {y_true4.max()}] (bits: {int(y_true4.max()).bit_length()})")
print(f"y_lin  range: [{y_lin4.min()}, {y_lin4.max()}] (bits: {int(y_lin4.max()).bit_length()})")
print(f"tol_y  range: [{tol_y.min():.4f}, {tol_y.max():.4f}]")
print(f"dy_true_vs_exact range: [{dy_true_vs_exact.min():.4f}, {dy_true_vs_exact.max():.4f}]")
print(f"dy_lin_vs_exact  range: [{dy_lin_vs_exact.min():.4f}, {dy_lin_vs_exact.max():.4f}]")
print(f"y_true - y_lin   range: [{dy_diff.min()}, {dy_diff.max()}]")

# Check analytical formula for dy_lin_vs_exact = 128 * h_exact(P) / d
# Wait: P is approximate -eps * 2^26, let's check exact residual!
h_analytic = (P4.astype(np.float64) ** 2) / (2.0 ** 25) + ((2.0 * P4.astype(np.float64)) ** 3) / (2.0 ** 54)
dy_analytic = 128.0 * h_analytic / d4
res_analytic = dy_lin_vs_exact - dy_analytic
print(f"dy_lin_vs_exact - 128*h_analytic(P)/d: [{res_analytic.min():.4f}, {res_analytic.max():.4f}], max |res|/tol_y = {np.max(np.abs(res_analytic)/tol_y):.4f}")

# Check using h_cor table
dy_hcor = 128.0 * h_cor[(P4 >> 7) + 2048] / d4
res_hcor = dy_lin_vs_exact - dy_hcor
print(f"dy_lin_vs_exact - 128*h_cor(P)/d:      [{res_hcor.min():.4f}, {res_hcor.max():.4f}], max |res|/tol_y = {np.max(np.abs(res_hcor)/tol_y):.4f}")

# Check expressing dy_lin_vs_exact purely from (y_lin, q)!
y0 = (2.0 ** 34) / d4
delta_ylin = y_lin4 - y0
# eps ≈ -delta_ylin * d / 2^34
dy_from_ylin = (d4 / (2.0 ** 34)) * (delta_ylin ** 2) + ((d4 ** 2) / (2.0 ** 68)) * (delta_ylin ** 3)
res_ylin = dy_lin_vs_exact - dy_from_ylin
print(f"dy_lin_vs_exact - dy_from_ylin:        [{res_ylin.min():.4f}, {res_ylin.max():.4f}], max |res|/tol_y = {np.max(np.abs(res_ylin)/tol_y):.4f}")

# Check how many bits of (q, P) or (q, y_lin) are needed for a table lookup of dy!
print("\n--- Quantization accuracy of delta_y(q_hi, P_hi) ---")
for qb in (3, 4, 5, 6, 7):
    for pb in (4, 5, 6, 7, 8, 9):
        q_idx = (q4 - 128) >> (7 - qb)
        # signed top pb bits of P (P in [-2^18, 2^18))
        p_idx = (P4 + (1 << 18)) >> (19 - pb)
        key = (q_idx << pb) | p_idx
        # compute minimax midpoint per cell
        order = np.argsort(key)
        ks = key[order]
        vs = dy_lin_vs_exact[order]
        ts = tol_y[order]
        splits = np.flatnonzero(np.diff(ks)) + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(ks)]])
        worst_ratio = 0.0
        worst_err = 0.0
        for a, b in zip(starts, ends):
            seg = vs[a:b]
            tseg = ts[a:b]
            # weighted minimax midpoint: minimize max |seg - c| / tseg
            # simple midpoint first
            c = 0.5 * (seg.min() + seg.max())
            r = np.max(np.abs(seg - c) / tseg)
            if r > worst_ratio:
                worst_ratio = r
                worst_err = np.max(np.abs(seg - c))
        if worst_ratio < 2.5:
            print(f"  q_bits={qb} ({1<<qb:3d} cells), P_bits={pb} ({1<<pb:3d} cells) => max |err|={worst_err:.3f}, max |err|/tol_y={worst_ratio:.4f}")
