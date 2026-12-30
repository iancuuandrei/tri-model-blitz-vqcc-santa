# SPDX-License-Identifier: Apache-2.0
"""Quick 5-second diagnostic comparing m=7 vs m=8 error anatomy on all 3,133,452 inputs."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import (
    load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, solve_lp_margin, MAX_X
)
from router import observable

target, tol = load_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)

# 1. Compare m=7 baseline (council58/skip without idle taps vs with idle taps)
k7, n7, q7, dl7 = norm_root_m(x, 7)
_, D7, _ = div1_fast(q7, dl7, 7, F1=5, adapt_upto=15)
D7c = D7 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k7 - 7, 0, 2)]
_, P7, _ = div2_fast(q7, D7c, 7, F2=1, mux_upto=18)
from folded import correction
h7 = correction()
u7 = 2 * P7 + h7[(P7 >> 7) + 2048]
y7, _, _ = main_m(q7, u7, 7, mux_stop=3)
w7 = observable(y7, k7)
m33_7, ch33_7, wx7 = solve_lp_margin(w7, target, tol, n_rot=33, skip_low_x=4)
# Also check exact error (u - u_ex) for m=7 and m=8!
c0_7 = (q7 << 3) + 4
u_ex7 = (1 << 27) * (c0_7 / np.sqrt(n7.astype(np.float64)) - 1.0)
du7 = u7[3:] - u_ex7[3:]
y_ex7 = (1 << 36) / np.sqrt(n7[3:].astype(np.float64))
dy7 = y7[3:] - y_ex7
print(f"m=7 skip (no idle tap): du in [{du7.min():+.2f},{du7.max():+.2f}] (span {du7.max()-du7.min():.2f}), dy in [{dy7.min():+.3f},{dy7.max():+.3f}] (span {dy7.max()-dy7.min():.3f}), M33={m33_7/1e6:+.2f}M (wx={wx7})")

# 2. Now m=8!
k8, n8, q8, dl8 = norm_root_m(x, 8)
c0_8 = (q8 << 2) + 2
u_ex8 = (1 << 27) * (c0_8 / np.sqrt(n8.astype(np.float64)) - 1.0)
y_ex8 = (1 << 36) / np.sqrt(n8[3:].astype(np.float64))

_, D8, _ = div1_fast(q8, dl8, 8, F1=5, adapt_upto=14)
D8c = D8 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k8 - 7, 0, 2)]
_, P8, _ = div2_fast(q8, D8c, 8, F2=1, mux_upto=17)

# Check EXACT u_ex8 through main_m(q8, round(u_ex8), 8)!!
u8_ideal = np.rint(u_ex8).astype(np.int64)
y8_id, _, w_id = main_m(q8, u8_ideal, 8, mux_stop=3)
dy8_id = y8_id[3:] - y_ex8
m33_id, ch33_id, wx_id = solve_lp_margin(observable(y8_id, k8), target, tol, n_rot=33, skip_low_x=4)
print(f"m=8 IDEAL u_ex        : dy in [{dy8_id.min():+.3f},{dy8_id.max():+.3f}] (span {dy8_id.max()-dy8_id.min():.3f}), M33={m33_id/1e6:+.2f}M (ch={ch33_id:.2f}T, wx={wx_id})")

# Check 2*P8 + exact quad+cubic(P8) through main_m!
u8_exh = np.rint(2 * P8 + (P8.astype(np.float64)**2) / (2**25) + (P8.astype(np.float64)**3) / (2**51)).astype(np.int64)
du8_exh = u8_exh[3:] - u_ex8[3:]
y8_exh, _, _ = main_m(q8, u8_exh, 8, mux_stop=3)
dy8_exh = y8_exh[3:] - y_ex8
m33_exh, ch33_exh, wx_exh = solve_lp_margin(observable(y8_exh, k8), target, tol, n_rot=33, skip_low_x=4)
print(f"m=8 P8 + exact f(P8)  : du in [{du8_exh.min():+.2f},{du8_exh.max():+.2f}] (span {du8_exh.max()-du8_exh.min():.2f}), dy in [{dy8_exh.min():+.3f},{dy8_exh.max():+.3f}] (span {dy8_exh.max()-dy8_exh.min():.3f}), M33={m33_exh/1e6:+.2f}M (wx={wx_exh})")

# Print worst du8_exh inputs!
idx_lo = np.argmin(du8_exh) + 4
idx_hi = np.argmax(du8_exh) + 4
print(f"  worst du8_exh lo: x={idx_lo} k={k8[idx_lo-1]} q={q8[idx_lo-1]} P={P8[idx_lo-1]} du={du8_exh[idx_lo-4]:+.2f}")
print(f"  worst du8_exh hi: x={idx_hi} k={k8[idx_hi-1]} q={q8[idx_hi-1]} P={P8[idx_hi-1]} du={du8_exh[idx_hi-4]:+.2f}")

# Check WITHOUT D8 ^ CODE (pure D8)!
_, P8_nc, _ = div2_fast(q8, D8, 8, F2=1, mux_upto=17)
u8_nc = np.rint(2 * P8_nc + (P8_nc.astype(np.float64)**2) / (2**25) + (P8_nc.astype(np.float64)**3) / (2**51)).astype(np.int64)
du8_nc = u8_nc[3:] - u_ex8[3:]
y8_nc, _, _ = main_m(q8, u8_nc, 8, mux_stop=3)
dy8_nc = y8_nc[3:] - y_ex8
m33_nc, ch33_nc, wx_nc = solve_lp_margin(observable(y8_nc, k8), target, tol, n_rot=33, skip_low_x=4)
print(f"m=8 NO-CODE + ex f(P) : du in [{du8_nc.min():+.2f},{du8_nc.max():+.2f}] (span {du8_nc.max()-du8_nc.min():.2f}), dy in [{dy8_nc.min():+.3f},{dy8_nc.max():+.3f}] (span {dy8_nc.max()-dy8_nc.min():.3f}), M33={m33_nc/1e6:+.2f}M (wx={wx_nc})")

# Also check L=7, 8 with exact h_spec_m and print worst dy!
for L in (7, 8):
    B = 18 - L
    h = h_spec_m(8, L, 11, shift=-1, cubic_mode="none")
    u = 2 * P8 + h[(P8 >> L) + (1 << (B - 1))]
    du = u[3:] - u_ex8[3:]
    y, _, _ = main_m(q8, u, 8, mux_stop=3)
    dy = y[3:] - y_ex8
    # Check ratio err / tol (without LP delta, just constant bias!)
    err_raw = ((observable(y, k8)[3:].astype(np.uint64) << 28) - target[3:]).view(np.int64)
    med = np.median(err_raw)
    print(f"m=8 L={L} d=11: du in [{du.min():+.2f},{du.max():+.2f}] (span {du.max()-du.min():.2f}), dy in [{dy.min():+.3f},{dy.max():+.3f}] (span {dy.max()-dy.min():.3f})")
    # Check exact error of h vs P^2/2^25 + P^3/2^51
    dh = h[(P8 >> L) + (1 << (B - 1))] - ((P8.astype(np.float64)**2) / (2**25) + (P8.astype(np.float64)**3) / (2**51))
    print(f"   dh = h - f_ex(P) in [{dh[3:].min():+.2f}, {dh[3:].max():+.2f}] (span {dh[3:].max()-dh[3:].min():.2f})")
    # Check x with worst |dy - mean|
    worst_lo = int(np.argmin(dy)) + 4
    worst_hi = int(np.argmax(dy)) + 4
    print(f"   worst dy lo: x={worst_lo} k={k8[worst_lo-1]} q={q8[worst_lo-1]} dy={dy[worst_lo-4]:+.3f} du={du[worst_lo-4]:+.2f} dh={dh[worst_lo-1]:+.2f}")
    print(f"   worst dy hi: x={worst_hi} k={k8[worst_hi-1]} q={q8[worst_hi-1]} dy={dy[worst_hi-4]:+.3f} du={du[worst_hi-4]:+.2f} dh={dh[worst_hi-1]:+.2f}")
