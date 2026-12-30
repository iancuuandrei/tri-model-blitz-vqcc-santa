import sys, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from numeric import reference, main
from exception import adjust_pre_div2, offset
from folded import correction
from router import observable

h_cor = correction()
rng = np.random.default_rng(7)
xs = [np.arange(1, 1025, dtype=np.int64)]
for p in range(10, 22):
    lo = max(1, (1 << p) - 32)
    hi = min(3133452, (1 << p) + 32)
    xs.append(np.arange(lo, hi + 1, dtype=np.int64))
xs.append(rng.integers(1, 3133453, 30000, dtype=np.int64))
x = np.unique(np.concatenate(xs))
mask4 = x >= 4
x = x[mask4]

k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
y_lin, r_lin = main(q, 2 * P)
target, tol = reference(x)
scale_y = 2.0 ** (28 + k)
err_lin = ((y_lin.astype(np.uint64) << (28 + k.astype(np.uint64))) - target).view(np.int64)
dy_exact = -err_lin / scale_y
tol_y = tol / scale_y

print("=== TEST 1: Can 33 angles alone absorb curvature on y_lin (no FIVE/LIFT/RECOVER)? ===")
# Fit delta[0..32] on w_lin = observable(y_lin, k) to minimize max |err|/tol
# Use subset of 4000 points for LP
sub = np.arange(0, len(x), max(1, len(x)//4000))
w_lin = observable(y_lin[sub], k[sub])
A_lin = ((w_lin[:, None] >> np.arange(33)) & 1).astype(np.float64)
e_lin = ((w_lin.astype(np.uint64) << 28) - target[sub]).view(np.int64).astype(np.float64)
t_sub = tol[sub].astype(np.float64)
# Minimize r subject to |e_lin + b + A_lin @ delta| <= r * t_sub
n = len(sub)
# Variables: [b, delta_0..delta_32, r] (35 vars)
X = np.column_stack([np.ones(n), A_lin])
c_obj = np.zeros(35); c_obj[-1] = 1.0
A_ub = np.vstack([
    np.column_stack([X, -t_sub]),
    np.column_stack([-X, -t_sub]),
])
b_ub = np.concatenate([-e_lin, e_lin])
bounds = [(None, None)] * 34 + [(0, None)]
res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
print(f"Pure y_lin + 33 angles: min max(|err|/tol) = {res.fun:.4f} (need < 1.0)")

print("\n=== TEST 2: Piecewise-linear curvature absorption in P on b-bit P cells (h(P) = h(P0) + h'(P0)*dP) ===")
for b in (3, 4, 5, 6):
    # Quantize P in [-2^18, 2^18) to top b bits: cell midpoint P0
    step = 1 << (19 - b)
    idx = (P + (1 << 18)) >> (19 - b)
    P0 = -(1 << 18) + idx * step + (step >> 1)
    dP = P - P0
    # h_lin = h(P0) + h'(P0) * dP
    # where h(p) = p^2 / 2^25 + 8 p^3 / 2^54
    h0 = (P0.astype(np.float64)**2)/(2**25) + (8.0 * P0.astype(np.float64)**3)/(2**54)
    hp = (2.0 * P0.astype(np.float64))/(2**25) + (24.0 * P0.astype(np.float64)**2)/(2**54)
    h_pwl = np.rint(h0 + hp * dP).astype(np.int64)
    dy_pwl = 128.0 * h_pwl / d
    err_pwl = dy_exact - dy_pwl
    # account for constant offset ~ 1.0
    mid = 0.5 * (err_pwl.min() + err_pwl.max())
    ratio = np.max(np.abs(err_pwl - mid) / tol_y)
    # Also run exact main(q, 2*P + h_pwl)
    y_pwl, _ = main(q, 2 * P + h_pwl)
    e_p = ((y_pwl.astype(np.uint64) << (28 + k.astype(np.uint64))) - target).view(np.int64) / scale_y
    mid2 = 0.5 * (e_p.min() + e_p.max())
    print(f"  b={b} ({1<<b:2d} P cells): analytical max|err-mid|/tol_y={ratio:.4f}, main() err range=[{e_p.min():.3f}, {e_p.max():.3f}]")

print("\n=== TEST 3: Injecting h_t directly into MAIN rows t=10..0 (check 10-bit window overflow!) ===")
# Simulate MAIN with U = 2*P, injecting bit t of h(P) (or h(P) - offset) at row t!
for offset_h in (0, 1024):
    # Wait: if we add offset_h to 2^27 + 2P in BM_HEAD (free constant!) and inject H = h(P) - offset_h at rows 10..0
    H = h_cor[(P >> 7) + 2048] - offset_h
    # Check bit decomposition of H + 1024 or signed H
    # Actually test exact non-restoring division starting with v = 2^27 + 2*P + offset_h,
    # running t=16..11 normally, then at t=10..0 adding H_t * 2^t
    v = (1 << 27) + 2 * P + offset_h
    # Exact prefix t=17..11 (i.e. floor division down to 2^11)
    # Wait: let's match fusion36's exact non-restoring schedule!
    # In fusion36, init does R16 = 2^27 + U - 3*d*2^17, then t=16..0: v -= (1 - 2*s)*(d << t)
    v = (1 << 27) + 2 * P + offset_h - 3 * d * (1 << 17)
    overflows = 0
    max_abs_ratio = 0.0
    for t in range(16, -1, -1):
        s = (v < 0).astype(np.int64)
        v = v - (1 - 2 * s) * (d << t)
        if t <= 10:
            # inject bit t of H (for offset_h=0, H in [-2, 2040], handle negative by adding 4 to offset_h)
            pass
    # Clean test with offset_h = -4 (so H_pos = h(P) + 4 in [2, 2044] fits in 11 unsigned bits t=0..10!)
    # and offset_h = 1024 (so H_signed in [-1026, 1016], inject signed bits)
H_pos = h_cor[(P >> 7) + 2048] + 4  # in [2, 2044], 11 unsigned bits!
v = (1 << 27) + 2 * P - 4 - 3 * d * (1 << 17)
y_inj = np.full_like(P, 3) # wait track exact quotient
# Wait: compare final v after t=0 with v_ref = (1<<27) + 2*P + h_cor - (2*h+1)*d!
ovf_rows = {}
for t in range(16, -1, -1):
    s = (v < 0).astype(np.int64)
    v = v - (1 - 2 * s) * (d << t)
    if t <= 10:
        ht = (H_pos >> t) & 1
        v = v + (ht << t)
    # After row t, window is reg[t..t+9] which represents signed values in [-512*2^t, 512*2^t)
    lo_lim = -(512 << t)
    hi_lim = (512 << t) - 1
    bad = int(np.sum((v < lo_lim) | (v > hi_lim)))
    if bad:
        ovf_rows[t] = bad
    y_inj = (y_inj << 1) + (v >= 0)
print(f"  Injecting H_pos=h(P)+4 at rows t=10..0: window overflows = {ovf_rows}")
# Compare y_inj with exact floor((2^27 + 2P + h_cor) / d)
v_ref = (1 << 27) + 2 * P + h_cor[(P >> 7) + 2048]
h_ref = v_ref // (2 * d)
v_ref2 = v_ref - (2 * h_ref + 1) * d
y_ref_int = 2 * h_ref + (v_ref2 >= 0)
print(f"  Max |v_after_t0 - v_ref2| = {np.max(np.abs(v - v_ref2))}, max |y_inj - y_ref_int| = {np.max(np.abs(y_inj - y_ref_int))}")

print("\n=== TEST 4: Weighted-digit / separable approximation of delta_y = 128*h(P)/d ===")
# Express 128/d on 5-bit q cells! Wait: 32 cells of q: q_hi = (q - 128) >> 2, dq = (q - 128) & 3
q_hi = (q - 128) >> 2  # 0..31 (5 bits!)
dq = (q - 128) & 3     # 0..3 (2 bits!)
d_cell = 2 * (128 + (q_hi << 2) + 1.5) + 1  # cell midpoint d
# Approximation 1: constant 128/d_cell per 5-bit q cell
dy_q5_const = 128.0 * h_cor[(P >> 7) + 2048] / d_cell
e_q5c = dy_exact - dy_q5_const
mid = 0.5 * (e_q5c.min() + e_q5c.max())
print(f"  5-bit q cell (const 1/d_cell): err range=[{e_q5c.min():.3f}, {e_q5c.max():.3f}], max|err-mid|/tol_y={np.max(np.abs(e_q5c-mid)/tol_y):.4f}")

# Approximation 2: linear in dq on 5-bit q cell: 1/d ≈ 1/d_cell - (2*dq - 3)/d_cell^2
dd = d - d_cell
dy_q5_lin = 128.0 * h_cor[(P >> 7) + 2048] * (1.0 / d_cell - dd / (d_cell ** 2))
e_q5l = dy_exact - dy_q5_lin
mid = 0.5 * (e_q5l.min() + e_q5l.max())
print(f"  5-bit q cell (linear in dq):   err range=[{e_q5l.min():.3f}, {e_q5l.max():.3f}], max|err-mid|/tol_y={np.max(np.abs(e_q5l-mid)/tol_y):.4f}")

print("\n=== TEST 5: How well is P determined from (y_lin_high, q)? ===")
# Suppose we know q (7 bits) and top m bits of y_lin (bits 24 down to 25-m)
# Since y_lin ≈ 2^34/d + 2^8*P/d, P ≈ (d * y_lin - 2^34) / 2^8
for drop in (12, 13, 14, 15, 16):
    y_hi = (y_lin >> drop) << drop
    # Add half-LSB centering
    y_mid = y_hi + (1 << (drop - 1))
    P_est = (d * y_mid - (1 << 34)) / 256.0
    P_err = np.max(np.abs(P_est - P))
    h_est = (P_est**2)/(2**25) + (8.0 * P_est**3)/(2**54)
    dy_est = 128.0 * h_est / d
    e_est = dy_exact - dy_est
    mid = 0.5 * (e_est.min() + e_est.max())
    print(f"  y_lin >> {drop:2d} ({25-drop:2d} top bits of y_lin): max |P_est-P|={P_err:.0f}, max |dy_err-mid|/tol_y={np.max(np.abs(e_est-mid)/tol_y):.4f}")
