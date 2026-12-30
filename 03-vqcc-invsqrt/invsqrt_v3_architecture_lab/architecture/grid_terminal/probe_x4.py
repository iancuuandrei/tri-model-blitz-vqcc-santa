import sys, os, math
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
from hsearch import spec
from router import observable
from idle import adjusted
from angles import WITNESS, fit

cfg_ctrl = fit()

rng = np.random.default_rng(12345)
parts = [np.array(WITNESS, dtype=np.int64), np.arange(4, 513, dtype=np.int64)]
for p in range(9, 22):
    lo = max(4, (1 << p) - 16)
    hi = min(3133452, (1 << p) + 16)
    parts.append(np.arange(lo, hi + 1, dtype=np.int64))
for k_bin in range(10):
    lo = max(4, 1 << (20 - 2 * k_bin)) if k_bin < 10 else 4
    hi = min(3133452, (1 << (22 - 2 * k_bin)) - 1)
    if hi > lo:
        parts.append(rng.integers(lo, hi + 1, min(hi - lo + 1, 1500), dtype=np.int64))
x = np.unique(np.concatenate(parts))  # x >= 4 (x=1,2,3 have retunable SMALL_N!)

k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
target, tol = reference(x)

def solve_lp_x4(y_word, label=""):
    w = observable(y_word, k)
    # Note: y_word must be in [2^25, 2^26) for router bit-25=1 invariant!
    oob = int(np.sum((y_word < (1 << 25)) | (y_word >= (1 << 26))))
    err = ((w.astype(np.uint64) << 28) - target).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    t = tol.astype(np.float64)
    idx = np.unique(np.concatenate([np.arange(min(400, len(x))), np.argsort(np.abs(err) / t)[-600:]]))
    for it in range(10):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        c_obj = np.zeros(35); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -np.ones(n)]), np.column_stack([-X, -np.ones(n)])])
        b_ub = np.concatenate([t[idx] - err[idx], t[idx] + err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
        v = res.x[:34]
        pred = err + v[0] + A @ v[1:]
        slack = t - np.abs(pred)
        worst_idx = np.argsort(slack)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx) or slack.min() >= -res.x[-1] - 10:
            break
        idx = new_idx
    m_min = float(slack.min())
    wi = int(np.argmin(slack))
    max_rat = float(np.max(np.abs(pred) / t))
    charge = 33 / 4 * (0.56 * math.log2(2**64 * 33 / (math.pi * m_min)) + 5.3) if m_min > 0 else float("inf")
    print(f"  [{label:34s}] oob={oob:2d} margin={m_min:12.0f} max_rat={max_rat:.4f} worst_x={x[wi]:7d}(k={k[wi]}) rot_T={charge:7.3f}")
    return m_min, max_rat, charge

h_ctrl = correction()
u_ctrl = 2 * P + h_ctrl[(P >> 7) + 2048]
y_ctrl_idle, _ = adjusted(q, u_ctrl, k)
y_ctrl_noidle, _ = main(q, u_ctrl)
solve_lp_x4(y_ctrl_idle, "control + idle (x>=4)")
solve_lp_x4(y_ctrl_noidle, "control no-idle (x>=4)")

print("\n--- hsearch depth ablation (recentered shift!) ---")
for depth in (13, 12, 11, 10, 9):
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    # Recenter shift to match h_ctrl mean!
    diff_mean = int(round(np.mean(h_ctrl - h_d)))
    u_d = 2 * P + h_d[(P >> 7) + 2048] + diff_mean
    y_d, _ = main(q, u_d)
    solve_lp_x4(y_d, f"hsearch depth={depth:2d} (shift+{diff_mean:+d})")

print("\n--- Quantized P -> h(P_hi) (x>=4) ---")
for shift in (7, 8, 9, 10, 11):
    P_mid = ((P >> shift) << shift) + (1 << (shift - 1))
    h_q = np.rint((P_mid.astype(np.float64)**2)/(2**25) + (8.0 * P_mid.astype(np.float64)**3)/(2**54)).astype(np.int64)
    y_q, _ = main(q, 2 * P + h_q)
    solve_lp_x4(y_q, f"h(P>>{shift:2d}) ({19-shift:2d} bits)")

print("\n--- Chebyshev PWL h(P) on b-bit P cells (x>=4) ---")
for b in (3, 4, 5, 6):
    step = 1 << (19 - b)
    cell = (P + (1 << 18)) >> (19 - b)
    P0 = -(1 << 18) + cell * step + (step >> 1)
    dP = P - P0
    quad_half = 0.5 * ((step / 2.0) ** 2) / (2.0 ** 25)
    h0 = (P0.astype(np.float64)**2)/(2**25) + (8.0 * P0.astype(np.float64)**3)/(2**54) + quad_half
    hp = (2.0 * P0.astype(np.float64))/(2**25) + (24.0 * P0.astype(np.float64)**2)/(2**54)
    h_pwl = np.rint(h0 + hp * dP).astype(np.int64)
    y_pwl, _ = main(q, 2 * P + h_pwl)
    solve_lp_x4(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)")

print("\n--- y_lin + quant(dy) (x>=4) ---")
y_lin, _ = main(q, 2 * P)
dy_true = 128.0 * h_ctrl[(P >> 7) + 2048] / d
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_true / step_dy).astype(np.int64)) * step_dy
    y_plus = y_lin + dy_q
    nbits = int(dy_q.max() // step_dy).bit_length()
    solve_lp_x4(y_plus, f"y_lin + quant(dy, step={step_dy}, {nbits}b)")
