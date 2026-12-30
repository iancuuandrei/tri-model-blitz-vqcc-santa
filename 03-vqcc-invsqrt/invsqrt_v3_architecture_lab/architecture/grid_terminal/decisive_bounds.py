import sys, os, math, json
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
from exception import adjust_pre_div2
from folded import correction
from hsearch import spec
from router import observable
from idle import adjusted
from angles import WITNESS, fit

cfg_ctrl = fit()

# Stratified sample over x >= 16 (k in 0..8, excluding k=9 x=4..15 which uses FOLD_K D^2 + router bit-11)
rng = np.random.default_rng(20261229)
parts = [np.array([w for w in WITNESS if w >= 16], dtype=np.int64), np.arange(16, 513, dtype=np.int64)]
for p in range(9, 22):
    lo = max(16, (1 << p) - 16)
    hi = min(3133452, (1 << p) + 16)
    parts.append(np.arange(lo, hi + 1, dtype=np.int64))
for k_bin in range(9):
    lo = max(16, 1 << (20 - 2 * k_bin))
    hi = min(3133452, (1 << (22 - 2 * k_bin)) - 1)
    if hi > lo:
        parts.append(rng.integers(lo, hi + 1, min(hi - lo + 1, 2000), dtype=np.int64))
x = np.unique(np.concatenate(parts))
k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
target, tol = reference(x)
h_ctrl = correction()
h_exact_f = (P.astype(np.float64)**2)/(2**25) + (8.0 * P.astype(np.float64)**3)/(2**54)
dy_exact_f = 128.0 * h_exact_f / d

def solve_pure_shift(y_word, label="", extra_cols=None, extra_fixed_ticks=None):
    oob = int(np.sum((y_word < (1 << 25)) | (y_word >= (1 << 26))))
    w = y_word << k
    base_ticks = (w.astype(np.uint64) << 28)
    if extra_fixed_ticks is not None:
        base_ticks = base_ticks + extra_fixed_ticks
    err = (base_ticks - target).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    if extra_cols is not None:
        A = np.column_stack([A, extra_cols])
    nfeat = A.shape[1]
    t = tol.astype(np.float64)

    idx = np.unique(np.concatenate([np.arange(min(400, len(x))), np.argsort(np.abs(err) / t)[-600:]]))
    for _ in range(12):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        c_obj = np.zeros(nfeat + 2); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -t[idx]]), np.column_stack([-X, -t[idx]])])
        b_ub = np.concatenate([-err[idx], err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*(nfeat+1)+[(0, None)], method="highs")
        v = res.x[:nfeat + 1]
        pred = err + v[0] + A @ v[1:]
        rats = np.abs(pred) / t
        r_val = float(rats.max())
        worst_idx = np.argsort(rats)[-250:]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx) or r_val <= res.x[-1] + 1e-6:
            break
        idx = new_idx
    wi = int(np.argmax(rats))
    if r_val >= 1.0:
        print(f"  [{label:42s}] FAIL oob={oob:2d} rel={r_val:.4f} wx={x[wi]:7d}(k={k[wi]})")
        return dict(label=label, ok=False, oob=oob, min_rel=r_val, worst_x=int(x[wi]))

    slack = t - np.abs(pred)
    idx = np.unique(np.concatenate([idx, np.argsort(slack)[:400]]))
    for _ in range(12):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        c_obj = np.zeros(nfeat + 2); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -np.ones(n)]), np.column_stack([-X, -np.ones(n)])])
        b_ub = np.concatenate([t[idx] - err[idx], t[idx] + err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*(nfeat+2), method="highs")
        v = res.x[:nfeat + 1]
        pred = err + v[0] + A @ v[1:]
        slack = t - np.abs(pred)
        worst_idx = np.argsort(slack)[:250]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx) or slack.min() >= -res.x[-1] - 50:
            break
        idx = new_idx
    m_min = float(slack.min())
    wi = int(np.argmin(slack))
    charge = nfeat / 4.0 * (0.56 * math.log2(2**64 * nfeat / (math.pi * m_min)) + 5.3) if m_min > 0 else float("inf")
    print(f"  [{label:42s}] PASS oob={oob:2d} rel={r_val:.4f} m={m_min:11.0f} R={nfeat:2d} rot_T={charge:7.3f} (dT={charge-cfg_ctrl['charge']:+6.2f})")
    return dict(label=label, ok=True, oob=oob, min_rel=r_val, margin=m_min, n_rot=nfeat, rot_T=charge, dT=charge-cfg_ctrl['charge'], worst_x=int(x[wi]))

print(f"Sample N={len(x)} over x>=16 (k=0..8, pure shift w = y << k)")
res = []

print("\n=== 1. Pre-MAIN h(P) precision floor (x>=16, R=33) ===")
y_ctrl_idle, _ = adjusted(q, 2*P + h_ctrl[(P>>7)+2048], k)
y_ctrl_no, _ = main(q, 2*P + h_ctrl[(P>>7)+2048])
res.append(solve_pure_shift(y_ctrl_idle, "control + idle (depth=13)"))
res.append(solve_pure_shift(y_ctrl_no, "control no-idle (depth=13)"))

for depth in (12, 11, 10, 9):
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    dm = int(round(np.mean(h_ctrl - h_d)))
    y_d, _ = main(q, 2*P + h_d[(P>>7)+2048] + dm)
    res.append(solve_pure_shift(y_d, f"hsearch depth={depth:2d} (shift{dm:+d})"))

for shift in (7, 8, 9, 10, 11):
    Pm = ((P >> shift) << shift) + (1 << (shift - 1))
    hq = np.rint((Pm.astype(np.float64)**2)/(2**25) + (8.0 * Pm.astype(np.float64)**3)/(2**54)).astype(np.int64)
    y_q, _ = main(q, 2*P + hq)
    res.append(solve_pure_shift(y_q, f"h_exact(P>>{shift:2d}) ({19-shift:2d}b P)"))

for b in (3, 4, 5, 6):
    step = 1 << (19 - b)
    cell = (P + (1 << 18)) >> (19 - b)
    P0 = -(1 << 18) + cell * step + (step >> 1)
    dP = P - P0
    qh = 0.5 * ((step / 2.0) ** 2) / (2.0 ** 25)
    h0 = (P0.astype(np.float64)**2)/(2**25) + (8.0 * P0.astype(np.float64)**3)/(2**54) + qh
    hp = (2.0 * P0.astype(np.float64))/(2**25) + (24.0 * P0.astype(np.float64)**2)/(2**54)
    hpwl = np.rint(h0 + hp * dP).astype(np.int64)
    y_pwl, _ = main(q, 2*P + hpwl)
    res.append(solve_pure_shift(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)"))

print("\n=== 2. Post-MAIN Terminal Quotient Addition y_lin + Delta_y (x>=16, R=33) ===")
y_lin, _ = main(q, 2*P)
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    nb = int(dy_q.max() // step_dy).bit_length()
    res.append(solve_pure_shift(y_lin + dy_q, f"y_lin + round(dy, step={step_dy}, {nb}b)"))

q_hi = (q - 128) >> 2  # 5-bit q cell
d_cell = 2 * (128 + (q_hi << 2) + 1.5) + 1
dd = d - d_cell
dy_q5c = np.rint(128.0 * h_exact_f / d_cell).astype(np.int64)
dy_q5l = np.rint(128.0 * h_exact_f * (1.0 / d_cell - dd / (d_cell**2))).astype(np.int64)
res.append(solve_pure_shift(y_lin + dy_q5c, "y_lin + dy(5b q-cell const)"))
res.append(solve_pure_shift(y_lin + dy_q5l, "y_lin + dy(5b q-cell linear dq)"))

print("\n=== 3. Separate Weighted-Digit Phase Channel on y_lin (x>=16, NO addition into y_lin!) ===")
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    w_dy = dy_q << k
    active_bits = [j for j in range(36) if np.any((w_dy >> j) & 1)]
    extra = ((w_dy[:, None] >> np.array(active_bits)) & 1).astype(np.float64)
    extra_ticks = (w_dy.astype(np.uint64) << 28)
    res.append(solve_pure_shift(y_lin, f"y_lin + {len(active_bits):2d} extra ZP (step={step_dy})", extra_cols=extra, extra_fixed_ticks=extra_ticks))

print("\n=== 4. Can k=0..8 absorb curvature via UNSHIFTED or 5b-q-cell weighted features? ===")
# Test adding 32 one-hot 5-bit P-cell indicators * 1 (unshifted, or shifted by k -> 10*32=320 rotations)
# More practically, test pure dyadic bits of (P_folded^2) (without 1/d!) shifted by k:
h_int = np.rint(h_exact_f).astype(np.int64)
w_h = np.maximum(0, h_int) << k
act_h = [j for j in range(36) if np.any((w_h >> j) & 1)]
extra_h = ((w_h[:, None] >> np.array(act_h)) & 1).astype(np.float64)
res.append(solve_pure_shift(y_lin, f"y_lin + {len(act_h):2d} ZP of h(P) (no 1/d!)", extra_cols=extra_h))

# Also test 5-bit q-cell (32 cells) * h(P) cannot be merged without q*h products!
# Check exact error of 1/d_avg * h(P) (no q dependence at all!):
dy_noq = np.rint(128.0 * h_exact_f / 345.0).astype(np.int64)
res.append(solve_pure_shift(y_lin + dy_noq, "y_lin + h(P)*const (no q dependence!)"))

Path("architecture/grid_terminal/decisive_bounds.json").write_text(json.dumps(res, indent=2) + "\n")
print("\nSaved architecture/grid_terminal/decisive_bounds.json")
