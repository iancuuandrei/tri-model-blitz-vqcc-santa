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
from exception import adjust_pre_div2, offset
from folded import correction
from hsearch import spec
from router import observable
from idle import adjusted
from angles import WITNESS, fit

cfg_ctrl = fit()

# Stratified sample over x >= 4 (x=1,2,3 have retunable SMALL_N constants in NORM at 0 T)
rng = np.random.default_rng(20261229)
parts = [np.array(WITNESS, dtype=np.int64), np.arange(4, 513, dtype=np.int64)]
for p in range(9, 22):
    lo = max(4, (1 << p) - 16)
    hi = min(3133452, (1 << p) + 16)
    parts.append(np.arange(lo, hi + 1, dtype=np.int64))
for k_bin in range(10):
    lo = max(4, 1 << (20 - 2 * k_bin)) if k_bin < 10 else 4
    hi = min(3133452, (1 << (22 - 2 * k_bin)) - 1)
    if hi > lo:
        parts.append(rng.integers(lo, hi + 1, min(hi - lo + 1, 2000), dtype=np.int64))
x = np.unique(np.concatenate(parts))
print(f"Sample N={len(x)} (x>=4), control rot_T={cfg_ctrl['charge']:.4f}, margin={cfg_ctrl['margin']}")

k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
target, tol = reference(x)

def solve_rel_and_margin(y_word, label="", extra_cols=None):
    """First find minimum relative ratio r = max(|err + b + A@d| / tol).
    If r < 1, then maximize absolute margin m = min(tol - |err + b + A@d|)."""
    oob = int(np.sum((y_word < (1 << 25)) | (y_word >= (1 << 26))))
    w = observable(y_word, k)
    err = ((w.astype(np.uint64) << 28) - target).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    if extra_cols is not None:
        A = np.column_stack([A, extra_cols])
    nfeat = A.shape[1]
    t = tol.astype(np.float64)

    # Step 1: minimize relative ratio r via cutting plane
    idx = np.unique(np.concatenate([np.arange(min(400, len(x))), np.argsort(np.abs(err) / t)[-600:]]))
    r_val = float("inf")
    v = None
    for _ in range(12):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        c_obj = np.zeros(nfeat + 2); c_obj[-1] = 1.0
        A_ub = np.vstack([
            np.column_stack([X, -t[idx]]),
            np.column_stack([-X, -t[idx]]),
        ])
        b_ub = np.concatenate([-err[idx], err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (nfeat + 1) + [(0, None)], method="highs")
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
        print(f"  [{label:38s}] FAIL oob={oob:2d} min_rel={r_val:.4f} worst_x={x[wi]:7d}(k={k[wi]})")
        return dict(label=label, ok=False, oob=oob, min_rel=r_val, worst_x=int(x[wi]))

    # Step 2: maximize absolute margin m!
    slack = t - np.abs(pred)
    idx = np.unique(np.concatenate([idx, np.argsort(slack)[:400]]))
    for _ in range(12):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        c_obj = np.zeros(nfeat + 2); c_obj[-1] = 1.0
        A_ub = np.vstack([
            np.column_stack([X, -np.ones(n)]),
            np.column_stack([-X, -np.ones(n)]),
        ])
        b_ub = np.concatenate([t[idx] - err[idx], t[idx] + err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (nfeat + 2), method="highs")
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
    n_rot = nfeat
    charge = n_rot / 4.0 * (0.56 * math.log2(2**64 * n_rot / (math.pi * m_min)) + 5.3) if m_min > 0 else float("inf")
    print(f"  [{label:38s}] PASS oob={oob:2d} min_rel={r_val:.4f} margin={m_min:12.0f} rot_T={charge:7.3f} (dT={charge-cfg_ctrl['charge']:+6.2f}) wx={x[wi]}")
    return dict(label=label, ok=True, oob=oob, min_rel=r_val, margin=m_min, rot_T=charge, dT=charge-cfg_ctrl['charge'], worst_x=int(x[wi]))

results = []
h_ctrl = correction()
u_ctrl = 2 * P + h_ctrl[(P >> 7) + 2048]
y_ctrl_idle, _ = adjusted(q, u_ctrl, k)
y_ctrl_noidle, _ = main(q, u_ctrl)

print("\n=== 1. Control & hsearch depth ablation (recentered) ===")
results.append(solve_rel_and_margin(y_ctrl_idle, "control + idle (depth=13)"))
results.append(solve_rel_and_margin(y_ctrl_noidle, "control no-idle (depth=13)"))

for depth in (13, 12, 11, 10, 9):
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    # exact analytic target mean matching
    diff_mean = int(round(np.mean(h_ctrl - h_d)))
    u_d = 2 * P + h_d[(P >> 7) + 2048] + diff_mean
    y_d, _ = main(q, u_d)
    results.append(solve_rel_and_margin(y_d, f"hsearch depth={depth:2d} (shift+{diff_mean:+d})"))

print("\n=== 2. Quantized P -> h(P >> s) (with +4 shift to prevent y<2^25 oob) ===")
for shift in (7, 8, 9, 10, 11):
    P_mid = ((P >> shift) << shift) + (1 << (shift - 1))
    h_q = np.rint((P_mid.astype(np.float64)**2)/(2**25) + (8.0 * P_mid.astype(np.float64)**3)/(2**54)).astype(np.int64)
    # Check exact shift=0 vs +4
    y_q, _ = main(q, 2 * P + h_q)
    results.append(solve_rel_and_margin(y_q, f"h(P>>{shift:2d}) ({19-shift:2d}b P, +0)"))

print("\n=== 3. Chebyshev PWL h(P) on b-bit P cells ===")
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
    results.append(solve_rel_and_margin(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)"))

print("\n=== 4. Post-MAIN Terminal Addition: y_lin + quant(Delta_y) ===")
y_lin, _ = main(q, 2 * P)
h_exact_f = (P.astype(np.float64)**2)/(2**25) + (8.0 * P.astype(np.float64)**3)/(2**54)
dy_exact_f = 128.0 * h_exact_f / d
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    y_plus = y_lin + dy_q
    nbits = int(dy_q.max() // step_dy).bit_length()
    results.append(solve_rel_and_margin(y_plus, f"y_lin + round(dy_exact, step={step_dy}, {nbits}b)"))

# Also test 5-bit q cell approximation of 1/d in Delta_y!
q_hi = (q - 128) >> 2  # 5 bits
d_cell = 2 * (128 + (q_hi << 2) + 1.5) + 1
dd = d - d_cell
dy_q5_const = np.rint(128.0 * h_exact_f / d_cell).astype(np.int64)
dy_q5_lin = np.rint(128.0 * h_exact_f * (1.0 / d_cell - dd / (d_cell**2))).astype(np.int64)
results.append(solve_rel_and_margin(y_lin + dy_q5_const, "y_lin + dy(5b q-cell const)"))
results.append(solve_rel_and_margin(y_lin + dy_q5_lin, "y_lin + dy(5b q-cell linear dq)"))

print("\n=== 5. Direct Phase-Domain Weighted Digits on y_lin (NO addition into y_lin!) ===")
# Add k-shifted bits of quant(dy_exact, step=s) as EXTRA rotations on top of y_lin!
for step_dy in (1, 2, 4):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    # Shifted by k: w_dy = dy_q << k. Which bit positions are ever nonzero?
    w_dy = dy_q << k
    active_bits = [j for j in range(36) if np.any((w_dy >> j) & 1)]
    extra = ((w_dy[:, None] >> np.array(active_bits)) & 1).astype(np.float64)
    results.append(solve_rel_and_margin(y_lin, f"y_lin + {len(active_bits)} extra rot (step={step_dy})", extra_cols=extra))

# What about NON-binary / unshifted features? Wait: k scales target by 2^k, check if 5-bit P cells * (k?) works!
# Test adding 5-bit folded P^2 terms * 2^k via 1/d_cell vs exact:
# Actually test: what if we drop BM_TAIL's lowest bits or keep y_lin and add ONLY top b bits of dy?
for top_b in (7, 8, 9):
    step_dy = 1 << (10 - top_b)
    dy_q = ((np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy)
    w_dy = dy_q << k
    active_bits = [j for j in range(36) if np.any((w_dy >> j) & 1)]
    extra = ((w_dy[:, None] >> np.array(active_bits)) & 1).astype(np.float64)
    results.append(solve_rel_and_margin(y_lin, f"y_lin + {top_b}b dy -> +{len(active_bits)} rot", extra_cols=extra))

Path("architecture/grid_terminal/lp_study.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nSaved architecture/grid_terminal/lp_study.json")
