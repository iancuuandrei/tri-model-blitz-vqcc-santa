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
from angles import WITNESS, fit

cfg_ctrl = fit()
print(f"Control fusion36: rot={cfg_ctrl['rotations']}, margin={cfg_ctrl['margin']}, charge={cfg_ctrl['charge']:.6f}")

# Build a representative test set including all 34 witnesses, small x, dyadic boundaries, and 12k stratified randoms
rng = np.random.default_rng(12345)
parts = [np.array(WITNESS, dtype=np.int64), np.arange(1, 513, dtype=np.int64)]
for p in range(9, 22):
    lo = max(1, (1 << p) - 16)
    hi = min(3133452, (1 << p) + 16)
    parts.append(np.arange(lo, hi + 1, dtype=np.int64))
# Sample uniformly across all k=0..9 intervals to catch extreme P and d everywhere
for k_bin in range(10):
    lo = max(4, 1 << (20 - 2 * k_bin)) if k_bin < 10 else 4
    hi = min(3133452, (1 << (22 - 2 * k_bin)) - 1)
    if hi > lo:
        cnt = min(hi - lo + 1, 1500)
        parts.append(rng.integers(lo, hi + 1, cnt, dtype=np.int64))
x = np.unique(np.concatenate(parts))
print(f"Sample size N={len(x)}")

k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
target, tol = reference(x)
off61 = offset(x).astype(np.uint64) << 61

def solve_angles_lp(y_word, label=""):
    """Solve minimax LP for 33 angles + bias on observable(y_word, k)."""
    w = observable(y_word, k)
    err = ((w.astype(np.uint64) << 28) + off61 - target).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    t = tol.astype(np.float64)
    # Maximize margin m (in ticks): |err + bias + A @ delta| <= t - m
    # First check feasibility with relative ratio r, then maximize absolute margin m!
    # Minimize (-m): err + bias + A@delta + m <= t  and  -err - bias - A@delta + m <= t
    # Use iterative cutting-plane on N points (super fast!)
    idx = np.unique(np.concatenate([np.arange(min(400, len(x))), np.argsort(np.abs(err) / t)[-600:]]))
    for it in range(8):
        n = len(idx)
        X = np.column_stack([np.ones(n), A[idx]])
        # vars: [bias, delta_0..32, neg_m] (35 vars), minimize neg_m
        c_obj = np.zeros(35); c_obj[-1] = 1.0
        # err + X@v - neg_m <= t  =>  X@v - neg_m <= t - err
        # -err - X@v - neg_m <= t => -X@v - neg_m <= t + err
        A_ub = np.vstack([
            np.column_stack([X, -np.ones(n)]),
            np.column_stack([-X, -np.ones(n)]),
        ])
        b_ub = np.concatenate([t[idx] - err[idx], t[idx] + err[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
        if not res.success:
            print(f"  [{label}] LP failed: {res.message}")
            return None
        v = res.x[:34]
        pred = err + v[0] + A @ v[1:]
        slack = t - np.abs(pred)
        worst_idx = np.argsort(slack)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx) or slack.min() >= -res.x[-1] - 10:
            break
        idx = new_idx
    m_min = float(slack.min())
    max_rat = float(np.max(np.abs(pred) / t))
    charge = 33 / 4 * (0.56 * math.log2(2**64 * 33 / (math.pi * m_min)) + 5.3) if m_min > 0 else float("inf")
    print(f"  [{label:36s}] margin={m_min:13.1f}  max_rat={max_rat:.4f}  rot_T={charge:8.3f} (dT={charge-cfg_ctrl['charge']:+7.3f})")
    return m_min, max_rat, charge

print("\n=== EXP 1: Exact control baseline vs hsearch depth ablation (33 angles LP) ===")
h_ctrl = correction()
u_ctrl = 2 * P + h_ctrl[(P >> 7) + 2048]
y_ctrl, _ = main(q, u_ctrl)
solve_angles_lp(y_ctrl, "control (depth=13, no idle)")

for depth in (13, 12, 11, 10, 9, 8):
    # Spec with linear_low=False (exact cube) and varying depth
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    # Count how many rows i are active (i < j, i+j <= depth)
    pairs = [(i, j) for i in range(1, 13) for j in range(i + 1, 13) if i + j <= depth]
    nrows = max((i for i, j in pairs), default=0)
    u_d = 2 * P + h_d[(P >> 7) + 2048]
    y_d, _ = main(q, u_d)
    solve_angles_lp(y_d, f"hsearch depth={depth:2d} (rows={nrows}, pairs={len(pairs):2d})")

print("\n=== EXP 2: Quantized P -> h(P_hi) precision floor (dropping low bits of P!) ===")
for shift in (7, 8, 9, 10, 11):
    # Center P_hi in each bin of width 2^shift
    P_mid = ((P >> shift) << shift) + (1 << (shift - 1))
    h_q = np.rint((P_mid.astype(np.float64)**2)/(2**25) + (8.0 * P_mid.astype(np.float64)**3)/(2**54)).astype(np.int64)
    y_q, _ = main(q, 2 * P + h_q)
    solve_angles_lp(y_q, f"h(P>>{shift:2d}) ({19-shift:2d} bits of P)")

print("\n=== EXP 3: Piecewise-linear Chebyshev h(P) on b-bit P cells ===")
for b in (3, 4, 5):
    step = 1 << (19 - b)
    cell = (P + (1 << 18)) >> (19 - b)
    P0 = -(1 << 18) + cell * step + (step >> 1)
    dP = P - P0
    # Max quadratic deviation on cell is (step/2)^2 / 2^25 = 2^(11-2b); Chebyshev adds half!
    quad_half = 0.5 * ((step / 2.0) ** 2) / (2.0 ** 25)
    h0 = (P0.astype(np.float64)**2)/(2**25) + (8.0 * P0.astype(np.float64)**3)/(2**54) + quad_half
    hp = (2.0 * P0.astype(np.float64))/(2**25) + (24.0 * P0.astype(np.float64)**2)/(2**54)
    h_pwl = np.rint(h0 + hp * dP).astype(np.int64)
    y_pwl, _ = main(q, 2 * P + h_pwl)
    solve_angles_lp(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)")

print("\n=== EXP 4: Centered injection of h(P) into MAIN rows t=10..0 (fixing overflow!) ===")
# Inject H_c = h(P) - 1024 in [-1026, +1016] using balanced signed digits or unsigned offset!
# Wait: for signed non-restoring division, if we add H at t=11..0, check whether adding a 1-bit shift
# or injecting BEFORE vs AFTER sign check avoids 10-bit overflow!
h_val = h_ctrl[(P >> 7) + 2048]
for off in (1024, 1020, 512, 0):
    # Express H = h_val - off in signed non-restoring digits sum_{t=0}^{10} sig_t * 2^t (sig_t in {-1,+1})?
    # Wait: any odd integer in [-2047, 2047] has a unique {-1,+1} expansion!
    H_odd = ((h_val - off) | 1)  # error <= 1 in h!
    # Decode H_odd = sum_{t=0}^{10} (2*b_t - 1) * 2^t => b = (H_odd + 2047) // 2
    b_bits = (H_odd + 2047) >> 1
    v = (1 << 27) + 2 * P + off - 3 * d * (1 << 17)
    ovf = 0
    for t in range(16, -1, -1):
        s = (v < 0).astype(np.int64)
        v = v - (1 - 2 * s) * (d << t)
        if t <= 10:
            bt = (b_bits >> t) & 1
            v = v + ((2 * bt - 1) << t)
        bad = int(np.sum((v < -(512 << t)) | (v >= (512 << t))))
        ovf += bad
    # Also test injecting ONLY on t=10..0 with bit t added to v BEFORE sign check (i.e. into row t+1's result)?
    print(f"  Signed-digit injection off={off:4d}: total 10-bit window overflows = {ovf}")

# Test adding H into v BEFORE sign check at each step t=10..0!
H_pos = h_val + 4  # in [2, 2044]
v = (1 << 27) + 2 * P - 4 - 3 * d * (1 << 17)
ovf_pre = {}
for t in range(16, -1, -1):
    if t <= 10:
        ht = (H_pos >> t) & 1
        v = v + (ht << t)
    s = (v < 0).astype(np.int64)
    v = v - (1 - 2 * s) * (d << t)
    bad = int(np.sum((v < -(512 << t)) | (v >= (512 << t))))
    if bad: ovf_pre[t] = bad
print(f"  Pre-sign unsigned H_pos=h+4 injection at t=10..0: window overflows = {ovf_pre}")

# Check exact match with main(q, 2*P + h_val) when pre-sign injected!
# Wait: if we inject BEFORE sign check, s_t = (v + ht*2^t < 0), which means ht must be added BEFORE row t's sign!
# What if we inject ht at row t+1 (i.e., bit t is injected inside row t+1 at bit position t, which is BELOW row t+1's window)?
# No, row t's window is [t..t+9], and sign is reg[t+10], already decided at row t+1!
# Wait: check what happens if we wrap v to 10 bits at each step with signed-digit injection off=1024!
H_odd = ((h_val - 1024) | 1)
b_bits = (H_odd + 2047) >> 1
v = (1 << 27) + 2 * P + 1024 - 3 * d * (1 << 17)
y_sd = np.full_like(P, 3)
ovf_sd = {}
for t in range(16, -1, -1):
    s = (v < 0).astype(np.int64)
    v = v - (1 - 2 * s) * (d << t)
    if t <= 10:
        bt = (b_bits >> t) & 1
        v = v + ((2 * bt - 1) << t)
    bad = int(np.sum((v < -(512 << t)) | (v >= (512 << t))))
    if bad: ovf_sd[t] = bad
print(f"  Signed-digit off=1024 detailed overflows: {ovf_sd}")

print("\n=== EXP 5: Weighted-digit / Non-binary phase features on y_lin (no FIVE/LIFT/RECOVER) ===")
# What if we use y_lin + M extra binary curvature features (e.g. top bits of Delta y, or h_bits * q_cell)
# Test 1: Adding a quantized m-bit Delta_y_hat to y_lin (exact integer addition) -> how many bits of Delta_y_hat suffice?
y_lin, _ = main(q, 2 * P)
dy_true = 128.0 * h_val / d
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_true / step_dy).astype(np.int64)) * step_dy
    y_plus = y_lin + dy_q
    nbits = int(dy_q.max() // step_dy).bit_length()
    solve_angles_lp(y_plus, f"y_lin + quant(dy, step={step_dy}, {nbits}b)")
