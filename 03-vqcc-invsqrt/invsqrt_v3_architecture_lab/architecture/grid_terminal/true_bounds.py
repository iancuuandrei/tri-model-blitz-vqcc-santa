import sys, os, math, json, time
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

# Build rich stratified sample over x >= 4 (N ~ 12,500)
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
k, q, P, D_in, _ = adjust_pre_div2(x)
d = 2 * q + 1
target, tol = reference(x)
h_ctrl = correction()
h_exact_f = (P.astype(np.float64)**2)/(2**25) + (8.0 * P.astype(np.float64)**3)/(2**54)
dy_exact_f = 128.0 * h_exact_f / d

def solve_pure_shift(y_word, label="", extra_cols=None, extra_fixed_ticks=None):
    """Exact pure shift w = y_word << k (33 arbitrary rotations j=0..32, Clifford/T at j>=33).
    Zero k=9 router artifact; measures TRUE mathematical precision & rotation charge."""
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
        return dict(label=label, ok=False, oob=oob, min_rel=r_val, worst_x=int(x[wi])), None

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
    return dict(label=label, ok=True, oob=oob, min_rel=r_val, margin=m_min, n_rot=nfeat, rot_T=charge, dT=charge-cfg_ctrl['charge'], worst_x=int(x[wi])), v

res_all = []
print("=== FAMILY 1: Pre-MAIN h(P) precision floor (pure w = y << k, R=33) ===")
u_ctrl = 2 * P + h_ctrl[(P >> 7) + 2048]
y_ctrl, _ = main(q, u_ctrl)
r, _ = solve_pure_shift(y_ctrl, "control h_ctrl (depth=13, no idle)"); res_all.append(r)

for depth in (13, 12, 11, 10, 9):
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    diff_mean = int(round(np.mean(h_ctrl - h_d)))
    y_d, _ = main(q, 2 * P + h_d[(P >> 7) + 2048] + diff_mean)
    r, _ = solve_pure_shift(y_d, f"hsearch depth={depth:2d} (shift{diff_mean:+d})"); res_all.append(r)

for shift in (7, 8, 9, 10, 11):
    P_mid = ((P >> shift) << shift) + (1 << (shift - 1))
    h_q = np.rint((P_mid.astype(np.float64)**2)/(2**25) + (8.0 * P_mid.astype(np.float64)**3)/(2**54)).astype(np.int64)
    y_q, _ = main(q, 2 * P + h_q)
    r, _ = solve_pure_shift(y_q, f"h_exact(P>>{shift:2d}) ({19-shift:2d}b P)"); res_all.append(r)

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
    r, _ = solve_pure_shift(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)"); res_all.append(r)

print("\n=== FAMILY 2: Post-MAIN Quotient Addition y_lin + Delta_y (pure w = y << k, R=33) ===")
y_lin, _ = main(q, 2 * P)
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    y_plus = y_lin + dy_q
    nbits = int(dy_q.max() // step_dy).bit_length()
    r, _ = solve_pure_shift(y_plus, f"y_lin + round(dy, step={step_dy}, {nbits}b)"); res_all.append(r)

q_hi = (q - 128) >> 2  # 5-bit q cell
d_cell = 2 * (128 + (q_hi << 2) + 1.5) + 1
dd = d - d_cell
dy_q5_const = np.rint(128.0 * h_exact_f / d_cell).astype(np.int64)
dy_q5_lin = np.rint(128.0 * h_exact_f * (1.0 / d_cell - dd / (d_cell**2))).astype(np.int64)
r, _ = solve_pure_shift(y_lin + dy_q5_const, "y_lin + dy(5b q-cell const)"); res_all.append(r)
r, _ = solve_pure_shift(y_lin + dy_q5_lin, "y_lin + dy(5b q-cell linear dq)"); res_all.append(r)

print("\n=== FAMILY 3: Separate Weighted-Digit Phase Channel on y_lin (NO addition into y_lin!) ===")
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    w_dy = dy_q << k
    active_bits = [j for j in range(36) if np.any((w_dy >> j) & 1)]
    extra = ((w_dy[:, None] >> np.array(active_bits)) & 1).astype(np.float64)
    # Include dy_q << (28+k) as base ticks so LP only fits small deltas!
    extra_ticks = (w_dy.astype(np.uint64) << 28)
    r, _ = solve_pure_shift(y_lin, f"y_lin + {len(active_bits):2d} extra ZP (step={step_dy})", extra_cols=extra, extra_fixed_ticks=extra_ticks)
    res_all.append(r)

print("\n=== FAMILY 4: Full-domain (3,133,452) verification of top passing encodings ===")
def full_domain_check(name, y_fn, use_fusion_obs=False):
    t0 = time.monotonic()
    obs_fn = observable if use_fusion_obs else (lambda yy, kk: yy << kk)
    y0 = y_fn(q, P, k)
    w0 = obs_fn(y0, k)
    e0 = ((w0.astype(np.uint64) << 28) - target).view(np.int64).astype(np.float64)
    A0 = ((w0[:, None] >> np.arange(33)) & 1).astype(np.float64)
    t0_v = tol.astype(np.float64)
    # Initial LP on sample
    idx = np.unique(np.concatenate([np.arange(min(400, len(x))), np.argsort(np.abs(e0)/t0_v)[-600:]]))
    v_bias, v_d = 0.0, np.zeros(33)
    for _ in range(10):
        n = len(idx)
        X = np.column_stack([np.ones(n), A0[idx]])
        c_obj = np.zeros(35); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -np.ones(n)]), np.column_stack([-X, -np.ones(n)])])
        b_ub = np.concatenate([t0_v[idx] - e0[idx], t0_v[idx] + e0[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*35, method="highs")
        v_bias, v_d = res.x[0], res.x[1:34]
        sl = t0_v - np.abs(e0 + v_bias + A0 @ v_d)
        wi = np.argsort(sl)[:250]
        ni = np.union1d(idx, wi)
        if len(ni) == len(idx): break
        idx = ni

    # Full domain scan (2 refinement rounds!)
    N = 3133452
    CHUNK = 131072
    aug_x = x.copy()
    for rnd in range(3):
        min_sl = 1e30
        max_rat = 0.0
        oob_tot = 0
        wxs, wsls = [], []
        for lo in range(4, N + 1, CHUNK):
            hi = min(N + 1, lo + CHUNK)
            xc = np.arange(lo, hi, dtype=np.int64)
            kc, qc, Pc, _, _ = adjust_pre_div2(xc)
            yc = y_fn(qc, Pc, kc)
            oob_tot += int(np.sum((yc < (1 << 25)) | (yc >= (1 << 26))))
            wc = obs_fn(yc, kc)
            tc, tolc = reference(xc)
            ec = ((wc.astype(np.uint64) << 28) - tc).view(np.int64).astype(np.float64)
            pred = ec + v_bias
            for j in range(33):
                pred += (((wc >> j) & 1).astype(np.float64)) * v_d[j]
            sl = tolc.astype(np.float64) - np.abs(pred)
            rt = np.abs(pred) / tolc.astype(np.float64)
            max_rat = max(max_rat, float(rt.max()))
            k_pick = min(20, len(sl))
            wi = np.argpartition(sl, k_pick)[:k_pick]
            wxs.append(xc[wi]); wsls.append(sl[wi])
            min_sl = min(min_sl, float(sl.min()))
        wxs = np.concatenate(wxs); wsls = np.concatenate(wsls)
        print(f"    [{name:30s}] rnd {rnd}: oob={oob_tot:5d} min_sl={min_sl:12.0f} max_rat={max_rat:.5f} ({time.monotonic()-t0:.1f}s)")
        if rnd == 2:
            break
        order = np.argsort(wsls)[:300]
        aug_x = np.unique(np.concatenate([aug_x, wxs[order]]))
        ka, qa, Pa, _, _ = adjust_pre_div2(aug_x)
        ya = y_fn(qa, Pa, ka)
        wa = obs_fn(ya, ka)
        ta, tola = reference(aug_x)
        ea = ((wa.astype(np.uint64) << 28) - ta).view(np.int64).astype(np.float64)
        Aa = ((wa[:, None] >> np.arange(33)) & 1).astype(np.float64)
        pred_a = ea + v_bias + Aa @ v_d
        sl_a = tola.astype(np.float64) - np.abs(pred_a)
        idx = np.argsort(sl_a)[:1800]
        n = len(idx)
        X = np.column_stack([np.ones(n), Aa[idx]])
        c_obj = np.zeros(35); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -np.ones(n)]), np.column_stack([-X, -np.ones(n)])])
        b_ub = np.concatenate([tola[idx] - ea[idx], tola[idx] + ea[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*35, method="highs")
        if res.success:
            v_bias, v_d = res.x[0], res.x[1:34]
    charge = 33 / 4.0 * (0.56 * math.log2(2**64 * 33 / (math.pi * min_sl)) + 5.3) if min_sl > 0 else float("inf")
    print(f"  => FULL 3.13M [{name:30s}]: oob={oob_tot} margin={min_sl:.0f} rot_T={charge:.3f} (dT={charge-cfg_ctrl['charge']:+.3f})")
    return dict(name=name, oob=oob_tot, margin=min_sl, max_rat=max_rat, rot_T=charge, dT=charge-cfg_ctrl['charge'])

full_out = []
full_out.append(full_domain_check("h(P>>7) pure shift", lambda qc, Pc, kc: main(qc, 2*Pc + np.rint(((((Pc>>7)<<7)+64).astype(np.float64)**2)/(2**25) + (8.0*(((Pc>>7)<<7)+64).astype(np.float64)**3)/(2**54)).astype(np.int64))[0]))
full_out.append(full_domain_check("h(P>>8) pure shift", lambda qc, Pc, kc: main(qc, 2*Pc + np.rint(((((Pc>>8)<<8)+128).astype(np.float64)**2)/(2**25) + (8.0*(((Pc>>8)<<8)+128).astype(np.float64)**3)/(2**54)).astype(np.int64))[0]))
full_out.append(full_domain_check("y_lin + dy_exact(10b)", lambda qc, Pc, kc: main(qc, 2*Pc)[0] + np.rint(128.0*((Pc.astype(np.float64)**2)/(2**25) + (8.0*Pc.astype(np.float64)**3)/(2**54))/(2*qc+1)).astype(np.int64)))

Path("architecture/grid_terminal/true_bounds.json").write_text(
    json.dumps({"sample": res_all, "full_domain": full_out}, indent=2) + "\n"
)
print("Saved architecture/grid_terminal/true_bounds.json")
