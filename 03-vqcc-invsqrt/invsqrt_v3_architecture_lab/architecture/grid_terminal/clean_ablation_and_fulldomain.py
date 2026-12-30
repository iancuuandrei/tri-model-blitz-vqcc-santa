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
from exception import adjust_pre_div2, offset
from folded import correction
from hsearch import spec
from router import observable
from idle import adjusted
from angles import WITNESS, fit

cfg_ctrl = fit()

def observable_clean(y, k):
    """Same router topology as fusion36/router.py, WITHOUT the k=9 extra bit-11 hack
    tuned specifically to fusion36's control word."""
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    kc = np.minimum(k, 7)
    a = (y & 1) ^ ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
    return (w & ~1) | a

# Stratified sample over x >= 4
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

def solve_lp_clean(y_word, label="", extra_cols=None, obs_fn=observable_clean):
    oob = int(np.sum((y_word < (1 << 25)) | (y_word >= (1 << 26))))
    w = obs_fn(y_word, k)
    err = ((w.astype(np.uint64) << 28) - target).view(np.int64).astype(np.float64)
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
        print(f"  [{label:40s}] FAIL oob={oob:2d} min_rel={r_val:.4f} wx={x[wi]:7d}(k={k[wi]})")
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
    print(f"  [{label:40s}] PASS oob={oob:2d} rel={r_val:.4f} m={m_min:11.0f} R={nfeat:2d} rot_T={charge:7.3f} (dT={charge-cfg_ctrl['charge']:+6.2f})")
    return dict(label=label, ok=True, oob=oob, min_rel=r_val, margin=m_min, n_rot=nfeat, rot_T=charge, dT=charge-cfg_ctrl['charge'], worst_x=int(x[wi])), v

out = []
print("=== PART A: Clean router (no k=9 hack) ablation on N=12502 ===")
u_ctrl = 2 * P + h_ctrl[(P >> 7) + 2048]
y_ctrl_idle, _ = adjusted(q, u_ctrl, k)
y_ctrl_noidle, _ = main(q, u_ctrl)
r, _ = solve_lp_clean(y_ctrl_idle, "control + idle (fusion36 obs)", obs_fn=observable); out.append(r)
r, _ = solve_lp_clean(y_ctrl_noidle, "control no-idle (clean obs)"); out.append(r)

for depth in (13, 12, 11, 10, 9):
    h_d = spec(bits=8, depth=depth, clock=4, shift=-3, phase=0, linear_low=False)
    diff_mean = int(round(np.mean(h_ctrl - h_d)))
    y_d, _ = main(q, 2 * P + h_d[(P >> 7) + 2048] + diff_mean)
    r, _ = solve_lp_clean(y_d, f"hsearch depth={depth:2d} (shift{diff_mean:+d})"); out.append(r)

for shift in (7, 8, 9, 10, 11):
    P_mid = ((P >> shift) << shift) + (1 << (shift - 1))
    h_q = np.rint((P_mid.astype(np.float64)**2)/(2**25) + (8.0 * P_mid.astype(np.float64)**3)/(2**54)).astype(np.int64)
    # Add +4 so y stays >= 2^25 (oob=0)
    y_q, _ = main(q, 2 * P + h_q + 4)
    r, _ = solve_lp_clean(y_q, f"h(P>>{shift:2d})+4 ({19-shift:2d}b P)"); out.append(r)

for b in (3, 4, 5, 6):
    step = 1 << (19 - b)
    cell = (P + (1 << 18)) >> (19 - b)
    P0 = -(1 << 18) + cell * step + (step >> 1)
    dP = P - P0
    quad_half = 0.5 * ((step / 2.0) ** 2) / (2.0 ** 25)
    h0 = (P0.astype(np.float64)**2)/(2**25) + (8.0 * P0.astype(np.float64)**3)/(2**54) + quad_half
    hp = (2.0 * P0.astype(np.float64))/(2**25) + (24.0 * P0.astype(np.float64)**2)/(2**54)
    h_pwl = np.rint(h0 + hp * dP).astype(np.int64)
    y_pwl, _ = main(q, 2 * P + h_pwl + 4)
    r, _ = solve_lp_clean(y_pwl, f"Cheb PWL b={b} ({1<<b:2d} P cells)+4"); out.append(r)

print("\n=== PART B: Terminal Quotient Addition y_lin + Delta_y (clean obs, oob=0) ===")
y_lin, _ = main(q, 2 * P)
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_exact_f / step_dy).astype(np.int64)) * step_dy
    y_plus = y_lin + dy_q + 4
    nbits = int(dy_q.max() // step_dy).bit_length()
    r, _ = solve_lp_clean(y_plus, f"y_lin + round(dy, step={step_dy}, {nbits}b)"); out.append(r)

q_hi = (q - 128) >> 2  # 5-bit q cell
d_cell = 2 * (128 + (q_hi << 2) + 1.5) + 1
dd = d - d_cell
dy_q5_const = np.rint(128.0 * h_exact_f / d_cell).astype(np.int64)
dy_q5_lin = np.rint(128.0 * h_exact_f * (1.0 / d_cell - dd / (d_cell**2))).astype(np.int64)
r, _ = solve_lp_clean(y_lin + dy_q5_const + 4, "y_lin + dy(5b q-cell const)"); out.append(r)
r, _ = solve_lp_clean(y_lin + dy_q5_lin + 4, "y_lin + dy(5b q-cell linear dq)"); out.append(r)

print("\n=== PART C: Separate Weighted-Digit Phase Channel on y_lin+256 (NO addition into y_lin!) ===")
# Shift 2P -> 2P + 512 inside BM_HEAD (free constant!) so y_lin_shift >= 2^25 everywhere (oob=0!)
y_lin_s, _ = main(q, 2 * P + 512)
dy_s = dy_exact_f - 128.0 * 512.0 / d  # shifted curvature in [-256, +896]
# Make non-negative by shifting +256:
dy_pos = dy_exact_f  # Wait: just add 256 to y_lin directly (i.e. 2*P + 2*d) -> NO, use 2*P + 512 and keep dy_s + 256 >= 0!
# Better: test y_lin_s = main(q, 2*P + 512), and curvature needed is (128*(h - 512)/d), offset by +256 so >= 0!
dy_need = 128.0 * (h_exact_f - 512.0) / d + 256.0  # in [0, 896] -> 10 bits!
for step_dy in (1, 2, 4, 8):
    dy_q = (np.rint(dy_need / step_dy).astype(np.int64)) * step_dy
    w_dy = dy_q << k
    active_bits = [j for j in range(36) if np.any((w_dy >> j) & 1)]
    extra = ((w_dy[:, None] >> np.array(active_bits)) & 1).astype(np.float64)
    r, _ = solve_lp_clean(y_lin_s, f"y_lin_s + {len(active_bits)} extra rot (step={step_dy})", extra_cols=extra)
    out.append(r)

# Also test: what if we ONLY add 5-bit q-cell * 5-bit P-cell? Wait: what if we test
# FULL-DOMAIN 3,133,452 check for the best passing candidates: h(P>>7)+4, h(P>>8)+4, hsearch depth=12, y_lin+round(dy,step=1)!
print("\n=== PART D: Full-domain (3,133,452) verification of top candidates ===")
def verify_full_domain(mode_name, y_fn):
    t0 = time.monotonic()
    # Fit LP on sample first, then iteratively add worst violations from full 3.13M domain!
    # Start with sample x
    ws = []
    # Collect worst points from full domain against initial solution
    # Initial fit on sample x:
    y_samp = y_fn(q, P, k)
    res0, v = solve_lp_clean(y_samp, f"[init] {mode_name}")
    if v is None:
        return dict(mode=mode_name, ok=False, sample_res=res0)
    v_bias = v[0]
    v_d = v[1:]
    # Scan full domain 4..3133452 in chunks of 131072
    N = 3133452
    CHUNK = 131072
    for round_i in range(3):
        min_slack = 1e30
        max_rat = 0.0
        worst_xs = []
        worst_slacks = []
        oob_tot = 0
        for lo in range(4, N + 1, CHUNK):
            hi = min(N + 1, lo + CHUNK)
            xc = np.arange(lo, hi, dtype=np.int64)
            kc, qc, Pc, _, _ = adjust_pre_div2(xc)
            yc = y_fn(qc, Pc, kc)
            oob_tot += int(np.sum((yc < (1 << 25)) | (yc >= (1 << 26))))
            wc = observable_clean(yc, kc)
            tc, tolc = reference(xc)
            ec = ((wc.astype(np.uint64) << 28) - tc).view(np.int64).astype(np.float64)
            # Compute A @ v_d without allocating big float matrix: sum bit-by-bit!
            pred = ec + v_bias
            for j in range(33):
                pred += (((wc >> j) & 1).astype(np.float64)) * v_d[j]
            sl = tolc.astype(np.float64) - np.abs(pred)
            rt = np.abs(pred) / tolc.astype(np.float64)
            if float(rt.max()) > max_rat:
                max_rat = float(rt.max())
            # Keep 20 worst points per chunk
            k_pick = min(20, len(sl))
            wi = np.argpartition(sl, k_pick)[:k_pick]
            worst_xs.append(xc[wi])
            worst_slacks.append(sl[wi])
            if float(sl.min()) < min_slack:
                min_slack = float(sl.min())
        wxs = np.concatenate(worst_xs)
        wsl = np.concatenate(worst_slacks)
        # Re-solve LP adding the 300 worst full-domain points to sample x!
        order = np.argsort(wsl)[:300]
        print(f"    full-domain round {round_i}: oob={oob_tot}, min_slack={min_slack:12.0f}, max_rat={max_rat:.5f} ({time.monotonic()-t0:.1f}s)")
        if round_i == 2:
            break
        # Augment sample and refit
        aug_x = np.unique(np.concatenate([x, wxs[order]]))
        ka, qa, Pa, _, _ = adjust_pre_div2(aug_x)
        ya = y_fn(qa, Pa, ka)
        wa = observable_clean(ya, ka)
        ta, tola = reference(aug_x)
        ea = ((wa.astype(np.uint64) << 28) - ta).view(np.int64).astype(np.float64)
        Aa = ((wa[:, None] >> np.arange(33)) & 1).astype(np.float64)
        t_a = tola.astype(np.float64)
        # Refit maximizing margin on top 1500 tightest augmented points
        pred_a = ea + v_bias + Aa @ v_d
        sl_a = t_a - np.abs(pred_a)
        idx = np.argsort(sl_a)[:1800]
        n = len(idx)
        X = np.column_stack([np.ones(n), Aa[idx]])
        c_obj = np.zeros(35); c_obj[-1] = 1.0
        A_ub = np.vstack([np.column_stack([X, -np.ones(n)]), np.column_stack([-X, -np.ones(n)])])
        b_ub = np.concatenate([t_a[idx] - ea[idx], t_a[idx] + ea[idx]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*35, method="highs")
        if res.success:
            v_bias = res.x[0]; v_d = res.x[1:34]
    charge = 33 / 4.0 * (0.56 * math.log2(2**64 * 33 / (math.pi * min_slack)) + 5.3) if min_slack > 0 else float("inf")
    print(f"  => FULL DOMAIN [{mode_name}]: oob={oob_tot}, margin={min_slack:.0f}, max_rat={max_rat:.5f}, rot_T={charge:.3f} (dT={charge-cfg_ctrl['charge']:+.3f})")
    return dict(mode=mode_name, oob=oob_tot, margin=min_slack, max_rat=max_rat, rot_T=charge, dT=charge-cfg_ctrl['charge'])

full_results = []
# Check h(P>>8)+4 (11 bits of P!) and hsearch depth=12 (if it passed!)
def y_p8(qc, Pc, kc):
    Pm = ((Pc >> 8) << 8) + 128
    hq = np.rint((Pm.astype(np.float64)**2)/(2**25) + (8.0 * Pm.astype(np.float64)**3)/(2**54)).astype(np.int64)
    return main(qc, 2 * Pc + hq + 4)[0]

def y_p7(qc, Pc, kc):
    Pm = ((Pc >> 7) << 7) + 64
    hq = np.rint((Pm.astype(np.float64)**2)/(2**25) + (8.0 * Pm.astype(np.float64)**3)/(2**54)).astype(np.int64)
    return main(qc, 2 * Pc + hq + 4)[0]

def y_lin_dy1(qc, Pc, kc):
    dc = 2 * qc + 1
    hf = (Pc.astype(np.float64)**2)/(2**25) + (8.0 * Pc.astype(np.float64)**3)/(2**54)
    dy = np.rint(128.0 * hf / dc).astype(np.int64)
    return main(qc, 2 * Pc)[0] + dy + 4

full_results.append(verify_full_domain("h(P>>7)+4 (12b P, exact round)", y_p7))
full_results.append(verify_full_domain("h(P>>8)+4 (11b P, exact round)", y_p8))
full_results.append(verify_full_domain("y_lin + round(dy_exact, step=1)+4", y_lin_dy1))

Path("architecture/grid_terminal/clean_results.json").write_text(
    json.dumps({"sample": out, "full_domain": full_results}, indent=2) + "\n"
)
print("Saved architecture/grid_terminal/clean_results.json")
