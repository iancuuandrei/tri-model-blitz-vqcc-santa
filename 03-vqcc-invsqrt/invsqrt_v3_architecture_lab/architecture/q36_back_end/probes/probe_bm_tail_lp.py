# SPDX-License-Identifier: Apache-2.0
"""Test BM_TAIL simplifications:
  - mux_stop = 2 (drop virtual bit b in j=3: -1.0 fwd - 1.5 rev = -2.50 T at C=3!)
  - j=6 low=1 (skip reg[0] in j=6: -1.0 fwd - 1.0 rev = -2.00 T!)
  - j=5 low=1 (skip reg[0] in j=5: -1.0 fwd - 1.0 rev = -2.00 T!)
  - j=4 low=1 (skip reg[0] in j=4: -1.0 fwd - 1.5 rev = -2.50 T!)
  - j=3 low=1 (skip reg[0] in j=3 as well!)
  - Also test cin simplifications at j=1,2,3,4,5,6!
For each candidate, test:
  1. Existing angles + existing idle.py (how many fails on 3.13M?)
  2. Refitted 33-angle minimax LP (scipy.optimize.linprog HiGHS cutting-plane on ALL 3.13M!)
  3. Exact phase_charge delta vs Toffoli savings (NET score impact at Q=36)!
"""
import os, sys, time, math
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from scipy.optimize import linprog
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import reference, M
from idle import folded_bit
from router import observable
from angles import fit as angles_fit, WITNESS

def sim_main_general(q, u, mux_stop=3, low_from=7, cin_overrides=None):
    """Exact bit-accurate simulation of BM + BM_TAIL with configurable mux_stop and low_from.
    low_from=7 matches baseline (only j=7 has low=1).
    low_from=6 means j=6,7 have low=1 (skip reg[0]).
    low_from=5 means j=5,6,7 have low=1.
    """
    cin_overrides = cin_overrides or {}
    d = 2 * q + 1
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    # Note: after t=0, reg[0..9] holds v mod 2^10 (signed two's complement, bit 9 = (v < 0)).
    # Verify low_from=7 matches numeric.main bit-for-bit!
    reg = v & 0x3FF  # 10 bits: reg[0..9]
    for j in range(1, 8):
        # s = reg[10 - j] = (v < 0)
        s = (reg >> (10 - j)) & 1
        if j == 2:
            ref = s
        low = int(j >= low_from)
        # sub = src[j + low:] = d >> (j + low)
        # win = reg[low : 10 - j], width = 10 - j - low
        width = 10 - j - low
        mask_w = (1 << width) - 1
        win = (reg >> low) & mask_w
        # Frame win: xor with (1 ^ s)
        f = 1 - s
        f_mask = np.where(f == 1, mask_w, 0)
        win_f = win ^ f_mask
        sub = d >> (j + low)
        if j in cin_overrides:
            cin = cin_overrides[j](d, s, ref if j >= 2 else s)
        elif j == 1:
            cin = s
        elif j == 2:
            cin = 1 - s
        elif j == 3 and mux_stop >= 3:
            # MAJ(a, b, a ^ z) where z = s ^ ref, a = d[j-2], b = d[j-1]
            a = (d >> (j - 2)) & 1
            b = (d >> (j - 1)) & 1
            # Wait: check numeric.py! a=(d>>(i-1))&1, b=(d>>(i-2))&1, c = np.where(s==ref, b, a)!
            # In bm.py: a, b = src[j-2], src[j-1]; MAJ(a, b, a^s^ref) = a when s==ref else b!
            # Since src[1]=(d>>1)&1, src[2]=(d>>2)&1 -> a=(d>>1)&1, b=(d>>2)&1 -> when s==ref, cin = a = (d>>1)&1!
            cin = np.where(s == ref, (d >> (j - 2)) & 1, (d >> (j - 1)) & 1)
        else:
            # src[j + low - 1]
            cin = (d >> (j + low - 1)) & 1
        win_new_f = (win_f + sub + cin) & mask_w
        win_new = win_new_f ^ f_mask
        # Put win_new back into reg[low : 10 - j]
        reg = (reg & ~(mask_w << low)) | (win_new << low)
        # New quotient bit is ~(reg[9 - j])!
        qbit = 1 - ((reg >> (9 - j)) & 1)
        y = y * 2 + qbit
    return y, reg & 3

# Sanity check against numeric.main!
def sanity_check():
    from numeric import main as num_main
    xs = np.arange(1, 5000, dtype=np.int64)
    k, q, P, _, _ = adjust_pre_div2(xs)
    h = correction()
    u = 2 * P + h[(P >> 7) + 2048]
    u_adj = u ^ folded_bit(q, u, k)
    for ms in (2, 3):
        y1, r1 = num_main(q, u_adj, mux_stop=ms)
        y2, r2 = sim_main_general(q, u_adj, mux_stop=ms, low_from=7)
        assert np.array_equal(y1, y2), f"y mismatch at mux_stop={ms}"
        assert np.array_equal(r1 & 3, r2), f"r mismatch at mux_stop={ms}"
    print("Sanity check vs numeric.main PASSED (mux_stop=2, 3)!", flush=True)

def solve_minimax_lp(xs_sub, k_sub, y_sub):
    """Solve exact 33-angle + bias minimax LP via HiGHS on a working set."""
    obs = observable(y_sub, k_sub)
    target, tol = reference(xs_sub)
    # Signed error: err = (obs << 28) + (offset << 61) - target + bias + sum_j d_j * ((obs>>j)&1)
    # Minimize t subject to |e_i + bias + A_i @ d| <= tol_i - m  <=> maximize m (min slack)!
    # Wait: maximize m s.t. e_i + bias + A_i @ d + m <= tol_i  AND  -(e_i + bias + A_i @ d) + m <= tol_i
    e0 = ((obs.astype(np.uint64) << 28) + (offset(xs_sub).astype(np.uint64) << 61) - target).view(np.int64).astype(np.float64)
    A = ((obs[:, None] >> np.arange(33, dtype=np.int64)) & 1).astype(np.float64)
    # Variables: [d_0..d_32, bias, m] (35 vars). Objective: minimize -m.
    n = len(xs_sub)
    ones = np.ones((n, 1), dtype=np.float64)
    # Scale by 1e-9 for numerical stability!
    S = 1e-9
    A_ub = np.vstack([
        np.hstack([A, ones, ones]),
        np.hstack([-A, -ones, ones]),
    ])
    b_ub = np.concatenate([(tol.astype(np.float64) - e0) * S, (tol.astype(np.float64) + e0) * S])
    c_obj = np.zeros(35, dtype=np.float64)
    c_obj[-1] = -1.0
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
    if not res.success:
        return None
    d = np.round(res.x[:33] / S).astype(np.int64)
    bias = int(round(res.x[33] / S))
    return d, bias, float(res.x[34] / S)

def full_domain_lp_test(label, mux_stop=3, low_from=7, cin_overrides=None, toff_save=0.0):
    t0 = time.time()
    N = 3133452
    h = correction()
    rng = np.random.default_rng(2026)
    # Initial working set: all x=1..2048 + WITNESS + 40k random
    ws_x = np.unique(np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64),
        rng.integers(1, N + 1, 40000, dtype=np.int64),
    ]))

    def compute_y(xs):
        k_r, q_i, P_i, _, _ = adjust_pre_div2(xs)
        u_i = 2 * P_i + h[(P_i >> 7) + 2048]
        u_a = u_i ^ folded_bit(q_i, u_i, k_r)
        y_i, _ = sim_main_general(q_i, u_a, mux_stop=mux_stop, low_from=low_from, cin_overrides=cin_overrides)
        return k_r, y_i

    # Cutting plane loop over FULL 3,133,452 domain!
    for rnd in range(6):
        k_w, y_w = compute_y(ws_x)
        sol = solve_minimax_lp(ws_x, k_w, y_w)
        if sol is None:
            print(f"  {label:28s}: LP infeasible on working set!", flush=True)
            return
        d_vec, bias, lp_m = sol
        # Full 3.13M check!
        min_slack = 1 << 62
        worst_x = -1
        violators = []
        n_fail = 0
        for lo in range(1, N + 1, 262144):
            hi = min(lo + 262144, N + 1)
            xs = np.arange(lo, hi, dtype=np.int64)
            k_r, y_i = compute_y(xs)
            obs = observable(y_i, k_r)
            phase = (obs.astype(np.uint64) << 28) + (offset(xs).astype(np.uint64) << 61)
            phase += np.uint64(bias % (1 << 64))
            for j in range(33):
                phase += (((obs >> j) & 1) * int(d_vec[j])).astype(np.uint64)
            target, tol = reference(xs)
            err = np.abs((phase - target).view(np.int64))
            slack = tol - err
            mn = int(slack.min())
            if mn < min_slack:
                min_slack = mn
                worst_x = int(xs[int(slack.argmin())])
            # Collect worst 200 below lp_m - 1000
            bad = np.flatnonzero(slack <= 0)
            n_fail += len(bad)
            low_ix = np.flatnonzero(slack < max(lp_m - 5e5, min_slack + 5e6))
            if len(low_ix) > 0:
                if len(low_ix) > 200:
                    order = np.argsort(slack[low_ix])[:200]
                    low_ix = low_ix[order]
                violators.append(xs[low_ix])
        if min_slack >= lp_m - 10000 and min_slack > 0:
            break
        if min_slack <= 0 and lp_m <= 0:
            break
        if violators:
            add_x = np.unique(np.concatenate(violators))
            old_len = len(ws_x)
            ws_x = np.unique(np.concatenate([ws_x, add_x]))
            if len(ws_x) == old_len:
                break
        else:
            break

    base_phase = 238.634442596504
    if min_slack > 0:
        eps = math.pi * min_slack / (2**64) / 33
        ph = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
        dph = ph - base_phase
        net = -toff_save + dph
        print(f"  {label:28s}: PASS! margin={min_slack:10d} (x={worst_x:7d}), phase={ph:.4f} (dph={dph:+.4f}), T_save=-{toff_save:.2f} -> NET={net:+.4f} T ({net*36:+.2f} pts) [{time.time()-t0:.1f}s]", flush=True)
    else:
        print(f"  {label:28s}: FAIL  min_slack={min_slack:13d} (x={worst_x:7d}), n_fail={n_fail}, lp_m={lp_m:.0f} [{time.time()-t0:.1f}s]", flush=True)

if __name__ == "__main__":
    sanity_check()
    print("\n=== Full-Domain 3.13M Cutting-Plane Minimax LP Audit of BM_TAIL Truncations ===", flush=True)
    full_domain_lp_test("baseline (mux=3, low=7)", mux_stop=3, low_from=7, toff_save=0.0)
    full_domain_lp_test("mux_stop=2 (-2.50 T)",    mux_stop=2, low_from=7, toff_save=2.5)
    full_domain_lp_test("j=6 low=1 (-2.00 T)",     mux_stop=3, low_from=6, toff_save=2.0)
    full_domain_lp_test("mux=2 + j=6 low=1 (-4.5)",mux_stop=2, low_from=6, toff_save=4.5)
    full_domain_lp_test("j=5,6 low=1 (-4.00 T)",   mux_stop=3, low_from=5, toff_save=4.0)
    full_domain_lp_test("j=4,5,6 low=1 (-6.50 T)", mux_stop=3, low_from=4, toff_save=6.5)
    # Also test constant cin at j=6 (cin=0 or 1 instead of v[4]: wait, src[6]=v[5] is wire so same F=0;
    # what about j=7? j=7 has sub=[ONE], cin=v[6] -> if cin=0, j=7 becomes 0 T!! (-2.00 T!!))
    full_domain_lp_test("j=7 cin=0 (-2.00 T!!)",   mux_stop=3, low_from=7, cin_overrides={7: lambda d,s,r: np.zeros_like(d)}, toff_save=2.0)
    full_domain_lp_test("j=7 cin=1 (-2.00 T!!)",   mux_stop=3, low_from=7, cin_overrides={7: lambda d,s,r: np.ones_like(d)}, toff_save=2.0)
