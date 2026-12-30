import sys, math, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
from folded import correction
from idle import adjusted
from router import observable
from exception import offset
from numeric import reference
from vendor.norm_root import SMALL_N

N_FULL = 3133452
h_cor = correction()
mask = 8589934562
inv = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.float64)
inv_i = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.int64)
constant = ((1 << 33) - mask) << 28
_, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))

def run_div1_nomux(q_a, dr_a, k_a, mux_stop=15):
    if mux_stop == 15:
        s, _ = imodel.div1(q_a, dr_a)
        D = imodel.div2_dividend(s, np.zeros_like(k_a))
        return D ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_a - 7)]
    F1 = 5
    U = imodel._wrap(dr_a.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q_a >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = dig(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= mux_stop:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << 17
    for j in range(2, 18): v = v + (s[j] << (18 - j))
    v = v + s[18]
    return imodel._wrap(v ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_a - 7)], 18)

def run_div2_nomux(q_a, D_a, mux_stop2=18):
    if mux_stop2 == 18:
        return imodel.quotient(imodel.div2(q_a, D_a, rows=18)[0])[1]
    V = D_a.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    def d2_digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (q_a >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (d2_digit(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[j]
        elif j == 11: cin = d2_digit(-1, j)
        elif j <= mux_stop2: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
        else: cin = d2_digit(p - 1, j)
        ext = (z[11] ^ (q_a & 1)) if j == 12 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return imodel.quotient(z)[1]

def chunk_features(x, m1, m2):
    k, _, q, dr = imodel.norm_root(x)
    q_in = q.copy(); dr_in = dr.copy(); k_route = k.copy()
    for j in range(1, 4):
        m = x == j
        if np.any(m):
            k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
    D = run_div1_nomux(q_in, dr_in, k_route, mux_stop=m1)
    P = run_div2_nomux(q_in, D, mux_stop2=m2)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, _ = adjusted(q_in, u, k_route)
    w = observable(y, k_route)
    target, tol = reference(x)
    err = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - target).view(np.int64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.int64) - inv_i
    return A, err + constant, tol, P

def solve_lp(A_act, e_act, tol_act):
    n = len(A_act)
    c_obj = np.zeros(34); c_obj[-1] = -1.0
    bounds = [(-5e9, 5e9)] * 33 + [(-1e13, 1e13)]
    A_ub = np.vstack([np.column_stack([A_act.astype(np.float64), np.ones(n)]),
                      np.column_stack([-A_act.astype(np.float64), np.ones(n)])])
    b_ub = np.r_[(tol_act - e_act).astype(np.float64), (tol_act + e_act).astype(np.float64)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success, res.message
    return np.round(res.x[:33]).astype(np.int64), float(res.x[-1])

def full_solve(m1, m2):
    t0 = time.monotonic()
    # Seed active set with 4096 small + 20000 random (well-conditioned across all 33 bits!)
    rng = np.random.default_rng(99)
    x_seed = np.unique(np.r_[np.arange(1, 4097, dtype=np.int64), rng.integers(1, N_FULL + 1, 20000, dtype=np.int64)])
    A_s, e_s, tol_s, _ = chunk_features(x_seed, m1, m2)
    # Use a well-spread 4000 subset across all scales for initial LP
    step_ix = np.linspace(0, len(x_seed) - 1, 4000, dtype=np.int64)
    d, m_lp = solve_lp(A_s[step_ix], e_s[step_ix], tol_s[step_ix])
    sl = tol_s - np.abs(e_s + A_s @ d)
    keep = np.unique(np.r_[step_ix[:500], np.argsort(sl)[:2000]])
    act_x = x_seed[keep].copy()
    act_A = A_s[keep].copy(); act_e = e_s[keep].copy(); act_tol = tol_s[keep].copy()
    d, m_lp = solve_lp(act_A, act_e, act_tol)

    # Full-domain cutting plane (usually converges in 2 passes!)
    for rnd in range(4):
        worst_m = 10**18; worst_x = -1; bad_exc = 0
        new_x = []; new_A = []; new_e = []; new_tol = []
        for lo in range(1, N_FULL + 1, 262144):
            xc = np.arange(lo, min(lo + 262144, N_FULL + 1), dtype=np.int64)
            Ac, ec, tolc, Pc = chunk_features(xc, m1, m2)
            bad_exc += int(np.sum(np.isin(Pc, [253056, 253057, 253184, 253312])))
            slc = tolc - np.abs(ec + Ac @ d)
            mi = int(np.argmin(slc))
            if slc[mi] < worst_m:
                worst_m = int(slc[mi]); worst_x = int(xc[mi])
            # Collect points worse than m_lp - 1e6 or top 150 worst in chunk
            viol = np.flatnonzero(slc < min(m_lp - 5e5, 8e7))
            if len(viol) > 200:
                viol = viol[np.argsort(slc[viol])[:200]]
            if len(viol):
                new_x.append(xc[viol]); new_A.append(Ac[viol]); new_e.append(ec[viol]); new_tol.append(tolc[viol])
        print(f"  [m1={m1},m2={m2}] rnd={rnd} full_margin={worst_m:14d} (lp={m_lp:12.1f}) worst_x={worst_x} bad_exc={bad_exc} ({time.monotonic()-t0:.1f}s)", flush=True)
        if worst_m >= m_lp - 5e5 or not new_x or m_lp <= 0:
            break
        # Merge unique
        nx = np.concatenate(new_x); nA = np.concatenate(new_A); ne = np.concatenate(new_e); nt = np.concatenate(new_tol)
        # Dedup by x
        seen = set(act_x.tolist())
        mask_new = np.array([int(xx) not in seen for xx in nx], dtype=bool)
        if not np.any(mask_new):
            break
        act_x = np.r_[act_x, nx[mask_new]]
        act_A = np.vstack([act_A, nA[mask_new]])
        act_e = np.r_[act_e, ne[mask_new]]
        act_tol = np.r_[act_tol, nt[mask_new]]
        d, m_lp = solve_lp(act_A, act_e, act_tol)
    charge = 33/4 * (0.56 * math.log2(2**64 * 33 / (math.pi * worst_m)) + 5.3) if worst_m > 0 else float("inf")
    return dict(m1=m1, m2=m2, margin=worst_m, lp=m_lp, worst_x=worst_x, bad_exc=bad_exc, charge=charge, delta=d.tolist())

results = []
for m1, m2 in [(15, 17), (14, 17), (14, 18), (13, 17)]:
    r = full_solve(m1, m2)
    results.append(r)
    print("RESULT:", {k: v for k, v in r.items() if k != "delta"}, flush=True)

(ROOT / "full_313m_lp.json").write_text(json.dumps(results, indent=2) + "\n")
