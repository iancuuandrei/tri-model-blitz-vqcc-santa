# SPDX-License-Identifier: Apache-2.0
"""Synthesize ZERO-CLAMP (naturally <= 57 on legal |t| <= 1/129!), L_inf-optimal integer cubics:
  1. 4-quarter cubic (q + w)^3 on q = 2*m1 + m2 in {0,1,2,3}, w = 0.m3 m4 m5 m6 m7!
     - 4q_lin (ZERO nonlinearity inside quarters! Only q = 2*m1+m2!)
     - 4q_1and (ONLY 1 AND inside quarters: m3 & m4!)
     - 4q_2and (ONLY 2 ANDs inside quarters: m3 & m4, m3 & m5!)
     - 4q_2and_c4 (same + even quartic m1&m2&m3)
  2. 2-piece cubic (m1 split) with ZERO clamp (naturally <= 57!):
     - 2p_4and_nocap, 2p_3and_nocap, 2p_2and_nocap
  3. 0-AND Walsh-Hadamard cubic (walsh_s10_nocap, naturally <= 57!)
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

from screen_v2 import z_bits
from verify_a1_pass import binom_cubic_a1_m6_7bit

def solve_milp_bounded(X, y, y_max_cap=None, time_limit=8.0):
    """Find integer w minimizing max |X@w - y| with optional hard upper cap X@w <= y_max_cap."""
    keys = [tuple(row.tolist()) for row in X.astype(np.int64)]
    buckets = {}
    for k, val in zip(keys, y):
        if k not in buckets:
            buckets[k] = [val, val]
        else:
            if val < buckets[k][0]: buckets[k][0] = val
            if val > buckets[k][1]: buckets[k][1] = val
    Xu = np.array(list(buckets.keys()), dtype=np.float64)
    ylo = np.array([v[0] for v in buckets.values()], dtype=np.float64)
    yhi = np.array([v[1] for v in buckets.values()], dtype=np.float64)
    m, nf = Xu.shape
    c = np.zeros(nf + 1); c[-1] = 1.0
    rows_A = [np.column_stack([Xu, -np.ones(m)]), np.column_stack([-Xu, -np.ones(m)])]
    rows_ub = [ylo, -yhi]
    if y_max_cap is not None:
        rows_A.append(np.column_stack([Xu, np.zeros(m)]))
        rows_ub.append(np.full(m, float(y_max_cap)))
    A = np.vstack(rows_A)
    ub = np.concatenate(rows_ub)
    lb = np.full(len(ub), -np.inf)
    integrality = np.ones(nf + 1); integrality[-1] = 0
    bounds = Bounds(np.r_[np.full(nf, -64.0), 0.0], np.r_[np.full(nf, 64.0), np.inf])
    res = milp(c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb, ub),
               options=dict(time_limit=time_limit))
    if res.x is None:
        raise RuntimeError(res.message)
    w_int = np.rint(res.x[:-1]).astype(np.int64)
    return w_int, float(res.x[-1])

def main():
    t0 = time.perf_counter()
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    # Legal P range is [-520193, 520223] -> T = P>>6 in [-8129, 8128]!
    leg = (t_grid >= -8129) & (t_grid <= 8128)
    leg_pos = (t_grid >= 0) & (t_grid <= 8128)
    u = np.abs(tf)
    c3_mag = (1 << 27) * (u ** 3)
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))

    Zg = z_bits(t_grid, 14)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]

    b7 = np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)
    eb7 = b7[leg] - c34_ex[leg]
    print(f"REF binom7_cap60   | max={b7[leg].max():2d} | err=[{eb7.min():+5.2f},{eb7.max():+5.2f}] span={np.ptp(eb7):4.2f} std={eb7.std():.3f}")

    out_meta = {}
    out_npz = {}

    print("\n=== FAMILY 1: 4-QUARTER CUBIC (q + w)^3 on q=(m1,m2), w=0.m3..m7 (ZERO CLAMP, max<=57!) ===")
    # On each quarter q in {0, 1, 2, 3}, fit unsigned magnitude mag_q(w) <= 57!
    # Also test c4 = (m1 & m2) (even +1 on q=3? Wait: on q=3, 0.5*x^4 is in [0.16, 0.48], so +0.5 -> +0 or +1!)
    q_idx = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5; p36 = m3 & m6; p45 = m4 & m5
    for name, ands, lins, cap in [
        ("4q_lin_c58",   [],          [m3, m4, m5, m6, m7], 58),
        ("4q_1and_c58",  [p34],       [m3, m4, m5, m6, m7], 58),
        ("4q_2and_c58",  [p34, p35],  [m3, m4, m5, m6, m7], 58),
        ("4q_2and_c57",  [p34, p35],  [m3, m4, m5, m6, m7], 57),
        ("4q_3and_c57",  [p34, p35, p45], [m3, m4, m5, m6, m7], 57),
        ("4q_2and_m6_c57",[p34, p35], [m3, m4, m5, m6], 57),
    ]:
        X = np.column_stack([np.ones(len(t_grid), dtype=np.int64)] + lins + ands)
        ws = []
        mag = np.zeros(len(t_grid), dtype=np.int64)
        for qv in range(4):
            mk = leg_pos & (q_idx == qv)
            # q=0 has c3 in [0, 1] -> just constant 0! (0 gates!)
            if qv == 0:
                wq = np.zeros(X.shape[1], dtype=np.int64)
            else:
                wq, _ = solve_milp_bounded(X[mk], c3_mag[mk], y_max_cap=(cap if qv == 3 else None))
            ws.append(wq.tolist())
            mag = np.where(q_idx == qv, X @ wq, mag)
        # Note: on q=3, 2^27*t^4 in [0.16, 0.48]! Check with +0 and with +(m1&m2&m3) (1 AND)!
        val = sgn * mag
        err = val[leg] - c34_ex[leg]
        print(f"  {name:16s} | max={val[leg].max():2d} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f}")
        for qv in range(1, 4):
            print(f"      q={qv}: {ws[qv]}")
        out_npz[name] = val
        out_meta[name] = dict(ws=ws, max_leg=int(val[leg].max()), span=float(np.ptp(err)), std=float(err.std()))

        # Also add +1 quartic when q==3 & m3==1 (i.e. |t| >= 7/8 * 1/128, only 1 extra AND: q3 & m3!)
        if name in ("4q_2and_c58", "4q_2and_c57", "4q_1and_c58"):
            # Keep max <= cap by capping mag at cap-1 on q==3 if adding +1!
            val_q = sgn * mag + ((q_idx == 3) & (m3 == 1)).astype(np.int64)
            # Wait: check val_q[leg].max()!
            if val_q[leg].max() <= 58:
                err_q = val_q[leg] - c34_ex[leg]
                nm_q = name + "_q4"
                print(f"  {nm_q:16s} | max={val_q[leg].max():2d} | err=[{err_q.min():+5.2f},{err_q.max():+5.2f}] span={np.ptp(err_q):4.2f} std={err_q.std():.3f}")
                out_npz[nm_q] = val_q
                out_meta[nm_q] = dict(ws=ws, q4=True, max_leg=int(val_q[leg].max()), span=float(np.ptp(err_q)), std=float(err_q.std()))

    print("\n=== FAMILY 2: 2-PIECE CUBIC (m1 split, ZERO CLAMP, max<=57!) ===")
    a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4; ee = m2 & m6
    for name, ands, lins, cap in [
        ("2p_4and_c57", [a, b, cc, dd],     [m2, m3, m4, m5, m6, m7], 57),
        ("2p_4and_c58", [a, b, cc, dd],     [m2, m3, m4, m5, m6, m7], 58),
        ("2p_3and_c57", [a, b, cc],         [m2, m3, m4, m5, m6, m7], 57),
        ("2p_2and_c57", [a, b],             [m2, m3, m4, m5, m6, m7], 57),
        ("2p_5and_c57", [a, b, cc, dd, ee], [m2, m3, m4, m5, m6, m7], 57),
    ]:
        X = np.column_stack([np.ones(len(t_grid), dtype=np.int64)] + lins + ands)
        mk0 = leg_pos & (m1 == 0)
        mk1 = leg_pos & (m1 == 1)
        w0, e0 = solve_milp_bounded(X[mk0], c3_mag[mk0], y_max_cap=None)
        w1, e1 = solve_milp_bounded(X[mk1], c3_mag[mk1], y_max_cap=cap)
        mag = np.where(m1 == 1, X @ w1, X @ w0)
        val = sgn * mag
        err = val[leg] - c34_ex[leg]
        print(f"  {name:16s} | max={val[leg].max():2d} | e0={e0:.2f} e1={e1:.2f} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f}")
        print(f"      w0={w0.tolist()}  w1={w1.tolist()}")
        out_npz[name] = val
        out_meta[name] = dict(w0=w0.tolist(), w1=w1.tolist(), max_leg=int(val[leg].max()), span=float(np.ptp(err)), std=float(err.std()))

    print("\n=== FAMILY 3: 0-AND WALSH-HADAMARD CUBIC (ZERO ANDs, ZERO CLAMP, max<=57!) ===")
    # Use the exact 18-term s<=10 basis (Z1..Z7 + 11 triples with i+j+k<=10)!
    b_cols = [np.ones(len(t_grid), dtype=np.int64)]
    b_names = ["1"]
    for i in range(1, 8):
        b_cols.append(Zg[i]); b_names.append(f"Z{i}")
    for i in range(1, 8):
        for j in range(i + 1, 8):
            for kk in range(j + 1, 8):
                if i + j + kk <= 10:
                    b_cols.append(Zg[i] ^ Zg[j] ^ Zg[kk]); b_names.append(f"Z{i}{j}{kk}")
    B_mat = np.column_stack(b_cols)
    for cap in (58, 57):
        w, e = solve_milp_bounded(B_mat[leg], c34_ex[leg], y_max_cap=cap, time_limit=10.0)
        val = B_mat @ w
        err = val[leg] - c34_ex[leg]
        nz = [(b_names[ii], int(w[ii])) for ii in range(len(w)) if w[ii] != 0]
        nm = f"walsh_s10_c{cap}"
        print(f"  {nm:16s} | max={val[leg].max():2d} | e={e:.2f} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f}")
        print(f"      weights={nz}")
        out_npz[nm] = val
        out_meta[nm] = dict(weights=nz, max_leg=int(val[leg].max()), span=float(np.ptp(err)), std=float(err.std()))

    np.savez(HERE / "clean_cubics.npz", **out_npz)
    (HERE / "clean_cubics_meta.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    print(f"\nSaved clean_cubics.npz in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
