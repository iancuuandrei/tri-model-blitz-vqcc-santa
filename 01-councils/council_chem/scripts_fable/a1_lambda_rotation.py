"""Astra's (w, o) copy rotation, tested on real tables: how much lambda_eff does it actually buy?

For fixed projectors, rotating the copies of one group by O in O(C),
        w' = w O,   z' = z O        (z = H2_I, o = z - s, s = column sums of w),
leaves  sum_c X_c (x) X_c,  sum_c o_c X_c  and  ||o||^2  unchanged, hence error_1, error_2, the spectrum h of H'
and the gap g are EXACTLY invariant.  Only the two-body one-norm changes:
        Lambda_2 = 1/4 sum_c (l_c + |z_c|)^2,     l_c = sum_b |w_bc|.
Lower bound:  (l + |z|)^2 >= (z - s)^2 = o^2, so  Lambda_2 >= 1/4 ||o||^2  (the bracket of Astra's identity >= 0).

This script minimises Lambda_2 over the rotations by cyclic Jacobi sweeps (each 2-column rotation angle is found
by a dense 1-D scan + golden refinement; every accepted step lowers the objective, so the result is a certified
UPPER bound on what rotations can reach from this table) and converts the gain into lambda_eff and score.
No integrals needed; RAM < 50 MB.
"""
import math
import sys
import time

import _paths
import fx_common as fx
import numpy as np

GRID = np.linspace(0.0, np.pi, 97)[:-1]


def col_cost(w, z):
    return (np.abs(w).sum(axis=0) + np.abs(z)) ** 2


def pair_cost(w1, w2, z1, z2, phi):
    c, s = np.cos(phi), np.sin(phi)
    a1, a2 = c * w1 + s * w2, -s * w1 + c * w2
    b1, b2 = c * z1 + s * z2, -s * z1 + c * z2
    return (np.abs(a1).sum() + abs(b1)) ** 2 + (np.abs(a2).sum() + abs(b2)) ** 2


def best_angle(w1, w2, z1, z2):
    c, s = np.cos(GRID)[:, None], np.sin(GRID)[:, None]
    a1 = c * w1[None, :] + s * w2[None, :]
    a2 = -s * w1[None, :] + c * w2[None, :]
    b1 = c[:, 0] * z1 + s[:, 0] * z2
    b2 = -s[:, 0] * z1 + c[:, 0] * z2
    f = (np.abs(a1).sum(axis=1) + np.abs(b1)) ** 2 + (np.abs(a2).sum(axis=1) + np.abs(b2)) ** 2
    i = int(np.argmin(f))
    lo, hi = GRID[i] - (GRID[1] - GRID[0]), GRID[i] + (GRID[1] - GRID[0])
    gr = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = pair_cost(w1, w2, z1, z2, x1), pair_cost(w1, w2, z1, z2, x2)
    for _ in range(18):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = pair_cost(w1, w2, z1, z2, x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = pair_cost(w1, w2, z1, z2, x2)
    phi = x1 if f1 < f2 else x2
    return phi, min(f1, f2)


def rotate_group(w, z, sweeps=12, tol=1e-9):
    w, z = w.copy(), z.copy()
    C = w.shape[1]
    cur = float(col_cost(w, z).sum())
    for sw in range(sweeps):
        start = cur
        for i in range(C - 1):
            for j in range(i + 1, C):
                f0 = pair_cost(w[:, i], w[:, j], z[i], z[j], 0.0)
                phi, f1 = best_angle(w[:, i], w[:, j], z[i], z[j])
                if f1 < f0 - 1e-13:
                    c, s = math.cos(phi), math.sin(phi)
                    wi, wj = c * w[:, i] + s * w[:, j], -s * w[:, i] + c * w[:, j]
                    zi, zj = c * z[i] + s * z[j], -s * z[i] + c * z[j]
                    w[:, i], w[:, j], z[i], z[j] = wi, wj, zi, zj
                    cur += f1 - f0
        if start - cur < tol * max(start, 1e-30):
            break
    return w, z, sw + 1


def analyse(name, path, g=None, lam_total=None, t_total=None, q=None):
    zf = np.load(path, allow_pickle=False)
    w = np.array(zf["W"], dtype=np.float64)
    z = np.array(zf["H2_I"], dtype=np.float64)
    R, B, C = w.shape
    s = w.sum(axis=1)
    o = z - s
    lam2 = 0.25 * float(sum(col_cost(w[r], z[r]).sum() for r in range(R)))
    floor = 0.25 * float(np.sum(o * o))
    t0 = time.time()
    lam2_new, sweeps = 0.0, []
    wn, zn = np.empty_like(w), np.empty_like(z)
    for r in range(R):
        wn[r], zn[r], sw = rotate_group(w[r], z[r])
        lam2_new += 0.25 * float(col_cost(wn[r], zn[r]).sum())
        sweeps.append(sw)
    # invariants (exactness check)
    gram_old = sum(float(np.linalg.norm(w[r] @ w[r].T)) for r in range(R))
    gram_err = max(float(np.abs(w[r] @ w[r].T - wn[r] @ wn[r].T).max()) for r in range(R))
    o_new = zn - wn.sum(axis=1)
    out = {"table": name, "shape": [R, B, C],
           "Lambda2_before": lam2, "Lambda2_after_rotation": lam2_new, "Lambda2_floor_quarter_o2": floor,
           "bracket_before_half_sum[(l+|z|)^2-o^2]": 2 * (lam2 - floor), "bracket_after": 2 * (lam2_new - floor),
           "bracket_removed_fraction": (lam2 - lam2_new) / max(lam2 - floor, 1e-300),
           "invariance_max_abs_change_in_w_w^T": gram_err, "invariance_change_in_|o|^2": float(abs(np.sum(o * o) - np.sum(o_new * o_new))),
           "negative_weight_l1_share_before": float(np.abs(w[w < 0]).sum() / np.abs(w).sum()),
           "negative_weight_l1_share_after": float(np.abs(wn[wn < 0]).sum() / np.abs(wn).sum()),
           "sweeps": sweeps, "seconds": time.time() - t0}
    if g is not None:
        lam_eff = math.sqrt(g * (2 * lam_total - g))
        lam_new_total = lam_total - (lam2 - lam2_new)
        lam_eff_new = math.sqrt(g * (2 * lam_new_total - g))
        lam_eff_floor_this_table = math.sqrt(g * (2 * (lam_total - (lam2 - floor)) - g))
        out.update({"gap_Ha": g, "Lambda_before": lam_total, "Lambda_after": lam_new_total,
                    "lambda_eff_before": lam_eff, "lambda_eff_after_rotation": lam_eff_new,
                    "lambda_eff_if_bracket_were_zero": lam_eff_floor_this_table,
                    "lambda_eff_universal_floor": 46.78617959252637})
        if t_total is not None:
            out["score_before"] = lam_eff * t_total * q
            out["score_after_rotation"] = lam_eff_new * t_total * q
            out["score_saved_by_rotation"] = (lam_eff - lam_eff_new) * t_total * q
            out["score_saved_if_lambda_were_46.8621"] = (lam_eff - 46.862097009445804) * t_total * q
            out["score_saved_at_universal_floor"] = (lam_eff - 46.78617959252637) * t_total * q
    return out


def main():
    res = []
    # 48 certified table: gap, Lambda and costs from its METHOD.md (best.zip row)
    res.append(analyse("#48 certified (13,127,32)", _paths.W12 / "best" / "submission.npz",
                       g=3.914901000000, lam_total=290.269926204, t_total=16235, q=405))
    res.append(analyse("#48 strict (13,127,32)", _paths.W12 / "strict.params.npz",
                       g=3.914901000000, lam_total=290.386714228, t_total=17411, q=412))
    res.append(analyse("wave-12 12-group tight12norm (12,127,36)", _paths.W12 / "tight12norm.npz"))
    if _paths.PUBLIC_COMPARATOR.exists():                   # forensic comparator only
        res.append(analyse("public comparator (9,127,45)", _paths.PUBLIC_COMPARATOR,
                           g=3.9148980495810974, lam_total=282.43169232694913, t_total=6422 + 2 * 3210, q=405))
    for r in res:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k != "sweeps"}, flush=True)
    fx.dump_json(_paths.RESULTS / "a1_lambda_rotation.json", res)


main()
