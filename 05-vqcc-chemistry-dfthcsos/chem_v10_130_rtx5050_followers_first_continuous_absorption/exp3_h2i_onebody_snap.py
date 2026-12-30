# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 3: H2_I (W^{rho,c}) Exact One-Body Eigenvector Snapping (Delta e2 == 0).

Tests how far e1 can drop on #100 (11/127/37), #106 15_95_29_margin, #106 15_95_29_compressed,
and #122 margin_rank20 by optimizing the RC=407..435 free continuous offsets W^{rho,c}
(stored via H2_I = W^{rho,c} + sum_b w_b^{rho,c}), holding two-body angles & weights fixed
(Delta e2 == 0.000000 mHa!), both with 100% FROZEN angle words (zero circuit change!) and
with optional orthogonal copy rotation + one-body word co-polish.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from guard126 import (
    AIM_GAP,
    D,
    DIR_100,
    DIR_106,
    DIR_122,
    E_GAP_FLOOR,
    N,
    ROOT,
    STEP,
    build_Y_flat,
    decode_words,
    dm,
    load_context,
    load_fixed_shifts,
    pack_proj,
    pack_sym,
    peak_rss_bytes,
    ref,
    rotate_copies_cpu,
    save_json,
    sha256_file,
    unpack_sym,
    validate_tree,
)
import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment


def solve_2const_qp(
    G: np.ndarray,
    g_obj: np.ndarray,
    a1: np.ndarray,
    rhs1: float,
    eq1: bool,
    a2: np.ndarray,
    rhs2: float,
) -> np.ndarray:
    """Solve min 0.5 x^T G x + g_obj^T x  s.t.
       a1^T x >= rhs1 (or == rhs1 if eq1)
       a2^T x <= rhs2
    via exact 4-case active-set KKT using a single Cholesky solve of G.
    """
    c_fac = la.cho_factor(G, overwrite_a=False, check_finite=False)
    RHS = np.column_stack((-g_obj, a1, a2))
    Z = la.cho_solve(c_fac, RHS, check_finite=False)
    x0, z1, z2 = Z[:, 0], Z[:, 1], Z[:, 2]
    # Constraint 1: a1^T x >= rhs1 (or == rhs1)
    # Constraint 2: a2^T x <= rhs2  <=> (-a2)^T x >= -rhs2
    s11 = float(a1 @ z1)
    s22 = float(a2 @ z2)
    s12 = float(a1 @ z2)

    def quad_val(x: np.ndarray) -> float:
        return 0.5 * float(x @ (G @ x)) + float(g_obj @ x)

    def feasible(x: np.ndarray, tol: float = 1e-11) -> bool:
        c1 = float(a1 @ x) - rhs1
        c2 = rhs2 - float(a2 @ x)
        ok1 = (abs(c1) <= tol) if eq1 else (c1 >= -tol)
        return ok1 and (c2 >= -tol)

    candidates: list[np.ndarray] = []

    # Case 0: neither active (only if not eq1)
    if not eq1 and feasible(x0):
        return x0

    # Case 1: only c1 active: a1^T (x0 + lam1 z1) = rhs1
    if s11 > 1e-24:
        lam1 = (rhs1 - float(a1 @ x0)) / s11
        if eq1 or lam1 >= -1e-12:
            x1 = x0 + lam1 * z1
            if feasible(x1):
                candidates.append(x1)

    # Case 2: only c2 active (only if not eq1): a2^T (x0 - lam2 z2) = rhs2, lam2 >= 0
    if not eq1 and s22 > 1e-24:
        lam2 = (float(a2 @ x0) - rhs2) / s22
        if lam2 >= -1e-12:
            x2 = x0 - lam2 * z2
            if feasible(x2):
                candidates.append(x2)

    # Case 3: both active:
    # a1^T (x0 + l1 z1 - l2 z2) = rhs1
    # a2^T (x0 + l1 z1 - l2 z2) = rhs2
    M2 = np.array([[s11, -s12], [s12, -s22]], dtype=np.float64)
    r2 = np.array([rhs1 - float(a1 @ x0), rhs2 - float(a2 @ x0)], dtype=np.float64)
    det = M2[0, 0] * M2[1, 1] - M2[0, 1] * M2[1, 0]
    if abs(det) > 1e-24:
        sol = np.linalg.solve(M2, r2)
        x12 = x0 + sol[0] * z1 - sol[1] * z2
        if feasible(x12, tol=1e-9):
            candidates.append(x12)

    if candidates:
        return min(candidates, key=quad_val)

    # Fallback: project directly toward feasibility (minimum-norm feasible step in G-metric)
    if abs(det) > 1e-24:
        sol = np.linalg.solve(M2, r2)
        return x0 + sol[0] * z1 - sol[1] * z2
    return np.zeros_like(g_obj)


class H2ISnapProblem:
    """Exact 1-body evaluator & Jacobian in native offset space o = W^{rho,c} (RC vars)."""

    def __init__(self, npz_path: Path, ctx: dict):
        self.path = npz_path
        self.ctx = ctx
        with np.load(npz_path, allow_pickle=False) as z:
            self.q = np.array(z["angle_words"], dtype=np.uint8)
            self.edges = validate_tree(z["tree_edges"])
            self.w = np.array(z["W"], dtype=np.float64)
            self.h2_i = np.array(z["H2_I"], dtype=np.float64)
            self.u_stored = np.array(z["U"], dtype=np.float64)
        self.r, self.b, self.c = self.w.shape
        self.rc = self.r * self.c
        self.o0 = self.h2_i - self.w.sum(axis=1)
        # Reconstruct exact decoded vectors from angle_words (identical to dfthc_math)
        u_all = decode_words(self.q, self.edges)
        u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
        self.rows = u_all[:N].copy()  # (76, 76)
        self.u2 = u_all[N:].reshape(self.r, self.b, N)
        # Build exact symmetrized X_rho_c (RC, D) identically to dfthc_math
        self.Y = build_Y_flat(self.u2, self.w)  # (RC, D)
        self.P_rows = pack_proj(self.rows)  # (76, D)
        self.L_w = np.abs(self.w).sum(axis=1).ravel()  # (RC,)
        self.s_w = self.w.sum(axis=1).ravel()  # (RC,)
        self.base = ctx["base"]
        self.g0 = float(ctx["g0"])

    def update_w_rotated(self, w_new: np.ndarray) -> None:
        self.w = w_new.copy()
        self.Y = build_Y_flat(self.u2, self.w)
        self.L_w = np.abs(self.w).sum(axis=1).ravel()
        self.s_w = self.w.sum(axis=1).ravel()

    def eval_exact(self, o_flat: np.ndarray, rows: np.ndarray | None = None, P_rows: np.ndarray | None = None) -> dict:
        rows_use = self.rows if rows is None else rows
        P_use = self.P_rows if P_rows is None else P_rows
        h1p = self.base - unpack_sym(o_flat @ self.Y)
        ev, V = np.linalg.eigh(h1p)
        _, col_idx = linear_sum_assignment(-np.abs(rows_use @ V))
        ev_m = ev[col_idx]
        V_m = V[:, col_idx].T  # (76, 76), row i is matched eigenvector for q_i
        E_pack = ev_m @ P_use - pack_sym(h1p)  # (D,)
        e1 = float(np.linalg.norm(E_pack))
        lam_h1 = float(np.abs(ev).sum())
        w_B = self.s_w + o_flat
        lam_h2 = 0.25 * float(np.sum((self.L_w + np.abs(w_B)) ** 2))
        lam = lam_h1 + lam_h2
        gap = self.g0 - 2.0 * float(np.minimum(ev, 0.0).sum()) + 0.5 * float(o_flat @ o_flat)
        leff = math.sqrt(gap * (2.0 * lam - gap)) if 0.0 < gap < 2.0 * lam else float("inf")
        return dict(
            h1p=h1p,
            ev=ev,
            V=V,
            ev_m=ev_m,
            V_m=V_m,
            E_pack=E_pack,
            e1=e1,
            e1_mHa=1000.0 * e1,
            Lambda=lam,
            E_gap=gap,
            lambda_eff=leff,
            min_ev_gap=float(np.min(np.diff(ev))),
        )

    def jacobian_and_grads(self, o_flat: np.ndarray, st: dict, P_rows: np.ndarray | None = None, eps_abs: float = 1e-7):
        P_use = self.P_rows if P_rows is None else P_rows
        # diag[k, i] = v_m[i]^T X_k v_m[i] = Y[k] . pack(v_m[i] v_m[i]^T)
        PV = pack_proj(st["V_m"])  # (76, D)
        diag = self.Y @ PV.T  # (RC, 76)
        J = self.Y - diag @ P_use  # (RC, D)
        ev_m = st["ev_m"]
        # Exact gradient of E_gap: g = g0 - 2 sum_{ev<0} ev + 0.5 ||o||^2
        # d(ev_i)/do_k = -diag[k, i]  =>  d(-2 sum_{ev<0} ev)/do_k = +2 sum_{ev<0} diag[k, i]
        grad_gap = o_flat + 2.0 * diag[:, ev_m < 0.0].sum(axis=1)
        # Smooth gradient of Lambda:
        # d(sum |ev|)/do_k = -sum sgn(ev) diag[k, i]
        # d(0.25 (L + |s+o|)^2)/do_k = 0.5 (L + |s+o|) sgn(s+o) = 0.5 (L * sgn(s+o) + (s+o))
        b = self.s_w + o_flat
        sgn_b = b / np.sqrt(b * b + eps_abs * eps_abs)
        grad_lam = -diag @ np.sign(ev_m) + 0.5 * (self.L_w * sgn_b + b)
        # grad(lambda_eff) = ((Lambda - gap)*grad_gap + gap*grad_lam) / lambda_eff
        gap, lam, leff = st["E_gap"], st["Lambda"], st["lambda_eff"]
        grad_leff = ((lam - gap) * grad_gap + gap * grad_lam) / max(leff, 1e-12)
        return J, grad_gap, grad_lam, grad_leff

    def linear_diagnostics(self) -> dict:
        o0 = self.o0.ravel()
        st = self.eval_exact(o0)
        J, gg, gl, gle = self.jacobian_and_grads(o0, st)
        E = st["E_pack"]
        # SVD of J to measure exact subspace capture of E
        U_j, s_j, Vt_j = np.linalg.svd(J, full_matrices=False)
        rank_j = int(np.sum(s_j > 1e-10 * s_j[0]))
        proj_E = Vt_j[:rank_j].T @ (Vt_j[:rank_j] @ E)
        unconstrained_lin_floor = float(np.linalg.norm(E - proj_E)) * 1000.0
        # Constrained linear floor (nullspace of [gg, gle])
        A = np.column_stack((gg, gle))
        Q_a, _ = np.linalg.qr(A)
        J_null = J - Q_a @ (Q_a.T @ J)
        _, s_n, Vt_n = np.linalg.svd(J_null, full_matrices=False)
        rank_n = int(np.sum(s_n > 1e-10 * s_n[0]))
        proj_En = Vt_n[:rank_n].T @ (Vt_n[:rank_n] @ E)
        null_lin_floor = float(np.linalg.norm(E - proj_En)) * 1000.0
        return dict(
            start_e1_mHa=st["e1_mHa"],
            start_E_gap=st["E_gap"],
            start_Lambda=st["Lambda"],
            start_lambda_eff=st["lambda_eff"],
            min_ev_gap=st["min_ev_gap"],
            J_rank=rank_j,
            J_smax=float(s_j[0]),
            J_smin_pos=float(s_j[rank_j - 1]),
            unconstrained_1st_order_floor_mHa=unconstrained_lin_floor,
            nullspace_1st_order_floor_mHa=null_lin_floor,
            grad_e1_norm=float(np.linalg.norm(J @ E)),
            grad_gap_norm=float(np.linalg.norm(gg)),
            grad_leff_norm=float(np.linalg.norm(gle)),
        )

    def optimize_o(
        self,
        lambda_limit: float,
        gap_floor: float = AIM_GAP,
        eq_gap: bool = False,
        max_iter: int = 120,
        allow_copy_rotate: bool = False,
        o_init: np.ndarray | None = None,
        rows: np.ndarray | None = None,
        P_rows: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Projected Levenberg-Marquardt / SQP on o = W^{rho,c} with exact backtracking."""
        o = (self.o0.ravel() if o_init is None else o_init.ravel()).copy()
        w_cur = self.w.copy()
        st = self.eval_exact(o, rows=rows, P_rows=P_rows)
        mu = 1e-4
        best_o = o.copy()
        best_w = w_cur.copy()
        best_st = st
        hist = []
        rot_count = 0

        for it in range(max_iter):
            J, gg, gl, gle = self.jacobian_and_grads(o, st, P_rows=P_rows)
            E = st["E_pack"]
            G = J @ J.T
            G.flat[:: self.rc + 1] += mu
            g_obj = J @ E

            rhs_gap = gap_floor - st["E_gap"]
            rhs_leff = lambda_limit - st["lambda_eff"]

            step = solve_2const_qp(G, g_obj, gg, rhs_gap, eq_gap, gle, rhs_leff)
            snorm = float(np.linalg.norm(step))
            if snorm > 1.5:
                step *= 1.5 / snorm
                snorm = 1.5
            if snorm < 1e-11:
                break

            accepted = False
            # Try scales, with exact nonlinear gap/lambda_eff check
            for alpha in (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0.004, 0.001):
                o_try = o + alpha * step
                # If eq_gap, Newton-polish o_try along gg to hit gap_floor exactly (<=1e-10)
                if eq_gap:
                    for _ in range(3):
                        st_tmp = self.eval_exact(o_try, rows=rows, P_rows=P_rows)
                        dg = gap_floor - st_tmp["E_gap"]
                        if abs(dg) < 1e-10:
                            break
                        # Move orthogonal to gle if possible, else along gg
                        g_n2 = float(gg @ gg)
                        if g_n2 > 1e-24:
                            o_try = o_try + (dg / g_n2) * gg
                st_try = self.eval_exact(o_try, rows=rows, P_rows=P_rows)
                gap_ok = (abs(st_try["E_gap"] - gap_floor) <= 1e-7) if eq_gap else (st_try["E_gap"] >= gap_floor - 1e-11)
                lam_ok = st_try["lambda_eff"] <= lambda_limit + 1e-12
                if gap_ok and lam_ok and st_try["e1"] < st["e1"] - 1e-11:
                    o = o_try
                    st = st_try
                    accepted = True
                    if alpha >= 0.7:
                        mu = max(1e-8, mu * 0.45)
                    elif alpha < 0.2:
                        mu = min(1e2, mu * 2.2)
                    break

            if accepted:
                if st["e1"] < best_st["e1"]:
                    best_o = o.copy()
                    best_w = w_cur.copy()
                    best_st = st
                hist.append((it, st["e1_mHa"], st["lambda_eff"], st["E_gap"], mu, snorm))
            else:
                mu *= 5.0
                if mu > 1e3:
                    # If copy rotation is allowed, try rotating copies to free lambda_eff slack!
                    if allow_copy_rotate and rot_count < 3:
                        w_rot, o_rot = rotate_copies_cpu(self.w, o.reshape(self.r, self.c), steps=250)
                        self.update_w_rotated(w_rot)
                        w_cur = w_rot.copy()
                        o = o_rot.ravel()
                        st = self.eval_exact(o, rows=rows, P_rows=P_rows)
                        rot_count += 1
                        mu = 1e-4
                        if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-12:
                            best_o = o.copy()
                            best_w = w_cur.copy()
                            best_st = st
                        continue
                    break

            # Periodic copy rotation to reclaim lambda_eff headroom at zero e1/e2/gap cost
            if allow_copy_rotate and (it + 1) % 25 == 0 and rot_count < 4:
                w_rot, o_rot = rotate_copies_cpu(self.w, o.reshape(self.r, self.c), steps=200)
                self.update_w_rotated(w_rot)
                w_cur = w_rot.copy()
                o = o_rot.ravel()
                st = self.eval_exact(o, rows=rows, P_rows=P_rows)
                rot_count += 1
                if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-12:
                    best_o = o.copy()
                    best_w = w_cur.copy()
                    best_st = st

        # Restore original w if we modified self.w
        return best_o.reshape(self.r, self.c), best_w, dict(
            e1_mHa=best_st["e1_mHa"],
            E_gap=best_st["E_gap"],
            Lambda=best_st["Lambda"],
            lambda_eff=best_st["lambda_eff"],
            delta_o_l2=float(np.linalg.norm(best_o - self.o0.ravel())),
            delta_o_linf=float(np.max(np.abs(best_o - self.o0.ravel()))),
            iters_accepted=len(hist),
            copy_rotations=rot_count,
        )


def polish_onebody_words_free(q_one: np.ndarray, edges: np.ndarray, h1p: np.ndarray, rounds: int = 8, seed: int = 126) -> tuple[np.ndarray, float]:
    """Fast exact one-body discrete coordinate polish (canonical zero-carrier +/-1, +/-2 moves)."""
    q = q_one.astype(np.int64).copy()
    ev, V = np.linalg.eigh(h1p)
    u = decode_words(q, edges)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    _, idx = linear_sum_assignment(-np.abs(u @ V))
    e = ev[idx]
    err = (u.T * e) @ u - h1p
    best = float(np.linalg.norm(err)) * 1000.0

    # Precompute level schedule for fast batch decode
    occ = np.zeros(N, dtype=int)
    levs = []
    for a, b in edges:
        levs.append(int(occ[a]))
        occ[b] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.array(levs) == d) for d in range(max(levs) + 1))]

    def fw_batch(words_arr: np.ndarray) -> np.ndarray:
        th = words_arr.astype(np.float64) * STEP
        cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(words_arr), N), dtype=np.float64)
        v[:, 0] = 1.0
        for k, a, b in levels:
            amp = v[:, a]
            v[:, b] = amp * sn[:, k]
            v[:, a] = amp * cs[:, k]
        return v

    rng = np.random.default_rng(seed)
    deltas = np.repeat(np.eye(75, dtype=np.int64), 4, axis=0) * np.tile([1, -1, 2, -2], 75)[:, None]
    for _ in range(rounds):
        changed = 0
        for i in rng.permutation(N):
            # Stay inside canonical zero-carrier signed range [-32, 31]
            qi_s = np.where(q[i] >= 64, q[i] - 128, q[i])
            alts_s = qi_s[None, :] + deltas
            valid = (alts_s >= -32).all(axis=1) & (alts_s <= 31).all(axis=1)
            alts_u = (alts_s[valid] % 128).astype(np.uint8)
            if len(alts_u) == 0:
                continue
            y = fw_batch(alts_u)
            G_i = err - e[i] * np.outer(u[i], u[i])
            # Exact diff in ||G_i + e[i] y y^T||_F^2 - ||G_i + e[i] u_i u_i^T||_F^2 = 2 e[i] (y^T G_i y - u_i^T G_i u_i)
            # (since ||y|| = ||u_i|| = 1)
            cur_val = float(e[i] * (u[i] @ G_i @ u[i]))
            cand_vals = e[i] * np.einsum("ij,ij->i", y @ G_i, y)
            a_best = int(np.argmin(cand_vals))
            if float(cand_vals[a_best]) < cur_val - 1e-14:
                err = G_i + e[i] * np.outer(y[a_best], y[a_best])
                q[i] = alts_u[a_best]
                u[i] = y[a_best]
                changed += 1
        _, idx = linear_sum_assignment(-np.abs(u @ V))
        e = ev[idx]
        err = (u.T * e) @ u - h1p
        cur_e1 = float(np.linalg.norm(err)) * 1000.0
        if cur_e1 < best:
            best = cur_e1
        if changed == 0:
            break
    return q.astype(np.uint8), best


def export_npz(src_path: Path, dst_path: Path, q_new: np.ndarray, w_new: np.ndarray, o_new: np.ndarray) -> None:
    f, _, _ = load_fixed_shifts()
    with np.load(src_path, allow_pickle=False) as z:
        edges = np.array(z["tree_edges"], dtype=np.int64)
        brot = int(z["brot"])
    u2 = decode_words(q_new[N:], edges).reshape(w_new.shape[0], w_new.shape[1], N)
    u2 /= np.linalg.norm(u2, axis=-1, keepdims=True)
    tmp = dst_path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        brot=np.int64(brot),
        angle_words=q_new.astype(np.uint8),
        tree_edges=edges.astype("<i8"),
        U=u2.astype(np.float64),
        W=w_new.astype(np.float64),
        H2_I=(o_new + w_new.sum(axis=1)).astype(np.float64),
        H1_I=f["H1_I"],
        Hsym_lower=f["Hsym_lower"],
    )
    tmp.replace(dst_path)


def run_all() -> None:
    t0 = time.perf_counter()
    ctx = load_context()
    targets = {
        "champ_100": DIR_100 / "release" / "submission.npz",
        "margin_106": DIR_106 / "exports" / "15_95_29_margin.npz",
        "compressed_106": DIR_106 / "exports" / "15_95_29_compressed.npz",
        "margin_rank20_122": DIR_122 / "families" / "margin_rank20" / "submission.npz",
    }
    exports_dir = ROOT / "exports_h2i"
    exports_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name, path in targets.items():
        print(f"\n================ {name} ({path.name}) ================", flush=True)
        prob = H2ISnapProblem(path, ctx)
        diag = prob.linear_diagnostics()
        print(
            f"  START: e1={diag['start_e1_mHa']:.6f} mHa | lam_eff={diag['start_lambda_eff']:.6f} | "
            f"E_gap={diag['start_E_gap']:.9f} | J_rank={diag['J_rank']}/{prob.rc}",
            flush=True,
        )
        print(
            f"  1ST-ORDER LINEAR FLOORS: unconstrained={diag['unconstrained_1st_order_floor_mHa']:.4f} mHa | "
            f"nullspace(gap,lam)={diag['nullspace_1st_order_floor_mHa']:.4f} mHa",
            flush=True,
        )

        rec: dict = {
            "source": str(path),
            "source_sha256": sha256_file(path),
            "shape": [prob.r, prob.b, prob.c],
            "diagnostics": diag,
            "pareto_o_only": [],
            "pareto_o_plus_copyrot": [],
        }

        lam0 = diag["start_lambda_eff"]
        # Sweep Delta lambda_eff budget (strictly frozen words & W -> ZERO circuit change, Delta e2 == 0!)
        budgets = [
            ("dlam_0.000", lam0, AIM_GAP, False),
            ("dlam_0.000_eqgap", lam0, AIM_GAP, True),
            ("dlam_0.001", lam0 + 0.001, AIM_GAP, False),
            ("dlam_0.005", lam0 + 0.005, AIM_GAP, False),
            ("dlam_0.005_eqgap", lam0 + 0.005, AIM_GAP, True),
            ("lam_le_46.95", 46.95, AIM_GAP, False),
            ("dlam_0.010", lam0 + 0.010, AIM_GAP, False),
            ("dlam_0.050", lam0 + 0.050, AIM_GAP, False),
            ("dlam_0.005_gapfloor", lam0 + 0.005, E_GAP_FLOOR + 2e-6, False),
            ("unconstrained_lam", 60.0, AIM_GAP, False),
        ]

        saved_best_o = None
        for tag, llim, gfl, eqg in budgets:
            if llim < lam0 - 1e-9:
                # Try first reducing lambda_eff via copy rotation or direct optimization
                pass
            prob_fresh = H2ISnapProblem(path, ctx)
            o_opt, w_opt, info = prob_fresh.optimize_o(
                lambda_limit=llim, gap_floor=gfl, eq_gap=eqg, max_iter=120, allow_copy_rotate=False
            )
            info["tag"] = tag
            info["lambda_limit"] = llim
            info["gap_floor"] = gfl
            info["eq_gap"] = eqg
            info["delta_e1_mHa"] = info["e1_mHa"] - diag["start_e1_mHa"]
            info["delta_lam_eff"] = info["lambda_eff"] - lam0
            rec["pareto_o_only"].append(info)
            print(
                f"  [o-only {tag:20s}] e1={info['e1_mHa']:8.4f} mHa (d={info['delta_e1_mHa']:+8.4f}) | "
                f"lam={info['lambda_eff']:.6f} (d={info['delta_lam_eff']:+.6f}) | "
                f"gap={info['E_gap']:.7f} | |do|={info['delta_o_l2']:.4f} | it={info['iters_accepted']}",
                flush=True,
            )
            if tag == "dlam_0.005":
                saved_best_o = (o_opt, w_opt, info)
                out_p = exports_dir / f"{name}_h2i_dlam005.npz"
                export_npz(path, out_p, prob_fresh.q, w_opt, o_opt)
            if tag == "dlam_0.000":
                out_p = exports_dir / f"{name}_h2i_dlam000.npz"
                export_npz(path, out_p, prob_fresh.q, w_opt, o_opt)

        # Now test o + orthogonal copy rotation (still ZERO circuit change, Delta e2 == 0!)
        for tag, llim, gfl, eqg in [
            ("rot_dlam_0.000", lam0, AIM_GAP, False),
            ("rot_dlam_0.005", lam0 + 0.005, AIM_GAP, False),
            ("rot_lam_le_46.95", 46.95, AIM_GAP, False),
        ]:
            prob_r = H2ISnapProblem(path, ctx)
            # Pre-rotate copies to see how much free lambda_eff headroom exists!
            w_pre, o_pre = rotate_copies_cpu(prob_r.w, prob_r.o0, steps=300)
            prob_r.update_w_rotated(w_pre)
            st_pre = prob_r.eval_exact(o_pre.ravel())
            o_opt, w_opt, info = prob_r.optimize_o(
                lambda_limit=llim,
                gap_floor=gfl,
                eq_gap=eqg,
                max_iter=120,
                allow_copy_rotate=True,
                o_init=o_pre,
            )
            info["tag"] = tag
            info["pre_rot_lambda_eff"] = st_pre["lambda_eff"]
            info["lambda_limit"] = llim
            info["delta_e1_mHa"] = info["e1_mHa"] - diag["start_e1_mHa"]
            info["delta_lam_eff"] = info["lambda_eff"] - lam0
            rec["pareto_o_plus_copyrot"].append(info)
            print(
                f"  [o+rot  {tag:20s}] pre_lam={st_pre['lambda_eff']:.6f} -> e1={info['e1_mHa']:8.4f} mHa "
                f"(d={info['delta_e1_mHa']:+8.4f}) | lam={info['lambda_eff']:.6f} (d={info['delta_lam_eff']:+.6f}) | "
                f"gap={info['E_gap']:.7f}",
                flush=True,
            )
            if tag == "rot_dlam_0.000":
                export_npz(path, exports_dir / f"{name}_h2i_rot_dlam000.npz", prob_r.q, w_opt, o_opt)
            if tag == "rot_lam_le_46.95" and info["lambda_eff"] <= 46.95 + 1e-9:
                export_npz(path, exports_dir / f"{name}_h2i_rot_lam4695.npz", prob_r.q, w_opt, o_opt)

        # Regime 3B: Joint alternating (H2_I + free one-body word polish) on champ_100 and margin_106
        if name in ("champ_100", "margin_106"):
            prob_j = H2ISnapProblem(path, ctx)
            w_cur, o_cur = rotate_copies_cpu(prob_j.w, prob_j.o0, steps=250)
            prob_j.update_w_rotated(w_cur)
            q_cur = prob_j.q.copy()
            joint_trace = []
            for cyc in range(3):
                rows_c = decode_words(q_cur[:N], prob_j.edges)
                rows_c /= np.linalg.norm(rows_c, axis=1, keepdims=True)
                P_c = pack_proj(rows_c)
                o_cur, w_cur, info_o = prob_j.optimize_o(
                    lambda_limit=lam0 + 0.005,
                    gap_floor=AIM_GAP,
                    eq_gap=False,
                    max_iter=70,
                    allow_copy_rotate=True,
                    o_init=o_cur,
                    rows=rows_c,
                    P_rows=P_c,
                )
                prob_j.update_w_rotated(w_cur)
                st_c = prob_j.eval_exact(o_cur.ravel(), rows=rows_c, P_rows=P_c)
                q1_new, e1_after_word = polish_onebody_words_free(q_cur[:N], prob_j.edges, st_c["h1p"], rounds=6, seed=126 + cyc)
                q_cur[:N] = q1_new
                rows_c2 = decode_words(q_cur[:N], prob_j.edges)
                rows_c2 /= np.linalg.norm(rows_c2, axis=1, keepdims=True)
                st_c2 = prob_j.eval_exact(o_cur.ravel(), rows=rows_c2, P_rows=pack_proj(rows_c2))
                joint_trace.append(
                    dict(
                        cycle=cyc,
                        after_o_e1_mHa=info_o["e1_mHa"],
                        after_word_e1_mHa=st_c2["e1_mHa"],
                        lambda_eff=st_c2["lambda_eff"],
                        E_gap=st_c2["E_gap"],
                    )
                )
                print(
                    f"  [joint cyc={cyc}] after_o e1={info_o['e1_mHa']:.4f} -> after_1body_word e1={st_c2['e1_mHa']:.4f} mHa | "
                    f"lam={st_c2['lambda_eff']:.6f} | gap={st_c2['E_gap']:.7f}",
                    flush=True,
                )
            rec["joint_h2i_plus_free1body"] = joint_trace
            export_npz(path, exports_dir / f"{name}_h2i_joint_free1body.npz", q_cur, w_cur, o_cur)

        results[name] = rec

    out = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_bytes=peak_rss_bytes(),
        targets=results,
    )
    save_json(ROOT / "exp3_h2i_results.json", out)
    print(f"\nDONE exp3 in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
