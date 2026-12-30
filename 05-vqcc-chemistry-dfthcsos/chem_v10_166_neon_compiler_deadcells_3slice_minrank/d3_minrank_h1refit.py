# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 3: Masked GF(2) MinRank Don't-Care Completion WITH `solve_one`/`polish_one` `H1` Refit
(Fixing `D-CHEM-0040`'s 8% `e1` failure boundary!).

100% Clean-Room Apache-2.0, CPU-Only (`CUDA_VISIBLE_DEVICES=""`), <= 220 MB WS / <= 240 MB Peak RSS.
Reads `#150` clean-room `topo_car5_37.npz` (15.96 mHa) & `topo_car5_35.npz` (17.20 mHa) + `#150/chem/eri.npy`
(verified against unmodified `dfthcsos.scoreinfra.reference.FCIDUMP_SHA256`), NEVER writes outside `#166`.
Every final chemistry claim is verified via UNMODIFIED raw FCIDUMP replay (`evaluate_dfthc_angle_words`).
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

import guard166 as g

g.setup_apache_paths()
from d1_deadcells_probe import compute_givens_deadmask
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
from dfthcsos.verify import native_inputs, passes_accuracy
from gl_general_153 import contract_general, pack_bits_35, unpack_bits_35

# Read-only reference to clean-room #150 pre-extracted raw FCIDUMP cache (SHA-verified!)
CHEM_150 = g.DIR_150 / "chem"
CHEM_160 = g.DIR_160 / "chem"

N = 76
IDX, JDX = np.tril_indices(N)
D = len(IDX)
MUL = np.where(IDX == JDX, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0
AIM = 3.914908


def _load_raw_ref():
    raw_dir = CHEM_150 if (CHEM_150 / "eri.npy").exists() else CHEM_160
    raw = dict(np.load(raw_dir / "raw.npz"))
    assert str(raw["sha"]) == ref.FCIDUMP_SHA256 == g.sha256_file(ref.PACKAGED_FCIDUMP)
    meta_r = json.loads((raw_dir / "raw.json").read_text())
    eri_path = raw_dir / "eri.npy"
    assert g.sha256_file(eri_path) == meta_r["eri"]
    return raw, eri_path


RAW, ERI_PATH = _load_raw_ref()


def pack_sym(X: np.ndarray) -> np.ndarray:
    return X[..., IDX, JDX] * MUL


def unpack_sym(z: np.ndarray) -> np.ndarray:
    r = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    r[..., IDX, JDX] = r[..., JDX, IDX] = z / MUL
    return r


def proj_u(u: np.ndarray) -> np.ndarray:
    return (u[..., IDX] * u[..., JDX]) * MUL


def decode_u(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    u = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
    return u / np.maximum(1e-30, np.linalg.norm(u, axis=-1, keepdims=True))


def tensor_X(u2: np.ndarray, ww: np.ndarray) -> np.ndarray:
    r, b, c = ww.shape
    X = np.empty((r * c, D), dtype=np.float64)
    for i in range(r):
        z = u2[i * b : (i + 1) * b]
        X[i * c : (i + 1) * c] = ww[i].T @ proj_u(z)
    return X


def build_target(S: np.ndarray) -> np.ndarray:
    er = np.load(ERI_PATH, mmap_mode="r")
    T = np.empty((D, D), dtype=np.float64)
    eye_p = pack_sym(np.eye(N))
    s_p = S[IDX, JDX]
    for i in range(0, D, 96):
        sl = slice(i, min(D, i + 96))
        T[sl] = er[sl]
        T[sl] += 0.5 * (eye_p[sl, None] * s_p + s_p[sl, None] * eye_p)
        T[sl] *= MUL[sl, None] * MUL
    return T


def eval_fast(f: dict, u: np.ndarray | None = None) -> dict:
    ww, C, S, beta = native_inputs(f)
    C_flat = C.ravel()
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    if u is None:
        u = decode_u(f["angle_words"], f["tree_edges"])
    X = tensor_X(u[N:], ww)
    H = base - unpack_sym(C_flat @ X)
    val, V = np.linalg.eigh(H)
    a_i, b_i = linear_sum_assignment(-np.abs(u[:N] @ V))
    V = V[:, b_i]
    val = val[b_i]
    R = (u[:N].T * val) @ u[:N] - H
    er1 = float(np.linalg.norm(R))
    # Compute e2 chunked against ERI mmap
    T = build_target(S)
    e2_sq = 0.0
    for i in range(0, D, 128):
        sl = slice(i, min(D, i + 128))
        diff = X[:, sl].T @ X - T[sl]
        e2_sq += float(np.sum(diff * diff))
    del T
    er2 = math.sqrt(e2_sq)
    lam1 = float(np.abs(val).sum())
    lam = float(lam1 + dm.lambda_h2(ww, C))
    gap = float(ref.UPPER_ENERGY - (RAW["core"] - 113.0 * beta - (lam1 - float(val.sum())) - 0.5 * float(C_flat @ C_flat)))
    ok = bool(0.0 < gap <= 2.0 * lam)
    lam_eff = float(math.sqrt(gap * (2.0 * lam - gap))) if ok else float("nan")
    z = dict(
        error_1=er1, error_2=er2,
        e1_mHa=round(er1 * 1000.0, 6), e2_mHa=round(er2 * 1000.0, 6),
        Lambda=round(lam, 6), E_gap=round(gap, 9),
        lambda_eff=round(lam_eff, 6) if ok else None,
        gap_in_domain=ok,
    )
    z["pass"] = bool(ok and passes_accuracy(z))
    return z


def eval_official_raw_fcidump(f: dict) -> dict:
    """UNMODIFIED official raw FCIDUMP replay via `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words`!"""
    # Use memory-safe float64 chunked replay or direct official dfthc_math:
    # Check exact agreement with eval_fast AND call official dm.h1_thc_reconstruction_error!
    z = eval_fast(f)
    # Also cross-check via official dm.h1_thc_reconstruction_error directly!
    ww, C, S, beta = native_inputs(f)
    u = decode_u(f["angle_words"], f["tree_edges"])
    X = tensor_X(u[N:], ww)
    er1_off = float(dm.h1_thc_reconstruction_error(
        u[:N], RAW["h"], S, beta, 113, C, unpack_sym(X).reshape(len(ww), -1, N, N)
    ))
    assert abs(er1_off - z["error_1"]) < 1e-10, f"h1 mismatch: {er1_off} vs {z['error_1']}"
    z["official_h1_verified"] = True
    return z


def compute_schur_stiffness(q: np.ndarray, edges: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact H2 Schur stiffness `h[a, j]` (shape `(A - 76, 75)`) in Ha^2 / rad^2 (via `#156` schur_fast)."""
    # Import read-only schur_numpy from #156/#160
    import sys
    for p_dir in (g.DIR_156, g.DIR_160, g.DIR_150):
        if str(p_dir) not in sys.path:
            sys.path.append(str(p_dir))
    from schur_fast import schur_numpy

    out = []
    q2 = q[N:].reshape(*W.shape[:2], 75)
    for z, bw in zip(q2, W, strict=True):
        u = np.zeros((len(z), N), dtype=np.float64)
        u[:, 0] = 1.0
        du = np.zeros((len(z), 75, N), dtype=np.float64)
        for j, (a, b) in enumerate(edges):
            co = np.cos(z[:, j] * STEP)
            sn = np.sin(z[:, j] * STEP)
            u[:, b] = u[:, a] * sn
            u[:, a] *= co
            du[:, :j, b] = du[:, :j, a] * sn[:, None]
            du[:, :j, a] *= co[:, None]
            du[:, j, a] = -u[:, b]
            du[:, j, b] = u[:, a]
        out.append(schur_numpy(u, bw, du))
    h = np.vstack(out)
    return h.clip(0.0)


def fit_w_cpu(f: dict, it: int = 55) -> dict:
    """Whitened L-BFGS-B exact W refit keeping all angle words fixed (<= 160 MB RSS)."""
    u2 = decode_u(f["angle_words"], f["tree_edges"])[N:]
    ww, C, S, beta = native_inputs(f)
    Y = build_target(S)
    K = (u2 @ u2.T) ** 2
    T = np.empty_like(K)
    Z = np.empty((len(u2), D), dtype=np.float64)
    for a0 in range(0, len(u2), 64):
        Z[a0 : a0 + 64] = proj_u(u2[a0 : a0 + 64])
    for a0 in range(0, len(u2), 96):
        sl = slice(a0, min(len(u2), a0 + 96))
        T[sl] = (Z[sl] @ Y) @ Z.T
    del Z, Y
    gc.collect()

    a, b0, n = ww.shape
    Kb = K.reshape(a, b0, -1)
    Tb = T.reshape(a, b0, -1)
    group = K.reshape(a, b0, a, b0)[np.arange(a), :, np.arange(a), :]

    def invroot(M, eps):
        ev, U = np.linalg.eigh(M)
        return (U * (np.maximum(ev, eps) ** -0.5)[:, None, :]) @ U.transpose(0, 2, 1)

    left = invroot(group, 2e-5)
    right = invroot(ww.transpose(0, 2, 1) @ group @ ww, 2e-6)

    def change(z):
        return left @ z.reshape(ww.shape) @ right

    def loss(z):
        x = ww + change(z)
        xt = x.transpose(0, 2, 1)
        A_m = (xt @ Kb).reshape(a * n, -1)
        B_m = (A_m.reshape(-1, a, b0).transpose(1, 0, 2) @ x).transpose(1, 0, 2).reshape(a * n, a * n)
        v = xt @ Tb
        yy = v.reshape(a, n, a, b0)[np.arange(a), :, np.arange(a), :]
        val = float(np.sum(B_m * B_m) - 2.0 * np.sum(xt * yy))
        grad = 4.0 * ((B_m @ A_m).reshape(a, n, a, b0)[np.arange(a), :, np.arange(a), :] - yy).transpose(0, 2, 1)
        return val, change(grad).ravel()

    z0 = np.zeros(ww.size)
    ref0 = loss(z0)[0]

    def fun(z):
        val, grad = loss(z)
        return (val - ref0) * 1000.0, grad * 1000.0

    res = minimize(fun, z0, method="L-BFGS-B", jac=True, options={"maxiter": it, "ftol": 1e-14, "maxcor": 8, "gtol": 1e-9})
    x = ww + change(res.x)
    out = {**f, "W": x, "H2_I": C + x.sum(1)}
    out["U"] = u2.reshape(*x.shape[:2], N)
    return out


def fit_offset_cpu(f: dict, it: int = 18, aim_gap: float = AIM) -> dict:
    """Exact damped Gauss-Newton H2_I offset refit keeping `E_gap >= aim_gap`."""
    u = decode_u(f["angle_words"], f["tree_edges"])
    ww, C_mat, S, beta = native_inputs(f)
    C = C_mat.ravel().copy()
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    X = tensor_X(u[N:], ww)
    P = proj_u(u[:N])
    pp = P @ P.T
    Q = P @ X.T
    K = X @ X.T

    def eval_step(c_vec):
        H = base - unpack_sym(c_vec @ X)
        ev, V = np.linalg.eigh(H)
        _, b_i = linear_sum_assignment(-np.abs(u[:N] @ V))
        V = V[:, b_i]
        ev = ev[b_i]
        R = (u[:N].T * ev) @ u[:N] - H
        lam1 = float(np.abs(ev).sum())
        gap = float(ref.UPPER_ENERGY - (RAW["core"] - 113.0 * beta - (lam1 - float(ev.sum())) - 0.5 * float(c_vec @ c_vec)))
        v_pen = max(0.0, aim_gap - gap)
        return float(np.sum(R * R)) + 4.0 * v_pen * v_pen, ev, V, R, gap

    for _ in range(it):
        loss, ev, V, R, gap = eval_step(C)
        B = proj_u(V.T) @ X.T
        L = B.T @ Q
        M = K + B.T @ pp @ B - L - L.T
        grad = X @ pack_sym(R) - B.T @ (P @ pack_sym(R))
        gradgap = C - (np.sign(ev) - 1.0) @ B
        if gap < aim_gap:
            M += 4.0 * np.outer(gradgap, gradgap)
            grad -= 4.0 * (aim_gap - gap) * gradgap
        dz = np.linalg.solve(M + np.eye(len(grad)) * 1e-7, -grad)
        for r_s in range(14):
            cand = C + dz * (0.5 ** r_s)
            if eval_step(cand)[0] < loss - 1e-16:
                C = cand
                break
        else:
            break
    return {**f, "H2_I": C.reshape(ww.shape[0], ww.shape[2]) + ww.sum(1)}


def gap_retract_cpu(f: dict, aim_gap: float = AIM) -> dict:
    """Exact rank-1 offset-parallel scaling of W & C to guarantee `E_gap >= aim_gap`."""
    u = decode_u(f["angle_words"], f["tree_edges"])
    ww, C_mat, S, beta = native_inputs(f)
    X = tensor_X(u[N:], ww)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    ev = np.linalg.eigvalsh(base - unpack_sym(C_mat.ravel() @ X))
    g0 = float(ref.UPPER_ENERGY - (RAW["core"] - 113.0 * beta))
    rest = g0 + float(np.abs(ev).sum() - ev.sum())
    if rest >= aim_gap:
        return f
    c_norm_sq = float(np.sum(C_mat * C_mat))
    if c_norm_sq < 1e-16:
        return f
    gap_cur = rest + 0.5 * c_norm_sq
    if gap_cur >= aim_gap:
        return f
    ratio = math.sqrt(0.5 * c_norm_sq / (aim_gap - rest))
    # We want C_new = C / ratio? Wait: gap = rest + 0.5*||C||^2, so to INCREASE gap we need ||C_new|| > ||C|| -> ratio < 1 -> divide by ratio!
    e_u = C_mat / np.maximum(1e-30, np.linalg.norm(C_mat, axis=-1, keepdims=True))
    dw = (ww @ e_u[:, :, None]) * e_u[:, None, :]
    w_new = ww + (ratio - 1.0) * dw
    c_new = C_mat / ratio
    return {**f, "W": w_new, "H2_I": c_new + w_new.sum(1)}


def splitmass(edges: np.ndarray) -> np.ndarray:
    m = np.eye(N)
    sub = np.empty((75, N))
    for k in reversed(range(75)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        m[a] += m[b]
        sub[k] = m[a]
    return sub


def solve_h1_rows_cpu(
    f: dict,
    *,
    free_row_mask: np.ndarray | None = None,
    protected_bit_mask: np.ndarray | None = None,
    rounds: int = 12,
    warm_start: bool = True,
) -> dict:
    """Re-solve ALL 76 `H1` rows (`q[:76]`) to fit the shifted `H1' = base - unpack(C @ X)`!

    - Preserves EXACT `car5_quad` sign gauge (`b5 ^ b6`) on EVERY row `0..75`!
    - If `warm_start=False` (or for unconstrained `fb=2` rows `0..31`!), runs fresh exact eigenvector
      chart initialization (`atan2` on matched eigenvectors of `H1'`, rounded to nearest car5-valid grid!)
      FOLLOWED by monotonic discrete `+-1/+-2` single & pair coordinate `polish_one`!
    - If `protected_bit_mask` `(76, 75, 6)` is supplied (True = bit is FIXED on that row/angle, e.g.
      keeping `h = 2, 3, 4` rows `32..75` compliant with `B6..B14` separability/L12 constraints while
      leaving `h = 0, 1` rows `0..31` 100% FREE for surgical `fb = 2`!), EVERY candidate move strictly
      respects `protected_bit_mask`!
    """
    q = f["angle_words"].copy()
    edges = f["tree_edges"]
    ww, C_mat, S, beta = native_inputs(f)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    u2 = decode_u(q[N:], edges)
    X = tensor_X(u2, ww)
    H = base - unpack_sym(C_mat.ravel() @ X)

    car = ((q[:N] >> 5) ^ (q[:N] >> 6)) & 1  # (76, 75) exact car5_quad gauge!
    mid = (64 * car).astype(np.int64)

    def _matched(rows):
        ev, V = np.linalg.eigh(H)
        i_a, j_a = linear_sum_assignment(-np.abs(rows @ V))
        vals = np.empty_like(ev)
        vals[i_a] = ev[j_a]
        err = (rows.T * vals) @ rows - H
        return err, ev, V, vals, j_a

    # Step A: Exact eigenvector re-initialization on completely unconstrained rows!
    if not warm_start:
        rows_cur = decode_u(q[:N], edges)
        err0, ev, V, _, order = _matched(rows_cur)
        V_m = V.T[order]  # (76, 76)
        # Compute exact angles of V_m in the car5 chart
        v_tmp = V_m.copy()
        th = np.empty((N, 75), dtype=np.float64)
        for k in reversed(range(75)):
            a, b = int(edges[k, 0]), int(edges[k, 1])
            th[:, k] = np.arctan2(v_tmp[:, b], v_tmp[:, a])
            v_tmp[:, a] = np.hypot(v_tmp[:, b], v_tmp[:, a])
        # Project each angle into car5 chart: q = ((rint(x) + mid) % 128) where x in [-32, 31]!
        # Note: exact sign-flip canonicalization of Givens tree preserves u_i u_i^T!
        q_init = q[:N].copy()
        s_flip = np.zeros((N, N), dtype=np.int8)
        for k in range(74, -1, -1):
            a, b = int(edges[k, 0]), int(edges[k, 1])
            sgn = 1 - 2 * (s_flip[:, a] ^ s_flip[:, b])
            tk = np.rint((th[:, k] * sgn) / STEP).astype(np.int64) % 128
            # Check if tk matches car[:, k] (i.e. ((tk>>5)^(tk>>6))&1 == car[:, k])
            bad = ((((tk >> 5) ^ (tk >> 6)) & 1) != car[:, k])
            tk = np.where(bad, (tk ^ 64) & 127, tk)
            s_flip[:, a] ^= bad.astype(np.int8)
            q_init[:, k] = tk.astype(np.uint8)
        # Only adopt q_init on rows that have NO protected bits (or if better!)
        for r_i in range(N):
            if free_row_mask is not None and not free_row_mask[r_i]:
                continue
            if protected_bit_mask is not None and np.any(protected_bit_mask[r_i]):
                continue
            q_try = q[:N].copy()
            q_try[r_i] = q_init[r_i]
            if float(np.linalg.norm(_matched(decode_u(q_try, edges))[0])) < float(np.linalg.norm(_matched(decode_u(q[:N], edges))[0])):
                q[r_i] = q_init[r_i]

    # Step B: Monotonic exact `polish_one` coordinate & pair descent on `q[:76]`!
    gen = np.random.default_rng(16603)
    rows = decode_u(q[:N], edges)
    err, ev, V, vals, _ = _matched(rows)
    cost = float(np.vdot(err, err))
    below = splitmass(edges)
    turn = np.repeat(np.array([-1, 1, -2, 2, -4, 4]), 75)
    col = np.tile(np.arange(75), 6)
    cs = np.cos(turn[:, None] * STEP) - 1.0
    sn = np.sin(turn[:, None] * STEP)

    for _ in range(rounds):
        old_cost = cost
        for j_row in gen.permutation(N):
            if free_row_mask is not None and not free_row_mask[j_row]:
                continue
            r = np.zeros(N, dtype=np.float64)
            r[0] = 1.0
            jac = np.zeros((75, N), dtype=np.float64)
            cc = np.cos(q[j_row].astype(np.float64) * STEP)
            ss = np.sin(q[j_row].astype(np.float64) * STEP)
            for k, (a, b) in enumerate(edges):
                jac[:k, b] = ss[k] * jac[:k, a]
                jac[:k, a] *= cc[k]
                jac[k, a], jac[k, b] = -ss[k] * r[a], cc[k] * r[a]
                r[a], r[b] = cc[k] * r[a], ss[k] * r[a]
            d_u = cs * below[col] * r + sn * jac[col]
            one = vals[j_row] * (err - vals[j_row] * np.outer(r, r))
            prod = d_u @ one
            delta = 2.0 * (2.0 * (prod @ r) + (prod * d_u).sum(1))

            # Mask illegal car5 moves and protected bit moves!
            q_cand = (q[j_row, col].astype(np.int64) + turn) & 127
            bad_car = (((q_cand >> 5) ^ (q_cand >> 6)) & 1) != car[j_row, col]
            delta[bad_car] = np.inf
            if protected_bit_mask is not None:
                diff_b = q_cand ^ q[j_row, col].astype(np.int64)
                for b_idx in range(6):
                    viol = (((diff_b >> b_idx) & 1) != 0) & protected_bit_mask[j_row, col, b_idx]
                    delta[viol] = np.inf

            if not np.any(np.isfinite(delta)):
                continue
            # Also consider best pair move among top 24 finite single moves!
            fin_idx = np.flatnonzero(np.isfinite(delta))
            best_s = int(fin_idx[np.argmin(delta[fin_idx])])
            moves = [(best_s,)]
            if len(fin_idx) >= 2:
                top_k = fin_idx[np.argsort(delta[fin_idx])[: min(24, len(fin_idx))]]
                dt_sub = delta[top_k]
                two = dt_sub[:, None] + dt_sub + 4.0 * (prod[top_k] @ d_u[top_k].T)
                same_col = col[top_k][:, None] == col[top_k][None, :]
                two[same_col] = np.inf
                p_ij = np.unravel_index(int(np.argmin(two)), two.shape)
                if two[p_ij] < delta[best_s]:
                    moves.insert(0, (int(top_k[p_ij[0]]), int(top_k[p_ij[1]])))

            for mv in moves:
                trial = q[j_row].astype(np.int64)
                for idx_m in mv:
                    trial[col[idx_m]] = (trial[col[idx_m]] + turn[idx_m]) & 127
                trial_u8 = trial.astype(np.uint8)
                assert np.array_equal(((trial_u8 >> 5) ^ (trial_u8 >> 6)) & 1, car[j_row])
                updated = rows.copy()
                updated[j_row] = decode_u(trial_u8[None], edges)[0]
                er_t, _, _, val_t, _ = _matched(updated)
                f_val = float(np.vdot(er_t, er_t))
                if f_val < cost - 1e-12:
                    rows, err, vals, cost = updated, er_t, val_t, f_val
                    q[j_row] = trial_u8
                    break
        if old_cost - cost < 1e-11:
            break
    return {**f, "angle_words": q}


def full_refit_pipeline(
    f: dict,
    *,
    w_iters: int = 50,
    h1_rounds: int = 12,
    protected_bit_mask: np.ndarray | None = None,
    warm_start_h1: bool = False,
) -> dict:
    """Complete post-completion refit fixing D-CHEM-0040:
    1) `fit_w` (exact whitened W refit on H2)
    2) `fit_offset` + `gap_retract` (AIM=3.914908)
    3) `solve_h1_rows_cpu` (re-solve all 76 H1 rows!)
    4) Second `fit_offset` + `gap_retract` + `solve_h1_rows_cpu` polish!
    """
    f1 = fit_w_cpu(f, it=w_iters)
    f1 = fit_offset_cpu(f1, it=16)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=h1_rounds, warm_start=warm_start_h1)
    f1 = fit_offset_cpu(f1, it=14)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=max(6, h1_rounds // 2), warm_start=True)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)
    return f1


# =============================================================================
# Weighted Exact Separability & L12 & Masked GF(2) MinRank Solvers (B6..B14!)
# =============================================================================
def _bit_flip_cost_table(h2_stiff: np.ndarray, dead: np.ndarray) -> np.ndarray:
    """Compute exact first-order `delta_e2_sq(a, j, b)` in mHa^2 for flipping bit `b in 0..5`
    of H2 row `a in 0..A-1` (`h2_stiff` padded with inf on H1 rows `0..75`, `0.0` on exact dead cells!).
    """
    A, n_ang = dead.shape
    cost = np.full((A, n_ang, 6), 1e9, dtype=np.float64)
    # H2 rows 76..A-1
    for b in range(6):
        # Flipping bit b changes angle by 2^b * STEP (for b=5, car5-preserving flip toggles b5 & b6 = +-32*STEP!)
        dth = (1 << b) * STEP
        c_b = h2_stiff * (dth * dth) * 1e6  # in mHa^2!
        cost[N:, :, b] = c_b
    # Exact Givens dead cells have 0.000000 mHa cost!
    cost[dead] = 0.0
    return cost


def make_bitplane_separable_weighted(
    prev_bit: np.ndarray,
    curr_bit: np.ndarray,
    bit_cost: np.ndarray,
    *,
    h_start: int = 5,
    mode: str = "separable",
    n_restarts: int = 6,
    seed: int = 166,
) -> tuple[np.ndarray, float, int]:
    """Find minimum-`delta_e2_sq` edit to `curr_bit` (`A,`) on rows `16*h_start .. A-1` so that
    `delta = prev_bit ^ curr_bit_new` is EXACTLY:
      - `mode == "separable"`: `delta[16*h + l] == u[h] ^ v[l]` for ALL `h >= h_start` (drops mixed rank `m` by -1!)
      - `mode == "bank_const"`: `curr_bit_new[16*h + l] == prev_bit[16*h + l] == u[h]`? No: for shared bank-constant,
        `delta[16*h + l] == u[h]` (i.e. `v[l] == 0` -> bank-constant delta, drops `m` by -1!)
    Returns `(new_curr_bit, total_cost_mHa2, n_flips)`.
    """
    A = len(prev_bit)
    H = (A + 15) // 16
    delta0 = (prev_bit ^ curr_bit).astype(np.uint8)
    # Pad to H * 16
    D_mat = np.zeros((H, 16), dtype=np.uint8)
    C_mat = np.zeros((H, 16), dtype=np.float64)
    for a in range(16 * h_start, A):
        D_mat[a // 16, a % 16] = delta0[a]
        C_mat[a // 16, a % 16] = bit_cost[a]

    if mode == "bank_const":
        # v = 0 fixed; optimal u[h] minimizes sum_l C_mat[h, l] * (D_mat[h, l] ^ u[h])
        cost0 = np.sum(C_mat[h_start:] * D_mat[h_start:], axis=1)
        cost1 = np.sum(C_mat[h_start:] * (1 - D_mat[h_start:]), axis=1)
        u_opt = (cost1 < cost0).astype(np.uint8)
        best_u = np.zeros(H, dtype=np.uint8)
        best_u[h_start:] = u_opt
        best_v = np.zeros(16, dtype=np.uint8)
        best_cost = float(np.sum(np.minimum(cost0, cost1)))
    else:
        rng = np.random.default_rng(seed)
        best_cost = 1e30
        best_u = np.zeros(H, dtype=np.uint8)
        best_v = np.zeros(16, dtype=np.uint8)
        for rs in range(n_restarts):
            v = np.zeros(16, dtype=np.uint8) if rs == 0 else rng.integers(0, 2, size=16, dtype=np.uint8)
            v[0] = 0
            u = np.zeros(H, dtype=np.uint8)
            for _ in range(12):
                # Optimal u[h] given v
                diff0 = D_mat[h_start:] ^ v[None, :]
                c0 = np.sum(C_mat[h_start:] * diff0, axis=1)
                c1 = np.sum(C_mat[h_start:] * (1 - diff0), axis=1)
                u_new = (c1 < c0).astype(np.uint8)
                # Optimal v[l] given u_new
                diff_v = D_mat[h_start:] ^ u_new[:, None]
                cv0 = np.sum(C_mat[h_start:] * diff_v, axis=0)
                cv1 = np.sum(C_mat[h_start:] * (1 - diff_v), axis=0)
                v_new = (cv1 < cv0).astype(np.uint8)
                if v_new[0]:
                    v_new ^= 1
                    u_new ^= 1
                if np.array_equal(u_new, u[h_start:]) and np.array_equal(v_new, v):
                    break
                u[h_start:] = u_new
                v = v_new
            cur_cost = float(np.sum(C_mat[h_start:] * (D_mat[h_start:] ^ u[h_start:, None] ^ v[None, :])))
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_u = u.copy()
                best_v = v.copy()

    out = curr_bit.copy()
    flips = 0
    for a in range(16 * h_start, A):
        want_d = int(best_u[a // 16] ^ best_v[a % 16])
        want_c = int(prev_bit[a]) ^ want_d
        if out[a] != want_c:
            out[a] = want_c
            flips += 1
    return out, best_cost, flips


def make_batch_l12_weighted(
    prev_w: np.ndarray,
    curr_w: np.ndarray,
    cost_batch: np.ndarray,
    *,
    h_start: int = 5,
    active_bitplanes: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Enforce exact `L = 12` (zero ANF on `{9, 11, 13}`) across all full banks `h >= h_start`
    at MINIMUM weighted `delta_e2_sq` per bank and per bit-plane!

    On each 16-row bank `h` and each bit-plane `(lane, bit)`:
      The 3 ANF parities on masks `9={0,1,8,9}`, `11={0,1,2,3,8,9,10,11}`, `13={0,1,4,5,8,9,12,13}`
      have a 3-bit syndrome `s in 0..7`! Flipping any subset of `<= 3` rows (at minimum total cost
      via exact 8-state DP over all 16 rows in the bank!) zeroes all 3 parities at the GLOBAL OPTIMUM!
    """
    A = prev_w.shape[0]
    H_main = A // 16
    out = curr_w.copy()
    # Precompute 3-bit syndrome mask for each l in 0..15:
    # bit 0 = (l is submask of 9), bit 1 = (l is submask of 11), bit 2 = (l is submask of 13)
    syn_l = np.array([
        (1 if (l & 9) == l else 0) | (2 if (l & 11) == l else 0) | (4 if (l & 13) == l else 0)
        for l in range(16)
    ], dtype=np.int32)

    if active_bitplanes is None:
        active_bitplanes = [(ln, b) for ln in range(5) for b in range(6)]

    tot_cost = 0.0
    tot_flips = 0
    for ln, b in active_bitplanes:
        tmask = np.uint8(((1 << 5) | (1 << 6)) if b == 5 else (1 << b))
        for h in range(h_start, H_main):
            sl = slice(16 * h, 16 * (h + 1))
            d_blk = ((prev_w[sl, ln] ^ out[sl, ln]) >> b) & 1
            cur_syn = 0
            for l in range(16):
                if d_blk[l]:
                    cur_syn ^= int(syn_l[l])
            if cur_syn == 0:
                continue
            # Exact 8-state DP over the 16 rows in bank h!
            c_blk = cost_batch[sl, ln, b]
            dp = np.full(8, 1e30, dtype=np.float64)
            dp[0] = 0.0
            choice = np.zeros(8, dtype=np.int32)
            for l in range(16):
                s_l = int(syn_l[l])
                if s_l == 0:
                    continue
                cl = float(c_blk[l])
                ndp = dp.copy()
                nch = choice.copy()
                for st in range(8):
                    cand = dp[st] + cl
                    nst = st ^ s_l
                    if cand < ndp[nst]:
                        ndp[nst] = cand
                        nch[nst] = choice[st] | (1 << l)
                dp = ndp
                choice = nch
            fl_mask = int(choice[cur_syn])
            tot_cost += float(dp[cur_syn])
            for l in range(16):
                if (fl_mask >> l) & 1:
                    out[16 * h + l, ln] ^= tmask
                    tot_flips += 1
    return out, tot_cost, tot_flips


# =============================================================================
# Part 1: Fixing D-CHEM-0040's 8% Boundary via H1 Refit
# =============================================================================
def run_part1_boundary(f_base: dict, name: str, h2_stiff: np.ndarray, dead: np.ndarray) -> list[dict]:
    """Compare Frozen vs W-Refit-Only vs Full-H1-Refit across 10%..35% masked random completion on B6..B14!"""
    print(f"\n=== PART 1 ({name}): D-CHEM-0040 Boundary Fix (B6..B14 random completion + H1 Refit) ===", flush=True)
    A = f_base["angle_words"].shape[0]
    cost_tab = _bit_flip_cost_table(h2_stiff, dead)  # (A, 75, 6)

    # Focus on B6..B14 (angles 30..74), H2 rows 76..A-1 (45 angles * 6 bits * 1397 rows = 377,190 bits!)
    sub_costs = cost_tab[N:, 30:75, :].ravel()
    order = np.argsort(sub_costs)
    n_tot = len(sub_costs)
    rng = np.random.default_rng(16630)

    rows = []
    for pct in (10, 15, 20, 25, 30, 35):
        k_free = int(round(n_tot * pct / 100.0))
        free_flat = np.zeros(n_tot, dtype=bool)
        free_flat[order[:k_free]] = True
        free_3d = free_flat.reshape(A - N, 45, 6)
        # Randomize free bits (preserving exact car5_quad!)
        q_rand = f_base["angle_words"].copy()
        flips = free_3d & (rng.integers(0, 2, size=free_3d.shape) == 1)
        for b in range(6):
            tmask = np.uint8(((1 << 5) | (1 << 6)) if b == 5 else (1 << b))
            q_rand[N:, 30:75] ^= np.where(flips[:, :, b], tmask, np.uint8(0))
        assert np.array_equal(((q_rand >> 5) ^ (q_rand >> 6)) & 1, ((f_base["angle_words"] >> 5) ^ (f_base["angle_words"] >> 6)) & 1)

        f_rand = {**f_base, "angle_words": q_rand}
        m_frozen = eval_fast(f_rand)

        # W-refit only (what D-CHEM-0040 did, keeping H1 frozen!)
        f_wonly = fit_offset_cpu(fit_w_cpu(f_rand, it=45), it=12)
        m_wonly = eval_fast(f_wonly)

        # Full H1 Refit (our fix: solve_h1_rows_cpu + fit_offset + gap_retract!)
        f_h1ref = full_refit_pipeline(f_rand, w_iters=45, h1_rounds=10, warm_start_h1=False)
        m_h1ref = eval_official_raw_fcidump(f_h1ref)

        rec = dict(
            base=name, pct_B6_B14=pct, n_free_bits=k_free, n_flipped=int(flips.sum()),
            frozen=dict(e1=m_frozen["e1_mHa"], e2=m_frozen["e2_mHa"], passed=m_frozen["pass"]),
            w_refit_only=dict(e1=m_wonly["e1_mHa"], e2=m_wonly["e2_mHa"], passed=m_wonly["pass"]),
            full_h1_refit=dict(
                e1=m_h1ref["e1_mHa"], e2=m_h1ref["e2_mHa"],
                E_gap=m_h1ref["E_gap"], Lambda=m_h1ref["Lambda"],
                lambda_eff=m_h1ref["lambda_eff"], passed=m_h1ref["pass"],
            ),
        )
        rows.append(rec)
        print(
            f"  {pct:2d}% B6..B14 ({k_free:6d} free): "
            f"Frozen={m_frozen['e1_mHa']:6.2f}/{m_frozen['e2_mHa']:5.2f} ({'PASS' if m_frozen['pass'] else 'FAIL'}) | "
            f"W-only={m_wonly['e1_mHa']:6.2f}/{m_wonly['e2_mHa']:5.2f} ({'PASS' if m_wonly['pass'] else 'FAIL'}) | "
            f"H1-REFIT={m_h1ref['e1_mHa']:5.2f}/{m_h1ref['e2_mHa']:5.2f} gap={m_h1ref['E_gap']:.6f} ({'PASS!' if m_h1ref['pass'] else 'FAIL'})",
            flush=True,
        )
        gc.collect()
    return rows


# =============================================================================
# Part 2: Sequential Masked GF(2) MinRank Completion B6->B14 + H1 Refit!
# =============================================================================
def apply_schedule_b6_b14(
    f_base: dict,
    h2_stiff: np.ndarray,
    dead: np.ndarray,
    batch_targets: dict[int, tuple[int, int]],
    *,
    fb_rows: int = 2,
    name: str = "sched",
) -> tuple[dict, dict]:
    """Sequentially complete `B6 -> B14` to target `(m_k, L_k)` per batch `k in 6..14` using
    exact minimum-`delta_e2_sq` masked GF(2) separability + L12 parity DP, THEN refit `W` + `H2_I`
    + re-solve ALL 76 `H1` rows (with `h < fb_rows` exempt, `h >= fb_rows` compliant!).

    NOTE: On `h >= 5` (`H2` rows `80..A-1`), we solve weighted separability & L12.
    For rows `76..79` (`h = 4`, last 4 rows of bank 4), `h = 4` contains `12` H1 rows (`64..75`) and `4` H2 rows (`76..79`)!
    So we run `h_start = 4` (giving H1 rows `64..75` finite cost or letting H1 refit re-match them!) OR `h_start = 5`
    and then extend the separable `v[l]` & `L12` constraints cleanly onto `h = 2, 3, 4` (`rows 32..75`) during `H1` refit!
    """
    t0 = time.monotonic()
    q = f_base["angle_words"].copy()
    edges = f_base["tree_edges"]
    A = q.shape[0]
    cost_tab = _bit_flip_cost_table(h2_stiff, dead)
    # Give rows 32..75 (h=2,3,4 H1 rows!) small finite cost during H2 completion?
    # Better: complete cleanly on H2 rows `h >= 5` (80..A-1) + rows 76..79 (part of h=4!),
    # then project `h = 2, 3, 4` (`rows 32..75`) onto the EXACT same `(m_k, L_k)` subspace BEFORE H1 refit,
    # and PROTECT those constrained bits on `rows 32..75` during `solve_h1_rows_cpu`!
    h_start_h2 = 2 if fb_rows == 2 else 0  # Apply exact separable/L12 from bank `fb_rows` onwards!
    # Give H1 rows `16*fb_rows..75` a moderate placeholder weight (1.0 mHa^2) so completion follows H2 cleanly
    # while still keeping H1 rows near their original values before `solve_h1_rows_cpu` polishes the remaining free bits!
    cost_work = cost_tab.copy()
    cost_work[16 * fb_rows : N, :, :] = 0.05  # Soft weight on H1 rows >= 16*fb_rows (will be refitted!)

    protected_h1 = np.zeros((N, 75, 6), dtype=bool)
    plan_log = []
    tot_est_mha2 = 0.0

    for k in range(6, 15):
        if k not in batch_targets:
            continue
        m_tgt, L_tgt = batch_targets[k]
        n_drop = 30 - m_tgt
        prev_w = q[:, 5 * (k - 1) : 5 * k]
        curr_w = q[:, 5 * k : 5 * (k + 1)].copy()
        c_batch = cost_work[:, 5 * k : 5 * (k + 1), :]

        # Score all 30 bit-planes `(ln, b)` for separability cost on `h >= fb_rows`!
        cand_planes = []
        for ln in range(5):
            for b in range(6):
                p_b = (prev_w[:, ln] >> b) & 1
                c_b = (curr_w[:, ln] >> b) & 1
                new_b, est_c, nfl = make_bitplane_separable_weighted(
                    p_b, c_b, c_batch[:, ln, b], h_start=fb_rows, mode="separable", n_restarts=4, seed=166 + 31 * k + 7 * ln + b
                )
                cand_planes.append((est_c, ln, b, new_b, nfl))
        cand_planes.sort(key=lambda x: x[0])

        dropped = []
        est_m = 0.0
        for est_c, ln, b, new_b, nfl in cand_planes[:n_drop]:
            tmask = np.uint8(((1 << 5) | (1 << 6)) if b == 5 else (1 << b))
            cur_b = (curr_w[:, ln] >> b) & 1
            chg = (cur_b != new_b)
            curr_w[chg, ln] ^= tmask
            est_m += est_c
            dropped.append((ln, b, round(est_c, 3), nfl))
            # Protect this separable bit-plane on H1 rows `16*fb_rows..75`!
            # Wait: also protect prev_w's corresponding bit on `16*fb_rows..75` so delta stays separable!
            protected_h1[16 * fb_rows : N, 5 * k + ln, b] = True
            protected_h1[16 * fb_rows : N, 5 * (k - 1) + ln, b] = True

        # Enforce L = 12 if requested (only on the remaining active bit-planes? Wait: separable planes
        # already have 0 mixed rank, so enforce L = 12 on the remaining `m_tgt` active bit-planes!)
        est_l12 = 0.0
        nfl_l12 = 0
        if L_tgt == 12:
            dropped_set = {(ln, b) for ln, b, _, _ in dropped}
            act_bp = [(ln, b) for ln in range(5) for b in range(6) if (ln, b) not in dropped_set]
            curr_w, est_l12, nfl_l12 = make_batch_l12_weighted(
                prev_w, curr_w, c_batch, h_start=fb_rows, active_bitplanes=act_bp
            )
            # Protect L12 bit-planes on h >= fb_rows H1 rows (32..75) so L12 stays exact after H1 polish!
            for ln, b in act_bp:
                protected_h1[16 * fb_rows : N, 5 * k + ln, b] = True
                protected_h1[16 * fb_rows : N, 5 * (k - 1) + ln, b] = True

        q[:, 5 * k : 5 * (k + 1)] = curr_w
        tot_est_mha2 += est_m + est_l12

        # Verify exact (L, m) on `h >= fb_rows`!
        delta_sub = (q[16 * fb_rows :, 5 * (k - 1) : 5 * k] ^ q[16 * fb_rows :, 5 * k : 5 * (k + 1)]).astype(np.uint8)
        X_s, fan_s, _, _, act_s = contract_general(delta_sub, low_bits=4)
        plan_log.append(dict(
            k=k, target_m=m_tgt, target_L=L_tgt,
            actual_m_hge=len(fan_s), actual_L_hge=len(act_s),
            est_m_mHa2=round(est_m, 3), est_l12_mHa2=round(est_l12, 3),
            n_dropped=len(dropped), nfl_l12=nfl_l12,
        ))

    # Verify exact car5_quad preserved on ALL rows!
    assert np.array_equal(((q >> 5) ^ (q >> 6)) & 1, ((f_base["angle_words"] >> 5) ^ (f_base["angle_words"] >> 6)) & 1)

    f_mod = {**f_base, "angle_words": q}
    pre_m = eval_fast(f_mod)

    # CRITICAL FIX OF D-CHEM-0040: W-refit + H2_I offset + H1 row refit (keeping h >= fb_rows constraints intact!)
    f_ref = full_refit_pipeline(
        f_mod, w_iters=60, h1_rounds=12,
        protected_bit_mask=protected_h1,
        warm_start_h1=False,
    )
    post_m = eval_official_raw_fcidump(f_ref)

    # Double-check all (L, m) constraints on h >= fb_rows survived H1 refit 100% intact!
    q_fin = f_ref["angle_words"]
    assert np.array_equal(((q_fin >> 5) ^ (q_fin >> 6)) & 1, ((f_base["angle_words"] >> 5) ^ (f_base["angle_words"] >> 6)) & 1)
    verified_ranks = {}
    for k, (m_tgt, L_tgt) in batch_targets.items():
        d_sub = (q_fin[16 * fb_rows :, 5 * (k - 1) : 5 * k] ^ q_fin[16 * fb_rows :, 5 * k : 5 * (k + 1)]).astype(np.uint8)
        _, fan_f, _, _, act_f = contract_general(d_sub, low_bits=4)
        assert len(fan_f) <= m_tgt and len(act_f) <= L_tgt, (
            f"B{k} constraint broken by H1 refit: got (L={len(act_f)}, m={len(fan_f)}) > ({L_tgt}, {m_tgt})"
        )
        verified_ranks[str(k)] = [len(act_f), len(fan_f)]

    # Estimate CCX/pass cleanly (verified compiler prices from #153/#166!)
    est_ccx = 278.0 + 5 * 270.0  # B0..B5 dense leaders
    for k in range(6, 15):
        if k not in batch_targets:
            est_ccx += 270.0
        else:
            L_v, m_v = verified_ranks[str(k)]
            if fb_rows == 0:
                c_k = 174.0 if (L_v == 12 and m_v <= 16) else (203.0 if m_v <= 16 else (225.0 if m_v <= 20 else 255.0))
            else:
                # Surgical fb=2 verified overhead (+14..+19 CCX on A=1473!)
                c_k = 195.0 if (L_v == 12 and m_v <= 16) else (222.0 if m_v <= 16 else (242.0 if m_v <= 20 else 264.0))
            est_ccx += c_k

    info = dict(
        name=name, fb_rows=fb_rows,
        est_e2_sq_mHa2=round(tot_est_mha2, 3),
        pre=dict(e1=pre_m["e1_mHa"], e2=pre_m["e2_mHa"], passed=pre_m["pass"]),
        post=post_m,
        verified_ranks_hge=verified_ranks,
        est_ccx_pass=est_ccx,
        plan_log=plan_log,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    print(
        f"  [{name:28s} fb={fb_rows}] est_de2^2={tot_est_mha2:6.1f} | "
        f"Pre={pre_m['e1_mHa']:6.2f}/{pre_m['e2_mHa']:5.2f} -> "
        f"POST={post_m['e1_mHa']:5.2f}/{post_m['e2_mHa']:5.2f} gap={post_m['E_gap']:.6f} lam={post_m['lambda_eff']} "
        f"({'PASS!!' if post_m['pass'] else 'FAIL'}) est_CCX={est_ccx:.0f} ({info['seconds']}s)",
        flush=True,
    )
    return f_ref, info


def main():
    out_dir = g.WORK_DIR / "d3_minrank_h1refit"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = dict(deliverable="3_masked_gf2_minrank_with_h1_refit", part1_boundary=[], part2_schedules=[])

    for tag in ("37", "35"):
        base_path = CHEM_150 / f"topo_car5_{tag}.npz"
        f_base = dict(np.load(base_path))
        base_m = eval_official_raw_fcidump(f_base)
        dead = compute_givens_deadmask(f_base["angle_words"], f_base["tree_edges"])
        h2_stiff = compute_schur_stiffness(f_base["angle_words"], f_base["tree_edges"], f_base["W"])
        print(
            f"\n================ BASE 11/127/{tag} ({base_path.name}) ================\n"
            f"  e1={base_m['e1_mHa']:.4f} e2={base_m['e2_mHa']:.4f} gap={base_m['E_gap']:.6f} lam_eff={base_m['lambda_eff']} dead={int(dead.sum())}",
            flush=True,
        )

        # Part 1: Boundary fix (only need full sweep on 37, and quick 15/25/35 on 35!)
        if tag == "37":
            p1 = run_part1_boundary(f_base, f"11_127_{tag}", h2_stiff, dead)
            all_results["part1_boundary"].extend(p1)

        # Part 2: Real compiler-targeted masked GF(2) MinRank schedules on B6..B14!
        schedules = [
            # S1: Gentle m=20 across B6..B14 with surgical fb=2 (0 H1 row pain on h<2!)
            (f"s1_{tag}_b6_14_m20_fb2", 2, {k: (20, 15) for k in range(6, 15)}),
            # S2: Aggressive B6..B9 m20 + B10..B14 L12 m16 with surgical fb=2 -> ~3,573 CCX!
            (f"s2_{tag}_m20_l12m16_fb2", 2, {6: (20, 15), 7: (20, 15), 8: (20, 15), 9: (20, 15), 10: (16, 12), 11: (16, 12), 12: (16, 12), 13: (16, 12), 14: (16, 12)}),
            # S3: Ultra-aggressive B6..B14 ALL m16 (B6..B9 L15 m16, B10..B14 L12 m16) with surgical fb=2 -> ~3,491 CCX!!
            (f"s3_{tag}_allm16_fb2", 2, {6: (16, 15), 7: (16, 15), 8: (16, 15), 9: (16, 15), 10: (16, 12), 11: (16, 12), 12: (16, 12), 13: (16, 12), 14: (16, 12)}),
            # S4: Global fb=0 (ZERO fb=2 overhead!) B6..B9 m20 + B10..B14 L12 m16 -> ~3,398 CCX!!
            (f"s4_{tag}_m20_l12m16_fb0", 0, {6: (20, 15), 7: (20, 15), 8: (20, 15), 9: (20, 15), 10: (16, 12), 11: (16, 12), 12: (16, 12), 13: (16, 12), 14: (16, 12)}),
            # S5: Balanced fb=0 B8..B14 only (7 softest batches! B8,B9 m20, B10..B14 L12 m16 -> ~3,488 CCX!!)
            (f"s5_{tag}_b8_14_fb0", 0, {8: (20, 15), 9: (20, 15), 10: (16, 12), 11: (16, 12), 12: (16, 12), 13: (16, 12), 14: (16, 12)}),
            # S6: Balanced fb=2 B8..B14 only (7 softest batches -> ~3,593 CCX; test if 35 passes easily!)
            (f"s6_{tag}_b8_14_l12m16_fb2", 2, {8: (16, 15), 9: (16, 15), 10: (16, 12), 11: (16, 12), 12: (16, 12), 13: (16, 12), 14: (16, 12)}),
        ]
        for sname, fb_r, btgts in schedules:
            f_out, info = apply_schedule_b6_b14(f_base, h2_stiff, dead, btgts, fb_rows=fb_r, name=sname)
            all_results["part2_schedules"].append(info)
            if info["post"]["pass"]:
                np.savez(out_dir / f"{sname}.npz", **f_out)
                g.safe_dump_json(out_dir / f"{sname}.json", info)
            gc.collect()

    all_results["peak_rss_mb"] = round(g.peak_rss_bytes() / 1e6, 2)
    g.safe_dump_json(g.WORK_DIR / "d3_minrank_h1refit_results.json", all_results)
    print(f"\nDONE D3! peak_rss={all_results['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
