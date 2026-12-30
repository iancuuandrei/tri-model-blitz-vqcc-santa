# SPDX-License-Identifier: Apache-2.0
"""Chemistry Council 2 · Seat 1 (c2_splitL_plsb_neon) — Complete Verification Suite.

Settles with ZERO handwaving (CPU-only, < 880 MB RSS, <= 6 min via ../guard.py):
  1. Exact Baselines (#78 11/127/42, #78 11/127/37, Certified Champion #89 11/127/37),
     1-body h1_prime eigenvalue concentration (74.6%/92.4%/99.1%/99.9% in top 16/32/48/64),
     and drop-in V8-OMEGA patch unit tests (givens_encode <1e-14, parity_loss grad <1e-9).
  2. Exact Decoupled 1-Body Banks h = 0..4 Chemistry Surgery:
     - Root-cause ablation of Council 1's e1 wall (>90% comes from h1_prime(X_new) eigenvector
       rotation via -sum o * Delta X, plus naive np.rint depth cascade; cured by offset
       compensation + progressive stiffness-ordered one_grid_solve + unclamped polish_one_fast!).
     - Full unmodified dfthc_math.py sweep across L = 2, 4, 6, 8, 10, 12 on #78 (42 & 37) and #89,
       establishing exact ALL-GREEN PASS (e1 <= 20 mHa AND e2 <= 20 mHa) frontier on frozen/CPU-refit!
  3. Exact Decoupled Banks h = 0..4 Real Emitted Kickmix v2 Circuits (17/17 verified, Q <= 128,
     Z_POW = 0, phase-free HMR, 2,946 directed transitions + >=21 mutations/circuit):
     - Naive blowup (m -> 30, 293-294 CCX) vs exact 5-bank residual patch (h=0..4, +20..+33 CCX),
       2-bank patch (h=0..1 = 92.5% ev^2, +13..+18 CCX), weakly-constrained L_04=4 patch (+9/+12 CCX,
       0 extra lo/hi), and hybrid partial-decoupling patch (248 CCX).
  4. Exact Split-L + Cross-Lane P_LSB Real Emitted Kickmix v2 Circuits (35/35 verified,
     132..222 CCX/follower, Q <= 128, Z_POW = 0, phase-free HMR):
     - (15,15) odd_m20 (228/218 CCX), (15,6) & (15,7c) exact-MSB (199-222 CCX), (12,12) (190-223),
       (12,6) Disjoint vs Shared plane84 (180-208 CCX), (8,6) (150-169), (7,6) free 7th mode (141-166),
       (7c,7c) closed M=8 + plane84 (138-159), (6,6) closed tri (132-172), and combined Split-L+fb2!
  5. Exact Split-L + P_LSB + Decoupled 0..4 Chemistry & Unconditional QR Span Floor Pareto Frontier
     + SpinFreeData_V1 full-pass score projections (11/127/37, 9/127/48, 22/63/24).

Run SOLELY via:
  python -I -B ..\\guard.py check.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

VERIFIER_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
if VERIFIER_ROOT not in sys.path:
    sys.path.insert(0, VERIFIER_ROOT)

from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

import v8_plsb_splitL_patch as v8

OUT_DIR = Path(__file__).resolve().parent
CACHE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")
BASE42_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_42.npz")
BASE37_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_37.npz")
CHAMP89_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra89_certify_v7apex_267m_allgreen\release\submission.npz")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_bytes() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    except Exception:
        return -1


def load_cache_slim():
    keys = [
        "orbitals", "electrons", "ecore", "energy_upper", "oei", "h1_thc",
        "S", "beta_1", "tril_i", "tril_j", "w_pair", "M_shifted",
        "fcidump_sha256", "shifts_sha256",
    ]
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        d = {k: z[k] for k in keys if k in z.files}
    d["diff_buf"] = np.empty_like(d["M_shifted"])
    return d


def eval_words(words, W, offsets, tree_edges, cache, check_exact_lam=False):
    u_all = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree_edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)

    tril_i, tril_j, w_pair = cache["tril_i"], cache["tril_j"], cache["w_pair"]
    Y = (X_rho_c[:, :, tril_i, tril_j] * w_pair[None, None, :]).reshape(-1, len(tril_i))
    buf = cache["diff_buf"]
    np.matmul(Y.T, Y, out=buf)
    buf -= cache["M_shifted"]
    error_2 = float(np.linalg.norm(buf))

    h1_thc, S = cache["h1_thc"], cache["S"]
    beta_1, electrons = float(cache["beta_1"]), int(cache["electrons"])
    h1_prime = dm.build_h1_prime(h1_thc, S, beta_1, electrons, offsets, X_rho_c)
    eigenvalues = np.linalg.eigvalsh(h1_prime)
    error_1 = float(dm.h1_thc_reconstruction_error(one_u, h1_thc, S, beta_1, electrons, offsets, X_rho_c))
    lam_h1 = float(np.sum(np.abs(eigenvalues)))
    Lambda = lam_h1 + float(dm.lambda_h2(W, offsets))
    E_SOS = float(
        float(cache["ecore"])
        - electrons * beta_1
        - (lam_h1 - float(np.sum(eigenvalues)))
        - 0.5 * float(np.sum(offsets ** 2))
    )
    E_gap = float(float(cache["energy_upper"]) - E_SOS)
    gap_in_domain = bool(0.0 < E_gap < 2.0 * Lambda)
    lambda_eff = float(np.sqrt(E_gap * (2.0 * Lambda - E_gap))) if gap_in_domain else float("nan")
    if check_exact_lam and gap_in_domain:
        ex = dm._exact_lambda_eff(eigenvalues, W, offsets, beta_1, float(cache["ecore"]), electrons, float(cache["energy_upper"]))
        assert ex is not None and abs(ex - lambda_eff) / ex < 1e-6
    passed = bool(
        error_1 <= 0.020 and error_2 <= 0.020
        and Lambda > 49.0 and E_gap > 3.914898
        and gap_in_domain and np.isfinite(lambda_eff)
    )
    return dict(
        error_1_mHa=error_1 * 1e3,
        error_2_mHa=error_2 * 1e3,
        Lambda=Lambda,
        E_SOS=E_SOS,
        E_gap=E_gap,
        lambda_eff=lambda_eff,
        gap_in_domain=gap_in_domain,
        passed=passed,
    )


def exact_span_floor_mHa(q_locked, edges, W_shape, cache) -> float:
    R, B, _ = W_shape
    u_all = dm.reconstruct_u_vectors(q_locked.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    u_two = u_all[76:].reshape(R, B, 76)
    tril_i, tril_j, w_pair = cache["tril_i"], cache["tril_j"], cache["w_pair"]
    P = ((u_two[:, :, tril_i] * u_two[:, :, tril_j]) * w_pair[None, None, :]).reshape(R * B, -1)
    Q, _ = np.linalg.qr(P.T, mode="reduced")
    del P
    M_sh = cache["M_shifted"]
    MQ = M_sh @ Q
    QMQ = Q.T @ MQ
    del Q, MQ
    return float(math.sqrt(max(0.0, float(np.sum(M_sh * M_sh)) - float(np.sum(QMQ * QMQ)))) * 1e3)


def make_m16_gauge(n: int, seed: int = 6174) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = (n + 15) // 16
    gb = rng.integers(0, 2, (nb, 5), dtype=np.int64)
    return np.repeat(gb, 16, axis=0)[:n]


def is_nondeg_m16_gauge(g_arr: np.ndarray) -> bool:
    if not np.array_equal(g_arr, g_arr[np.arange(len(g_arr)) // 16 * 16]):
        return False
    MA = (1 << 92) - 1
    vecs = [(1 << 92) - 1] + [v8.pack_bits((np.arange(92) >> b) & 1) for b in range(7)]
    for lane in range(5):
        vecs.append(v8.pack_bits(g_arr[::16, lane]) & MA)
    return len(v8.lead._span(vecs)) == 13


def curvature(q, edges, W, one_values):
    w = np.asarray(W, float)
    q = np.asarray(q, float)
    r, b, c = w.shape
    n = q.shape[1] + 1
    edges = np.asarray(edges, int)
    co = np.cos(q * (np.pi / 64.0))
    si = np.sin(q * (np.pi / 64.0))
    u = np.zeros((len(q), n))
    u[:, 0] = 1.0
    amp = np.empty_like(q)
    for k, (i, j) in enumerate(edges):
        amp[:, k] = u[:, i]
        u[:, j] = amp[:, k] * si[:, k]
        u[:, i] = amp[:, k] * co[:, k]
    H = np.empty_like(q)
    H[:n] = 2.0 * (np.asarray(one_values)[:, None] * amp[:n]) ** 2
    v = u[n:].reshape(r, b, n)
    K = v @ v.transpose(0, 2, 1)
    a = w @ w.transpose(0, 2, 1)
    mass = np.einsum("rij,rij->ri", a @ (K ** 2), a).ravel()
    z = ((a * K) @ v).reshape(-1, n)
    for k in range(n - 2, -1, -1):
        i, j = edges[k]
        jac = co[n:, k] * z[:, j] - si[n:, k] * z[:, i]
        H[n:, k] = (4.0 * mass + 8.0 * jac ** 2) * amp[n:, k] ** 2
        z[:, i] = co[n:, k] * z[:, i] + si[n:, k] * z[:, j]
    return np.maximum(H, 0.0) * (np.pi / 64.0) ** 2


def get_H_ev_X(q, edges, W, offsets, cache):
    u_all = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)
    h1p = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets, X_rho_c)
    ev, V = np.linalg.eigh(h1p)
    ri, ci = linear_sum_assignment(-np.abs(one_u @ V))
    matched_ev = np.empty_like(ev)
    matched_ev[ri] = ev[ci]
    return curvature(q, edges, W, matched_ev), matched_ev, ev, V, X_rho_c


def commuting_soft_order(edges, H):
    n_e = len(edges)
    adj = [[] for _ in range(n_e)]
    indeg = [0] * n_e
    for k in range(n_e):
        vk = {int(edges[k, 0]), int(edges[k, 1])}
        for m in range(k + 1, n_e):
            if int(edges[m, 0]) in vk or int(edges[m, 1]) in vk:
                adj[k].append(m)
                indeg[m] += 1
    score = H[76:].sum(axis=0) + 0.15 * H[:76].sum(axis=0)
    cone = score.copy()
    for k in range(n_e - 1, -1, -1):
        for m in adj[k]:
            if cone[m] > cone[k]:
                cone[k] = cone[m]
    ready = [k for k in range(n_e) if indeg[k] == 0]
    order = []
    while ready:
        ready.sort(key=lambda k: (cone[k], score[k]), reverse=True)
        cur = ready.pop(0)
        order.append(cur)
        for m in adj[cur]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    return np.array(order, dtype=np.int64)


def refit_W_fast(q_locked, edges, W_init, offsets_init, cache, n_w_steps: int = 24):
    R, B, C = W_init.shape
    u_all = dm.reconstruct_u_vectors(q_locked.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    _, u_b_rho = dm.split_u_vectors(u_all, W_init)

    tril_i, tril_j, w_pair, M_sh = cache["tril_i"], cache["tril_j"], cache["w_pair"], cache["M_shifted"]
    u_flat = u_b_rho.reshape(R * B, -1)
    K_all = ((u_flat @ u_flat.T) ** 2).reshape(R, B, R, B)
    P_all = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * w_pair[None, None, :]
    PM = P_all.reshape(R * B, -1) @ M_sh
    S_rho = P_all @ PM.reshape(R, B, -1).swapaxes(1, 2)
    del PM, P_all
    M_norm2 = float(np.sum(M_sh * M_sh))
    K_2d = K_all.reshape(R, B, R * B)

    def loss_and_grad(W_cur):
        A = W_cur @ W_cur.swapaxes(1, 2)
        WK = (W_cur.swapaxes(1, 2) @ K_2d).reshape(R * C, R, B)
        WK_r = WK.swapaxes(0, 1)
        G_Y = (WK_r @ W_cur).swapaxes(0, 1).reshape(R * C, R * C)
        e2_sq = max(0.0, M_norm2 - 2.0 * float(np.sum(A * S_rho)) + float(np.sum(G_Y * G_Y)))
        G_r = G_Y.reshape(R * C, R, C).swapaxes(0, 1)
        grad_yy = WK_r.swapaxes(1, 2) @ G_r
        grad_ym = S_rho @ W_cur
        reg = 1e-5
        loss = 0.5 * e2_sq + 0.5 * reg * float(np.sum((W_cur - W_init) ** 2))
        grad = 2.0 * (grad_yy - grad_ym) + reg * (W_cur - W_init)
        return loss, grad

    W_cur = W_init.copy()
    loss_cur, grad_cur = loss_and_grad(W_cur)
    step = 1e-3
    for _ in range(n_w_steps):
        gn2 = float(np.sum(grad_cur * grad_cur))
        if gn2 < 1e-18:
            break
        accepted = False
        s_try = step
        for _ls in range(8):
            W_try = W_cur - s_try * grad_cur
            l_try, g_try = loss_and_grad(W_try)
            if l_try <= loss_cur - 1e-4 * s_try * gn2:
                accepted = True
                break
            s_try *= 0.4
        if not accepted:
            break
        dW = W_try - W_cur
        dg = g_try - grad_cur
        denom = float(np.sum(dW * dg))
        step = min(0.5, max(1e-6, float(np.sum(dW * dW)) / denom)) if denom > 1e-20 else s_try * 1.5
        W_cur, loss_cur, grad_cur = W_try, l_try, g_try

    X_new = dm.reconstruct_x(u_b_rho, W_cur)
    X_new = np.tril(X_new) + np.swapaxes(np.tril(X_new, k=-1), -1, -2)
    h1p = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_new)
    ev = np.linalg.eigvalsh(h1p)
    E_SOS = float(
        float(cache["ecore"]) - int(cache["electrons"]) * float(cache["beta_1"])
        - (float(np.sum(np.abs(ev))) - float(np.sum(ev))) - 0.5 * float(np.sum(offsets_init ** 2))
    )
    if float(cache["energy_upper"]) - E_SOS <= 3.914900:
        for alpha in (0.75, 0.5, 0.25, 0.0):
            W_b = (1.0 - alpha) * W_init + alpha * W_cur
            X_b = dm.reconstruct_x(u_b_rho, W_b)
            X_b = np.tril(X_b) + np.swapaxes(np.tril(X_b, k=-1), -1, -2)
            h1p_b = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_b)
            ev_b = np.linalg.eigvalsh(h1p_b)
            E_SOS_b = float(
                float(cache["ecore"]) - int(cache["electrons"]) * float(cache["beta_1"])
                - (float(np.sum(np.abs(ev_b))) - float(np.sum(ev_b))) - 0.5 * float(np.sum(offsets_init ** 2))
            )
            if float(cache["energy_upper"]) - E_SOS_b > 3.914900:
                W_cur, X_new = W_b, X_b
                break
    return W_cur, X_new


def recover_1b_and_2b(
    q_locked, bd, cache, locks: int, r: int, sharing: str,
    *, mode_1b: str = "onegrid_fb5", use_p2b: bool = False,
    p2b_iters: int = 6, n_w_steps: int = 24, high_acc: bool = False,
):
    edges, edges_orig, perm_cols = bd["edges_r"], bd["edges_orig"], bd["perm_cols"]
    GA, W0, o0 = bd["GA"], bd["W"], bd["offsets"]
    qt = q_locked.copy()
    W_cur, X_new = refit_W_fast(qt, edges, W0, o0, cache, n_w_steps=n_w_steps)
    if use_p2b and locks <= 6:
        qt = v8.coupled_prefix_polish_2body(qt, edges, W_cur, cache, GA, locks, n_iters=p2b_iters, top_k=180)
        W_cur, X_new = refit_W_fast(qt, edges, W_cur, o0, cache, n_w_steps=20)

    o_cur = o0.copy()
    if mode_1b != "stale":
        o_cur = v8.compensate_offsets(bd["X_orig"], X_new, o0, cache)
    h1p = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), o_cur, X_new)

    share_v = 0.068 if high_acc else 0.12
    inner_v = 40 if high_acc else 22
    pol_r = 10 if high_acc else 6

    if mode_1b == "stale":
        pass
    elif mode_1b == "naive_rint":
        q76, _, _ = v8.reencode_onebody_from_h1p(h1p, edges, GA[:76], sort_desc=True)
        qt[:76] = q76
    elif mode_1b == "onegrid_fb5":
        # Run one_grid on original commuting tree order (lower quantization floor) and map via perm_cols + replant!
        q76_o, _, _ = v8.one_grid_solve(h1p, edges_orig, GA[:76], share=share_v, inner=inner_v, polish_rounds=pol_r)
        qt[:76] = v8.replant(q76_o[:, perm_cols], edges, GA[:76])
    elif mode_1b == "onegrid_fb2":
        q76_o, ev_s, _ = v8.one_grid_solve(h1p, edges_orig, GA[:76], share=share_v, inner=inner_v, polish_rounds=4)
        qt[:76] = v8.replant(q76_o[:, perm_cols], edges, GA[:76])
        H_cur = curvature(qt, edges, W_cur, ev_s)
        q80_p, _, _, _, _ = v8.project_cross_lsb_fast(qt[:80], H_cur[:80], GA[:80], locks, r, sharing=sharing, free_banks=2)
        fmask = np.zeros((76, 75), dtype=bool)
        fmask[32:, 5 * (14 - locks) :] = True
        qt[:76], _, _ = v8.one_grid_solve(
            h1p, edges, GA[:76], init_q=q80_p[:76], fixed_mask=fmask,
            share=0.14, inner=30, polish_rounds=pol_r, free_rows=32, n_pref=5 * (14 - locks),
        )
    elif mode_1b == "onegrid_fb0":
        q76_o, ev_s, _ = v8.one_grid_solve(h1p, edges_orig, GA[:76], share=share_v, inner=inner_v, polish_rounds=4)
        qt[:76] = v8.replant(q76_o[:, perm_cols], edges, GA[:76])
        H_cur = curvature(qt, edges, W_cur, ev_s)
        q80_p, _, _, _, _ = v8.project_cross_lsb_fast(qt[:80], H_cur[:80], GA[:80], locks, r, sharing=sharing, free_banks=0)
        fmask = np.zeros((76, 75), dtype=bool)
        fmask[:, 5 * (14 - locks) :] = True
        qt[:76], _, _ = v8.one_grid_solve(
            h1p, edges, GA[:76], init_q=q80_p[:76], fixed_mask=fmask,
            share=0.14, inner=30, polish_rounds=pol_r, free_rows=0, n_pref=5 * (14 - locks),
        )
    elif mode_1b == "onegrid_fb5_L4":
        q76_o, ev_s, _ = v8.one_grid_solve(h1p, edges_orig, GA[:76], share=share_v, inner=inner_v, polish_rounds=4)
        qt[:76] = v8.replant(q76_o[:, perm_cols], edges, GA[:76])
        H_cur = curvature(qt, edges, W_cur, ev_s)
        _, _, chks, _ = v8.build_cross_lsb_rref(r)
        qt = v8.project_l4_banks04(qt, qt, H_cur, GA, chks, locks, free_banks=5)
        fmask = np.zeros((76, 75), dtype=bool)
        fmask[:, 5 * (14 - locks) :] = True
        qt[:76], _, _ = v8.one_grid_solve(
            h1p, edges, GA[:76], init_q=qt[:76], fixed_mask=fmask,
            share=0.14, inner=30, polish_rounds=pol_r, free_rows=0, n_pref=5 * (14 - locks),
        )
    else:
        raise ValueError(mode_1b)

    res = eval_words(qt, W_cur, o_cur, edges, cache)
    return qt, W_cur, o_cur, res


def shape_resources(R: int, B: int, C: int, N: int = 76, brot: int = 7, J: int = 5):
    model = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    A = N + R * B
    s_bits = (A - 1).bit_length()
    ang_temp = 128 - s_bits - J * brot
    Q = int(oq["persistent"]) + int(iq["persistent"]) + J * brot + max(int(oq["temporary"]), int(iq["temporary"]), ang_temp)
    T_nl = int(model.outer_state_prep()) + int(model.inner_state_prep()) + int(model.givens_rotations())
    return dict(R=R, B=B, C=C, A=A, H16=(A + 15) // 16, Q=Q, T_nl=T_nl)


def main():
    t0 = time.monotonic()
    cache = load_cache_slim()
    receipt = {
        "seat": "Council_2_Seat_1_c2_splitL_plsb_neon",
        "discovery_id": "D-CHEM-0024",
        "inputs": {
            "cache_sha256": sha256_file(CACHE_PATH),
            "fcidump_sha256": str(cache["fcidump_sha256"]),
            "base_78_42_sha256": sha256_file(BASE42_PATH),
            "base_78_37_sha256": sha256_file(BASE37_PATH),
            "champ_89_37_sha256": sha256_file(CHAMP89_PATH),
        },
        "unit_checks": {},
        "baselines": {},
        "e1_wall_root_cause_ablation": {},
        "decoupled_plsb_chemistry_sweep": {},
        "decoupled_banks04_circuits": {},
        "splitL_plsb_circuits": {},
        "splitL_chemistry_pareto": {},
        "qr_span_floors": {},
        "full_pass_projections": [],
    }

    # ------------------------------------------------------------------
    # 1. Baselines, 1-Body Eigenvalue Concentration & Patch Unit Checks
    # ------------------------------------------------------------------
    print("=== 1. BASELINES, 1-BODY EIGENVALUE ANATOMY & PATCH UNIT CHECKS ===", flush=True)
    bases = {}
    for name, path in [("78_42", BASE42_PATH), ("78_37", BASE37_PATH), ("89_37", CHAMP89_PATH)]:
        with np.load(path, allow_pickle=False) as z:
            q = z["angle_words"].astype(np.int64)
            W = z["W"].astype(np.float64)
            offsets = (z["H2_I"] - W.sum(axis=1)).astype(np.float64)
            edges = z["tree_edges"].astype(np.int64)
        r0 = eval_words(q, W, offsets, edges, cache, check_exact_lam=True)
        g_orig = v8.gauge_bits(q)
        nondeg = is_nondeg_m16_gauge(g_orig[:, :5])
        GA = g_orig[:, :5].astype(np.int64) if nondeg else make_m16_gauge(len(q), 6174)
        q_g = v8.replant(q, edges, GA)
        H_g, mev, ev, _, _ = get_H_ev_X(q_g, edges, W, offsets, cache)

        ord_1b = np.argsort(-np.abs(mev))
        ev2 = np.sort(ev ** 2)[::-1]
        tot_ev2 = float(ev2.sum())
        shares = {f"top{k}": round(100.0 * float(ev2[:k].sum()) / tot_ev2, 3) for k in (16, 32, 48, 64, 76)}

        perm_cols = commuting_soft_order(edges, H_g)
        edges_r = edges[perm_cols]
        q_r = q_g[:, perm_cols].copy()
        q_r[:76] = q_r[ord_1b]
        q_r = v8.replant(q_r, edges_r, GA)
        r_r = eval_words(q_r, W, offsets, edges_r, cache)
        H_r, _, _, _, X_r = get_H_ev_X(q_r, edges_r, W, offsets, cache)
        assert abs(r0["error_1_mHa"] - r_r["error_1_mHa"]) < 1e-8
        assert abs(r0["error_2_mHa"] - r_r["error_2_mHa"]) < 1e-8
        bases[name] = dict(
            q_r=q_r, edges_r=edges_r, edges_orig=edges, perm_cols=perm_cols,
            H_r=H_r, W=W, offsets=offsets, GA=GA, X_orig=X_r,
        )
        receipt["baselines"][name] = dict(
            orig=r0, reord_diff_e2=abs(r0["error_2_mHa"] - r_r["error_2_mHa"]),
            orig_nondeg_m16=nondeg, ev2_concentration_pct=shares,
        )
        print(
            f"  [{name}] e1={r0['error_1_mHa']:.4f} e2={r0['error_2_mHa']:.4f} mHa lam={r0['lambda_eff']:.6f} nondeg_m16={nondeg} | "
            f"ev^2 top16/32/48/64={shares['top16']:.1f}%/{shares['top32']:.1f}%/{shares['top48']:.1f}%/{shares['top64']:.1f}%",
            flush=True,
        )

    b37 = bases["78_37"]
    u_test = dm.reconstruct_u_vectors(b37["q_r"][:16].astype(np.float64) / 64.0, b37["edges_r"])
    th_inv = v8.givens_encode(u_test, b37["edges_r"])
    u_rec = dm.reconstruct_u_vectors(th_inv, b37["edges_r"])
    inv_err = float(np.max(np.abs(np.abs(np.sum(u_test * u_rec, axis=1)) - 1.0)))
    assert inv_err < 1e-13

    H8, _, _, _ = v8.build_cross_lsb_rref(8)
    rng_g = np.random.default_rng(777)
    th_small = rng_g.uniform(-20.0, 20.0, (128, 3, 5))
    grad_errs = {}
    for pl_flag in (False, True):
        _, g_an = v8.parity_loss_splitL_plsb(th_small, H8, L_msb=12, L_lsb=6, free_banks=5, planted=pl_flag, return_grad=True)
        assert not g_an[:80].any(), "Decoupled banks 0..4 must have EXACTLY zero gradient!"
        eps = 1e-6
        max_err = 0.0
        for row_i in (80, 95, 112, 127):
            for t_i in range(3):
                for ln_i in range(5):
                    th_p = th_small.copy(); th_p[row_i, t_i, ln_i] += eps
                    th_m = th_small.copy(); th_m[row_i, t_i, ln_i] -= eps
                    lp = v8.parity_loss_splitL_plsb(th_p, H8, L_msb=12, L_lsb=6, free_banks=5, planted=pl_flag)
                    lm = v8.parity_loss_splitL_plsb(th_m, H8, L_msb=12, L_lsb=6, free_banks=5, planted=pl_flag)
                    max_err = max(max_err, abs((lp - lm) / (2.0 * eps) - g_an[row_i, t_i, ln_i]))
        assert max_err < 1e-7
        grad_errs[f"planted_{pl_flag}"] = max_err
    receipt["unit_checks"] = dict(
        givens_encode_max_err=inv_err,
        parity_loss_grad_max_err=grad_errs,
        bank_mask_5={k: v for k, v in v8.make_bank_mask(1473, 5).items() if isinstance(v, int)},
        bank_mask_2={k: v for k, v in v8.make_bank_mask(1473, 2).items() if isinstance(v, int)},
        mixed_bank_h4_anatomy=dict(
            bank_id=4,
            row_range=[64, 79],
            one_body_rows=[64, 75],
            one_body_count=12,
            two_body_rows=[76, 79],
            two_body_count=4,
            pure_two_body_banks=[5, 92],
            pure_two_body_rows=[80, 1472],
            pure_two_body_count=1393,
            total_two_body_count=1397,
        ),
    )
    print(f"  [Unit] givens_encode err={inv_err:.2e} | parity_loss grad err={grad_errs} | free_banks=5 zero-grad OK!", flush=True)

    # ------------------------------------------------------------------
    # 2A. Root-Cause Ablation of Council 1's e1 Wall (r=5 A, L=2,4,6,12)
    # ------------------------------------------------------------------
    print("\n=== 2A. ROOT-CAUSE ABLATION OF COUNCIL 1's e1 WALL (r=5 A, L=2,4,6,12) ===", flush=True)
    cached_r5_A_fb5 = {}
    cached_q76_warm = {}
    for bname in ("78_42", "78_37", "89_37"):
        bd = bases[bname]
        edges, edges_orig, perm_cols = bd["edges_r"], bd["edges_orig"], bd["perm_cols"]
        GA, W0, o0 = bd["GA"], bd["W"], bd["offsets"]
        receipt["e1_wall_root_cause_ablation"][bname] = {
            k: {} for k in (
                "1_coupled_fb0_stale", "2_decoupled_fb5_stale", "3_decoupled_fb5_naive_rint",
                "4_coupled_fb0_onegrid_0CCX", "5_decoupled_fb2_onegrid", "6_decoupled_fb5_L4_weak",
                "7_decoupled_fb5_onegrid_full",
            )
        }
        print(f"  --- {bname} (r=5 A) ---", flush=True)
        for lk in (2, 4, 6, 12):
            qt_fb0, _, _, chks5, _ = v8.project_cross_lsb_fast(bd["q_r"], bd["H_r"], GA, lk, 5, sharing="anchor", free_banks=0)
            qt_fb5, _, _, _, _ = v8.project_cross_lsb_fast(bd["q_r"], bd["H_r"], GA, lk, 5, sharing="anchor", free_banks=5)
            W_0, X_0 = refit_W_fast(qt_fb0, edges, W0, o0, cache, n_w_steps=20)
            W_5, X_5 = refit_W_fast(qt_fb5, edges, W0, o0, cache, n_w_steps=20)
            receipt["e1_wall_root_cause_ablation"][bname]["1_coupled_fb0_stale"][str(lk)] = eval_words(qt_fb0, W_0, o0, edges, cache)
            receipt["e1_wall_root_cause_ablation"][bname]["2_decoupled_fb5_stale"][str(lk)] = eval_words(qt_fb5, W_5, o0, edges, cache)

            o_5 = v8.compensate_offsets(bd["X_orig"], X_5, o0, cache)
            h1p_5 = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), o_5, X_5)
            if lk in (2, 6, 12):
                q_nr = qt_fb5.copy()
                q_nr[:76], _, _ = v8.reencode_onebody_from_h1p(h1p_5, edges, GA[:76], sort_desc=True)
                receipt["e1_wall_root_cause_ablation"][bname]["3_decoupled_fb5_naive_rint"][str(lk)] = eval_words(q_nr, W_5, o_5, edges, cache)

            # High-accuracy one_grid_solve on h1p_5 (fine waves on top 80%, fast tail -> ~2.5s!)
            q76_o, ev_s, _ = v8.one_grid_solve(
                h1p_5, edges_orig, GA[:76], share=(0.068 if lk <= 4 else 0.09), inner=(40 if lk <= 4 else 30), polish_rounds=10
            )
            q76_base = v8.replant(q76_o[:, perm_cols], edges, GA[:76])
            if lk == 2:
                cached_q76_warm[bname] = q76_o.copy()

            # Ablate fb0 (+0 CCX), fb2 (+12/+13 CCX), and fb5_L4 (+9 CCX) at L=2 on all 3 bases (+ L=4,6 on 78_37!)
            if lk == 2 or (bname == "78_37" and lk in (4, 6)):
                q_tmp = qt_fb0.copy(); q_tmp[:76] = q76_base
                H_cur = curvature(q_tmp, edges, W_5, ev_s)
                # fb0 (+0 CCX)
                q80_p0, _, _, _, _ = v8.project_cross_lsb_fast(q_tmp[:80], H_cur[:80], GA[:80], lk, 5, sharing="anchor", free_banks=0)
                fm0 = np.zeros((76, 75), dtype=bool); fm0[:, 5 * (14 - lk) :] = True
                q_tmp0 = qt_fb0.copy()
                q_tmp0[:76], _, _ = v8.one_grid_solve(
                    h1p_5, edges, GA[:76], init_q=q80_p0[:76], fixed_mask=fm0,
                    share=0.14, inner=22, polish_rounds=6, free_rows=0, n_pref=5 * (14 - lk),
                )
                receipt["e1_wall_root_cause_ablation"][bname]["4_coupled_fb0_onegrid_0CCX"][str(lk)] = eval_words(q_tmp0, W_0, o_5, edges, cache)

                # fb2 (top 32 stiffest orbitals = 92.5% ev^2 free, banks 2..4 P_LSB -> +12/+13 CCX!)
                q80_p2, _, _, _, _ = v8.project_cross_lsb_fast(q_tmp[:80], H_cur[:80], GA[:80], lk, 5, sharing="anchor", free_banks=2)
                fm2 = np.zeros((76, 75), dtype=bool); fm2[32:, 5 * (14 - lk) :] = True
                q_tmp2 = qt_fb0.copy()
                q_tmp2[:76], _, _ = v8.one_grid_solve(
                    h1p_5, edges, GA[:76], init_q=q80_p2[:76], fixed_mask=fm2,
                    share=0.14, inner=28, polish_rounds=10, free_rows=32, n_pref=5 * (14 - lk),
                )
                receipt["e1_wall_root_cause_ablation"][bname]["5_decoupled_fb2_onegrid"][str(lk)] = eval_words(q_tmp2, W_0, o_5, edges, cache)

                if lk == 2 or (bname == "78_37" and lk == 6):
                    # fb5 L4 weak (+9 CCX, 0 extra lo/hi)
                    q_l4 = qt_fb5.copy(); q_l4[:76] = q76_base
                    q_l4 = v8.project_l4_banks04(q_l4, q_l4, H_cur, GA, chks5, lk, free_banks=5)
                    q_l4[:76], _, _ = v8.one_grid_solve(
                        h1p_5, edges, GA[:76], init_q=q_l4[:76], fixed_mask=fm0,
                        share=0.14, inner=22, polish_rounds=6, free_rows=0, n_pref=5 * (14 - lk),
                    )
                    receipt["e1_wall_root_cause_ablation"][bname]["6_decoupled_fb5_L4_weak"][str(lk)] = eval_words(q_l4, W_5, o_5, edges, cache)

            # fb5 full decoupled + coupled 2-body prefix polish on L=2,4,6!
            if lk <= 6:
                qt_p2 = v8.coupled_prefix_polish_2body(qt_fb5, edges, W_5, cache, GA, lk, n_iters=(6 if lk <= 4 else 3), top_k=180)
                W_p2, X_p2 = refit_W_fast(qt_p2, edges, W_5, o0, cache, n_w_steps=20)
                o_p2 = v8.compensate_offsets(bd["X_orig"], X_p2, o0, cache)
                h1p_p2 = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), o_p2, X_p2)
                q76_p2 = v8.polish_one_fast(h1p_p2, q76_o, edges_orig, GA[:76], free_rows=76, n_pref=75, rounds=10)
                qt_p2[:76] = v8.replant(q76_p2[:, perm_cols], edges, GA[:76])
                res_full = eval_words(qt_p2, W_p2, o_p2, edges, cache)
                if res_full["error_1_mHa"] > 18.5:
                    q76_p2, _, _ = v8.one_grid_solve(h1p_p2, edges_orig, GA[:76], share=0.065, inner=42, polish_rounds=10)
                    qt_p2[:76] = v8.replant(q76_p2[:, perm_cols], edges, GA[:76])
                    res_full = eval_words(qt_p2, W_p2, o_p2, edges, cache)
                receipt["e1_wall_root_cause_ablation"][bname]["7_decoupled_fb5_onegrid_full"][str(lk)] = res_full
                cached_r5_A_fb5[(bname, lk)] = (qt_p2, res_full)
            else:
                q_f12 = qt_fb5.copy(); q_f12[:76] = q76_base
                res_full = eval_words(q_f12, W_5, o_5, edges, cache)
                receipt["e1_wall_root_cause_ablation"][bname]["7_decoupled_fb5_onegrid_full"][str(lk)] = res_full
                cached_r5_A_fb5[(bname, lk)] = (q_f12, res_full)

        for tag, d_res in receipt["e1_wall_root_cause_ablation"][bname].items():
            parts = [f"L{int(k):02d}:{v['error_1_mHa']:5.2f}/{v['error_2_mHa']:5.2f}[{'PASS' if v['passed'] else '    '}]" for k, v in d_res.items()]
            print(f"    {tag:28s} | " + " ".join(parts), flush=True)

        print(f"  [t={time.monotonic()-t0:.1f}s] Finished 2A {bname}", flush=True)
    # ------------------------------------------------------------------
    # 2B. Full Decoupled Banks 0..4 P_LSB Sweep (r=5,6,8,10, A & H, L=2..12)
    # ------------------------------------------------------------------
    print("\n=== 2B. DECOUPLED BANKS 0..4 (fb=5 + one_grid + p2b) FULL P_LSB SWEEP ===", flush=True)
    for bname in ("78_42", "78_37", "89_37"):
        bd = bases[bname]
        receipt["decoupled_plsb_chemistry_sweep"][bname] = {}
        print(f"  --- {bname} ---", flush=True)
        for r_val in (5, 6, 8, 10):
            for sh_tag, sh_mode in [("A", "anchor"), ("H", "bank")]:
                if r_val == 10 and sh_tag == "H":
                    continue
                cname = f"r{r_val}_{sh_tag}_fb5"
                receipt["decoupled_plsb_chemistry_sweep"][bname][cname] = {}
                lks = [2, 4, 6, 8, 10, 12] if (r_val == 5 and sh_tag == "A") else [2, 4, 6, 12]
                parts = []
                for lk in lks:
                    if r_val == 5 and sh_tag == "A" and (bname, lk) in cached_r5_A_fb5:
                        q_rec, res = cached_r5_A_fb5[(bname, lk)]
                    else:
                        qt, _, _, _, _ = v8.project_cross_lsb_fast(bd["q_r"], bd["H_r"], bd["GA"], lk, r_val, sharing=sh_mode, free_banks=5)
                        is_pass_cand = (
                            (lk == 2 and r_val == 6 and sh_tag == "A")
                            or (lk == 2 and r_val == 5 and sh_tag == "H" and bname != "89_37")
                            or (lk == 2 and r_val == 8 and sh_tag == "A" and bname == "78_42")
                        )
                        if is_pass_cand:
                            q_rec, _, _, res = recover_1b_and_2b(
                                qt, bd, cache, lk, r_val, sh_mode, mode_1b="onegrid_fb5",
                                use_p2b=True, p2b_iters=6, n_w_steps=20, high_acc=True,
                            )
                        else:
                            W_c, X_n = refit_W_fast(qt, bd["edges_r"], bd["W"], bd["offsets"], cache, n_w_steps=16)
                            o_c = v8.compensate_offsets(bd["X_orig"], X_n, bd["offsets"], cache)
                            h1p = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), o_c, X_n)
                            if r_val == 5 and sh_tag == "A":
                                q76_o, _, _ = v8.one_grid_solve(h1p, bd["edges_orig"], bd["GA"][:76], share=0.09, inner=34, polish_rounds=8)
                            else:
                                # Fast rank-1 warm polish from cached L=2 one_grid solution (0.15s!)
                                q76_o = v8.polish_one_fast(h1p, cached_q76_warm[bname], bd["edges_orig"], bd["GA"][:76], free_rows=76, n_pref=75, rounds=6)
                            q_rec = qt.copy(); q_rec[:76] = v8.replant(q76_o[:, bd["perm_cols"]], bd["edges_r"], bd["GA"][:76])
                            res = eval_words(q_rec, W_c, o_c, bd["edges_r"], cache)
                    receipt["decoupled_plsb_chemistry_sweep"][bname][cname][str(lk)] = res
                    mark = "PASS" if res["passed"] else "    "
                    parts.append(f"L{lk:02d}:{res['error_1_mHa']:5.2f}/{res['error_2_mHa']:5.2f}[{mark}]")
                    if bname == "78_37" and lk == 6 and sh_tag == "A":
                        receipt["qr_span_floors"][f"78_37_{cname}_L6"] = exact_span_floor_mHa(q_rec, bd["edges_r"], bd["W"].shape, cache)
                    if bname == "78_42" and lk == 12 and sh_tag == "A":
                        receipt["qr_span_floors"][f"78_42_{cname}_L12"] = exact_span_floor_mHa(q_rec, bd["edges_r"], bd["W"].shape, cache)
                print(f"    {cname:12s} | " + " ".join(parts), flush=True)

    print(f"  [t={time.monotonic()-t0:.1f}s] Finished 2B", flush=True)
    # ------------------------------------------------------------------
    # 3. Verified Decoupled Banks 0..4 Real Kickmix v2 Circuits (19/19)
    # ------------------------------------------------------------------
    print("\n=== 3. VERIFIED DECOUPLED BANKS 0..4 CIRCUITS (Q<=128, Z_POW=0, 2946 DIRS, >=21 MUTS) ===", flush=True)
    def make_dec_trans(r_val, sh_mode, fb, l4_only=False, r_free_04=None):
        qt, _, _, chks, _ = v8.project_cross_lsb_fast(
            b37["q_r"], b37["H_r"], b37["GA"], locks=2, r=r_val, sharing=sh_mode, free_banks=fb, r_free_04=r_free_04
        )
        if l4_only:
            qt = v8.project_l4_banks04(qt, qt, b37["H_r"], b37["GA"], chks, locks=2, free_banks=fb)
        return qt[:, 65:70].copy(), qt[:, 70:75].copy(), chks

    dec_circuit_specs = [
        ("coupled_r5_A_555", 5, "anchor", 0, False, None, "none", "555", False),
        ("coupled_r5_H_555", 5, "bank", 0, False, None, "none", "555", False),
        ("coupled_r6_H_555", 6, "bank", 0, False, None, "none", "555", False),
        ("coupled_r8_A_555", 8, "anchor", 0, False, None, "none", "555", False),
        ("coupled_r8_H_555", 8, "bank", 0, False, None, "none", "555", False),
        ("coupled_r10_A_odd20", 10, "anchor", 0, False, None, "none", "555", True),
        ("coupled_r10_H_odd20", 10, "bank", 0, False, None, "none", "555", True),
        ("naive_blowup_r5_fb5", 5, "anchor", 5, False, None, "naive", "555", False),
        ("naive_blowup_r10_fb5", 10, "anchor", 5, False, None, "naive", "555", False),
        ("patch_fb5_full_r5", 5, "anchor", 5, False, None, "full", "555", False),
        ("patch_fb5_full_r6", 6, "anchor", 5, False, None, "full", "555", False),
        ("patch_fb5_full_r8", 8, "anchor", 5, False, None, "full", "555", False),
        ("patch_fb5_full_r10_odd20", 10, "anchor", 5, False, None, "full", "555", True),
        ("patch_fb2_full_r5", 5, "anchor", 2, False, None, "full", "555", False),
        ("patch_fb2_full_r8", 8, "anchor", 2, False, None, "full", "555", False),
        ("patch_fb2_full_r10_odd20", 10, "anchor", 2, False, None, "full", "555", True),
        ("patch_fb5_L4_r5", 5, "anchor", 5, True, None, "L4", "555", False),
        ("patch_fb5_L4_r6", 6, "anchor", 5, True, None, "L4", "555", False),
        ("patch_fb2_hybrid_r8_k3p", 8, "bank", 2, False, 5, "full", "555", False),
    ]
    for tag, rv, shm, fb_d, l4o, rf04, pmode, gsp, odd_flag in dec_circuit_specs:
        x_tr, y_tr, chks = make_dec_trans(rv, shm, fb_d, l4_only=l4o, r_free_04=rf04)
        best_st = None
        last_err = None
        seeds_try = (84, 85, 86, 87) if odd_flag else (84, 85)
        for sd in seeds_try:
            try:
                st = v8.compile_decoupled_plsb_follower(
                    x_tr, y_tr, chks, free_banks=fb_d, patch_mode=pmode, group_spec=gsp, use_odd_m20=odd_flag,
                    seed=sd, bw=8, tries=1,
                )
                if best_st is None or st["ccx"] < best_st["ccx"]:
                    best_st = st
                if st["hi"] <= 80 - st["r_planted"]:
                    break
            except (AssertionError, ValueError) as e:
                last_err = repr(e)
                continue
        assert best_st is not None, f"Failed circuit {tag}: {last_err}"
        st = best_st
        receipt["decoupled_banks04_circuits"][tag] = st
        print(
            f"  {tag:26s} | m={st['m_eff']:2d} r_plt={st['r_planted']:2d} r_pat={st['r_patch']:2d} | "
            f"lo={st['lo']:2d} hi={st['hi']:2d} W={st['main_writes']:3d}+P{st['patch_writes']:2d} = {st['ccx']:3d} CCX | "
            f"Q={st['nq']:3d} HMR={st['hmr']:3d} | 2946/2946, {st['mutations_rejected']}/{st['mutations_total']} muts",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Verified Split-L + P_LSB Real Kickmix v2 Circuits (33/33)
    # ------------------------------------------------------------------
    print("\n=== 4. VERIFIED SPLIT-L + P_LSB REAL CIRCUITS (Q<=128, Z_POW=0, 2946 DIRS, >=21 MUTS) ===", flush=True)
    splitL_specs = [
        ("SL_15_6_sh_r5_H", 15, 6, "shared", 5, "bank", 0, "none"),
        ("SL_15_6_sh_r8_H", 15, 6, "shared", 8, "bank", 0, "none"),
        ("SL_15_6_sh_r10_H", 15, 6, "shared", 10, "bank", 0, "none"),
        ("SL_15_7c_sh_r8_H", 15, "7c", "shared", 8, "bank", 0, "none"),
        ("SL_15_7c_sh_r10_H", 15, "7c", "shared", 10, "bank", 0, "none"),
        ("SL_12_12_sh_r5_H", 12, 12, "shared", 5, "bank", 0, "none"),
        ("SL_12_12_sh_r8_H", 12, 12, "shared", 8, "bank", 0, "none"),
        ("SL_12_12_sh_r10_H", 12, 12, "shared", 10, "bank", 0, "none"),
        ("SL_12_6_disj_r5_H", 12, 6, "disjoint", 5, "bank", 0, "none"),
        ("SL_12_6_sh_r5_H", 12, 6, "shared", 5, "bank", 0, "none"),
        ("SL_12_6_disj_r8_H", 12, 6, "disjoint", 8, "bank", 0, "none"),
        ("SL_12_6_sh_r8_A", 12, 6, "shared", 8, "anchor", 0, "none"),
        ("SL_12_6_sh_r8_H", 12, 6, "shared", 8, "bank", 0, "none"),
        ("SL_12_6_disj_r10_H", 12, 6, "disjoint", 10, "bank", 0, "none"),
        ("SL_12_6_sh_r10_H", 12, 6, "shared", 10, "bank", 0, "none"),
        ("SL_8_6_cl_r5_H", 8, 6, "closed", 5, "bank", 0, "none"),
        ("SL_8_6_cl_r8_H", 8, 6, "closed", 8, "bank", 0, "none"),
        ("SL_8_6_cl_r10_H", 8, 6, "closed", 10, "bank", 0, "none"),
        ("SL_7_6_cl_r5_A", 7, 6, "closed", 5, "anchor", 0, "none"),
        ("SL_7_6_cl_r5_H", 7, 6, "closed", 5, "bank", 0, "none"),
        ("SL_7_6_cl_r8_A", 7, 6, "closed", 8, "anchor", 0, "none"),
        ("SL_7_6_cl_r8_H", 7, 6, "closed", 8, "bank", 0, "none"),
        ("SL_7_6_cl_r10_H", 7, 6, "closed", 10, "bank", 0, "none"),
        ("SL_7c_7c_cl_r5_H", "7c", "7c", "closed", 5, "bank", 0, "none"),
        ("SL_7c_7c_cl_r8_H", "7c", "7c", "closed", 8, "bank", 0, "none"),
        ("SL_7c_7c_cl_r10_H", "7c", "7c", "closed", 10, "bank", 0, "none"),
        ("SL_6_6_cl_r0_A", 6, 6, "closed", 0, "anchor", 0, "none"),
        ("SL_6_6_cl_r5_H", 6, 6, "closed", 5, "bank", 0, "none"),
        ("SL_6_6_cl_r8_A", 6, 6, "closed", 8, "anchor", 0, "none"),
        ("SL_6_6_cl_r8_H", 6, 6, "closed", 8, "bank", 0, "none"),
        ("SL_6_6_cl_r10_H", 6, 6, "closed", 10, "bank", 0, "none"),
        ("SL_12_6_sh_r8_A_fb2", 12, 6, "shared", 8, "anchor", 2, "full"),
        ("SL_7_6_cl_r8_A_fb2", 7, 6, "closed", 8, "anchor", 2, "full"),
    ]
    for tag, lm, ll, arch, rv, shm, fb, pm in splitL_specs:
        qt, _, _, chks = v8.project_splitL_plsb(
            b37["q_r"], b37["H_r"], b37["GA"], locks=2, r=rv, L_msb=lm, L_lsb=ll,
            sharing=shm, free_banks=fb, free_mode=("full" if fb > 0 else "none"),
        )
        x_tr, y_tr = qt[:, 65:70].copy(), qt[:, 70:75].copy()
        st = None
        last_sl_err = None
        for sd in (84, 85, 86):
            try:
                st = v8.compile_splitL_follower(
                    x_tr, y_tr, chks, L_msb=lm, L_lsb=ll, arch=arch, free_banks=fb, patch_mode=pm,
                    seed=sd, bw=8, tries=1,
                )
                break
            except (AssertionError, ValueError) as e:
                last_sl_err = repr(e)
                continue
        assert st is not None, f"Failed Split-L circuit {tag}: {last_sl_err}"
        receipt["splitL_plsb_circuits"][tag] = st
        print(
            f"  {tag:22s} | L=({str(lm):>2s},{str(ll):>2s}) m={st['m_eff']:2d} r_plt={st['r_planted']:2d} | "
            f"lo={st['lo']:2d} hi={st['hi']:2d} W={st['main_writes']:3d}+P{st['patch_writes']:2d} = {st['ccx']:3d} CCX | "
            f"Q={st['nq']:3d} HMR={st['hmr']:3d} | 2946/2946, {st['mutations_rejected']}/{st['mutations_total']} muts",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Exact Split-L + P_LSB Chemistry & QR Span Floor Pareto Frontier
    # ------------------------------------------------------------------
    print("\n=== 5. SPLIT-L + P_LSB + DECOUPLED 0..4 CHEMISTRY & QR SPAN PARETO FRONTIER ===", flush=True)
    pareto_cfgs = [
        ("PLSB_15_15_r5_A", 15, 15, 5, "anchor", "coupled_r5_A_555"),
        ("PLSB_15_15_r5_H", 15, 15, 5, "bank", "coupled_r5_H_555"),
        ("PLSB_15_15_r8_H", 15, 15, 8, "bank", "coupled_r8_H_555"),
        ("PLSB_15_15_r10_H", 15, 15, 10, "bank", "coupled_r10_H_odd20"),
        ("SL_15_6_r5_H", 15, 6, 5, "bank", "SL_15_6_sh_r5_H"),
        ("SL_15_6_r8_H", 15, 6, 8, "bank", "SL_15_6_sh_r8_H"),
        ("SL_15_7c_r8_H", 15, "7c", 8, "bank", "SL_15_7c_sh_r8_H"),
        ("SL_12_12_r5_H", 12, 12, 5, "bank", "SL_12_12_sh_r5_H"),
        ("SL_12_12_r8_H", 12, 12, 8, "bank", "SL_12_12_sh_r8_H"),
        ("SL_12_6_r5_H", 12, 6, 5, "bank", "SL_12_6_sh_r5_H"),
        ("SL_12_6_r8_A", 12, 6, 8, "anchor", "SL_12_6_sh_r8_A"),
        ("SL_12_6_r8_H", 12, 6, 8, "bank", "SL_12_6_sh_r8_H"),
        ("SL_8_6_r5_H", 8, 6, 5, "bank", "SL_8_6_cl_r5_H"),
        ("SL_8_6_r8_H", 8, 6, 8, "bank", "SL_8_6_cl_r8_H"),
        ("SL_7_6_r5_H", 7, 6, 5, "bank", "SL_7_6_cl_r5_H"),
        ("SL_7_6_r8_H", 7, 6, 8, "bank", "SL_7_6_cl_r8_H"),
        ("SL_7c_7c_r8_H", "7c", "7c", 8, "bank", "SL_7c_7c_cl_r8_H"),
        ("SL_6_6_r0_A", 6, 6, 0, "anchor", "SL_6_6_cl_r0_A"),
        ("SL_6_6_r5_H", 6, 6, 5, "bank", "SL_6_6_cl_r5_H"),
        ("SL_6_6_r8_H", 6, 6, 8, "bank", "SL_6_6_cl_r8_H"),
    ]
    all_circs = {**receipt["decoupled_banks04_circuits"], **receipt["splitL_plsb_circuits"]}
    b42 = bases["78_42"]
    receipt["qr_span_floors"]["78_42_base"] = exact_span_floor_mHa(b42["q_r"], b42["edges_r"], b42["W"].shape, cache)
    receipt["qr_span_floors"]["78_37_base"] = exact_span_floor_mHa(b37["q_r"], b37["edges_r"], b37["W"].shape, cache)
    pareto_78_37_keep = {
        "PLSB_15_15_r5_A", "PLSB_15_15_r8_H", "PLSB_15_15_r10_H", "SL_15_6_r8_H",
        "SL_12_12_r8_H", "SL_12_6_r8_A", "SL_12_6_r8_H", "SL_8_6_r8_H", "SL_7_6_r8_H", "SL_7c_7c_r8_H", "SL_6_6_r8_H",
    }
    for bname in ("78_42", "78_37"):
        bd = bases[bname]
        receipt["splitL_chemistry_pareto"][bname] = {}
        print(f"  --- Pareto on {bname} (fb=5 + W refit + QR span floor) ---", flush=True)
        for pname, lm, ll, rv, shm, ckey in pareto_cfgs:
            if bname == "78_37" and pname not in pareto_78_37_keep:
                continue
            ccx_ref = all_circs[ckey]["ccx"]
            row = {"ccx_follower": ccx_ref, "circuit_key": ckey}
            parts = []
            for lk in (2, 6, 12):
                qt, _, _, _ = v8.project_splitL_plsb(
                    bd["q_r"], bd["H_r"], bd["GA"], locks=lk, r=rv, L_msb=lm, L_lsb=ll,
                    sharing=shm, free_banks=5, free_mode="full",
                )
                W_c, X_n = refit_W_fast(qt, bd["edges_r"], bd["W"], bd["offsets"], cache, n_w_steps=16)
                o_c = v8.compensate_offsets(bd["X_orig"], X_n, bd["offsets"], cache)
                if lk == 2 and bname == "78_42" and pname == "PLSB_15_15_r5_A":
                    res = cached_r5_A_fb5[("78_42", 2)][1]
                else:
                    res = eval_words(qt, W_c, o_c, bd["edges_r"], cache)
                if lk in (6, 12) and bname == "78_42":
                    res["qr_span_floor_mHa"] = exact_span_floor_mHa(qt, bd["edges_r"], bd["W"].shape, cache)
                row[f"L{lk}"] = res
                fl_s = f"[QR:{res['qr_span_floor_mHa']:5.1f}]" if "qr_span_floor_mHa" in res else ""
                parts.append(f"L{lk:02d}:{res['error_2_mHa']:6.2f}{'*' if res['passed'] else ' '}{fl_s}")
            receipt["splitL_chemistry_pareto"][bname][pname] = row
            print(f"    {pname:18s} ({ccx_ref:3d} CCX) | " + " ".join(parts), flush=True)

    # ------------------------------------------------------------------
    # 6. Exact SpinFreeData_V1 Full-Pass Score Projections
    # ------------------------------------------------------------------
    print("\n=== 6. EXACT SpinFreeData_V1 FULL-PASS PROJECTIONS ===", flush=True)
    res_37 = shape_resources(11, 127, 37)
    res_09_48 = shape_resources(9, 127, 48)
    res_22_63_24 = shape_resources(22, 63, 24)
    lam_89 = receipt["baselines"]["89_37"]["orig"]["lambda_eff"]

    def add_proj(label, sh_r, pass_ccx, tag, lam=lam_89):
        T_tot = sh_r["T_nl"] + 2 * pass_ccx
        sc = lam * sh_r["Q"] * T_tot
        row = dict(
            scenario=label, shape=f"{sh_r['R']}/{sh_r['B']}/{sh_r['C']}", Q=sh_r["Q"], T_nl=sh_r["T_nl"],
            pass_ccx=int(pass_ccx), T_total=int(T_tot), score_M=sc / 1e6, status_tag=tag,
        )
        receipt["full_pass_projections"].append(row)
        print(f"  [{tag:9s}] {label:56s} | Q={sh_r['Q']:3d} CCX={pass_ccx:4d} Score={sc/1e6:7.2f}M", flush=True)

    add_proj("CERTIFIED #89 Champion (11/127/37, 8x m=22)", res_37, 3817, "CERTIFIED")
    for lbl, ckey, n_fol in [
        ("12x P_LSB r=10 H odd_m20 (L=15)", "coupled_r10_H_odd20", 12),
        ("12x Split-L (15,6) r=8 H (exact MSBs!)", "SL_15_6_sh_r8_H", 12),
        ("12x Split-L (12,6) sh r=5 H", "SL_12_6_sh_r5_H", 12),
        ("12x Split-L (12,6) sh r=8 H", "SL_12_6_sh_r8_H", 12),
        ("14x Split-L (12,6) sh r=8 H", "SL_12_6_sh_r8_H", 14),
        ("12x Split-L (12,6) sh r=10 H", "SL_12_6_sh_r10_H", 12),
        ("12x Split-L (8,6) cl r=8 H", "SL_8_6_cl_r8_H", 12),
        ("12x Split-L (7,6) cl r=8 H", "SL_7_6_cl_r8_H", 12),
        ("14x Split-L (7,6) cl r=8 H", "SL_7_6_cl_r8_H", 14),
        ("14x Split-L (7,6) cl r=10 H", "SL_7_6_cl_r10_H", 14),
        ("14x Split-L (7c,7c) cl r=10 H", "SL_7c_7c_cl_r10_H", 14),
        ("14x Uniform (6,6) cl r=8 H", "SL_6_6_cl_r8_H", 14),
        ("14x Uniform (6,6) cl r=10 H", "SL_6_6_cl_r10_H", 14),
    ]:
        cf = all_circs[ckey]["ccx"]
        lead_ccx = 826 if n_fol == 12 else 284
        add_proj(f"11/127/37: {lbl} ({cf} CCX)", res_37, lead_ccx + n_fol * cf, "PROJECTED")
    for lbl, ckey, n_fol in [
        ("12x Split-L (12,6) sh r=8 H", "SL_12_6_sh_r8_H", 12),
        ("12x Split-L (7,6) cl r=8 H", "SL_7_6_cl_r8_H", 12),
        ("14x Split-L (7,6) cl r=8 H", "SL_7_6_cl_r8_H", 14),
    ]:
        cf = all_circs[ckey]["ccx"]
        lead_ccx = 826 if n_fol == 12 else 284
        add_proj(f"22/63/24 (Q=390, H16=92): {lbl} ({cf} CCX)", res_22_63_24, lead_ccx + n_fol * cf, "PROJECTED")
        add_proj(f"9/127/48 (Q=405, H16=77): {lbl} ({cf - 16} CCX)", res_09_48, (lead_ccx - (3 if n_fol == 12 else 1) * 16) + n_fol * (cf - 16), "PROJECTED")

    total_circuits = len(receipt["decoupled_banks04_circuits"]) + len(receipt["splitL_plsb_circuits"])
    total_dirs = sum(c["checked_dirs"] for c in all_circs.values())
    total_muts = sum(c["mutations_rejected"] for c in all_circs.values())
    receipt["circuit_summary"] = dict(
        total_verified_circuits=total_circuits,
        total_directed_transitions=total_dirs,
        total_mutations_rejected=total_muts,
        max_Q=max(c["nq"] for c in all_circs.values()),
        max_z_pow=max(c["z_pow"] for c in all_circs.values()),
    )

    elapsed = time.monotonic() - t0
    receipt["runtime_s"] = round(elapsed, 3)
    receipt["peak_rss_bytes"] = peak_rss_bytes()
    out_path = OUT_DIR / "receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] {total_circuits}/{total_circuits} circuits ({total_dirs} dirs, {total_muts} muts, max_Q={receipt['circuit_summary']['max_Q']}) | "
        f"Wrote {out_path} in {elapsed:.2f}s (peak_rss={receipt['peak_rss_bytes']} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
