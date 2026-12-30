# SPDX-License-Identifier: Apache-2.0
"""Exact 6-bit 1-body verification on shared 6-bit trees with verified physical h1_prime (Lambda~283.5, E_gap=3.914912).

Fixes the #105 H2_I storage convention (where #105 stores W_rho_c directly in H2_I, whereas
official submission.npz like #100 stores w_B = W_rho_c + sum_b w in H2_I) and verifies exact
Lambda & E_gap before testing 6-bit 1-body SHL + C++ exact coordinate polish on shared trees.

Run via: python -B guard.py test3_1body_exact.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from guard import WORK, peak
from physics6_core import N, ROOT_SOTA, _opt, canonicalize_words_5bit, decode, sha256_file, snap_refined, validate_tree
from raw_fcidump_replay import build_h1_prime_from_decoded, stream_fcidump_lowmem

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
if str(VERIFIER_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra import dfthc_math as dm  # type: ignore


def check_h1_prime_physics(fc: dict, U: np.ndarray, W: np.ndarray, W_off: np.ndarray) -> tuple[np.ndarray, dict]:
    hp = build_h1_prime_from_decoded(fc, U, W, W_off)
    ev = np.linalg.eigvalsh(hp)
    lam_h1 = float(np.sum(np.abs(ev)))
    lam_h2 = dm.lambda_h2(W, W_off)
    Lambda = lam_h1 + lam_h2
    e_sos = float(
        fc["ecore"]
        - fc["electrons"] * fc["beta_1"]
        - (lam_h1 - np.sum(ev))
        - 0.5 * np.sum(W_off ** 2)
    )
    e_gap = float(fc["energy_upper"] - e_sos)
    lam_eff = float(np.sqrt(e_gap * (2.0 * Lambda - e_gap))) if 0 < e_gap < 2.0 * Lambda else float("nan")
    info = {
        "Lambda": round(Lambda, 6),
        "E_gap": round(e_gap, 6),
        "lambda_eff": round(lam_eff, 6),
        "h1_eig_min": round(float(ev[0]), 6),
        "h1_eig_max": round(float(ev[-1]), 6),
        "h1_sum_abs_ev": round(lam_h1, 6),
    }
    return hp, info


def solve_one_body_6bit_exact(h1_prime: np.ndarray, tree_edges: np.ndarray, seed: int = 117) -> dict:
    """High-effort 6-bit 1-body solver: #88-style SHL + exact C++ full-64-word coordinate sweeps per eigenvector."""
    t0 = time.monotonic()
    h = np.array(h1_prime, dtype=np.float64)
    ev, V_exact = np.linalg.eigh(h)
    e_c = np.ascontiguousarray(tree_edges, dtype=np.int32)
    assert validate_tree(e_c)
    delta = np.pi / 32.0

    # Level structure for fast vectorized forward/reverse
    depth = np.zeros(N, dtype=int)
    z = []
    for a, b in e_c:
        z.append(depth[a])
        depth[a] += 1
        depth[b] = depth[a]
    levels = [
        (k, e_c[k, 0], e_c[k, 1])
        for k in (np.flatnonzero(np.array(z) == lv) for lv in range(max(z) + 1))
    ]

    def match(u: np.ndarray):
        order = linear_sum_assignment(-np.abs(u @ V_exact))[1]
        ee = ev[order]
        res = (u.T * ee) @ u - h
        return float(np.linalg.norm(res) * 1000.0), res, ee, order

    def fw(th: np.ndarray):
        ca, sa = np.cos(th), np.sin(th)
        u = np.zeros((len(ca), N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.empty_like(th)
        for k, pa, ch in levels:
            amp[:, k] = u[:, pa]
            u[:, ch] = amp[:, k] * sa[:, k]
            u[:, pa] = amp[:, k] * ca[:, k]
        return u, amp, ca, sa

    def rev(d: np.ndarray, amp: np.ndarray, ca: np.ndarray, sa: np.ndarray):
        g = np.empty_like(amp)
        for k, pa, ch in levels[::-1]:
            g[:, k] = amp[:, k] * (ca[:, k] * d[:, ch] - sa[:, k] * d[:, pa])
            d[:, pa] = ca[:, k] * d[:, pa] + sa[:, k] * d[:, ch]
        return g

    def chart(u: np.ndarray) -> np.ndarray:
        x = np.array(u, dtype=np.float64, copy=True)
        th = np.empty((len(x), N - 1), dtype=np.float64)
        for i in reversed(range(N - 1)):
            a, b = int(e_c[i, 0]), int(e_c[i, 1])
            ang = np.arctan2(x[:, b], x[:, a])
            th[:, i] = ang
            x[:, a] = x[:, a] * np.cos(ang) + x[:, b] * np.sin(ang)
        return th

    # Raw baseline
    _, v_raw = snap_refined(e_c, V_exact.T, bits=6, sweeps=2)
    raw_mHa = match(v_raw)[0]

    # SHL locking matching #88's exact recipe (22 waves, inner=16, confidence=0.22)
    th = chart(V_exact.T)
    locked = np.zeros_like(th, dtype=bool)
    sc = np.ones_like(th)

    def fg(y: np.ndarray):
        u, amp, ca, sa = fw(th + sc * y.reshape(th.shape))
        _, res, ee, _ = match(u)
        d = rev(2.0 * ee[:, None] * (u @ res), amp, ca, sa)
        return 0.5 * float(np.vdot(res, res)), (sc * d).ravel()

    for size in np.unique(np.rint(np.geomspace(105, th.size, 22)).astype(int)):
        u, amp, ca, sa = fw(th)
        _, res, ee, _ = match(u)
        stiff = np.abs(ee[:, None] * amp)
        snap = delta * np.rint(th / delta)
        prio = stiff * (1.015 - 2.0 * np.minimum(0.5, np.abs(th - snap) / delta)) ** 0.22
        prio[locked] = -1.0
        n_lock = int(size - locked.sum())
        if n_lock > 0:
            loc = np.argpartition(-prio.ravel(), n_lock - 1)[:n_lock]
            locked.ravel()[loc] = True
            th[locked] = snap[locked]
        if size < th.size:
            sc = np.where(locked, 0.0, 1.0 / np.maximum(stiff, 1e-4))
            r = minimize(
                fg,
                np.zeros(th.size),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 16, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 9, "maxls": 15},
            )
            th += sc * r.x.reshape(th.shape)

    q = canonicalize_words_5bit(e_c, np.rint(th / delta).astype(np.int32) % 64, bits=6)
    u = decode(e_c, q, bits=6)
    best, err, ee, _ = match(u)
    shl_mHa = best

    # Exact full-64-word C++ coordinate sweeps per eigenvector:
    # Minimizing ||g + ee_i * v v^T||_F^2 = const + 2 * ee_i * (v^T g v) <=> maximizing v^T (-ee_i * g) v!
    rng = np.random.default_rng(seed)
    v_tmp = np.empty(N, dtype=np.float64)
    for rnd in range(25):
        old_val = best
        old_q = q.copy()
        for i in rng.permutation(N):
            if abs(ee[i]) < 1e-12:
                continue
            g = err - ee[i] * np.outer(u[i], u[i])
            A_mat = np.ascontiguousarray(-ee[i] * g, dtype=np.float64)
            q_row = np.ascontiguousarray(q[i], dtype=np.int32)
            _opt(6, 3, 0, e_c.ctypes.data, A_mat.ctypes.data, None, None, q_row.ctypes.data, v_tmp.ctypes.data)
            new_obj = float(ee[i] * (v_tmp @ g @ v_tmp))
            old_obj = float(ee[i] * (u[i] @ g @ u[i]))
            if new_obj < old_obj - 1e-16:
                err = g + ee[i] * np.outer(v_tmp, v_tmp)
                q[i] = q_row
                u[i] = v_tmp.copy()
        best, err, ee, _ = match(u)
        if best > old_val + 1e-9:
            q = old_q
            best = old_val
            break
        if old_val - best < 1e-7:
            break

    q = canonicalize_words_5bit(e_c, q, bits=6)
    v_fin = decode(e_c, q, bits=6)
    e1_official_mHa = 1000.0 * dm.h1_thc_reconstruction_error(
        v_fin, h, np.zeros_like(h), 0.0, 113, np.zeros((1, 1)), np.zeros((1, 1, N, N))
    )
    assert abs(e1_official_mHa - match(v_fin)[0]) < 1e-7
    return {
        "raw_snap_e1_mHa": round(raw_mHa, 4),
        "shl_e1_mHa": round(shl_mHa, 4),
        "polished_e1_mHa": round(e1_official_mHa, 6),
        "passes_20mHa": bool(e1_official_mHa <= 20.0),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    fc = stream_fcidump_lowmem()
    t88_sixbit = np.load(ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "trees" / "sixbit.npy").astype(np.int32)
    t88_tree79 = np.load(ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "trees" / "tree79.npy").astype(np.int32)

    cases = [
        ("11_127_37_cert100", ROOT_SOTA / "chem_astra100_certify_gpu98_260m_allgreen" / "release" / "submission.npz", "official_H2_I", WORK / "tree_opt6_11_127_37.npy"),
        ("15_95_29_cont105", ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz", "direct_W_off", WORK / "tree_opt6_15_95_29.npy"),
        ("9_127_48_cont105", ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "9_127_48.npz", "direct_W_off", WORK / "tree_opt6_9_127_48.npy"),
    ]
    out = {}
    for name, path, mode, sa_tree_path in cases:
        with np.load(path) as z:
            U = z["U"].astype(np.float64)
            U /= np.linalg.norm(U, axis=-1, keepdims=True)
            W = z["W"].astype(np.float64)
            H2_I = z["H2_I"].astype(np.float64)
        W_off = (H2_I - np.sum(W, axis=1)) if mode == "official_H2_I" else H2_I
        hp, phys = check_h1_prime_physics(fc, U, W, W_off)
        print(f"\n[{name}] physics check: {phys}", flush=True)
        assert 280.0 < phys["Lambda"] < 290.0 and abs(phys["E_gap"] - 3.914912) < 1e-3, f"Bad h1_prime physics: {phys}"

        sa_tree = np.load(sa_tree_path).astype(np.int32)
        res_sa = solve_one_body_6bit_exact(hp, sa_tree, seed=117)
        res_88 = solve_one_body_6bit_exact(hp, t88_sixbit, seed=117)
        res_79 = solve_one_body_6bit_exact(hp, t88_tree79, seed=117)
        print(
            f"  SA_tree: e1={res_sa['polished_e1_mHa']:.4f} (PASS={res_sa['passes_20mHa']}) | "
            f"88_sixbit: e1={res_88['polished_e1_mHa']:.4f} (PASS={res_88['passes_20mHa']}) | "
            f"88_tree79: e1={res_79['polished_e1_mHa']:.4f} (PASS={res_79['passes_20mHa']})",
            flush=True,
        )
        out[name] = {
            "source": str(path),
            "source_sha256": sha256_file(path),
            "h1_prime_physics": phys,
            "sa_tree": res_sa,
            "88_sixbit_tree": res_88,
            "88_tree79": res_79,
        }
    out["peak_bytes"] = peak()
    (WORK / "test3_1body_exact.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved test3_1body_exact.json, peak={peak()/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
