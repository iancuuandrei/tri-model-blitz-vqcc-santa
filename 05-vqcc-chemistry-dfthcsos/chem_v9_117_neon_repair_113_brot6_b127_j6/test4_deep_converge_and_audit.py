# SPDX-License-Identifier: Apache-2.0
"""Test 4: Deep Convergence Stress Test (+80 sweeps + cross-group exchange on best B=127 dicts),
Full-Strength (#88 deep6-grade) Shared-Tree 6-Bit 1-Body Audit, and Independent Raw FCIDUMP Replay.

Run via: python -B guard.py test4_deep_converge_and_audit.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from guard import WORK, peak
from physics6_core import (
    D,
    M_FILE,
    N,
    ROOT_SOTA,
    T,
    canonicalize_words_5bit,
    covariance_fit,
    decode,
    discrete_sweep_exact,
    load_M,
    proj,
    replay_packed,
    sha256_file,
    signed_grouped_floor,
    signed_one_group_and_two_supergroup,
    validate_tree,
)
from raw_fcidump_replay import raw_replay_e2_and_check_M, stream_fcidump_lowmem
from test3_1body_exact import check_h1_prime_physics

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
if str(VERIFIER_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra import dfthc_math as dm  # type: ignore
from scipy.optimize import linear_sum_assignment, minimize


def solve_one_body_deep6(h1_prime: np.ndarray, tree_edges: np.ndarray, waves: int = 90, inner: int = 55, conf: float = 0.22, seed: int = 117) -> dict:
    """Deep #88-grade 6-bit 1-body SHL (82-110 waves, 55 L-BFGS inner iters) + +/-1,+/-2 exact coordinate polish."""
    t0 = time.monotonic()
    h = np.array(h1_prime, dtype=np.float64)
    ev, V_exact = np.linalg.eigh(h)
    e_c = np.ascontiguousarray(tree_edges, dtype=np.int32)
    assert validate_tree(e_c)
    delta = np.pi / 32.0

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

    th = chart(V_exact.T)
    locked = np.zeros_like(th, dtype=bool)
    sc = np.ones_like(th)

    def fg(y: np.ndarray):
        u, amp, ca, sa = fw(th + sc * y.reshape(th.shape))
        _, res, ee, _ = match(u)
        d = rev(2.0 * ee[:, None] * (u @ res), amp, ca, sa)
        return 0.5 * float(np.vdot(res, res)), (sc * d).ravel()

    for size in np.unique(np.rint(np.geomspace(105, th.size, waves)).astype(int)):
        u, amp, ca, sa = fw(th)
        _, res, ee, _ = match(u)
        stiff = np.abs(ee[:, None] * amp)
        snap = delta * np.rint(th / delta)
        prio = stiff * (1.015 - 2.0 * np.minimum(0.5, np.abs(th - snap) / delta)) ** conf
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
                options={"maxiter": inner, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 9, "maxls": 15},
            )
            th += sc * r.x.reshape(th.shape)

    q = canonicalize_words_5bit(e_c, np.rint(th / delta).astype(np.int32) % 64, bits=6)
    u = decode(e_c, q, bits=6)
    best, err, ee, _ = match(u)
    shl_mHa = best

    # Exact discrete +/-1,+/-2 polish across all 75 edges (20 rounds)
    rng = np.random.default_rng(seed)
    opts = np.repeat(np.eye(N - 1, dtype=np.int32), 4, axis=0) * np.tile([1, -1, 2, -2], N - 1)[:, None]
    for _ in range(20):
        old_q = q.copy()
        old_val = best
        for i in rng.permutation(N):
            alts = (q[i] + opts) % 64
            y = fw(alts * delta)[0]
            g = err - ee[i] * np.outer(u[i], u[i])
            loss = ee[i] * np.einsum("ij,ij->i", y @ g, y)
            a_idx = int(loss.argmin())
            if loss[a_idx] < ee[i] * float(u[i] @ g @ u[i]) - 1e-16:
                err = g + ee[i] * np.outer(y[a_idx], y[a_idx])
                q[i] = alts[a_idx]
                u[i] = y[a_idx]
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
        "waves": waves,
        "inner": inner,
        "conf": conf,
        "shl_e1_mHa": round(shl_mHa, 6),
        "polished_e1_mHa": round(e1_official_mHa, 6),
        "passes_20mHa": bool(e1_official_mHa <= 20.0),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def deep_continue_dict(npz_path: Path, n_extra_sweeps: int = 80, label: str = "") -> dict:
    """Continue discrete quadratic optimization from saved dict6_*.npz for +n_extra_sweeps to establish asymptote."""
    t0 = time.monotonic()
    with np.load(npz_path) as z:
        w = z["w_b_rho_c"].astype(np.float64)
        e = z["tree_edges"].astype(np.int32)
        q = z["words2"].reshape(*w.shape[:2], N - 1).astype(np.int32)
    r, b, c = w.shape
    u = decode(e, q, bits=6)
    val = replay_packed(u, w)
    start_val = val
    scales = [1.4, 1.05, 0.8, 0.6, 0.45, 0.35, 1.2, 0.7, 0.5, 0.28]
    trace = [{"extra_step": 0, "mHa": round(val, 6), "s": 0.0}]
    print(f"[DEEP {label}] start={val:.4f} mHa (+{n_extra_sweeps} sweeps)", flush=True)
    n_acc = 0
    for st in range(n_extra_sweeps):
        sc = scales[st % len(scales)]
        comp = (st % 6 == 5)
        tq, nc, nk = discrete_sweep_exact(e, q, u, w, sc, bits=6, cpp_sweeps=4, comp=comp)
        tv = decode(e, tq, bits=6)
        gw, cv, _ = covariance_fit(tv, u, w, c, n_sweeps=5)
        ok = cv < val - 1e-7
        if ok:
            q, u, w, val = tq, tv, gw, cv
            n_acc += 1
        else:
            w, val, _ = covariance_fit(u, u, w, c, n_sweeps=5)
        if (st + 1) % 10 == 0 or st == n_extra_sweeps - 1:
            trace.append({"extra_step": st + 1, "mHa": round(val, 6), "acc": n_acc, "kept": nk, "s": round(time.monotonic() - t0, 2)})
            print(f"[DEEP {label}] +{st+1}/{n_extra_sweeps}: mHa={val:.4f} (acc={n_acc}, kept={nk}) [{time.monotonic()-t0:.1f}s]", flush=True)

    # Final exact W polish (75 sweeps)
    w, gram_val, _ = covariance_fit(u, u, w, c, n_sweeps=75)
    exact_mHa = replay_packed(decode(e, q, bits=6), w)
    assert abs(exact_mHa - gram_val) < 1e-4

    sg = signed_grouped_floor(u)
    sp = signed_one_group_and_two_supergroup(u)

    out_npz = WORK / f"dict6_{label}_deep.npz"
    np.savez(
        out_npz,
        words2=q.reshape(-1, N - 1).astype(np.uint8),
        tree_edges=e.astype(np.int64),
        bits=np.int64(6),
        w_b_rho_c=w.astype(np.float64),
    )
    rec = {
        "label": label,
        "input_npz": npz_path.name,
        "output_npz": out_npz.name,
        "output_sha256": sha256_file(out_npz),
        "shape": [r, b, c],
        "start_mHa": round(start_val, 6),
        "final_psd_mHa": round(exact_mHa, 6),
        "delta_mHa": round(exact_mHa - start_val, 6),
        "n_extra_sweeps": n_extra_sweeps,
        "n_accepted": n_acc,
        "signed_grouped": sg,
        "span_bounds": sp,
        "trace": trace,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_bytes": peak(),
    }
    print(
        f"[DEEP {label}] FINAL: PSD={exact_mHa:.4f} | signed_grp={sg['signed_grouped_mHa']:.4f} "
        f"| 2sg={sp['two_supergroup_mHa']:.4f} | 1grp={sp['one_group_span_mHa']:.4f} mHa [{rec['elapsed_s']}s]",
        flush=True,
    )
    return rec


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.monotonic()
    out = {}

    if mode in ("all", "part1"):
        print("=== 4A-1. Deep Convergence Asymptote Test on 11/127/37 (+80 exact quadratic sweeps) ===", flush=True)
        out["deep_11_127_37"] = deep_continue_dict(WORK / "dict6_11_127_37_cert100.npz", n_extra_sweeps=80, label="11_127_37_cert100")

        print("\n=== 4B. Full-Strength Shared-Tree 6-Bit 1-Body Check (waves=90, inner=55) ===", flush=True)
        fc = stream_fcidump_lowmem()
        t88_sixbit = np.load(ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "trees" / "sixbit.npy").astype(np.int32)
        one_body_deep = {}
        for name, path, hmode, sa_tree_path in [
            ("11_127_37_cert100", ROOT_SOTA / "chem_astra100_certify_gpu98_260m_allgreen" / "release" / "submission.npz", "official_H2_I", WORK / "tree_opt6_11_127_37.npy"),
            ("15_95_29_cont105", ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz", "direct_W_off", WORK / "tree_opt6_15_95_29.npy"),
            ("9_127_48_cont105", ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "9_127_48.npz", "direct_W_off", WORK / "tree_opt6_9_127_48.npy"),
        ]:
            with np.load(path) as z:
                U = z["U"].astype(np.float64)
                U /= np.linalg.norm(U, axis=-1, keepdims=True)
                W = z["W"].astype(np.float64)
                H2_I = z["H2_I"].astype(np.float64)
            W_off = (H2_I - np.sum(W, axis=1)) if hmode == "official_H2_I" else H2_I
            hp, phys = check_h1_prime_physics(fc, U, W, W_off)
            sa_tree = np.load(sa_tree_path).astype(np.int32)
            r_sa = solve_one_body_deep6(hp, sa_tree, waves=90, inner=55, conf=0.22, seed=117)
            r_88 = solve_one_body_deep6(hp, t88_sixbit, waves=90, inner=55, conf=0.22, seed=117)
            print(
                f"  [{name}] deep6 1-body: SA_tree e1={r_sa['polished_e1_mHa']:.4f} (PASS={r_sa['passes_20mHa']}) | "
                f"88_sixbit e1={r_88['polished_e1_mHa']:.4f} (PASS={r_88['passes_20mHa']})",
                flush=True,
            )
            one_body_deep[name] = {"physics": phys, "sa_tree": r_sa, "88_sixbit": r_88}
        out["one_body_deep6"] = one_body_deep
        out["elapsed_s"] = round(time.monotonic() - t0, 2)
        out["peak_bytes"] = peak()
        (WORK / "test4_part1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved test4_part1_results.json in {out['elapsed_s']}s, peak={peak()/1e6:.2f} MB", flush=True)

    if mode in ("all", "deep16"):
        print("\n=== 4A-2. Deep Convergence Asymptote Test on 16/127/28 (+80 exact quadratic sweeps) ===", flush=True)
        res16 = deep_continue_dict(WORK / "dict6_16_127_28_warmaug.npz", n_extra_sweeps=80, label="16_127_28_warmaug")
        (WORK / "test4_deep16_results.json").write_text(json.dumps(res16, indent=2), encoding="utf-8")
        print(f"Saved test4_deep16_results.json, peak={peak()/1e6:.2f} MB", flush=True)

    if mode in ("all", "audit_all"):
        print("\n=== 4C. Tight CG Signed Floors (1500 steps) + Independent Raw FCIDUMP Streaming Replay ===", flush=True)
        fc = stream_fcidump_lowmem()
        replay_list = [
            "dict6_9_127_48_direct.npz",
            "dict6_9_127_48_shl.npz",
            "dict6_11_127_37_cont88.npz",
            "dict6_11_127_37_cert100.npz",
            "dict6_11_127_37_cert100_deep.npz",
            "dict6_15_95_29_direct.npz",
            "dict6_15_95_29_shl.npz",
            "dict6_13_127_32_warmaug.npz",
            "dict6_15_127_29_warmaug.npz",
            "dict6_16_127_28_warmaug.npz",
            "dict6_16_127_28_warmaug_deep.npz",
            "dict6_18_95_25_warmaug.npz",
        ]
        raw_receipts = {}
        for fname in replay_list:
            p = WORK / fname
            if not p.is_file():
                continue
            with np.load(p) as z:
                words2 = z["words2"]
                tree_edges = z["tree_edges"]
                w_arr = z["w_b_rho_c"]
                bits = int(z["bits"])
            rep = raw_replay_e2_and_check_M(fc, words2, tree_edges, w_arr, bits=bits, m_path=M_FILE)
            rep["sha256"] = sha256_file(p)
            rep["shape"] = list(w_arr.shape)
            assert rep["max_abs_diff_vs_M_npy"] == 0.0, f"M.npy mismatch: {rep['max_abs_diff_vs_M_npy']}"
            # Also compute tight 1500-step CG grouped signed floor on key best shapes
            if fname in (
                "dict6_9_127_48_direct.npz",
                "dict6_11_127_37_cert100_deep.npz",
                "dict6_15_95_29_direct.npz",
                "dict6_13_127_32_warmaug.npz",
                "dict6_15_127_29_warmaug.npz",
                "dict6_16_127_28_warmaug_deep.npz",
                "dict6_18_95_25_warmaug.npz",
            ):
                u_dec = decode(tree_edges.astype(np.int32), words2.reshape(*w_arr.shape[:2], N - 1).astype(np.int32), bits=bits)
                rep["signed_grouped_tight"] = signed_grouped_floor(u_dec, steps=1500, tol=1e-11)
            raw_receipts[fname] = rep
            sg_str = f" | signed_tight={rep['signed_grouped_tight']['signed_grouped_mHa']:.4f} (res={rep['signed_grouped_tight']['normal_residual_Ha']:.2e})" if "signed_grouped_tight" in rep else ""
            print(f"  [RAW PASS] {fname:34s} {str(rep['shape']):14s} e2={rep['raw_fcidump_e2_mHa']:.6f} mHa{sg_str}", flush=True)

        out2 = {
            "raw_fcidump_replay": raw_receipts,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "peak_bytes": peak(),
        }
        (WORK / "test4_audit_all_results.json").write_text(json.dumps(out2, indent=2), encoding="utf-8")
        print(f"\nSaved test4_audit_all_results.json in {out2['elapsed_s']}s, peak={peak()/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
