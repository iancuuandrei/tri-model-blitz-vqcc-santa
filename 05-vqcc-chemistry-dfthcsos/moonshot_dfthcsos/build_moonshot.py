# Copyright 2026 Moonshot Research Lab #3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Moonshot Research Lab #3 — Real FeMoCo DFTHC-SOS Riemannian Compressor & Oracle Compiler.

Zero-trust end-to-end pipeline verified directly against Google's unmodified
`data/official/verifiers/dfthcsos/verify.py` on the real 128 MB FeMoCo76o113e FCIDUMP.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import hashlib
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize

# Auto-locate official paths in WSL2 (/mnt/d/...) or Windows (D:\...)
if Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc").exists():
    BASE_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
else:
    BASE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")

VERIFIERS_ROOT = BASE_DIR / "data" / "official" / "verifiers"
KICKMIX_ROOT = BASE_DIR / "data" / "official" / "kickmix"
SAMPLE_DIR = BASE_DIR / "data" / "official" / "sample_submission" / "dfthcsos"
WORK_DIR = BASE_DIR / "moonshot_dfthcsos"
WORK_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(KICKMIX_ROOT), str(VERIFIERS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km  # noqa: E402
from dfthcsos.example_submission.angle_k_reference_circuit import (  # noqa: E402
    build_angle_k_circuit,
    write_kmx_family,
)
from dfthcsos.scoreinfra.circuits import (  # noqa: E402
    SELECTION_REGISTER,
    recover_words_from_circuits,
    word_register,
)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import (  # noqa: E402
    build_h1_prime,
    evaluate_dfthc_angle_words,
    evaluate_dfthc_vectors,
    lambda_h2,
    reconstruct_u_vectors,
    reconstruct_x,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (  # noqa: E402
    ELECTRONS,
    ORBITALS,
    UPPER_ENERGY,
    check_fcidump,
    load_fixed_shifts,
    load_reference,
)
from dfthcsos.verify import (  # noqa: E402
    E_GAP_FLOOR,
    ERROR_1_THRESHOLD,
    ERROR_2_THRESHOLD,
    KEEP_BITS,
    LAMBDA_FLOOR,
    QUBIT_CAP,
    heuristic_costs,
    verify,
)

N = ORBITALS  # 76
ETA = ELECTRONS  # 113
TRIL_ROWS, TRIL_COLS = np.tril_indices(N)
VOIGT_SCALE = np.where(TRIL_ROWS == TRIL_COLS, 1.0, math.sqrt(2.0))
M_PAIRS = len(TRIL_ROWS)  # 2926


# =============================================================================
# STEP 0: Runtime Kickmix API & KMX Syntax Introspection
# =============================================================================


def probe_kickmix() -> dict[str, Any]:
    """Inspect kickmix CircuitBuilder methods and verify KMX syntax for MBU Compiler 3."""
    cb_methods = [m for m in dir(km.CircuitBuilder) if not m.startswith("_")]
    print("[STEP 0] kickmix.CircuitBuilder methods:", cb_methods)

    # Probe exact KMX output of init_and + del_and
    b = km.CircuitBuilder()
    sel = b.create_quantum_register(2, "selection")
    w0 = b.create_quantum_register(1, "word_0")
    anc = b.alloc_qubits(1)[0]
    b.init_and(sel[0], sel[1], anc)
    b.cx(anc, w0[0])
    b.del_and(sel[0], sel[1], anc)
    c_probe = b.finish_circuit()
    probe_text = str(c_probe)
    print("[STEP 0] Sample KMX from init_and + del_and:\n" + probe_text)

    # Test whether KMX string parsing supports CCX, HMR, Z/CZ/NEG if b
    # Parse HMR and conditioned CZ patterns from probe_text
    hmr_line = None
    cz_if_line = None
    for line in probe_text.splitlines():
        s = line.strip()
        if "HMR" in s and hmr_line is None:
            hmr_line = s
        if "CZ" in s and "if" in s and cz_if_line is None:
            cz_if_line = s
    print(f"[STEP 0] Detected probe lines: HMR={hmr_line!r}, CZ_IF={cz_if_line!r}")

    # Test direct CircuitBuilder MBU capability (ccx, hmr, z, cz, neg)
    info: dict[str, Any] = {
        "cb_methods": cb_methods,
        "probe_kmx": probe_text,
        "mbu_mode": None,
    }
    for meth in ("ccx", "hmr", "z", "cz", "neg", "cswap"):
        if hasattr(km.CircuitBuilder, meth):
            fn = getattr(km.CircuitBuilder, meth)
            doc = (fn.__doc__ or "").strip().splitlines()
            print(f"  CircuitBuilder.{meth}: {doc[0] if doc else '(no doc)'}")

    # Test constructing a 1-bit folded MBU test circuit via KMX text or CircuitBuilder
    # Test function: f(a0, a1, a2) = a0*a1 ^ a2*(1 ^ a0 ^ a1 ^ a0*a1) on target w0[0]
    # Try KMX text first if we recognize the exact header & HMR format
    def _test_mbu_circuit(circ: km.Circuit) -> bool:
        try:
            sim = km.Simulator(batch_size=8 * 16, debug_print=False, seed=42, counting_operations=True)
            sim.use_same_registers_as(circ)
            addrs = np.tile(np.arange(8, dtype=np.int64), 16)
            abits = ((addrs[None, :] >> np.arange(3)[:, None]) & 1).astype(bool)
            for init_z in (False, True):
                sim.clear_for_shot()
                sim.write_across_shots(circ.register_data["selection"], abits)
                sim.write_across_shots(circ.register_data["word_0"], np.full((1, 8 * 16), init_z, dtype=bool))
                sim.do(circ)
                if np.any(sim.read_phase_flipped_across_shots()):
                    return False
                a0 = (addrs >> 0) & 1
                a1 = (addrs >> 1) & 1
                a2 = (addrs >> 2) & 1
                expected = ((a0 & a1) ^ (a2 & (1 ^ a0 ^ a1 ^ (a0 & a1))) ^ int(init_z)).astype(bool)
                got = sim.read_across_shots(circ.register_data["word_0"])[0]
                if not np.array_equal(got, expected):
                    return False
                if np.any(sim.read_across_shots(km.array([km.q(4)]))):
                    return False
            return True
        except Exception as exc:
            print(f"  [MBU probe test failed: {exc}]")
            return False

    # Try CircuitBuilder native API probes
    if all(hasattr(km.CircuitBuilder, m) for m in ("ccx", "hmr", "z", "cz", "neg")):
        # Try calling conventions: (a) hmr(q) -> bit, z(q, cond=b) or cz(q1, q2, b) or similar
        for style in ("if_kw", "if_pos", "if_method"):
            try:
                bt = km.CircuitBuilder()
                s = bt.create_quantum_register(3, "selection")
                w = bt.create_quantum_register(1, "word_0")
                c0 = bt.alloc_qubits(1)[0]
                # c0 = 1 ^ s0 ^ s1 ^ s0*s1; w ^= s0*s1
                bt.x(c0)
                bt.cx(s[0], c0)
                bt.cx(s[1], c0)
                bt.ccx(s[0], s[1], c0)
                bt.ccx(s[0], s[1], w[0])
                bt.ccx(s[2], c0, w[0])
                bit = bt.hmr(c0)
                if style == "if_kw":
                    bt.neg(cond=bit)
                    bt.z(s[0], cond=bit)
                    bt.z(s[1], cond=bit)
                    bt.cz(s[0], s[1], cond=bit)
                elif style == "if_pos":
                    bt.neg(bit)
                    bt.z(s[0], bit)
                    bt.z(s[1], bit)
                    bt.cz(s[0], s[1], bit)
                else:
                    if hasattr(bt, "neg_if"):
                        bt.neg_if(bit)
                        bt.z_if(s[0], bit)
                        bt.z_if(s[1], bit)
                        bt.cz_if(s[0], s[1], bit)
                    else:
                        continue
                ct = bt.finish_circuit()
                if _test_mbu_circuit(ct):
                    info["mbu_mode"] = f"builder:{style}"
                    print(f"[STEP 0] Native CircuitBuilder MBU VERIFIED ({style})!")
                    break
            except Exception:
                pass

    # Fallback: KMX text generation probe (using exact header/HMR syntax from probe_text!)
    if info["mbu_mode"] is None:
        # Extract header lines (anything before first gate)
        header_lines = []
        for line in probe_text.splitlines():
            st = line.strip()
            if st.startswith(("REGISTER", "QREG", "#")) or "selection" in st or "word_0" in st:
                if not any(st.startswith(g) for g in ("X ", "CX ", "CCX ", "HMR ", "CZ ", "Z ", "NEG ", "INIT_AND", "DEL_AND")):
                    header_lines.append(line)
        print("[STEP 0] Parsed header lines:", header_lines)
        # Try building via KMX text matching probe_text HMR format
        # Common formats: "HMR q4 b0" or "b0 = HMR q4" or "HMR q4 -> b0"
        hmr_fmt = None
        if hmr_line:
            if re.match(r"^HMR\s+q\d+\s+b\d+", hmr_line):
                hmr_fmt = "HMR q{q} b{b}"
            elif re.match(r"^b\d+\s*=\s*HMR\s+q\d+", hmr_line):
                hmr_fmt = "b{b} = HMR q{q}"
            elif re.match(r"^HMR\s+q\d+\s*->\s*b\d+", hmr_line):
                hmr_fmt = "HMR q{q} -> b{b}"
            elif re.match(r"^HMR\s+q\d+", hmr_line):
                hmr_fmt = "HMR q{q} b{b}"
        for cand_hmr in ([hmr_fmt] if hmr_fmt else []) + ["HMR q{q} b{b}", "HMR q{q} -> b{b}", "b{b} = HMR q{q}"]:
            for cand_neg in ("NEG if b{b}", "NEG b{b}"):
                # Build base circuit with empty register layout to get exact register syntax!
                bt = km.CircuitBuilder()
                bt.create_quantum_register(3, "selection")
                bt.create_quantum_register(1, "word_0")
                bt.alloc_qubits(1)
                base_txt = str(bt.finish_circuit()).rstrip()
                lines = [
                    base_txt,
                    "X q4",
                    "CX q0 q4",
                    "CX q1 q4",
                    "CCX q0 q1 q4",
                    "CCX q0 q1 q3",
                    "CCX q2 q4 q3",
                    cand_hmr.format(q=4, b=0),
                    cand_neg.format(b=0),
                    "Z q0 if b0",
                    "Z q1 if b0",
                    "CZ q0 q1 if b0",
                ]
                try:
                    ct = km.Circuit("\n".join(lines))
                    if _test_mbu_circuit(ct):
                        info["mbu_mode"] = "kmx"
                        info["kmx_hmr_fmt"] = cand_hmr
                        info["kmx_neg_fmt"] = cand_neg
                        print(f"[STEP 0] KMX Text MBU VERIFIED (hmr={cand_hmr!r}, neg={cand_neg!r})!")
                        break
                except Exception:
                    pass
            if info["mbu_mode"]:
                break

    print(f"[STEP 0] Final MBU mode: {info['mbu_mode']}")
    return info


# =============================================================================
# STEP 1: Load & Cache Real FeMoCo Reference + Pair-Space Spectral Analysis
# =============================================================================


def load_femoco() -> dict[str, Any]:
    cache_path = WORK_DIR / "femoco_cache.npz"
    eigh_path = WORK_DIR / "femoco_eigh.npz"
    t0 = time.time()
    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        ref = {
            "orbitals": int(c["orbitals"]),
            "electrons": int(c["electrons"]),
            "ecore": float(c["ecore"]),
            "oei": c["oei"],
            "tei": c["tei"],
            "h1_thc": c["h1_thc"],
        }
        S = c["S"]
        beta_1 = float(c["beta_1"])
        H1_I_fixed = c["H1_I"]
        Hsym_lower_fixed = c["Hsym_lower"]
        print(f"[STEP 1] Loaded cached FeMoCo reference in {time.time() - t0:.2f}s")
    else:
        print("[STEP 1] Parsing 128 MB FeMoCo76o113e.fcidump via official reference.py...")
        ref = load_reference(check_fcidump())
        fs = load_fixed_shifts()
        H1_I_fixed = fs["H1_I"]
        Hsym_lower_fixed = fs["Hsym_lower"]
        S = np.asarray(symmetric_from_lower(Hsym_lower_fixed, ORBITALS), dtype=np.float64)
        beta_1 = float(H1_I_fixed) - 0.5 * float(np.trace(S))
        np.savez(
            cache_path,
            orbitals=ref["orbitals"],
            electrons=ref["electrons"],
            ecore=ref["ecore"],
            oei=ref["oei"],
            tei=ref["tei"],
            h1_thc=ref["h1_thc"],
            S=S,
            beta_1=beta_1,
            H1_I=H1_I_fixed,
            Hsym_lower=Hsym_lower_fixed,
        )
        print(f"[STEP 1] Cached FeMoCo reference in {time.time() - t0:.2f}s")

    if eigh_path.exists():
        e = np.load(eigh_path, allow_pickle=False)
        G_target = e["G_target"]
        evals_desc = e["evals_desc"]
        evecs_desc = e["evecs_desc"]
        print(f"[STEP 1] Loaded cached G_target eigendecomposition ({M_PAIRS}x{M_PAIRS})")
    else:
        t1 = time.time()
        tei_sym = ref["tei"][TRIL_ROWS, TRIL_COLS, :, :][:, TRIL_ROWS, TRIL_COLS].copy()
        s_vec = S[TRIL_ROWS, TRIL_COLS]
        i_vec = (TRIL_ROWS == TRIL_COLS).astype(np.float64)
        tei_sym += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
        G_target = (VOIGT_SCALE[:, None] * tei_sym) * VOIGT_SCALE[None, :]
        G_target = 0.5 * (G_target + G_target.T)
        evals, evecs = scipy.linalg.eigh(G_target)
        evals_desc = evals[::-1].copy()
        evecs_desc = evecs[:, ::-1].copy()
        np.savez(eigh_path, G_target=G_target, evals_desc=evals_desc, evecs_desc=evecs_desc)
        print(f"[STEP 1] Computed & cached G_target eigendecomposition in {time.time() - t1:.2f}s")

    # Print exact spectral report
    neg_mask = evals_desc < 0
    neg_norm = float(np.sqrt(np.sum(evals_desc[neg_mask] ** 2)))
    tot2 = float(np.sum(evals_desc ** 2))
    cum2 = np.cumsum(np.maximum(evals_desc, 0.0) ** 2)
    errs_mha = np.sqrt(np.maximum(0.0, tot2 - cum2)) * 1e3
    print(f"[STEP 1] G_target: ||G||_F={math.sqrt(tot2):.6f}, max_ev={evals_desc[0]:.6f}, min_ev={evals_desc[-1]:.6f}, n_neg={int(neg_mask.sum())}, ||neg||_F={neg_norm*1e3:.4f} mHa")
    for K in (50, 100, 150, 200, 300, 400, 500, 700, 1000, 1500):
        print(f"  Rank K={K:4d}: ev={evals_desc[K-1]:10.6f}, min_PSD_err2={errs_mha[K-1]:8.4f} mHa")
    rank_thresholds = {}
    for thr in (20.0, 18.0, 15.0, 12.0, 10.0, 5.0):
        idx = int(np.searchsorted(-errs_mha, -thr))
        rank_thresholds[thr] = min(idx + 1, M_PAIRS)
        print(f"  Min rank for <= {thr:4.1f} mHa: K={rank_thresholds[thr]} (err2={errs_mha[rank_thresholds[thr]-1]:.4f} mHa)")

    return {
        "ref": ref,
        "S": S,
        "beta_1": beta_1,
        "H1_I_fixed": H1_I_fixed,
        "Hsym_lower_fixed": Hsym_lower_fixed,
        "G_target": G_target,
        "evals_desc": evals_desc,
        "evecs_desc": evecs_desc,
        "rank_thresholds": rank_thresholds,
        "h1_base": ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1),
    }


def X_to_voigt(X: np.ndarray) -> np.ndarray:
    """Pack symmetric (..., N, N) tensor to isometric Voigt (..., 2926)."""
    return X[..., TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE


def voigt_to_sym(v: np.ndarray) -> np.ndarray:
    """Unpack isometric Voigt (2926,) vector to symmetric (N, N) matrix."""
    mat = np.zeros((N, N), dtype=np.float64)
    mat[TRIL_ROWS, TRIL_COLS] = v / VOIGT_SCALE
    return mat + mat.T - np.diag(np.diag(mat))


def fast_eval_factors(
    U: np.ndarray,
    w: np.ndarray,
    W: np.ndarray,
    ctx: dict[str, Any],
) -> dict[str, float]:
    """Fast exact evaluation of (error_2, Lambda, lam_h1, lam_h2, E_SOS, E_gap, lambda_eff) in pair space."""
    R, B, C = w.shape
    U_n = U / np.linalg.norm(U, axis=2, keepdims=True)
    X = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    Xv = X_to_voigt(X).reshape(R * C, M_PAIRS)
    G_approx = Xv.T @ Xv
    error_2 = float(np.linalg.norm(G_approx - ctx["G_target"]))

    h1_p = ctx["h1_base"] - np.einsum("rc,rcpq->pq", W, X, optimize=True)
    ev = np.linalg.eigvalsh(h1_p)
    lam_h1 = float(np.sum(np.abs(ev)))
    lam_h2 = lambda_h2(w, W)
    Lam = lam_h1 + lam_h2
    E_gap = float(ctx["C0_gap"] + (lam_h1 - np.sum(ev)) + 0.5 * np.sum(W ** 2))
    E_SOS = float(UPPER_ENERGY - E_gap)
    rad = E_gap * (2.0 * Lam - E_gap)
    lam_eff = math.sqrt(rad) if (E_gap > 0.0 and rad > 0.0) else float("inf")
    return {
        "error_2": error_2,
        "Lambda": Lam,
        "lam_h1": lam_h1,
        "lam_h2": lam_h2,
        "E_SOS": E_SOS,
        "E_gap": E_gap,
        "lambda_eff": lam_eff,
    }


# =============================================================================
# STEP 2: Exact O(C) Jacobi Mixing + Globally Convex W Optimization + (R,B,C) Search
# =============================================================================


def optimize_orthogonal_Q(w: np.ndarray, W: np.ndarray, sweeps: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Theorem 1A: Exact O(C) Jacobi rotations minimizing lambda_h2 with ZERO change to error_2/h1'/E_gap."""
    R, B, C = w.shape
    if C <= 1:
        return w.copy(), W.copy()
    w_out = w.copy()
    W_out = W.copy()
    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 33)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    for rho in range(R):
        # M has shape (B+1, C): first B rows are w[rho], last row is W[rho] + sum_b w[rho]
        M = np.vstack([w_out[rho], (W_out[rho] + np.sum(w_out[rho], axis=0))[None, :]])
        W_vec = W_out[rho].copy()
        for _ in range(sweeps):
            improved = False
            for i in range(C - 1):
                for j in range(i + 1, C):
                    u = M[:, i]
                    v = M[:, j]
                    # Vectorized grid evaluation of ||u cos + v sin||_1^2 + ||-u sin + v cos||_1^2
                    # Shape: (B+1, 33)
                    up = u[:, None] * cos_a[None, :] + v[:, None] * sin_a[None, :]
                    vp = -u[:, None] * sin_a[None, :] + v[:, None] * cos_a[None, :]
                    vals = np.sum(np.abs(up), axis=0) ** 2 + np.sum(np.abs(vp), axis=0) ** 2
                    best_idx = int(np.argmin(vals))
                    base_val = vals[16]  # phi = 0
                    if vals[best_idx] + 1e-11 < base_val:
                        # Local golden-section refinement around best angle
                        lo = angles[max(0, best_idx - 1)]
                        hi = angles[min(len(angles) - 1, best_idx + 1)]
                        phi_best = angles[best_idx]
                        val_best = float(vals[best_idx])
                        for _ref in range(6):
                            m1 = lo + 0.381966 * (hi - lo)
                            m2 = hi - 0.381966 * (hi - lo)
                            c1, s1 = math.cos(m1), math.sin(m1)
                            v1 = float(np.sum(np.abs(u * c1 + v * s1)) ** 2 + np.sum(np.abs(-u * s1 + v * c1)) ** 2)
                            c2, s2 = math.cos(m2), math.sin(m2)
                            v2 = float(np.sum(np.abs(u * c2 + v * s2)) ** 2 + np.sum(np.abs(-u * s2 + v * c2)) ** 2)
                            if v1 < v2:
                                hi = m2
                                if v1 < val_best:
                                    val_best, phi_best = v1, m1
                            else:
                                lo = m1
                                if v2 < val_best:
                                    val_best, phi_best = v2, m2
                        c, s = math.cos(phi_best), math.sin(phi_best)
                        M[:, i], M[:, j] = u * c + v * s, -u * s + v * c
                        wi, wj = W_vec[i], W_vec[j]
                        W_vec[i], W_vec[j] = wi * c + wj * s, -wi * s + wj * c
                        improved = True
            if not improved:
                break
        w_out[rho] = M[:B]
        W_out[rho] = W_vec
    return w_out, W_out


def optimize_W_convex(
    U: np.ndarray,
    w: np.ndarray,
    W_init: np.ndarray,
    ctx: dict[str, Any],
    lam_margin: float = 49.25,
    gap_margin: float = 3.925,
    maxiter: int = 120,
) -> np.ndarray:
    """Theorem 1B: Globally convex smoothed L-BFGS-B optimization of W minimizing lambda_eff (error_2 frozen)."""
    R, B, C = w.shape
    U_n = U / np.linalg.norm(U, axis=2, keepdims=True)
    X = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    X_flat = X.reshape(R * C, N * N)
    s_rc = np.sum(w, axis=1).reshape(R * C)
    a_rc = np.sum(np.abs(w), axis=1).reshape(R * C)
    h1_base = ctx["h1_base"]
    C0_gap = ctx["C0_gap"]

    W_cur = W_init.reshape(R * C).copy()
    for eps, iters in ((1e-2, maxiter // 2), (1e-4, maxiter // 2)):
        def obj_and_grad(W_vec: np.ndarray) -> tuple[float, np.ndarray]:
            h1_p = h1_base - (W_vec @ X_flat).reshape(N, N)
            h1_p = 0.5 * (h1_p + h1_p.T)
            ev, V = np.linalg.eigh(h1_p)
            abs_ev = np.sqrt(ev * ev + eps * eps)
            sgn_ev = ev / abs_ev

            lam_h1 = float(np.sum(abs_ev))
            tr_h1 = float(np.sum(ev))

            u = W_vec + s_rc
            abs_u = np.sqrt(u * u + eps * eps)
            sgn_u = u / abs_u
            term = abs_u + a_rc
            lam_h2 = float(0.25 * np.sum(term * term))
            Lam = lam_h1 + lam_h2

            E_gap = float(C0_gap + (lam_h1 - tr_h1) + 0.5 * np.sum(W_vec * W_vec))
            rad = max(1e-6, E_gap * (2.0 * Lam - E_gap))
            lam_eff = math.sqrt(rad)

            # Soft-barrier penalties for strict floors
            pen = 0.0
            d_Lam_pen = 0.0
            d_gap_pen = 0.0
            if Lam < lam_margin:
                diff = lam_margin - Lam
                pen += 200.0 * diff * diff
                d_Lam_pen -= 400.0 * diff
            if E_gap < gap_margin:
                diff = gap_margin - E_gap
                pen += 5000.0 * diff * diff
                d_gap_pen -= 10000.0 * diff
            if E_gap > 1.9 * Lam:
                diff = E_gap - 1.9 * Lam
                pen += 500.0 * diff * diff
                d_gap_pen += 1000.0 * diff
                d_Lam_pen -= 1900.0 * diff

            d_lam_eff_d_Lam = E_gap / lam_eff
            d_lam_eff_d_gap = (Lam - E_gap) / lam_eff
            c_Lam = d_lam_eff_d_Lam + d_Lam_pen
            c_gap = d_lam_eff_d_gap + d_gap_pen

            # Gradients w.r.t. h1_p:
            # d(lam_h1)/d(h1_p) = V diag(sgn_ev) V^T
            # d(lam_h1 - tr_h1)/d(h1_p) = V diag(sgn_ev - 1) V^T
            w_eig = c_Lam * sgn_ev + c_gap * (sgn_ev - 1.0)
            G_h1 = (V * w_eig[None, :]) @ V.T
            # h1_p = h1_base - sum_k W_k X_k  =>  d/dW_k = -Tr(G_h1 X_k)
            grad = -(X_flat @ G_h1.ravel())
            grad += c_Lam * (0.5 * term * sgn_u)
            grad += c_gap * W_vec
            return float(lam_eff + pen), grad

        res = scipy.optimize.minimize(
            obj_and_grad,
            W_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": iters, "ftol": 1e-11},
        )
        W_cur = res.x

    return W_cur.reshape(R, C)


def optimize_Q_and_W_alternating(
    U: np.ndarray,
    w: np.ndarray,
    W: np.ndarray,
    ctx: dict[str, Any],
    rounds: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    w_cur, W_cur = w.copy(), W.copy()
    for _ in range(rounds):
        w_cur, W_cur = optimize_orthogonal_Q(w_cur, W_cur, sweeps=3)
        W_cur = optimize_W_convex(U, w_cur, W_cur, ctx, maxiter=100)
    w_cur, W_cur = optimize_orthogonal_Q(w_cur, W_cur, sweeps=3)
    return w_cur, W_cur


def refit_w_given_U_and_targets(U_rho: np.ndarray, X_targets: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """Exact least-squares w (B, C) minimizing sum_c ||sum_b w_bc u_b u_b^T - X_c||_F^2."""
    U_n = U_rho / np.linalg.norm(U_rho, axis=1, keepdims=True)
    P = (U_n @ U_n.T) ** 2
    # RHS[b, c] = u_b^T X_c u_b
    RHS = np.einsum("bp,cpq,bq->bc", U_n, X_targets, U_n, optimize=True)
    P_reg = P + ridge * np.eye(P.shape[0])
    return scipy.linalg.solve(P_reg, RHS, assume_a="pos")


def compress_from_baseline(
    U_base: np.ndarray,
    w_base: np.ndarray,
    W_base: np.ndarray,
    ctx: dict[str, Any],
) -> list[dict[str, Any]]:
    """Track A: Exact copy-Gram SVD, group pruning, basis pruning & refit from official baseline."""
    R0, B0, C0 = w_base.shape
    U0 = U_base / np.linalg.norm(U_base, axis=2, keepdims=True)
    X0 = np.einsum("rbp,rbq,rbc->rcpq", U0, U0, w_base, optimize=True)
    X0 = np.tril(X0) + np.swapaxes(np.tril(X0, k=-1), -1, -2)

    # 1. Per-rho Frobenius energy and exact copy-Gram SVD ordering
    rho_energy = np.sum(X0 ** 2, axis=(1, 2, 3))
    rho_order = np.argsort(-rho_energy)
    print(f"[TRACK A] Per-rho ||X_rho||_F^2: top5={np.round(rho_energy[rho_order[:5]], 3)}, bottom5={np.round(rho_energy[rho_order[-5:]], 5)}")

    # Pre-rotate each rho into its exact copy-Gram principal basis
    w_svd = np.zeros_like(w_base)
    W_svd = np.zeros_like(W_base)
    copy_svals = np.zeros((R0, C0))
    for rho in range(R0):
        P = (U0[rho] @ U0[rho].T) ** 2
        K = w_base[rho].T @ P @ w_base[rho]
        K = 0.5 * (K + K.T)
        ev, Q = np.linalg.eigh(K)
        idx = np.argsort(-ev)
        ev = np.maximum(ev[idx], 0.0)
        Q = Q[:, idx]
        copy_svals[rho] = ev
        w_svd[rho] = w_base[rho] @ Q
        W_svd[rho] = W_base[rho] @ Q

    print(f"[TRACK A] Median copy Gram eigenvalues at c=0,10,20,30,40,50,59: "
          f"{[round(float(np.median(copy_svals[:, c])), 6) for c in (0, 10, 20, 30, 40, 50, 59)]}")

    # Test grid of compressed (R, B, C) shapes
    candidates = []
    shapes = [
        (65, 60, 60),
        (65, 60, 40),
        (65, 60, 32),
        (65, 60, 24),
        (65, 48, 32),
        (65, 48, 24),
        (65, 40, 24),
        (60, 48, 32),
        (52, 48, 32),
        (48, 56, 32),
        (48, 48, 32),
        (40, 56, 32),
        (36, 56, 32),
        (32, 60, 36),
        (32, 56, 32),
        (32, 48, 32),
        (24, 60, 40),
    ]
    for R, B, C in shapes:
        if R > R0 or B > B0 or C > C0:
            continue
        kept_rhos = rho_order[:R]
        U_sub = np.zeros((R, B, N), dtype=np.float64)
        w_sub = np.zeros((R, B, C), dtype=np.float64)
        W_sub = W_svd[kept_rhos, :C].copy()
        for ir, rho in enumerate(kept_rhos):
            w_r = w_svd[rho, :, :C]
            if B == B0:
                U_sub[ir] = U0[rho]
                w_sub[ir] = w_r
            else:
                # Score basis vectors by L2 weight energy across kept copies
                b_scores = np.sum(w_r ** 2, axis=1)
                kept_b = np.argsort(-b_scores)[:B]
                U_sub[ir] = U0[rho, kept_b]
                # Refit w onto the kept X targets of this rho!
                X_tgt = np.einsum("bp,bq,bc->cpq", U0[rho], U0[rho], w_r, optimize=True)
                w_sub[ir] = refit_w_given_U_and_targets(U_sub[ir], X_tgt, ridge=1e-9)

        m = fast_eval_factors(U_sub, w_sub, W_sub, ctx)
        status = "OK" if m["error_2"] <= 0.0185 else "HIGH_ERR"
        print(f"  [TRACK A] ({R:2d},{B:2d},{C:2d}) err2={m['error_2']*1e3:7.3f} mHa | Lam={m['Lambda']:7.2f} gap={m['E_gap']:.4f} lam_eff={m['lambda_eff']:6.2f} [{status}]")
        if m["error_2"] <= 0.0185:
            candidates.append({"name": f"base_{R}_{B}_{C}", "U": U_sub, "w": w_sub, "W": W_sub, "metrics": m})
    return candidates


def build_fresh_dfthc_from_G(
    ctx: dict[str, Any],
    R: int,
    B: int,
    C: int,
    n_als_iters: int = 12,
) -> dict[str, Any] | None:
    """Track B: Fresh spectral-clustered DF-THC directly from G_target's leading eigenmodes."""
    K = min(R * C, M_PAIRS)
    evals = ctx["evals_desc"][:K]
    pos = evals > 0
    K_eff = int(np.sum(pos))
    if K_eff == 0:
        return None
    evecs = ctx["evecs_desc"][:, :K_eff]
    evals = evals[:K_eff]

    # Build symmetric matrices X_k = sqrt(ev_k) * mat(evec_k) and orbital density profiles d_k(p)
    X_all = np.zeros((K_eff, N, N), dtype=np.float64)
    profiles = np.zeros((K_eff, N), dtype=np.float64)
    for k in range(K_eff):
        mat = voigt_to_sym(evecs[:, k] * math.sqrt(float(evals[k])))
        X_all[k] = mat
        prof = np.sum(mat * mat, axis=1)
        nrm = float(np.linalg.norm(prof))
        profiles[k] = prof / (nrm + 1e-15)

    # Balanced clustering of K_eff modes into R groups of capacity <= C
    # Seed R centroids by farthest-first traversal on highest-energy modes
    centroids = np.zeros((R, N), dtype=np.float64)
    chosen = [0]
    centroids[0] = profiles[0]
    for r in range(1, R):
        sims = profiles[: min(K_eff, max(R * 4, 200))] @ centroids[:r].T
        max_sim = np.max(sims, axis=1)
        max_sim[chosen] = 2.0
        nxt = int(np.argmin(max_sim))
        chosen.append(nxt)
        centroids[r] = profiles[nxt]

    groups: list[list[int]] = [[] for _ in range(R)]
    # Assign highest-energy modes first to best centroid with room < C
    for k in range(K_eff):
        sims = centroids @ profiles[k]
        order = np.argsort(-sims)
        for r in order:
            if len(groups[r]) < C:
                groups[r].append(k)
                # Running centroid update
                centroids[r] = 0.85 * centroids[r] + 0.15 * profiles[k]
                centroids[r] /= float(np.linalg.norm(centroids[r])) + 1e-15
                break

    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)
    W_out = np.zeros((R, C), dtype=np.float64)

    for r in range(R):
        idxs = groups[r]
        c_len = len(idxs)
        if c_len == 0:
            U_out[r] = np.eye(N)[:B]
            continue
        X_grp = X_all[idxs]  # (c_len, N, N)
        # Collect weighted eigenvectors of all matrices in group
        cand_vecs = []
        cand_weights = []
        for mat in X_grp:
            ev_m, V_m = np.linalg.eigh(mat)
            order = np.argsort(-np.abs(ev_m))
            for idx_e in order[: min(N, max(8, B // max(1, c_len) + 4))]:
                if abs(ev_m[idx_e]) > 1e-6:
                    cand_vecs.append(V_m[:, idx_e])
                    cand_weights.append(abs(ev_m[idx_e]))
        cand_vecs_arr = np.asarray(cand_vecs, dtype=np.float64)  # (M_c, N)
        cand_w_arr = np.asarray(cand_weights, dtype=np.float64)

        # Pivoted QR on weighted rank-1 projectors in Voigt space (or greedy farthest weighted selection)
        # Use column-pivoted QR on transposed weighted rank-1 Voigt vectors!
        if len(cand_vecs_arr) <= B:
            U_r = np.zeros((B, N), dtype=np.float64)
            U_r[: len(cand_vecs_arr)] = cand_vecs_arr
            for extra in range(len(cand_vecs_arr), B):
                U_r[extra, extra % N] = 1.0
        else:
            # Cap candidate pool to top min(len, 4*B) by weight for fast pivoted QR
            top_m = min(len(cand_vecs_arr), max(4 * B, 200))
            top_idx = np.argsort(-cand_w_arr)[:top_m]
            V_pool = cand_vecs_arr[top_idx]
            w_pool = cand_w_arr[top_idx]
            # Projectors in reduced sketch or exact pairwise inner product Gram P_ij = (v_i . v_j)^2
            # Pivoted Cholesky on diag(w_pool) * (V_pool @ V_pool.T)^2 * diag(w_pool)!
            P_pool = (V_pool @ V_pool.T) ** 2
            diag_res = (w_pool ** 2) * np.diag(P_pool)
            selected = []
            L_chol = np.zeros((top_m, B), dtype=np.float64)
            for b_i in range(B):
                piv = int(np.argmax(diag_res))
                if diag_res[piv] <= 1e-14:
                    # Pick any unselected vector
                    for cand_j in range(top_m):
                        if cand_j not in selected:
                            piv = cand_j
                            break
                    selected.append(piv)
                    continue
                selected.append(piv)
                col = (w_pool * w_pool[piv]) * P_pool[:, piv]
                if b_i > 0:
                    col = col - L_chol[:, :b_i] @ L_chol[piv, :b_i]
                denom = math.sqrt(max(1e-18, float(col[piv])))
                L_chol[:, b_i] = col / denom
                diag_res = np.maximum(0.0, diag_res - L_chol[:, b_i] ** 2)
                diag_res[piv] = -1.0
            U_r = V_pool[selected].copy()

        # Alternating LS for w + Adam on S^{N-1} for U_r
        w_r = refit_w_given_U_and_targets(U_r, X_grp, ridge=1e-8)
        m_adam = np.zeros_like(U_r)
        v_adam = np.zeros_like(U_r)
        lr = 0.04
        for it in range(1, n_als_iters + 1):
            # Gradient w.r.t. U_r of 0.5 * sum_c ||sum_b w_bc u_b u_b^T - X_c||_F^2
            X_rec = np.einsum("bp,bq,bc->cpq", U_r, U_r, w_r, optimize=True)
            E = X_rec - X_grp  # (c_len, N, N)
            grad = 2.0 * np.einsum("bc,cpq,bq->bp", w_r, E, U_r, optimize=True)
            # Project gradient onto tangent space of unit sphere S^{N-1}
            grad -= np.sum(grad * U_r, axis=1, keepdims=True) * U_r
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            m_hat = m_adam / (1.0 - 0.9 ** it)
            v_hat = v_adam / (1.0 - 0.999 ** it)
            U_r = U_r - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            U_r /= np.linalg.norm(U_r, axis=1, keepdims=True)
            if it % 3 == 0 or it == n_als_iters:
                w_r = refit_w_given_U_and_targets(U_r, X_grp, ridge=1e-8)

        U_out[r] = U_r
        w_out[r, :, :c_len] = w_r
        W_out[r, :c_len] = -np.sum(w_r, axis=0)  # trace-canceling initial W

    m = fast_eval_factors(U_out, w_out, W_out, ctx)
    print(f"  [TRACK B] Fresh ({R:2d},{B:3d},{C:3d}) err2={m['error_2']*1e3:7.3f} mHa | init Lam={m['Lambda']:7.2f} gap={m['E_gap']:.4f} lam_eff={m['lambda_eff']:6.2f}")
    return {"name": f"fresh_{R}_{B}_{C}", "U": U_out, "w": w_out, "W": W_out, "metrics": m}


# =============================================================================
# STEP 3: Optimal Cluster Tree, 1-Bit Sign-Gauge, Hard+Soft Don't-Cares & TSP
# =============================================================================


def build_cluster_mst_tree(U: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cluster-rooted Maximum Spanning Tree on orbital co-occurrence with cluster-contiguous edge ordering."""
    U_n = U / np.linalg.norm(U, axis=2, keepdims=True)
    # Importance weight per vector
    vec_w = np.sqrt(np.sum(w ** 2, axis=2) + 1e-12)  # (R, B)
    abs_U = np.abs(U_n)
    # Orbital co-occurrence affinity A_pq
    A = np.einsum("rb,rbp,rbq->pq", vec_w, abs_U, abs_U, optimize=True)
    np.fill_diagonal(A, 0.0)

    # Prim's Maximum Spanning Tree rooted at 0
    in_tree = {0}
    children: dict[int, list[int]] = {i: [] for i in range(N)}
    while len(in_tree) < N:
        best_w = -1.0
        best_edge = (0, 0)
        for u in in_tree:
            for v in range(N):
                if v not in in_tree and A[u, v] > best_w:
                    best_w = float(A[u, v])
                    best_edge = (u, v)
        p, c = best_edge
        in_tree.add(c)
        children[p].append(c)

    # Order edges in DFS cluster-contiguous order (parent always before child!)
    edges = []
    # Sort children by subtree size ascending so compact clusters stay tightly grouped in batches
    sub_size = [1] * N

    def calc_size(u: int) -> int:
        s = 1
        for c in children[u]:
            s += calc_size(c)
        sub_size[u] = s
        return s

    calc_size(0)
    stack = [0]
    while stack:
        u = stack.pop()
        # Push larger subtrees first so smaller subtrees are emitted contiguously first
        ch = sorted(children[u], key=lambda x: -sub_size[x])
        for c in reversed(ch):
            edges.append((u, c))
        for c in ch:
            stack.append(c)
    return np.asarray(edges, dtype=np.int64)


def encode_vectors_gauge_a(
    vectors: np.ndarray,
    tree_edges: np.ndarray,
    brot: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 2: Exact 1-bit sign-gauge elimination (theta in [0, pi) => MSB identically 0).

    Returns:
      words: (A, 75) int64 in [0, 2^(brot-1) - 1]
      exact_free: (A, 75) bool (True where forward decoded amplitude before edge is strictly 0)
      local_amp: (A, 75) float64 (amplitude flowing into edge t during forward decoding)
    """
    A = vectors.shape[0]
    half_scale = 1 << (brot - 1)
    a = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    a = a.copy()
    words = np.zeros((A, N - 1), dtype=np.int64)

    for t in range(N - 2, -1, -1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        x = a[:, p]
        y = a[:, c]
        r = np.hypot(x, y)
        # Flip sign of r whenever y < 0 or (y == 0 and x < 0) so theta in [0, pi]
        flip = (y < 0.0) | ((y == 0.0) & (x < 0.0))
        r_s = np.where(flip, -r, r)
        theta = np.where(r == 0.0, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        w = np.rint((theta / math.pi) * half_scale).astype(np.int64)
        # Map w == half_scale (theta == pi) cleanly to w == 0 by flipping r_s!
        at_pi = w >= half_scale
        w = np.where(at_pi, 0, w)
        r_s = np.where(at_pi, -r_s, r_s)
        w = np.where(r == 0.0, 0, w)
        words[:, t] = w
        a[:, p] = r_s
        a[:, c] = 0.0

    # Exact forward propagation to detect exact zero-amplitude don't-cares AND local Jacobian amplitudes!
    v = np.zeros((A, N), dtype=np.float64)
    v[:, 0] = 1.0
    exact_free = np.zeros((A, N - 1), dtype=bool)
    local_amp = np.zeros((A, N - 1), dtype=np.float64)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp = v[:, p].copy()
        vc = v[:, c].copy()
        amp = np.hypot(vp, vc)
        local_amp[:, t] = amp
        exact_free[:, t] = (vp == 0.0) & (vc == 0.0)
        theta = math.pi * (words[:, t] / float(half_scale))
        ct = np.cos(theta)
        st = np.sin(theta)
        v[:, p] = ct * vp - st * vc
        v[:, c] = st * vp + ct * vc

    return words, exact_free, local_amp


def sparsify_vectors_for_budget(
    U: np.ndarray,
    w: np.ndarray,
    W: np.ndarray,
    ctx: dict[str, Any],
    max_err2: float = 0.0170,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hard-threshold weak vector tails & refit w within error_2 budget to create massive zero-subtrees!"""
    R, B, C = w.shape
    U_best = U / np.linalg.norm(U, axis=2, keepdims=True)
    w_best = w.copy()
    X_orig = np.einsum("rbp,rbq,rbc->rcpq", U_best, U_best, w_best, optimize=True)
    X_orig = np.tril(X_orig) + np.swapaxes(np.tril(X_orig, k=-1), -1, -2)

    for thr in (0.08, 0.06, 0.045, 0.035, 0.025, 0.015, 0.008):
        U_try = U_best.copy()
        mask = np.abs(U_try) < thr
        # Keep at least the max-magnitude entry in every row
        argmax_idx = np.argmax(np.abs(U_try), axis=2)
        for r in range(R):
            for b in range(B):
                mask[r, b, argmax_idx[r, b]] = False
        U_try[mask] = 0.0
        U_try /= np.linalg.norm(U_try, axis=2, keepdims=True)
        w_try = np.zeros_like(w_best)
        for r in range(R):
            w_try[r] = refit_w_given_U_and_targets(U_try[r], X_orig[r], ridge=1e-8)
        m = fast_eval_factors(U_try, w_try, W, ctx)
        if m["error_2"] <= max_err2:
            zero_frac = float(np.mean(U_try == 0.0))
            print(f"  [SPARSIFY] thr={thr:.3f} ACCEPTED: zero_frac={100*zero_frac:.1f}%, err2={m['error_2']*1e3:.3f} mHa")
            W_try = optimize_W_convex(U_try, w_try, W, ctx, maxiter=80)
            w_try, W_try = optimize_orthogonal_Q(w_try, W_try, sweeps=2)
            return U_try, w_try, W_try
    return U_best, w_best, W.copy()


def permute_addresses_complementary(
    U: np.ndarray,
    w: np.ndarray,
    W: np.ndarray,
    one_body_vecs: np.ndarray,
    tree_edges: np.ndarray,
    brot: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Breakthrough 4: Legal complementary-support permutation of (0..75), (rho), and (b within rho)."""
    R, B, C = w.shape
    # Encode first to get exact care masks (A, 75)
    all_vecs = np.vstack([one_body_vecs, U.reshape(R * B, N)])
    _, free_mask, _ = encode_vectors_gauge_a(all_vecs, tree_edges, brot)
    care = (~free_mask).astype(np.uint8)  # (A, 75)

    def _order_block_complementary(care_sub: np.ndarray) -> np.ndarray:
        """Greedy complementary-support ordering: pair disjoint cares in adjacent 2-blocks."""
        m = care_sub.shape[0]
        if m <= 2:
            return np.arange(m)
        # Sort by care popcount descending, then pair each heavy row with minimum-overlap partner!
        pop = care_sub.sum(axis=1)
        remaining = list(np.argsort(-pop))
        used = np.zeros(m, dtype=bool)
        order = []
        # Precompute overlap matrix
        ov = care_sub.astype(np.int32) @ care_sub.astype(np.int32).T
        for idx in remaining:
            if used[idx]:
                continue
            used[idx] = True
            order.append(idx)
            # Find unused partner minimizing overlap with idx
            best_j = -1
            best_ov = 10 ** 9
            for j in remaining:
                if not used[j]:
                    if ov[idx, j] < best_ov:
                        best_ov = int(ov[idx, j])
                        best_j = j
                        if best_ov == 0:
                            break
            if best_j >= 0:
                used[best_j] = True
                order.append(best_j)
        return np.asarray(order, dtype=np.int64)

    # Permute one-body rows 0..75
    p1 = _order_block_complementary(care[:N])
    one_body_out = one_body_vecs[p1]

    # Permute b within each rho
    U_out = U.copy()
    w_out = w.copy()
    W_out = W.copy()
    for r in range(R):
        c_r = care[N + r * B : N + (r + 1) * B]
        pb = _order_block_complementary(c_r)
        U_out[r] = U[r, pb]
        w_out[r] = w[r, pb]

    # Permute rho order by complementary mean care profile
    rho_care = (care[N:].reshape(R, B, N - 1).mean(axis=1) > 0.25).astype(np.uint8)
    pr = _order_block_complementary(rho_care)
    return U_out[pr], w_out[pr], W_out[pr], one_body_out


# =============================================================================
# STEP 4: Multi-Strategy ANGLE_k Compiler (Decision Tree, Davio FPRM, Folded MBU)
# =============================================================================


def fast_mobius_anf(F: np.ndarray, n: int) -> np.ndarray:
    """Fast Mobius transform over GF(2)^n. F has shape (2^n, M) uint8."""
    anf = F.copy()
    M = F.shape[1]
    for bit in range(n):
        step = 1 << bit
        view = anf.reshape(-1, 2, step, M)
        view[:, 1] ^= view[:, 0]
    return anf


def davio_complete(V: np.ndarray, C: np.ndarray, bit_order: list[int]) -> np.ndarray:
    """Recursive Davio don't-care completion minimizing active PPRM monomials across M output bits.

    V, C have shape (2^n, M) uint8 (C=1 means CARE, C=0 means DON'T-CARE).
    """
    n_rows, M = V.shape
    if n_rows == 1:
        return (V & C).copy()

    # Work recursively along bit_order (MSB-first in bit_order)
    def _rec(v_sub: np.ndarray, c_sub: np.ndarray, bits_left: list[int]) -> np.ndarray:
        if not bits_left:
            return (v_sub & c_sub).copy()
        b = bits_left[0]
        rest = bits_left[1:]
        # Split along local bit index b in remaining shape
        # We re-index by reshaping around stride = 1 << b
        cur_n = len(bits_left)
        # Simpler & super fast: bit_order is always applied by permuting axes once outside!
        half = v_sub.shape[0] >> 1
        v0, v1 = v_sub[:half], v_sub[half:]
        c0, c1 = c_sub[:half], c_sub[half:]
        ch = c0 & c1
        vh = (v0 ^ v1) & ch
        if not np.any(ch):
            H = np.zeros_like(v0)
        else:
            H = _rec(vh, ch, rest)
        cg = c0 | c1
        vg = np.where(c0.astype(bool), v0, v1 ^ H)
        G = _rec(vg, cg, rest)
        return np.vstack([G, G ^ H])

    # Permute input bits so bit_order[0] is the highest bit, ..., bit_order[-1] is bit 0
    n = len(bit_order)
    # Index axis mapping: standard array index has shape (2,)*n with axis 0 = bit (n-1), axis (n-1) = bit 0
    perm_axes = [n - 1 - b for b in bit_order] + [n]
    inv_perm = np.argsort(perm_axes)
    V_p = V.reshape((2,) * n + (M,)).transpose(perm_axes).reshape(1 << n, M)
    C_p = C.reshape((2,) * n + (M,)).transpose(perm_axes).reshape(1 << n, M)
    F_p = _rec(V_p, C_p, list(range(n)))
    F = F_p.reshape((2,) * n + (M,)).transpose(inv_perm).reshape(1 << n, M)
    return F


def count_pprm_trie_toffolis(anf: np.ndarray, n: int, bit_order: list[int]) -> int:
    """Exact number of init_and Toffolis of the PPRM prefix trie for a given variable order."""
    active_masks = np.flatnonzero(np.any(anf, axis=1))
    # Collect all prefix masks of popcount >= 2 in bit_order
    # Map each mask to its ordered bit tuple
    nodes: set[int] = set()
    for s in active_masks:
        s_int = int(s)
        if s_int.bit_count() < 2:
            continue
        cur = 0
        cnt = 0
        for b in bit_order:
            if (s_int >> b) & 1:
                cur |= 1 << b
                cnt += 1
                if cnt >= 2:
                    nodes.add(cur)
    return len(nodes)


def emit_pprm_trie_into_builder(
    builder: km.CircuitBuilder,
    sel_qubits: list[Any],
    out_qubits: list[Any],
    anf: np.ndarray,
    bit_order: list[int],
    anc_pool: list[Any],
    polarity_mask: int = 0,
) -> int:
    """Emit exact PPRM/FPRM prefix trie using ONLY x, cx, init_and, del_and. Returns Toffoli count."""
    n = len(sel_qubits)
    M = len(out_qubits)
    # Apply input polarity flips (0 Toffolis!)
    for b in range(n):
        if (polarity_mask >> b) & 1:
            builder.x(sel_qubits[b])

    # Degree 0 (constant)
    for m in np.flatnonzero(anf[0]):
        builder.x(out_qubits[int(m)])
    # Degree 1 (linear)
    for b in range(n):
        for m in np.flatnonzero(anf[1 << b]):
            builder.cx(sel_qubits[b], out_qubits[int(m)])

    # Build trie of all active masks with popcount >= 2
    active_masks = [int(s) for s in np.flatnonzero(np.any(anf, axis=1)) if int(s).bit_count() >= 2]
    children: dict[int, list[tuple[int, int]]] = {}  # mask -> list of (bit, child_mask)
    roots: set[int] = set()
    for s in active_masks:
        cur = 0
        first = True
        for b in bit_order:
            if (s >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    roots.add(nxt)
                    first = False
                else:
                    lst = children.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt

    toff = 0

    def _dfs(parent_mask: int, parent_q: Any, depth: int) -> None:
        nonlocal toff
        for b, child_mask in children.get(parent_mask, []):
            anc = anc_pool[depth]
            builder.init_and(parent_q, sel_qubits[b], anc)
            toff += 1
            for m in np.flatnonzero(anf[child_mask]):
                builder.cx(anc, out_qubits[int(m)])
            if child_mask in children:
                _dfs(child_mask, anc, depth + 1)
            builder.del_and(parent_q, sel_qubits[b], anc)

    for b in bit_order:
        rm = 1 << b
        if rm in roots and rm in children:
            _dfs(rm, sel_qubits[b], 0)

    # Restore input polarity flips
    for b in range(n):
        if (polarity_mask >> b) & 1:
            builder.x(sel_qubits[b])
    return toff


def compile_pprm_fprm(
    V_full: np.ndarray,
    C_full: np.ndarray,
    n: int,
    J: int,
    brot: int,
) -> tuple[km.Circuit, np.ndarray, int]:
    """Compiler 2: Don't-care Recursive-Davio FPRM Prefix Trie (uses ONLY x/cx/init_and/del_and)."""
    M = J * brot
    # Try natural order, reversed order, and greedy care-balanced polarity
    best_toff = 10 ** 9
    best_cfg = None
    best_F = None
    best_anf = None

    # Candidate bit orders (order of splitting in Davio completion)
    orders = [list(range(n - 1, -1, -1)), list(range(n))]
    # Also try a few polarity masks (0, and flipping bits where upper half has more cares than lower half)
    pol_auto = 0
    for b in range(n):
        step = 1 << b
        c_view = C_full.reshape(-1, 2, step, M)
        if int(c_view[:, 1].sum()) > int(c_view[:, 0].sum()):
            pol_auto |= 1 << b
    pols = [0] if pol_auto == 0 else [0, pol_auto]

    for pol in pols:
        if pol == 0:
            Vp, Cp = V_full, C_full
        else:
            idx = np.arange(1 << n) ^ pol
            Vp, Cp = V_full[idx], C_full[idx]
        for order in orders:
            F_p = davio_complete(Vp, Cp, order)
            anf = fast_mobius_anf(F_p, n)
            # Choose trie variable order by descending frequency in active monomials >= deg 2
            active_rows = np.flatnonzero(np.any(anf, axis=1))
            active_rows = active_rows[np.array([int(x).bit_count() >= 2 for x in active_rows], dtype=bool)]
            if len(active_rows) == 0:
                t_ord = list(range(n))
                t_cnt = 0
            else:
                freq = [int(np.sum((active_rows >> b) & 1)) for b in range(n)]
                t_ord = sorted(range(n), key=lambda b: -freq[b])
                t_cnt = count_pprm_trie_toffolis(anf, n, t_ord)
            if t_cnt < best_toff:
                best_toff = t_cnt
                best_cfg = (pol, t_ord)
                best_F = F_p if pol == 0 else F_p[np.arange(1 << n) ^ pol]
                best_anf = anf

    pol, t_ord = best_cfg
    # Compute exact max depth needed
    active_rows = np.flatnonzero(np.any(best_anf, axis=1))
    max_deg = max((int(x).bit_count() for x in active_rows), default=0)
    n_anc = max(0, max_deg - 1)

    builder = km.CircuitBuilder()
    sel = builder.create_quantum_register(n, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(builder.alloc_qubits(n_anc)) if n_anc > 0 else []
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    emit_pprm_trie_into_builder(builder, list(sel), out_q, best_anf, t_ord, anc, polarity_mask=pol)
    return builder.finish_circuit(), best_F, best_toff


def compile_adaptive_decision_tree(
    V_full: np.ndarray,
    C_full: np.ndarray,
    n: int,
    J: int,
    brot: int,
) -> tuple[km.Circuit, np.ndarray, int]:
    """Compiler 1: Adaptive-Bit-Order Don't-Care Decision Tree (constant + 1-var affine early break)."""
    M = J * brot
    F_realized = np.zeros_like(V_full)

    builder = km.CircuitBuilder()
    sel = builder.create_quantum_register(n, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc_pool = list(builder.alloc_qubits(max(1, n - 1)))
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    toff = 0

    def _consistent_const(rows: np.ndarray) -> tuple[bool, np.ndarray]:
        v_r = V_full[rows]
        c_r = C_full[rows]
        has_one = np.any((v_r == 1) & (c_r == 1), axis=0)
        has_zero = np.any((v_r == 0) & (c_r == 1), axis=0)
        if np.any(has_one & has_zero):
            return False, np.empty(0, dtype=np.uint8)
        return True, has_one.astype(np.uint8)

    def _emit_const(ctrl: Any | None, vec: np.ndarray, rows: np.ndarray) -> None:
        F_realized[rows] ^= vec[None, :]
        for m in np.flatnonzero(vec):
            if ctrl is None:
                builder.x(out_q[int(m)])
            else:
                builder.cx(ctrl, out_q[int(m)])

    def _recurse(ctrl: Any | None, rows: np.ndarray, avail_bits: list[int], depth: int) -> None:
        nonlocal toff
        if len(rows) == 0:
            return
        ok, vec = _consistent_const(rows)
        if ok:
            _emit_const(ctrl, vec, rows)
            return

        # Check if any single available bit splits into two constant halves -> 1 Toffoli Davio leaf!
        best_bit = avail_bits[0]
        best_score = 10 ** 12
        for b in avail_bits:
            mask1 = ((rows >> b) & 1).astype(bool)
            r0 = rows[~mask1]
            r1 = rows[mask1]
            ok0, v0 = _consistent_const(r0)
            ok1, v1 = _consistent_const(r1)
            if ok0 and ok1:
                # Emit v0 on ctrl, and (v0 ^ v1) on ctrl & sel[b]! Only 1 Toffoli (or 0 if ctrl is None!)
                _emit_const(ctrl, v0, rows)
                diff = v0 ^ v1
                if np.any(diff):
                    if ctrl is None:
                        _emit_const(sel[b], diff, r1)
                    else:
                        a = anc_pool[depth]
                        builder.init_and(ctrl, sel[b], a)
                        toff += 1
                        _emit_const(a, diff, r1)
                        builder.del_and(ctrl, sel[b], a)
                return
            # Score split: prefer splits that produce a constant child or minimize care collisions
            score = 0
            if not ok0:
                c0 = C_full[r0]
                v0m = V_full[r0]
                score += int(np.sum(np.any((v0m == 1) & (c0 == 1), axis=0) & np.any((v0m == 0) & (c0 == 1), axis=0))) * len(r0)
            if not ok1:
                c1 = C_full[r1]
                v1m = V_full[r1]
                score += int(np.sum(np.any((v1m == 1) & (c1 == 1), axis=0) & np.any((v1m == 0) & (c1 == 1), axis=0))) * len(r1)
            if score < best_score:
                best_score = score
                best_bit = b

        rest = [b for b in avail_bits if b != best_bit]
        mask1 = ((rows >> best_bit) & 1).astype(bool)
        r0 = rows[~mask1]
        r1 = rows[mask1]
        if ctrl is None:
            builder.x(sel[best_bit])
            _recurse(sel[best_bit], r0, rest, 0)
            builder.x(sel[best_bit])
            _recurse(sel[best_bit], r1, rest, 0)
        else:
            a = anc_pool[depth]
            builder.x(sel[best_bit])
            builder.init_and(ctrl, sel[best_bit], a)
            toff += 1
            builder.x(sel[best_bit])
            _recurse(a, r0, rest, depth + 1)
            builder.cx(ctrl, a)
            _recurse(a, r1, rest, depth + 1)
            builder.del_and(ctrl, sel[best_bit], a)

    _recurse(None, np.arange(1 << n, dtype=np.int64), list(range(n - 1, -1, -1)), 0)
    return builder.finish_circuit(), F_realized, toff


def gf2_factorize(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor binary matrix H (R, M) as (C_coord @ B_mat) % 2 with minimal rank d."""
    R_rows, M = H.shape
    uniq = np.unique(H, axis=0)
    basis = []
    pivots = []
    for row in uniq:
        r = row.copy()
        for b_row, p in zip(basis, pivots):
            if r[p]:
                r ^= b_row
        nz = np.flatnonzero(r)
        if len(nz):
            basis.append(r)
            pivots.append(int(nz[0]))
    d = len(basis)
    if d == 0:
        return np.zeros((R_rows, 0), dtype=np.uint8), np.zeros((0, M), dtype=np.uint8)
    B_mat = np.asarray(basis, dtype=np.uint8)
    C_coord = np.zeros((R_rows, d), dtype=np.uint8)
    # Express each row of H in B_mat
    H_work = H.copy()
    for j, (b_row, p) in enumerate(zip(basis, pivots)):
        hit = H_work[:, p] == 1
        if np.any(hit):
            C_coord[hit, j] = 1
            H_work[hit] ^= b_row[None, :]
    return C_coord, B_mat


def compile_folded_factored_mbu(
    V_full: np.ndarray,
    C_full: np.ndarray,
    n: int,
    J: int,
    brot: int,
    mbu_info: dict[str, Any],
) -> tuple[km.Circuit, np.ndarray, int] | None:
    """Compiler 3: 1-bit & 2-bit Folded GF(2)-Rank-Factorized PPRM + Fixed-Left/DFS-Right Half-Product MBU."""
    mode = mbu_info.get("mbu_mode")
    if not mode or n < 3:
        return None
    M = J * brot
    max_work = QUBIT_CAP - n - M
    if max_work < n + 4:
        return None

    best_est = 10 ** 9
    best_plan = None

    # Search 1-bit fold over all n selection bits
    for fold_b in range(n):
        rest_bits = [b for b in range(n) if b != fold_b]
        n1 = n - 1
        # Split table along fold_b
        idx_all = np.arange(1 << n)
        sel0 = idx_all[((idx_all >> fold_b) & 1) == 0]
        sel1 = sel0 | (1 << fold_b)
        V0, C0 = V_full[sel0], C_full[sel0]
        V1, C1 = V_full[sel1], C_full[sel1]

        Ch = C0 & C1
        Vh = (V0 ^ V1) & Ch
        ord1 = list(range(n1 - 1, -1, -1))
        H = np.zeros_like(V0) if not np.any(Ch) else davio_complete(Vh, Ch, ord1)
        Cg = C0 | C1
        Vg = np.where(C0.astype(bool), V0, V1 ^ H)
        G = davio_complete(Vg, Cg, ord1)

        C_coord, B_mat = gf2_factorize(H)
        d = B_mat.shape[0]
        # Check qubit budget: need d coord ancillas + (n1 - 1) trie ancillas during forward load
        # During phase fixup, coord ancillas are freed by HMR; half-product needs <= (2^(n1//2)-n1//2-1) + ceil(n1/2)
        n_left = n1 // 2
        n_right = n1 - n_left
        half_anc_max = (1 << n_left) - n_left - 1 + max(0, n_right - 1)
        peak_anc = max(d + max(0, n1 - 1), half_anc_max)
        if n + M + peak_anc > QUBIT_CAP:
            continue

        # Compute combined ANF for [G, C_coord]
        GC = np.hstack([G, C_coord])
        anf_gc = fast_mobius_anf(GC, n1)
        anf_c = anf_gc[:, M:]  # (2^n1, d)
        active_gc = np.flatnonzero(np.any(anf_gc, axis=1))
        active_gc2 = active_gc[np.array([int(x).bit_count() >= 2 for x in active_gc], dtype=bool)]
        if len(active_gc2) == 0:
            t_ord = list(range(n1))
            t_trie = 0
        else:
            freq = [int(np.sum((active_gc2 >> b) & 1)) for b in range(n1)]
            t_ord = sorted(range(n1), key=lambda b: -freq[b])
            t_trie = count_pprm_trie_toffolis(anf_gc, n1, t_ord)

        # Estimate exact half-product phase fixup Toffolis
        active_c = [int(s) for s in np.flatnonzero(np.any(anf_c, axis=1))]
        left_mask = (1 << n_left) - 1
        left_nodes: set[int] = set()
        right_nodes: set[int] = set()
        for s in active_c:
            L = s & left_mask
            Rm = s >> n_left
            if L.bit_count() >= 2:
                cur = 0
                cnt = 0
                for b in range(n_left):
                    if (L >> b) & 1:
                        cur |= 1 << b
                        cnt += 1
                        if cnt >= 2:
                            left_nodes.add(cur)
            if Rm.bit_count() >= 2:
                cur = 0
                cnt = 0
                for b in range(n_right):
                    if (Rm >> b) & 1:
                        cur |= 1 << b
                        cnt += 1
                        if cnt >= 2:
                            right_nodes.add(cur)

        est_toff = t_trie + d + len(left_nodes) + len(right_nodes)
        if est_toff < best_est:
            best_est = est_toff
            F_out = np.zeros_like(V_full)
            F_out[sel0] = G
            F_out[sel1] = G ^ H
            best_plan = (fold_b, rest_bits, t_ord, anf_gc, anf_c, B_mat, F_out, left_nodes, right_nodes, n_left, n_right, peak_anc)

    if best_plan is None:
        return None

    fold_b, rest_bits, t_ord, anf_gc, anf_c, B_mat, F_out, left_nodes, right_nodes, n_left, n_right, peak_anc = best_plan
    n1 = len(rest_bits)
    d = B_mat.shape[0]
    if d == 0:
        # Purely independent of fold_b! Just emit PPRM on n1 bits!
        builder = km.CircuitBuilder()
        sel = builder.create_quantum_register(n, SELECTION_REGISTER)
        words = [builder.create_quantum_register(brot, word_register(j)) for j in range(J)]
        out_q = [words[j][b] for j in range(J) for b in range(brot)]
        n_anc = max(0, n1 - 1)
        anc = list(builder.alloc_qubits(n_anc)) if n_anc > 0 else []
        t_cnt = emit_pprm_trie_into_builder(builder, [sel[b] for b in rest_bits], out_q, anf_gc[:, :M], t_ord, anc)
        return builder.finish_circuit(), F_out, t_cnt

    # Emit actual circuit using verified mbu_mode
    if mode.startswith("builder:"):
        style = mode.split(":")[1]
        builder = km.CircuitBuilder()
        sel = builder.create_quantum_register(n, SELECTION_REGISTER)
        words = [builder.create_quantum_register(brot, word_register(j)) for j in range(J)]
        out_q = [words[j][b] for j in range(J) for b in range(brot)]
        work = list(builder.alloc_qubits(peak_anc))
        coord_q = work[:d]
        trie_anc = work[d : d + max(0, n1 - 1)]
        rest_q = [sel[b] for b in rest_bits]

        # 1. Shared PPRM prefix trie for [G, C_coord]
        t_total = emit_pprm_trie_into_builder(builder, rest_q, out_q + coord_q, anf_gc, t_ord, trie_anc)

        # 2. CNOT-conjugated CCX fanout: Z ^= sel[fold_b] * (coord @ B_mat) (exact d Toffolis!)
        for j in range(d):
            targets = [int(m) for m in np.flatnonzero(B_mat[j])]
            piv = targets[0]
            for m in targets[1:]:
                builder.cx(out_q[piv], out_q[m])
            builder.ccx(sel[fold_b], coord_q[j], out_q[piv])
            t_total += 1
            for m in targets[1:]:
                builder.cx(out_q[piv], out_q[m])

        # 3. HMR on coord_q[0..d-1] -> classical bits b_meas[0..d-1]
        b_meas = [builder.hmr(coord_q[j]) for j in range(d)]

        def _emit_cond_neg(b_bit: Any) -> None:
            if style == "if_kw":
                builder.neg(cond=b_bit)
            elif style == "if_pos":
                builder.neg(b_bit)
            else:
                builder.neg_if(b_bit)

        def _emit_cond_z(q: Any, b_bit: Any) -> None:
            if style == "if_kw":
                builder.z(q, cond=b_bit)
            elif style == "if_pos":
                builder.z(q, b_bit)
            else:
                builder.z_if(q, b_bit)

        def _emit_cond_cz(q1: Any, q2: Any, b_bit: Any) -> None:
            if style == "if_kw":
                builder.cz(q1, q2, cond=b_bit)
            elif style == "if_pos":
                builder.cz(q1, q2, b_bit)
            else:
                builder.cz_if(q1, q2, b_bit)

        # 4. Fixed-Left / DFS-Right Half-Product Phase Fixup (reusing all `work` qubits!)
        left_q_map: dict[int, Any] = {}
        for b in range(n_left):
            left_q_map[1 << b] = rest_q[b]
        left_sorted = sorted(left_nodes, key=lambda x: (x.bit_count(), x))
        left_alloc_ops = []
        for idx_l, lm in enumerate(left_sorted):
            # Split highest bit off lm
            hb = lm.bit_length() - 1
            pm = lm ^ (1 << hb)
            q_anc = work[idx_l]
            builder.init_and(left_q_map[pm], rest_q[hb], q_anc)
            t_total += 1
            left_q_map[lm] = q_anc
            left_alloc_ops.append((left_q_map[pm], rest_q[hb], q_anc))

        # Group active monomials by Right-mask Rm -> list of (L, j)
        left_mask = (1 << n_left) - 1
        by_right: dict[int, list[tuple[int, int]]] = {}
        for s in np.flatnonzero(np.any(anf_c, axis=1)):
            s_i = int(s)
            L = s_i & left_mask
            Rm = s_i >> n_left
            for j in np.flatnonzero(anf_c[s_i]):
                by_right.setdefault(Rm, []).append((L, int(j)))

        def _fix_for_right(Rm: int, q_R: Any | None) -> None:
            for L, j in by_right.get(Rm, []):
                bj = b_meas[j]
                if L == 0 and Rm == 0:
                    _emit_cond_neg(bj)
                elif L == 0:
                    _emit_cond_z(q_R, bj)
                elif Rm == 0:
                    _emit_cond_z(left_q_map[L], bj)
                else:
                    _emit_cond_cz(left_q_map[L], q_R, bj)

        # Rm == 0
        _fix_for_right(0, None)
        # Build Right-trie children and DFS using work[len(left_sorted):]
        r_children: dict[int, list[tuple[int, int]]] = {}
        for Rm in right_nodes:
            cur = 0
            first = True
            for b in range(n_right):
                if (Rm >> b) & 1:
                    nxt = cur | (1 << b)
                    if first:
                        first = False
                    else:
                        lst = r_children.setdefault(cur, [])
                        if (b, nxt) not in lst:
                            lst.append((b, nxt))
                    cur = nxt
        r_anc_pool = work[len(left_sorted) :]

        def _dfs_right(pm: int, pq: Any, dep: int) -> None:
            nonlocal t_total
            for b, cm in r_children.get(pm, []):
                qa = r_anc_pool[dep]
                builder.init_and(pq, rest_q[n_left + b], qa)
                t_total += 1
                _fix_for_right(cm, qa)
                if cm in r_children:
                    _dfs_right(cm, qa, dep + 1)
                builder.del_and(pq, rest_q[n_left + b], qa)

        for b in range(n_right):
            rm1 = 1 << b
            q_r1 = rest_q[n_left + b]
            _fix_for_right(rm1, q_r1)
            if rm1 in r_children:
                _dfs_right(rm1, q_r1, 0)

        # Uncompute Left half-products in reverse order (0 Toffolis!)
        for q1, q2, qa in reversed(left_alloc_ops):
            builder.del_and(q1, q2, qa)

        return builder.finish_circuit(), F_out, t_total

    # Mode == "kmx": build circuit up to step 2 via CircuitBuilder (exact header!), then append HMR + phase fixup lines!
    # Wait: even cleaner — emit ALL lines via KMX text starting from empty CircuitBuilder header!
    hmr_fmt = mbu_info["kmx_hmr_fmt"]
    neg_fmt = mbu_info["kmx_neg_fmt"]
    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    work = list(bt.alloc_qubits(peak_anc))
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    coord_q = work[:d]
    trie_anc = work[d : d + max(0, n1 - 1)]
    rest_q = [sel[b] for b in rest_bits]
    t_total = emit_pprm_trie_into_builder(bt, rest_q, out_q + coord_q, anf_gc, t_ord, trie_anc)
    prefix_kmx = str(bt.finish_circuit()).rstrip()

    # Find highest classical bit index already used in prefix_kmx!
    used_bits = [int(x) for x in re.findall(r"\bb(\d+)\b", prefix_kmx)]
    next_b = (max(used_bits) + 1) if used_bits else 0

    lines = [prefix_kmx]
    # Step 2: CNOT-conjugated CCX fanout
    for j in range(d):
        targets = [int(m) for m in np.flatnonzero(B_mat[j])]
        piv = targets[0]
        for m in targets[1:]:
            lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")
        lines.append(f"CCX q{sel[fold_b].id} q{coord_q[j].id} q{out_q[piv].id}")
        t_total += 1
        for m in targets[1:]:
            lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")

    # Step 3: HMR coord_q
    b_ids = []
    for j in range(d):
        b_id = next_b
        next_b += 1
        b_ids.append(b_id)
        lines.append(hmr_fmt.format(q=coord_q[j].id, b=b_id))

    # Step 4: Fixed-Left / DFS-Right Half-Product Phase Fixup
    def _kmx_init_and(qa_id: int, qb_id: int, qt_id: int) -> None:
        lines.append(f"CCX q{qa_id} q{qb_id} q{qt_id}")

    def _kmx_del_and(qa_id: int, qb_id: int, qt_id: int) -> None:
        nonlocal next_b
        b_id = next_b
        next_b += 1
        lines.append(hmr_fmt.format(q=qt_id, b=b_id))
        lines.append(f"CZ q{qa_id} q{qb_id} if b{b_id}")

    left_q_map_id: dict[int, int] = {1 << b: rest_q[b].id for b in range(n_left)}
    left_sorted = sorted(left_nodes, key=lambda x: (x.bit_count(), x))
    left_alloc_ids = []
    for idx_l, lm in enumerate(left_sorted):
        hb = lm.bit_length() - 1
        pm = lm ^ (1 << hb)
        qa_id = work[idx_l].id
        _kmx_init_and(left_q_map_id[pm], rest_q[hb].id, qa_id)
        t_total += 1
        left_q_map_id[lm] = qa_id
        left_alloc_ids.append((left_q_map_id[pm], rest_q[hb].id, qa_id))

    left_mask = (1 << n_left) - 1
    by_right: dict[int, list[tuple[int, int]]] = {}
    for s in np.flatnonzero(np.any(anf_c, axis=1)):
        s_i = int(s)
        L = s_i & left_mask
        Rm = s_i >> n_left
        for j in np.flatnonzero(anf_c[s_i]):
            by_right.setdefault(Rm, []).append((L, int(j)))

    def _fix_r(Rm: int, qr_id: int | None) -> None:
        for L, j in by_right.get(Rm, []):
            bid = b_ids[j]
            if L == 0 and Rm == 0:
                lines.append(neg_fmt.format(b=bid))
            elif L == 0:
                lines.append(f"Z q{qr_id} if b{bid}")
            elif Rm == 0:
                lines.append(f"Z q{left_q_map_id[L]} if b{bid}")
            else:
                lines.append(f"CZ q{left_q_map_id[L]} q{qr_id} if b{bid}")

    _fix_r(0, None)
    r_children: dict[int, list[tuple[int, int]]] = {}
    for Rm in right_nodes:
        cur = 0
        first = True
        for b in range(n_right):
            if (Rm >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    first = False
                else:
                    lst = r_children.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt
    r_anc_ids = [q.id for q in work[len(left_sorted) :]]

    def _dfs_r(pm: int, pq_id: int, dep: int) -> None:
        nonlocal t_total
        for b, cm in r_children.get(pm, []):
            qa_id = r_anc_ids[dep]
            _kmx_init_and(pq_id, rest_q[n_left + b].id, qa_id)
            t_total += 1
            _fix_r(cm, qa_id)
            if cm in r_children:
                _dfs_r(cm, qa_id, dep + 1)
            _kmx_del_and(pq_id, rest_q[n_left + b].id, qa_id)

    for b in range(n_right):
        rm1 = 1 << b
        qr1_id = rest_q[n_left + b].id
        _fix_r(rm1, qr1_id)
        if rm1 in r_children:
            _dfs_r(rm1, qr1_id, 0)

    for q1_id, q2_id, qa_id in reversed(left_alloc_ids):
        _kmx_del_and(q1_id, q2_id, qa_id)

    try:
        circ = km.Circuit("\n".join(lines))
        return circ, F_out, t_total
    except Exception as exc:
        print(f"  [Compiler 3 KMX parse warning: {exc}]")
        return None


def verify_single_circuit_fast(circ: km.Circuit, expected_delta: np.ndarray, A: int, J: int, brot: int) -> bool:
    """Fast exact check of a single ANGLE_k circuit on all A addresses (4 random shots + nonzero init z)."""
    if circ.num_qubits > QUBIT_CAP:
        return False
    if any(line.startswith("Z_POW") for line in str(circ).splitlines()):
        return False
    n = (A - 1).bit_length()
    sim = km.Simulator(batch_size=A * 4, debug_print=False, seed=12345, counting_operations=False)
    sim.use_same_registers_as(circ)
    addrs = np.tile(np.arange(A, dtype=np.int64), 4)
    abits = ((addrs[None, :] >> np.arange(n)[:, None]) & 1).astype(bool)
    sim.write_across_shots(circ.register_data[SELECTION_REGISTER], abits)
    # Use deterministic non-zero initial z to guarantee arbitrary-|z> faithfulness!
    rng = np.random.default_rng(7)
    init_z = [rng.integers(0, 2, size=(brot, A * 4), dtype=np.int8).astype(bool) for _ in range(J)]
    for j in range(J):
        sim.write_across_shots(circ.register_data[word_register(j)], init_z[j])
    sim.do(circ)
    if np.any(sim.read_phase_flipped_across_shots()):
        return False
    if not np.array_equal(sim.read_across_shots(circ.register_data[SELECTION_REGISTER]), abits):
        return False
    public = {q.id for r in [circ.register_data[SELECTION_REGISTER]] + [circ.register_data[word_register(j)] for j in range(J)] for q in r}
    work = [km.q(i) for i in range(circ.num_qubits) if i not in public]
    if work and np.any(sim.read_across_shots(km.array(work))):
        return False
    for j in range(J):
        got = sim.read_across_shots(circ.register_data[word_register(j)])
        exp_j = np.tile(expected_delta[:A, j * brot : (j + 1) * brot].T, (1, 4)).astype(bool) ^ init_z[j]
        if not np.array_equal(got, exp_j):
            return False
    return True


def compile_family_multistrategy(
    words_target: np.ndarray,
    care_bits: np.ndarray,
    brot: int,
    J: int,
    mbu_info: dict[str, Any],
) -> tuple[list[km.Circuit], np.ndarray, dict[str, Any]]:
    """Compile ANGLE_0 .. ANGLE_{K-1} sequentially with Theorem 4 (exact don't-care preservation under delta-XOR)."""
    A, n_ang = words_target.shape
    n = (A - 1).bit_length()
    K = math.ceil(n_ang / J)
    M = J * brot
    N_full = 1 << n

    # Pad words & care masks to K * J words (padding words >= 75 MUST be 0 with care=True!)
    padded_w = np.zeros((A, K * J), dtype=np.int64)
    padded_w[:, :n_ang] = words_target
    padded_c = np.ones((A, K * J, brot), dtype=np.uint8)
    padded_c[:, :n_ang, :] = care_bits.astype(np.uint8)

    # Unpack padded_w into bits (A, K, M)
    bit_pos = np.arange(brot, dtype=np.int64)
    target_bits = ((padded_w[:, :, None] >> bit_pos[None, None, :]) & 1).astype(np.uint8)
    target_bits = target_bits.reshape(A, K, M)
    care_flat = padded_c.reshape(A, K, M)

    current_batch = np.zeros((A, M), dtype=np.uint8)
    realized_batches = np.zeros((A, K, M), dtype=np.uint8)
    circuits: list[km.Circuit] = []
    stats = {"per_k": [], "total_toffoli_per_pass": 0, "max_qubits": 0}

    for k in range(K):
        V_full = np.zeros((N_full, M), dtype=np.uint8)
        C_full = np.zeros((N_full, M), dtype=np.uint8)
        V_full[:A] = target_bits[:, k, :] ^ current_batch
        C_full[:A] = care_flat[:, k, :]

        # Try all compilers and pick strictly lowest Toffoli passing fast exact verification!
        candidates_k: list[tuple[str, km.Circuit, np.ndarray, int]] = []

        # 1. Adaptive Decision Tree
        c1, f1, t1 = compile_adaptive_decision_tree(V_full, C_full, n, J, brot)
        candidates_k.append(("adapt_tree", c1, f1, t1))

        # 2. Recursive-Davio FPRM Prefix Trie
        c2, f2, t2 = compile_pprm_fprm(V_full, C_full, n, J, brot)
        candidates_k.append(("davio_fprm", c2, f2, t2))

        # 3. Folded GF(2)-Factored PPRM + Half-Product MBU
        res3 = compile_folded_factored_mbu(V_full, C_full, n, J, brot, mbu_info)
        if res3 is not None:
            c3, f3, t3 = res3
            candidates_k.append(("folded_mbu", c3, f3, t3))

        # Sort by Toffoli count ascending and take the first that passes strict fast verification!
        candidates_k.sort(key=lambda x: (x[3], x[1].num_qubits))
        chosen = None
        for cname, circ, F_real, t_est in candidates_k:
            if verify_single_circuit_fast(circ, F_real, A, J, brot):
                t_actual = int(circ.operation_statistics().num_toffoli_like)
                chosen = (cname, circ, F_real, t_actual)
                break
        if chosen is None:
            # Exact safe reference QROM fallback on realized V_full & C_full
            delta_int = np.zeros((A, J), dtype=np.int64)
            f_safe = (V_full[:A] & C_full[:A]).reshape(A, J, brot)
            for j in range(J):
                for b in range(brot):
                    delta_int[:, j] |= f_safe[:, j, b].astype(np.int64) << b
            c_ref = build_angle_k_circuit(delta_int, brot)
            t_actual = int(c_ref.operation_statistics().num_toffoli_like)
            chosen = ("ref_qrom", c_ref, (V_full & C_full), t_actual)

        cname, circ, F_real, t_actual = chosen
        current_batch ^= F_real[:A]
        realized_batches[:, k, :] = current_batch
        circuits.append(circ)
        stats["per_k"].append({"k": k, "compiler": cname, "toffoli": t_actual, "qubits": int(circ.num_qubits)})
        stats["total_toffoli_per_pass"] += t_actual
        stats["max_qubits"] = max(stats["max_qubits"], int(circ.num_qubits))

    # Reconstruct realized integer angle_words (A, 75)
    realized_bits = realized_batches.reshape(A, K * J, brot)[:, :n_ang, :]
    realized_words = np.zeros((A, n_ang), dtype=np.int64)
    for b in range(brot):
        realized_words |= realized_bits[:, :, b].astype(np.int64) << b
    return circuits, realized_words, stats


# =============================================================================
# STEP 5: Full End-to-End Orchestration & Zero-Trust Verification
# =============================================================================


def score_estimate(lam_eff: float, R: int, B: int, C: int, brot: int, J: int, toff_per_pass: float, max_ang_q: int) -> tuple[float, float, int]:
    h = heuristic_costs(N, R, B, C, brot)
    t_tot = 2.0 * toff_per_pass + h["toffoli"]
    sel_bits = (N + R * B - 1).bit_length()
    ang_temp = max_ang_q - sel_bits - J * brot
    q_tot = h["persistent_qubits"] + J * brot + max(h["temporary_qubits"], ang_temp)
    return lam_eff * t_tot * q_tot, t_tot, q_tot


def main() -> None:
    t_start = time.time()
    print("=" * 80)
    print("MOONSHOT RESEARCH LAB #3 — REAL FeMoCo DFTHC-SOS REVOLUTIONARY PIPELINE")
    print("=" * 80)

    mbu_info = probe_kickmix()
    ctx = load_femoco()

    # Verify official sample submission first (exact ground truth baseline!)
    print("\n[BASELINE] Running unmodified official verify.py on sample_submission/dfthcsos...")
    t_b = time.time()
    base_verify = verify(SAMPLE_DIR)
    print(f"[BASELINE] Verified in {time.time() - t_b:.2f}s: score={base_verify['score']:.2f}, "
          f"lam_eff={base_verify['lambda_eff']:.6f}, T={base_verify['toffoli_count']}, Q={base_verify['num_qubits']}")

    samp = np.load(SAMPLE_DIR / "submission.npz", allow_pickle=False)
    U_s = np.asarray(samp["U"], dtype=np.float64)
    w_s = np.asarray(samp["W"], dtype=np.float64)
    W_s = np.asarray(samp["H2_I"], dtype=np.float64) - np.sum(w_s, axis=1)
    tree_s = np.asarray(samp["tree_edges"], dtype=np.int64)

    # Diagnostic: how much does O(C) + convex W drop lambda_eff on UNMODIFIED baseline (65,60,60)?
    print("\n[DIAGNOSTIC] Testing exact O(C) Jacobi + Globally Convex W on unmodified baseline (65,60,60)...")
    w_bopt, W_bopt = optimize_Q_and_W_alternating(U_s, w_s, W_s, ctx, rounds=2)
    m_bopt = fast_eval_factors(U_s, w_bopt, W_bopt, ctx)
    print(f"[DIAGNOSTIC] Unmodified (65,60,60) after Q+W opt: err2={m_bopt['error_2']*1e3:.4f} mHa | "
          f"Lam={m_bopt['Lambda']:.4f} (h1={m_bopt['lam_h1']:.2f}, h2={m_bopt['lam_h2']:.2f}) | "
          f"E_gap={m_bopt['E_gap']:.6f} | lam_eff={m_bopt['lambda_eff']:.6f} (vs baseline 49.301)")

    # TRACK A: Baseline compression sweep
    print("\n[STEP 2A] Track A — Exact Copy-Gram SVD + Group/Basis Pruning from Baseline...")
    candidates = compress_from_baseline(U_s, w_s, W_s, ctx)
    # Include the Q+W optimized full baseline as guaranteed fallback
    candidates.append({"name": "base_opt_65_60_60", "U": U_s.copy(), "w": w_bopt, "W": W_bopt, "metrics": m_bopt})

    # TRACK B: Fresh spectral-clustered DF-THC from G_target based on empirical K_12mHa!
    print("\n[STEP 2B] Track B — Fresh Spectral-Clustered DF-THC directly from G_target...")
    K15 = ctx["rank_thresholds"][15.0]
    K12 = ctx["rank_thresholds"][12.0]
    fresh_shapes = []
    for R_try, B_try in [(16, 64), (20, 48), (24, 48), (32, 48), (32, 32), (12, 64), (8, 96), (4, 160), (48, 32)]:
        C_try = max(4, math.ceil(min(K12, M_PAIRS) / R_try))
        if C_try <= 200 and R_try * B_try <= 3000:
            fresh_shapes.append((R_try, B_try, C_try))
    for R_t, B_t, C_t in fresh_shapes:
        cand = build_fresh_dfthc_from_G(ctx, R_t, B_t, C_t, n_als_iters=12)
        if cand is not None and cand["metrics"]["error_2"] <= 0.0185:
            candidates.append(cand)

    # Optimize Q & W + Sparsify on top promising candidates ranked by projected score!
    print(f"\n[STEP 2C] Optimizing Q & W + Sparsification on {len(candidates)} feasible factorizations...")
    ranked = []
    for cand in candidates:
        R, B, C = cand["w"].shape
        # Quick heuristic score estimate at brot=10, J=5
        h10 = heuristic_costs(N, R, B, C, 10)
        est_s = cand["metrics"]["lambda_eff"] * (h10["toffoli"] + 2 * 15 * (N + R * B) * 0.25) * (h10["persistent_qubits"] + 50 + h10["temporary_qubits"])
        ranked.append((est_s, cand))
    ranked.sort(key=lambda x: x[0])

    # Deeply optimize top 6 distinct candidates
    opt_candidates = []
    for _, cand in ranked[:6]:
        R, B, C = cand["w"].shape
        print(f"\n  Optimizing candidate {cand['name']} ({R},{B},{C})...")
        U_c, w_c, W_c = cand["U"], cand["w"], cand["W"]
        w_c, W_c = optimize_Q_and_W_alternating(U_c, w_c, W_c, ctx, rounds=2)
        U_c, w_c, W_c = sparsify_vectors_for_budget(U_c, w_c, W_c, ctx, max_err2=0.0172)
        m_c = fast_eval_factors(U_c, w_c, W_c, ctx)
        print(f"  -> Post-opt {cand['name']}: err2={m_c['error_2']*1e3:.3f} mHa | Lam={m_c['Lambda']:.3f} | gap={m_c['E_gap']:.5f} | lam_eff={m_c['lambda_eff']:.4f}")
        if m_c["error_2"] <= 0.0190 and m_c["Lambda"] > LAMBDA_FLOOR + 0.05 and m_c["E_gap"] > E_GAP_FLOOR + 0.005:
            opt_candidates.append({"name": cand["name"], "U": U_c, "w": w_c, "W": W_c, "metrics": m_c})

    if not opt_candidates:
        # Guaranteed safe fallback: unmodified baseline with optimized Q+W
        opt_candidates.append({"name": "base_opt_65_60_60", "U": U_s.copy(), "w": w_bopt, "W": W_bopt, "metrics": m_bopt})

    # STEP 3 & 4: Representation + Circuit Compilation Sweep over top candidates x (brot, J)!
    print("\n[STEP 3 & 4] Tree + Gauge + Hard/Soft Don't-Care Rate-Distortion + Multi-Strategy Circuit Compilation...")
    best_global: dict[str, Any] | None = None

    for cand in opt_candidates[:4]:
        R, B, C = cand["w"].shape
        U_c, w_c, W_c = cand["U"], cand["w"], cand["W"]
        tree_mst = build_cluster_mst_tree(U_c, w_c)
        # Compute ideal one-body eigenvectors from unquantized X first
        U_n = U_c / np.linalg.norm(U_c, axis=2, keepdims=True)
        X_u = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, w_c, optimize=True)
        X_u = np.tril(X_u) + np.swapaxes(np.tril(X_u, k=-1), -1, -2)
        h1_u = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_c, X_u)
        _, V1_u = np.linalg.eigh(h1_u)
        one_body_init = V1_u.T.copy()  # (76, 76)

        for brot in (8, 9, 10, 11, 12):
            # Permute addresses with complementary-support packing for this brot & tree
            U_p, w_p, W_p, v1_p = permute_addresses_complementary(U_c, w_c, W_c, one_body_init, tree_mst, brot)
            # Encode two-body vectors first with Gauge A
            words2, free2, amp2 = encode_vectors_gauge_a(U_p.reshape(R * B, N), tree_mst, brot)
            u2_q = reconstruct_u_vectors(words2 / float(1 << (brot - 1)), tree_mst).reshape(R, B, N)
            X_q = reconstruct_x(u2_q, w_p)
            X_q = np.tril(X_q) + np.swapaxes(np.tril(X_q, k=-1), -1, -2)
            # Re-solve exact one-body eigenvectors of the QUANTIZED h1_prime!
            h1_q = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_p, X_q)
            ev1_q, V1_q = np.linalg.eigh(h1_q)
            v1_q = V1_q.T.copy()
            words1, free1, amp1 = encode_vectors_gauge_a(v1_q, tree_mst, brot)
            words_all = np.vstack([words1, words2])
            free_all = np.vstack([free1, free2])
            amp_all = np.vstack([amp1, amp2])

            m_q = evaluate_dfthc_angle_words(
                words_all, w_p, W_p, ctx["S"], ctx["beta_1"], ctx["ref"],
                brot=brot, tree_edges=tree_mst, energy_upper=UPPER_ENERGY,
            )
            if not (
                m_q["error_1"] <= 0.0197
                and m_q["error_2"] <= 0.0197
                and m_q["gap_in_domain"]
                and m_q["Lambda"] > LAMBDA_FLOOR + 0.02
                and m_q["E_gap"] > E_GAP_FLOOR + 0.002
            ):
                print(f"  [{cand['name']}] brot={brot:2d}: INFEASIBLE (e1={m_q['error_1']*1e3:.2f}, e2={m_q['error_2']*1e3:.2f}, Lam={m_q['Lambda']:.2f}, gap={m_q['E_gap']:.4f})")
                continue

            hard_dc_pct = 100.0 * float(np.mean(free_all))
            print(f"  [{cand['name']}] brot={brot:2d}: FEASIBLE e1={m_q['error_1']*1e3:.3f} e2={m_q['error_2']*1e3:.3f} mHa | "
                  f"Lam={m_q['Lambda']:.3f} gap={m_q['E_gap']:.4f} lam_eff={m_q['lambda_eff']:.4f} | hard_DC={hard_dc_pct:.1f}%")

            # Compute Jacobian bit sensitivities for Soft-LSB Don't-Care Allocation!
            A = N + R * B
            omega_1 = np.abs(ev1_q)  # (76,)
            X_frob_rc = np.sqrt(np.sum(X_q ** 2, axis=(2, 3)))  # (R, C)
            omega_2 = np.sqrt(np.einsum("rbc,rc->rb", w_p ** 2, X_frob_rc ** 2, optimize=True)).reshape(R * B)
            omega = np.concatenate([omega_1, omega_2])  # (A,)
            bit_scales = (math.pi * (1 << np.arange(brot, dtype=np.int64))) / float(1 << (brot - 1))
            sens = omega[:, None, None] * amp_all[:, :, None] * bit_scales[None, None, :]  # (A, 75, brot)

            # Base care mask: hard don't-cares are False; MSB (bit brot-1) is fixed 0 (True)
            care_hard = np.broadcast_to((~free_all)[:, :, None], (A, N - 1, brot)).copy()

            # Test J values (preferring divisors of 75: J=3, 5 plus J=4, 6)
            for J in (3, 5, 4, 6):
                sel_bits = (A - 1).bit_length()
                if sel_bits + J * brot + (sel_bits - 1) > QUBIT_CAP:
                    continue

                # Try hard-DC only AND progressive soft-LSB DC thresholds (keep best feasible!)
                # Compute quantile thresholds of sensitivity for soft LSBs (excluding MSB)
                soft_trials = [0.0]
                if m_q["error_2"] < 0.0190:
                    s_pos = sens[care_hard]
                    if len(s_pos) > 0:
                        for q_pct in (15.0, 30.0, 45.0, 60.0):
                            soft_trials.append(float(np.percentile(s_pos, q_pct)))

                best_for_J = None
                for tau_soft in soft_trials:
                    care_try = care_hard.copy()
                    if tau_soft > 0.0:
                        # Mark low-sensitivity bits (never MSB) as soft don't-cares
                        soft_mask = sens < tau_soft
                        soft_mask[:, :, brot - 1] = False
                        care_try &= ~soft_mask

                    circs, real_words, cstats = compile_family_multistrategy(words_all, care_try, brot, J, mbu_info)
                    m_real = evaluate_dfthc_angle_words(
                        real_words, w_p, W_p, ctx["S"], ctx["beta_1"], ctx["ref"],
                        brot=brot, tree_edges=tree_mst, energy_upper=UPPER_ENERGY,
                    )
                    ok_real = (
                        m_real["error_1"] <= ERROR_1_THRESHOLD - 1e-4
                        and m_real["error_2"] <= ERROR_2_THRESHOLD - 1e-4
                        and m_real["gap_in_domain"]
                        and m_real["Lambda"] > LAMBDA_FLOOR + 1e-3
                        and m_real["E_gap"] > E_GAP_FLOOR + 1e-4
                        and cstats["max_qubits"] <= QUBIT_CAP
                    )
                    if not ok_real:
                        if tau_soft > 0.0:
                            break  # Higher tau_soft will only increase error
                        continue
                    sc, t_tot, q_tot = score_estimate(
                        float(m_real["lambda_eff"]), R, B, C, brot, J,
                        cstats["total_toffoli_per_pass"], cstats["max_qubits"],
                    )
                    dc_total = 100.0 * (1.0 - float(np.mean(care_try[:, :, : brot - 1])))
                    print(f"    J={J} tau={tau_soft:.2e} (DC={dc_total:4.1f}%): T_ang_1p={cstats['total_toffoli_per_pass']:6d}, "
                          f"Q_ang={cstats['max_qubits']:3d}, T_tot={t_tot:7.0f}, Q_tot={q_tot:3d}, "
                          f"e1={m_real['error_1']*1e3:.2f}, e2={m_real['error_2']*1e3:.2f} -> score={sc:.3e} ({base_verify['score']/sc:.2f}x)")
                    if best_for_J is None or sc < best_for_J["score"]:
                        best_for_J = {
                            "score": sc,
                            "name": cand["name"],
                            "R": R, "B": B, "C": C, "brot": brot, "J": J,
                            "U": U_p, "w": w_p, "W": W_p,
                            "tree_edges": tree_mst,
                            "angle_words": real_words,
                            "circuits": circs,
                            "cstats": cstats,
                            "metrics": m_real,
                            "tau_soft": tau_soft,
                            "dc_pct": dc_total,
                        }
                if best_for_J is not None:
                    if best_global is None or best_for_J["score"] < best_global["score"]:
                        best_global = best_for_J
            # Stop escalating brot once we found a feasible brot AND checked brot+1
            if best_global is not None and best_global["name"] == cand["name"] and brot >= best_global["brot"] + 1:
                break

    if best_global is None:
        raise RuntimeError("No feasible candidate produced! Inspect diagnostics above.")

    # Write final submission_moonshot/ and run UNMODIFIED official verify.py!
    sub_dir = WORK_DIR / "submission_moonshot"
    sub_dir.mkdir(parents=True, exist_ok=True)
    H2_I = best_global["W"] + np.sum(best_global["w"], axis=1)
    np.savez(
        sub_dir / "submission.npz",
        U=best_global["U"].astype(np.float64),
        W=best_global["w"].astype(np.float64),
        H2_I=H2_I.astype(np.float64),
        H1_I=ctx["H1_I_fixed"],
        Hsym_lower=ctx["Hsym_lower_fixed"],
        tree_edges=best_global["tree_edges"].astype(np.int64),
        angle_words=best_global["angle_words"].astype(np.int64),
    )
    write_kmx_family(best_global["circuits"], sub_dir, format="kmb", overwrite=True)

    print("\n" + "=" * 80)
    print(f"[FINAL ZERO-TRUST VERIFICATION] Running unmodified official verify.py on {sub_dir} ...")
    print("=" * 80)
    t_v = time.time()
    moon_verify = verify(sub_dir)
    speedup = base_verify["score"] / moon_verify["score"]
    print(f"OFFICIAL VERIFY PASSED in {time.time() - t_v:.2f}s!")
    print(json.dumps(moon_verify, indent=2))
    print(f"\n>>> OFFICIAL BASELINE SCORE: {base_verify['score']:.4f}")
    print(f">>> MOONSHOT VERIFIED SCORE: {moon_verify['score']:.4f}")
    print(f">>> EXACT SPEEDUP RATIO    : {speedup:.4f}x  (total runtime {time.time() - t_start:.1f}s)")

    results = {
        "benchmark": "dfthcsos_FeMoCo76o113e",
        "winner_config": {
            "name": best_global["name"],
            "R": best_global["R"],
            "B": best_global["B"],
            "C": best_global["C"],
            "brot": best_global["brot"],
            "J": best_global["J"],
            "tau_soft": best_global["tau_soft"],
            "dc_pct": best_global["dc_pct"],
            "mbu_mode": mbu_info["mbu_mode"],
            "per_circuit_stats": best_global["cstats"]["per_k"],
        },
        "official_baseline": base_verify,
        "moonshot_verified": moon_verify,
        "speedup_ratio": speedup,
        "component_ratios": {
            "lambda_eff_ratio": base_verify["lambda_eff"] / moon_verify["lambda_eff"],
            "toffoli_ratio": base_verify["toffoli_count"] / moon_verify["toffoli_count"],
            "angles_toffoli_ratio": base_verify["resources"]["angles_toffoli"] / moon_verify["resources"]["angles_toffoli"],
            "qubits_ratio": base_verify["num_qubits"] / moon_verify["num_qubits"],
        },
    }
    res_path = WORK_DIR / "results_moonshot_dfthcsos.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved full results to {res_path}")


if __name__ == "__main__":
    main()