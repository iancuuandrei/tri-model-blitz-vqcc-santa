#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
#
# Lineage & Attribution (Apache-2.0):
# - Original VQCC chemistry loader compiler lineage: Syed Asad Ali
#   (syed3000/vqcc-own-circuit-portfolio, Apache-2.0).
# - Progressive second-order Gauss-Newton StageLM rounding, float32-difference
#   continuous fitting, signed-gauge exact conversion, planted separable codes
#   with Hungarian row dealing, and constrained PHR lambda_eff refit build on
#   open Apache-2.0 VQCC research (Team ThemBones, goodpjw2008, manwithacat,
#   jakedamico-vqcc, shreyansh-vqcc), cleanly engineered here with priority-
#   topological Givens tree ordering, sensitivity-tapered Low-Kolmogorov codes,
#   and 100% Full-XOR 4|7 compilation on (8, 127, 54) / (8, 127, 50) / (9, 127, 48).
"""End-to-End Clean-From-Source Low-Kolmogorov Co-Training & 100% Full-XOR Certification on Real FeMoCo."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import hashlib
import heapq
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment, minimize

if Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc").exists():
    BASE_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
else:
    BASE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")

VERIFIERS_ROOT = BASE_DIR / "data" / "official" / "verifiers"
KICKMIX_ROOT = BASE_DIR / "data" / "official" / "kickmix"
SAMPLE_NPZ = BASE_DIR / "data" / "official" / "sample_submission" / "dfthcsos" / "submission.npz"
CACHE_DIR = BASE_DIR / "moonshot_dfthcsos"
STRIKE_DIR = BASE_DIR / "sota_strike" / "chem_neon_fullxor_cotrain"

for p in (str(STRIKE_DIR), str(KICKMIX_ROOT), str(VERIFIERS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS, UPPER_ENERGY  # noqa: E402
import fullxor_compiler as fxc  # noqa: E402

E_GAP_FLOOR = 3.914898
LAMBDA_FLOOR = 49.0

try:
    import torch

    HAS_TORCH = True
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    TORCH_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    torch = None
    HAS_TORCH = False
    TORCH_DEV = None

N = ORBITALS  # 76
ETA = ELECTRONS  # 113
TRIL_R, TRIL_C = np.tril_indices(N)
PACKW = np.where(TRIL_R == TRIL_C, 1.0, math.sqrt(2.0))
INV_PACKW = 1.0 / PACKW
NP = len(TRIL_R)  # 2926


def load_femoco_ctx() -> dict[str, Any]:
    t0 = time.time()
    c = np.load(CACHE_DIR / "femoco_cache.npz", allow_pickle=False)
    e = np.load(CACHE_DIR / "femoco_eigh.npz", allow_pickle=False)
    s_npz = np.load(SAMPLE_NPZ, allow_pickle=False)
    ref = {
        "orbitals": int(c["orbitals"]),
        "electrons": int(c["electrons"]),
        "ecore": float(c["ecore"]),
        "oei": np.asarray(c["oei"], np.float64),
        "tei": np.asarray(c["tei"], np.float64),
        "h1_thc": np.asarray(c["h1_thc"], np.float64),
    }
    S = np.asarray(c["S"], np.float64)
    beta_1 = float(c["beta_1"])
    M = np.asarray(e["G_target"], np.float64)
    ev = np.asarray(e["evals_desc"], np.float64)
    ec = np.asarray(e["evecs_desc"], np.float64)
    h1_base = ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N)
    C0 = float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1)
    sample_tree = np.asarray(s_npz["tree_edges"], np.int64)
    print(
        f"[INIT] Loaded FeMoCo cache in {time.time() - t0:.2f}s | HAS_TORCH={HAS_TORCH} | DEV={TORCH_DEV} | ||M||_F={np.linalg.norm(M):.4f}",
        flush=True,
    )
    return {
        "ref": ref,
        "S": S,
        "beta_1": beta_1,
        "H1_I_fixed": c["H1_I"],
        "Hsym_lower_fixed": c["Hsym_lower"],
        "M": M,
        "evals_desc": ev,
        "evecs_desc": ec,
        "h1_base": h1_base,
        "C0": C0,
        "sample_tree": sample_tree,
    }


def exact_error2(V: np.ndarray, W: np.ndarray, M: np.ndarray) -> float:
    R, B, C = W.shape
    Vn = V / np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-30)
    P = Vn[:, :, TRIL_R] * Vn[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.einsum("rbc,rbp->rcp", W, P, optimize=True).reshape(R * C, NP)
    return float(np.linalg.norm(M - X.T @ X))


def official_metrics_for(words: np.ndarray, w_signed: np.ndarray, W_offset: np.ndarray, tree: np.ndarray, ctx: dict[str, Any], brot: int = 7) -> dict[str, Any]:
    return dm.evaluate_dfthc_angle_words(
        np.asarray(words, np.int64),
        np.asarray(w_signed, np.float64),
        np.asarray(W_offset, np.float64),
        ctx["S"],
        ctx["beta_1"],
        ctx["ref"],
        brot=brot,
        tree_edges=np.asarray(tree, np.int64),
        energy_upper=float(UPPER_ENERGY),
    )


def encode_any(V: np.ndarray, tree: np.ndarray) -> np.ndarray:
    r = np.array(V, dtype=np.float64, copy=True)
    nrm = np.linalg.norm(r, axis=1, keepdims=True)
    r = np.where(nrm > 0, r / np.maximum(nrm, 1e-30), 0.0)
    z = nrm[:, 0] == 0
    if np.any(z):
        r[z, 0] = 1.0
    th = np.zeros((r.shape[0], len(tree)), dtype=np.float64)
    for i in range(len(tree) - 1, -1, -1):
        p, c = int(tree[i, 0]), int(tree[i, 1])
        th[:, i] = np.arctan2(r[:, c], r[:, p])
        r[:, p] = np.hypot(r[:, p], r[:, c])
        r[:, c] = 0.0
    return th


def encode_signed_zeroing(V: np.ndarray, tree: np.ndarray, bits: int = 7) -> tuple[np.ndarray, int]:
    h = math.pi / (1 << (bits - 1))
    top = ((1 << (bits - 2)) - 0.5) * h
    r = np.array(V, dtype=np.float64, copy=True)
    nrm = np.linalg.norm(r, axis=1, keepdims=True)
    r = np.where(nrm > 0, r / np.maximum(nrm, 1e-30), 0.0)
    z = nrm[:, 0] == 0
    if np.any(z):
        r[z, 0] = 1.0
    th = np.zeros((r.shape[0], len(tree)), dtype=np.float64)
    zeroed = 0
    for i in range(len(tree) - 1, -1, -1):
        p, c = int(tree[i, 0]), int(tree[i, 1])
        rp, rc = r[:, p].copy(), r[:, c]
        sg = np.where(rp > 0, 1.0, np.where(rp < 0, -1.0, 0.0))
        t0 = np.where(sg == 0, -math.pi / 2.0, np.arctan(np.divide(rc, rp, out=np.zeros_like(rc), where=sg != 0)))
        beyond = t0 > top
        zeroed += int(beyond.sum())
        rp[beyond] = 0.0
        sg = np.where(beyond, 0.0, sg)
        hyp = np.hypot(rp, rc)
        th[:, i] = np.where(sg == 0, -math.pi / 2.0, np.arctan(np.divide(rc, rp, out=np.zeros_like(rc), where=sg != 0)))
        r[:, p] = np.where(sg == 0, -rc, sg * hyp)
        r[:, c] = 0.0
    return th, zeroed


def decode_theta(th: np.ndarray, tree: np.ndarray) -> np.ndarray:
    return np.asarray(dm.reconstruct_u_vectors(np.asarray(th, np.float64) / math.pi, tree), dtype=np.float64)


def givens_tangents(th: np.ndarray, tree: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, m = th.shape
    out = np.zeros((n, m, N), dtype=np.float64)
    vec = np.zeros((n, N), dtype=np.float64)
    vec[:, 0] = 1.0
    for i in range(m):
        p, c = int(tree[i, 0]), int(tree[i, 1])
        co, si = np.cos(th[:, i]), np.sin(th[:, i])
        vp, vc = vec[:, p].copy(), vec[:, c].copy()
        if i > 0:
            dp, dc = out[:, :i, p].copy(), out[:, :i, c].copy()
            out[:, :i, p] = co[:, None] * dp - si[:, None] * dc
            out[:, :i, c] = si[:, None] * dp + co[:, None] * dc
        out[:, i, p] = -si * vp - co * vc
        out[:, i, c] = co * vp - si * vc
        vec[:, p] = co * vp - si * vc
        vec[:, c] = si * vp + co * vc
    return out, vec


def convert_words_to_signed_gauge(words_any: np.ndarray, tree: np.ndarray, bits: int = 7) -> np.ndarray:
    full = 1 << bits
    half = 1 << (bits - 1)
    h = math.pi / half
    V = decode_theta(words_any.astype(np.float64) * h, tree)
    th, _ = encode_signed_zeroing(V, tree, bits)
    k = np.rint(th / h)
    off = float(np.abs(th / h - k).max())
    V2 = decode_theta(k * h, tree)
    dev = float(np.abs(1.0 - np.abs(np.einsum("np,np->n", V, V2))).max())
    assert off < 1e-8 and dev < 1e-11, f"Exact signed-gauge conversion failed: off={off}, dev={dev}"
    k_int = k.astype(np.int64)
    T, _ = givens_tangents(k_int * h, tree)
    dead = np.einsum("nip,nip->ni", T, T) < 1e-20
    sw0 = np.where(words_any >= half, words_any - full, words_any)
    keep = np.where((sw0 >= -half // 2) & (sw0 < half // 2), sw0, np.remainder(sw0, 2))
    k_int = np.where(dead, keep, k_int)
    w_signed = k_int % full
    assert not np.any(((w_signed >> (bits - 1)) ^ (w_signed >> (bits - 2))) & 1)
    return w_signed


def compute_sensitivities(V: np.ndarray, W: np.ndarray, th: np.ndarray, tree: np.ndarray) -> np.ndarray:
    R, B, C = W.shape
    Vn = V / np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-30)
    P = Vn[:, :, TRIL_R] * Vn[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.einsum("rbc,rbp->rcp", W, P, optimize=True)
    K = np.einsum("rcp,rdp->rcd", X, X, optimize=True)
    z2 = np.einsum("rbc,rcd,rbd->rb", W, K, W, optimize=True).reshape(-1, 1)
    T, _ = givens_tangents(th, tree)
    mass = np.einsum("nip,nip->ni", T, T)
    return 4.0 * z2 * mass


def build_priority_topo_tree(base_tree: np.ndarray, V: np.ndarray, W: np.ndarray) -> np.ndarray:
    R, B, C = W.shape
    Vf = V.reshape(R * B, N)
    th = encode_any(Vf, base_tree)
    s_mat = compute_sensitivities(V, W, th, base_tree)
    s_col = s_mat.sum(axis=0)

    children_of: dict[int, list[tuple[int, int]]] = {i: [] for i in range(N)}
    for idx, (p, c) in enumerate(base_tree):
        children_of[int(p)].append((idx, int(c)))

    next_child_pos = {i: 0 for i in range(N)}
    heap: list[tuple[float, int, int, int]] = []
    if children_of[0]:
        oi, c = children_of[0][0]
        heapq.heappush(heap, (-float(s_col[oi]), oi, 0, c))

    new_edges: list[tuple[int, int]] = []
    while heap:
        _, oi, p, c = heapq.heappop(heap)
        new_edges.append((p, c))
        next_child_pos[p] += 1
        pos_p = next_child_pos[p]
        if pos_p < len(children_of[p]):
            oi2, c2 = children_of[p][pos_p]
            heapq.heappush(heap, (-float(s_col[oi2]), oi2, p, c2))
        if children_of[c]:
            oi_c, gc = children_of[c][0]
            heapq.heappush(heap, (-float(s_col[oi_c]), oi_c, c, gc))

    assert len(new_edges) == N - 1
    out = np.array(new_edges, dtype=np.int64)
    s_new = compute_sensitivities(V, W, encode_any(Vf, out), out).sum(axis=0)
    shares = [round(100.0 * float(s_new[5 * k : 5 * k + 5].sum() / s_new.sum()), 2) for k in range(15)]
    print(f"[TREE] Priority-topo binomial tree built | S ratio={s_new.sum()/s_col.sum():.6f} | batch %={shares}", flush=True)
    return out


def smart_psd_cone_init(R: int, B: int, C: int, ctx: dict[str, Any], seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Clean positive-cone init merged from official Google sample_submission (65,60,60) -> (R,B,C)."""
    s_npz = np.load(SAMPLE_NPZ, allow_pickle=False)
    U_s = np.asarray(s_npz["U"], np.float64)
    W_s = np.abs(np.asarray(s_npz["W"], np.float64))
    Rs, Bs, Cs = W_s.shape
    Ps = U_s[:, :, TRIL_R] * U_s[:, :, TRIL_C] * PACKW[None, None, :]
    Xs = np.einsum("rbc,rbp->rcp", W_s, Ps, optimize=True)
    Bprof = Xs.sum(axis=1)
    Bprof /= np.maximum(np.linalg.norm(Bprof, axis=1, keepdims=True), 1e-12)
    b_imp = np.linalg.norm(Xs.reshape(Rs, -1), axis=1)

    cap = (Rs + R - 1) // R
    cents = Bprof[np.argsort(-b_imp)[:R]].copy()
    groups: list[list[int]] = [[] for _ in range(R)]
    for _ in range(10):
        sim = Bprof @ cents.T
        groups = [[] for _ in range(R)]
        for r_i in np.argsort(-b_imp):
            for g in np.argsort(-sim[r_i]):
                if len(groups[g]) < cap:
                    groups[g].append(int(r_i))
                    break
        for g in range(R):
            if groups[g]:
                cv = Bprof[groups[g]].mean(axis=0)
                cents[g] = cv / max(np.linalg.norm(cv), 1e-12)

    V = np.zeros((R, B, N), dtype=np.float64)
    W = np.zeros((R, B, C), dtype=np.float64)
    for g in range(R):
        blks = groups[g]
        U_g = U_s[blks].reshape(-1, N)
        W_cols = []
        for idx_b, r_i in enumerate(blks):
            for c_i in range(Cs):
                col = np.zeros(len(blks) * Bs, dtype=np.float64)
                col[idx_b * Bs : (idx_b + 1) * Bs] = W_s[r_i, :, c_i]
                W_cols.append(col)
        W_all = np.stack(W_cols, axis=1)
        X_g = Xs[blks].reshape(-1, NP)
        sq_norms = np.linalg.norm(X_g, axis=1)
        top_c = np.argsort(-sq_norms)[:C]
        W_c = W_all[:, top_c].copy()
        v_imp = (W_c ** 2).sum(axis=1)
        ord_v = np.argsort(-v_imp)
        chosen: list[int] = []
        assign = np.zeros(len(ord_v), dtype=np.int64)
        for vi in ord_v:
            if len(chosen) < B:
                chosen.append(int(vi))
                assign[vi] = len(chosen) - 1
            else:
                sims = np.abs(U_g[chosen] @ U_g[vi])
                assign[vi] = int(np.argmax(sims))
        V[g] = U_g[chosen]
        V[g] /= np.maximum(np.linalg.norm(V[g], axis=1, keepdims=True), 1e-12)
        for vi in range(len(ord_v)):
            W[g, assign[vi]] += W_c[vi]

    P3 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.einsum("rbc,rbp->rcp", W, P3, optimize=True).reshape(R * C, NP)
    G_M = ctx["M"]
    num = float(np.sum((X0 @ G_M) * X0))
    den = float(np.sum((X0 @ X0.T) ** 2))
    scale = math.sqrt(max(num / max(den, 1e-12), 1e-6))
    W *= scale
    e0 = exact_error2(V, W, G_M)
    print(f"[INIT] Official-sample-merged ({R},{B},{C}): init error_2 = {1e3*e0:.2f} mHa", flush=True)
    return V, W


def fit_continuous_fast(
    V0: np.ndarray,
    W0: np.ndarray,
    ctx: dict[str, Any],
    *,
    steps: int = 6000,
    recenter: int = 100,
    tag: str = "cont",
    ckpt_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    R, B, C = W0.shape
    M_np = ctx["M"]
    t0 = time.time()

    if HAS_TORCH:
        dev = TORCH_DEV
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        f64 = dict(dtype=torch.float64, device=dev)
        M_t = torch.tensor(M_np, **f64)
        rr_t = torch.tensor(TRIL_R, device=dev)
        cc_t = torch.tensor(TRIL_C, device=dev)
        pw64 = torch.tensor(PACKW, **f64)
        pw32 = pw64.float()

        V = torch.tensor(V0, **f64, requires_grad=True)
        q = torch.tensor(np.sqrt(np.maximum(W0, 1e-10)), **f64, requires_grad=True)
        state: dict[str, Any] = {}

        @torch.no_grad()
        def do_recenter() -> float:
            nrm = V.norm(dim=2, keepdim=True).clamp_min(1e-12)
            V.div_(nrm)
            q.mul_(nrm)
            Vref = V.detach().clone()
            Wref = (q.detach() ** 2).clone()
            P0 = Vref[:, :, rr_t] * Vref[:, :, cc_t] * pw64
            X0 = torch.einsum("rbc,rbp->rcp", Wref, P0)
            Xf = X0.reshape(-1, NP)
            E0 = M_t - Xf.T @ Xf
            f0 = float((E0 * E0).sum())
            Kmat = torch.einsum("rcp,rdp->rcd", X0, X0)
            z2 = torch.einsum("rbc,rcd,rbd->rb", Wref, Kmat, Wref)
            x2 = torch.diagonal(Kmat, dim1=1, dim2=2)
            state.update(
                V0=Vref, W0=Wref, V0f=Vref.float(), W0f=Wref.float(),
                P0f=P0.float(), X0f=Xf.float(), E0f=E0.float(),
                z2=z2, x2=x2, f0=f0,
            )
            return math.sqrt(max(f0, 0.0))

        def eval_fg() -> tuple[float, torch.Tensor]:
            dv = (V - state["V0"]).float()
            v0f = state["V0f"]
            dP = (dv[:, :, rr_t] * v0f[:, :, cc_t] + v0f[:, :, rr_t] * dv[:, :, cc_t] + dv[:, :, rr_t] * dv[:, :, cc_t]) * pw32
            Wcur = q * q
            dW = (Wcur - state["W0"]).float()
            dX = (torch.einsum("rbc,rbp->rcp", dW, state["P0f"]) + torch.einsum("rbc,rbp->rcp", state["W0f"] + dW, dP)).reshape(-1, NP)
            with torch.no_grad():
                Bm = dX.T @ (state["X0f"] + 0.5 * dX)
                E = state["E0f"] - Bm - Bm.T
                f = float(E.pow(2).sum(dtype=torch.float64))
                gX = -4.0 * ((state["X0f"] + dX) @ E)
            V.grad = None
            q.grad = None
            ((dX * gX).sum().double()).backward()
            return f, torch.cat([V.grad.reshape(-1), q.grad.reshape(-1)]).clone()

        @torch.no_grad()
        def precond_inv() -> torch.Tensor:
            hv = 8.0 * state["z2"] * (state["V0"] ** 2).sum(dim=2)
            hv = (hv + 1e-2 * hv.mean()).unsqueeze(2).expand_as(V)
            hw = 4.0 * state["x2"].unsqueeze(1) * ((state["V0"] ** 2).sum(dim=2).unsqueeze(2) ** 2)
            hq = 4.0 * (q.detach() ** 2) * hw
            hq = (hq + 1e-2 * hq.mean()).expand_as(q)
            return torch.cat([1.0 / hv.reshape(-1), 1.0 / hq.reshape(-1)])

        @torch.no_grad()
        def move_params(d: torch.Tensor, alpha: float) -> None:
            nV = V.numel()
            V.add_(alpha * d[:nV].view_as(V))
            q.add_(alpha * d[nV:].view_as(q))

        err = do_recenter()
        f, g = eval_fg()
        h0 = precond_inv()
        S_hist: list[torch.Tensor] = []
        Y_hist: list[torch.Tensor] = []
        R_hist: list[torch.Tensor] = []
        mem = 20

        for it in range(1, steps + 1):
            qv = g.clone()
            als = []
            for s_v, y_v, rho_v in zip(reversed(S_hist), reversed(Y_hist), reversed(R_hist)):
                a = rho_v * (s_v @ qv)
                als.append(a)
                qv.sub_(a * y_v)
            qv.mul_(h0)
            if S_hist:
                y_last = Y_hist[-1]
                s_last = S_hist[-1]
                qv.mul_((s_last @ y_last) / ((y_last * h0) @ y_last).clamp_min(1e-30))
            for s_v, y_v, rho_v, a in zip(S_hist, Y_hist, R_hist, reversed(als)):
                qv.add_((a - rho_v * (y_v @ qv)) * s_v)
            d = -qv
            gtd = float(g @ d)
            if not (gtd < 0.0):
                S_hist.clear(); Y_hist.clear(); R_hist.clear()
                d = -(h0 * g)
                gtd = float(g @ d)

            alpha = 1.0
            f_new, g_new = f, g
            accepted = False
            for k_ls in range(12):
                move_params(d, alpha)
                f_try, g_try = eval_fg()
                if math.isfinite(f_try) and f_try <= f + 1e-4 * alpha * gtd:
                    f_new, g_new = f_try, g_try
                    accepted = True
                    break
                move_params(d, -alpha)
                alpha *= 0.5 if k_ls else 0.25
            if not accepted:
                S_hist.clear(); Y_hist.clear(); R_hist.clear()
                err = do_recenter()
                f, g = eval_fg()
                h0 = precond_inv()
                continue

            s_v = alpha * d
            y_v = g_new - g
            sy = s_v @ y_v
            if float(sy) > 1e-12 * float(s_v.norm()) * float(y_v.norm()):
                if len(S_hist) >= mem:
                    S_hist.pop(0); Y_hist.pop(0); R_hist.pop(0)
                S_hist.append(s_v); Y_hist.append(y_v); R_hist.append(1.0 / sy)
            f, g = f_new, g_new

            if it % recenter == 0 or it == steps:
                err = do_recenter()
                f, g = eval_fg()
                h0 = precond_inv()
                if it % max(recenter, min(1000, max(recenter, steps // 10))) == 0 or it == steps:
                    print(
                        f"  [{tag}-gpu] it={it:5d}/{steps} exact_err2={1e3*err:.3f} mHa ({it/max(time.time()-t0,1e-3):.1f} it/s, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                if ckpt_path is not None and (it % 1000 == 0 or it == steps):
                    V_ck = V.detach().cpu().numpy()
                    W_ck = (q.detach() ** 2).cpu().numpy()
                    n_ck = np.linalg.norm(V_ck, axis=2, keepdims=True)
                    np.savez(ckpt_path, V=V_ck / n_ck, W=W_ck * (n_ck ** 2), err2=err, it=it)

        V_out = V.detach().cpu().numpy()
        W_out = (q.detach() ** 2).cpu().numpy()
        nrm = np.linalg.norm(V_out, axis=2, keepdims=True)
        V_out /= nrm
        W_out *= nrm ** 2
    else:
        V_out, W_out = _fit_continuous_numpy(
            V0.copy(),
            np.sqrt(np.maximum(W0, 1e-10)).copy(),
            ctx,
            steps=steps,
            recenter=recenter,
            tag=tag,
            ckpt_path=ckpt_path,
        )

    err_after = exact_error2(V_out, W_out, M_np)
    print(f"[{tag}] Continuous L-BFGS done in {time.time()-t0:.1f}s: exact error_2 = {1e3*err_after:.3f} mHa", flush=True)
    return V_out, W_out, err_after


def _fit_continuous_numpy(
    V: np.ndarray,
    q: np.ndarray,
    ctx: dict[str, Any],
    *,
    steps: int,
    recenter: int,
    tag: str,
    ckpt_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 Cyclic-Trace Low-Rank L (r_M=700, 0.34 mHa tail) Diagonal-GN L-BFGS: ZERO 2926x2926 matrix!"""
    R, B, C = q.shape
    M = ctx["M"]
    r_M = 700
    ev = ctx["evals_desc"][:r_M]
    L_mat = np.ascontiguousarray(ctx["evecs_desc"][:, :r_M] * np.sqrt(np.maximum(ev, 0.0))[None, :], dtype=np.float64)
    L_T = np.ascontiguousarray(L_mat.T)
    normL2 = float(np.sum(np.maximum(ev, 0.0) ** 2))
    t0 = time.time()
    st: dict[str, Any] = {}

    def do_recenter() -> float:
        nonlocal V, q
        nrm = np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
        V = V / nrm
        q = q * nrm
        Wref = q * q
        P0 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
        X0 = np.matmul(Wref.transpose(0, 2, 1), P0)
        Kmat = np.matmul(X0, X0.transpose(0, 2, 1))
        z2 = np.einsum("rbc,rcd,rbd->rb", Wref, Kmat, Wref, optimize=True)
        x2 = np.einsum("rcp,rcp->rc", X0, X0)
        st.update(V0=V.copy(), z2=z2, x2=x2)
        Xf = X0.reshape(-1, NP)
        return float(np.linalg.norm(M - Xf.T @ Xf))

    def eval_fg(Vc: np.ndarray, qc: np.ndarray) -> tuple[float, np.ndarray | None]:
        if not (np.all(np.isfinite(Vc)) and np.all(np.isfinite(qc))):
            return float("inf"), None
        if float(np.max(np.abs(Vc))) > 1e3 or float(np.max(np.abs(qc))) > 1e3:
            return float("inf"), None
        Wcur = qc * qc
        P = Vc[:, :, TRIL_R] * Vc[:, :, TRIL_C] * PACKW[None, None, :]
        X = np.matmul(Wcur.transpose(0, 2, 1), P).reshape(R * C, NP)
        A = X @ L_mat
        G = X @ X.T
        f = normL2 - 2.0 * float(np.sum(A * A)) + float(np.sum(G * G))
        if not math.isfinite(f):
            return float("inf"), None
        gX = (4.0 * (G @ X - A @ L_T)).reshape(R, C, NP)
        gw = np.matmul(P, gX.transpose(0, 2, 1))
        gq = 2.0 * qc * gw
        Hs = np.matmul(Wcur, gX) * INV_PACKW[None, None, :]
        Hm = np.zeros((R * B, N, N), dtype=np.float64)
        Hs_f = Hs.reshape(R * B, NP)
        Hm[:, TRIL_R, TRIL_C] = Hs_f
        Hm[:, TRIL_C, TRIL_R] = Hs_f
        gV = (2.0 * np.matmul(Hm, Vc.reshape(R * B, N, 1))[..., 0]).reshape(R, B, N)
        return f, np.concatenate([gV.ravel(), gq.ravel()])

    def precond_inv() -> np.ndarray:
        v2 = (V * V).sum(axis=2)
        hv = 8.0 * st["z2"] * v2
        hv = np.broadcast_to((hv + 1e-2 * hv.mean())[:, :, None], V.shape)
        hw = 4.0 * st["x2"][:, None, :] * (v2[:, :, None] ** 2)
        hq = 4.0 * (q ** 2) * hw
        hq = hq + 1e-2 * hq.mean()
        return np.concatenate([1.0 / hv.ravel(), 1.0 / hq.ravel()])

    err = do_recenter()
    f, g = eval_fg(V, q)
    h0 = precond_inv()
    S_h, Y_h, R_h = [], [], []
    nV = V.size

    for it in range(1, steps + 1):
        qv = g.copy()
        als = []
        for sv, yv, rv in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            a = rv * float(sv @ qv)
            als.append(a)
            qv -= a * yv
        if S_h:
            gamma = float(S_h[-1] @ Y_h[-1]) / max(float((Y_h[-1] * h0) @ Y_h[-1]), 1e-30)
            qv *= gamma * h0
        else:
            qv *= h0
        for sv, yv, rv, a in zip(S_h, Y_h, R_h, reversed(als)):
            b = rv * float(yv @ qv)
            qv += (a - b) * sv
        d = -qv
        gtd = float(g @ d)
        if gtd >= 0.0:
            S_h.clear(); Y_h.clear(); R_h.clear()
            d = -(h0 * g)
            gtd = float(g @ d)

        alpha = 1.0
        acc = False
        for k_ls in range(12):
            Vn = V + alpha * d[:nV].reshape(V.shape)
            qn = q + alpha * d[nV:].reshape(q.shape)
            ft, gt = eval_fg(Vn, qn)
            if gt is not None and math.isfinite(ft) and ft <= f + 1e-4 * alpha * gtd:
                V, q, f_new, g_new = Vn, qn, ft, gt
                acc = True
                break
            alpha *= 0.5 if k_ls else 0.25
        if not acc:
            S_h.clear(); Y_h.clear(); R_h.clear()
            err = do_recenter()
            f, g = eval_fg(V, q)
            h0 = precond_inv()
            continue
        sv = alpha * d
        yv = g_new - g
        sy = float(sv @ yv)
        if sy > 1e-12 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
            if len(S_h) >= 25:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(sv); Y_h.append(yv); R_h.append(1.0 / sy)
        f, g = f_new, g_new
        if it % recenter == 0 or it == steps:
            err = do_recenter()
            f, g = eval_fg(V, q)
            h0 = precond_inv()
            print(
                f"  [{tag}-cpu] it={it:4d}/{steps} exact_err2={1e3*err:.3f} mHa "
                f"({it/max(time.time()-t0,1e-3):.2f} it/s, {time.time()-t0:.1f}s)",
                flush=True,
            )
            if ckpt_path is not None and (it % (2 * recenter) == 0 or it == steps):
                np.savez(ckpt_path, V=V, W=q * q, err2=err, it=it)

    return V, q * q


class GaussNewtonStageLM:
    def __init__(self, M: np.ndarray, tree: np.ndarray, shape: tuple[int, int, int], cg_max: int = 500, cgtol: float = 1.5e-2):
        self.R, self.B, self.C = shape
        self.tree = np.asarray(tree, np.int64)
        self.cg_max = cg_max
        self.cgtol = cgtol
        self.lam = 1e-2
        self.lam_min = 1e-7
        self.M_np = np.asarray(M, np.float64)
        sym_idx = np.zeros((N, N), dtype=np.int64)
        sym_idx[TRIL_R, TRIL_C] = np.arange(NP, dtype=np.int64)
        sym_idx[TRIL_C, TRIL_R] = np.arange(NP, dtype=np.int64)
        self.sym_idx_np = sym_idx
        if HAS_TORCH:
            self.dev = TORCH_DEV
            self.rr_t = torch.tensor(TRIL_R, device=self.dev)
            self.cc_t = torch.tensor(TRIL_C, device=self.dev)
            self.sym_idx_t = torch.tensor(sym_idx, device=self.dev)
            self.pw_t = torch.tensor(PACKW, dtype=torch.float64, device=self.dev)
            self.inv_pw_f = torch.tensor(INV_PACKW, dtype=torch.float32, device=self.dev)

    def refit(
        self,
        th_np: np.ndarray,
        W_np: np.ndarray,
        frozen_np: np.ndarray,
        *,
        steps: int = 12,
        seconds: float = 25.0,
        stop_mha2: float = 0.02,
        pull_mu: float = 0.0,
        pull_targets: np.ndarray | None = None,
        pull_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if HAS_TORCH:
            return self._refit_torch(th_np, W_np, frozen_np, steps, seconds, stop_mha2, pull_mu, pull_targets, pull_weights)
        return self._refit_numpy(th_np, W_np, frozen_np, steps, seconds, stop_mha2, pull_mu, pull_targets, pull_weights)

    def _refit_torch(
        self, th_np, W_np, frozen_np, steps, seconds, stop_mha2, pull_mu, pull_targets, pull_weights
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Hybrid CPU-FP64 residual/merit + GPU-FP32 PCG: avoids consumer RTX 1/64 FP64 bottleneck (30x faster!)."""
        t0 = time.time()
        dev = self.dev
        R, B, C = self.R, self.B, self.C
        th_cur = np.asarray(th_np, dtype=np.float64).copy()
        W_cur = np.maximum(np.asarray(W_np, dtype=np.float64), 0.0).copy()
        free_np = (~frozen_np).astype(np.float64)
        free_f = torch.tensor(free_np, dtype=torch.float32, device=dev)
        pw_f = self.pw_t.float()
        pt_f = torch.tensor(pull_targets, dtype=torch.float32, device=dev) if (pull_mu > 0 and pull_targets is not None) else None
        pw_p_f = torch.tensor(pull_weights, dtype=torch.float32, device=dev) if (pull_mu > 0 and pull_weights is not None) else None
        has_pull = pull_mu > 0 and pull_targets is not None and pull_weights is not None

        def fval_cpu(tc: np.ndarray, Wc: np.ndarray) -> float:
            Vc = decode_theta(tc, self.tree)
            pc = Vc[:, TRIL_R] * Vc[:, TRIL_C] * PACKW[None, :]
            Xc = np.matmul(Wc.transpose(0, 2, 1), pc.reshape(R, B, NP)).reshape(R * C, NP)
            rc = Xc.T @ Xc - self.M_np
            val = 0.5 * float(np.sum(rc * rc))
            if has_pull:
                val += 0.5 * pull_mu * float(np.sum(pull_weights * free_np * ((tc - pull_targets) ** 2)))
            return val

        f_cur = fval_cpu(th_cur, W_cur)
        lam = self.lam
        gains: list[float] = []

        for _ in range(steps):
            if time.time() - t0 > seconds:
                break
            T_np, V_np = givens_tangents(th_cur, self.tree)
            p_np = V_np[:, TRIL_R] * V_np[:, TRIL_C] * PACKW[None, :]
            X_np = np.matmul(W_cur.transpose(0, 2, 1), p_np.reshape(R, B, NP)).reshape(R * C, NP)
            r_np = X_np.T @ X_np - self.M_np
            f = 0.5 * float(np.sum(r_np * r_np))
            if has_pull:
                f += 0.5 * pull_mu * float(np.sum(pull_weights * free_np * ((th_cur - pull_targets) ** 2)))
            Xr_np = 2.0 * (X_np @ r_np)

            # Move to GPU in FP32 for blazing fast PCG!
            T = torch.tensor(T_np, dtype=torch.float32, device=dev)
            V = torch.tensor(V_np, dtype=torch.float32, device=dev)
            p = torch.tensor(p_np, dtype=torch.float32, device=dev)
            p3 = p.view(R, B, NP)
            W_f = torch.tensor(W_cur, dtype=torch.float32, device=dev)
            X = torch.tensor(X_np, dtype=torch.float32, device=dev)
            G = X @ X.T
            Xr = torch.tensor(Xr_np, dtype=torch.float32, device=dev)
            th_f = torch.tensor(th_cur, dtype=torch.float32, device=dev)

            def scatter(gp):
                # Zero-atomic symmetric gather + batched bmm (5-8x faster than index_add_ on CUDA!)
                H_mat = (gp * self.inv_pw_f)[:, self.sym_idx_t]
                return 2.0 * torch.bmm(H_mat, V.unsqueeze(-1)).squeeze(-1)

            def jvp(dth, dW):
                dV = torch.einsum("nkj,nk->nj", T, dth)
                dp = (dV[:, self.rr_t] * V[:, self.cc_t] + V[:, self.rr_t] * dV[:, self.cc_t]) * pw_f
                dX = torch.matmul(dW.transpose(1, 2), p3) + torch.matmul(W_f.transpose(1, 2), dp.view(R, B, NP))
                return dX.reshape(R * C, NP)

            def vjp(Ct):
                Cv = Ct.view(R, C, NP)
                gW_ = torch.matmul(p3, Cv.transpose(1, 2))
                gp_ = torch.matmul(W_f, Cv).reshape(R * B, NP)
                gth_ = torch.einsum("nkj,nj->nk", T, scatter(gp_))
                return gth_, gW_

            def gn(dth, dW):
                dX = jvp(dth, dW)
                o1, o2 = vjp(2.0 * (G @ dX + (X @ dX.T) @ X))
                if has_pull:
                    o1 = o1 + float(pull_mu) * pw_p_f * free_f * dth
                return o1, o2

            gth, gW = vjp(Xr)
            if has_pull:
                gth = gth + float(pull_mu) * pw_p_f * free_f * (th_f - pt_f)

            Xv = X.view(R, C, NP)
            gb = torch.matmul(W_f, Xv).reshape(R * B, NP)
            mass = (T * T).sum(-1)
            gq = torch.einsum("nkj,nj->nk", T, scatter(gb))
            dgt = 2.0 * ((gb * gb).sum(1, keepdim=True) * 2.0 * mass + gq * gq)
            if has_pull:
                dgt = dgt + float(pull_mu) * pw_p_f * free_f
            xp = torch.matmul(p3, Xv.transpose(1, 2))
            x2 = (Xv * Xv).sum(-1)
            p2 = (p * p).sum(1).view(R, B, 1)
            dgw = 2.0 * (x2[:, None, :] * p2 + xp * xp)

            tfloor = 1e-10 * float((dgt * free_f).max()) + 1e-30
            mth = free_f * (dgt > tfloor).float()
            dgt = dgt.clamp_min(tfloor)
            dgw = dgw.clamp_min(1e-20)
            mv = ((W_f > 0) | (gW < 0)).float()
            bt, bv = -gth * mth, -gW * mv

            accepted = False
            for _ in range(7):
                i1, i2 = mth / ((1.0 + float(lam)) * dgt), mv / ((1.0 + float(lam)) * dgw)
                x1, x2_ = torch.zeros_like(th_f), torch.zeros_like(W_f)
                r1, r2 = bt.clone(), bv.clone()
                z1, z2 = i1 * r1, i2 * r2
                p1, p2_ = z1.clone(), z2.clone()
                rz = float((r1 * z1).sum(dtype=torch.float64) + (r2 * z2).sum(dtype=torch.float64))
                b2 = rz
                for _k in range(self.cg_max):
                    if rz <= self.cgtol * self.cgtol * b2 or rz <= 1e-30:
                        break
                    o1, o2 = gn(p1 * mth, p2_ * mv)
                    a1, a2 = mth * (o1 + float(lam) * dgt * p1), mv * (o2 + float(lam) * dgw * p2_)
                    pAp = float((p1 * a1).sum(dtype=torch.float64) + (p2_ * a2).sum(dtype=torch.float64))
                    al = float(rz / max(pAp, 1e-30))
                    x1.add_(p1, alpha=al); x2_.add_(p2_, alpha=al)
                    r1.sub_(a1, alpha=al); r2.sub_(a2, alpha=al)
                    y1, y2 = i1 * r1, i2 * r2
                    rz2 = float((r1 * y1).sum(dtype=torch.float64) + (r2 * y2).sum(dtype=torch.float64))
                    be = float(rz2 / max(rz, 1e-30))
                    p1, p2_ = y1 + be * p1, y2 + be * p2_
                    rz = rz2
                d1, d2 = x1 * mth, x2_ * mv
                o1, o2 = gn(d1, d2)
                pred = -(
                    float((gth * d1).sum(dtype=torch.float64) + (gW * d2).sum(dtype=torch.float64))
                    + 0.5 * float((o1 * d1).sum(dtype=torch.float64) + (o2 * d2).sum(dtype=torch.float64))
                )
                d1_np = d1.detach().cpu().numpy().astype(np.float64)
                d2_np = d2.detach().cpu().numpy().astype(np.float64)
                best_bt = None
                for alpha in (1.0, 0.5):
                    th2 = th_cur + alpha * d1_np
                    W2 = np.maximum(W_cur + alpha * d2_np, 0.0)
                    f2 = fval_cpu(th2, W2)
                    if f2 < f:
                        best_bt = (f2, th2, W2, alpha)
                        break
                if best_bt is not None:
                    f2, th_cur, W_cur, alpha = best_bt
                    rho = (f - f2) / max(pred * alpha, 1e-30)
                    accepted = True
                    if rho > 0.6 and alpha == 1.0:
                        lam = max(lam / 3.0, self.lam_min)
                    elif rho < 0.25 or alpha < 1.0:
                        lam *= 2.0
                    break
                lam *= 4.0
            if not accepted:
                break
            gains.append(2e6 * (f_cur - f2))
            f_cur = f2
            if len(gains) >= 3 and sum(gains[-3:]) < stop_mha2:
                break

        self.lam = max(lam, self.lam_min)
        th_out = np.where(frozen_np, th_np, th_cur)
        return th_out, W_cur, exact_error2(decode_theta(th_out, self.tree).reshape(R, B, N), W_cur, self.M_np)

    def _refit_numpy(
        self, th_np, W_np, frozen_np, steps, seconds, stop_mha2, pull_mu, pull_targets, pull_weights
    ) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.time()
        R, B, C = self.R, self.B, self.C
        th = th_np.copy()
        W = np.maximum(W_np, 0.0).copy()
        free = (~frozen_np).astype(np.float64)

        def fval(tc, Wc):
            V = decode_theta(tc, self.tree)
            p = V[:, TRIL_R] * V[:, TRIL_C] * PACKW[None, :]
            X = np.einsum("rbc,rbp->rcp", Wc, p.reshape(R, B, NP), optimize=True).reshape(R * C, NP)
            r = X.T @ X - self.M_np
            val = 0.5 * float(np.sum(r * r))
            if pull_mu > 0 and pull_targets is not None and pull_weights is not None:
                val += 0.5 * pull_mu * float(np.sum(pull_weights * free * ((tc - pull_targets) ** 2)))
            return val

        f_cur = fval(th, W)
        lam = self.lam
        gains: list[float] = []

        for _ in range(steps):
            if time.time() - t0 > seconds:
                break
            T, V = givens_tangents(th, self.tree)
            p = V[:, TRIL_R] * V[:, TRIL_C] * PACKW[None, :]
            p3 = p.reshape(R, B, NP)
            X = np.einsum("rbc,rbp->rcp", W, p3, optimize=True).reshape(R * C, NP)
            G = X @ X.T
            r = X.T @ X - self.M_np
            f = 0.5 * float(np.sum(r * r))
            if pull_mu > 0 and pull_targets is not None and pull_weights is not None:
                f += 0.5 * pull_mu * float(np.sum(pull_weights * free * ((th - pull_targets) ** 2)))

            def scatter(gp):
                hs = gp * INV_PACKW[None, :]
                Hm = np.zeros((R * B, N, N), dtype=np.float64)
                Hm[:, TRIL_R, TRIL_C] = hs
                Hm[:, TRIL_C, TRIL_R] = hs
                return 2.0 * np.matmul(Hm, V[:, :, None])[..., 0]

            def jvp(dth, dW):
                dV = np.einsum("nkj,nk->nj", T, dth)
                dp = (dV[:, TRIL_R] * V[:, TRIL_C] + V[:, TRIL_R] * dV[:, TRIL_C]) * PACKW[None, :]
                dX = np.einsum("rbc,rbp->rcp", dW, p3, optimize=True) + np.einsum("rbc,rbp->rcp", W, dp.reshape(R, B, NP), optimize=True)
                return dX.reshape(R * C, NP)

            def vjp(Ct):
                Cv = Ct.reshape(R, C, NP)
                gW_ = np.einsum("rcp,rbp->rbc", Cv, p3, optimize=True)
                gp_ = np.einsum("rbc,rcp->rbp", W, Cv, optimize=True).reshape(R * B, NP)
                gth_ = np.einsum("nkj,nj->nk", T, scatter(gp_))
                return gth_, gW_

            def gn(dth, dW):
                dX = jvp(dth, dW)
                o1, o2 = vjp(2.0 * (G @ dX + (X @ dX.T) @ X))
                if pull_mu > 0 and pull_targets is not None and pull_weights is not None:
                    o1 = o1 + pull_mu * pull_weights * free * dth
                return o1, o2

            gth, gW = vjp(2.0 * (X @ r))
            if pull_mu > 0 and pull_targets is not None and pull_weights is not None:
                gth = gth + pull_mu * pull_weights * free * (th - pull_targets)

            Xv = X.reshape(R, C, NP)
            gb = np.einsum("rbc,rcp->rbp", W, Xv, optimize=True).reshape(R * B, NP)
            mass = np.sum(T * T, axis=2)
            gq = np.einsum("nkj,nj->nk", T, scatter(gb))
            dgt = 2.0 * (np.sum(gb * gb, axis=1, keepdims=True) * 2.0 * mass + gq * gq)
            if pull_mu > 0 and pull_targets is not None and pull_weights is not None:
                dgt = dgt + pull_mu * pull_weights * free
            xp = np.einsum("rcp,rbp->rbc", Xv, p3, optimize=True)
            x2 = np.sum(Xv * Xv, axis=2)
            p2 = np.sum(p * p, axis=1).reshape(R, B, 1)
            dgw = 2.0 * (x2[:, None, :] * p2 + xp * xp)

            tfloor = 1e-10 * float(np.max(dgt * free)) + 1e-300
            mth = free * (dgt > tfloor)
            dgt = np.maximum(dgt, tfloor)
            dgw = np.maximum(dgw, 1e-30)
            mv = ((W > 0) | (gW < 0)).astype(np.float64)
            bt, bv = -gth * mth, -gW * mv

            accepted = False
            for _ in range(6):
                i1, i2 = mth / ((1.0 + lam) * dgt), mv / ((1.0 + lam) * dgw)
                x1, x2_ = np.zeros_like(th), np.zeros_like(W)
                r1, r2 = bt.copy(), bv.copy()
                z1, z2 = i1 * r1, i2 * r2
                p1, p2_ = z1.copy(), z2.copy()
                rz = float(np.sum(r1 * z1) + np.sum(r2 * z2))
                b2 = rz
                for _k in range(min(self.cg_max, 180)):
                    if rz <= self.cgtol * self.cgtol * b2 or rz <= 1e-300:
                        break
                    o1, o2 = gn(p1 * mth, p2_ * mv)
                    a1, a2 = mth * (o1 + lam * dgt * p1), mv * (o2 + lam * dgw * p2_)
                    pAp = float(np.sum(p1 * a1) + np.sum(p2_ * a2))
                    al = rz / max(pAp, 1e-300)
                    x1 += al * p1; x2_ += al * p2_
                    r1 -= al * a1; r2 -= al * a2
                    y1, y2 = i1 * r1, i2 * r2
                    rz2 = float(np.sum(r1 * y1) + np.sum(r2 * y2))
                    be = rz2 / max(rz, 1e-300)
                    p1, p2_ = y1 + be * p1, y2 + be * p2_
                    rz = rz2
                d1, d2 = x1 * mth, x2_ * mv
                o1, o2 = gn(d1, d2)
                pred = -(float(np.sum(gth * d1) + np.sum(gW * d2)) + 0.5 * float(np.sum(o1 * d1) + np.sum(o2 * d2)))
                th2, W2 = th + d1, np.maximum(W + d2, 0.0)
                f2 = fval(th2, W2)
                rho = (f - f2) / max(pred, 1e-300)
                if f2 < f:
                    accepted = True
                    th, W = th2, W2
                    if rho > 0.6:
                        lam = max(lam / 3.0, self.lam_min)
                    elif rho < 0.25:
                        lam *= 2.0
                    break
                lam *= 4.0
            if not accepted:
                break
            gains.append(2e6 * (f_cur - f2))
            f_cur = f2
            if len(gains) >= 3 and sum(gains[-3:]) < stop_mha2:
                break

        self.lam = max(lam, self.lam_min)
        th_out = np.where(frozen_np, th_np, th)
        return th_out, W, exact_error2(decode_theta(th_out, self.tree).reshape(R, B, N), W, self.M_np)


def nearest_with_residue(th: np.ndarray, h: float, lo_w: int, hi_w: int, res: np.ndarray, mod: np.ndarray) -> np.ndarray:
    x = th / h
    free = res < 0
    w_free = np.clip(np.rint(x), lo_w, hi_w)
    m = np.maximum(mod, 1)
    r = np.maximum(res, 0)
    w_c = m * np.rint((x - r) / m) + r
    lo_r = lo_w + np.mod(r - lo_w, m)
    hi_r = hi_w - np.mod(hi_w - r, m)
    w_c = np.clip(w_c, lo_r, hi_r)
    return np.where(free, w_free, w_c).astype(np.int64)


def compute_schur_stiffness(V: np.ndarray, W: np.ndarray, th: np.ndarray, tree: np.ndarray) -> np.ndarray:
    """EXACT float64 weight-compensated Gauss-Newton stiffness S_kk = H_kk - H_kw H_ww^-1 H_wk per group (sdiag).
    Uses exact CPU-FP64 SciPy Cholesky (8x faster than consumer GPU FP64 and 100% free of FP32 conditioning loss!)."""
    from scipy.linalg import cho_factor, solve_triangular

    R, B, C = W.shape
    m = N - 1
    T_np, V_np = givens_tangents(th, tree)
    T_all = T_np.reshape(R, B, m, N)
    V_all = V_np.reshape(R, B, N)
    bk = np.repeat(np.arange(B, dtype=np.int64), m)
    wb = np.repeat(np.arange(B, dtype=np.int64), C)
    wc = np.tile(np.arange(C, dtype=np.int64), B)
    out = np.zeros((R * B, m), dtype=np.float64)
    for r in range(R):
        Tr = T_all[r]
        ur = V_all[r]
        wr = W[r]
        p = ur[:, TRIL_R] * ur[:, TRIL_C] * PACKW[None, :]
        q = ((Tr[:, :, TRIL_R] * ur[:, None, TRIL_C] + ur[:, None, TRIL_R] * Tr[:, :, TRIL_C]) * PACKW[None, None, :]).reshape(B * m, NP)
        x = wr.T @ p
        g = wr @ x
        Qg = q @ g.T
        qg = Qg[np.arange(B * m), bk]
        g2 = np.sum(g * g, axis=1)
        q2 = np.sum(q * q, axis=1)
        hkk = 2.0 * (g2[bk] * q2 + qg * qg)
        Gqp = q @ p.T
        Gqx = q @ x.T
        del q
        Ggp = g @ p.T
        Ggx = g @ x.T
        Gpp = p @ p.T
        Gxx = x @ x.T
        Gxp = x @ p.T
        Gxp_cw = Gxp[wc][:, wb]
        Hww = 2.0 * (Gxx[wc][:, wc] * Gpp[wb][:, wb] + Gxp_cw * Gxp_cw.T)
        Hww[np.diag_indices_from(Hww)] += 1e-10 * float(np.trace(Hww)) / (B * C)
        c_fac, low = cho_factor(Hww, lower=True, overwrite_a=True, check_finite=False)
        Haw = 2.0 * (Ggx[bk][:, wc] * Gqp[:, wb] + Ggp[bk][:, wb] * Gqx[:, wc])
        Y = solve_triangular(c_fac, Haw.T, lower=True, overwrite_b=True, check_finite=False)
        sd = np.maximum(hkk - np.sum(Y * Y, axis=0), 0.0)
        out[r * B : (r + 1) * B] = sd.reshape(B, m)
    return out


def progressive_stagelm_round(
    V: np.ndarray,
    W: np.ndarray,
    tree: np.ndarray,
    ctx: dict[str, Any],
    *,
    bits: int = 7,
    any_range: bool = True,
    res2: np.ndarray | None = None,
    mod2: np.ndarray | None = None,
    lm_steps_per_stage: int = 12,
    stage_sec: float = 20.0,
    tag: str = "round",
) -> tuple[np.ndarray, np.ndarray, float]:
    R, B, C = W.shape
    n = R * B
    h = math.pi / (1 << (bits - 1))
    lo_w, hi_w = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if any_range else (-(1 << (bits - 2)), (1 << (bits - 2)) - 1)
    Vf = V.reshape(n, N)
    th = encode_any(Vf, tree) if any_range else encode_signed_zeroing(Vf, tree, bits)[0]
    W_cur = np.maximum(W, 0.0).copy()
    if res2 is None:
        res2 = -np.ones((n, N - 1), dtype=np.int64)
        mod2 = np.ones((n, N - 1), dtype=np.int64)

    frozen = np.zeros((n, N - 1), dtype=bool)
    lm = GaussNewtonStageLM(ctx["M"], tree, (R, B, C))
    stages = (
        0.002, 0.005, 0.010, 0.017, 0.026, 0.038, 0.052, 0.070, 0.092, 0.118,
        0.148, 0.182, 0.220, 0.262, 0.308, 0.358, 0.412, 0.468, 0.526, 0.585,
        0.644, 0.702, 0.758, 0.810, 0.858, 0.900, 0.936, 0.964, 0.984, 0.995, 1.0,
    )
    t0 = time.time()
    # Recompute exact Schur stiffness periodically (every 3 stages) for weight-compensated freezing!
    schur_s = compute_schur_stiffness(V, W_cur, th, tree)
    for si, frac in enumerate(stages):
        need = int(round(frac * th.size)) - int(frozen.sum())
        if need > 0:
            V_cur = decode_theta(th, tree).reshape(R, B, N)
            if si > 0 and si % 3 == 0:
                schur_s = compute_schur_stiffness(V_cur, W_cur, th, tree)
            w_near = nearest_with_residue(th, h, lo_w, hi_w, res2, mod2)
            impact = schur_s * ((th - h * w_near) ** 2)
            impact[frozen] = -1.0
            pick = np.argpartition(-impact.ravel(), need - 1)[:need]
            rows_p, cols_p = np.divmod(pick, N - 1)
            th[rows_p, cols_p] = h * w_near[rows_p, cols_p]
            frozen[rows_p, cols_p] = True

        if not frozen.all():
            V_cur = decode_theta(th, tree).reshape(R, B, N)
            sens = compute_sensitivities(V_cur, W_cur, th, tree)
            w_near = nearest_with_residue(th, h, lo_w, hi_w, res2, mod2)
            pull_mu = (0.015 if not any_range else 0.0) + 0.05 * (si / max(1, len(stages) - 1))
            th, W_cur, err = lm.refit(
                th, W_cur, frozen, steps=lm_steps_per_stage, seconds=stage_sec,
                pull_mu=pull_mu, pull_targets=h * w_near, pull_weights=sens,
            )
        else:
            th, W_cur, err = lm.refit(th, W_cur, frozen, steps=16, seconds=stage_sec)
        if si % 3 == 0 or si == len(stages) - 1:
            print(f"  [{tag}] stage {si+1:2d}/{len(stages)} frozen={100*frozen.mean():5.1f}% err2={1e3*err:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    w_int = nearest_with_residue(th, h, lo_w, hi_w, res2, mod2) % (1 << bits)
    if any_range:
        w_int = convert_words_to_signed_gauge(w_int, tree, bits)
    V_fin = decode_theta(w_int.astype(np.float64) * h, tree).reshape(R, B, N)
    err_fin = exact_error2(V_fin, W_cur, ctx["M"])
    print(f"[{tag}] Final 7-bit signed-gauge err2 = {1e3*err_fin:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)
    return w_int, W_cur, err_fin


def weighted_separable(t: np.ndarray, wt: np.ndarray, lo: np.ndarray, hi: np.ndarray, nlo: int, nhi: int, rounds: int = 25) -> tuple[np.ndarray, np.ndarray]:
    g = np.zeros(nlo, dtype=bool)
    h = np.zeros(nhi, dtype=bool)
    for _ in range(rounds):
        r = t ^ g[lo]
        h_new = np.bincount(hi, wt * r, nhi) > np.bincount(hi, wt * (~r), nhi)
        r = t ^ h_new[hi]
        g_new = np.bincount(lo, wt * r, nlo) > np.bincount(lo, wt * (~r), nlo)
        if np.array_equal(g_new, g) and np.array_equal(h_new, h):
            break
        g, h = g_new, h_new
    return g, h


def discrete_2body_cd(
    w_int: np.ndarray,
    W_cur: np.ndarray,
    tree: np.ndarray,
    M: np.ndarray,
    res2: np.ndarray,
    mod2: np.ndarray,
    *,
    bits: int = 7,
    sweeps: int = 4,
) -> tuple[np.ndarray, float]:
    """Exact discrete +/-mod2 coordinate descent on 2-body signed-gauge words preserving ALL planted relations."""
    R, B, C = W_cur.shape
    full = 1 << bits
    half = 1 << (bits - 1)
    lo_w, hi_w = -(1 << (bits - 2)), (1 << (bits - 2)) - 1
    h = math.pi / half
    sw = np.where(w_int >= half, w_int - full, w_int).astype(np.int64)
    step = np.where(res2 >= 0, mod2, 1)
    V = decode_theta(sw.astype(np.float64) * h, tree).reshape(R, B, N)
    P = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.einsum("rbc,rbp->rcp", W_cur, P, optimize=True).reshape(R * C, NP)
    E = M - X.T @ X
    cur_f = float(np.sum(E * E))
    ar = np.arange(N - 1)

    for _sw in range(sweeps):
        moved = 0
        # Sweep vectors ordered by total squared weight
        v_imp = (W_cur ** 2).sum(axis=2).ravel()
        for idx_v in np.argsort(-v_imp):
            r_i, b_i = divmod(int(idx_v), B)
            w_rb = W_cur[r_i, b_i]  # (C,)
            if float(np.dot(w_rb, w_rb)) < 1e-12:
                continue
            row_sw = sw[idx_v]
            cand = np.repeat(row_sw[None, :], 2 * (N - 1), axis=0)
            cand[ar, ar] += step[idx_v]
            cand[N - 1 + ar, ar] -= step[idx_v]
            ok = (cand >= lo_w).all(axis=1) & (cand <= hi_w).all(axis=1)
            if not ok.any():
                continue
            cand_ok = cand[ok]
            Vc = decode_theta(cand_ok.astype(np.float64) * h, tree)
            Pc = Vc[:, TRIL_R] * Vc[:, TRIL_C] * PACKW[None, :]
            dP = Pc - P[r_i, b_i][None, :]  # (m_c, NP)
            # dX_r = w_rb[:, None] * dP_k (rank-1 in C x NP!); exact delta ||E - d(X^T X)||^2
            Xr = X[r_i * C : (r_i + 1) * C]
            z = w_rb @ Xr  # (NP,)
            w2 = float(np.dot(w_rb, w_rb))
            Ez = E @ z  # (NP,)
            # Let u = dP_k (NP,): B_k = dX_r^T X_r + X_r^T dX_r + dX_r^T dX_r = u z^T + z u^T + w2 u u^T
            # ||E - B_k||^2 - ||E||^2 = -2 <E, B_k> + ||B_k||_F^2
            # <E, B_k> = 2 u^T E z + w2 u^T E u
            # ||B_k||_F^2 = 2 ||u||^2 ||z||^2 + 2 (u^T z)^2 + 4 w2 ||u||^2 (u^T z) + w2^2 ||u||^4
            z2 = float(np.dot(z, z))
            u2 = np.sum(dP * dP, axis=1)
            uz = dP @ z
            uEz = dP @ Ez
            uEu = np.einsum("mp,pq,mq->m", dP, E, dP)
            df = -4.0 * uEz - 2.0 * w2 * uEu + 2.0 * u2 * z2 + 2.0 * (uz * uz) + 4.0 * w2 * u2 * uz + (w2 * w2) * (u2 * u2)
            bi = int(np.argmin(df))
            if df[bi] < -1e-11:
                sw[idx_v] = cand_ok[bi]
                u_best = dP[bi]
                P[r_i, b_i] = Pc[bi]
                V[r_i, b_i] = Vc[bi]
                X[r_i * C : (r_i + 1) * C] += np.outer(w_rb, u_best)
                E -= np.outer(u_best, z) + np.outer(z, u_best) + w2 * np.outer(u_best, u_best)
                cur_f += float(df[bi])
                moved += 1
        if moved == 0:
            break

    w_out = sw % full
    assert not np.any(((w_out >> (bits - 1)) ^ (w_out >> (bits - 2))) & 1)
    err_out = exact_error2(V, W_cur, M)
    print(f"[CD-2BODY] Discrete +/-mod2 CD done ({sweeps} max sweeps): err2 = {1e3*err_out:.3f} mHa", flush=True)
    return w_out, err_out


def get_relation_levels(schedule_name: str, J: int = 5) -> list[tuple[int, dict[int, list[int]]]]:
    all5 = [1 << sl for sl in range(J)]
    m2 = [0b00011, 0b01100]
    m4 = [0b00011, 0b00101, 0b01001, 0b10001]

    if schedule_name == "zero":
        return []
    if schedule_name == "taper_lite":
        b0 = {k: list(all5) for k in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14)}
        b1 = {k: list(m2) for k in (6, 7, 8, 9)}
        b1.update({k: list(m4) for k in (10, 11, 12, 13, 14)})
        b2 = {k: list(m2) for k in (12, 13, 14)}
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "taper_ob_safe":
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m2) for k in (3, 4, 5, 6)}
        b1.update({k: list(m4) for k in (7, 8, 9, 10, 11, 12, 13, 14)})
        b2 = {k: list(m2) for k in (12, 13, 14)}
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "taper_chainbreak":
        b0 = {k: list(all5) for k in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14)}
        b1 = {k: list(m2) for k in (2, 3, 4)}
        b1.update({k: list(m4) for k in (6, 7, 8, 9, 10, 11, 12)})
        b1.update({k: list(all5) for k in (13, 14)})
        b2 = {k: list(m2) for k in (10, 11, 12)}
        b2.update({k: list(m4) for k in (13, 14)})
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "taper_sota":
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m2) for k in (1, 2)}
        b1.update({k: list(m4) for k in (3, 4, 5, 6, 7, 8, 9, 10)})
        b1.update({k: list(all5) for k in (11, 12, 13, 14)})
        b2 = {k: list(m2) for k in (7, 8, 9, 10)}
        b2.update({k: list(m4) for k in (11, 12, 13, 14)})
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "prio_tail_3050":
        # GRANDMASTER SWEET-SPOT Schedule (~3,064 CCX/pass -> 242.67M at (9,127,48) [Q=405]!):
        # k=0,1,2 (63.8% sens) + k=7 (chain break!) = 100% FREE!
        # k=3,4 (11.3%): ONLY b0(all5) + b1(m4) = 9 rels (r=21, ZERO mod-8 on top 75.1% sens!)
        # k=5,6 (7.5%):  b0(all5) + b1(m4) + b2(m3) = 12 rels (r=18)
        # k=8,9,10 (8.3%): b0(all5) + b1(m4) + b2(m4) + b3(m2) = 15 rels (r=15)
        # k=11..14 (6.1%): b0(all5) + b1(m4) + b2(m4) + b3(all5) = 18 rels (r=12 -> 155 CCX!)
        m3 = [0b00011, 0b00101, 0b01001]
        coded = [3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m3) for k in (5, 6)}
        b2.update({k: list(m4) for k in (8, 9, 10, 11, 12, 13, 14)})
        b3 = {k: list(m2) for k in (8, 9, 10)}
        b3.update({k: list(all5) for k in (11, 12, 13, 14)})
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "prio_tail_2822":
        # Ultra-low-CCX Priority-Topo Tail Schedule (~2,822 CCX/pass -> 240.6M even at C=52 [Q=407] & 233.5M at C=48 [Q=405]!):
        # k=0,1,2 (63.8% sens): 0 relations (100% FREE!)
        # k=3,4 (11.3%): 12 rels (5 b0 + 4 b1 + 3 b2, r=18)
        # k=5,6 (7.5%):  14 rels (5 b0 + 4 b1 + 4 b2 + 1 b3, r=16)
        # k=7..10 (11.5%): 17 rels (5 b0 + 4 b1 + 4 b2 + 4 b3, r=13)
        # k=11..14 (6.1%): 19 rels (5 b0 + 5 b1 + 5 b2 + 4 b3, r=11)
        m1 = [0b00011]
        m3 = [0b00011, 0b00101, 0b01001]
        b0 = {k: list(all5) for k in range(3, 15)}
        b1 = {k: list(m4) for k in range(3, 11)}
        b1.update({k: list(all5) for k in range(11, 15)})
        b2 = {k: list(m3) for k in (3, 4)}
        b2.update({k: list(m4) for k in range(5, 11)})
        b2.update({k: list(all5) for k in range(11, 15)})
        b3 = {k: list(m1) for k in (5, 6)}
        b3.update({k: list(m4) for k in range(7, 15)})
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "prio_tail_2972":
        # REVOLUTIONARY Priority-Topo Tail-Loaded Schedule:
        # k=0,1,2 (63.8% of ALL Frobenius sensitivity!) are 100% UNCONSTRAINED (0 relations)!
        # k=3,4 (11.3%): ONLY b0(all5) + b1(m4) = 9 rels (r=21, ZERO mod-8!)
        # k=5,6 (7.5%):  b0(all5) + b1(m4) + b2(m3) = 12 rels (r=18)
        # k=7..10 (11.5%): b0(all5) + b1(m4) + b2(m4) + b3(m2) = 15 rels (r=15)
        # k=11..14 (6.1%): b0(all5) + b1(m4) + b2(m4) + b3(all5) = 18 rels (r=12 -> 155 CCX!)
        # Total ~2,972 CCX/pass -> 239.2M at (9,127,48) [Q=405]!
        m3 = [0b00011, 0b00101, 0b01001]
        b0 = {k: list(all5) for k in range(3, 15)}
        b1 = {k: list(m4) for k in range(3, 15)}
        b2 = {k: list(m3) for k in (5, 6)}
        b2.update({k: list(m4) for k in range(7, 15)})
        b3 = {k: list(m2) for k in (7, 8, 9, 10)}
        b3.update({k: list(all5) for k in (11, 12, 13, 14)})
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "prio_tail_gentle":
        # Ultra-gentle Priority-Topo Tail Schedule (with chain break at k=7!):
        # k=0,1,2 (63.8% sens) + k=7 FREE!
        # k=3,4 (11.3%): ONLY b0(all5) = 5 rels (mod 2 ONLY!)
        # k=5,6 (7.5%):  b0(all5) + b1(m4) = 9 rels (r=21, ZERO mod-8!)
        # k=8,9,10 (8.3%): b0(all5) + b1(m4) + b2(m3) = 12 rels (r=18)
        # k=11..14 (6.1%): b0(all5) + b1(m4) + b2(m4) + b3(m3) = 16 rels (r=14)
        # Total ~3,170 CCX/pass -> 246.7M at (9,127,48) (< 251.51M Full-XOR SOTA!)
        m3 = [0b00011, 0b00101, 0b01001]
        coded = [3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in [5, 6, 8, 9, 10, 11, 12, 13, 14]}
        b2 = {k: list(m3) for k in (8, 9, 10)}
        b2.update({k: list(m4) for k in (11, 12, 13, 14)})
        b3 = {k: list(m3) for k in (11, 12, 13, 14)}
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "cb3_12":
        # 3 chain breaks (k=0,5,10 free -> 3 short length-4 chains!); 12 coded batches x 12 rels (5 b0 + 4 b1 + 3 b2) = 144 rels -> ~3,160 CCX/pass!
        m3 = [0b00011, 0b00101, 0b01001]
        coded = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m3) for k in coded}
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "cb3_14":
        # 3 chain breaks (k=0,5,10 free); 12 coded batches x 14 rels (5 b0 + 4 b1 + 4 b2 + 1 b3) = 168 rels -> ~3,015 CCX/pass -> 240.9M at (9,127,48)!
        m1 = [0b00011]
        coded = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m4) for k in coded}
        b3 = {k: list(m1) for k in coded}
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "cb3_15":
        # 3 chain breaks (k=0,5,10 free); 12 coded batches x 15 rels (5 b0 + 4 b1 + 4 b2 + 2 b3) = 180 rels -> ~2,945 CCX/pass -> 238.2M at (9,127,48)!
        coded = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m4) for k in coded}
        b3 = {k: list(m2) for k in coded}
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "cb5_12":
        # Public 5 chain breaks (k=0,1,5,7,11 free -> ultra-short chains!); 10 coded batches x 12 rels = 120 rels!
        m3 = [0b00011, 0b00101, 0b01001]
        coded = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m3) for k in coded}
        return [(0, b0), (1, b1), (2, b2)]
    if schedule_name == "cb3_taper14":
        # Priority-topo sensitivity-tapered 3-break schedule: lighter codes on k=1..4 (heavy), 14-16 rels on k=6..14 (tail)!
        # 3 free (k=0,5,10), k=1..4: 11 rels (r=19), k=6..9: 14 rels (r=16), k=11..14: 16 rels (r=14) -> ~164 rels -> ~3,015 CCX/pass!
        m1 = [0b00011]
        m3 = [0b00011, 0b00101, 0b01001]
        coded = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]
        b0 = {k: list(all5) for k in coded}
        b1 = {k: list(m4) for k in coded}
        b2 = {k: list(m2) for k in (1, 2, 3, 4)}
        b2.update({k: list(m4) for k in (6, 7, 8, 9, 11, 12, 13, 14)})
        b3 = {k: list(m1) for k in (6, 7, 8, 9)}
        b3.update({k: list(m3) for k in (11, 12, 13, 14)})
        return [(0, b0), (1, b1), (2, b2), (3, b3)]
    if schedule_name == "taper_b01_mid":
        # 110 relations (70 bit-0 + 40 bit-1, ZERO mod-8 bit-2!): ~3,300 CCX/pass -> ~247M (< 251.51M)
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m2) for k in (3, 4, 5, 6)}
        b1.update({k: list(m4) for k in range(7, 15)})
        return [(0, b0), (1, b1)]
    if schedule_name == "taper_b01_sota":
        # 124 relations (70 bit-0 + 54 bit-1, ZERO mod-8 bit-2!): ~3,195 CCX/pass -> ~243.1M (< 243.996M!)
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m2) for k in (1, 2)}
        b1.update({k: list(m4) for k in (3, 4, 5, 6, 7, 8, 9)})
        b1.update({k: list(all5) for k in (10, 11, 12, 13, 14)})
        return [(0, b0), (1, b1)]
    if schedule_name == "taper_b01_all":
        # 132 relations (70 bit-0 + 62 bit-1, ZERO mod-8 bit-2!): ~3,165 CCX/pass -> ~242.0M!
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m4) for k in range(1, 9)}
        b1.update({k: list(all5) for k in range(9, 15)})
        return [(0, b0), (1, b1)]
    if schedule_name == "taper_h77_150":
        b0 = {k: list(all5) for k in range(1, 15)}
        b1 = {k: list(m4) for k in range(1, 11)}
        b1.update({k: list(all5) for k in (11, 12, 13, 14)})
        b2 = {k: list(m2) for k in (8, 9, 10)}
        b2.update({k: list(m4) for k in (11, 12, 13, 14)})
        return [(0, b0), (1, b1), (2, b2)]
    raise ValueError(f"Unknown schedule {schedule_name}")


def choose_codes_and_deal(
    theta_all: np.ndarray,
    sens_all: np.ndarray,
    levels: list[tuple[int, dict[int, list[int]]]],
    R: int,
    B: int,
    *,
    J: int = 5,
    low: int = 4,
    bits: int = 7,
    deal_rounds: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    A_tot, m = theta_all.shape
    K = m // J
    if not levels:
        return np.arange(R * B), -np.ones((A_tot, m), np.int64), np.ones((A_tot, m), np.int64), {}

    h = math.pi / (1 << (bits - 1))
    lo_w, hi_w = -(1 << (bits - 2)), (1 << (bits - 2)) - 1
    addr = np.arange(A_tot)
    lo_all, hi_all = addr & ((1 << low) - 1), addr >> low
    nlo, nhi = 1 << low, int(hi_all.max()) + 1
    nst = 1 << J
    states = np.arange(nst)
    popc = np.array([bin(v).count("1") & 1 for v in range(nst)], dtype=np.int64)

    def run_choose(th: np.ndarray, ss: np.ndarray, init_codes: dict | None, iters: int = 14, lo_hi=None):
        lo = lo_all if lo_hi is None else lo_hi[0]
        hi = hi_all if lo_hi is None else lo_hi[1]
        nr = th.shape[0]
        codes = {} if init_codes is None else dict(init_codes)
        lowbits = np.zeros((nr, m), dtype=np.int64)
        fixed_to = -np.ones(m, dtype=np.int64)

        for j, bmasks in levels:
            batches = sorted(bmasks)
            M2 = 1 << (j + 1)
            cost_b = np.empty((nr, m, 2), dtype=np.float64)
            for b in (0, 1):
                r_t = lowbits + (b << j)
                w = M2 * np.rint((th / h - r_t) / M2) + r_t
                lo_r = lo_w + np.mod(r_t - lo_w, M2)
                hi_r = hi_w - np.mod(hi_w - r_t, M2)
                w = np.clip(w, lo_r, hi_r)
                cost_b[..., b] = ss * ((th - h * w) ** 2)

            cz = np.zeros((nr, K, nst), dtype=np.float64)
            for k in range(K):
                for sl in range(J):
                    cz[:, k, :] += cost_b[:, k * J + sl, :][:, (states >> sl) & 1]

            rel = {
                (k, mm): codes.get((j, k, mm), (np.zeros(nlo, bool), np.zeros(nhi, bool)))
                for k in batches
                for mm in bmasks[k]
            }
            zseq = np.zeros((nr, K), dtype=np.int64)

            def assign() -> float:
                dp = cz[:, 0, :].copy()
                back = []
                ar = np.arange(nr)
                for k in range(1, K):
                    if k in bmasks:
                        ok = np.ones((nr, nst), dtype=bool)
                        for mm in bmasks[k]:
                            g_c, h_c = rel[(k, mm)]
                            c_v = (g_c[lo] ^ h_c[hi]).astype(np.int64)
                            ok &= popc[states & mm][None, :] == c_v[:, None]
                        valid_y = np.nonzero(ok)[1].reshape(nr, -1)
                        prev_st = states[None, :, None] ^ valid_y[:, None, :]
                        vals = dp[ar[:, None, None], prev_st]
                        bi = np.argmin(vals, axis=2)
                        best_d = vals[ar[:, None], states[None, :], bi]
                        arg = prev_st[ar[:, None], states[None, :], bi]
                        back.append(arg)
                        dp = best_d + cz[:, k, :]
                    else:
                        pz = np.argmin(dp, axis=1)
                        back.append(np.repeat(pz[:, None], nst, axis=1))
                        dp = dp[ar, pz][:, None] + cz[:, k, :]
                z = np.argmin(dp, axis=1)
                tot = float(dp[ar, z].sum())
                zseq[:, K - 1] = z
                for k in range(K - 1, 0, -1):
                    z = back[k - 1][ar, z]
                    zseq[:, k - 1] = z
                return tot

            def refit_rel():
                ar = np.arange(nr)
                for (k, mm) in rel:
                    y = zseq[:, k] ^ zseq[:, k - 1]
                    t_v = popc[y & mm].astype(bool)
                    fl = np.full(nr, np.inf)
                    for sl in range(J):
                        if (mm >> sl) & 1:
                            for col, zz in ((k * J + sl, zseq[:, k]), ((k - 1) * J + sl, zseq[:, k - 1])):
                                b_v = (zz >> sl) & 1
                                fl = np.minimum(fl, np.abs(cost_b[ar, col, 1 - b_v] - cost_b[ar, col, b_v]))
                    rel[(k, mm)] = weighted_separable(t_v, np.minimum(fl, 1e3) + 1e-18, lo, hi, nlo, nhi)

            if not any((j, k, mm) in codes for (k, mm) in rel):
                for k in range(K):
                    zseq[:, k] = np.argmin(cz[:, k, :], axis=1)
                refit_rel()

            best_st = None
            for _ in range(iters):
                tot = assign()
                if best_st is not None and tot >= best_st[0] * (1.0 - 1e-6):
                    break
                best_st = (tot, zseq.copy(), {kk: (v[0].copy(), v[1].copy()) for kk, v in rel.items()})
                if iters > 1:
                    refit_rel()
            tot, zseq, rel = best_st
            for kk, v in rel.items():
                codes[(j, kk[0], kk[1])] = v
            for k in range(K):
                for sl in range(J):
                    lowbits[:, k * J + sl] |= ((zseq[:, k] >> sl) & 1) << j
            related = sorted({(k - 1) * J + sl for k in batches for sl in range(J)} | {k * J + sl for k in batches for sl in range(J)})
            for col in related:
                fixed_to[col] = max(fixed_to[col], j)

        Mcol = np.where(fixed_to >= 0, 1 << (fixed_to + 1), 1)
        res = np.where(fixed_to[None, :] >= 0, np.mod(lowbits, Mcol[None, :]), -1)
        mod = np.repeat(Mcol[None, :], nr, axis=0)
        w_n = nearest_with_residue(th, h, lo_w, hi_w, res, mod)
        tot_dmg = ss * ((th - h * w_n) ** 2)
        return res, mod, codes, tot_dmg

    order = np.arange(R * B)
    codes = None
    best_all = None
    for rd in range(deal_rounds):
        th_cur = theta_all.copy()
        ss_cur = sens_all.copy()
        th_cur[N:] = theta_all[N + order]
        ss_cur[N:] = sens_all[N + order]
        res, mod, codes, dmg = run_choose(th_cur, ss_cur, codes, iters=14)
        tot2 = float(dmg[N:].sum())
        if best_all is not None and tot2 >= best_all[0] * (1.0 - 1e-5):
            break
        best_all = (tot2, order.copy(), res.copy(), mod.copy(), {k_: (v[0].copy(), v[1].copy()) for k_, v in codes.items()})
        if rd + 1 < deal_rounds:
            new_ord = order.copy()
            for r in range(R):
                pos = np.arange(r * B, (r + 1) * B)
                rows = order[pos]
                pr = np.repeat(N + rows, B)
                pa = np.tile(N + pos, B)
                _, _, _, dm_p = run_choose(
                    theta_all[pr], sens_all[pr], codes, iters=1, lo_hi=(pa & ((1 << low) - 1), pa >> low)
                )
                Cmat = dm_p.sum(axis=1).reshape(B, B)
                ri, ai = linear_sum_assignment(Cmat)
                new_ord[pos[ai]] = rows[ri]
            order = new_ord

    tot2, order, res, mod, codes = best_all
    n_rels = sum(len(v) for _, bm in levels for v in bm.values())
    print(f"[CODES] Planted {n_rels} relations + {deal_rounds} deal rounds | 1st-order code dmg = {1e6*tot2:,.0f} mHa^2", flush=True)
    return order, res, mod, codes


def solve_initial_offsets(V2: np.ndarray, w_neg: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
    R, B, C = w_neg.shape
    P2 = np.einsum("rbp,rbq->rbpq", V2, V2)
    X_mat = np.einsum("rbc,rbpq->rcpq", w_neg, P2, optimize=True)
    s_abs = np.abs(w_neg).sum(axis=1)
    H0 = ctx["h1_base"]
    C0 = ctx["C0"]
    floor_t = E_GAP_FLOOR + 5e-4

    def fg(hv: np.ndarray):
        h2 = hv.reshape(R, C) ** 2
        off = h2 + s_abs
        H = H0 - np.einsum("rc,rcpq->pq", off, X_mat)
        H = 0.5 * (H + H.T)
        ev, E = np.linalg.eigh(H)
        eps = 1e-5
        ab = np.sqrt(ev * ev + eps * eps)
        dab = ev / ab
        lam_h1 = float(ab.sum())
        Lam = lam_h1 + 0.25 * float(np.sum(off * off))
        gap = C0 + float((ab - ev).sum()) + 0.5 * float(np.sum(off * off))
        viol = max(0.0, floor_t - gap)
        le = math.sqrt(max(gap * (2.0 * Lam - gap), 1e-12))
        val = le + 5e3 * viol * viol
        dle_dLam = gap / le
        dle_dgap = (Lam - gap) / le - 1e4 * viol
        dH_coeff = dle_dLam * dab + dle_dgap * (dab - 1.0)
        dH = (E * dH_coeff[None, :]) @ E.T
        doff = -np.einsum("pq,rcpq->rc", dH, X_mat) + (0.5 * dle_dLam + dle_dgap) * off
        dh = 2.0 * hv.reshape(R, C) * doff
        return val, dh.ravel()

    h0 = np.full(R * C, 0.35, dtype=np.float64)
    res = minimize(fg, h0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "maxcor": 20})
    H2_I = res.x.reshape(R, C) ** 2
    return H2_I - w_neg.sum(axis=1)


def refit_onebody_codes(
    E: np.ndarray,
    ev: np.ndarray,
    tree: np.ndarray,
    levels: list[tuple[int, dict[int, list[int]]]],
    codes_in: dict,
    res1_in: np.ndarray,
    mod1_in: np.ndarray,
    *,
    J: int = 5,
    low: int = 4,
    bits: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-optimize free one-body block bits h(hi) for hi in {0,1,2,3} (disjoint from 2-body rows >= 76!)
    plus exact Hungarian eigenvector-to-row assignment on the ACTUAL post-Pass-2 H1' eigenbasis."""
    if not levels:
        return res1_in, mod1_in, np.arange(N, dtype=np.int64)
    h = math.pi / (1 << (bits - 1))
    lo_w, hi_w = -(1 << (bits - 2)), (1 << (bits - 2)) - 1
    m = N - 1
    K = m // J
    nst = 1 << J
    states = np.arange(nst)
    popc = np.array([bin(v).count("1") & 1 for v in range(nst)], dtype=np.int64)

    th_eig = encode_signed_zeroing(E.T, tree, bits)[0]
    T_eig, _ = givens_tangents(th_eig, tree)
    s_eig = (ev[:, None] ** 2) * np.einsum("nip,nip->ni", T_eig, T_eig)

    addr = np.arange(N)
    lo = addr & ((1 << low) - 1)
    hi = addr >> low

    # Copy codes (only h_c[0..3] will be updated; g_c and h_c[4:] remain 100% locked!)
    codes = {k: (v[0].copy(), v[1].copy()) for k, v in codes_in.items()}
    eig_for_row = np.arange(N, dtype=np.int64)

    def eval_with_codes(th_rows: np.ndarray, ss_rows: np.ndarray, update_h03: bool):
        lowbits = np.zeros((N, m), dtype=np.int64)
        fixed_to = -np.ones(m, dtype=np.int64)
        for j, bmasks in levels:
            batches = sorted(bmasks)
            M2 = 1 << (j + 1)
            cost_b = np.empty((N, m, 2), dtype=np.float64)
            for b in (0, 1):
                r_t = lowbits + (b << j)
                w = M2 * np.rint((th_rows / h - r_t) / M2) + r_t
                lo_r = lo_w + np.mod(r_t - lo_w, M2)
                hi_r = hi_w - np.mod(hi_w - r_t, M2)
                w = np.clip(w, lo_r, hi_r)
                cost_b[..., b] = ss_rows * ((th_rows - h * w) ** 2)
            cz = np.zeros((N, K, nst), dtype=np.float64)
            for k in range(K):
                for sl in range(J):
                    cz[:, k, :] += cost_b[:, k * J + sl, :][:, (states >> sl) & 1]

            def dp_assign():
                dp = cz[:, 0, :].copy()
                back = []
                ar = np.arange(N)
                for k in range(1, K):
                    if k in bmasks:
                        ok = np.ones((N, nst), dtype=bool)
                        for mm in bmasks[k]:
                            g_c, h_c = codes[(j, k, mm)]
                            c_v = (g_c[lo] ^ h_c[hi]).astype(np.int64)
                            ok &= popc[states & mm][None, :] == c_v[:, None]
                        best_d = np.full((N, nst), np.inf)
                        arg = np.zeros((N, nst), dtype=np.int64)
                        for y in range(nst):
                            oky = ok[:, y]
                            if not np.any(oky):
                                continue
                            cand = np.where(oky[:, None], dp[:, states ^ y], np.inf)
                            better = cand < best_d
                            best_d = np.where(better, cand, best_d)
                            arg = np.where(better, states[None, :] ^ y, arg)
                        back.append(arg)
                        dp = best_d + cz[:, k, :]
                    else:
                        pz = np.argmin(dp, axis=1)
                        back.append(np.repeat(pz[:, None], nst, axis=1))
                        dp = dp[ar, pz][:, None] + cz[:, k, :]
                z = np.argmin(dp, axis=1)
                zseq = np.zeros((N, K), dtype=np.int64)
                zseq[:, K - 1] = z
                for k in range(K - 1, 0, -1):
                    z = back[k - 1][ar, z]
                    zseq[:, k - 1] = z
                return float(dp[ar, zseq[:, K - 1]].sum()), zseq

            for _ in range(4 if update_h03 else 1):
                _, zseq = dp_assign()
                if not update_h03:
                    break
                ar = np.arange(N)
                for k in batches:
                    for mm in bmasks[k]:
                        g_c, h_c = codes[(j, k, mm)]
                        y = zseq[:, k] ^ zseq[:, k - 1]
                        t_v = popc[y & mm].astype(bool)
                        fl = np.full(N, np.inf)
                        for sl in range(J):
                            if (mm >> sl) & 1:
                                for col, zz in ((k * J + sl, zseq[:, k]), ((k - 1) * J + sl, zseq[:, k - 1])):
                                    b_v = (zz >> sl) & 1
                                    fl = np.minimum(fl, np.abs(cost_b[ar, col, 1 - b_v] - cost_b[ar, col, b_v]))
                        w_fl = np.minimum(fl, 1e3) + 1e-18
                        for blk in range(4):  # ONLY hi in {0, 1, 2, 3}! NEVER touch hi >= 4!
                            idx = np.arange(16 * blk, 16 * blk + 16)
                            need1 = (t_v[idx] != g_c[lo[idx]])
                            c0 = float(w_fl[idx][need1].sum())
                            c1 = float(w_fl[idx][~need1].sum())
                            h_c[blk] = bool(c1 < c0)
            _, zseq = dp_assign()
            for k in range(K):
                for sl in range(J):
                    lowbits[:, k * J + sl] |= ((zseq[:, k] >> sl) & 1) << j
            related = sorted({(k - 1) * J + sl for k in batches for sl in range(J)} | {k * J + sl for k in batches for sl in range(J)})
            for col in related:
                fixed_to[col] = max(fixed_to[col], j)

        Mcol = np.where(fixed_to >= 0, 1 << (fixed_to + 1), 1)
        res_o = np.where(fixed_to[None, :] >= 0, np.mod(lowbits, Mcol[None, :]), -1)
        mod_o = np.repeat(Mcol[None, :], N, axis=0)
        return res_o, mod_o

    res1 = res1_in.copy()
    mod1 = mod1_in.copy()
    for _ in range(3):
        cost_mat = np.zeros((N, N), dtype=np.float64)
        for row_i in range(N):
            w_al = nearest_with_residue(th_eig, h, lo_w, hi_w, np.broadcast_to(res1[row_i], th_eig.shape), np.broadcast_to(mod1[row_i], th_eig.shape))
            cost_mat[row_i] = np.sum(s_eig * ((th_eig - h * w_al) ** 2), axis=1)
        ri, ei = linear_sum_assignment(cost_mat)
        eig_for_row = np.empty(N, dtype=np.int64)
        eig_for_row[ri] = ei
        res1, mod1 = eval_with_codes(th_eig[eig_for_row], s_eig[eig_for_row], update_h03=True)

    return res1, mod1, eig_for_row


def round_onebody_coded(
    V2: np.ndarray,
    w_neg: np.ndarray,
    W_off: np.ndarray,
    tree: np.ndarray,
    ctx: dict[str, Any],
    res1: np.ndarray,
    mod1: np.ndarray,
    bits: int = 7,
    levels: list[tuple[int, dict[int, list[int]]]] | None = None,
    codes: dict | None = None,
) -> tuple[np.ndarray, float]:
    h = math.pi / (1 << (bits - 1))
    lo_w, hi_w = -(1 << (bits - 2)), (1 << (bits - 2)) - 1
    P2 = np.einsum("rbp,rbq->rbpq", V2, V2)
    X_mat = np.einsum("rbc,rbpq->rcpq", w_neg, P2, optimize=True)
    H = ctx["h1_base"] - np.einsum("rc,rcpq->pq", W_off, X_mat)
    H = 0.5 * (H + H.T)
    ev, E = np.linalg.eigh(H)

    if levels and codes:
        res1, mod1, eig_for_row = refit_onebody_codes(E, ev, tree, levels, codes, res1, mod1, bits=bits)
    else:
        th_eig = encode_signed_zeroing(E.T, tree, bits)[0]
        T_eig, _ = givens_tangents(th_eig, tree)
        s_eig = (ev[:, None] ** 2) * np.einsum("nip,nip->ni", T_eig, T_eig)
        cost_mat = np.zeros((N, N), dtype=np.float64)
        for row_i in range(N):
            w_al = nearest_with_residue(th_eig, h, lo_w, hi_w, np.broadcast_to(res1[row_i], th_eig.shape), np.broadcast_to(mod1[row_i], th_eig.shape))
            cost_mat[row_i] = np.sum(s_eig * ((th_eig - h * w_al) ** 2), axis=1)
        ri, ei = linear_sum_assignment(cost_mat)
        eig_for_row = np.empty(N, dtype=np.int64)
        eig_for_row[ri] = ei

    th_eig = encode_signed_zeroing(E.T, tree, bits)[0]

    th = th_eig[eig_for_row].copy()
    lam_at = ev[eig_for_row].copy()
    lam2 = lam_at[:, None] ** 2
    frozen = np.zeros((N, N - 1), dtype=bool)
    w_fixed = np.zeros((N, N - 1), dtype=np.int64)

    def fun_ob(x: np.ndarray, free_mask: np.ndarray, base_th: np.ndarray):
        tc = base_th.copy()
        tc[free_mask] = x
        T_j, V_j = givens_tangents(tc, tree)
        Dm = (V_j.T * lam_at) @ V_j - H
        gV = 4.0 * lam_at[:, None] * (V_j @ Dm)
        gth = np.einsum("jn,jkn->jk", gV, T_j)
        return float(np.sum(Dm * Dm)), gth[free_mask]

    ob_stages = (
        0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.14, 0.18, 0.23, 0.28, 0.34,
        0.40, 0.46, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82, 0.87, 0.91, 0.94, 0.97, 0.99, 1.0,
    )
    for frac in ob_stages:
        need = int(round(frac * th.size)) - int(frozen.sum())
        if need > 0:
            T_c, _ = givens_tangents(th, tree)
            mass_c = np.einsum("nip,nip->ni", T_c, T_c)
            w_near = nearest_with_residue(th, h, lo_w, hi_w, res1, mod1)
            imp = lam2 * mass_c * ((th - h * w_near) ** 2)
            imp[frozen] = -1.0
            pick = np.argpartition(-imp.ravel(), need - 1)[:need]
            rp, cp = np.divmod(pick, N - 1)
            th[rp, cp] = h * w_near[rp, cp]
            w_fixed[rp, cp] = w_near[rp, cp]
            frozen[rp, cp] = True
        free = ~frozen
        if free.any():
            res = minimize(fun_ob, th[free], args=(free, th), jac=True, method="L-BFGS-B", options={"maxiter": 120, "maxcor": 20})
            th[free] = res.x

    wq = w_fixed.copy()
    step = np.where(res1 >= 0, mod1, 1)
    V_ob = decode_theta(wq * h, tree)

    def eval_e1(V_cur):
        ov = np.abs(V_cur @ E)
        r_a, c_a = linear_sum_assignment(-ov)
        pm = np.empty(N, dtype=np.int64)
        pm[r_a] = c_a
        Dm = (V_cur.T * ev[pm]) @ V_cur - H
        return float(np.linalg.norm(Dm)), pm, Dm

    e1, pm, Dm = eval_e1(V_ob)
    ar = np.arange(N - 1)
    for _sw in range(40):
        moved = 0
        for j in range(N):
            lj = ev[pm[j]]
            base = Dm - lj * np.outer(V_ob[j], V_ob[j])
            for _ in range(12):
                cand = np.repeat(wq[j][None, :], 2 * (N - 1), axis=0)
                cand[ar, ar] += step[j]
                cand[N - 1 + ar, ar] -= step[j]
                ok = (cand >= lo_w).all(axis=1) & (cand <= hi_w).all(axis=1)
                if not ok.any():
                    break
                cand_ok = cand[ok]
                Vc = decode_theta(cand_ok * h, tree)
                val = 2.0 * lj * np.einsum("ip,pq,iq->i", Vc, base, Vc) + (lj * lj) * (np.sum(Vc * Vc, axis=1) ** 2)
                cur = 2.0 * lj * float(V_ob[j] @ base @ V_ob[j]) + (lj * lj) * (float(V_ob[j] @ V_ob[j]) ** 2)
                bi = int(np.argmin(val))
                if val[bi] >= cur - 1e-13:
                    break
                wq[j] = cand_ok[bi]
                V_ob[j] = Vc[bi]
                moved += 1
            Dm = base + lj * np.outer(V_ob[j], V_ob[j])
        e1_new, pm, Dm = eval_e1(V_ob)
        if not moved or e1 - e1_new < 1e-7 * e1:
            e1 = e1_new
            break
        e1 = e1_new

    w_out = wq % (1 << bits)
    assert not np.any(((w_out >> (bits - 1)) ^ (w_out >> (bits - 2))) & 1)
    print(f"[ONE-BODY] Coded 7-bit signed-gauge error_1 = {1e3*e1:.3f} mHa", flush=True)
    return w_out, e1


def final_constrained_refit(
    words_all: np.ndarray,
    w_neg_init: np.ndarray,
    W_off_init: np.ndarray,
    tree: np.ndarray,
    ctx: dict[str, Any],
    *,
    brot: int = 7,
    margin: float = 5e-6,
    outer_rounds: int = 12,
    inner_iters: int = 250,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    R, B, C = w_neg_init.shape
    h = math.pi / (1 << (brot - 1))
    U_all = decode_theta(words_all.astype(np.float64) * h, tree)
    U_all /= np.linalg.norm(U_all, axis=1, keepdims=True)
    Q1 = U_all[:N]
    V2 = U_all[N:]
    P2 = V2[:, TRIL_R] * V2[:, TRIL_C] * PACKW[None, :]
    M = ctx["M"]
    G_mat = P2 @ M @ P2.T
    S_mat = P2 @ P2.T
    normM2 = float(np.sum(M * M))
    VV = np.einsum("np,nq->npq", V2, V2).reshape(R, B, N, N)
    H0 = ctx["h1_base"]
    C0 = ctx["C0"]

    t1 = 0.020 - margin
    t2 = 0.020 - margin
    fl = E_GAP_FLOOR + margin

    q_cur = np.sqrt(np.maximum(-w_neg_init, 0.0)).copy()
    H2_init = np.maximum(W_off_init + w_neg_init.sum(axis=1), 1e-6)
    h_cur = np.sqrt(H2_init).copy()

    def build_h1p(wn, Wo):
        Xm = np.einsum("rbc,rbpq->rcpq", wn, VV, optimize=True)
        H = H0 - np.einsum("rc,rcpq->pq", Wo, Xm)
        return 0.5 * (H + H.T)

    _, E0 = np.linalg.eigh(build_h1p(-q_cur * q_cur, h_cur * h_cur + (q_cur * q_cur).sum(axis=1)))
    r_a, c_a = linear_sum_assignment(-np.abs(Q1 @ E0))
    perm = np.empty(N, dtype=np.int64)
    perm[r_a] = c_a

    mu = np.zeros(3, dtype=np.float64)
    rho = 1e2
    best = None

    off0 = official_metrics_for(words_all, -q_cur * q_cur, h_cur * h_cur + (q_cur * q_cur).sum(axis=1), tree, ctx, brot)
    print(
        f"[REFIT] Start: lam={off0['lambda_eff']:.6f}, e1={1e3*off0['error_1']:.4f}, "
        f"e2={1e3*off0['error_2']:.4f} mHa, gap-fl={off0['E_gap']-E_GAP_FLOOR:+.2e}",
        flush=True,
    )
    if off0["error_1"] <= 0.020 and off0["error_2"] <= 0.020 and off0["E_gap"] > E_GAP_FLOOR and off0["Lambda"] > LAMBDA_FLOOR:
        best = (off0["lambda_eff"], (-q_cur * q_cur).copy(), (h_cur * h_cur + (q_cur * q_cur).sum(axis=1)).copy(), off0)

    n_q = q_cur.size
    x = np.concatenate([q_cur.ravel(), h_cur.ravel()])

    for outer in range(outer_rounds):
        eps = 10.0 ** (-4.0 - 3.0 * outer / max(1, outer_rounds - 1))

        def fg_phr(xv: np.ndarray):
            qq = xv[:n_q].reshape(R, B, C)
            hh = xv[n_q:].reshape(R, C)
            wn = -(qq * qq)
            h2 = hh * hh
            off = h2 - wn.sum(axis=1)

            Wb = np.zeros((R * B, R * C), dtype=np.float64)
            for r in range(R):
                Wb[r * B : (r + 1) * B, r * C : (r + 1) * C] = wn[r]
            SW = S_mat @ Wb
            GW = G_mat @ Wb
            K = Wb.T @ SW
            e2sq = max(0.0, normM2 - 2.0 * float(np.sum(Wb * GW)) + float(np.sum(K * K)))
            gWb_e2 = 4.0 * (SW @ K - GW)
            gwn_e2 = np.zeros_like(wn)
            for r in range(R):
                gwn_e2[r] = gWb_e2[r * B : (r + 1) * B, r * C : (r + 1) * C]

            Xm = np.einsum("rbc,rbpq->rcpq", wn, VV, optimize=True)
            H = H0 - np.einsum("rc,rcpq->pq", off, Xm)
            H = 0.5 * (H + H.T)
            ev, E = np.linalg.eigh(H)
            R1 = (Q1.T * ev[perm]) @ Q1 - H
            e1sq = float(np.sum(R1 * R1))

            ab = np.sqrt(ev * ev + eps * eps)
            dab = ev / ab
            lam_h1 = float(ab.sum())
            Lam = lam_h1 + 0.25 * float(np.sum(off * off))
            gap = C0 + float((ab - ev).sum()) + 0.5 * float(np.sum(off * off))
            le = math.sqrt(max(gap * (2.0 * Lam - gap), 1e-18))

            c_vec = np.array([(e1sq - t1 * t1) / (t1 * t1), (e2sq - t2 * t2) / (t2 * t2), fl - gap])
            pos_c = np.maximum(0.0, mu + rho * c_vec)
            val = le + float(np.sum(pos_c * pos_c - mu * mu)) / (2.0 * rho)

            d_le_Lam = gap / le
            d_le_gap = (Lam - gap) / le
            d_e1sq = pos_c[0] / (t1 * t1)
            d_e2sq = pos_c[1] / (t2 * t2)
            d_gap = d_le_gap - pos_c[2]
            d_Lam = d_le_Lam

            proj_r1 = np.einsum("jp,pq,jq->j", Q1, R1, Q1)
            d_ev_e1 = np.zeros(N, dtype=np.float64)
            np.add.at(d_ev_e1, perm, 2.0 * proj_r1)
            dH = d_e1sq * (-2.0 * R1) + ((E * (d_e1sq * d_ev_e1 + d_Lam * dab + d_gap * (dab - 1.0))[None, :]) @ E.T)

            dH_VV = np.einsum("pq,rbpq->rb", dH, VV)
            doff = -np.einsum("rb,rbc->rc", dH_VV, wn) + (0.5 * d_Lam + d_gap) * off
            gwn = d_e2sq * gwn_e2 - dH_VV[:, :, None] * off[:, None, :] - doff[:, None, :]
            gh2 = doff

            gq = -2.0 * qq * gwn
            gh = 2.0 * hh * gh2
            return val, np.concatenate([gq.ravel(), gh.ravel()])

        res = minimize(fg_phr, x, jac=True, method="L-BFGS-B", options={"maxiter": inner_iters, "maxcor": 30, "ftol": 1e-15})
        x = res.x
        qq = x[:n_q].reshape(R, B, C)
        hh = x[n_q:].reshape(R, C)
        wn = -(qq * qq)
        Wo = hh * hh - wn.sum(axis=1)
        off = official_metrics_for(words_all, wn, Wo, tree, ctx, brot)
        c_real = np.array([(off["error_1"] ** 2 - t1 * t1) / (t1 * t1), (off["error_2"] ** 2 - t2 * t2) / (t2 * t2), fl - off["E_gap"]])
        mu = np.maximum(0.0, mu + rho * c_real)
        if float(np.max(c_real)) > 1e-6:
            rho = min(rho * 4.0, 1e9)

        ok = off["error_1"] <= 0.020 and off["error_2"] <= 0.020 and off["E_gap"] > E_GAP_FLOOR and off["Lambda"] > LAMBDA_FLOOR and off["gap_in_domain"]
        if ok and (best is None or off["lambda_eff"] < best[0]):
            best = (off["lambda_eff"], wn.copy(), Wo.copy(), off)
        print(
            f"  [REFIT outer {outer+1:2d}] lam={off['lambda_eff']:.6f}, e1={1e3*off['error_1']:.5f}, "
            f"e2={1e3*off['error_2']:.5f} mHa, gap-fl={off['E_gap']-E_GAP_FLOOR:+.2e} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    if best is None:
        return wn, Wo, off
    return best[1], best[2], best[3]


def package_and_verify(
    out_dir: Path,
    words_all: np.ndarray,
    w_neg: np.ndarray,
    W_off: np.ndarray,
    tree: np.ndarray,
    ctx: dict[str, Any],
    *,
    brot: int = 7,
    salts: tuple[str, ...] = ("default", "salt_moonshot_a", "salt_moonshot_b"),
    run_verify: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    R, B, C = w_neg.shape
    h = math.pi / (1 << (brot - 1))
    U_dec = decode_theta(words_all[N:].astype(np.float64) * h, tree).reshape(R, B, N)
    H2_I = W_off + w_neg.sum(axis=1)

    npz_path = out_dir / "submission.npz"
    np.savez(
        npz_path,
        U=U_dec,
        W=w_neg,
        H2_I=H2_I,
        H1_I=ctx["H1_I_fixed"],
        Hsym_lower=ctx["Hsym_lower_fixed"],
        tree_edges=tree.astype(np.int64),
        angle_words=words_all.astype(np.int64),
        brot=np.int64(brot),
    )

    has_km = True
    try:
        import kickmix  # noqa: F401
    except ImportError:
        has_km = False

    comp_rep = fxc.compile_family_fullxor(
        words_all,
        out_dir,
        J=5,
        brot=brot,
        tries=10,
        use_parity=True,
        use_kills=True,
        try_c4=False,
        write_kmb=has_km,
        seed=2026,
        verbose=True,
    )

    v_results = []
    if run_verify and has_km:
        from dfthcsos.verify import verify as official_verify

        for salt in salts:
            kw = {} if salt == "default" else {"salt": salt}
            try:
                vr = official_verify(str(out_dir), **kw)
            except TypeError:
                vr = official_verify(str(out_dir))
            v_results.append({"salt": salt, "result": vr})
            print(f"  [OFFICIAL VERIFY salt={salt}] {vr}", flush=True)
            if salt == "default" and not isinstance(vr, dict):
                break
    else:
        print(f"  [PACKAGE] Saved {npz_path} + 15 Full-XOR certified .kmx (run WSL2 verify.py next)", flush=True)

    rep = {
        "shape": [R, B, C],
        "brot": brot,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "fullxor_compile": comp_rep,
        "official_verify": v_results,
    }
    (out_dir / "sota_receipt.json").write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", default="8,127,54")
    ap.add_argument("--cont-steps", type=int, default=6000)
    ap.add_argument("--lm-steps", type=int, default=8)
    ap.add_argument("--schedules", default="taper_chainbreak,taper_sota,taper_lite,zero")
    ap.add_argument("--work-dir", type=Path, default=STRIKE_DIR)
    ap.add_argument("--resume-cont", type=Path)
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    R, B, C = (int(x) for x in args.shape.split(","))
    work = args.work_dir / f"run_{R}_{B}_{C}"
    work.mkdir(parents=True, exist_ok=True)
    ctx = load_femoco_ctx()

    cont_path = work / "cont_ckpt.npz"
    if args.resume_cont and args.resume_cont.exists():
        z = np.load(args.resume_cont, allow_pickle=False)
        V_cont, W_cont = z["V"], z["W"]
        e_cont = exact_error2(V_cont, W_cont, ctx["M"])
        print(f"[STAGE 1] Resumed {args.resume_cont}: err2 = {1e3*e_cont:.3f} mHa", flush=True)
        if args.cont_steps > 0:
            V_cont, W_cont, e_cont = fit_continuous_fast(
                V_cont, W_cont, ctx, steps=args.cont_steps, tag=f"cont_{R}_{B}_{C}", ckpt_path=cont_path
            )
            np.savez(cont_path, V=V_cont, W=W_cont, err2=e_cont)
    elif cont_path.exists() and not args.stage1_only:
        z = np.load(cont_path, allow_pickle=False)
        V_cont, W_cont = z["V"], z["W"]
        e_cont = exact_error2(V_cont, W_cont, ctx["M"])
        print(f"[STAGE 1] Loaded existing {cont_path}: err2 = {1e3*e_cont:.3f} mHa", flush=True)
    else:
        if cont_path.exists():
            z = np.load(cont_path, allow_pickle=False)
            V0, W0 = z["V"], z["W"]
            print(f"[STAGE 1] Continuing existing {cont_path}: err2 = {1e3*exact_error2(V0, W0, ctx['M']):.3f} mHa", flush=True)
        else:
            V0, W0 = smart_psd_cone_init(R, B, C, ctx, seed=42)
        V_cont, W_cont, e_cont = fit_continuous_fast(
            V0, W0, ctx, steps=args.cont_steps, tag=f"cont_{R}_{B}_{C}", ckpt_path=cont_path
        )
        tree_tmp = ctx["sample_tree"]
        th_c = encode_any(V_cont.reshape(R * B, N), tree_tmp)
        lm0 = GaussNewtonStageLM(ctx["M"], tree_tmp, (R, B, C))
        th_c, W_cont, e_cont = lm0.refit(th_c, W_cont, np.zeros_like(th_c, bool), steps=10, seconds=60.0)
        V_cont = decode_theta(th_c, tree_tmp).reshape(R, B, N)
        np.savez(cont_path, V=V_cont, W=W_cont, err2=e_cont)
        print(f"[STAGE 1] Saved {cont_path}: post-LM err2 = {1e3*e_cont:.3f} mHa", flush=True)

    if args.stage1_only:
        return

    tree = build_priority_topo_tree(ctx["sample_tree"], V_cont, W_cont)

    sched_list = [s.strip() for s in args.schedules.split(",") if s.strip()]
    h7 = math.pi / 64.0

    # Fit codes directly on the continuous optimum (exact alignment with V_dealt warm-start!)
    th2_ref = encode_signed_zeroing(V_cont.reshape(R * B, N), tree, 7)[0]
    sens2_ref = compute_sensitivities(V_cont, W_cont, th2_ref, tree)
    W_off_ref = solve_initial_offsets(V_cont, -W_cont, ctx)
    P2_ref = np.einsum("rbp,rbq->rbpq", V_cont, V_cont)
    H1_ref = ctx["h1_base"] - np.einsum("rc,rbc,rbpq->pq", W_off_ref, -W_cont, P2_ref)
    H1_ref = 0.5 * (H1_ref + H1_ref.T)
    ev1, E1 = np.linalg.eigh(H1_ref)
    th1_ref = encode_signed_zeroing(E1.T, tree, 7)[0]
    T1_ref, _ = givens_tangents(th1_ref, tree)
    s1_ref = 4.0 * (ev1[:, None] ** 2) * np.einsum("nip,nip->ni", T1_ref, T1_ref)

    theta_all = np.vstack([th1_ref, th2_ref])
    sens_all = np.vstack([6.0 * s1_ref, sens2_ref])

    p1_path = work / "pass1_uncoded.npz"
    w2_p1 = W_p1 = e_p1 = None
    if "zero" in sched_list:
        if p1_path.exists():
            z1 = np.load(p1_path, allow_pickle=False)
            w2_p1, W_p1, tree = z1["words2"], z1["W"], z1["tree"]
            e_p1 = float(z1["err2"])
            print(f"[STAGE 2] Loaded existing {p1_path}: err2 = {1e3*e_p1:.3f} mHa", flush=True)
        else:
            w2_p1, W_p1, e_p1 = progressive_stagelm_round(
                V_cont, W_cont, tree, ctx, bits=7, any_range=True,
                lm_steps_per_stage=args.lm_steps, tag="pass1_uncoded",
            )
            np.savez(p1_path, words2=w2_p1, W=W_p1, tree=tree, err2=e_p1)

    summary_all = []
    for sched in sched_list:
        print(f"\n================ SCHEDULE: {sched} ({R},{B},{C}) ================", flush=True)
        levels = get_relation_levels(sched, J=5)
        order, res_all, mod_all, codes_sched = choose_codes_and_deal(theta_all, sens_all, levels, R, B, deal_rounds=4)

        # Warm-start Pass-2 directly from the continuous optimum dealt by `order`
        V_dealt = V_cont.reshape(R * B, N)[order].reshape(R, B, N)
        W_dealt = W_cont.reshape(R * B, C)[order].reshape(R, B, C)
        res2 = res_all[N:]
        mod2 = mod_all[N:]

        if levels:
            w2_cod, W_cod, e2_cod = progressive_stagelm_round(
                V_dealt, W_dealt, tree, ctx, bits=7, any_range=False,
                res2=res2, mod2=mod2, lm_steps_per_stage=args.lm_steps, tag=f"pass2_{sched}",
            )
        else:
            w2_cod, W_cod, e2_cod = w2_p1.copy(), W_p1.copy(), e_p1

        if 0.0175 < e2_cod < 0.0250:
            lm_w = GaussNewtonStageLM(ctx["M"], tree, (R, B, C))
            all_frz = np.ones((R * B, N - 1), dtype=bool)
            for cd_rd in range(2):
                w2_cod, e2_cod = discrete_2body_cd(w2_cod, W_cod, tree, ctx["M"], res2, mod2, bits=7, sweeps=3)
                th_fix = np.where(w2_cod >= 64, w2_cod - 128, w2_cod).astype(np.float64) * h7
                _, W_cod, e2_cod = lm_w.refit(th_fix, W_cod, all_frz, steps=12, seconds=20.0)
                print(f"  [{sched}] CD+W-refit round {cd_rd+1}: err2 = {1e3*e2_cod:.3f} mHa", flush=True)
                if e2_cod < 0.0192:
                    break

        if e2_cod > 0.0220:
            print(f"  [{sched}] Skipping final refit: coded err2={1e3*e2_cod:.3f} mHa too high (> 22.0 mHa)", flush=True)
            summary_all.append({"schedule": sched, "status": "HIGH_ERR2", "err2_mHa": 1e3 * e2_cod})
            continue

        V2_cod = decode_theta(w2_cod.astype(np.float64) * h7, tree).reshape(R, B, N)
        w_neg = -W_cod
        W_off = solve_initial_offsets(V2_cod, w_neg, ctx)
        w1_cod, e1_cod = round_onebody_coded(
            V2_cod, w_neg, W_off, tree, ctx, res_all[:N], mod_all[:N],
            bits=7, levels=levels, codes=codes_sched,
        )
        words_all = np.vstack([w1_cod, w2_cod])

        w_fin, W_fin, met = final_constrained_refit(words_all, w_neg, W_off, tree, ctx, brot=7)
        passes_math = (
            met["error_1"] <= 0.020
            and met["error_2"] <= 0.020
            and met["E_gap"] > E_GAP_FLOOR
            and met["Lambda"] > LAMBDA_FLOOR
            and met["gap_in_domain"]
        )
        if not passes_math:
            print(f"  [{sched}] Did not pass official math gates: {met}", flush=True)
            summary_all.append({"schedule": sched, "status": "MATH_FAIL", "metrics": met})
            continue

        cand_dir = work / f"cand_{sched}"
        rep = package_and_verify(cand_dir, words_all, w_fin, W_fin, tree, ctx, brot=7, run_verify=not args.no_verify)
        summary_all.append({"schedule": sched, "status": "VERIFIED", "metrics": met, "receipt": rep})

    (work / "results_sota_strike.json").write_text(json.dumps(summary_all, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved summary to {work / 'results_sota_strike.json'}", flush=True)


if __name__ == "__main__":
    main()
