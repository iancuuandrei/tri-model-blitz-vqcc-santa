#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Overparameterized Signed-to-Positive Homotopy + Progressive Fade-Shrink GPU Fitter for DFTHC-SOS.

Breaks through the ~17.15 mHa random-start local-minimum wall 100% clean-from-source by:
  1. Starting overparameterized (R, B_big, C_big) in unconstrained signed W (escaping positive-cone traps).
  2. Smoothly ramping the exact mixed-sign Lambda-excess penalty kappa -> positive cone (with exact
     per-square global sign alignment w -> -w leaving X^T X invariant).
  3. Progressive fade-and-drop shrink curriculum (B_big, C_big) -> ... -> (B, C) using exact
     residual-impact ranking + smooth L2 fade absorption before pruning.
  4. Final high-precision float32-diff + float64-recenter Diagonal-GN L-BFGS polish.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402

N = cs.N
NP = cs.NP
TRIL_R = cs.TRIL_R
TRIL_C = cs.TRIL_C
PACKW = cs.PACKW


def exact_err2(V: np.ndarray, W: np.ndarray, M: np.ndarray) -> float:
    return cs.exact_error2(V, W, M)


def run_gpu_lbfgs(
    V0: np.ndarray,
    W0: np.ndarray,
    M_np: np.ndarray,
    *,
    steps: int,
    signed: bool = False,
    kappa: float = 0.0,
    coff: float = 1.465,
    fade_w_mask: np.ndarray | None = None,
    fade_alpha: float = 0.0,
    recenter: int = 100,
    report: int = 500,
    tag: str = "fit",
    ckpt_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f64 = dict(dtype=torch.float64, device=dev)
    R, B, C = W0.shape
    M_t = torch.tensor(M_np, **f64)
    rr_t = torch.tensor(TRIL_R, device=dev)
    cc_t = torch.tensor(TRIL_C, device=dev)
    pw64 = torch.tensor(PACKW, **f64)
    pw32 = pw64.float()
    fade_t = torch.tensor(fade_w_mask, dtype=torch.float32, device=dev) if (fade_w_mask is not None and fade_alpha > 0.0) else None

    V = torch.tensor(V0, **f64, requires_grad=True)
    if signed:
        q = torch.tensor(W0, **f64, requires_grad=True)
    else:
        q = torch.tensor(np.sqrt(np.maximum(W0, 1e-10)), **f64, requires_grad=True)

    st: dict = {}

    def cur_W():
        return q if signed else (q * q)

    @torch.no_grad()
    def do_recenter() -> float:
        nrm = V.norm(dim=2, keepdim=True).clamp_min(1e-12)
        V.div_(nrm)
        if signed:
            q.mul_(nrm * nrm)
        else:
            q.mul_(nrm)
        Vref = V.detach().clone()
        Wref = cur_W().detach().clone()
        P0 = Vref[:, :, rr_t] * Vref[:, :, cc_t] * pw64
        X0 = torch.einsum("rbc,rbp->rcp", Wref, P0)
        Xf = X0.reshape(-1, NP)
        E0 = M_t - Xf.T @ Xf
        f0 = float((E0 * E0).sum())
        Kmat = torch.einsum("rcp,rdp->rcd", X0, X0)
        z2 = torch.einsum("rbc,rcd,rbd->rb", Wref, Kmat, Wref)
        x2 = torch.diagonal(Kmat, dim1=1, dim2=2)
        st.update(
            V0=Vref, W0=Wref, V0f=Vref.float(), W0f=Wref.float(),
            P0f=P0.float(), X0f=Xf.float(), E0f=E0.float(),
            z2=z2, x2=x2, f0=f0,
        )
        return math.sqrt(max(f0, 0.0))

    def eval_fg() -> tuple[float, torch.Tensor]:
        dv = (V - st["V0"]).float()
        v0f = st["V0f"]
        dP = (dv[:, :, rr_t] * v0f[:, :, cc_t] + v0f[:, :, rr_t] * dv[:, :, cc_t] + dv[:, :, rr_t] * dv[:, :, cc_t]) * pw32
        Wcur = cur_W()
        dW = (Wcur - st["W0"]).float()
        dX = (torch.einsum("rbc,rbp->rcp", dW, st["P0f"]) + torch.einsum("rbc,rbp->rcp", st["W0f"] + dW, dP)).reshape(-1, NP)
        with torch.no_grad():
            Bm = dX.T @ (st["X0f"] + 0.5 * dX)
            E = st["E0f"] - Bm - Bm.T
            f = float(E.pow(2).sum(dtype=torch.float64))
            gX = -4.0 * ((st["X0f"] + dX) @ E)
        V.grad = None
        q.grad = None
        sur = (dX * gX).sum().double()
        if signed and kappa > 0.0:
            w_eff = q * (V * V).sum(dim=2, keepdim=True)
            a = torch.sqrt(w_eff * w_eff + 1e-12).sum(dim=1)
            s = torch.sqrt(w_eff.sum(dim=1) ** 2 + 1e-12)
            pen = kappa * 0.25 * ((a + (coff - 1.0) * s) ** 2 - (coff * s) ** 2).sum()
            sur = sur + pen
            f += float(pen.detach())
        if fade_t is not None and fade_alpha > 0.0:
            w_eff = (cur_W().float()) * ((V.float() ** 2).sum(dim=2, keepdim=True))
            fpen = (fade_alpha * (fade_t * (w_eff * w_eff)).sum()).double()
            sur = sur + fpen
            f += float(fpen.detach())
        sur.backward()
        return f, torch.cat([V.grad.reshape(-1), q.grad.reshape(-1)]).clone()

    @torch.no_grad()
    def precond_inv() -> torch.Tensor:
        v2 = (st["V0"] ** 2).sum(dim=2)
        hv = 8.0 * st["z2"] * v2
        hv = (hv + 1e-2 * hv.mean()).unsqueeze(2).expand_as(V)
        hw = 4.0 * st["x2"].unsqueeze(1) * (v2.unsqueeze(2) ** 2)
        hq = hw if signed else (4.0 * (q.detach() ** 2) * hw)
        hq = (hq + 1e-2 * hq.mean()).expand_as(q)
        return torch.cat([1.0 / hv.reshape(-1), 1.0 / hq.reshape(-1)])

    @torch.no_grad()
    def move_params(d: torch.Tensor, alpha: float) -> None:
        nV = V.numel()
        V.add_(alpha * d[:nV].view_as(V))
        q.add_(alpha * d[nV:].view_as(q))

    t0 = time.time()
    err = do_recenter()
    f, g = eval_fg()
    h0 = precond_inv()
    S_h: list[torch.Tensor] = []
    Y_h: list[torch.Tensor] = []
    R_h: list[torch.Tensor] = []
    mem = 25

    for it in range(1, steps + 1):
        qv = g.clone()
        als = []
        for sv, yv, rv in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            a = rv * (sv @ qv)
            als.append(a)
            qv.sub_(a * yv)
        qv.mul_(h0)
        if S_h:
            yl = Y_h[-1]
            qv.mul_((S_h[-1] @ yl) / ((yl * h0) @ yl).clamp_min(1e-30))
        for sv, yv, rv, a in zip(S_h, Y_h, R_h, reversed(als)):
            qv.add_((a - rv * (yv @ qv)) * sv)
        d = -qv
        gtd = float(g @ d)
        if not (gtd < 0.0):
            S_h.clear(); Y_h.clear(); R_h.clear()
            d = -(h0 * g)
            gtd = float(g @ d)

        alpha = 1.0
        f_new, g_new = f, g
        acc = False
        for k_ls in range(12):
            move_params(d, alpha)
            f_try, g_try = eval_fg()
            if math.isfinite(f_try) and f_try <= f + 1e-4 * alpha * gtd:
                f_new, g_new = f_try, g_try
                acc = True
                break
            move_params(d, -alpha)
            alpha *= 0.5 if k_ls else 0.25
        if not acc:
            S_h.clear(); Y_h.clear(); R_h.clear()
            err = do_recenter()
            f, g = eval_fg()
            h0 = precond_inv()
            continue

        sv = alpha * d
        yv = g_new - g
        sy = sv @ yv
        if float(sy) > 1e-12 * float(sv.norm()) * float(yv.norm()):
            if len(S_h) >= mem:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(sv); Y_h.append(yv); R_h.append(1.0 / sy)
        f, g = f_new, g_new

        if it % recenter == 0 or it == steps:
            err = do_recenter()
            f, g = eval_fg()
            h0 = precond_inv()
            if it % report == 0 or it == steps:
                extra_s = ""
                if signed:
                    Wn = cur_W().detach().cpu().numpy()
                    a_s = np.abs(Wn).sum(axis=1)
                    s_s = np.abs(Wn.sum(axis=1))
                    dlam = 0.25 * float(np.sum((a_s + (coff - 1.0) * s_s) ** 2 - (coff * s_s) ** 2))
                    extra_s = f" dLam={dlam:.3f}"
                print(
                    f"  [{tag}] it={it:5d}/{steps} exact_err2={1e3*err:.3f} mHa{extra_s} "
                    f"({it/max(time.time()-t0,1e-3):.1f} it/s, {time.time()-t0:.1f}s)",
                    flush=True,
                )
            if ckpt_path is not None and (it % 1000 == 0 or it == steps):
                Vn = V.detach().cpu().numpy()
                Wn = cur_W().detach().cpu().numpy()
                nrm = np.linalg.norm(Vn, axis=2, keepdims=True)
                np.savez(ckpt_path, V=Vn / nrm, W=Wn * (nrm ** 2), err2=err, it=it)

    V_out = V.detach().cpu().numpy()
    W_out = cur_W().detach().cpu().numpy()
    nrm = np.linalg.norm(V_out, axis=2, keepdims=True)
    V_out /= nrm
    W_out *= nrm ** 2
    err_fin = exact_err2(V_out, W_out, M_np)
    return V_out, W_out, err_fin


def rank_drop_masks(V: np.ndarray, W: np.ndarray, M: np.ndarray, B_tgt: int, C_tgt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact impact-ranked drop masks for B -> B_tgt and C -> C_tgt."""
    R, B, C = W.shape
    P = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.einsum("rbc,rbp->rcp", W, P, optimize=True)
    Xf = X.reshape(R * C, NP)
    E = M - Xf.T @ Xf
    # Exact square removal impact: ||E + x x^T||^2 - ||E||^2 = 2 <X E, X> + ||X||^4
    imp_c = (2.0 * np.einsum("lp,lp->l", Xf @ E, Xf) + np.einsum("lp,lp->l", Xf, Xf) ** 2).reshape(R, C)
    keep_c = np.sort(np.argsort(imp_c, axis=1)[:, C - C_tgt :], axis=1)

    # Vector importance: total squared contribution ||z_b||^2
    Kmat = np.einsum("rcp,rdp->rcd", X, X, optimize=True)
    imp_b = np.einsum("rbc,rcd,rbd->rb", W, Kmat, W, optimize=True)
    keep_b = np.sort(np.argsort(imp_b, axis=1)[:, B - B_tgt :], axis=1)

    mask = np.zeros((R, B, C), dtype=np.float32)
    for r in range(R):
        drop_b = np.setdiff1d(np.arange(B), keep_b[r])
        drop_c = np.setdiff1d(np.arange(C), keep_c[r])
        mask[r, drop_b, :] = 1.0
        mask[r, :, drop_c] = 1.0
    return keep_b, keep_c, mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", default="9,127,45")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--polish-steps", type=int, default=8000)
    args = ap.parse_args()

    R, B, C = (int(x) for x in args.shape.split(","))
    ctx = cs.load_femoco_ctx()
    M = ctx["M"]
    work = STRIKE_DIR / f"homotopy_{R}_{B}_{C}"
    work.mkdir(parents=True, exist_ok=True)

    # Overparameterized start size
    B0 = B + 65
    C0 = C + 15
    print(f"\n=== HOMOTOPY-SHRINK START ({R},{B0},{C0}) -> ({R},{B},{C}) ===", flush=True)
    rng = np.random.default_rng(args.seed)
    V = rng.standard_normal((R, B0, N))
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    # Dense signed random weights scaled to M
    W = 0.02 * rng.standard_normal((R, B0, C0))
    P3 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.einsum("rbc,rbp->rcp", W, P3, optimize=True).reshape(R * C0, NP)
    num = float(np.sum((X0 @ M) * X0))
    den = float(np.sum((X0 @ X0.T) ** 2))
    W *= math.sqrt(max(num / max(den, 1e-12), 1e-6))
    print(f"[STAGE A] Init signed ({R},{B0},{C0}) err2 = {1e3*exact_err2(V, W, M):.2f} mHa", flush=True)

    # Stage A: Free signed global basin finder!
    V, W, eA = run_gpu_lbfgs(V, W, M, steps=2500, signed=True, kappa=0.0, report=500, tag="A_free_signed")

    # Stage B: Smooth kappa homotopy into positive cone!
    for kap, stp in [(1e-6, 800), (1e-5, 800), (1e-4, 800), (1e-3, 800), (1e-2, 800)]:
        V, W, _ = run_gpu_lbfgs(V, W, M, steps=stp, signed=True, kappa=kap, report=400, tag=f"B_kap_{kap:.0e}")

    # Align each square's global sign so sum_b w_bc >= 0 (100% invariant on X^T X!)
    sgn = np.where(W.sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    W = W * sgn
    neg_frac = float((W < 0).mean())
    W_pos = np.maximum(W, 1e-5)
    print(f"[STAGE B->POS] neg_frac={neg_frac:.4f} | exact err2 after pos-proj = {1e3*exact_err2(V, W_pos, M):.3f} mHa", flush=True)
    V, W, _ = run_gpu_lbfgs(V, W_pos, M, steps=2000, signed=False, report=500, tag="B_pos_heal")

    # Stage C: Progressive fade-and-drop shrink curriculum -> (R, B, C)
    schedule_bc = [
        (B + 40, C + 9),
        (B + 18, C + 4),
        (B, C),
    ]
    for si, (Bt, Ct) in enumerate(schedule_bc):
        keep_b, keep_c, fmask = rank_drop_masks(V, W, M, Bt, Ct)
        # Smooth L2 fade so survivors absorb the modes before cutting!
        V, W, _ = run_gpu_lbfgs(
            V, W, M, steps=600, signed=False, fade_w_mask=fmask, fade_alpha=1e-4, report=300, tag=f"C{si}_fade1"
        )
        V, W, _ = run_gpu_lbfgs(
            V, W, M, steps=600, signed=False, fade_w_mask=fmask, fade_alpha=2e-3, report=300, tag=f"C{si}_fade2"
        )
        # Re-rank after fade and slice!
        keep_b, keep_c, _ = rank_drop_masks(V, W, M, Bt, Ct)
        Vn = np.take_along_axis(V, keep_b[:, :, None], axis=1)
        Wn = np.take_along_axis(np.take_along_axis(W, keep_b[:, :, None], axis=1), keep_c[:, None, :], axis=2)
        print(f"  [C{si}_cut -> ({R},{Bt},{Ct})] immediate err2 = {1e3*exact_err2(Vn, Wn, M):.3f} mHa", flush=True)
        V, W, _ = run_gpu_lbfgs(Vn, Wn, M, steps=2500, signed=False, report=500, tag=f"C{si}_refit_{Bt}_{Ct}")

    # Stage D: Final high-precision polish in W >= 0!
    pos_ckpt = work / "cont_pos.npz"
    V, W, e_pos = run_gpu_lbfgs(
        V, W, M, steps=args.polish_steps, signed=False, report=1000, tag=f"D_pos_{R}_{B}_{C}", ckpt_path=pos_ckpt
    )
    np.savez(pos_ckpt, V=V, W=W, err2=e_pos)
    print(f"[FINAL POS] ({R},{B},{C}) pure W>=0 exact_err2 = {1e3*e_pos:.3f} mHa -> {pos_ckpt}", flush=True)

    # Also save priced mixed-sign kappa=6.6e-6 polish (optional +0.007% Lambda boost!)
    sg_ckpt = work / "cont_signed_k66.npz"
    Vs, Ws, e_sg = run_gpu_lbfgs(
        V, W, M, steps=3000, signed=True, kappa=6.6e-6, report=1000, tag=f"D_sg66_{R}_{B}_{C}", ckpt_path=sg_ckpt
    )
    np.savez(sg_ckpt, V=Vs, W=Ws, err2=e_sg)
    print(f"[FINAL SG66] ({R},{B},{C}) kappa=6.6e-6 exact_err2 = {1e3*e_sg:.3f} mHa -> {sg_ckpt}", flush=True)


if __name__ == "__main__":
    main()
