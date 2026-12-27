#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""TURBO Zero-Cancellation FP32-Diff + Zero-Atomic BMM Over-Param Fade-Shrink Fitter on RTX 5050.

Combines:
  1. Zero-cancellation FP32-difference residual E = E0 - Bm - Bm^T (CPU-FP64 recenter).
  2. Zero-atomic symmetric gather + batched bmm for gV (eliminates CUDA index_add_ contention).
  3. Automatic TF32 -> IEEE-FP32 precision shift whenever recenter detects TF32 noise floor.
  4. Exact nonlinear leave-one-out vector/square selection + smooth quadratic fade ramp.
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

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402
from fade_shrink_gpu import exact_drop_masks, overparam_psd_init  # noqa: E402

N = cs.N
NP = cs.NP
TRIL_R = cs.TRIL_R
TRIL_C = cs.TRIL_C
PACKW = cs.PACKW
INV_PACKW = cs.INV_PACKW

SYM_IDX_NP = np.zeros((N, N), dtype=np.int64)
SYM_IDX_NP[TRIL_R, TRIL_C] = np.arange(NP, dtype=np.int64)
SYM_IDX_NP[TRIL_C, TRIL_R] = np.arange(NP, dtype=np.int64)


@torch.no_grad()
def turbo_lbfgs_fit(
    V0: np.ndarray,
    W0: np.ndarray,
    M_np: np.ndarray,
    *,
    steps: int = 3000,
    recenter: int = 100,
    mem: int = 25,
    use_tf32: bool = True,
    fade_b_mask: np.ndarray | None = None,
    fade_c_mask: np.ndarray | None = None,
    fade_mu: float = 0.0,
    signed: bool = False,
    kappa: float = 0.0,
    coff: float = 1.465,
    tag: str = "turbo",
    report: int = 1000,
    ckpt_path: Path | None = None,
    verify_grad: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Zero-Cancellation FP32-Diff + Zero-Atomic BMM Diagonal-GN L-BFGS with Auto-IEEE Switch."""
    tf32_on = bool(use_tf32)
    torch.backends.cuda.matmul.allow_tf32 = tf32_on
    torch.set_float32_matmul_precision("high" if tf32_on else "highest")
    dev = torch.device("cuda")
    R, B, C = W0.shape
    K = R * C

    rr_t = torch.tensor(TRIL_R, device=dev)
    cc_t = torch.tensor(TRIL_C, device=dev)
    sym_idx_t = torch.tensor(SYM_IDX_NP, device=dev)
    pw32 = torch.tensor(PACKW, dtype=torch.float32, device=dev)
    inv_pw32 = torch.tensor(INV_PACKW, dtype=torch.float32, device=dev)

    V_in = V0.astype(np.float64).copy()
    n0 = np.maximum(np.linalg.norm(V_in, axis=2, keepdims=True), 1e-12)
    V_in /= n0
    W_in = W0.astype(np.float64).copy() * (n0 ** 2)
    if not signed:
        W_in = np.maximum(W_in, 0.0)

    V = torch.tensor(V_in, dtype=torch.float64, device=dev)
    q = torch.tensor(W_in if signed else np.sqrt(W_in), dtype=torch.float64, device=dev)

    fmask_d = None
    if fade_mu > 0.0 and (fade_b_mask is not None or fade_c_mask is not None):
        fm = np.zeros((R, B, C), dtype=np.float64)
        if fade_b_mask is not None:
            fm[fade_b_mask, :] = 1.0
        if fade_c_mask is not None:
            for r in range(R):
                fm[r, :, fade_c_mask[r]] = 1.0
        fmask_d = torch.tensor(fm, dtype=torch.float64, device=dev)

    st: dict[str, torch.Tensor | float] = {}

    def do_recenter() -> float:
        Vref = V.clone()
        Wref = q.clone() if signed else (q * q)
        Vc = Vref.cpu().numpy()
        Wc = Wref.cpu().numpy()
        P0_np = Vc[:, :, TRIL_R] * Vc[:, :, TRIL_C] * PACKW[None, None, :]
        X0_np = np.matmul(Wc.transpose(0, 2, 1), P0_np)
        Xf_np = X0_np.reshape(K, NP)
        E0_np = M_np - Xf_np.T @ Xf_np
        f0 = float(np.sum(E0_np * E0_np))
        K_np = np.matmul(X0_np, X0_np.transpose(0, 2, 1))
        z2_np = np.einsum("rbc,rcd,rbd->rb", Wc, K_np, Wc, optimize=True)
        x2_np = np.einsum("rcc->rc", K_np)
        v2_np = np.sum(Vc * Vc, axis=2)
        st.update(
            V0=Vref, W0=Wref,
            V0f=Vref.float(), W0f=Wref.float(),
            P0f=torch.tensor(P0_np, dtype=torch.float32, device=dev),
            X0f=torch.tensor(Xf_np, dtype=torch.float32, device=dev),
            E0f=torch.tensor(E0_np, dtype=torch.float32, device=dev),
            z2=torch.tensor(z2_np, dtype=torch.float64, device=dev),
            x2=torch.tensor(x2_np, dtype=torch.float64, device=dev),
            v2=torch.tensor(v2_np, dtype=torch.float64, device=dev),
        )
        return math.sqrt(max(f0, 0.0))

    def precond_inv() -> torch.Tensor:
        hv = 8.0 * st["z2"] * st["v2"]
        hv = (hv + 1e-2 * hv.mean()).unsqueeze(2).expand_as(V)
        hw = 4.0 * st["x2"].unsqueeze(1) * (st["v2"].unsqueeze(2) ** 2)
        hq = hw if signed else 4.0 * (q * q) * hw
        if fmask_d is not None:
            hq = hq + (2.0 if signed else 12.0 * (q * q)) * float(fade_mu) * fmask_d * (st["v2"].unsqueeze(2) ** 2)
        hq = (hq + 1e-2 * hq.mean()).expand_as(q)
        return torch.cat([1.0 / hv.reshape(-1), 1.0 / hq.reshape(-1)])

    def eval_fg() -> tuple[float, torch.Tensor]:
        dv = (V - st["V0"]).float()
        v0f = st["V0f"]
        dP = (dv[:, :, rr_t] * v0f[:, :, cc_t] + v0f[:, :, rr_t] * dv[:, :, cc_t] + dv[:, :, rr_t] * dv[:, :, cc_t]) * pw32
        Wcur = q if signed else (q * q)
        dW = (Wcur - st["W0"]).float()
        Wcur_f = st["W0f"] + dW
        dX = (torch.matmul(dW.transpose(1, 2), st["P0f"]) + torch.matmul(Wcur_f.transpose(1, 2), dP)).reshape(K, NP)
        Bm = dX.T @ (st["X0f"] + 0.5 * dX)
        E = st["E0f"] - Bm - Bm.T
        f = float(E.pow(2).sum(dtype=torch.float64))
        gX = (-4.0 * ((st["X0f"] + dX) @ E)).view(R, C, NP)

        # Zero-atomic symmetric gather + batched bmm!
        Pcur_f = st["P0f"] + dP
        gW_d = torch.matmul(Pcur_f, gX.transpose(1, 2)).double()
        gdP_s = torch.matmul(Wcur_f, gX).reshape(R * B, NP) * inv_pw32
        H_mat = gdP_s[:, sym_idx_t]
        Vcur_f = (v0f + dv).reshape(R * B, N)
        gV_d = (2.0 * torch.bmm(H_mat, Vcur_f.unsqueeze(-1)).squeeze(-1)).view(R, B, N).double()

        if fmask_d is not None:
            v2d = (V * V).sum(dim=2, keepdim=True)
            we = Wcur * v2d
            f += float(fade_mu * (fmask_d * we * we).sum())
            gW_d = gW_d + (2.0 * fade_mu) * fmask_d * we * v2d
            gV_d = gV_d + (4.0 * fade_mu) * (fmask_d * we * Wcur).sum(dim=2, keepdim=True) * V

        if signed and kappa > 0.0:
            v2d = (V * V).sum(dim=2, keepdim=True)
            we = Wcur * v2d
            we_abs = torch.sqrt(we * we + 1e-12)
            a = we_abs.sum(dim=1, keepdim=True)
            s_raw = we.sum(dim=1, keepdim=True)
            s = torch.sqrt(s_raw * s_raw + 1e-12)
            term = a + (coff - 1.0) * s
            f += float(kappa * 0.25 * (term * term - (coff * s) ** 2).sum())
            d_we = (kappa * 0.5) * (term * (we / we_abs) + ((coff - 1.0) * term - (coff * coff) * s) * (s_raw / s))
            gW_d = gW_d + d_we * v2d
            gV_d = gV_d + 2.0 * (d_we * Wcur).sum(dim=2, keepdim=True) * V

        gq_d = gW_d if signed else (2.0 * q * gW_d)
        return f, torch.cat([gV_d.reshape(-1), gq_d.reshape(-1)])

    def move(d: torch.Tensor, alpha: float) -> None:
        nV = V.numel()
        V.add_(d[:nV].view_as(V), alpha=alpha)
        q.add_(d[nV:].view_as(q), alpha=alpha)

    t0 = time.time()
    err = do_recenter()
    f, g = eval_fg()

    if verify_grad:
        d_chk = torch.randn_like(g)
        d_chk /= d_chk.norm()
        move(d_chk, 1e-3)
        f_base, g_base = eval_fg()
        eps_fd = 1e-4
        move(d_chk, eps_fd)
        f_p, _ = eval_fg()
        move(d_chk, -2.0 * eps_fd)
        f_m, _ = eval_fg()
        move(d_chk, eps_fd - 1e-3)
        fd = (f_p - f_m) / (2.0 * eps_fd)
        an = float(g_base @ d_chk)
        rel = abs(fd - an) / max(abs(an), 1e-12)
        print(f"  [GRAD CHECK] fd={fd:.6e} an={an:.6e} rel_err={rel:.2e}", flush=True)
        tol_chk = 5e-3 if tf32_on else 1e-4
        assert rel < tol_chk, f"Gradient mismatch: rel={rel}"
        f, g = eval_fg()

    h0 = precond_inv()
    S_h: list[torch.Tensor] = []
    Y_h: list[torch.Tensor] = []
    R_h: list[torch.Tensor] = []
    evals = 0
    prev_f_rc = f

    for it in range(1, steps + 1):
        qv = g.clone()
        als = []
        for sv, yv, rv in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            a = rv * (sv @ qv)
            als.append(a)
            qv = qv - a * yv
        qv = qv * h0
        if S_h:
            yl, sl = Y_h[-1], S_h[-1]
            qv = qv * ((sl @ yl) / ((yl * h0) @ yl).clamp_min(1e-30))
        for sv, yv, rv, a in zip(S_h, Y_h, R_h, reversed(als)):
            qv = qv + (a - rv * (yv @ qv)) * sv
        d = -qv
        gtd = float(g @ d)
        if not (gtd < 0.0):
            S_h.clear(); Y_h.clear(); R_h.clear()
            d = -(h0 * g)
            gtd = float(g @ d)

        alpha = 1.0
        accepted = False
        f_new, g_new = f, g
        for k_ls in range(12):
            move(d, alpha)
            f_try, g_try = eval_fg()
            evals += 1
            if math.isfinite(f_try) and f_try <= f + 1e-4 * alpha * gtd:
                f_new, g_new = f_try, g_try
                accepted = True
                break
            move(d, -alpha)
            alpha *= 0.5 if k_ls else 0.25
        if not accepted:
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
            if tf32_on and f > prev_f_rc * 1.005:
                tf32_on = False
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")
                S_h.clear(); Y_h.clear(); R_h.clear()
                print(f"  [{tag}] Auto-switched TF32 -> IEEE-FP32 at it={it} (err2={1e3*err:.3f} mHa)", flush=True)
                f, g = eval_fg()
            prev_f_rc = min(prev_f_rc, f)
            h0 = precond_inv()
            if it % report == 0 or it == steps:
                dt = time.time() - t0
                print(
                    f"  [{tag}] it={it:5d}/{steps} exact_err2={1e3*err:.3f} mHa "
                    f"({it/max(dt,1e-3):.1f} it/s, {evals/it:.2f} ev/it, {'tf32' if tf32_on else 'ieee'}, {dt:.1f}s)",
                    flush=True,
                )
            if ckpt_path is not None and (it % 2000 == 0 or it == steps):
                Vc = V.cpu().numpy()
                Wc = (q.cpu().numpy() if signed else (q.cpu().numpy() ** 2))
                nc = np.maximum(np.linalg.norm(Vc, axis=2, keepdims=True), 1e-12)
                np.savez(ckpt_path, V=Vc / nc, W=Wc * (nc ** 2), err2=err, it=it)

    V_out = V.cpu().numpy()
    W_out = (q.cpu().numpy() if signed else (q.cpu().numpy() ** 2))
    nc = np.maximum(np.linalg.norm(V_out, axis=2, keepdims=True), 1e-12)
    V_out /= nc
    W_out *= nc ** 2
    return V_out, W_out, cs.exact_error2(V_out, W_out, M_np)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="9,127,45")
    ap.add_argument("--start", default="9,220,60")
    ap.add_argument("--resume-stage0", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-steps", type=int, default=6000)
    ap.add_argument("--stage-steps", type=int, default=2500)
    ap.add_argument("--final-steps", type=int, default=20000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    Rt, Bt, Ct = (int(x) for x in args.target.split(","))
    Rs, Bs, Cs = (int(x) for x in args.start.split(","))
    assert Rt == Rs

    ctx = cs.load_femoco_ctx()
    M = ctx["M"]

    if (Rt, Bt, Ct) == (9, 127, 45) and (Rs, Bs, Cs) == (9, 220, 60):
        ladder = [(195, 56), (172, 53), (154, 50), (140, 48), (132, 46), (127, 45)]
    elif (Rt, Bt, Ct) == (8, 127, 54) and (Rs, Bs, Cs) == (8, 220, 68):
        ladder = [(195, 64), (172, 61), (154, 58), (140, 56), (132, 55), (127, 54)]
    else:
        n_st = 6
        ladder = [
            (int(round(Bs + (Bt - Bs) * s_i / n_st)), int(round(Cs + (Ct - Cs) * s_i / n_st)))
            for s_i in range(1, n_st + 1)
        ]
        ladder[-1] = (Bt, Ct)

    if args.resume_stage0 and args.resume_stage0.exists():
        z = np.load(args.resume_stage0, allow_pickle=False)
        V, W = z["V"], z["W"]
        print(f"[RESUME] Loaded {args.resume_stage0} shape={W.shape}: exact_err2={1e3*cs.exact_error2(V, W, M):.3f} mHa", flush=True)
    else:
        V, W = overparam_psd_init(Rs, Bs, Cs, M, seed=args.seed)

    V, W, err = turbo_lbfgs_fit(
        V, W, M, steps=args.init_steps, recenter=100, report=1000, use_tf32=True,
        tag=f"init_{Rs}_{Bs}_{Cs}", verify_grad=True,
        ckpt_path=args.out.with_name(args.out.stem + "_stage0.npz"),
    )

    for st_i, (Bn, Cn) in enumerate(ladder, 1):
        Bc, Cc = W.shape[1], W.shape[2]
        print(f"\n=== FADE-SHRINK STAGE {st_i}/{len(ladder)}: ({Rt},{Bc},{Cc}) -> ({Rt},{Bn},{Cn}) | start={1e3*err:.3f} mHa ===", flush=True)
        drop_b, drop_c = exact_drop_masks(V, W, M, Bn, Cn)

        for mu in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            V, W, err = turbo_lbfgs_fit(
                V, W, M, steps=250, recenter=125, report=250, use_tf32=True,
                fade_b_mask=drop_b, fade_c_mask=drop_c, fade_mu=mu,
                tag=f"fade{st_i}_mu{mu:g}",
            )

        Vn = np.zeros((Rt, Bn, N), dtype=np.float64)
        Wn = np.zeros((Rt, Bn, Cn), dtype=np.float64)
        for r in range(Rt):
            kb = ~drop_b[r]
            kc = ~drop_c[r]
            Vn[r] = V[r, kb]
            Wn[r] = W[r][np.ix_(kb, kc)]
        err_cut = cs.exact_error2(Vn, Wn, M)
        print(f"  [EXCISE {st_i}] ({Rt},{Bn},{Cn}) post-cut exact_err2 = {1e3*err_cut:.3f} mHa (jump = {1e3*(err_cut-err):+.3f} mHa)", flush=True)
        V, W = Vn, Wn

        is_final = (Bn == Bt and Cn == Ct)
        if is_final:
            V, W, err = turbo_lbfgs_fit(
                V, W, M, steps=args.final_steps - 4000, recenter=100, report=1000, use_tf32=True,
                tag=f"final_tf32_{Rt}_{Bn}_{Cn}", ckpt_path=args.out,
            )
            V, W, err = turbo_lbfgs_fit(
                V, W, M, steps=4000, recenter=100, report=1000, use_tf32=False,
                tag=f"final_ieee_{Rt}_{Bn}_{Cn}", ckpt_path=args.out,
            )
        else:
            V, W, err = turbo_lbfgs_fit(
                V, W, M, steps=args.stage_steps, recenter=100, report=1000, use_tf32=True,
                tag=f"relax_{Rt}_{Bn}_{Cn}",
                ckpt_path=args.out.with_name(args.out.stem + f"_stage{st_i}.npz"),
            )

    np.savez(args.out, V=V, W=W, err2=err)
    print(f"\n[DONE] Final ({Rt},{Bt},{Ct}) saved to {args.out}: exact_err2 = {1e3*err:.4f} mHa", flush=True)


if __name__ == "__main__":
    main()
