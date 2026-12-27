# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""GPU driver: continuous fits and quantization-aware (Givens-angle) annealing.

  python gpu_run.py fit R B C --iters 20000 [--init NPZ] [--tag T] [--minutes 20]
  python gpu_run.py quant NPZ --brot 7 [--stages 8] [--iters-per-stage 1500] [--tag T]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_fit import DEV, Target, decode_torch, fit_U  # noqa: E402
import givens as gv  # noqa: E402

SAMPLE = HERE.parents[1] / "data" / "official" / "sample_submission" / "dfthcsos" / "submission.npz"


def build_init(R, B, C, seed=0):
    d = np.load(SAMPLE)
    U = d["U"].astype(np.float64)
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    w = d["W"].astype(np.float64)
    ref = np.load(HERE / "ref_cache.npz")
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    Phi = U[..., rows] * U[..., cols] * sc
    X = np.einsum("rbc,rbp->rcp", w, Phi)
    E = np.sum(X ** 2, axis=(1, 2))
    groups = np.argsort(E)[::-1]
    rng = np.random.default_rng(seed)
    U0 = np.zeros((R, B, 76))
    w0 = np.zeros((R, B, C))
    for i in range(R):
        r = groups[i % len(groups)]
        imp = np.linalg.norm(w[r], axis=1)
        keep = np.argsort(imp)[::-1][:min(B, 60)]
        Ub = U[r, keep]
        if B > len(keep):
            extra = Ub[rng.integers(len(keep), size=B - len(keep))] + 0.1 * rng.normal(size=(B - len(keep), 76))
            Ub = np.vstack([Ub, extra])
        if i >= len(groups):
            Ub = Ub + 0.1 * rng.normal(size=Ub.shape)
        Ub = Ub / np.linalg.norm(Ub, axis=1, keepdims=True)
        _, s_, vt = np.linalg.svd(X[r], full_matrices=False)
        Cc = min(C, len(s_))
        Xt = s_[:Cc, None] * vt[:Cc]
        Ph = Ub[:, rows] * Ub[:, cols] * sc
        ww = np.linalg.solve(Ph @ Ph.T + 1e-8 * np.eye(B), Ph @ Xt.T)
        U0[i] = Ub
        w0[i, :, :Cc] = ww * (0.1 if i >= len(groups) else 1.0)
    return U0, w0, d["tree_edges"]


def cmd_fit(a):
    tgt = Target()
    if a.init:
        d = np.load(a.init)
        U0, w0 = d["U"], d["w"]
        edges = d["tree_edges"] if "tree_edges" in d.files else np.load(SAMPLE)["tree_edges"]
        R, B, C = w0.shape
    else:
        R, B, C = a.R, a.B, a.C
        U0, w0, edges = build_init(R, B, C, seed=a.seed)
    tag = a.tag or f"g_R{R}_B{B}_C{C}"
    e0 = tgt.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
    print(f"[{tag}] init {1e3 * e0:.2f} mHa", flush=True)
    def ckpt(e2, U, w):
        np.savez(HERE / "runs" / f"{tag}.npz", U=U, w=w, tree_edges=edges, error2=e2)

    best = fit_U(tgt, U0, w0, iters=a.iters, label=tag, log_every=a.log_every, history=a.history,
                 time_limit=a.minutes * 60 if a.minutes else None, checkpoint=ckpt)
    e2, U, w = best
    np.savez(HERE / "runs" / f"{tag}.npz", U=U, w=w, tree_edges=edges, error2=e2)
    print(f"[{tag}] best exact error_2 = {1e3 * e2:.3f} mHa -> runs/{tag}.npz", flush=True)


def cmd_quant(a):
    """Anneal Givens angles onto the brot grid with a periodic penalty."""
    tgt = Target()
    d = np.load(a.npz)
    U0, w0 = d["U"], d["w"]
    edges = np.asarray(d["tree_edges"] if "tree_edges" in d.files else np.load(SAMPLE)["tree_edges"])
    R, B, C = w0.shape
    brot = a.brot
    s = float(1 << (brot - 1))
    th0, dc = gv.encode(U0.reshape(-1, 76), edges)
    theta = torch.tensor(th0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    E = [(int(p), int(c)) for p, c in edges]
    tag = a.tag or f"q{brot}_R{R}_B{B}_C{C}"
    t0 = time.time()

    def two_body(th, ww):
        U = decode_torch(th, E).reshape(R, B, 76)
        return tgt.loss(U, ww)

    mus = np.geomspace(a.mu0, a.mu1, a.stages)
    hist = []
    for k, mu in enumerate(mus):
        opt = torch.optim.LBFGS([theta, w], lr=1.0, max_iter=50, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-16)

        def closure():
            opt.zero_grad()
            L2 = two_body(theta, w)
            pen = (torch.sin(s * theta) ** 2).sum() / s ** 2
            L = L2 + mu * pen
            L.backward()
            return L

        for _ in range(max(1, a.iters_per_stage // 50)):
            opt.step(closure)
        with torch.no_grad():
            dist = torch.abs(theta * s / math.pi - torch.round(theta * s / math.pi)).max().item()
            U = decode_torch(theta, E).reshape(R, B, 76)
        e_cont = tgt.exact_error2(U, w)
        # snapped evaluation with w re-fit (w-only LBFGS)
        words = np.mod(np.rint(theta.detach().cpu().numpy() * s / math.pi).astype(np.int64), 1 << brot)
        e_snap, w_snap = snap_eval(tgt, words, w.detach(), edges, brot, R, B, C, iters=a.snap_iters)
        hist.append(dict(stage=k, mu=float(mu), cont=e_cont, snapped=e_snap, maxdist=dist))
        print(f"  [{tag}] stage {k} mu={mu:.3g}: cont {1e3 * e_cont:.3f} mHa | snapped+w {1e3 * e_snap:.3f} mHa "
              f"| max grid dist {dist:.3f} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(HERE / "runs" / f"{tag}.npz", words=words, w=w_snap, tree_edges=edges, brot=brot,
                 error2=e_snap, dc=dc)
    (HERE / "runs" / f"{tag}.json").write_text(json.dumps(hist, indent=1))


def shrink_once(U, w, R1, B1, C1, rows, cols, sc):
    """Drop weakest groups (energy), points (||w_rb||) and copies (per-group SVD)."""
    R, B, C = w.shape
    Phi = U[..., rows] * U[..., cols] * sc
    X = np.einsum("rbc,rbp->rcp", w, Phi)
    E = np.sum(X ** 2, axis=(1, 2))
    keep_r = np.sort(np.argsort(E)[::-1][:R1])
    U, w, X = U[keep_r], w[keep_r], X[keep_r]
    if C1 < C:
        w2 = np.zeros((R1, B, C1))
        for i in range(R1):
            A_, s_, _ = np.linalg.svd(X[i], full_matrices=False)
            w2[i] = w[i] @ A_[:, :C1]
        w = w2
    if B1 < B:
        U2 = np.zeros((R1, B1, 76))
        w3 = np.zeros((R1, B1, w.shape[2]))
        for i in range(R1):
            imp = np.linalg.norm(w[i], axis=1)
            kb = np.sort(np.argsort(imp)[::-1][:B1])
            U2[i], w3[i] = U[i, kb], w[i, kb]
        U, w = U2, w3
    return U, w


def cmd_shrink(a):
    tgt = Target()
    d = np.load(a.npz)
    U, w = d["U"].astype(np.float64), d["w"].astype(np.float64)
    edges = d["tree_edges"] if "tree_edges" in d.files else np.load(SAMPLE)["tree_edges"]
    ref = np.load(HERE / "ref_cache.npz")
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    R0, B0, C0 = w.shape
    R1, B1, C1 = a.R1, a.B1, a.C1
    tag = a.tag or f"sh_R{R1}_B{B1}_C{C1}"
    t0 = time.time()
    for k in range(1, a.rounds + 1):
        Rk = int(round(R0 + (R1 - R0) * k / a.rounds))
        Bk = int(round(B0 + (B1 - B0) * k / a.rounds))
        Ck = int(round(C0 + (C1 - C0) * k / a.rounds))
        U, w = shrink_once(U, w, Rk, Bk, Ck, rows, cols, sc)
        e_cut = tgt.exact_error2(torch.tensor(U, device=DEV), torch.tensor(w, device=DEV))
        it = a.iters_final if k == a.rounds else a.iters_per_round
        e2, U, w = fit_U(tgt, U, w, iters=it, label=f"{tag} r{k} ({Rk},{Bk},{Ck})", log_every=it)
        print(f"[{tag}] round {k}: ({Rk},{Bk},{Ck}) after cut {1e3 * e_cut:.2f} -> refit {1e3 * e2:.3f} mHa "
              f"({time.time() - t0:.0f}s)", flush=True)
        np.savez(HERE / "runs" / f"{tag}.npz", U=U, w=w, tree_edges=edges, error2=e2)


def cmd_merge(a):
    """Exactly merge k consecutive groups (block-diagonal w) into big groups: (R,B,C)->(R/k, kB, kC)."""
    d = np.load(a.npz)
    U, w = d["U"].astype(np.float64), d["w"].astype(np.float64)
    R, B, C = w.shape
    k = a.k
    ref = np.load(HERE / "ref_cache.npz")
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    Phi = U[..., rows] * U[..., cols] * sc
    E = np.sum(np.einsum("rbc,rbp->rcp", w, Phi) ** 2, axis=(1, 2))
    order = np.argsort(E)[::-1]
    # deal groups round-robin so each big group gets a mix of strong and weak groups
    Rb = R // k
    U2 = np.zeros((Rb, k * B, 76))
    w2 = np.zeros((Rb, k * B, k * C))
    slots = [[] for _ in range(Rb)]
    for i, r in enumerate(order[: Rb * k]):
        slots[i % Rb].append(r)
    for g, members in enumerate(slots):
        for j, r in enumerate(members):
            U2[g, j * B:(j + 1) * B] = U[r]
            w2[g, j * B:(j + 1) * B, j * C:(j + 1) * C] = w[r]
    tgt = Target()
    e = tgt.exact_error2(torch.tensor(U2, device=DEV), torch.tensor(w2, device=DEV))
    print(f"merged ({R},{B},{C}) -> ({Rb},{k * B},{k * C}); dropped groups: {R - Rb * k}; error_2 = {1e3 * e:.3f} mHa")
    np.savez(HERE / "runs" / a.out, U=U2, w=w2, tree_edges=d["tree_edges"], error2=e)


def cmd_pq(a):
    """Progressive quantization: freeze the angles nearest the grid, re-optimize the rest."""
    tgt = Target()
    d = np.load(a.npz)
    U0, w0 = d["U"], d["w"]
    edges = np.asarray(d["tree_edges"] if "tree_edges" in d.files else np.load(SAMPLE)["tree_edges"])
    R, B, C = w0.shape
    brot = a.brot
    s = float(1 << (brot - 1))
    th0, dc = gv.encode(U0.reshape(-1, 76), edges)
    E = [(int(p), int(c)) for p, c in edges]
    tag = a.tag or f"pq{brot}_R{R}_B{B}_C{C}"
    theta = torch.tensor(th0, dtype=tgt.dtype, device=DEV)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    frozen = torch.zeros_like(theta, dtype=torch.bool)
    fracs = [float(x) for x in a.fracs.split(",")]
    t0 = time.time()
    hist = []
    for k, frac in enumerate(fracs):
        with torch.no_grad():
            q = theta * s / math.pi
            dist = torch.abs(q - torch.round(q))
            dist[frozen] = -1.0
            n_target = int(round(frac * theta.numel()))
            n_new = n_target - int(frozen.sum())
            if n_new > 0:
                cand = dist.clone()
                cand[frozen] = float("inf")
                idx = torch.topk(cand.flatten(), n_new, largest=False).indices
                fl = frozen.flatten()
                fl[idx] = True
                frozen = fl.view_as(frozen)
                theta = torch.where(frozen, torch.round(q) * math.pi / s, theta)
        free = (~frozen).to(tgt.dtype)
        th_free = theta.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th_free, w], lr=1.0, max_iter=50, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-16)
        th_fix = theta.detach()

        def closure():
            opt.zero_grad()
            th = th_fix * (1 - free) + th_free * free
            U = decode_torch(th, E).reshape(R, B, 76)
            L = tgt.loss(U, w)
            if a.mu:
                L = L + a.mu * ((torch.sin(s * th) ** 2) * free).sum() / s ** 2
            L.backward()
            return L

        n_it = a.iters_last if frac >= 1.0 else a.iters_per_stage
        for _ in range(max(1, n_it // 50)):
            opt.step(closure)
        with torch.no_grad():
            theta = th_fix * (1 - free) + th_free.detach() * free
            U = decode_torch(theta, E).reshape(R, B, 76)
        e = tgt.exact_error2(U, w)
        hist.append(dict(stage=k, frac=frac, error2=e))
        print(f"  [{tag}] frozen {frac:.4f}: error_2 = {1e3 * e:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
        words = np.mod(np.rint(theta.cpu().numpy() * s / math.pi).astype(np.int64), 1 << brot)
        np.savez(HERE / "runs" / f"{tag}.npz", words=words, w=w.detach().cpu().numpy().astype(np.float64),
                 tree_edges=edges, brot=brot, error2=e, frac=frac, dc=dc,
                 theta=theta.cpu().numpy().astype(np.float64))
    (HERE / "runs" / f"{tag}.json").write_text(json.dumps(hist, indent=1))


def parent_amplitudes(theta, edges):
    """r[m, t] = |amplitude entering Givens edge t| for each vector (numpy)."""
    M, E = theta.shape
    v = np.zeros((M, E + 1))
    v[:, 0] = 1.0
    r = np.zeros((M, E))
    cs, sn = np.cos(theta), np.sin(theta)
    for t in range(E):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        r[:, t] = np.hypot(vp, vc)
        v[:, p] = cs[:, t] * vp - sn[:, t] * vc
        v[:, c] = sn[:, t] * vp + cs[:, t] * vc
    return r


def cmd_pq2(a):
    """Damage-ordered progressive quantization with final weight refit."""
    tgt = Target()
    d = np.load(a.npz)
    U0, w0 = d["U"], d["w"]
    edges = np.asarray(d["tree_edges"] if "tree_edges" in d.files else np.load(SAMPLE)["tree_edges"])
    R, B, C = w0.shape
    brot = a.brot
    s = float(1 << (brot - 1))
    th0, dc = gv.encode(U0.reshape(-1, 76), edges)
    E = [(int(p), int(c)) for p, c in edges]
    tag = a.tag or f"pq2_{brot}_R{R}_B{B}_C{C}"
    theta = torch.tensor(th0, dtype=tgt.dtype, device=DEV)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    frozen = torch.zeros_like(theta, dtype=torch.bool)
    fracs = [float(x) for x in a.fracs.split(",")]
    t0 = time.time()
    hist = []
    for k, frac in enumerate(fracs):
        with torch.no_grad():
            q = theta * s / math.pi
            dist = torch.abs(q - torch.round(q))
            r = torch.tensor(parent_amplitudes(theta.cpu().numpy().astype(np.float64), edges),
                             dtype=tgt.dtype, device=DEV)
            wn = (w.detach() ** 2).sum(dim=2).reshape(-1, 1)  # (R*B, 1)
            damage = (dist * r) ** 2 * wn
            n_target = int(round(frac * theta.numel()))
            n_new = n_target - int(frozen.sum())
            if n_new > 0:
                cand = damage.clone()
                cand[frozen] = float("inf")
                idx = torch.topk(cand.flatten(), n_new, largest=False).indices
                fl = frozen.flatten().clone()
                fl[idx] = True
                frozen = fl.view_as(frozen)
                theta = torch.where(frozen, torch.round(q) * math.pi / s, theta)
        free = (~frozen).to(tgt.dtype)
        th_free = theta.clone().requires_grad_(True)
        params = [th_free, w] if frac < 1.0 else [w]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=50, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-16)
        th_fix = theta.detach()

        def closure():
            opt.zero_grad()
            th = th_fix * (1 - free) + th_free * free
            U = decode_torch(th, E).reshape(R, B, 76)
            L = tgt.loss(U, w)
            L.backward()
            return L

        n_it = a.iters_last if frac >= 1.0 else a.iters_per_stage
        for _ in range(max(1, n_it // 50)):
            opt.step(closure)
        with torch.no_grad():
            theta = th_fix * (1 - free) + th_free.detach() * free
            U = decode_torch(theta, E).reshape(R, B, 76)
        e = tgt.exact_error2(U, w)
        hist.append(dict(stage=k, frac=frac, error2=e))
        print(f"  [{tag}] frozen {frac:.4f}: error_2 = {1e3 * e:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
        words = np.mod(np.rint(theta.cpu().numpy() * s / math.pi).astype(np.int64), 1 << brot)
        np.savez(HERE / "runs" / f"{tag}.npz", words=words, w=w.detach().cpu().numpy().astype(np.float64),
                 tree_edges=edges, brot=brot, error2=e, frac=frac, dc=dc,
                 theta=theta.cpu().numpy().astype(np.float64))
    (HERE / "runs" / f"{tag}.json").write_text(json.dumps(hist, indent=1))


def snap_eval(tgt, words, w_init, edges, brot, R, B, C, iters=200):
    th = torch.tensor(np.pi * words / (1 << (brot - 1)), dtype=torch.float64, device=DEV)
    U = decode_torch(th, [(int(p), int(c)) for p, c in edges]).reshape(R, B, 76).to(tgt.dtype)
    w = w_init.clone().detach().to(tgt.dtype).requires_grad_(True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=50, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-12, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        L = tgt.loss(U, w)
        L.backward()
        return L

    for _ in range(max(1, iters // 50)):
        opt.step(closure)
    e = tgt.exact_error2(U, w)
    return e, w.detach().cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fit")
    f.add_argument("R", type=int, nargs="?")
    f.add_argument("B", type=int, nargs="?")
    f.add_argument("C", type=int, nargs="?")
    f.add_argument("--iters", type=int, default=5000)
    f.add_argument("--init", type=str, default=None)
    f.add_argument("--tag", type=str, default=None)
    f.add_argument("--minutes", type=float, default=None)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--log-every", type=int, default=500)
    f.add_argument("--history", type=int, default=20)
    q = sub.add_parser("quant")
    q.add_argument("npz")
    q.add_argument("--brot", type=int, default=7)
    q.add_argument("--stages", type=int, default=8)
    q.add_argument("--iters-per-stage", type=int, default=1000)
    q.add_argument("--mu0", type=float, default=1e-6)
    q.add_argument("--mu1", type=float, default=1e-1)
    q.add_argument("--snap-iters", type=int, default=200)
    q.add_argument("--tag", type=str, default=None)
    p = sub.add_parser("pq")
    p.add_argument("npz")
    p.add_argument("--brot", type=int, default=7)
    p.add_argument("--fracs", type=str, default="0.5,0.75,0.875,0.94,0.97,0.985,0.993,0.997,1.0")
    p.add_argument("--iters-per-stage", type=int, default=600)
    p.add_argument("--iters-last", type=int, default=600)
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--tag", type=str, default=None)
    s = sub.add_parser("shrink")
    s.add_argument("npz")
    s.add_argument("R1", type=int)
    s.add_argument("B1", type=int)
    s.add_argument("C1", type=int)
    s.add_argument("--rounds", type=int, default=6)
    s.add_argument("--iters-per-round", type=int, default=1000)
    s.add_argument("--iters-final", type=int, default=4000)
    s.add_argument("--tag", type=str, default=None)
    m = sub.add_parser("merge")
    m.add_argument("npz")
    m.add_argument("k", type=int)
    m.add_argument("out")
    p2 = sub.add_parser("pq2")
    p2.add_argument("npz")
    p2.add_argument("--brot", type=int, default=10)
    p2.add_argument("--fracs", type=str,
                    default="0.3,0.5,0.65,0.75,0.83,0.89,0.93,0.96,0.975,0.985,0.992,0.996,0.998,0.9995,1.0")
    p2.add_argument("--iters-per-stage", type=int, default=500)
    p2.add_argument("--iters-last", type=int, default=600)
    p2.add_argument("--tag", type=str, default=None)
    a = ap.parse_args()
    {"fit": cmd_fit, "quant": cmd_quant, "pq": cmd_pq, "pq2": cmd_pq2, "shrink": cmd_shrink,
     "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
