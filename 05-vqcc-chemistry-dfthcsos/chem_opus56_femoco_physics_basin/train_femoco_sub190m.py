#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Cold quantization-aware factorization of FeMoCo76o113e for VQCC Task 3 (dfthcsos).

Input: only the official FCIDUMP and fixed shift file, read through the official modules.

  1 cold fit   random rows, damped Gauss-Newton with preconditioned CG on
                 V = ||Y'Y - M'||_F^2 + price * lambda_h2,   Y_(r c) = sum_b w_rbc pack(u_rb u_rb')
  2 tree       re-encode the rows on DEFAULT_TREE (or --tree); --search-tree refines it for this fit
  3 shaping    the same solver with the predicted rounding error of that tree added to V
  4 locking    round the stiffest free angles, re-converge every other angle and all weights,
               repeat with growing chunks until all angles are grid words; later passes free
               all but the stiffest angles and lock them again, and the best table is kept
  5 finish     weights and offsets at fixed angles, energy gap, one-body rows, official metrics

Typical use:
  python train_femoco_sub190m.py --shape 11,127,37 --brot 7 --out runs/r11
  python train_femoco_sub190m.py --dry-run --device cpu --out runs/dry
Every stage writes a checkpoint to --out; rerunning the same command resumes from it.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(os.environ.get("DFTHCSOS", HERE.parents[1] / "data" / "official" / "verifiers" / "dfthcsos"))
sys.path.insert(0, str(OFFICIAL.parent))
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.scoreinfra import reference as official_ref  # noqa: E402

N, E = 76, 75
I, J = np.tril_indices(N)
FAC = np.sqrt(2.0 - (I == J))
D = len(FAC)  # 2926
F32, F64 = torch.float32, torch.float64
GAP_FLOOR = 3.914898  # verify.py requires E_gap above this
GAP_AIM = 3.914901

# Default tree, parent-child in order. Found by tree search under price_law on the pooled rows of four cold
# fits: its forecast rounding error is 0.90 of the starter tree on every cold fit tested. Locked on the (9,127,48)
# fit it gave 23.41 mHa against 27.77 for the starter; other trees with the same forecast gave up to 25.50.
DEFAULT_TREE = [tuple(map(int, e.split("-"))) for e in (
    "0-34 0-17 34-53 0-27 17-13 34-61 53-57 0-4 27-14 17-37 13-22 34-44 61-71 53-40 57-55 0-5 4-2 27-30 14-10 "
    "17-16 37-35 13-23 22-25 34-67 44-45 61-63 71-68 53-50 40-49 57-56 55-42 0-1 4-6 2-3 27-29 30-26 14-12 10-9 "
    "17-20 16-19 37-36 35-38 13-15 22-24 25-21 34-31 67-65 44-46 45-48 61-73 63-60 71-69 68-74 53-51 50-52 40-33 "
    "57-54 56-58 42-43 29-28 14-7 9-11 17-18 15-8 31-32 65-64 48-47 61-62 73-66 60-59 71-72 69-70 74-75 40-39 "
    "42-41 "
).split()]


def pack(x):
    return x[..., I, J] * FAC


def unpack(v):
    m = np.zeros(v.shape[:-1] + (N, N))
    m[..., I, J] = m[..., J, I] = v / FAC
    return m


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- Hamiltonian


def sos_density(apply, base, steps=4000, tol=1e-8, x=None):
    """Density 0 <= X <= 2 maximizing the dual of the offset problem; offsets are -Y pack(X).

    apply(x) returns Y'Y x for packed x. Accelerated projected gradient with restarts;
    7.5 exceeds the largest eigenvalue of the two-body target (7.24).
    """
    x = pack(1.5 * np.eye(N)) if x is None else x.copy()
    last, pb, j = x.copy(), pack(base), 0
    for k in range(steps):
        d, q = np.linalg.eigh(unpack(x - (pb + apply(x)) / 7.5))
        new = pack((q * d.clip(0.0, 2.0)) @ q.T)
        move = new - last
        if (x - new) @ move > 0:
            j = 0
        x, last, j = new + j / (j + 3) * move, new, j + 1
        if k > 20 and np.linalg.norm(move) < tol:
            break
    return last


def hamiltonian(cache):
    """Packed two-body target M, one-body base matrix, and the optimal SOS density."""
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    fixed = official_ref.load_fixed_shifts()
    S = np.asarray(dm.symmetric_from_lower(fixed["Hsym_lower"], N), np.float64)
    beta = float(fixed["H1_I"]) - 0.5 * float(np.trace(S))
    t = official_ref.load_reference(official_ref.check_fcidump())
    tei = np.asarray(t["tei"], np.float64)
    h1 = np.asarray(t["oei"], np.float64) - 0.5 * np.einsum("prrq->pq", tei)
    base = h1 - 0.5 * t["electrons"] * S + beta * np.eye(N)
    M = tei[I, J][:, I, J] * FAC * FAC[:, None]
    ps, pe = pack(S), pack(np.eye(N))
    M += 0.5 * (np.outer(ps, pe) + np.outer(pe, ps))
    M = 0.5 * (M + M.T)
    g0 = float(official_ref.UPPER_ENERGY) - float(t["ecore"]) + int(t["electrons"]) * beta
    del tei, t
    gc.collect()
    dens = sos_density(lambda x: M @ x, base)
    h = base + unpack(M @ dens)
    gap = float(g0 + abs(np.linalg.eigvalsh(h)).sum() - np.trace(h) + 0.5 * dens @ M @ dens)
    out = dict(M=M, base=base, g0=np.float64(g0), dens=dens, gap=np.float64(gap), S=S, beta=np.float64(beta))
    np.savez(cache, **out)
    return out


# --------------------------------------------------------------------------- batched kernels


class Kernel:
    """Ordered Givens tree and packed projector maps for many rows at once."""

    def __init__(self, dev, edges):
        self.dev = dev
        self.i, self.j = (torch.as_tensor(x, device=dev) for x in (I, J))
        self.fac = torch.as_tensor(FAC, device=dev, dtype=F32)
        sym = np.zeros((N, N), np.int64)
        sym[I, J] = sym[J, I] = np.arange(D)
        self.sym = torch.as_tensor(sym.ravel(), device=dev)
        self.scale = torch.as_tensor(np.where(np.eye(N) > 0, 1.0, math.sqrt(0.5)).ravel(), device=dev, dtype=F32)
        self.set_tree(edges)

    def set_tree(self, edges):
        self.tree = np.asarray(edges, np.int64)
        self.edges = [(int(p), int(c)) for p, c in self.tree]
        have, below = np.eye(N), np.zeros((E, N))
        for k in range(E - 1, -1, -1):
            p, c = self.edges[k]
            have[p] += have[c]
            below[k] = have[p]
        self.below = torch.as_tensor(below, device=self.dev, dtype=F32)  # leaf v lies under split k

    def rows(self, th, tangents=True):
        """Rows u (n, N) and, if asked, T (n, E, N) with T_k = du / dtheta_k."""
        th = th.T
        c, s = th.cos(), th.sin()
        u = th.new_zeros(N, th.shape[1])
        u[0] = 1.0
        T = th.new_zeros(N, E, th.shape[1]) if tangents else None
        for k, (p, q) in enumerate(self.edges):
            v = u[p].clone()
            u[p], u[q] = c[k] * v, s[k] * v
            if tangents:
                g = T[p, :k].clone()
                T[p, :k], T[q, :k] = c[k] * g, s[k] * g
                T[p, k], T[q, k] = -s[k] * v, c[k] * v
        return u.T.contiguous(), (T.permute(2, 1, 0).contiguous() if tangents else None)

    def angles(self, u):
        """Exact inverse of rows() for unit rows, in the gauge with nonnegative subtree radii."""
        v = u.T.clone()
        th = u.new_zeros(E, u.shape[0])
        for k in range(E - 1, -1, -1):
            p, q = self.edges[k]
            th[k] = torch.atan2(v[q], v[p])
            v[p] = torch.hypot(v[p], v[q])
        return th.T.contiguous()

    def project(self, u):
        return u.index_select(1, self.i) * u.index_select(1, self.j) * self.fac

    def dproject(self, u, du):
        a, b = u.index_select(1, self.i), u.index_select(1, self.j)
        return (a * du.index_select(1, self.j) + du.index_select(1, self.i) * b) * self.fac

    def pull(self, u, z):
        """Gradient of <z, pack(uu')> with respect to u: 2 unpack(z) u."""
        full = (z.index_select(1, self.sym) * self.scale).view(-1, N, N)
        return 2.0 * torch.bmm(full, u.unsqueeze(2)).squeeze(2)


# --------------------------------------------------------------------------- Gauss-Newton solver


H0, POW = 2.6e-8, 0.615


def price_law(H):
    """Share of an angle's curvature that survives re-convergence: H for tiny H, 1.21e-3 H^0.615
    above 2.6e-8. Fitted to the error increments of real locking runs (see the dossier)."""
    return H / (1.0 + (H / H0) ** (1.0 - POW))


def price_slope(H):
    t = (H / H0) ** (1.0 - POW)
    return (1.0 + POW * t) / (1.0 + t) ** 2


class Fit:
    """Angles, weights and damped Gauss-Newton steps on the merit

        V = ||Y'Y - M'||^2 + price * lambda_h2 + noise * sum_bk phi(H_bk),
        H_bk = 4 a_bk^2 ||(wY)_b||^2,   phi = price_law.

    H_bk is the curvature of the squared error in angle k of row b. With noise = step^2 / 12
    the last term is the rounding error expected after re-converging everything that is still
    free. All gradients are half gradients and all curvatures half Hessians.
    """

    def __init__(self, ham, shape, edges, dev, brot=7, tilt=True, seed=0):
        self.R, self.B, self.C = shape
        self.K, self.n, self.dev, self.brot = self.R * self.C, self.R * self.B, dev, brot
        self.grid = 2.0 * math.pi / 2**brot
        self.k = Kernel(dev, edges)
        dens = ham["dens"]
        # The gap at the exact tensor is above its floor. Adding tau d d' to the target
        # lowers it by tau |d|^4 / 2 at a cost of tau |d|^2 in error.
        n2 = float(dens @ dens)
        tau = max(0.0, 2.0 * (float(ham["gap"]) - GAP_FLOOR) / n2) if tilt else 0.0
        unit = dens / math.sqrt(n2)
        self.tilt = tau
        self.M = torch.as_tensor(ham["M"] + tau * np.outer(unit, unit), device=dev, dtype=F32)
        self.dens = torch.as_tensor(unpack(dens), device=dev, dtype=F32)
        self.price = self.noise = 0.0
        self.damp, self.damp_max = 1e-3, 10.0
        self.cg = 0
        gen = torch.Generator().manual_seed(seed)
        u = torch.randn(self.n, N, generator=gen, dtype=F64).to(dev)
        self.theta = self.k.angles(u / u.norm(dim=1, keepdim=True))
        self.w = torch.zeros(self.R, self.B, self.C, device=dev, dtype=F32)
        self.frozen = torch.zeros(self.n, E, device=dev, dtype=torch.bool)

    # ---- merit and derivatives

    def merit(self, theta, w):
        """V and its parts; keeps the intermediates needed by linearize()."""
        s = {}
        u, _ = self.k.rows(theta, False)
        s["u"] = u = u.to(F32)
        s["P"] = P = self.k.project(u).view(self.R, self.B, D)
        s["Yg"] = Yg = torch.bmm(w.mT, P)
        s["y"] = y = Yg.reshape(self.K, D)
        s["res"] = res = torch.addmm(self.M, y.T, y, beta=-1.0)
        s["e2"] = float(torch.linalg.vector_norm(res, dtype=F64)) ** 2
        val = s["e2"]
        if self.price:
            occ = 1.0 - ((u @ self.dens) * u).sum(1).view(self.R, self.B)
            a = (w * w + 1e-10).sqrt()
            m = torch.einsum("rbc,rb->rc", w, occ)
            am = (m * m + 1e-10).sqrt()
            g = a.sum(1) + am
            s["lam"] = 0.25 * float((g.double() ** 2).sum())
            s["l1"] = (occ, a, m, am, g)
            val += self.price * s["lam"]
        if self.noise:
            q = torch.bmm(w, Yg)
            H = 4.0 * (q * q).sum(2).view(-1, 1) * (u * u @ self.k.below.T)
            s["round"] = self.noise * float(price_law(H).sum(dtype=F64))
            s["noise"] = (q, H)
            val += s["round"]
        s["val"] = val
        return s

    def linearize(self, state=None):
        s = self.merit(self.theta, self.w) if state is None else state
        w, u, P, y = self.w, s["u"], s["P"], s["y"]
        self.moving = not bool(self.frozen.all())  # with every angle locked only the weights are solved for
        T = self.k.rows(self.theta)[1].to(F32) if self.moving else None
        z = (2.0 * (y @ s["res"])).view(self.R, self.C, D)
        gw = torch.zeros_like(w)
        gu = torch.zeros_like(u)
        gram = y @ y.T
        grr = torch.stack([gram[r * self.C : (r + 1) * self.C, r * self.C : (r + 1) * self.C] for r in range(self.R)])
        self.pen_u = self.pen_w = self.pen_b = None
        if self.noise:
            q, H = s["noise"]
            f = 4.0 * self.noise * price_slope(H)
            s2 = (q * q).sum(2).view(-1, 1)
            self.pen_u = s2 * (f @ self.k.below)
            self.pen_b = (f * (u * u @ self.k.below.T)).sum(1).view(self.R, self.B, 1)
            gu += self.pen_u * u
            gq = self.pen_b * q
            gw += torch.bmm(gq, s["Yg"].mT)
            z = z + torch.bmm(w.mT, gq)
        if self.price:
            occ, a, m, am, g = s["l1"]
            sm = m / am
            gw += 0.25 * self.price * g.unsqueeze(1) * (w / a + sm.unsqueeze(1) * occ.unsqueeze(2))
            gu -= 0.5 * self.price * torch.einsum("rbc,rc->rb", w, g * sm).reshape(-1, 1) * (u @ self.dens)
            self.pen_w = (0.25 * self.price * g.unsqueeze(1) / a, 0.25 * self.price * g / am, occ)
        gw += torch.bmm(P, z.mT)
        self.u, self.T, self.P, self.y, self.gram, self.grr, self.gw = u, T, P, y, gram, grr, gw
        if self.moving:
            gu += self.k.pull(u, torch.bmm(w, z).view(-1, D))
            self.gt = torch.bmm(T, gu.unsqueeze(2)).squeeze(2)
            # Exact diagonal of the two-body curvature in the angles.
            q = torch.bmm(w, s["Yg"]).view(-1, D)
            self.s2 = (q * q).sum(1)
            self.a2 = (T * T).sum(2)
            cross = torch.bmm(T, 0.5 * self.k.pull(u, q).unsqueeze(2)).squeeze(2)
            self.diag = 4.0 * self.a2 * self.s2.unsqueeze(1) + 8.0 * cross * cross
        else:
            self.gt = self.a2 = self.diag = torch.zeros(self.n, E, device=self.dev, dtype=F32)
        self.val, self.e2, self.parts = s["val"], s["e2"], {k: s[k] for k in ("lam", "round") if k in s}
        # Kronecker model of the weight curvature, group by group (double precision on the CPU).
        ur = u.view(self.R, self.B, N)
        e1, v1 = torch.linalg.eigh((ur @ ur.mT).square().double().cpu())
        e2, v2 = torch.linalg.eigh(grr.double().cpu())
        mean = 4.0 * float((e1.mean(1) * e2.mean(1)).mean())
        self.wmean = mean
        self.kron = (e1.clamp(min=0), v1.to(self.dev, F32), e2.clamp(min=0), v2.to(self.dev, F32))

    def curvature(self, xt, xw):
        R, B, C = self.R, self.B, self.C
        dy = torch.bmm(xw.mT, self.P)
        if self.moving:
            du = torch.bmm(xt.unsqueeze(1), self.T).squeeze(1)
            dy = torch.baddbmm(dy, self.w.mT, self.k.dproject(self.u, du).view(R, B, D))
        dy = dy.view(self.K, D)
        z = torch.addmm(self.gram @ dy, self.y @ dy.T, self.y)
        z = (2.0 * z).view(R, C, D)
        gw = torch.bmm(self.P, z.mT)
        if self.pen_u is not None:
            gw = gw + self.pen_b * torch.bmm(xw, self.grr)
        if self.pen_w is not None:
            diag, col, occ = self.pen_w
            o = occ.unsqueeze(2)
            gw = gw + diag * xw + o * (col.unsqueeze(1) * (xw * o).sum(1, keepdim=True))
        if not self.moving:
            return torch.zeros_like(xt), gw
        gu = self.k.pull(self.u, torch.bmm(self.w, z).view(-1, D))
        if self.pen_u is not None:
            gu = gu + self.pen_u * du
        return torch.bmm(self.T, gu.unsqueeze(2)).squeeze(2), gw

    # ---- one step

    def solve(self, mu_t, mu_w, itmax, tol):
        free = ~self.frozen
        dt = torch.where(free, 1.0 / (self.diag + mu_t + self.a2 * self.pen_scale()), torch.zeros_like(self.diag))
        e1, v1, e2, v2 = self.kron
        lift = 0.0 if self.pen_b is None else 0.25 * float(self.pen_b.mean())
        extra = mu_w + (0.0 if self.pen_w is None else float(self.pen_w[0].mean()))
        inv = (1.0 / (4.0 * (e1 + lift).unsqueeze(2) * e2.unsqueeze(1) + extra)).to(self.dev, F32)

        def prec(rt, rw):
            return rt * dt, v1 @ ((v1.mT @ rw @ v2) * inv) @ v2.mT

        rt, rw = torch.where(free, -self.gt, torch.zeros_like(self.gt)), -self.gw
        xt, xw = torch.zeros_like(rt), torch.zeros_like(rw)
        zt, zw = prec(rt, rw)
        pt, pw = zt.clone(), zw.clone()
        dot = lambda a, b, c, d: (a * b).sum() + (c * d).sum()  # noqa: E731
        rz = dot(rt, zt, rw, zw)
        stop = float(rz) * tol**2
        for it in range(1, itmax + 1):
            at, aw = self.curvature(pt, pw)
            at = torch.where(free, at + mu_t * pt, torch.zeros_like(at))
            aw = aw + mu_w * pw
            alpha = rz / dot(pt, at, pw, aw)
            xt += alpha * pt
            xw += alpha * pw
            rt -= alpha * at
            rw -= alpha * aw
            zt, zw = prec(rt, rw)
            new = dot(rt, zt, rw, zw)
            if it % 8 == 0 and float(new) <= stop:
                break
            beta = new / rz
            pt = zt + beta * pt
            pw = zw + beta * pw
            rz = new
        self.cg += it
        return xt, xw

    def pen_scale(self):
        return 0.0 if self.pen_u is None else self.pen_u.mean(1, keepdim=True)

    def retract(self, xt):
        """Move rows along their tangents, renormalize, re-encode; locked angles keep their values."""
        u, T = self.k.rows(self.theta)
        v = u + torch.bmm(xt.double().unsqueeze(1), T).squeeze(1)
        th = self.k.angles(v / v.norm(dim=1, keepdim=True))
        return torch.where(self.frozen, self.theta, th)

    def step(self, itmax=60, tol=0.03, tries=6):
        """One damped Gauss-Newton step. The damping is constant in angle space: a travel limit."""
        for _ in range(tries):
            mu_t = self.damp + 1e-6 * self.diag
            mu_w = self.wmean * (1e-7 + self.damp)
            xt, xw = self.solve(mu_t, mu_w, itmax, tol)
            at, aw = self.curvature(xt, xw)
            model = -2.0 * float((self.gt * xt).sum(dtype=F64) + (self.gw * xw).sum(dtype=F64))
            model -= float((at * xt).sum(dtype=F64) + (aw * xw).sum(dtype=F64))
            th = self.retract(xt) if self.moving else self.theta
            w = self.w + xw
            s = self.merit(th, w)
            gain = (self.val - s["val"]) / max(model, 1e-30)
            if math.isfinite(gain) and gain > 0:
                self.theta, self.w = th, w
                self.linearize(s)
                self.damp *= 0.4 if gain > 0.8 else 1.0 if gain > 0.4 else 2.5
                self.damp = min(max(self.damp, 1e-9), self.damp_max)
                return True
            self.damp = min(self.damp * 8.0, self.damp_max)
        return False

    def relax(self, steps, itmax, stop, budget=1e9):
        """Repeat steps until the relative gain of a step falls below stop."""
        t0 = time.time()
        for k in range(1, steps + 1):
            before = self.val
            if not self.step(itmax) or before - self.val < stop * before or time.time() - t0 > budget:
                break
        return k

    # ---- grid

    def snap(self, th):
        return torch.round(th / self.grid) * self.grid

    def lock(self, count):
        """Round the count stiffest free angles to the grid and take them out of the solve."""
        th = torch.where(self.frozen, self.theta, self.k.angles(self.k.rows(self.theta, False)[0]))
        H = torch.where(self.frozen, -torch.ones_like(self.diag), self.diag).ravel()
        self.frozen.view(-1)[torch.argsort(H, descending=True, stable=True)[:count]] = True
        self.theta = torch.where(self.frozen, self.snap(th), th)
        self.linearize()

    def free_soft(self, keep):
        """Release every angle except the keep stiffest ones."""
        self.frozen.fill_(False)
        self.linearize()
        self.frozen.view(-1)[torch.argsort(self.diag.ravel(), descending=True, stable=True)[:keep]] = True

    def words(self):
        return torch.round(self.theta / self.grid).long().cpu().numpy() % (1 << self.brot)

    def e2_mha(self):
        return 1e3 * math.sqrt(self.e2)


# --------------------------------------------------------------------------- Givens-tree search


def tree_nodes(edges):
    """Ordered edges -> full binary splitting tree. Leaves 0..75 are orbitals, 76..150 are rotations."""
    cur, kid, nxt = {v: v for v in range(N)}, {}, N
    for p, c in np.asarray(edges)[::-1]:
        kid[nxt] = [cur[int(p)], cur.pop(int(c))]
        cur[int(p)] = nxt
        nxt += 1
    return kid, cur[0]


def tree_edges(kid, root):
    """Inverse of tree_nodes: parent before child, rooted at orbital 0."""
    rep = {}

    def fill(x):
        if x in kid:
            a, b = fill(kid[x][0]), fill(kid[x][1])
            rep[x] = 0 if 0 in (a, b) else a
        else:
            rep[x] = x
        return rep[x]

    fill(root)
    out, queue = [], [root]
    while queue:
        x = queue.pop(0)
        if x in kid:
            a, b = kid[x]
            if rep[b] == rep[x]:
                a, b = b, a
            out.append((rep[a], rep[b]))
            queue += [a, b]
    return np.array(out, np.int64)


def tree_search(leaf, edges, phi=price_law, kicks=0, seed=0, moves=400):
    """Prune-and-regraft descent on sum_(b, k) phi(H_bk), H_bk = sum of leaf[b, v] below split k.

    leaf[b, v] = 4 s_b^2 u_bv^2. Every (subtree, target) pair is priced exactly at each step.
    Returns (edges, cost).
    """
    dev, nn, rng = leaf.device, 2 * N - 1, np.random.default_rng(seed)
    inner = torch.arange(nn, device=dev) >= N

    def setup(kid, root):
        m = torch.zeros(nn, leaf.shape[0], device=dev, dtype=F32)
        m[:N] = leaf.T
        par, anc, order, todo = np.full(nn, -1), np.zeros((nn, nn), np.float32), [], [root]
        while todo:
            x = todo.pop()
            order.append(x)
            for c in kid.get(x, ()):
                par[c] = x
                anc[c] = anc[x]
                anc[c, x] = 1.0
                todo.append(c)
        for x in reversed(order):
            if x in kid:
                m[x] = m[kid[x][0]] + m[kid[x][1]]
        return m, par, anc

    def best_move(kid, root):
        m, par, anc = setup(kid, root)
        cost = phi(m).sum(1) * inner
        A = torch.as_tensor(anc, device=dev)
        best = (-1e-5 * float(cost.sum()), None, None)
        xs = [x for x in range(nn) if x != root]
        for part in range(0, len(xs), 25):
            x = torch.as_tensor(xs[part : part + 25], device=dev)
            p = torch.as_tensor(par[xs[part : part + 25]], device=dev)
            left = (m[None] - A[x].unsqueeze(2) * m[x].unsqueeze(1)).clamp(min=0)
            c0 = phi(left).sum(2)
            c1 = phi(left + m[x].unsqueeze(1)).sum(2)
            g = (c1 - c0) * inner
            row = torch.arange(len(x), device=dev)
            g[row, p] = 0.0
            base = -cost[p] + ((c0 - cost) * A[p]).sum(1)
            delta = base[:, None] + g @ A.T + c1
            bad = A.T[x] > 0  # targets inside the pruned subtree
            bad[row, x] = bad[row, p] = True
            delta = delta.masked_fill(bad, math.inf)
            v, y = delta.min(1)
            i = int(v.argmin())
            if float(v[i]) < best[0]:
                best = (float(v[i]), int(x[i]), int(y[i]))
        return best, par, float(cost.sum())

    def regraft(kid, root, par, x, y):
        kid = {k: list(v) for k, v in kid.items()}
        p = int(par[x])
        sib = kid[p][1] if kid[p][0] == x else kid[p][0]
        g = int(par[p])
        if g >= 0:
            kid[g][kid[g].index(p)] = sib
        else:
            root = sib
        up = next((k for k, v in kid.items() if k != p and y in v), None)
        kid[p] = [y, x]
        if up is None:
            root = p
        else:
            kid[up][kid[up].index(y)] = p
        return kid, root

    def descend(kid, root):
        for _ in range(moves):
            (gain, x, y), par, total = best_move(kid, root)
            if x is None:
                break
            kid, root = regraft(kid, root, par, x, y)
        return kid, root, total

    kid, root, total = descend(*tree_nodes(edges))
    for _ in range(kicks):
        k2, r2 = kid, root
        for _ in range(4):
            _, par, anc = setup(k2, r2)
            x, y = (int(v) for v in rng.integers(nn, size=2))
            if x != r2 and y not in (x, int(par[x])) and not anc[y, x] and par[x] >= 0:
                k2, r2 = regraft(k2, r2, par, x, y)
        k2, r2, t2 = descend(k2, r2)
        if t2 < total:
            kid, root, total = k2, r2, t2
    return tree_edges(kid, root), total


# --------------------------------------------------------------------------- one-body rows


class OneBody:
    """76 grid rows for h = h1': minimize || sum_j e_j r_j r_j' - h ||_F by the same locking rule.

    5,700 angles against 2,926 equations: small enough for exact damped Gauss-Newton steps.
    """

    def __init__(self, h, edges, brot):
        self.k = Kernel(torch.device("cpu"), edges)
        self.k.fac = torch.as_tensor(FAC)  # double precision here
        self.k.scale = torch.as_tensor(np.where(np.eye(N) > 0, 1.0, math.sqrt(0.5)).ravel())
        ev, vec = np.linalg.eigh(h)
        self.ev, self.h = torch.as_tensor(ev), torch.as_tensor(pack(h))
        self.grid, self.brot = 2.0 * math.pi / 2**brot, brot
        self.theta = self.k.angles(torch.as_tensor(vec.T.copy()))
        self.frozen = torch.zeros(N, E, dtype=torch.bool)

    def value(self, th):
        r = self.ev @ self.k.project(self.k.rows(th, False)[0]) - self.h
        return float(r @ r), r

    def step(self):
        val, r = self.value(self.theta)
        u, T = self.k.rows(self.theta)
        free = ~self.frozen
        A = torch.cat([self.ev[j] * self.k.dproject(u[j : j + 1], T[j][free[j]]) for j in range(N)])  # (free, D)
        wide = len(A) > D
        G, b = (A.T @ A, r) if wide else (A @ A.T, A @ r)
        diag = G.diagonal().clone()
        for _ in range(10):
            G.diagonal().copy_(diag + self.damp)
            L, bad = torch.linalg.cholesky_ex(G)
            if int(bad) == 0:
                x = torch.cholesky_solve(b[:, None], L)[:, 0]
                x = torch.zeros(N, E, dtype=F64).masked_scatter_(free, -(A @ x) if wide else -x)
                v = u + torch.bmm(x.unsqueeze(1), T).squeeze(1)
                th = torch.where(self.frozen, self.theta, self.k.angles(v / v.norm(dim=1, keepdim=True)))
                got = self.value(th)[0]
                if got < val:
                    self.theta, self.damp = th, max(self.damp * 0.2, 1e-10)
                    return val - got > 1e-3 * val
            self.damp = min(self.damp * 10.0, 10.0)
        return False

    def run(self, share=0.1, steps=12, order=1.0):
        """Lock a fixed share of the free angles at a time and re-converge.

        Angles are locked by decreasing |e_j|^order a_jk. order = 1 is stiffest first.
        """
        self.damp = 1e-6
        while not bool(self.frozen.all()):
            count = max(8, int(share * int((~self.frozen).sum())))
            u, T = self.k.rows(self.theta)
            th = torch.where(self.frozen, self.theta, self.k.angles(u))
            H = torch.where(self.frozen, -1.0, self.ev[:, None].abs() ** (2 * order) * (T * T).sum(2)).ravel()
            pick = torch.argsort(H, descending=True, stable=True)[:count]
            self.frozen.view(-1)[pick] = True
            self.theta = torch.where(self.frozen, torch.round(th / self.grid) * self.grid, th)
            for _ in range(steps):
                if bool(self.frozen.all()) or self.value(self.theta)[0] < 1e-12 or not self.step():
                    break
        self.words = torch.round(self.theta / self.grid).long().numpy() % (1 << self.brot)
        return math.sqrt(self.value(self.theta)[0])

    def rows(self):
        return self.k.rows(torch.as_tensor(self.words * self.grid), False)[0].numpy()

    def row(self, q):
        """One grid row and its tangents, in NumPy."""
        c, s = np.cos(q * self.grid), np.sin(q * self.grid)
        u, T = np.zeros(N), np.zeros((E, N))
        u[0] = 1.0
        for k, (p, ch) in enumerate(self.k.edges):
            v, g = u[p], T[:k, p].copy()
            u[p], u[ch] = c[k] * v, s[k] * v
            T[:k, p], T[:k, ch] = c[k] * g, s[k] * g
            T[k, p], T[k, ch] = -s[k] * v, c[k] * v
        return u, T

    def polish(self, sweeps=30, seed=0):
        """Descent over single and paired word changes (+-1, +-2) within a row, row after row.

        With the other rows fixed the squared error of row j is 2 r' Q r + const, so all pairs of
        changes are ranked with one matrix product and the best is confirmed by decoding.
        """
        rng, ev = np.random.default_rng(seed), self.ev.numpy()
        below = self.k.below.numpy().astype(float)
        state = [self.row(q) for q in self.words]
        err = sum(e * np.outer(r, r) for e, (r, _) in zip(ev, state)) - unpack(self.h.numpy())
        turn = np.array([1, -1, 2, -2])
        angle = np.tile(np.arange(E), 4)
        clash = angle[:, None] == angle[None]
        for _ in range(sweeps):
            moved = False
            for j in rng.permutation(N):
                while True:
                    r, T = state[j]
                    Q = ev[j] * err - ev[j] ** 2 * np.outer(r, r)
                    d = np.concatenate([(math.cos(x * self.grid) - 1.0) * (below * r) + math.sin(x * self.grid) * T for x in turn])
                    dq = d @ Q
                    one = 2.0 * (2.0 * dq @ r + np.einsum("ai,ai->a", dq, d))
                    two = one[:, None] + one[None] + 4.0 * dq @ d.T
                    two[clash] = np.inf
                    a, c = np.unravel_index(int(two.argmin()), two.shape)
                    picks = [(a, c)] if two[a, c] < one.min() else []
                    best = None
                    for pick in picks + [(int(one.argmin()),)]:
                        q = self.words[j].copy()
                        for m in pick:
                            q[m % E] = (q[m % E] + turn[m // E]) % (1 << self.brot)
                        new = self.row(q)
                        gain = 2.0 * (new[0] @ Q @ new[0] - r @ Q @ r)
                        if best is None or gain < best[0]:
                            best = (gain, q, new)
                    if best[0] > -1e-9:
                        break
                    err += ev[j] * (np.outer(best[2][0], best[2][0]) - np.outer(r, r))
                    self.words[j], state[j] = best[1], best[2]
                    moved = True
            if not moved:
                break
        return float(np.linalg.norm(err))


# --------------------------------------------------------------------------- stages


def save(path, fit, stage, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, stage=stage, theta=fit.theta.cpu().numpy(), w=fit.w.cpu().numpy(), frozen=fit.frozen.cpu().numpy(),
             edges=fit.k.tree, damp=fit.damp, brot=fit.brot, e2=math.sqrt(fit.e2), **extra)
    os.replace(tmp, path)


def load(path, fit, regrid=False):
    z = np.load(path)
    w = np.asarray(z["w"] if "w" in z.files else z["W"])
    if w.shape != (fit.R, fit.B, fit.C):
        raise SystemExit(f"{path} has shape {w.shape}, not {(fit.R, fit.B, fit.C)}")
    fit.w = torch.as_tensor(w.astype(np.float32), device=fit.dev)
    if "theta" in z.files:
        fit.k.set_tree(z["edges"])
        fit.theta = torch.as_tensor(np.asarray(z["theta"], np.float64), device=fit.dev)
    else:
        u = torch.as_tensor(np.asarray(z["V"], np.float64).reshape(-1, N), device=fit.dev)
        fit.theta = fit.k.angles(u / u.norm(dim=1, keepdim=True))
    if "frozen" in z.files and not regrid:
        fit.frozen = torch.as_tensor(z["frozen"], device=fit.dev)
        fit.damp = float(z["damp"])
    return str(z["stage"]) if "stage" in z.files else "fit"


def cold_start(ham, fit, seed):
    """Random unit rows; weights by least squares against a random rotation of the leading factors."""
    d, v = np.linalg.eigh(ham["M"])
    top = np.argsort(-d)[: fit.K]
    q = np.linalg.qr(np.random.default_rng(seed).standard_normal((fit.K, fit.K)))[0]
    y = torch.as_tensor((q * np.sqrt(d[top].clip(0))) @ v[:, top].T, device=fit.dev, dtype=F32)
    u = fit.k.rows(fit.theta, False)[0].to(F32)
    P = fit.k.project(u).view(fit.R, fit.B, D)
    G = torch.bmm(P, P.mT) + 1e-3 * torch.eye(fit.B, device=fit.dev)
    fit.w = torch.linalg.solve(G, torch.bmm(P, y.view(fit.R, fit.C, D).mT))
    fit.damp = 1e-1


def retree(fit, edges):
    """Re-encode the current rows on another tree."""
    u = fit.k.rows(fit.theta, False)[0]
    fit.k.set_tree(edges)
    fit.theta = fit.k.angles(u)
    fit.linearize()


def leaf_curvature(fit):
    u = fit.k.rows(fit.theta, False)[0].to(F32)
    return 4.0 * fit.s2.unsqueeze(1) * u * u


def rounding_forecast(fit, edges=None):
    """Quantization part of the error (mHa) predicted by step^2 / 12 * sum phi(H) on a tree."""
    k = fit.k if edges is None else Kernel(fit.dev, edges)
    H = leaf_curvature(fit) @ k.below.T
    return 1e3 * math.sqrt(fit.grid**2 / 12 * float(price_law(H).sum(dtype=F64)))


def lock_all(fit, a, log, ckpt, turn):
    """Lock chunk after chunk until every angle is an integer multiple of the grid."""
    c, t0 = float(a.first), time.time()
    done = int(fit.frozen.sum())
    while c < done * (a.growth - 1.0):  # resume at the right chunk size
        c *= a.growth
    while not bool(fit.frozen.all()):
        fit.lock(min(int(c), int((~fit.frozen).sum())))
        c *= a.growth
        raw = fit.e2_mha()
        k = fit.relax(a.steps, a.cg, a.stop)
        log(f"locked {int(fit.frozen.sum()):6d}/{fit.n * E}  e2 {raw:8.2f} -> {fit.e2_mha():7.3f} mHa"
            f"  {k} steps  damp {fit.damp:.0e}  cg {fit.cg}  {time.time() - t0:.0f}s")
        save(ckpt, fit, "lock", turn=turn)
    fit.relax(a.steps, a.cg, 1e-5)


def lock_passes(fit, a, log, out, turn):
    """Stage 4: one full locking run, then passes that free all but the stiffest angles and lock them again."""
    ckpt, best = out / "state.npz", out / "locked.npz"
    while True:
        lock_all(fit, a, log, ckpt, turn)
        log(f"pass {turn}: all angles on the grid, e2 {fit.e2_mha():.4f} mHa, merit {fit.val:.6e}")
        if not best.exists() or fit.val < float(np.load(best)["val"]):
            save(best, fit, "words", val=fit.val, turn=turn)
        turn += 1
        if turn >= a.passes:
            break
        fit.free_soft(a.keep)
        fit.damp = 1e-7
        k = fit.relax(2 * a.steps, a.cg, a.stop)
        log(f"pass {turn}: kept the {a.keep} stiffest angles, e2 {fit.e2_mha():.4f} mHa after {k} steps, cg {fit.cg}")
        save(ckpt, fit, "lock", turn=turn)
    load(best, fit)
    fit.linearize()


def offsets(ham, y, shape, x0=None):
    """SOS-optimal identity offsets W = -Y x for the actual factor y (K, D)."""
    x = sos_density(lambda v: (y @ v) @ y, ham["base"], x=x0)
    return -(y @ x).reshape(shape[0], shape[2]), x


def soften(ham, y, W, kappa):
    """Offsets minimizing sum |e| - sum e + sum W^2 / 2 + kappa |h1'|_F^2, e = eigenvalues of h1' = base - sum W X.

    kappa = 0 is the SOS optimum. kappa = 0.03 costs 0.04% of lambda_eff and gives a one-body matrix that
    survives the grid much better (22.0 -> 17.0 mHa in the test case, 15.7 mHa at kappa = 0.1).
    """
    X, eps = unpack(y), 1e-4

    def merit(v):
        ev, q = np.linalg.eigh(ham["base"] - np.tensordot(v, X, 1))
        s = np.sqrt(ev**2 + eps**2)
        slope = (q * (ev / s - 1.0 + 2.0 * kappa * ev)) @ q.T
        return s.sum() - ev.sum() + 0.5 * v @ v + kappa * (ev @ ev), v - np.einsum("kij,ij->k", X, slope)

    r = minimize(merit, W.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=4000, maxfun=6000, ftol=1e-15, gtol=1e-7, maxcor=40))
    return r.x.reshape(W.shape)


def fix_gap(ham, h, w, W, aim=GAP_AIM):
    """Put E_gap on its floor by scaling, per group, the weight direction parallel to W.

    W X, hence h1' and error_1, do not change.
    """
    ev = np.linalg.eigvalsh(h)
    rest = float(ham["g0"]) + abs(ev).sum() - ev.sum()
    if aim <= rest:
        return w, W, False
    r = math.sqrt(0.5 * np.sum(W**2) / (aim - rest))
    e = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-300)
    return w + (r - 1.0) * np.einsum("rbc,rc,rd->rbd", w, e, e), W / r, True


def factors(u, w):
    p = u[..., I] * u[..., J] * FAC
    return np.concatenate([w[r].T @ p[r] for r in range(len(w))])


def table_metrics(ham, u, w, W, rows=None):
    """Float64 metrics from the packed form; checked against dfthc_math at the end."""
    y = factors(u, w)
    h = ham["base"] - unpack(W.ravel() @ y)
    ev, vec = np.linalg.eigh(h)
    l1 = float(abs(ev).sum())
    gap = float(ham["g0"]) + l1 - float(ev.sum()) + 0.5 * float(np.sum(W**2))
    lam = l1 + dm.lambda_h2(w, W)
    res = y.T @ y
    res -= ham["M"]
    m = dict(error_2=float(np.linalg.norm(res)), Lambda=lam, lambda_h1=l1, E_gap=gap,
             lambda_eff=float(np.sqrt(max(gap * (2 * lam - gap), 0.0))))
    if rows is not None:
        i, j = linear_sum_assignment(-abs(rows @ vec))
        val = np.empty(N)
        val[i] = ev[j]
        m["error_1"] = float(np.linalg.norm(rows.T @ (rows * val[:, None]) - h))
    return m, y, h


def one_body_error(ham, y, W, rows):
    """error_1 of fixed rows for the offsets W, with the residual and the matched eigenvalues."""
    h = ham["base"] - unpack(W.ravel() @ y)
    ev, vec = np.linalg.eigh(h)
    i, j = linear_sum_assignment(-abs(rows @ vec))
    val = np.empty(N)
    val[i] = ev[j]
    r = val @ (rows[:, I] * rows[:, J] * FAC) - pack(h)
    return float(np.linalg.norm(r)), r, val, h


def absorb(ham, y, W, rows):
    """Offset change that removes part of the one-body residual (rows fixed).

    To first order the residual moves by A' x with A = y - (y p') p. The change of h1' itself is
    kept small with a penalty mu |y' x|^2; the best mu is chosen on the true error.
    """
    old, r, _, _ = one_body_error(ham, y, W, rows)
    p = rows[:, I] * rows[:, J] * FAC
    A = y - (y @ p.T) @ p
    G, L, b = A @ A.T, y @ y.T, A @ r
    best = (old, W)
    for mu in (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003):
        new = W - np.linalg.solve(G + mu * L + 1e-6 * np.eye(len(y)), b).reshape(W.shape)
        err = one_body_error(ham, y, new, rows)[0]
        if err < best[0]:
            best = (err, new)
    return best


def finish(ham, fit, a, log):
    """Stage 5 at fixed two-body angles. Returns a table dict."""
    fit.noise = 0.0
    u = fit.k.rows(torch.as_tensor(fit.words() * fit.grid, device=fit.dev), False)[0].cpu().numpy().reshape(fit.R, fit.B, N)
    best, x = None, ham["dens"]
    prices = list(a.price_ladder)
    while prices:
        fit.price = price = prices.pop(0)
        fit.linearize()
        fit.relax(a.weight_steps, a.cg, 1e-5)
        w = fit.w.double().cpu().numpy()
        W, x = offsets(ham, factors(u, w), w.shape, x)
        h = ham["base"] - unpack(W.ravel() @ factors(u, w))
        w2, W2, ok = fix_gap(ham, h, w, W)
        m, _, _ = table_metrics(ham, u, w2, W2)
        log(f"price {price:.2e}  e2 {1e3 * m['error_2']:.4f} mHa  Lambda {m['Lambda']:.3f}  gap {m['E_gap']:.6f}  lambda_eff {m['lambda_eff']:.4f}  gap fixed {ok}")
        good = ok and m["error_2"] <= a.e2_cap
        if best is None and not good and price > 0 and not a.dry_run:  # no room even at the first price: go down
            prices = [price / 4 if price > 1e-7 else 0.0]
            continue
        if best is None or good:
            best = (w2, W2)
        if not good or price < a.price_ladder[0]:
            break
    top = None
    for kappa, share in ((0.03, 0.1), (0.1, 0.1), (0.1, 0.06), (0.2, 0.1)):  # draw again while e1 is too large
        w, W = best
        y = factors(u, w)
        W = soften(ham, y, W, kappa)
        w, W, ok = fix_gap(ham, ham["base"] - unpack(W.ravel() @ y), w, W)
        m, y, h = table_metrics(ham, u, w, W)
        one = OneBody(h, fit.k.tree, fit.brot)
        one.run(share, a.one_steps)
        one.e1 = one.polish()
        log(f"one-body rows, kappa {kappa}, share {share}: e1 {1e3 * one.e1:.3f} mHa  e2 {1e3 * m['error_2']:.4f} mHa  lambda_eff {m['lambda_eff']:.4f}  gap {m['E_gap']:.6f}")
        rank = (m["error_2"] > 0.01999, one.e1)  # softer offsets also raise e2 a little
        if top is None or rank < top[0]:
            top = (rank, one, w, W, y)
        if rank <= (False, a.e1_cap) or a.dry_run:
            break
    _, one, w, W, y = top
    for k in range(a.one_rounds):
        if one.e1 <= a.e1_cap:
            break
        rows = one.rows()
        moved, W = absorb(ham, y, W, rows)
        _, _, val, h = one_body_error(ham, y, W, rows)
        one.ev, one.h = torch.as_tensor(val), torch.as_tensor(pack(h))
        one.e1 = one.polish(seed=k)
        log(f"one-body round {k}: e1 {1e3 * moved:.3f} mHa after the offsets, {1e3 * one.e1:.3f} mHa after the words")
    h = ham["base"] - unpack(W.ravel() @ y)
    w, W, _ = fix_gap(ham, h, w, W)
    words = np.concatenate([one.words, fit.words()]).astype("<i8")
    return dict(words=words, w=w, W=W, u=u, edges=fit.k.tree, brot=fit.brot,
                one=one.rows())


def canonical_signs(words, edges, brot):
    """The same rows, up to one sign each, with cos(theta) >= 0 in every rotation.

    Each sine takes the sign of u_child * u_parent. Bits brot-1 and brot-2 of every word are then
    equal: one bit per angle carries no information. The errors do not depend on the row signs.
    """
    n, q = 1 << brot, 1 << (brot - 2)
    x = words % n
    u, T = Kernel(torch.device("cpu"), edges).rows(torch.as_tensor(x * 2.0 * math.pi / n))
    u, a = u.numpy(), T.norm(dim=2).numpy()
    acute = np.minimum(x % (n // 2), n // 2 - x % (n // 2))
    acute[a < 1e-9] = 0  # a rotation of a zero amplitude does nothing
    s, zero = np.where(u < -1e-12, -1, 1), abs(u) < 1e-12
    for i in range(E - 1, -1, -1):
        p, c = edges[i]
        right = (acute[:, i] == q) & zero[:, p]  # the parent vanishes, so its sign is free
        s[right, p] = -s[right, c]
    return np.stack([(s[:, p] * s[:, c] * acute[:, i]) % n for i, (p, c) in enumerate(edges)], 1)


def write_table(path, t):
    """The official submission.npz layout (little-endian floats and int64 trees)."""
    fixed = official_ref.load_fixed_shifts()
    words = canonical_signs(t["words"], t["edges"], t["brot"]).astype("<i8")
    np.savez(path, tree_edges=t["edges"].astype("<i8"), angle_words=words, U=t["u"].astype("<f8"), W=t["w"].astype("<f8"),
             H2_I=(t["W"] + t["w"].sum(1)).astype("<f8"), H1_I=np.asarray(fixed["H1_I"], "<f4"), Hsym_lower=np.asarray(fixed["Hsym_lower"], "<f4"))


OFFICIAL_CHECK = """
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
z, fixed = np.load(sys.argv[2]), ref.load_fixed_shifts()
S = np.asarray(dm.symmetric_from_lower(z["Hsym_lower"], 76), np.float64)
beta = float(z["H1_I"]) - 0.5 * float(np.trace(S))
w = np.asarray(z["W"], np.float64)
W = np.asarray(z["H2_I"], np.float64) - w.sum(1)
m = dm.evaluate_dfthc_angle_words(z["angle_words"], w, W, S, beta, ref.load_reference(ref.check_fcidump()), brot=int(sys.argv[3]),
                                  tree_edges=z["tree_edges"], energy_upper=ref.UPPER_ENERGY)
print(json.dumps({k: float(v) for k, v in m.items()}))
"""


def official_metrics(path, brot):
    """Unmodified dfthc_math on the saved file, in a separate process without torch."""
    r = subprocess.run([sys.executable, "-B", "-c", OFFICIAL_CHECK, str(OFFICIAL.parent), str(path), str(brot)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def cost_line(shape, brot, lam, J=5):
    """Qubits and Toffolis outside the angle loaders, from the official cost class."""
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

    R, B, C = shape
    c = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    o, i = c.outer_state_prep_qubit_cost(), c.inner_state_prep_qubit_cost()
    sel = math.ceil(math.log2(N + R * B))
    Q = int(o["persistent"]) + int(i["persistent"]) + J * brot + max(int(o["temporary"]), int(i["temporary"]), 128 - sel - J * brot)
    T = int(c.outer_state_prep()) + int(c.inner_state_prep()) + int(c.givens_rotations())
    return dict(J=J, qubits=Q, toffoli_without_loaders=T,
                loader_ccx_per_pass_for=dict((f"{g}M", round((g * 1e6 / (lam * Q) - T) / 2)) for g in (200, 220, 240)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="9,127,45", help="R,B,C")
    p.add_argument("--brot", type=int, default=7)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "r9")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", type=Path, help="cold continuous fit to start from: npz with theta, w, edges or with V, W")
    p.add_argument("--tree", type=Path, help="npy with 75 ordered edges to use instead of DEFAULT_TREE")
    p.add_argument("--cg", type=int, default=80, help="CG iterations per step")
    p.add_argument("--fit-steps", type=int, default=600)
    p.add_argument("--shape-steps", type=int, default=120)
    p.add_argument("--shape-rounds", type=int, default=1, help="shaping rounds (each after a tree search with --search-tree)")
    p.add_argument("--search-tree", action="store_true", help="refine the tree for this fit; it gains about 0.1%% and its one-body error is untested")
    p.add_argument("--price", type=float, default=1.2e-6, help="weight of lambda_h2 (Ha) in the squared error (Ha^2)")
    p.add_argument("--noise", type=float, default=1.0, help="shaping strength in units of step^2 / 12")
    p.add_argument("--first", type=int, default=256)
    p.add_argument("--growth", type=float, default=1.25)
    p.add_argument("--steps", type=int, default=40, help="most Gauss-Newton steps per locked chunk")
    p.add_argument("--stop", type=float, default=1e-3, help="relative gain that ends a relaxation")
    p.add_argument("--passes", type=int, default=2, help="locking passes; the best table is kept")
    p.add_argument("--keep", type=int, default=2000, help="stiffest angles that stay locked between passes")
    p.add_argument("--stop-after", choices=("fit", "shape", "lock"), help="end after this stage (the checkpoint resumes the rest)")
    p.add_argument("--weight-steps", type=int, default=40)
    p.add_argument("--prices", type=int, default=14, help="lambda_h2 prices tried in the finish, 1.2e-6 to 6e-5, until e2 reaches its cap")
    p.add_argument("--e2-cap", type=float, default=0.01995)
    p.add_argument("--e1-cap", type=float, default=0.0199)
    p.add_argument("--one-rounds", type=int, default=12)
    p.add_argument("--one-steps", type=int, default=12)
    p.add_argument("--kicks", type=int, default=12)
    p.add_argument("--dry-run", action="store_true", help="5 steps of every stage, then the official metric check")
    a = p.parse_args()
    a.price_ladder = list(np.geomspace(1.2e-6, 6e-5, a.prices))
    if a.dry_run:
        a.fit_steps, a.shape_steps, a.shape_rounds, a.steps, a.cg, a.first, a.growth = 5, 5, 1, 5, 12, 20000, 1.5
        a.weight_steps, a.one_rounds, a.one_steps, a.kicks, a.price_ladder = 5, 1, 3, 0, [1.2e-6]
        a.search_tree, a.passes, a.keep = True, 2, 60000
    a.out.mkdir(parents=True, exist_ok=True)
    shape = tuple(int(x) for x in a.shape.split(","))
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    log = say
    log("shape", shape, "brot", a.brot, "device", dev, torch.cuda.get_device_name(dev) if dev.type == "cuda" else "", "torch", torch.__version__)
    ham = hamiltonian(a.out / "hamiltonian.npz")
    log(f"target built: |M| {np.linalg.norm(ham['M']):.6f}  gap at the exact tensor {float(ham['gap']):.6f}")
    edges = np.load(a.tree) if a.tree else np.array(DEFAULT_TREE)
    fit = Fit(ham, shape, edges, dev, a.brot, seed=a.seed)
    log(f"density tilt {fit.tilt:.5f} Ha")
    ckpt, stage, turn = a.out / "state.npz", None, 0
    if ckpt.exists() and not a.dry_run:
        stage = load(ckpt, fit)
        turn = int(np.load(ckpt)["turn"]) if stage == "lock" else 0
        log("resumed after stage", stage)
    if stage is None:
        if a.start:
            load(a.start, fit, regrid=True)
            retree(fit, edges)
            fit.damp = 1e-7
        else:
            cold_start(ham, fit, a.seed)
        fit.price = a.price
        fit.linearize()
        log(f"start e2 {fit.e2_mha():.2f} mHa")
        t0 = time.time()
        for part in range(max(1, a.fit_steps // 20)):
            k = fit.relax(min(20, a.fit_steps), a.cg, 2e-5)
            log(f"fit {20 * part + k:4d}  e2 {fit.e2_mha():9.4f} mHa  lambda_h2 {fit.parts.get('lam', 0):.3f}  damp {fit.damp:.0e}  cg {fit.cg}  {time.time() - t0:.0f}s")
            if k < min(20, a.fit_steps):
                break
        stage = "fit"
        save(ckpt, fit, stage)
        np.savez(a.out / "continuous.npz", theta=fit.theta.cpu().numpy(), w=fit.w.cpu().numpy(), edges=fit.k.tree)
    if a.stop_after == "fit":
        return log(f"stopped after the continuous fit: e2 {fit.e2_mha():.4f} mHa, rounding forecast {rounding_forecast(fit):.3f} mHa")
    if stage == "fit":
        fit.price = a.price
        fit.linearize()
        for r in range(a.shape_rounds):
            if a.search_tree:
                old = rounding_forecast(fit)
                new, _ = tree_search(leaf_curvature(fit), fit.k.tree, kicks=a.kicks, seed=a.seed + r, moves=2 if a.dry_run else 400)
                retree(fit, new)
                log(f"tree {r}: rounding forecast {old:.3f} -> {rounding_forecast(fit):.3f} mHa")
            fit.noise = a.noise * fit.grid**2 / 12
            fit.damp = max(fit.damp, 1e-6)
            fit.linearize()
            k = fit.relax(a.shape_steps, a.cg, 1e-4)
            log(f"shaping {r}: {k} steps  e2 {fit.e2_mha():.4f} mHa  rounding forecast {rounding_forecast(fit):.3f} mHa  lambda_h2 {fit.parts.get('lam', 0):.3f}  cg {fit.cg}")
        stage = "shape"
        save(ckpt, fit, stage)
        np.savez(a.out / "shaped.npz", theta=fit.theta.cpu().numpy(), w=fit.w.cpu().numpy(), edges=fit.k.tree)
    if a.stop_after == "shape":
        return log("stopped after shaping")
    fit.noise, fit.price = 0.0, a.price
    fit.linearize()
    if stage in ("shape", "lock"):
        if stage == "shape":
            (a.out / "locked.npz").unlink(missing_ok=True)
        lock_passes(fit, a, log, a.out, turn)
        stage = "words"
        save(ckpt, fit, stage)
    if a.stop_after == "lock":
        return log(f"stopped after locking: e2 {fit.e2_mha():.4f} mHa")
    log(f"all angles are {a.brot}-bit words: e2 {fit.e2_mha():.4f} mHa against the tilted target")
    table = finish(ham, fit, a, log)
    del fit
    gc.collect()
    path = a.out / "submission.npz"
    write_table(path, table)
    mine, _, _ = table_metrics(ham, table["u"], table["w"], table["W"], table["one"])
    theirs = official_metrics(path.resolve(), a.brot)
    diff = {k: abs(mine[k] - float(theirs[k])) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}
    ok = theirs["error_1"] <= 0.02 and theirs["error_2"] <= 0.02 and theirs["Lambda"] > 49.0 and theirs["E_gap"] > GAP_FLOOR
    report = dict(shape=shape, brot=a.brot, seed=a.seed, official=theirs,
                  largest_difference_to_own_metrics=max(diff.values()), difference=diff, passes_chemistry=bool(ok),
                  cost=cost_line(shape, a.brot, float(theirs["lambda_eff"])), dry_run=a.dry_run,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (a.out / "report.json").write_text(json.dumps(report, indent=2))
    log("official:", json.dumps(report["official"]))
    log("largest difference between own and official metrics:", report["largest_difference_to_own_metrics"])
    log("passes the chemistry gates:", report["passes_chemistry"], "| cost:", report["cost"])


if __name__ == "__main__":
    main()
