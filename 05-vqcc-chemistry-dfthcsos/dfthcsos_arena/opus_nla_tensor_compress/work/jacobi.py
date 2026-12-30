# SPDX-License-Identifier: Apache-2.0
"""Exact O(C) Jacobi copy mixing (GPU, round-robin parallel ordering).

For a group with weights w (B,C) and offsets W (C,), any Q in O(C) applied to the copies leaves
sum_c v_c v_c^T, sum_c W_c X_c and sum_c W_c^2 unchanged, so error_2, h1' and E_gap are invariant.
Only Lambda_2 = 1/4 sum_c (|W_c + sum_b w_bc| + sum_b |w_bc|)^2 changes.

For one pair of copies the cost is phi(t) = h(t)^2 + h(t + pi/2)^2 with
h(t) = sum_b |p_b cos t + q_b sin t| (the identity offset is just one more row b).  h is a pure
sinusoid between the B+1 sorted sign-change angles, so phi = a + b cos 2t + d sin 2t on every
interval: the *global* minimiser over t is found exactly from breakpoints + interval stationary points.
"""
from __future__ import annotations

from core import *

HALF_PI = math.pi / 2


def pair_min(p, q):
    """p,q: (..., n) float64.  Returns (theta*, phi(theta*), phi(0)); exact global minimum of phi."""
    n = p.shape[-1]
    # sign-change angles of p cos t + q sin t in [0, pi)
    tb = torch.remainder(torch.atan2(-p, q), math.pi)
    tb, idx = torch.sort(tb, dim=-1)
    ps, qs = torch.gather(p, -1, idx), torch.gather(q, -1, idx)
    # sign just right of t=0: sign(p), except when the crossing angle is (or rounds to) 0, where it is sign(q)
    s0 = torch.where(tb > 0, torch.sign(ps), torch.sign(qs))
    # an angle of exactly 0 has already crossed, so it never flips again
    fl = torch.where(tb > 0, s0, torch.zeros_like(s0))
    P0, S0 = (s0 * ps).sum(-1, keepdim=True), (s0 * qs).sum(-1, keepdim=True)
    Pk = torch.cat([P0, P0 - 2 * torch.cumsum(fl * ps, -1)], -1)      # coefficients after k crossings
    Sk = torch.cat([S0, S0 - 2 * torch.cumsum(fl * qs, -1)], -1)
    z = torch.zeros_like(P0)
    cand = torch.sort(torch.cat([z, torch.remainder(tb, HALF_PI)], -1), dim=-1)[0]   # interval left ends in [0,pi/2)
    right = torch.cat([cand[..., 1:], z + HALF_PI], -1)
    mid = 0.5 * (cand + right)
    k1 = torch.searchsorted(tb, mid.contiguous())
    k2 = torch.searchsorted(tb, (mid + HALF_PI).contiguous())
    P1, S1 = torch.gather(Pk, -1, k1), torch.gather(Sk, -1, k1)
    P2, S2 = torch.gather(Pk, -1, k2), torch.gather(Sk, -1, k2)
    aa, bb = P1 * P1 + S2 * S2, S1 * S1 + P2 * P2
    a, b, d = 0.5 * (aa + bb), 0.5 * (aa - bb), P1 * S1 - P2 * S2
    f_left = a + b * torch.cos(2 * cand) + d * torch.sin(2 * cand)
    ts = torch.remainder(0.5 * torch.atan2(-d, -b), math.pi)
    inside = (ts > cand) & (ts < right)
    f_in = torch.where(inside, a - torch.sqrt(b * b + d * d), torch.full_like(a, math.inf))
    allf = torch.cat([f_left, f_in], -1)
    allt = torch.cat([cand, ts], -1)
    f, i = allf.min(-1)
    phi0 = p.abs().sum(-1) ** 2 + q.abs().sum(-1) ** 2
    return torch.gather(allt, -1, i.unsqueeze(-1)).squeeze(-1), f, phi0


def rounds(C):
    """round-robin tournament: C-1 rounds of C/2 disjoint pairs (C even; odd gets a bye)."""
    n = C + (C % 2)
    a = list(range(n))
    out = []
    for _ in range(n - 1):
        prs = [(a[i], a[n - 1 - i]) for i in range(n // 2)]
        prs = [(min(x, y), max(x, y)) for x, y in prs if max(x, y) < C]
        out.append(prs)
        a = [a[0]] + [a[-1]] + a[1:-1]
    return out


def lam2_of(w, W):
    return 0.25 * float(((w.abs().sum(1) + (W + w.sum(1)).abs()) ** 2).sum())


def jacobi_mix(w, W, sweeps=5, tol=1e-6, verbose=False, tmax=1e9, shuffle=None):
    """w: (R,B,C), W: (R,C).  Returns rotated (w, W) in float64 and Lambda_2 history."""
    dt0 = w.dtype
    w, W = w.double(), W.double()
    R, B, C = w.shape
    F = torch.cat([w, (-(W + w.sum(1))).unsqueeze(1)], 1)          # (R, B+1, C)
    Wc = W.unsqueeze(1).clone()                                     # carried along
    full = torch.cat([F, Wc], 1)                                    # last row = W (not part of the cost)
    hist = [0.25 * float((F.abs().sum(1) ** 2).sum())]
    rr = [torch.tensor(p, device=w.device).T for p in rounds(C)]
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(shuffle) if shuffle is not None else None
    for s in range(sweeps):
        perm = torch.randperm(C, generator=g).to(w.device) if g is not None else None
        for ij in rr:
            i, j = (ij[0], ij[1]) if perm is None else (perm[ij[0]], perm[ij[1]])
            p, q = full[:, :, i], full[:, :, j]
            th, f, f0 = pair_min(p[:, :-1].transpose(1, 2).contiguous(), q[:, :-1].transpose(1, 2).contiguous())
            th = torch.where(f < f0 * (1 - 1e-14), th, torch.zeros_like(th)).unsqueeze(1)
            c, sn = torch.cos(th), torch.sin(th)
            full[:, :, i] = c * p + sn * q
            full[:, :, j] = -sn * p + c * q
        hist.append(0.25 * float((full[:, :-1].abs().sum(1) ** 2).sum()))
        if verbose:
            print(f"    jacobi sweep {s+1}: Lam2 {hist[-1]:.4f}  ({time.time()-t0:.1f}s)", flush=True)
        if hist[-2] - hist[-1] < tol * hist[-1] or time.time() - t0 > tmax:
            break
    return full[:, :B].clone(), full[:, -1].clone(), hist


if __name__ == "__main__":
    import sys
    # brute-force check of the closed-form pair minimiser
    torch.manual_seed(0)
    p, q = torch.randn(200, 25, dtype=F64, device="cuda"), torch.randn(200, 25, dtype=F64, device="cuda")
    p[:, ::3] = 0
    q[:, 1::4] = 0
    th, f, f0 = pair_min(p, q)
    grid = torch.linspace(0, HALF_PI, 200001, dtype=F64, device="cuda")
    worst = 0
    for k in range(200):
        h1 = (p[k, :, None] * torch.cos(grid) + q[k, :, None] * torch.sin(grid)).abs().sum(0)
        h2 = (-p[k, :, None] * torch.sin(grid) + q[k, :, None] * torch.cos(grid)).abs().sum(0)
        b = float((h1 ** 2 + h2 ** 2).min())
        direct = float((p[k] * torch.cos(th[k]) + q[k] * torch.sin(th[k])).abs().sum() ** 2
                       + (-p[k] * torch.sin(th[k]) + q[k] * torch.cos(th[k])).abs().sum() ** 2)
        worst = max(worst, float(f[k]) - b, abs(direct - float(f[k])))
    print("pair_min: max(closed form - brute force, |closed form - direct|) = %.2e" % worst)
    e = Engine("cuda", F64)
    for fn in sys.argv[1:]:
        U, w, W = load(fn, "cuda", F64)
        m0 = e.metrics(U, w, W)
        w2, W2, h = jacobi_mix(w, W, sweeps=12, verbose=True, tmax=60)
        m1 = e.metrics(U, w2, W2)
        print(fn, "before", {k: round(v, 6) for k, v in m0.items()}, "\n   after", {k: round(v, 6) for k, v in m1.items()})
        save(fn.replace(".npz", "_jac.npz"), U, w2, W2)
