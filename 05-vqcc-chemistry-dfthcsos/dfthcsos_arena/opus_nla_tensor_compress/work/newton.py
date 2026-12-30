# SPDX-License-Identifier: Apache-2.0
"""Riemannian trust-region Newton-CG (Steihaug) for the pure two-body error  f = ||V^T V - G||_F^2,
V = w^T Phi(U), rows of U on spheres.  Exact Hessian-vector products (closed form, no autograd)."""
from __future__ import annotations

from core import *


def ddot(a, b):
    return float((a.double() * b.double()).sum())


class ErrModel:
    """Caches everything needed for Hessian-vector products at a point (U,w)."""

    def __init__(self, e: Engine, U, w):
        self.e, self.U, self.w = e, U, w
        self.R, self.B, self.C = w.shape
        self.A, self.K = self.R * self.B, self.R * self.C
        R, B, C = w.shape
        self.Ua = U.reshape(self.A, N)
        self.Phi = e.phi(self.Ua).view(R, B, P)
        self.V = torch.bmm(w.transpose(1, 2), self.Phi).reshape(self.K, P)
        self.E = torch.addmm(e.G, self.V.T, self.V, beta=-1.0)
        self.f = float(torch.linalg.vector_norm(self.E, dtype=F64) ** 2)

    def grad(self):
        R, B, C = self.R, self.B, self.C
        self.gV = 4.0 * (self.V @ self.E)
        gVr = self.gV.view(R, C, P)
        gw = torch.bmm(self.Phi, gVr.transpose(1, 2))
        self.Qg = self.unpack(torch.bmm(self.w, gVr).view(self.A, P))
        gu = 2.0 * torch.bmm(self.Qg, self.Ua.unsqueeze(2)).squeeze(2)
        self.ug = (gu * self.Ua).sum(1, keepdim=True)
        self.K1 = self.V @ self.V.T
        return (gu - self.ug * self.Ua).view(R, B, N), gw

    def unpack(self, X):
        return X.index_select(1, self.e.unp).mul_(self.e.fac).view(-1, N, N)

    def proj(self, dU):
        D = dU.reshape(self.A, N)
        return (D - (D * self.Ua).sum(1, keepdim=True) * self.Ua).view(self.R, self.B, N)

    def hvp(self, dU, dw, gn=False):
        """Riemannian Hessian (or Gauss-Newton) of f applied to (tangent dU, dw)."""
        e, R, B, C, A, K = self.e, self.R, self.B, self.C, self.A, self.K
        D = dU.reshape(A, N)
        dPhi = (self.Ua.index_select(1, e.rows) * D.index_select(1, e.cols)
                + D.index_select(1, e.rows) * self.Ua.index_select(1, e.cols)) * e.scale
        dPhi = dPhi.view(R, B, P)
        dV = (torch.bmm(dw.transpose(1, 2), self.Phi) + torch.bmm(self.w.transpose(1, 2), dPhi)).reshape(K, P)
        HV = 4.0 * ((self.V @ dV.T) @ self.V + self.K1 @ dV)
        if not gn:
            HV = HV + 4.0 * (dV @ self.E)
        HVr = HV.view(R, C, P)
        hw = torch.bmm(self.Phi, HVr.transpose(1, 2))
        hphi = torch.bmm(self.w, HVr)
        if not gn:
            gVr = self.gV.view(R, C, P)
            hw = hw + torch.bmm(dPhi, gVr.transpose(1, 2))
            hphi = hphi + torch.bmm(dw, gVr)
        hu = 2.0 * torch.bmm(self.unpack(hphi.view(A, P)), self.Ua.unsqueeze(2)).squeeze(2)
        if not gn:
            hu = hu + 2.0 * torch.bmm(self.Qg, D.unsqueeze(2)).squeeze(2) - self.ug * D
        hu = hu - (hu * self.Ua).sum(1, keepdim=True) * self.Ua
        return hu.view(R, B, N), hw

    def precond_setup(self, rel=1e-5):
        """u-block: 8 k_a I (k_a = ||w_a^T V||^2); w-block: 4 S_r (x) K1_rr, both damped."""
        R, B, C = self.R, self.B, self.C
        S = torch.bmm(self.U.double(), self.U.double().transpose(1, 2)) ** 2
        w = self.w.double()
        K = torch.bmm(w.transpose(1, 2), torch.bmm(S, w))
        ka = torch.einsum("rbc,rcd,rbd->rb", w, K, w)
        self.pu = (1.0 / (8.0 * (ka + rel * ka.max()))).to(self.U.dtype).unsqueeze(2)
        sS, qS = torch.linalg.eigh(S)
        sK, qK = torch.linalg.eigh(K)
        den = 4.0 * (sS.clamp_min(0).unsqueeze(2) * (sK.clamp_min(0)).unsqueeze(1))
        den = den + rel * 4.0 * float(sS.max()) * float(sK.max())
        dt = self.U.dtype
        self.qS, self.qK, self.pw = qS.to(dt), qK.to(dt), (1.0 / den).to(dt)

    def precond(self, rU, rw):
        t = torch.bmm(torch.bmm(self.qS.transpose(1, 2), rw), self.qK) * self.pw
        return self.pu * rU, torch.bmm(torch.bmm(self.qS, t), self.qK.transpose(1, 2))


def tr_newton(e, U, w, maxouter=200, maxcg=300, tmax=300, rel=1e-5, log=5, delta0=None, gn_until=0.0, tol=1e-9,
              verbose=True, target=None):
    """Preconditioned Steihaug-Toint trust region.  Norm: ||.||_{M} with M = preconditioner^{-1}."""
    t0 = time.time()
    m = ErrModel(e, U, w)
    gU, gw = m.grad()
    m.precond_setup(rel)
    f = m.f
    delta = delta0
    nh = 0
    hist = [f]
    for it in range(1, maxouter + 1):
        zU, zw = m.precond(gU, gw)
        zU = m.proj(zU)
        rz = ddot(gU, zU) + ddot(gw, zw)
        if delta is None:
            delta = 0.3 * math.sqrt(rz)
        gn = math.sqrt(f) > gn_until > 0
        # Steihaug CG
        pU, pw = torch.zeros_like(U), torch.zeros_like(w)
        HpU, Hpw = torch.zeros_like(U), torch.zeros_like(w)
        rU, rw = gU.clone(), gw.clone()
        dU, dw = -zU, -zw
        rz0 = rz
        eta = min(0.1, (rz0 / max(f, 1e-30)) ** 0.25)
        pMp = 0.0
        dMd = rz
        pMd = 0.0
        stop = "maxcg"
        j = 0
        for j in range(1, maxcg + 1):
            hU, hw = m.hvp(dU, dw, gn=gn)
            nh += 1
            dHd = ddot(dU, hU) + ddot(dw, hw)
            al = rz / dHd if dHd != 0 else math.inf
            new = pMp + 2 * al * pMd + al * al * dMd if dHd > 0 else math.inf
            if dHd <= 0 or new >= delta * delta:
                disc = pMd * pMd + dMd * (delta * delta - pMp)
                tau = (-pMd + math.sqrt(max(disc, 0.0))) / dMd
                pU, pw = pU + tau * dU, pw + tau * dw
                HpU, Hpw = HpU + tau * hU, Hpw + tau * hw
                stop = "neg" if dHd <= 0 else "bnd"
                break
            pU, pw = pU + al * dU, pw + al * dw
            HpU, Hpw = HpU + al * hU, Hpw + al * hw
            rU, rw = rU + al * hU, rw + al * hw
            pMp = new
            zU, zw = m.precond(rU, rw)
            zU = m.proj(zU)
            rzn = ddot(rU, zU) + ddot(rw, zw)
            if rzn <= eta * eta * rz0:
                stop = "tol"
                break
            be = rzn / rz
            dU, dw = -zU + be * dU, -zw + be * dw
            pMd = be * (pMd + al * dMd)
            dMd = rzn + be * be * dMd
            rz = rzn
        pred = -(ddot(gU, pU) + ddot(gw, pw) + 0.5 * (ddot(pU, HpU) + ddot(pw, Hpw)))
        Un = U + pU
        Un = Un / Un.norm(dim=2, keepdim=True)
        wn = w + pw
        mn = ErrModel(e, Un, wn)
        rho = (f - mn.f) / pred if pred > 0 else -1.0
        if rho > 1e-3 and mn.f < f:
            U, w, m = Un, wn, mn
            gU, gw = m.grad()
            m.precond_setup(rel)
            f = m.f
            if rho > 0.75 and stop in ("bnd", "neg"):
                delta *= 2.5
            elif rho < 0.25:
                delta *= 0.4
        else:
            delta *= 0.25
        hist.append(f)
        if verbose and it % log == 0:
            print(f"    tr {it:4d} err={math.sqrt(f):.6f} rho={rho:.2f} cg={j}({stop}) delta={delta:.2e} nh={nh} t={time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > tmax or delta < 1e-12:
            break
        if target is not None and math.sqrt(f) < target:
            break
        if len(hist) > 15 and hist[-15] - f < tol * f:
            break
    return U, w, math.sqrt(f), dict(outer=it, nh=nh, time=time.time() - t0)


if __name__ == "__main__":
    # finite-difference test of the Hessian-vector product
    torch.manual_seed(1)
    e = Engine("cuda", F64)
    R, B, C = 5, 10, 8
    U = torch.randn(R, B, N, dtype=F64, device="cuda")
    U /= U.norm(dim=2, keepdim=True)
    w = 0.3 * torch.randn(R, B, C, dtype=F64, device="cuda")
    m = ErrModel(e, U, w)
    gU, gw = m.grad()
    dU, dw = m.proj(torch.randn_like(U)), torch.randn_like(w)
    h = 1e-5

    def at(t):
        nd = dU.norm(dim=2, keepdim=True)
        Ut = torch.cos(t * nd) * U + torch.sin(t * nd) * dU / nd     # geodesic
        return ErrModel(e, Ut, w + t * dw)
    f0, fp, fm = m.f, at(h).f, at(-h).f
    hU, hw = m.hvp(dU, dw)
    print("grad fd %.8e an %.8e" % ((fp - fm) / (2 * h), ddot(gU, dU) + ddot(gw, dw)))
    h = 1e-3
    print("hess fd %.8e an %.8e" % ((at(h).f - 2 * f0 + at(-h).f) / h**2, ddot(hU, dU) + ddot(hw, dw)))
