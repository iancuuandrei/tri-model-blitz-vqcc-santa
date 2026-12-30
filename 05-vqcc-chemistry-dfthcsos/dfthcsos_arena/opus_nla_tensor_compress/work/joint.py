# SPDX-License-Identifier: Apache-2.0
"""Joint optimisation:  min lambda_eff(U,w,W)  s.t.  error_2 <= t, E_gap >= floor.
Augmented Lagrangian + smoothed |.| + diagonally scaled L-BFGS on spheres x weights."""
from __future__ import annotations

from core import *

T_ERR, EG_FLOOR = 0.01699, 3.9205


class Joint:
    def __init__(self, e: Engine, R, B, C, t=T_ERR, y=5.0, rho=20.0, eps_w=1e-3, eps_h=1e-2, eg_floor=EG_FLOOR):
        self.e, self.pk = e, Packer(R, B, C)
        self.t2, self.y, self.rho, self.eps_w, self.eps_h = t * t, y, rho, eps_w, eps_h
        self.floor, self.yE, self.rhoE = eg_floor, 0.0, 200.0
        self.last = {}

    def raw(self, U, w, W):
        e2, gU, gw = self.e.err_fg(U, w)
        e2 = float(e2)
        q = self.e.lam_parts(U, w, W, self.eps_w, self.eps_h)
        L, E = q["Lam"], q["egap"]
        rad = E * (2 * L - E)
        lam = math.sqrt(rad)
        cL, cE = E / lam, (L - E) / lam
        F = lam
        c = e2 / self.t2 - 1.0
        s = self.y + self.rho * c
        if s > 0:
            F += self.y * c + 0.5 * self.rho * c * c
            mu = s / self.t2
        else:
            F += -0.5 * self.y ** 2 / self.rho
            mu = 0.0
        g = self.floor - E
        sE = self.yE + self.rhoE * g
        if sE > 0:
            F += self.yE * g + 0.5 * self.rhoE * g * g
            cE -= sE
        else:
            F += -0.5 * self.yE ** 2 / self.rhoE
        aU, aw, aW = self.e.lam_grad(q, cL, cE)
        dt = self.e.dt
        self.last = dict(err=math.sqrt(e2), Lam=L, egap=E, leff=lam, c=c, g=g, mu=mu)
        return F, (mu * gU + aU.to(dt)), (mu * gw + aw.to(dt)), aW.to(dt)

    def scaling(self, U, w, W):
        """inverse square-root of a diagonal curvature estimate"""
        R, B, C = w.shape
        Ud, wd = U.double(), w.double()
        S = torch.bmm(Ud, Ud.transpose(1, 2)) ** 2
        K = torch.bmm(wd.transpose(1, 2), torch.bmm(S, wd))
        ka = torch.einsum("rbc,rcd,rbd->rb", wd, K, wd).clamp_min(0)
        mu = max(self.y, 0.5) / self.t2
        q = self.e.lam_parts(U, w, W, self.eps_w, self.eps_h)
        cL = q["egap"] / math.sqrt(q["egap"] * (2 * q["Lam"] - q["egap"]))
        hu = 8 * mu * (ka + 1e-3 * ka.max() * 0.03) + 1e-2
        hw = 4 * mu * torch.diagonal(K, dim1=1, dim2=2).unsqueeze(1) + 0.5 * cL * (1 + q["L1"].unsqueeze(1) / q["aw"]) + 1.0
        hW = 0.5 * cL * (1 + q["L1"] / q["aB"]) + 1.0
        dt = self.e.dt
        return self.pk.pack((1 / hu.sqrt()).unsqueeze(2).expand(R, B, N).to(dt), (1 / hw.sqrt()).to(dt), (1 / hW.sqrt()).to(dt))

    def run(self, U, w, W, inner=400, outer=20, m=40, tmax=300, log=True, upd=True, sched=None, tag=""):
        t0 = time.time()
        dt = self.e.dt
        U, w, W = U.to(dt), w.to(dt), W.to(dt)
        best = None
        for k in range(outer):
            if sched:
                sched(self, k)
            sc = self.scaling(U, w, W)
            x0 = self.pk.pack(U, w, W)

            def fun(y):
                Z, w_, W_ = self.pk.unpack(x0 + sc * y)
                nrm = Z.norm(dim=2, keepdim=True)
                U_ = Z / nrm
                F, gU, gw, gW = self.raw(U_, w_, W_)
                return F, sc * self.pk.pack(tangent(U_, nrm, gU), gw, gW)
            y, F, info = minimize(fun, torch.zeros_like(x0), maxit=inner, m=m, tmax=max(1.0, tmax - (time.time() - t0)))
            Z, w, W = (a.clone() for a in self.pk.unpack(x0 + sc * y))
            U = Z / Z.norm(dim=2, keepdim=True)
            mt = self.e.metrics(U, w, W)
            c = mt["err"] ** 2 / self.t2 - 1
            if upd:
                self.y = max(0.0, self.y + self.rho * c)
                self.yE = max(0.0, self.yE + self.rhoE * (self.floor - mt["egap"]))
            if log:
                print(f"  {tag}[{k:3d}] it={info['it']:4d} F={F:.4f} | err={mt['err']:.6f} leff={mt['leff']:.4f} Lam={mt['Lam']:.3f} "
                      f"(L1 {mt['lam1']:.2f}) Eg={mt['egap']:.4f} | y={self.y:.2f} yE={self.yE:.2f} epsw={self.eps_w:.1e} {info['why']} t={time.time()-t0:.0f}s", flush=True)
            if mt["err"] <= 0.017 and mt["egap"] > 3.92 and (best is None or mt["leff"] < best[0]):
                best = (mt["leff"], U.clone(), w.clone(), W.clone(), mt)
            if time.time() - t0 > tmax:
                break
        return U, w, W, best


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(BASELINE))
    ap.add_argument("--out", default="joint_base")
    ap.add_argument("--tmax", type=float, default=240)
    ap.add_argument("--inner", type=int, default=300)
    ap.add_argument("--y", type=float, default=5.0)
    ap.add_argument("--rho", type=float, default=20.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    a = ap.parse_args()
    e = Engine()
    U, w, W = load(a.src)
    print("start", e.metrics(U, w, W), flush=True)
    j = Joint(e, *w.shape, y=a.y, rho=a.rho, eps_w=a.eps)

    def sched(J, k):
        J.eps_w = max(2e-5, a.eps * 0.7 ** k)
        J.eps_h = max(1e-4, 1e-2 * 0.7 ** k)
    U, w, W, best = j.run(U, w, W, inner=a.inner, outer=1000, tmax=a.tmax, sched=sched)
    if best:
        print("best feasible", best[4])
        save(WS / "work" / f"{a.out}.npz", best[1], best[2], best[3])
    save(WS / "work" / f"{a.out}_last.npz", U, w, W)
