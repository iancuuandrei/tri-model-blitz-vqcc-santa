# SPDX-License-Identifier: Apache-2.0
"""Low-latency joint optimiser:  min lambda_eff  s.t.  error_2 <= t, E_gap >= floor   at fixed (R,B,C).

* analytic Riemannian gradients on (S^75)^(R x B) x weights,
* augmented Lagrangian for the two constraints, smoothed |.| in the L1 / nuclear terms,
* diagonally preconditioned L-BFGS, all inner products fetched in ONE host sync per evaluation,
* the 76 x 76 eigenproblem runs on the CPU while the GPU evaluates the 2926 x 2926 residual.
"""
from __future__ import annotations

from core import *

T_ERR, EG_FLOOR = 0.01699, 3.9205


class FastJoint:
    def __init__(self, e: Engine, R, B, C, t=T_ERR, floor=EG_FLOOR, y=2.0, rho=30.0, m=30, obj="leff", fixU=False):
        self.e, self.R, self.B, self.C, self.A = e, R, B, C, R * B
        self.pk = Packer(R, B, C)
        self.t2, self.y, self.rho = t * t, y, rho
        self.floor, self.yE, self.rhoE = floor, 0.0, 200.0
        self.eps_w, self.eps_h, self.m = 1e-3, 1e-2, m
        self.obj, self.fixU = obj, fixU
        self.l1u = 0.0            # optional smoothed-L1 weight on U (sparsity regime)
        self.eps_u = 1e-3
        self.maskU = None         # optional support mask for U (R,B,N)
        n = self.pk.n
        self.M = torch.zeros((2 * m, n), dtype=e.dt, device=e.dev)
        self.pin_h = torch.zeros(N * N + 3, dtype=F64).pin_memory()
        self.pin_P = torch.zeros(N * N, dtype=F64).pin_memory()
        self.pin_s = torch.zeros(2 * m + 4, dtype=F64).pin_memory()
        self.nfev = 0

    # -- one evaluation ------------------------------------------------------------------
    def eval(self, x, sc, d, gold):
        """x: ambient point.  Returns (F, g, gd, gg, gog, K, info) with g the gradient in scaled variables."""
        e, R, B, C, A = self.e, self.R, self.B, self.C, self.A
        self.nfev += 1
        Z, w, W = self.pk.unpack(x)
        if self.maskU is not None:
            Z = Z * self.maskU
        nrm = torch.linalg.vector_norm(Z, dim=2, keepdim=True)
        U = Z / nrm
        Ua = U.reshape(A, N)
        U64 = Ua.to(F64)
        al = torch.bmm(w, W.unsqueeze(2)).view(A, 1)
        h = torch.addmm(e.h1, U64.T, al.to(F64) * U64, alpha=-1.0)
        wB = W + w.sum(1)
        aB = torch.sqrt(wB * wB + self.eps_w ** 2)
        aw = torch.sqrt(w * w + self.eps_w ** 2)
        L1 = aB + aw.sum(1)
        if self.l1u > 0:
            aU = torch.sqrt(U * U + self.eps_u ** 2)
            su = aU.sum(dtype=F64).view(1)
        else:
            su = torch.zeros(1, dtype=F64, device=e.dev)
        L64, W64 = L1.to(F64), W.to(F64)
        small = torch.cat([h.reshape(-1), (L64 * L64).sum().view(1), (W64 * W64).sum().view(1), su])
        self.pin_h.copy_(small, non_blocking=True)
        ev1 = torch.cuda.Event()
        ev1.record()
        # residual (GPU keeps working while the CPU diagonalises h1')
        Phi = e.phi(Ua).view(R, B, P)
        V = torch.bmm(w.transpose(1, 2), Phi).view(R * C, P)
        E = torch.addmm(e.G, V.T, V, beta=-1.0)
        err2 = torch.linalg.vecdot(E, E).sum(dtype=F64)
        VE = (V @ E).view(R, C, P)
        ge_w = torch.bmm(Phi, VE.transpose(1, 2))
        gphi = torch.bmm(w, VE).view(A, P)
        Q = gphi.index_select(1, e.unp).mul_(e.fac).view(A, N, N)
        ge_u = torch.bmm(Q, Ua.unsqueeze(2)).view(R, B, N)
        s = self.y + self.rho * (err2 / self.t2 - 1.0)
        mu4 = (4.0 / self.t2) * s.clamp_min(0.0)
        # CPU part
        ev1.synchronize()
        buf = self.pin_h.numpy()
        hm = buf[:N * N].reshape(N, N)
        ev, Qh = np.linalg.eigh(0.5 * (hm + hm.T))
        a = np.sqrt(ev * ev + self.eps_h ** 2)
        lam1, lam2 = float(a.sum()), 0.25 * float(buf[N * N])
        Lam = lam1 + lam2
        Eg = e.const + lam1 - float(ev.sum()) + 0.5 * float(buf[N * N + 1])
        rad = Eg * (2 * Lam - Eg)
        lam = math.sqrt(max(rad, 1e-12))
        if self.obj == "leff":
            F, cL, cE = lam, Eg / lam, (Lam - Eg) / lam
        else:                                    # plain Lambda
            F, cL, cE = Lam, 1.0, 0.0
        gE = self.floor - Eg
        sE = self.yE + self.rhoE * gE
        if sE > 0:
            F += self.yE * gE + 0.5 * self.rhoE * gE * gE
            cE = cE - sE
        else:
            F -= 0.5 * self.yE ** 2 / self.rhoE
        F += self.l1u * float(buf[N * N + 2])
        Pm = (cL + cE) * ((Qh * (ev / a)) @ Qh.T)
        Pm[np.arange(N), np.arange(N)] -= cE
        self.pin_P.numpy()[:] = Pm.ravel()
        PU = (U64 @ self.pin_P.to(e.dev, non_blocking=True).view(N, N)).to(e.dt)
        dal = -torch.linalg.vecdot(PU, Ua).view(R, B, 1)
        gU = (al * PU).mul_(-2.0).view(R, B, N)
        gU = torch.addcmul(gU, ge_u, (2.0 * mu4).to(e.dt).expand_as(ge_u))
        if self.l1u > 0:
            gU = gU + self.l1u * U / aU
        half = (0.5 * cL) * L1
        hsB = half * (wB / aB)
        gw = (w / aw).mul_(half.unsqueeze(1)).add_(hsB.unsqueeze(1))
        gw.baddbmm_(dal, W.unsqueeze(1))
        gw.addcmul_(ge_w, mu4.to(e.dt).expand_as(ge_w))
        gW = hsB + torch.bmm(dal.transpose(1, 2), w).squeeze(1) + cE * W
        gU = (gU - torch.linalg.vecdot(gU, U).unsqueeze(2) * U) / nrm
        if self.fixU:
            gU = torch.zeros_like(gU)
        if self.maskU is not None:
            gU = gU * self.maskU
        g = torch.cat([gU.reshape(-1), gw.reshape(-1), gW.reshape(-1)]).mul_(sc)
        z = torch.zeros((), dtype=e.dt, device=e.dev)
        out = torch.cat([self.M @ g, torch.stack([torch.dot(g, d) if d is not None else z, torch.dot(g, g),
                                                  torch.dot(g, gold) if gold is not None else z])]).to(F64)
        self.pin_s.copy_(torch.cat([out, err2.view(1)]), non_blocking=True)
        torch.cuda.synchronize()
        r = self.pin_s.numpy()
        e2 = float(r[-1])
        c = e2 / self.t2 - 1.0
        if self.y + self.rho * c > 0:
            F += self.y * c + 0.5 * self.rho * c * c
        else:
            F -= 0.5 * self.y ** 2 / self.rho
        K = r[:2 * self.m].copy()
        return F, g, float(r[2 * self.m]), float(r[2 * self.m + 1]), float(r[2 * self.m + 2]), K, (e2, Lam, Eg, lam)

    # -- diagonal preconditioner ---------------------------------------------------------
    def scaling(self, x):
        Z, w, W = self.pk.unpack(x)
        if self.maskU is not None:
            Z = Z * self.maskU
        R, B, C = self.R, self.B, self.C
        U = Z / Z.norm(dim=2, keepdim=True)
        S = torch.bmm(U, U.transpose(1, 2)) ** 2
        Kc = torch.bmm(w.transpose(1, 2), torch.bmm(S, w))
        ka = (torch.bmm(w, Kc) * w).sum(2).clamp_min(0)
        mu = max(self.y, 0.3) / self.t2
        aw = torch.sqrt(w * w + self.eps_w ** 2)
        wB = W + w.sum(1)
        aB = torch.sqrt(wB * wB + self.eps_w ** 2)
        L1 = aB + aw.sum(1)
        q = self.e.lam_parts(U, w, W, self.eps_w, self.eps_h)
        cL = q["egap"] / math.sqrt(max(1e-9, q["egap"] * (2 * q["Lam"] - q["egap"]))) if self.obj == "leff" else 1.0
        hu = 8 * mu * (ka + 3e-5 * ka.max()) + 1e-2
        if self.l1u > 0:
            hu = hu.unsqueeze(2) + self.l1u / torch.sqrt(U * U + self.eps_u ** 2)
        else:
            hu = hu.unsqueeze(2).expand(R, B, N)
        hw = 4 * mu * torch.diagonal(Kc, dim1=1, dim2=2).unsqueeze(1) + 0.5 * cL * (1 + L1.unsqueeze(1) / aw) + 1.0
        hW = 0.5 * cL * (1 + L1 / aB) + 1.0
        return self.pk.pack(hu.rsqrt(), hw.rsqrt(), hW.rsqrt())

    # -- L-BFGS --------------------------------------------------------------------------
    def minimize(self, x, maxit=300, tmax=1e9, c1=1e-4, c2=0.9, maxls=12, ftol=0.0, fwin=50):
        m, t0 = self.m, time.time()
        sc = self.scaling(x)
        order: list[int] = []
        SY, YY = np.zeros((m, m)), np.zeros((m, m))
        F, g, _, gg, _, K, info = self.eval(x, sc, None, None)
        gam, it, why, resets = None, 0, "maxit", 0
        hist = [F]
        while it < maxit:
            if order:
                o = np.array(order)
                p, q = K[o], K[m + o]
                Ru, YYo, D = np.triu(SY[np.ix_(o, o)]), YY[np.ix_(o, o)], np.diag(SY)[o]
                Rp = np.linalg.solve(Ru, p)
                a = np.linalg.solve(Ru.T, D * Rp + gam * (YYo @ Rp) - gam * q)
                c = np.zeros(2 * m)
                c[o], c[m + o] = a, -gam * Rp
                gd = -(gam * gg + float(c @ K))
                if not (gd < 0 and math.isfinite(gd)):
                    order, gam = [], None
                    continue
                d = torch.addmv(g, self.M.T, torch.tensor(c, dtype=g.dtype).to(g.device, non_blocking=True), beta=-gam, alpha=-1.0)
                t = 1.0
            else:
                d, gd = -g, -gg
                t = min(1.0, 0.05 / math.sqrt(max(gg, 1e-300)))
            sd = sc * d
            lo, hi, best = 0.0, math.inf, None
            for _ in range(maxls):
                Fn, gn, gdn, ggn, gog, Kn, infn = self.eval(x + t * sd, sc, d, g)
                if not math.isfinite(Fn) or Fn > F + c1 * t * gd:
                    hi = t
                else:
                    best = (t, Fn, gn, gdn, ggn, gog, Kn, infn)
                    if gdn >= c2 * gd:
                        break
                    lo = t
                t = 0.5 * (lo + hi) if hi < math.inf else 2.0 * lo
            if best is None:
                if not order or resets >= 3:
                    why = "ls"
                    break
                order, gam = [], None
                resets += 1
                continue
            t, Fn, gn, gdn, ggn, gog, Kn, infn = best
            sy = t * (gdn - gd)
            yy = max(ggn - 2 * gog + gg, 0.0)
            if sy > 1e-12 * max(yy, 1e-300) and yy > 0:
                y = gn - g
                dK = Kn - K
                i = order.pop(0) if len(order) == m else len(order)
                self.M[i].copy_(d).mul_(t)
                self.M[m + i].copy_(y)
                SY[:, i] = dK[:m]
                SY[i, :] = 0.0
                SY[i, i] = sy
                YY[:, i] = dK[m:]
                YY[i, :] = dK[m:]
                YY[i, i] = yy
                order.append(i)
                Kn[i], Kn[m + i] = t * gdn, ggn - gog
                gam = sy / yy
            x = x + t * sd
            F, g, gg, K, info = Fn, gn, ggn, Kn, infn
            it += 1
            hist.append(F)
            if ftol > 0 and it > fwin and hist[-fwin - 1] - F < ftol * abs(F):
                why = "ftol"
                break
            if time.time() - t0 > tmax:
                why = "time"
                break
        Z, w, W = (v.clone() for v in self.pk.unpack(x))
        if self.maskU is not None:
            Z = Z * self.maskU
        U = Z / Z.norm(dim=2, keepdim=True)
        return U, w, W, dict(it=it, F=F, why=why, time=time.time() - t0)

    def update_multipliers(self, mt):
        c = mt["err"] ** 2 / self.t2 - 1
        self.y = max(0.0, self.y + self.rho * c)
        self.yE = max(0.0, self.yE + self.rhoE * (self.floor - mt["egap"]))


if __name__ == "__main__":
    import sys
    e = Engine()
    U, w, W = load(sys.argv[1] if len(sys.argv) > 1 else "t3.npz")
    R, B, C = w.shape
    # gradient check in float64
    e64 = Engine("cuda", F64)
    j = FastJoint(e64, R, B, C, m=2)
    j.yE, j.eps_w, j.eps_h, j.l1u = 16.0, 1e-3, 1e-2, 0.01
    x = j.pk.pack(U.double(), w.double(), W.double())
    sc = torch.ones_like(x)
    F, g, *_ = j.eval(x, sc, None, None)
    for part, (a, b) in dict(U=(0, j.pk.nu), w=(j.pk.nu, j.pk.nu + j.pk.nw), W=(j.pk.nu + j.pk.nw, j.pk.n)).items():
        d = torch.zeros_like(x)
        d[a:b] = torch.randn(b - a, dtype=F64, device="cuda") * (0.01 if part != "w" else 0.001)
        h = 1e-4
        fd = (j.eval(x + h * d, sc, None, None)[0] - j.eval(x - h * d, sc, None, None)[0]) / (2 * h)
        print(f"grad check {part}: fd={fd:.9e} an={float(g @ d):.9e}")
    del e64, j
    torch.cuda.empty_cache()
    for m in (30, 60):
        j = FastJoint(e, R, B, C, y=1.1, rho=30.0, m=m)
        j.yE, j.eps_w, j.eps_h = 16.0, 1e-4, 3e-3
        x = j.pk.pack(U, w, W)
        U1, w1, W1, info = j.minimize(x, maxit=10 ** 6, tmax=30)
        mt = e.metrics(U1, w1, W1)
        print("m", m, info, "ms/it %.2f" % (info["time"] / info["it"] * 1e3), "nfev", j.nfev, {k: round(v, 5) for k, v in mt.items()})
