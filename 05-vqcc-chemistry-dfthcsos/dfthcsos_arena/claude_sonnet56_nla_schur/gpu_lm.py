"""Levenberg-Marquardt (preconditioned truncated CG) for the block model on the GPU.

Unknowns: atoms u_b (tangent steps on spheres) and copy weights w_r (B x C).
Residual  E = Z^T Z - G,  Z_r = w_r^T Phi_r.  J d = dZ^T Z + Z^T dZ.
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import cupy as cp

from gpu_core import BlockJoint, GTarget, bcd_core, cROWS, cCOLS, cphi, cscale, cvgrad, unit_np


class LM:
    def __init__(self, R, B, C, T: GTarget, mu=1e-3, dtype=cp.float32):
        self.R, self.B, self.C, self.T = R, B, C, T
        self.M, self.n = R * B, R * C
        self.mu = mu
        self.dtype = dtype

    def Z_of(self, U, w):
        Ph = cphi(U, self.dtype).reshape(self.R, self.B, M_PAIRS)
        Z = cp.matmul(cp.swapaxes(w, 1, 2), Ph).reshape(self.n, M_PAIRS)
        return Ph, Z

    def value(self, U, w):
        _, Z = self.Z_of(U, w)
        E = Z.T @ Z
        E -= self.T.G
        return float(cp.vdot(E, E))

    def gauge(self, U, w):
        """O(C) rotation per group making the modes z_rc mutually orthogonal."""
        Ph, Z = self.Z_of(U, w)
        Zr = Z.reshape(self.R, self.C, M_PAIRS)
        S = cp.matmul(Zr, cp.swapaxes(Zr, 1, 2)).astype(cp.float64)
        ev, Q = cp.linalg.eigh(S)
        return cp.matmul(w.astype(cp.float64), Q[:, :, ::-1]).astype(self.dtype)

    def linearize(self, U, w):
        R, B, C = self.R, self.B, self.C
        Ph, Z = self.Z_of(U, w)
        E = Z.T @ Z
        E -= self.T.G
        f = float(cp.vdot(E, E))
        dZ = 4.0 * (Z @ E)
        del E
        dZr = dZ.reshape(R, C, M_PAIRS)
        gw = cp.matmul(Ph, cp.swapaxes(dZr, 1, 2))
        gPh = cp.matmul(w, dZr).reshape(self.M, M_PAIRS)
        gu = cvgrad(gPh, U).astype(cp.float64)
        gu -= U * cp.sum(gu * U, axis=1, keepdims=True)
        Zr = Z.reshape(R, C, M_PAIRS)
        ZZ = Z @ Z.T
        # preconditioner pieces
        y = cp.matmul(w, Zr).reshape(self.M, M_PAIRS)
        yn2 = cp.sum(y.astype(cp.float64) ** 2, axis=1)
        v = 0.5 * cvgrad(y, U).astype(cp.float64)
        v -= U * cp.sum(v * U, axis=1, keepdims=True)
        zn2 = cp.sum(Zr.astype(cp.float64) ** 2, axis=2)  # (R, C)
        P = (cp.matmul(Ph, cp.swapaxes(Ph, 1, 2))).astype(cp.float64)  # (R, B, B)
        pz = cp.matmul(Ph, cp.swapaxes(Zr, 1, 2)).astype(cp.float64)  # (R, B, C) = Phi_r z_rc
        self.c = dict(U=U, w=w, Ph=Ph, Z=Z, ZZ=ZZ, yn2=yn2, v=v, zn2=zn2, P=P, pz=pz)
        return f, gu, gw.astype(cp.float64)

    def make_prec(self, mu):
        c = self.c
        R, B, C = self.R, self.B, self.C
        a = 4.0 * c["yn2"]
        a = a + 0.02 * cp.median(a) + 1e-10
        av = a * (1.0 + mu)
        v = c["v"]
        vn2 = cp.sum(v * v, axis=1)
        zn2 = c["zn2"]
        zfl = 0.02 * cp.median(zn2) + 1e-10
        P = c["P"]
        pz = cp.swapaxes(c["pz"], 1, 2)  # (R, C, B)
        H = 2.0 * (zn2 + zfl)[:, :, None, None] * P[:, None, :, :] + 2.0 * pz[:, :, :, None] * pz[:, :, None, :]
        dH = cp.diagonal(H, axis1=2, axis2=3)
        damp_w = mu * dH + 1e-3 * cp.mean(dH) + 1e-12
        H = H + cp.eye(B)[None, None, :, :] * damp_w[:, :, :, None]
        Hinv = cp.linalg.inv(H.reshape(R * C, B, B)).reshape(R, C, B, B)
        self.damp_u = mu * a
        self.damp_w = mu * cp.swapaxes(cp.diagonal(2.0 * (zn2 + zfl)[:, :, None, None] * P[:, None, :, :], axis1=2, axis2=3), 1, 2)

        def prec(ru, rw):
            vr = cp.sum(v * ru, axis=1)
            zu = ru / av[:, None] - 8.0 * v * (vr / (av * (av + 8.0 * vn2)))[:, None]
            zu -= c["U"] * cp.sum(zu * c["U"], axis=1, keepdims=True)
            rwc = cp.swapaxes(rw, 1, 2)  # (R, C, B)
            zw = cp.einsum("rcij,rcj->rci", Hinv, rwc)
            return zu, cp.swapaxes(zw, 1, 2)

        return prec

    def jtj(self, du, dw):
        c = self.c
        R, B, C = self.R, self.B, self.C
        U, w, Ph, Z, ZZ = c["U"], c["w"], c["Ph"], c["Z"], c["ZZ"]
        du32 = du.astype(self.dtype)
        U32 = U.astype(self.dtype)
        dPh = du32[:, cROWS] * U32[:, cCOLS] + U32[:, cROWS] * du32[:, cCOLS]
        dPh *= cscale(self.dtype)
        dPh = dPh.reshape(R, B, M_PAIRS)
        dZ = cp.matmul(cp.swapaxes(dw.astype(self.dtype), 1, 2), Ph) + cp.matmul(cp.swapaxes(w, 1, 2), dPh)
        dZ = dZ.reshape(self.n, M_PAIRS)
        G = 2.0 * ((Z @ dZ.T) @ Z + ZZ @ dZ)  # pull-back of J d through dZ
        Gr = G.reshape(R, C, M_PAIRS)
        ow = cp.matmul(Ph, cp.swapaxes(Gr, 1, 2)).astype(cp.float64)
        oPh = cp.matmul(w, Gr).reshape(self.M, M_PAIRS)
        ou = cvgrad(oPh, U).astype(cp.float64)
        ou -= U * cp.sum(ou * U, axis=1, keepdims=True)
        return ou, ow

    def run(self, U, w, iters=50, cg_max=50, cg_tol=0.1, minutes=10, log=5, tag="", save=None, bcd_every=0, t0=None):
        t0 = t0 or time.time()
        U = cp.asarray(unit_np(U.reshape(self.M, N)))
        w = cp.asarray(w, dtype=self.dtype)
        w = self.gauge(U, w)
        f, gu, gw = self.linearize(U, w)
        mu = self.mu
        nu = 2.0
        for it in range(1, iters + 1):
            prec = self.make_prec(mu)
            damp_u, damp_w = self.damp_u, self.damp_w
            bu, bw = -0.5 * gu, -0.5 * gw
            xu, xw = cp.zeros_like(bu), cp.zeros_like(bw)
            ru, rw = bu.copy(), bw.copy()
            zu, zw = prec(ru, rw)
            pu, pw = zu.copy(), zw.copy()
            rz = float(cp.vdot(ru, zu) + cp.vdot(rw, zw))
            bn = float(cp.sqrt(cp.vdot(bu, bu) + cp.vdot(bw, bw)))
            ncg = 0
            for ncg in range(1, cg_max + 1):
                au, aw = self.jtj(pu, pw)
                au += damp_u[:, None] * pu
                aw += damp_w * pw
                pAp = float(cp.vdot(pu, au) + cp.vdot(pw, aw))
                if pAp <= 0:
                    break
                al = rz / pAp
                xu += al * pu
                xw += al * pw
                ru -= al * au
                rw -= al * aw
                if float(cp.sqrt(cp.vdot(ru, ru) + cp.vdot(rw, rw))) <= cg_tol * bn:
                    break
                zu, zw = prec(ru, rw)
                rz_new = float(cp.vdot(ru, zu) + cp.vdot(rw, zw))
                pu = zu + (rz_new / rz) * pu
                pw = zw + (rz_new / rz) * pw
                rz = rz_new
            Un = U + xu
            Un /= cp.linalg.norm(Un, axis=1, keepdims=True)
            wn = w + xw.astype(self.dtype)
            fn = self.value(Un, wn)
            pred = -float(cp.vdot(gu, xu) + cp.vdot(gw, xw)) * 0.5 + float(cp.vdot(damp_u[:, None] * xu, xu) + cp.vdot(damp_w * xw, xw))
            rho = (f - fn) / max(pred, 1e-300)
            if fn < f:
                U, w = Un, wn
                if bcd_every and it % bcd_every == 0:
                    wb, _ = bcd_core(cp.asnumpy(U), self.R, self.B, self.C, self.T, w0=cp.asnumpy(w), sweeps=8)
                    wb = cp.asarray(wb, dtype=self.dtype)
                    if self.value(U, wb) < fn:
                        w = wb
                w = self.gauge(U, w)
                f, gu, gw = self.linearize(U, w)
                mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                mu = max(mu, 1e-7)
                nu = 2.0
            else:
                mu *= nu
                nu *= 2.0
                if mu > 1e9:
                    break
            if log and (it % log == 0 or it == 1):
                print(f"  [{tag}] LM {it:4d} err~{np.sqrt(f)*1e3:9.3f} mHa cg={ncg:2d} mu={mu:.1e} rho={rho:5.2f} ({time.time()-t0:.0f}s)", flush=True)
                if save:
                    np.savez(save, U=cp.asnumpy(U).reshape(self.R, self.B, N), w=cp.asnumpy(w), err_mha=np.sqrt(f) * 1e3)
            if time.time() - t0 > minutes * 60:
                break
        self.mu = mu
        return cp.asnumpy(U).reshape(self.R, self.B, N), cp.asnumpy(w).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="npz with U (R,B,N) and w (R,B,C)")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--cg", type=int, default=40)
    ap.add_argument("--bcd", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    d = np.load(args.file)
    U, w = d["U"], d["w"]
    R, B, C = w.shape
    T = GTarget(500, with_G=True)
    lm = LM(R, B, C, T)
    U, w = lm.run(U, w, iters=args.iters, cg_max=args.cg, minutes=args.minutes, tag=args.tag, save=WORK / f"lm_{args.tag}.ckpt.npz", bcd_every=args.bcd)
    err = BlockJoint(R, B, C, T).error(U, w)
    print(f"[{args.tag}] FINAL exact err2 = {err*1e3:.3f} mHa")
    np.savez(WORK / f"lm_{args.tag}.npz", U=U, w=w, err2=err)


if __name__ == "__main__":
    main()
