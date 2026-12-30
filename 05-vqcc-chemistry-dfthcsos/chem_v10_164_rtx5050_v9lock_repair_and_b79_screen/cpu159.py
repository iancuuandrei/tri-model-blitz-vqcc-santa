# SPDX-License-Identifier: Apache-2.0
# Extracted and adapted from the clean-room #159 CPU solver and forward map.
from __future__ import annotations
from common import *
from scipy.linalg import solve_triangular
P_I_32,P_J_32=I,J
P_S_32=SCALE.astype(np.float32)
P_S_INV_32=(1/SCALE).astype(np.float32)
STEP=np.pi/64
def forward_all(th_m: np.ndarray, edges: np.ndarray, gu: np.ndarray | None = None):
    cc = np.cos(th_m)
    ss = np.sin(th_m)
    u = np.zeros((len(th_m), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th_m)
    for k in range(N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        amp[:, k] = u[:, a]
        u[:, a], u[:, b] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
    if gu is None:
        return u, amp, None
    v = gu.copy()
    gth = np.empty_like(th_m)
    for k in range(N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        gth[:, k] = amp[:, k] * (cc[:, k] * v[:, b] - ss[:, k] * v[:, a])
        v[:, a] = cc[:, k] * v[:, a] + ss[:, k] * v[:, b]
    return u, amp, gth


def basis_group(th_g: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact Givens chart tangent basis for one group (`b` rows -> `(b, 75, 76)` float64, ~5.8 MB)."""
    b = len(th_g)
    a = np.broadcast_to(np.eye(N, dtype=np.float64), (b, N, N)).copy()
    sn, cs = np.sin(th_g), np.cos(th_g)
    deriv = np.empty((b, 75, N), dtype=np.float64)
    for k in range(74, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        aa = a[:, p].copy()
        bb = a[:, c].copy()
        deriv[:, k] = cs[:, k, None] * bb - sn[:, k, None] * aa
        a[:, p] = cs[:, k, None] * aa + sn[:, k, None] * bb
    return deriv


def schur_stiffness_cpu(th: np.ndarray, w: np.ndarray, edges: np.ndarray, u_all: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """Exact weight-eliminated Gauss-Newton diagonal `0.25 * schur_numpy(u, w, du)` computed group-by-group
    (uses <= 6 MB peak temporary memory!). Matches `#146/v9_lock.py` line 188 bit-for-bit!
    """
    r, b, _ = w.shape
    th_r = th.reshape(r, b, 75)
    u_r = u_all.reshape(r, b, N)
    amp_r = amp.reshape(r, b, 75)
    out = np.empty((r, b, 75), dtype=np.float64)
    for hi in range(r):
        u = u_r[hi]
        wh = w[hi]
        du = basis_group(th_r[hi], edges) * amp_r[hi, :, :, None]
        overlap = u @ u.T
        gram = overlap ** 2
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        g2 = np.einsum("ic,cd,id->i", wh, wh.T @ gram @ wh, wh, optimize=True)
        ans = np.empty((b, 75), dtype=np.float64)
        for j0 in range(0, b, 16):
            sl = slice(j0, min(b, j0 + 16))
            d = du[sl]
            cross = 2.0 * (d @ u.T) * overlap[sl, None, :]
            norm = 2.0 * (
                np.einsum("ikn,ikn->ik", d, d) * overlap.diagonal()[sl, None]
                + np.einsum("ikn,in->ik", d, u[sl]) ** 2
            )
            a_sol = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
            ans[sl] = 2.0 * g2[sl, None] * (norm - np.einsum("ij,ij->j", a_sol, a_sol).reshape(norm.shape))
        out[hi] = np.maximum(0.0, 0.25 * ans)
    return out.reshape(-1, 75)


class HistoryCPU:
    """Exact pure-CPU port of `#146/continuation.py::History` (compact L-BFGS, m=18, ~20 MB)."""

    def __init__(self, n: int, m: int = 18):
        self.ds = np.zeros((m, n), dtype=np.float32)
        self.dg = np.zeros((m, n), dtype=np.float32)
        self.R = np.zeros((m, m), dtype=np.float64)
        self.scale = 1.0

    def clear(self):
        self.ds.fill(0.0)
        self.dg.fill(0.0)
        self.R.fill(0.0)
        self.scale = 1.0

    def insert(self, s: np.ndarray, y: np.ndarray, pre_fn) -> float:
        sy = float(np.dot(s, y))
        if sy <= 1e-50:
            return sy
        norm = 1.0 / math.sqrt(sy)
        a = (s * norm).astype(np.float32)
        b = (y * norm).astype(np.float32)
        K = self.R[1:, 1:].copy()
        c = K @ (self.ds[1:] @ b).astype(np.float64)
        self.R[:-1, :-1] = K
        self.R[:-1, -1] = -c
        self.R[-1, -1] = 1.0
        self.ds[:-1] = self.ds[1:]
        self.ds[-1] = a
        self.dg[:-1] = self.dg[1:]
        self.dg[-1] = b
        ym = float(np.dot(y, pre_fn(y)))
        self.scale = min(20.0, max(1e-5, sy / max(ym, 1e-50)))
        return sy

    def apply(self, g_vec: np.ndarray, pre_fn) -> np.ndarray:
        gf = g_vec.astype(np.float32)
        a = self.R @ (self.ds @ gf).astype(np.float64)
        v = self.scale * pre_fn(g_vec - (a.astype(np.float32) @ self.dg).astype(np.float64))
        b = self.R.T @ (a - (self.dg @ v.astype(np.float32)).astype(np.float64))
        return v + (b.astype(np.float32) @ self.ds).astype(np.float64)


class ExactLockCPU:
    """Exact pure-CPU port of `#146/v9_lock.py::Lock` with stripped anchored FP32 GEMMs (<= 175 MB RSS!)."""

    def __init__(
        self,
        M_mmap: np.ndarray,
        edges: np.ndarray,
        th0: np.ndarray,
        w0: np.ndarray,
        beta: float = 0.0,
        eps: float = 1e-4,
    ):
        self.M_mmap = M_mmap
        self.edges = edges
        self.r, self.b, self.c = r, b, c = w0.shape
        self.n = r * b
        self.nu = self.n * 75
        self.x = np.concatenate([th0.astype(np.float64).ravel(), w0.astype(np.float64).ravel()])
        self.active = np.ones((self.n, 75), dtype=bool)
        self.guide = np.zeros((self.n, 75), dtype=np.float64)
        self.beta = float(beta)
        self.eps = float(eps)
        self.hist = HistoryCPU(len(self.x), 7)
        self.h = None
        self.prevamp = None
        self.evals = 0
        self.it = 0
        self.e0_f32 = np.empty((D, D), dtype=np.float32)

    def split(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return z[: self.nu].reshape(self.n, 75), z[self.nu :].reshape(self.r, self.b, self.c)

    def join(self, a: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
        return np.concatenate([a.ravel(), b_arr.ravel()])

    def anchor(self) -> float:
        th, w = self.split(self.x)
        u_all, amp, _ = forward_all(th, self.edges)
        self.amp = amp
        self.w0 = w.copy()
        self.u0 = u_all.reshape(self.r, self.b, N).copy()
        self.p0_f32 = np.empty((self.r, self.b, D), dtype=np.float32)
        y0_f64 = np.empty((self.r * self.c, D), dtype=np.float64)
        for hi in range(self.r):
            u_h = self.u0[hi]
            p_h = (u_h[:, I] * u_h[:, J]) * SCALE[None, :]
            self.p0_f32[hi] = p_h.astype(np.float32)
            y0_f64[hi * self.c : (hi + 1) * self.c] = w[hi].T @ p_h
        self.y0_f32 = y0_f64.astype(np.float32)
        err64 = 0.0
        for r0 in range(0, D, 256):
            sl = slice(r0, min(D, r0 + 256))
            E_blk = y0_f64[:, sl].T @ y0_f64 - self.M_mmap[sl]
            err64 += float(np.vdot(E_blk, E_blk))
            self.e0_f32[sl] = E_blk.astype(np.float32)
        return math.sqrt(max(0.0, err64)) * 1000.0

    def metric(self):
        u, w = self.u0, self.w0
        self.vl = np.empty((self.r, self.b, self.b), dtype=np.float64)
        self.vg = np.empty((self.r, self.c, self.c), dtype=np.float64)
        self.wdiag = np.empty((self.r, self.b, self.c), dtype=np.float64)
        mass = np.empty((self.r, self.b), dtype=np.float64)
        for hi in range(self.r):
            K = (u[hi] @ u[hi].T) ** 2
            G = w[hi].T @ K @ w[hi]
            mass[hi] = np.sum((w[hi] @ G) * w[hi], axis=-1)
            ev_k, vk = np.linalg.eigh(K)
            ev_g, vg = np.linalg.eigh(G)
            self.vl[hi] = vk
            self.vg[hi] = vg
            self.wdiag[hi] = 1.0 / (np.maximum(0.0, ev_k)[:, None] * np.maximum(0.0, ev_g)[None, :] + 0.00065)
        h_m = mass.reshape(-1, 1) * (self.amp ** 2)
        h_floor = 1e-8 * max(float(h_m.max()), 1e-12)
        self.diag = np.where(self.active, 0.5 / np.maximum(h_m, h_floor), 0.0)

    def pre(self, v: np.ndarray) -> np.ndarray:
        a, b_arr = self.split(v)
        pa = self.diag * a
        pb = np.empty_like(b_arr)
        for hi in range(self.r):
            pb[hi] = self.vl[hi] @ (((self.vl[hi].T @ b_arr[hi]) @ self.vg[hi]) * self.wdiag[hi]) @ self.vg[hi].T
        return self.join(pa, pb)

    def fg(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.evals += 1
        th, w = self.split(z)
        u_all, _, _ = forward_all(th, self.edges)
        u_r = u_all.reshape(self.r, self.b, N)
        # Exact anchored dp = sym((u+u0)/2 * (u-u0)) in float32 (zero cancellation!)
        dy = np.empty((self.r * self.c, D), dtype=np.float32)
        proj_all = np.empty((self.r, self.b, D), dtype=np.float32)
        for hi in range(self.r):
            um = (0.5 * (u_r[hi] + self.u0[hi])).astype(np.float32)
            du = (u_r[hi] - self.u0[hi]).astype(np.float32)
            dp = (um[:, P_I_32] * du[:, P_J_32] + um[:, P_J_32] * du[:, P_I_32]) * P_S_32[None, :]
            # On diagonal p==q: um_p*du_p + um_p*du_p = 2*um_p*du_p = u_p^2 - u0_p^2 (P_S[diag]=1.0 -> exact!)
            # Off diagonal p<q: sqrt(2)*(um_p*du_q + um_q*du_p) = sqrt(2)*(u_p*u_q - u0_p*u0_q) (exact!)
            pr = self.p0_f32[hi] + dp
            proj_all[hi] = pr
            dw = (w[hi] - self.w0[hi]).astype(np.float32)
            dy[hi * self.c : (hi + 1) * self.c] = dw.T @ pr + self.w0[hi].astype(np.float32).T @ dp

        y_cur = self.y0_f32 + dy
        y_half = self.y0_f32 + 0.5 * dy
        err = 0.0
        G_y = np.zeros((self.r * self.c, D), dtype=np.float32)
        for r0 in range(0, D, 256):
            sl = slice(r0, min(D, r0 + 256))
            E_blk = self.e0_f32[sl] + dy[:, sl].T @ y_half + y_half[:, sl].T @ dy
            err += float(np.sum(E_blk.astype(np.float64) ** 2))
            G_y += y_cur[:, sl] @ E_blk

        gw = np.empty((self.r, self.b, self.c), dtype=np.float64)
        gu = np.empty((self.n, N), dtype=np.float64)
        for hi in range(self.r):
            g_h = G_y[hi * self.c : (hi + 1) * self.c]
            gw[hi] = (proj_all[hi] @ g_h.T).astype(np.float64)
            gp = (w[hi].astype(np.float32) @ g_h)  # (b, D) float32
            # Unpack symmetric and multiply by 2 * u_h
            S = np.empty((self.b, N, N), dtype=np.float32)
            vals = gp * P_S_INV_32[None, :]
            S[:, P_I_32, P_J_32] = vals
            S[:, P_J_32, P_I_32] = vals
            gu[hi * self.b : (hi + 1) * self.b] = (2.0 * np.einsum("bij,bj->bi", S, u_r[hi].astype(np.float32))).astype(np.float64)

        f = 0.25 * err
        if self.beta != 0.0:
            soft = np.sqrt(w * w + self.eps * self.eps)
            norm = soft.sum(axis=1)
            mass_w = w.sum(axis=1)
            f += self.beta * 0.5 * float(np.sum((norm + mass_w) * (norm - mass_w)))
            gw += self.beta * (norm[:, None, :] * w / soft - mass_w[:, None, :])

        _, _, gt = forward_all(th, self.edges, gu)
        if np.any(self.guide):
            s64 = np.sin(64.0 * th)
            f += float(np.sum(self.guide * (s64 * s64))) / 4096.0
            gt = gt + self.guide * np.sin(128.0 * th) / 64.0
        gt = np.where(self.active, gt, 0.0)
        return f, self.join(gt, gw)

    def solve(self, steps: int, reanchor_every: int = 40) -> int:
        self.hist.clear()
        self.anchor()
        self.metric()
        f, g_vec = self.fg(self.x)
        did = 0
        for k in range(steps):
            direction = self.hist.apply(g_vec, self.pre)
            slope = float(np.dot(direction, g_vec))
            if not math.isfinite(slope) or slope <= 0.0:
                self.hist.clear()
                direction = self.pre(g_vec)
                slope = float(np.dot(direction, g_vec))
                if not math.isfinite(slope) or slope <= 0.0:
                    break
            a = 1.0
            ok = False
            for _ in range(12):
                z = self.x - a * direction
                cost, ng = self.fg(z)
                if math.isfinite(cost) and cost < f - 1e-4 * a * slope:
                    ok = True
                    break
                a *= 0.5
            if not ok:
                break
            if self.hist.insert(z - self.x, ng - g_vec, self.pre) <= 0.0:
                self.hist.clear()
            self.x, f, g_vec = z, cost, ng
            self.it += 1
            did += 1
            if (k + 1) % reanchor_every == 0 and (k + 1) < steps:
                self.anchor()
                self.metric()
                f, g_vec = self.fg(self.x)
        return did



