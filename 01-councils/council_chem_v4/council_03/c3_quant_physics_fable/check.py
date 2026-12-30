# SPDX-License-Identifier: Apache-2.0
"""Chem Council 3, Seat 2 (quantization physics, Fable 5.2).

Dissects extra_quant = 14.0 mHa and the 12.52 vs 3.81 mHa continuous gap of the cold
#83 (11,127,37) FeMoCo state. CPU only, single thread, official dfthc_math kernels.

Stages (each writes work/stage_<name>.json; the receipt is assembled from them):
  A  inputs, hashes, exact packed evaluator, engine self-tests
  B  Bennett anatomy at the cold continuous state (exact row Hessians, edges, rows)
  C  realized-loss anatomy continuous -> #83 7-bit table (integrated gradients, ledger)
  D  discrete polish of the #83 table (row integer steps, exact W refits)
  E  continuous gap: spectral floor, PSD rotation test, fixed-frame ladder
  F  tree topologies against the quantized Hessian

Run (only way):  python -I -B ..\\guard.py check.py [stages]      e.g.  ... check.py ABC
"""
import hashlib
import heapq
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

T0 = time.monotonic()
HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
VER = ROOT / "data" / "official" / "verifiers" / "dfthcsos"
RUN83 = ROOT / "sota_strike" / "chem_astra_v7apex_rtx5050_allgreen"
C89 = ROOT / "sota_strike" / "chem_astra89_certify_v7apex_267m_allgreen" / "release" / "submission.npz"
CACHE = ROOT / "sota_strike" / "chem_v4_council" / "council_01" / "chair" / "femoco_ref_cache.npz"
COLD = RUN83 / "runs" / "D" / "probe" / "refined"
END83 = RUN83 / "runs" / "D" / "endgame" / "candidates" / "augmented4" / "candidate.npz"
SHL83 = RUN83 / "runs" / "D" / "lockR" / "candidates" / "SHL320" / "candidate.npz"
LEDGER = RUN83 / "runs" / "D" / "lockR" / "events.jsonl"
CONTLOG = RUN83 / "runs" / "D" / "continuous" / "events.jsonl"
SOTA = ROOT / "sota_strike"
OTHER_COLD = {"9_127_48_cold90": SOTA / "chem_astra_gpu90_r10_r9_leafcure" / "runs" / "C" / "continuous" / "phase5",
              "22_63_26_cold91_30k": SOTA / "chem_astra_gpu91_nonthrash_shape_cliff_scout" / "runs" / "22_63_26" / "s30000",
              "28_47_28_cold91_30k": SOTA / "chem_astra_gpu91_nonthrash_shape_cliff_scout" / "runs" / "28_47_28" / "s30000"}
TREES = {"refined": RUN83 / "runs" / "D" / "lockR" / "tree_edges.npy",
         "protected": RUN83 / "runs" / "D" / "lock" / "tree_edges.npy",
         "native": RUN83 / "runs" / "D" / "probe" / "native" / "edges.npy"}

N = 76
NA = N - 1
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
STEP = np.pi / 64
R, B, C = 11, 127, 37
NR = R * B
RC = R * C


def tlog(*a):
    print("[%7.1fs]" % (time.monotonic() - T0), *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def save_stage(name, data):
    data = dict(data)
    data["wall_s"] = round(time.monotonic() - T0, 1)
    (WORK / ("stage_%s.json" % name)).write_text(json.dumps(jsonable(data), indent=1), encoding="utf-8")
    tlog("stage", name, "saved")


def load_stage(name):
    p = WORK / ("stage_%s.json" % name)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


ref = load_mod("vq_reference", VER / "scoreinfra" / "reference.py")
dm = load_mod("vq_dfthc_math", VER / "scoreinfra" / "dfthc_math.py")

# =====================================================================================
# Reference tensor in isometric packed form (chair cache, built by the official loader)
# =====================================================================================
with np.load(CACHE, allow_pickle=False) as _d:
    assert str(_d["fcidump_sha256"]) == ref.FCIDUMP_SHA256
    M = np.array(_d["M_shifted"])
    H1_THC = np.array(_d["h1_thc"])
    S_FIX = np.array(_d["S"])
    BETA1 = float(_d["beta_1"])
    NELEC = int(_d["electrons"])
    ECORE = float(_d["ecore"])
    E_UPPER = float(_d["energy_upper"])
assert M.shape == (D, D) and NELEC == ref.ELECTRONS and E_UPPER == ref.UPPER_ENERGY
M2 = float(np.sum(M * M))
_M3 = None


def M3():
    """(pq|rs) with the second pair unpacked: (M z)[a] = sum_rs M3[a,r,s] Z_rs."""
    global _M3
    if _M3 is None:
        _M3 = np.empty((D, N, N))
        _M3[:, I, J] = M / SC
        _M3[:, J, I] = M / SC
    return _M3


def pack(h):
    return h[..., I, J] * SC


def unpack(z):
    h = np.empty(z.shape[:-1] + (N, N))
    h[..., I, J] = z / SC
    h[..., J, I] = z / SC
    return h


def proj(u):
    return u[..., I] * u[..., J] * SC


def angles(u, edges):
    v = u.copy()
    th = np.empty((len(v), NA))
    for k in reversed(range(NA)):
        a, b = edges[k]
        th[:, k] = np.arctan2(v[:, b], v[:, a])
        v[:, a] = np.hypot(v[:, b], v[:, a])
    return th


def splitmass(edges):
    m = np.eye(N)
    sub = np.empty((NA, N))
    for k in reversed(range(NA)):
        a, b = edges[k]
        m[a] += m[b]
        sub[k] = m[a]
    return sub


def decode(words, edges):
    u = dm.reconstruct_u_vectors(np.asarray(words, dtype=np.float64) / 64.0, edges)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def chart(th, edges):
    """Official Givens-tree map with exact first derivatives.

    Returns u (n,N), Jac (n,N,NA), p (n,NA) incoming amplitudes, dp (n,NA,NA) = dp_l/dtheta_k."""
    n = th.shape[0]
    V = np.zeros((n, N))
    V[:, 0] = 1.0
    DV = np.zeros((n, N, NA))
    pa = np.empty((n, NA))
    dp = np.zeros((n, NA, NA))
    c = np.cos(th)
    s = np.sin(th)
    for e in range(NA):
        a, b = edges[e]
        p = V[:, a].copy()
        d = DV[:, a, :].copy()
        pa[:, e] = p
        dp[:, e, :] = d
        V[:, a] = c[:, e] * p
        V[:, b] = s[:, e] * p
        DV[:, b, :] = s[:, e, None] * d
        DV[:, b, e] = c[:, e] * p
        DV[:, a, :] = c[:, e, None] * d
        DV[:, a, e] = -s[:, e] * p
    return V, DV, pa, dp


def chart_back(g, th, edges, pa, dp):
    """Gradient and curvature-correction matrix of h(theta) = g . u(theta)."""
    n = th.shape[0]
    c = np.cos(th)
    s = np.sin(th)
    G = g.copy()
    Gp = np.empty((n, NA))
    Gn = np.empty((n, NA))
    for e in reversed(range(NA)):
        a, b = edges[e]
        GA = G[:, a]
        GB = G[:, b]
        Gp[:, e] = -s[:, e] * GA + c[:, e] * GB
        Gn[:, e] = c[:, e] * GA + s[:, e] * GB
        G[:, a] = Gn[:, e]
    gth = pa * Gp
    Cm = dp * Gp[:, :, None]
    Cm = Cm + Cm.transpose(0, 2, 1)
    idx = np.arange(NA)
    Cm[:, idx, idx] -= pa * Gn
    return gth, Cm


# =====================================================================================
# Exact model: f = || Y^T Y - M ||_F^2 with Y[(rho,c)] = sum_b w[rho,b,c] pack(u u^T)
# =====================================================================================
class Model:
    def __init__(self, U, W):
        self.U = np.array(U, dtype=np.float64).reshape(-1, N)
        self.W = np.array(W, dtype=np.float64)
        self.R, self.B, self.C = self.W.shape
        self.refresh()

    def refresh(self):
        self.P = proj(self.U)
        self.Y = (self.W.transpose(0, 2, 1) @ self.P.reshape(self.R, self.B, D)).reshape(-1, D)
        self.X = unpack(self.Y)

    def f(self):
        E = self.Y.T @ self.Y
        E -= M
        return float(np.sum(E * E))

    def e_mHa(self):
        return 1e3 * math.sqrt(self.f())

    def grad(self):
        """f, df/dU (ambient, n x N), df/dW."""
        Y = self.Y
        K = Y @ Y.T
        YM = Y @ M
        f = float(np.sum(K * K) - 2.0 * np.sum(YM * Y) + M2)
        Gy = K @ Y - YM
        Cc = self.C
        gU = np.empty_like(self.U)
        gW = np.empty_like(self.W)
        for r in range(self.R):
            Gr = Gy[r * Cc:(r + 1) * Cc]
            sl = slice(r * self.B, (r + 1) * self.B)
            gP = 4.0 * (self.W[r] @ Gr)
            gU[sl] = 2.0 * np.einsum("npq,nq->np", unpack(gP), self.U[sl])
            gW[r] = 4.0 * (self.P[sl] @ Gr.T)
        return f, gU, gW

    def row(self, j, hess=True):
        r, b = divmod(j, self.B)
        w = self.W[r, b]
        s = float(w @ w)
        a = w @ self.Y[r * self.C:(r + 1) * self.C]
        Ea = self.Y.T @ (self.Y @ a) - M @ a
        u = self.U[j]
        Gam = unpack(4.0 * Ea)
        a2 = float(a @ a)
        info = dict(r=r, b=b, w=w, s=s, a=a, Ea=Ea, a2=a2, g=2.0 * (Gam @ u))
        if hess:
            Au = unpack(a) @ u
            Bm = self.X @ u
            Hm = M3() @ u
            Ku = np.einsum("p,spq->qs", u, unpack(Hm.T))
            info["Hu"] = (2.0 * Gam + 8.0 * a2 * (np.eye(N) + np.outer(u, u)) + 16.0 * np.outer(Au, Au)
                          + 16.0 * s * (Bm.T @ Bm - Ku))
        return info

    def delta(self, j, info, Unew):
        """Exact change of f when row j is replaced by each row of Unew (m, N)."""
        dl = proj(Unew) - self.P[j]
        Md = dl @ M
        Yd = dl @ self.Y.T
        dEd = np.einsum("ij,ij->i", Yd, Yd) - np.einsum("ij,ij->i", Md, dl)
        ad = dl @ info["a"]
        d2 = np.einsum("ij,ij->i", dl, dl)
        s = info["s"]
        return (4.0 * (dl @ info["Ea"]) + 2.0 * s * dEd + 2.0 * info["a2"] * d2 + 2.0 * ad * ad
                + s * s * d2 * d2 + 4.0 * s * ad * d2)

    def apply(self, j, info, unew):
        Cc = self.C
        r = info["r"]
        w = info["w"]
        pn = proj(unew)
        self.Y[r * Cc:(r + 1) * Cc] += np.outer(w, pn - self.P[j])
        self.X[r * Cc:(r + 1) * Cc] += w[:, None, None] * (np.outer(unew, unew) - np.outer(self.U[j], self.U[j]))
        self.U[j] = unew
        self.P[j] = pn


def official_metrics(words, w, H2_I, edges):
    """evaluate_dfthc_angle_words in exact packed form (official kernels, no N^4 tensors)."""
    w = np.asarray(w, dtype=np.float64)
    W_rho_c = np.asarray(H2_I, dtype=np.float64) - np.sum(w, axis=1)
    u_all = dm.reconstruct_u_vectors(np.asarray(words) / 64.0, edges)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    one_body, u_b_rho = dm.split_u_vectors(u_all, w)
    X = dm.reconstruct_x(u_b_rho, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1_prime = dm.build_h1_prime(H1_THC, S_FIX, BETA1, NELEC, W_rho_c, X)
    eig = np.linalg.eigvalsh(h1_prime)
    e1 = dm.h1_thc_reconstruction_error(one_body, H1_THC, S_FIX, BETA1, NELEC, W_rho_c, X)
    Xp = pack(X).reshape(-1, D)
    E = Xp.T @ Xp
    E -= M
    e2 = float(np.sqrt(np.sum(E * E)))
    lam_h1 = float(np.sum(np.abs(eig)))
    lam_h2 = dm.lambda_h2(w, W_rho_c)
    Lam = lam_h1 + lam_h2
    E_SOS = float(ECORE - NELEC * BETA1 - (lam_h1 - np.sum(eig)) - 0.5 * np.sum(W_rho_c ** 2))
    E_gap = float(E_UPPER - E_SOS)
    ok = 0.0 < E_gap <= 2.0 * Lam
    leff = float(np.sqrt(E_gap * (2.0 * Lam - E_gap))) if ok else float("nan")
    l1 = np.abs(w).sum(1)
    tr = w.sum(1)
    copy_tax = float(0.25 * np.sum((l1 + np.abs(H2_I)) ** 2 - (np.abs(tr) + np.abs(H2_I)) ** 2))
    return {"error_1_mHa": 1e3 * e1, "error_2_mHa": 1e3 * e2, "Lambda": Lam, "lambda_h2": lam_h2,
            "E_gap": E_gap, "lambda_eff": leff, "gap_in_domain": bool(ok), "copy_tax": copy_tax,
            "negative_weight_fraction": float((w < 0).mean())}


def load_table(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: np.array(d[k]) for k in d.files}


# =====================================================================================
# Exact weight refit for fixed rows, in the row Gram space
# =====================================================================================
class WFit:
    def __init__(self, U, shape=None):
        self.R, self.B, self.C = shape if shape is not None else (R, B, C)
        P = proj(U)
        self.G = (U @ U.T) ** 2
        NP = P @ (M @ P.T)
        Bb = self.B
        self.NPb = [NP[r * Bb:(r + 1) * Bb, r * Bb:(r + 1) * Bb].copy() for r in range(self.R)]

    def fg(self, x):
        Rr, Bb, Cc = self.R, self.B, self.C
        W = x.reshape(Rr, Bb, Cc)
        Wb = np.zeros((Rr * Bb, Rr * Cc))
        for r in range(Rr):
            Wb[r * Bb:(r + 1) * Bb, r * Cc:(r + 1) * Cc] = W[r]
        GW = self.G @ Wb
        K = Wb.T @ GW
        GWK = GW @ K
        f = float(np.sum(K * K)) + M2
        g = np.empty_like(W)
        for r in range(Rr):
            NW = self.NPb[r] @ W[r]
            f -= 2.0 * float(np.sum(NW * W[r]))
            g[r] = 4.0 * (GWK[r * Bb:(r + 1) * Bb, r * Cc:(r + 1) * Cc] - NW)
        return f, g.ravel()

    @staticmethod
    def tax(W, o=None, eps=0.0):
        """Copy tax in Lambda units: lambda_h2(w) minus its value with |w|_1 replaced by |sum w|."""
        l1 = np.sqrt(W * W + eps).sum(1)
        tr = W.sum(1)
        h = tr if o is None else o + tr
        ah = np.sqrt(h * h + eps) if o is not None else 0.0
        at = np.sqrt(tr * tr + eps)
        return float(0.25 * np.sum((l1 + ah) ** 2 - (at + ah) ** 2))

    def solve(self, W0, maxiter=400, nonneg=False, l1cap=None, mu=0.0, tau=0.0, o=None):
        """L-BFGS(-B) on the exact objective. nonneg: w >= 0. l1cap: reference weights whose
        per-column one-norms cap the new ones through mu * sum_c relu(|w_c|_1 - cap_c)^2.
        tau: price per unit of copy tax (smoothed absolute values, offsets o fixed)."""
        Rr, Bb, Cc = self.R, self.B, self.C
        eps = 1e-12
        cap = None if l1cap is None else np.sqrt(l1cap * l1cap + eps).sum(1)

        def fun(x):
            f, g = self.fg(x)
            W = x.reshape(Rr, Bb, Cc)
            if cap is not None and mu > 0.0:
                sa = np.sqrt(W * W + eps)
                ex = np.maximum(sa.sum(1) - cap, 0.0)
                f += mu * float(np.sum(ex * ex))
                g = g + (2.0 * mu * ex[:, None, :] * (W / sa)).ravel()
            if tau > 0.0:
                sa = np.sqrt(W * W + eps)
                l1 = sa.sum(1)
                tr = W.sum(1)
                at = np.sqrt(tr * tr + eps)
                if o is None:
                    T = 0.25 * np.sum(l1 * l1 - at * at)
                    dT = 0.5 * (l1[:, None, :] * (W / sa) - (at * (tr / at))[:, None, :])
                else:
                    h = o + tr
                    ah = np.sqrt(h * h + eps)
                    T = 0.25 * np.sum((l1 + ah) ** 2 - (at + ah) ** 2)
                    dT = 0.5 * ((l1 + ah)[:, None, :] * (W / sa + (h / ah)[:, None, :])
                                - ((at + ah) * (tr / at + h / ah))[:, None, :])
                f += tau * float(T)
                g = g + tau * dT.ravel()
            return 1e6 * f, 1e6 * g

        bounds = [(0.0, None)] * W0.size if nonneg else None
        x0 = np.maximum(W0, 0.0).ravel() if nonneg else W0.ravel().copy()
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.3), maxcor=20, ftol=1e-15, gtol=1e-10))
        return res.x.reshape(Rr, Bb, Cc), float(self.fg(res.x)[0]), int(res.nit)


# =====================================================================================
# Integer row step in the exact quadratic model of one row
# =====================================================================================
def icm(gs, Hs, z, zmax):
    """Greedy single and pair +-1 moves on q(z) = gs.z + z.Hs.z / 2; returns z, q."""
    z = z.copy()
    r = gs + Hs @ z
    q = float(gs @ z + 0.5 * z @ Hs @ z)
    hd = 0.5 * np.diag(Hs)
    for _ in range(400):
        up = r + hd
        dn = -r + hd
        up[z >= zmax] = np.inf
        dn[z <= -zmax] = np.inf
        ku = int(np.argmin(up))
        kd = int(np.argmin(dn))
        if min(up[ku], dn[kd]) < -1e-12:
            if up[ku] <= dn[kd]:
                z[ku] += 1
                q += up[ku]
                r += Hs[:, ku]
            else:
                z[kd] -= 1
                q += dn[kd]
                r -= Hs[:, kd]
            continue
        # best pair move
        best = (0.0, None)
        for d1, v1 in ((1, up), (-1, dn)):
            for d2, v2 in ((1, up), (-1, dn)):
                T = v1[:, None] + v2[None, :] + (d1 * d2) * Hs
                np.fill_diagonal(T, np.inf)
                kk = int(np.argmin(T))
                val = T.flat[kk]
                if val < best[0] - 1e-12:
                    best = (float(val), (kk // NA, d1, kk % NA, d2))
        if best[1] is None:
            break
        k1, d1, k2, d2 = best[1]
        z[k1] += d1
        z[k2] += d2
        r += d1 * Hs[:, k1] + d2 * Hs[:, k2]
        q += best[0]
    return z, q


def int_step(gth, Hth, zmax=2):
    gs = STEP * gth
    Hs = STEP * STEP * Hth
    z0 = np.zeros(NA)
    za, qa = icm(gs, Hs, z0, zmax)
    ev, vec = np.linalg.eigh(Hs)
    floor = 1e-3 * max(float(np.median(np.abs(ev))), 1e-30)
    zs = -(vec / np.maximum(ev, floor)) @ (vec.T @ gs)
    zb, qb = icm(gs, Hs, np.rint(np.clip(zs, -zmax, zmax)), zmax)
    return (za, qa) if qa <= qb else (zb, qb)


def polish_sweep(model, words, edges, rows, zmax=2, stats=None):
    """One Gauss-Seidel pass of exact row integer steps. words: (NR, NA) int array (modified)."""
    gain = 0.0
    acc = 0
    moved = 0
    for j in rows:
        for _ in range(3):
            info = model.row(j)
            th = words[j:j + 1].astype(np.float64) * STEP
            u, Jc, pa, dp = chart(th, edges)
            gth, Cm = chart_back(info["g"][None], th, edges, pa, dp)
            Hth = Jc[0].T @ info["Hu"] @ Jc[0] + Cm[0]
            z, q = int_step(gth[0], Hth, zmax)
            if not np.any(z):
                break
            cand = [z]
            nz = np.flatnonzero(z)
            if len(nz) > 1:
                gs = STEP * gth[0]
                hd = 0.5 * STEP * STEP * np.diag(Hth)
                single = np.minimum(gs + hd, -gs + hd)
                for k in np.argsort(single)[:4]:
                    zz = np.zeros(NA)
                    zz[k] = 1.0 if (gs[k] + hd[k]) <= (-gs[k] + hd[k]) else -1.0
                    cand.append(zz)
            wn = np.array([(words[j] + zz.astype(np.int64)) % 128 for zz in cand])
            un = decode(wn, edges)
            dfs = model.delta(j, info, un)
            k = int(np.argmin(dfs))
            if dfs[k] < -1e-13:
                model.apply(j, info, un[k])
                words[j] = wn[k]
                gain += float(dfs[k])
                acc += 1
                moved += int(np.count_nonzero(cand[k]))
            else:
                break
    if stats is not None:
        stats.append(dict(gain_Ha2=gain, accepted_rows=acc, moved_words=moved))
    return gain


# =====================================================================================
# Stage A: inputs, hashes, evaluator and engine self-tests
# =====================================================================================
def stage_A():
    out = {"inputs_sha256": {}}
    files = {"dfthc_math.py": VER / "scoreinfra" / "dfthc_math.py", "reference.py": VER / "scoreinfra" / "reference.py",
             "fixed_shifts": ref.PACKAGED_FIXED_SHIFTS, "chair_ref_cache": CACHE,
             "cold83_u": COLD / "u.npy", "cold83_w": COLD / "w.npy", "cold83_edges": COLD / "edges.npy",
             "endgame83_table": END83, "shl320_83_table": SHL83, "lockR_events": LEDGER, "continuous_events": CONTLOG,
             "certified89": C89, "tree_refined": TREES["refined"], "tree_protected": TREES["protected"],
             "tree_native": TREES["native"]}
    for k_, p_ in OTHER_COLD.items():
        files[k_ + "_u"] = p_ / "u.npy"
        files[k_ + "_w"] = p_ / "w.npy"
    files["o_gap_corrected83"] = RUN83 / "runs" / "D" / "continuous" / "gap_corrected" / "o.npy"
    files["cold83_B_u"] = RUN83 / "runs" / "B" / "continuous" / "phase5" / "u.npy"
    files["cold83_A_u"] = RUN83 / "runs" / "A" / "continuous" / "phase5" / "u.npy"
    for k, p in files.items():
        out["inputs_sha256"][k] = sha256(p)
    out["fcidump_sha256_in_cache"] = ref.FCIDUMP_SHA256
    assert out["inputs_sha256"]["fixed_shifts"] == ref.FIXED_SHIFTS_SHA256
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    edges = np.load(TREES["refined"])
    assert np.array_equal(edges, np.load(COLD / "edges.npy"))
    mc = Model(uc, wc)
    out["cold83"] = {"e_c_mHa": mc.e_mHa(), "min_weight": float(wc.min()), "negative_weight_fraction": float((wc < 0).mean())}
    tlog("cold e_c", out["cold83"])
    # angle chart reproduces the official decoder
    thc = angles(uc, edges)
    u2, Jc, pa, dp = chart(thc[:5], edges)
    out["chart_max_error_vs_rows"] = float(np.abs(u2 - uc[:5]).max())
    out["chart_vs_official_decoder"] = float(np.abs(u2 - dm.reconstruct_u_vectors(thc[:5] / np.pi, edges)).max())
    # exact row model against brute force, and angle-chart quadratic model against exact steps
    rng = np.random.default_rng(7)
    tests = []
    f0 = mc.f()
    for j in [3, 500, 1200]:
        info = mc.row(j)
        th = thc[j:j + 1]
        u, Jc, pa, dp = chart(th, edges)
        gth, Cm = chart_back(info["g"][None], th, edges, pa, dp)
        Hth = Jc[0].T @ info["Hu"] @ Jc[0] + Cm[0]
        ks = rng.choice(NA, 4, replace=False)
        for k in ks:
            for sgn in (1.0, -1.0):
                t2 = th.copy()
                t2[0, k] += sgn * STEP
                un = chart(t2, edges)[0]
                dfe = float(mc.delta(j, info, un)[0])
                dfm = float(sgn * STEP * gth[0, k] + 0.5 * STEP * STEP * Hth[k, k])
                tests.append((dfe, dfm))
        # brute force on one move
        t2 = th.copy()
        t2[0, ks[0]] += STEP
        t2[0, ks[1]] -= 2 * STEP
        un = chart(t2, edges)[0]
        dfe = float(mc.delta(j, info, un)[0])
        m2 = Model(mc.U, mc.W)
        m2.U[j] = un[0]
        m2.refresh()
        out.setdefault("delta_formula_abs_error_Ha2", []).append(abs((m2.f() - f0) - dfe))
        z = np.zeros(NA)
        z[ks[0]] = 1
        z[ks[1]] = -2
        dfm = float(STEP * gth[0] @ z + 0.5 * STEP * STEP * z @ Hth @ z)
        out.setdefault("pair_move_exact_vs_model_Ha2", []).append([dfe, dfm])
    tests = np.array(tests)
    out["single_tick_model_relative_error_max"] = float(np.max(np.abs(tests[:, 0] - tests[:, 1]) / np.maximum(np.abs(tests[:, 0]), 1e-30)))
    out["single_tick_model_relative_error_median"] = float(np.median(np.abs(tests[:, 0] - tests[:, 1]) / np.maximum(np.abs(tests[:, 0]), 1e-30)))
    # tables through the official kernels
    for name, path in (("endgame83", END83), ("shl320_83", SHL83), ("certified89", C89)):
        t = load_table(path)
        met = official_metrics(t["angle_words"], t["W"], t["H2_I"], t["tree_edges"])
        met["shape"] = list(t["W"].shape)
        out[name] = met
        tlog(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in met.items()})
    e_c = out["cold83"]["e_c_mHa"]
    e2 = out["endgame83"]["error_2_mHa"]
    out["extra_quant"] = {"e_c2_mHa2": e_c ** 2, "e_22_mHa2": e2 ** 2, "extra_mHa2": e2 ** 2 - e_c ** 2,
                          "extra_mHa": math.sqrt(e2 ** 2 - e_c ** 2), "headroom_to_20_mHa2": 400.0 - e2 ** 2}
    save_stage("A", out)


# =====================================================================================
# Stage B: Bennett anatomy at the cold continuous state
# =====================================================================================
def row_blocks(model, th, edges, keep_hu=False):
    """Exact per-row angle-chart gradient and Hessian blocks for every row."""
    n = model.U.shape[0]
    gth = np.empty((n, NA))
    Hth = np.empty((n, NA, NA))
    a2 = np.empty(n)
    gu = np.empty((n, N))
    Hu = np.empty((n, N, N)) if keep_hu else None
    for j0 in range(0, n, 127):
        sl = slice(j0, min(n, j0 + 127))
        u, Jc, pa, dp = chart(th[sl], edges)
        gg = np.empty((sl.stop - j0, N))
        for j in range(j0, sl.stop):
            info = model.row(j)
            gg[j - j0] = info["g"]
            a2[j] = info["a2"]
            Hth[j] = Jc[j - j0].T @ info["Hu"] @ Jc[j - j0]
            if keep_hu:
                Hu[j] = info["Hu"]
        gu[sl] = gg
        gt, Cm = chart_back(gg, th[sl], edges, pa, dp)
        gth[sl] = gt
        Hth[sl] += Cm
    return gth, Hth, a2, gu, Hu


def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2.0 * np.sum((np.arange(n) + 1) * x) / (n * np.sum(x))) - (n + 1.0) / n)


def share_top(x, frac):
    x = np.sort(np.asarray(x, dtype=np.float64))[::-1]
    k = max(1, int(round(frac * len(x))))
    return float(x[:k].sum() / x.sum())


def stage_B():
    out = {}
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    edges = np.load(TREES["refined"])
    mc = Model(uc, wc)
    f_c = mc.f()
    thc = angles(uc, edges)
    gth, Hth, a2, gu, Hu = row_blocks(mc, thc, edges, keep_hu=True)
    tlog("row blocks done")
    sub = splitmass(edges)
    mass = uc ** 2 @ sub.T                      # (n, NA) subtree mass m_jk
    idx = np.arange(NA)
    dH = Hth[:, idx, idx]
    iso = 8.0 * a2[:, None] * mass
    unit = 1e6 * STEP * STEP / 24.0              # E[H e^2 / 2] for e uniform in a step: Ha^2 curvature -> mHa^2
    ben = unit * dH
    out["continuous"] = {"f_c_mHa2": 1e6 * f_c, "e_c_mHa": 1e3 * math.sqrt(f_c),
                         "tangent_gradient_norm_Ha2_per_rad": float(np.linalg.norm(gth)),
                         "first_order_term_if_all_steps_half_mHa2": float(1e6 * 0.5 * STEP * np.abs(gth).sum())}
    tot = float(ben.sum())
    out["bennett_independent"] = {
        "total_mHa2": tot, "total_mHa": math.sqrt(tot),
        "isotropic_carrier_part_mHa2": float(unit * iso.sum()),
        "remainder_part_mHa2": float(tot - unit * iso.sum()),
        "negative_diagonal_entries": int((dH < 0).sum()),
    }
    # (a) edges
    per_edge = ben.sum(0)
    order = np.argsort(-per_edge)
    depth_of_edge = np.zeros(NA, dtype=int)
    nleaf = sub.sum(1)
    anc = (sub @ sub.T) >= (nleaf[None, :] - 0.5)       # anc[k,l]: subtree k contains subtree l
    for k in range(NA):
        depth_of_edge[k] = int(anc[:, k].sum() - 1)
    carrier = a2
    mean_mass = (carrier[:, None] * mass).sum(0) / carrier.sum()
    out["edges"] = {
        "per_edge_mHa2": per_edge, "edge_depth": depth_of_edge, "edge_leaves": nleaf.astype(int),
        "carrier_weighted_mass_per_edge": mean_mass,
        "top10_share": float(per_edge[order[:10]].sum() / tot), "top25_share": float(per_edge[order[:25]].sum() / tot),
        "bottom50_share": float(per_edge[order[25:]].sum() / tot), "top10_edges": order[:10],
        "share_by_depth": {str(d): float(per_edge[depth_of_edge == d].sum() / tot) for d in sorted(set(depth_of_edge.tolist()))},
        "gini_over_edges": gini(per_edge),
    }
    # (b) rows: depth (sum of subtree masses) versus carrier stiffness
    per_row = ben.sum(1)
    row_depth = mass.sum(1)
    lc = np.log(carrier)
    ld = np.log(row_depth)
    lr = np.log(per_row)
    out["rows"] = {
        "gini": gini(per_row), "top1pct_share": share_top(per_row, 0.01), "top5pct_share": share_top(per_row, 0.05),
        "top20pct_share": share_top(per_row, 0.20), "bottom50pct_share": 1.0 - share_top(per_row, 0.50),
        "carrier_a2": {"min": float(carrier.min()), "median": float(np.median(carrier)), "max": float(carrier.max()),
                       "gini": gini(carrier)},
        "row_depth_mass": {"min": float(row_depth.min()), "median": float(np.median(row_depth)), "max": float(row_depth.max()),
                           "carrier_weighted_mean": float((carrier * row_depth).sum() / carrier.sum())},
        "variance_of_log_loss_explained": {"carrier": float(np.var(lc) / np.var(lr)), "depth": float(np.var(ld) / np.var(lr)),
                                           "covariance_term": float(2 * np.cov(lc, ld)[0, 1] / np.var(lr))},
        "per_group_share": [float(per_row[r * B:(r + 1) * B].sum() / tot) for r in range(R)],
    }
    flat = np.sort(ben.ravel())[::-1]
    cs = np.cumsum(flat) / tot
    out["words"] = {"count": int(flat.size), "gini": gini(ben.ravel().clip(0)),
                    "words_for_50pct": int(np.searchsorted(cs, 0.5) + 1), "words_for_80pct": int(np.searchsorted(cs, 0.8) + 1),
                    "words_for_95pct": int(np.searchsorted(cs, 0.95) + 1),
                    "top1pct_share": float(cs[int(0.01 * flat.size)]), "top10pct_share": float(cs[int(0.10 * flat.size)])}
    # entropy / Huffman reference for the isotropic part: sum_k m_jk is a code length
    pooled = (carrier[:, None] * uc ** 2).sum(0)
    pooled = pooled / pooled.sum()
    ent = float(-(pooled * np.log2(pooled)).sum())
    row_ent = -(uc ** 2 * np.log2(np.maximum(uc ** 2, 1e-300))).sum(1)
    out["code_length"] = {"carrier_weighted_depth_refined_tree": float((carrier * row_depth).sum() / carrier.sum()),
                          "pooled_entropy_bits": ent,
                          "carrier_weighted_private_row_entropy_bits": float((carrier * row_ent).sum() / carrier.sum()),
                          "median_row_participation_ratio": float(np.median(1.0 / (uc ** 4).sum(1)))}
    # (c-ii) intra-row lattice: Babai pivot sums for three lock orders, sphere bound
    n = NA
    G_n = math.exp((2.0 / n) * math.lgamma(n / 2.0 + 1.0)) / ((n + 2.0) * math.pi)
    piv = {"stiff_first": 0.0, "soft_first": 0.0}
    sph = 0.0
    diag_reg = 0.0
    off_ratio = []
    for j in range(NR):
        H = 0.5 * (Hth[j] + Hth[j].T)
        ev, vec = np.linalg.eigh(H)
        floor = 1e-9 * ev[-1]
        evc = np.maximum(ev, floor)
        Hr = (vec * evc) @ vec.T
        d = np.diag(Hr)
        diag_reg += d.sum()
        o = np.argsort(-d)
        for name, lock in (("stiff_first", o), ("soft_first", o[::-1])):
            perm = lock[::-1]
            L = np.linalg.cholesky(Hr[np.ix_(perm, perm)])
            piv[name] += float(np.sum(np.diag(L) ** 2))
        sph += n * G_n * math.exp(np.sum(np.log(evc)) / n) * 12.0
        off_ratio.append(float(np.sqrt(max(np.sum(Hr * Hr) - np.sum(d * d), 0.0) / np.sum(d * d))))
    out["intra_row_lattice"] = {
        "independent_rounding_mHa2": float(unit * diag_reg),
        "babai_stiff_first_mHa2": float(unit * piv["stiff_first"]), "babai_soft_first_mHa2": float(unit * piv["soft_first"]),
        "sphere_bound_mHa2": float(unit * sph), "sphere_G_75": G_n,
        "median_offdiagonal_to_diagonal_norm": float(np.median(off_ratio)),
        "note": "other rows and W frozen; pivots = conditional curvatures when later-locked angles of the same row re-optimise",
    }
    # exact checks of the Bennett number: uniform dither (off grid) and the actual nearest rounding
    rng = np.random.default_rng(11)
    mcs = []
    for _ in range(3):
        m2 = Model(chart(thc + rng.uniform(-0.5, 0.5, thc.shape) * STEP, edges)[0], wc)
        mcs.append(1e6 * (m2.f() - f_c))
    out["bennett_independent"]["exact_uniform_dither_samples_mHa2"] = mcs
    wq = np.rint(thc / STEP).astype(np.int64) % 128
    uq = decode(wq, edges)
    mq = Model(uq, wc)
    f_near = mq.f()
    dth = (wq * STEP - thc + np.pi) % (2 * np.pi) - np.pi
    quad_rows = np.einsum("nk,nk->", gth, dth) + 0.5 * np.einsum("nk,nkl,nl->", dth, Hth, dth)
    out["nearest_rounding_fixed_W"] = {"e2_mHa": 1e3 * math.sqrt(f_near), "extra_mHa2": 1e6 * (f_near - f_c),
                                       "row_block_quadratic_model_mHa2": float(1e6 * quad_rows),
                                       "cross_row_terms_mHa2": float(1e6 * (f_near - f_c - quad_rows)),
                                       "rms_rounding_error_steps": float(np.sqrt(np.mean((dth / STEP) ** 2)))}
    tlog("nearest rounding", out["nearest_rounding_fixed_W"])
    wf = WFit(uq)
    Wn, f_refit, nit = wf.solve(wc, maxiter=500)
    out["nearest_rounding_W_refit_free"] = {"e2_mHa": 1e3 * math.sqrt(f_refit), "extra_mHa2": 1e6 * (f_refit - f_c),
                                            "iterations": nit}
    Wn2, f_refit2, nit2 = wf.solve(wc, maxiter=500, nonneg=True)
    out["nearest_rounding_W_refit_nonneg"] = {"e2_mHa": 1e3 * math.sqrt(f_refit2), "extra_mHa2": 1e6 * (f_refit2 - f_c),
                                              "iterations": nit2}
    tlog("W refit after nearest rounding", out["nearest_rounding_W_refit_free"], out["nearest_rounding_W_refit_nonneg"])
    np.savez(WORK / "anat_cold.npz", diagH=dH, mass=mass, a2=a2, gu=gu, Hu=Hu, thc=thc, wq_nearest=wq.astype(np.uint8),
             W_refit_free=Wn)
    save_stage("B", out)


# =====================================================================================
# Stage C: realized loss, continuous -> #83 7-bit table
# =====================================================================================
def gauss_legendre(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def relax(U0, W0, maxiter, nonneg=False):
    """Preconditioned L-BFGS-B on the exact objective over unit rows and weights.

    Variables are scaled by the block curvatures 8|a_j|^2 (rows) and 4 K_cc (weights)."""
    m = Model(U0, W0)
    Rr, Bb, Cc = m.R, m.B, m.C
    n = m.U.shape[0]
    K = m.Y @ m.Y.T
    a2 = np.empty(n)
    for r in range(Rr):
        Kr = K[r * Cc:(r + 1) * Cc, r * Cc:(r + 1) * Cc]
        a2[r * Bb:(r + 1) * Bb] = np.einsum("bc,cd,bd->b", m.W[r], Kr, m.W[r])
    sU = np.sqrt(8.0 * np.maximum(a2, 0.05 * np.median(a2)))[:, None]
    kd = np.diag(K)
    sW = np.sqrt(4.0 * np.maximum(kd, 1e-3 * kd.max())).reshape(Rr, 1, Cc)
    nU = n * N
    hist = []

    def fun(x):
        V = x[:nU].reshape(n, N) / sU
        nv = np.linalg.norm(V, axis=1, keepdims=True)
        m.U = V / nv
        m.W = x[nU:].reshape(Rr, Bb, Cc) / sW
        m.P = proj(m.U)
        m.Y = (m.W.transpose(0, 2, 1) @ m.P.reshape(Rr, Bb, D)).reshape(-1, D)
        f, gU, gW = m.grad()
        gV = (gU - m.U * np.einsum("ij,ij->i", m.U, gU)[:, None]) / nv
        hist.append(f)
        return 1e6 * f, 1e6 * np.concatenate([(gV / sU).ravel(), (gW / sW).ravel()])

    x0 = np.concatenate([(m.U * sU).ravel(), (m.W * sW).ravel()])
    bounds = None
    if nonneg == "floor":          # no weight may go below min(its start value, 0): same cone as the start
        lo = np.minimum(x0[nU:], 0.0)
        bounds = [(None, None)] * nU + [(float(v), None) for v in lo]
    elif nonneg:
        bounds = [(None, None)] * nU + [(0.0, None)] * (x0.size - nU)
        x0[nU:] = np.maximum(x0[nU:], 0.0)
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter), maxcor=30, ftol=1e-16, gtol=1e-12))
    fun(res.x)
    m.refresh()
    return m, hist


def integrated_gradients(U0, W0, U1, W1, edges, nq):
    """Exact attribution of f(U1,W1) - f(U0,W0) along the straight (renormalised) path.

    Row parts are split over the tree edges with the orthogonal Givens chart at each node."""
    ts, ws = gauss_legendre(nq)
    n = U0.shape[0]
    att_row = np.zeros(n)
    att_word = np.zeros((n, NA))
    att_W = 0.0
    prof = []
    dU = U1 - U0
    dW = W1 - W0
    m = Model(U0, W0)
    for tq, wgt in zip(ts, ws):
        v = U0 + tq * dU
        nv = np.linalg.norm(v, axis=1, keepdims=True)
        u = v / nv
        ud = (dU - u * np.einsum("ij,ij->i", u, dU)[:, None]) / nv
        m.U = u
        m.W = W0 + tq * dW
        m.P = proj(u)
        m.Y = (m.W.transpose(0, 2, 1) @ m.P.reshape(m.R, m.B, D)).reshape(-1, D)
        f, gU, gW = m.grad()
        prof.append([float(tq), 1e3 * math.sqrt(max(f, 0))])
        att_W += wgt * float(np.sum(gW * dW))
        att_row += wgt * np.einsum("ij,ij->i", gU, ud)
        th = angles(u, edges)
        for j0 in range(0, n, 254):
            sl = slice(j0, min(n, j0 + 254))
            Jc = chart(th[sl], edges)[1]
            nrm = np.einsum("nik,nik->nk", Jc, Jc)
            gk = np.einsum("ni,nik->nk", gU[sl], Jc)
            vk = np.einsum("ni,nik->nk", ud[sl], Jc)
            att_word[sl] += wgt * gk * vk / np.maximum(nrm, 1e-300)
    return att_row, att_word, att_W, prof


def edge_depths(edges):
    sub = splitmass(edges)
    nleaf = sub.sum(1)
    anc = (sub @ sub.T) >= (nleaf[None, :] - 0.5)
    return np.array([int(anc[:, k].sum() - 1) for k in range(NA)]), nleaf.astype(int)


def stage_C():
    out = {}
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    t = load_table(END83)
    edges = t["tree_edges"]
    wq = t["angle_words"][N:].astype(np.int64)
    uq = decode(wq, edges)
    Wq = t["W"]
    depth, nleaf = edge_depths(edges)
    f_c = Model(uc, wc).f()
    f_q = Model(uq, Wq).f()
    out["states"] = {"f_c_mHa2": 1e6 * f_c, "f_q_mHa2": 1e6 * f_q, "extra_mHa2": 1e6 * (f_q - f_c)}

    def displacement(ua, ub):
        ov = np.abs(np.einsum("ij,ij->i", ua, ub))
        ang = np.degrees(np.arccos(np.clip(ov, 0, 1)))
        return {"median_overlap": float(np.median(ov)), "fraction_overlap_above_0.99": float((ov > 0.99).mean()),
                "fraction_overlap_below_0.9": float((ov < 0.9).mean()), "median_angle_deg": float(np.median(ang)),
                "p90_angle_deg": float(np.percentile(ang, 90)), "max_angle_deg": float(ang.max()),
                "half_step_deg": float(np.degrees(STEP / 2))}

    # C1: the table is not a rounding of the cold state
    out["cold_vs_table"] = dict(displacement(uc, uq), relative_weight_change=float(np.linalg.norm(Wq - wc) / np.linalg.norm(wc)))
    sgn = np.sign(np.einsum("ij,ij->i", uc, uq))
    sgn[sgn == 0] = 1.0
    prof = []
    m = Model(uc, wc)
    for tq in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        v = uc * sgn[:, None] * (1 - tq) + tq * uq
        m.U = v / np.linalg.norm(v, axis=1, keepdims=True)
        m.W = (1 - tq) * wc + tq * Wq
        m.refresh()
        prof.append([tq, m.e_mHa()])
    out["cold_vs_table"]["straight_path_t_e_mHa"] = prof
    tlog("cold -> table path", prof)

    # C2: relax the 7-bit table (all angles continuous again; weights stay in the table's own cone)
    mR, hist = relax(uq, Wq, maxiter=480, nonneg="floor")
    f_R = mR.f()
    WR = mR.W.copy()
    sg = np.sign(np.einsum("ij,ij->i", mR.U, uq))
    sg[sg == 0] = 1.0
    uR = mR.U * sg[:, None]
    np.savez(WORK / "relaxed83.npz", U=uR, W=WR)
    hs = [1e3 * math.sqrt(h) for h in hist]
    out["relaxation_of_table"] = {
        "evaluations": len(hist), "e_start_mHa": hs[0], "e_relaxed_mHa": 1e3 * math.sqrt(f_R),
        "e_after_25_50_100_200_evals_mHa": [hs[min(k, len(hs) - 1)] for k in (25, 50, 100, 200)],
        "in_basin_quantization_mHa2": 1e6 * (f_q - f_R), "basin_offset_vs_cold_mHa2": 1e6 * (f_R - f_c),
        "relaxed_negative_weight_fraction": float((WR < 0).mean()), "relaxed_min_weight": float(WR.min()),
        "table_vs_relaxed": dict(displacement(uR, uq), relative_weight_change=float(np.linalg.norm(Wq - WR) / np.linalg.norm(WR))),
        "relaxed_vs_cold": displacement(uR, uc),
    }
    tlog("relaxation", {k: v for k, v in out["relaxation_of_table"].items() if not isinstance(v, dict)})

    # C3: exact row blocks at the relaxed state; uncompensated versus realised loss
    mR = Model(uR, WR)
    thR = angles(uR, edges)
    gthR, HthR, a2R, guR, HuR = row_blocks(mR, thR, edges, keep_hu=True)
    idx = np.arange(NA)
    dHR = HthR[:, idx, idx]
    del HthR
    du = uq - uR
    q_lin = np.einsum("ij,ij->i", guR, du)
    q_quad = 0.5 * np.einsum("ni,nij,nj->n", du, HuR, du)
    del HuR
    Jn = np.empty((NR, NA))            # displacement along each unit tangent, in radians of arc
    stepsw = np.empty((NR, NA))
    for j0 in range(0, NR, 254):
        sl = slice(j0, min(NR, j0 + 254))
        Jc = chart(thR[sl], edges)[1]
        nrm = np.sqrt(np.einsum("nik,nik->nk", Jc, Jc))
        pr = np.einsum("ni,nik->nk", du[sl], Jc)
        Jn[sl] = pr / np.maximum(nrm, 1e-300)
        stepsw[sl] = pr / np.maximum(nrm * nrm, 1e-300) / STEP
    unc_word = 4.0 * a2R[:, None] * Jn * Jn        # (1/2) 8|a|^2 (arc displacement)^2
    unc = float(unc_word.sum())
    out["uncompensated_vs_realised"] = {
        "row_block_linear_mHa2": 1e6 * float(q_lin.sum()), "row_block_quadratic_mHa2": 1e6 * float(q_quad.sum()),
        "isotropic_displacement_energy_mHa2": 1e6 * unc,
        "realised_mHa2": 1e6 * (f_q - f_R),
        "cancelled_by_other_rows_and_weights_mHa2": 1e6 * (f_q - f_R - float(q_lin.sum() + q_quad.sum())),
        "realised_over_row_block_sum": float((f_q - f_R) / (q_lin.sum() + q_quad.sum())),
        "bennett_uniform_expectation_mHa2": 1e6 * STEP * STEP / 24.0 * float(dHR.sum()),
    }
    tlog("uncompensated vs realised", out["uncompensated_vs_realised"])
    stiff = np.maximum(dHR, 0).ravel()
    o = np.argsort(-stiff)
    a = np.abs(stepsw.ravel())[o]
    uw = unc_word.ravel()[o]
    dec = {}
    cuts = [0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        seg = a[int(lo * a.size):int(hi * a.size)]
        dec["%g-%g" % (lo, hi)] = {"median_abs_steps": float(np.median(seg)), "rms_steps": float(np.sqrt(np.mean(seg ** 2))),
                                   "fraction_within_half_step": float((seg <= 0.5).mean()),
                                   "fraction_beyond_2_steps": float((seg > 2).mean()),
                                   "uncompensated_energy_share": float(uw[int(lo * a.size):int(hi * a.size)].sum() / unc)}
    out["word_displacement_by_stiffness_rank"] = dec
    ue = unc_word.sum(0)
    ur = unc_word.sum(1)
    oe = np.argsort(-ue)
    out["uncompensated_energy"] = {
        "by_depth_share": {str(d): float(ue[depth == d].sum() / unc) for d in sorted(set(depth.tolist()))},
        "edges_top10_share": float(ue[oe[:10]].sum() / unc), "edges_top25_share": float(ue[oe[:25]].sum() / unc),
        "edges_bottom50_share": float(ue[oe[25:]].sum() / unc),
        "rows_gini": gini(ur), "rows_top5pct_share": share_top(ur, 0.05), "rows_top20pct_share": share_top(ur, 0.20),
        "rows_bottom50pct_share": 1.0 - share_top(ur, 0.50),
        "per_group_share": [float(ur[r * B:(r + 1) * B].sum() / unc) for r in range(R)],
    }

    # C4: integrated gradients table <- relaxed state (short in-basin path, exact and complete)
    att_row, att_word, att_W, prof = integrated_gradients(uR, WR, uq, Wq, edges, 16)
    total = float(att_row.sum() + att_W)
    att_edge = att_word.sum(0)
    ig = {"quadrature_nodes": 16, "sum_mHa2": 1e6 * total, "exact_difference_mHa2": 1e6 * (f_q - f_R),
          "closure_error_mHa2": 1e6 * abs(total - (f_q - f_R)), "rows_part_mHa2": 1e6 * float(att_row.sum()),
          "weights_part_mHa2": 1e6 * att_W, "path_profile_t_e_mHa": prof,
          "path_monotone": bool(all(prof[i + 1][1] >= prof[i][1] - 1e-9 for i in range(len(prof) - 1)))}
    tot_rows = float(att_row.sum())
    ig["rows"] = {"negative_rows": int((att_row < 0).sum()), "negative_mass_mHa2": 1e6 * float(att_row[att_row < 0].sum()),
                  "gini_abs": gini(np.abs(att_row)), "top1pct_share": float(np.sort(att_row)[::-1][:14].sum() / tot_rows),
                  "top5pct_share": float(np.sort(att_row)[::-1][:70].sum() / tot_rows),
                  "top20pct_share": float(np.sort(att_row)[::-1][:279].sum() / tot_rows),
                  "bottom50pct_share": float(np.sort(att_row)[:698].sum() / tot_rows),
                  "per_group_mHa2": [1e6 * float(att_row[r * B:(r + 1) * B].sum()) for r in range(R)],
                  "correlation_with_carrier": float(np.corrcoef(att_row, a2R)[0, 1])}
    oe = np.argsort(-att_edge)
    ig["edges"] = {"per_edge_mHa2": 1e6 * att_edge, "edge_depth": depth, "edge_leaves": nleaf,
                   "top10_share": float(att_edge[oe[:10]].sum() / tot_rows), "top25_share": float(att_edge[oe[:25]].sum() / tot_rows),
                   "bottom50_share": float(att_edge[oe[25:]].sum() / tot_rows), "top10_edges": oe[:10],
                   "by_depth_mHa2": {str(d): 1e6 * float(att_edge[depth == d].sum()) for d in sorted(set(depth.tolist()))}}
    aw = att_word.ravel()[o]
    ig["cumulative_by_stiffness_rank_mHa2"] = {"top_%g" % hi: 1e6 * float(aw[:int(hi * aw.size)].sum())
                                               for hi in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)}
    out["integrated_gradients_table_from_relaxed"] = ig
    tlog("IG closure", ig["closure_error_mHa2"], "rows", ig["rows_part_mHa2"], "weights", ig["weights_part_mHa2"],
         "monotone", ig["path_monotone"])
    np.savez(WORK / "ig.npz", att_row=att_row, att_word=att_word, a2R=a2R, dHR=dHR, steps=stepsw)

    # C5: Astra's own SHL320 lock ledger on the same tree: loss versus number of locked words
    led = []
    rel2 = []
    with open(LEDGER, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("tag") == "wave" and d.get("phase") == "SHL320":
                led.append((int(d["wave"]), int(d["locked"]), float(d["fit_mHa"])))
            if d.get("tag") == "wave" and d.get("phase") == "relock2" and int(d["wave"]) <= 40:
                rel2.append([int(d["wave"]), int(d["locked"]), float(d["fit_mHa"])])
    out["astra_free_relaxation_of_SHL320_table"] = {
        "source": "runs/D/lockR/events.jsonl: 360 free steps, then relock2; fit_mHa in the first waves",
        "rows_wave_locked_fit": rel2,
        "lowest_fit_mHa": float(min(r[2] for r in rel2)) if rel2 else None,
    }
    led = np.array(sorted(led))
    base = 1e6 * f_c
    pick = [i for i in range(len(led)) if led[i, 0] in (1, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 320)]
    out["shl320_lock_ledger"] = {
        "source": "runs/D/lockR/events.jsonl (tag=wave, phase=SHL320), fit_mHa after re-optimising the free angles",
        "rows_wave_locked_fit_extra": [[int(led[i, 0]), int(led[i, 1]), float(led[i, 2]), float(led[i, 2] ** 2 - base)] for i in pick],
        "logged_waves": int(len(led)),
    }
    fin = float(led[-1, 2] ** 2 - base)
    for frac in (0.01, 0.03, 0.107, 0.32):
        k = min(int(np.searchsorted(led[:, 1], frac * NR * NA)), len(led) - 1)
        out["shl320_lock_ledger"]["share_of_final_extra_after_first_%g" % frac] = float((led[k, 2] ** 2 - base) / fin)
    save_stage("C", out)


# =====================================================================================
# Stage D: discrete polish of the #83 7-bit table
# =====================================================================================
def one_body_polish(words, w, H2_I, edges, sweeps=2):
    """Exact +-1 word moves on the 76 one-body rows only (two-body table untouched)."""
    w = np.asarray(w, dtype=np.float64)
    W_rho_c = np.asarray(H2_I, dtype=np.float64) - np.sum(w, axis=1)
    X = dm.reconstruct_x(decode(words[N:], edges).reshape(R, B, N), w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h = dm.build_h1_prime(H1_THC, S_FIX, BETA1, NELEC, W_rho_c, X)
    ev, vec = np.linalg.eigh(h)
    from scipy.optimize import linear_sum_assignment

    def e1(rows):
        i, j = linear_sum_assignment(-np.abs(rows @ vec))
        return float(np.linalg.norm((rows[i].T * ev[j]) @ rows[i] - h))

    q = words[:N].astype(np.int64).copy()
    rows = decode(q, edges)
    best = e1(rows)
    start = best
    for _ in range(sweeps):
        improved = False
        for r in range(N):
            for k in range(NA):
                for d in (1, -1):
                    q2 = q[r].copy()
                    q2[k] = (q2[k] + d) % 128
                    old = rows[r].copy()
                    rows[r] = decode(q2[None], edges)[0]
                    val = e1(rows)
                    if val < best - 1e-12:
                        best = val
                        q[r] = q2
                        improved = True
                    else:
                        rows[r] = old
        if not improved:
            break
    return q.astype(np.uint8), 1e3 * start, 1e3 * best


def stage_D():
    out = {}
    t = load_table(END83)
    edges = t["tree_edges"]
    words0 = t["angle_words"].astype(np.int64)
    W0 = t["W"]
    H2I = t["H2_I"]
    base = official_metrics(words0, W0, H2I, edges)
    out["baseline_endgame83"] = base
    e_c2 = load_stage("A")["cold83"]["e_c_mHa"] ** 2

    def summary(model):
        f = model.f()
        return {"e2_mHa": 1e3 * math.sqrt(f), "e2_sq_mHa2": 1e6 * f, "extra_quant_mHa": math.sqrt(max(1e6 * f - e_c2, 0.0)),
                "headroom_mHa2": 400.0 - 1e6 * f}

    # D0: local optimality of the published table under single +-1 moves (exact row blocks)
    m = Model(decode(words0[N:], edges), W0)
    wq = words0[N:].copy()
    th = wq.astype(np.float64) * STEP
    gth, Hth, a2, gu, _ = row_blocks(m, th, edges)
    idx = np.arange(NA)
    dH = Hth[:, idx, idx]
    gain1 = np.minimum(STEP * gth + 0.5 * STEP * STEP * dH, -STEP * gth + 0.5 * STEP * STEP * dH)
    rel = np.zeros(NR)
    for j in range(NR):
        H = 0.5 * (Hth[j] + Hth[j].T)
        ev, vec = np.linalg.eigh(H)
        evc = np.maximum(ev, 1e-6 * ev[-1])
        gg = vec.T @ gth[j]
        rel[j] = 0.5 * float(np.sum(gg * gg / evc))
    out["tension_at_endgame83"] = {
        "improving_single_moves_in_model": int((gain1 < -1e-13).sum()),
        "model_gain_if_all_applied_independently_mHa2": 1e6 * float(-gain1[gain1 < 0].sum()),
        "row_release_gain_sum_mHa2": 1e6 * float(rel.sum()),
        "row_release_gain_gini": gini(rel), "row_release_top5pct_share": share_top(rel, 0.05),
        "note": "row release = quadratic-model gain if one row's 75 angles became continuous, all else frozen (not additive)",
    }
    tlog("tension", out["tension_at_endgame83"])
    del Hth

    # D1: free weight refit alone
    wf = WFit(m.U)
    W1, f1, nit = wf.solve(W0, maxiter=600)
    out["W_refit_free_only"] = {"e2_mHa": 1e3 * math.sqrt(f1), "iterations": nit,
                                "metrics": official_metrics(words0, W1, H2I + (W1 - W0).sum(1), edges)}
    l1cap = np.abs(W0).sum(1)
    W1c, f1c, nitc = wf.solve(W0, maxiter=600, l1cap=W0, mu=1.0)
    out["W_refit_l1_capped_only"] = {"e2_mHa": 1e3 * math.sqrt(f1c), "iterations": nitc,
                                     "max_l1_excess": float(np.max(np.abs(W1c).sum(1) - l1cap)),
                                     "metrics": official_metrics(words0, W1c, H2I + (W1c - W0).sum(1), edges)}
    tlog("W refit only: free", out["W_refit_free_only"]["e2_mHa"], "capped", out["W_refit_l1_capped_only"]["e2_mHa"])
    del wf

    # D2: angle-only polish, weights frozen (LCU norm of the two-body part exactly unchanged)
    rows = np.argsort(-rel)
    traj = [summary(m)]
    stats = []
    for sweep in range(6):
        g = polish_sweep(m, wq, edges, rows, zmax=2, stats=stats)
        m.refresh()
        traj.append(summary(m))
        tlog("fixed-W sweep", sweep, stats[-1], traj[-1])
        if -g < 2e-9:
            break
    words_a = words0.copy()
    words_a[N:] = wq
    out["polish_fixed_W"] = {"trajectory": traj, "sweeps": stats,
                             "changed_words": int((wq != words0[N:]).sum()),
                             "max_word_shift": int(np.max(np.abs(((wq - words0[N:] + 64) % 128) - 64))),
                             "metrics_same_one_body": official_metrics(words_a, W0, H2I, edges)}
    q1, e1a, e1b = one_body_polish(words_a, W0, H2I, edges)
    words_a2 = words_a.copy()
    words_a2[:N] = q1
    out["polish_fixed_W"]["one_body_repair"] = {"e1_before_mHa": e1a, "e1_after_mHa": e1b}
    out["polish_fixed_W"]["metrics_after_one_body_repair"] = official_metrics(words_a2, W0, H2I, edges)
    np.savez(WORK / "polished_fixedW.npz", brot=np.int64(7), tree_edges=edges, angle_words=words_a2.astype(np.uint8),
             U=decode(wq, edges).reshape(R, B, N), W=W0, H2_I=H2I, H1_I=t["H1_I"], Hsym_lower=t["Hsym_lower"])
    tlog("fixed-W polish", out["polish_fixed_W"]["metrics_after_one_body_repair"])

    # D3: alternate one-norm-capped weight refits and angle sweeps
    Wk = W0.copy()
    traj3 = [summary(m)]
    for rnd in range(3):
        wf = WFit(m.U)
        Wk, fk, nit = wf.solve(Wk, maxiter=400, l1cap=W0, mu=1.0)
        del wf
        m.W = Wk
        m.refresh()
        traj3.append(dict(summary(m), step="W_refit_l1_capped"))
        for sweep in range(2):
            g = polish_sweep(m, wq, edges, rows, zmax=2, stats=stats)
            m.refresh()
        traj3.append(dict(summary(m), step="angle_sweeps"))
        tlog("alternating round", rnd, traj3[-1])
    words_b = words0.copy()
    words_b[N:] = wq
    H2Ib = H2I + (Wk - W0).sum(1)             # keeps every identity offset W_rho_c unchanged
    q1, e1a, e1b = one_body_polish(words_b, Wk, H2Ib, edges)
    words_b[:N] = q1
    out["polish_alternating_l1_capped"] = {"trajectory": traj3, "changed_words": int((wq != words0[N:]).sum()),
                                           "one_body_repair": {"e1_before_mHa": e1a, "e1_after_mHa": e1b},
                                           "metrics": official_metrics(words_b, Wk, H2Ib, edges)}
    np.savez(WORK / "polished_alternating.npz", brot=np.int64(7), tree_edges=edges, angle_words=words_b.astype(np.uint8),
             U=decode(wq, edges).reshape(R, B, N), W=Wk, H2_I=H2Ib, H1_I=t["H1_I"], Hsym_lower=t["Hsym_lower"])
    tlog("alternating polish", out["polish_alternating_l1_capped"]["metrics"])

    # D4: upper bound of what weights alone can still give on the final words (free signed refit)
    wf = WFit(m.U)
    Wf, ff, nit = wf.solve(Wk, maxiter=600)
    out["final_words_free_W_refit"] = {"e2_mHa": 1e3 * math.sqrt(ff),
                                       "metrics": official_metrics(words_b, Wf, H2Ib + (Wf - Wk).sum(1), edges)}
    save_stage("D", out)


# =====================================================================================
# Stage E: anatomy of the continuous gap 12.52 vs 3.81 mHa
# =====================================================================================
def clip_psd(X):
    ev, vec = np.linalg.eigh(X)
    return (vec * np.maximum(ev, 0.0)[..., None, :]) @ np.swapaxes(vec, -1, -2), ev


def frame_ladder(U, W, shape, nonneg_iter=500, pareto=None, o=None):
    """Exact optima of the weights for FIXED rows U (n, N), from the loosest to the tightest model.

    row floor      : free PSD core over all rows (ordinary THC)
    block full     : block-diagonal core, one free PSD B x B block per group
    rank C signed  : each block PSD of rank <= C (signed weights, any copy tax)
    nonneg         : w >= 0 (PSD copies, zero copy tax)"""
    Rr, Bb, Cc = shape
    n = Rr * Bb
    P = proj(U)
    res = {"shape": list(shape), "rows": n}
    Qa = np.linalg.qr(P.T)[0]
    comp = Qa.T @ (M @ Qa)
    ev = np.linalg.eigvalsh(comp)
    res["e_row_floor_mHa"] = 1e3 * math.sqrt(max(M2 - float(np.sum(ev[ev > 0] ** 2)), 0.0))
    del Qa, comp
    Qg, Rg, Ag = [], [], []
    for g in range(Rr):
        q, rr = np.linalg.qr(P[g * Bb:(g + 1) * Bb].T)
        Qg.append(q)
        Rg.append(rr)
        Ag.append(q.T @ (M @ q))
    O = [[Qg[g].T @ Qg[h] for h in range(Rr)] for g in range(Rr)]

    def objective(Z):
        F = M2
        for g in range(Rr):
            F -= 2.0 * float(np.sum(Z[g] * Ag[g]))
            for h in range(Rr):
                F += float(np.sum((O[g][h] @ Z[h] @ O[g][h].T) * Z[g]))
        return F

    def bcd(rank, Z, sweeps=250):
        Z = [z.copy() for z in Z]
        last = objective(Z)
        for s in range(sweeps):
            for g in range(Rr):
                T = Ag[g].copy()
                for h in range(Rr):
                    if h != g:
                        T -= O[g][h] @ Z[h] @ O[g][h].T
                e, v = np.linalg.eigh(0.5 * (T + T.T))
                e = np.maximum(e, 0.0)
                if rank < Bb:
                    e[:Bb - rank] = 0.0
                Z[g] = (v * e) @ v.T
            F = objective(Z)
            if last - F < 1e-13:
                break
            last = F
        return Z, F, s + 1

    Zw = [Rg[g] @ W[g] @ W[g].T @ Rg[g].T for g in range(Rr)]
    res["e_given_weights_mHa"] = 1e3 * math.sqrt(max(objective(Zw), 0.0))
    Zf, Ff, sf = bcd(Bb, Zw)
    res["e_block_full_mHa"] = 1e3 * math.sqrt(max(Ff, 0.0))
    Zc, Fc, sc = bcd(Cc, Zw)
    res["e_rankC_signed_mHa"] = 1e3 * math.sqrt(max(Fc, 0.0))
    res["bcd_sweeps"] = [sf, sc]
    Wsig = np.empty_like(W)
    for g in range(Rr):
        e, v = np.linalg.eigh(Zc[g])
        Wsig[g] = np.linalg.solve(Rg[g], v[:, -Cc:] * np.sqrt(np.maximum(e[-Cc:], 0.0)))
    res["signed_solution_copy_tax_h0_unrotated"] = WFit.tax(Wsig)
    Qg = None
    O = None
    wf = WFit(U, shape)
    Wn, fn, nit = wf.solve(W, maxiter=nonneg_iter, nonneg=True)
    res["e_nonneg_mHa"] = 1e3 * math.sqrt(max(fn, 0.0))
    res["nonneg_iterations"] = nit
    res["psd_cone_cost_mHa2"] = res["e_nonneg_mHa"] ** 2 - res["e_rankC_signed_mHa"] ** 2
    if pareto:
        pts = []
        Wk = Wn
        for tau in pareto:
            Wk, fk, nit = wf.solve(Wk, maxiter=350, tau=tau, o=o)
            pts.append({"tau": tau, "e_mHa": 1e3 * math.sqrt(max(fk, 0.0)), "copy_tax_Lambda_units": WFit.tax(Wk, o),
                        "copy_tax_h0": WFit.tax(Wk), "negative_weight_fraction": float((Wk < 0).mean()), "iterations": nit})
            tlog("   pareto", pts[-1])
        res["copy_tax_pareto_fixed_frames"] = pts
    return res


def stage_E():
    out = {}
    lam, V = np.linalg.eigh(M)
    lam = lam[::-1].copy()
    V = V[:, ::-1].copy()
    tail = np.sqrt(np.cumsum((lam ** 2)[::-1])[::-1])       # tail[r] = norm of eigenvalues r..
    out["spectrum"] = {"top8": lam[:8], "negative_eigenvalues": int((lam < -1e-9).sum()), "min_eigenvalue": float(lam[-1]),
                       "norm_M": math.sqrt(M2),
                       "floor_mHa_by_rank": {str(r): 1e3 * float(tail[r]) for r in (290, 333, 370, 387, 405, 407, 430, 462, 1143, 1397)}}
    r = RC
    Vr = unpack(np.ascontiguousarray(V[:, :r].T))
    evs = np.linalg.eigvalsh(Vr)
    nuc = np.abs(evs).sum(1)
    tr = evs.sum(1)
    purity = np.abs(tr) / nuc
    out["eigenmatrices_top407"] = {
        "purity_median": float(np.median(purity)), "purity_max": float(purity.max()),
        "count_purity_above_0.5": int((purity > 0.5).sum()), "count_purity_above_0.9": int((purity > 0.9).sum()),
        "count_definite": int(((evs.min(1) >= -1e-12) | (evs.max(1) <= 1e-12)).sum()),
        "V0": {"eigenvalue": float(lam[0]), "purity": float(purity[0]), "min_eig": float(evs[0].min()), "max_eig": float(evs[0].max()),
               "nuclear_norm_of_sqrt_lambda_V0": float(math.sqrt(lam[0]) * nuc[0]),
               "participation_ratio": float(np.sum(evs[0] ** 2) ** 2 / np.sum(evs[0] ** 4))},
        "most_pure_index": int(np.argmax(purity)),
    }
    B0 = np.sqrt(lam[:r])[:, None] * V[:, :r].T
    ivec = pack(np.eye(N))
    inv_tr = float(np.sum((B0 @ ivec) ** 2))
    raw_nuc = float(np.sum(lam[:r] * nuc ** 2))
    out["rotation_invariants_rank407"] = {
        "quarter_sum_trace_squared": inv_tr / 4.0, "quarter_sum_nuclear_squared_eigen_factor": raw_nuc / 4.0,
        "copy_tax_of_eigen_factor": (raw_nuc - inv_tr) / 4.0,
        "note": "sum_j (tr X_j)^2 = (I|M_r|I) for every rotation O; sum_j |X_j|_*^2 >= it, equal iff every copy is semidefinite",
    }
    del Vr

    # E2a: rigorous certificate. If a^T Q b < 0 for PSD A, B then Q has no factorisation with PSD copies and
    # every PSD-copy model is at least -a^T Q b / sqrt((1 + (a.b)^2) / 2) away from Q in Frobenius norm.
    def certificate(apply, starts, iters):
        best = {"bound_mHa": 0.0}
        for b in starts:
            a = None
            for _ in range(iters):
                A = clip_psd(unpack(-apply(b)))[0]
                na = float(np.linalg.norm(A))
                if na < 1e-14:
                    a = None
                    break
                a = pack(A) / na
                Bm = clip_psd(unpack(-apply(a)))[0]
                nb = float(np.linalg.norm(Bm))
                if nb < 1e-14:
                    a = None
                    break
                bn = pack(Bm) / nb
                done = float(np.linalg.norm(bn - b)) < 1e-9
                b = bn
                if done:
                    break
            if a is None:
                continue
            val = float(a @ apply(b))
            bound = -val / math.sqrt(0.5 * (1.0 + float(a @ b) ** 2))
            if 1e3 * bound > best["bound_mHa"]:
                ea = np.linalg.eigvalsh(unpack(a))
                eb = np.linalg.eigvalsh(unpack(b))
                best = {"bound_mHa": 1e3 * bound, "bilinear_value_Ha": val, "overlap_a_b": float(a @ b),
                        "rank_A": int((ea > 1e-8).sum()), "rank_B": int((eb > 1e-8).sum())}
        return best

    rng = np.random.default_rng(5)
    starts = [pack(np.outer(np.eye(N)[p], np.eye(N)[p])) for p in range(N)]
    for _ in range(12):
        z = rng.standard_normal((N, 3))
        A = z @ z.T
        starts.append(pack(A) / np.linalg.norm(A))
    dblock = M[np.ix_(np.flatnonzero(I == J), np.flatnonzero(I == J))]
    out["psd_copy_certificate"] = {
        "min_density_density_entry_of_M_Ha": float(dblock.min()), "negative_density_density_entries": int((dblock < 0).sum()),
        "full_M": certificate(lambda x: M @ x, starts, 40),
        "rank407_truncation": certificate(lambda x: B0.T @ (B0 @ x), starts, 40),
    }
    tlog("certificate", out["psd_copy_certificate"])

    # E2b: constructive. Alternating projections between {O B0 : O orthogonal} (all exact factors of the
    # rank-407 optimum) and the cone of PSD copies; then a Burer-Monteiro fit with every copy PSD.
    def psd_rows(Y):
        X = unpack(Y)
        s = np.sign(np.trace(X, axis1=1, axis2=2))
        s[s == 0] = 1.0
        Xc, ev = clip_psd(X * s[:, None, None])
        tax = float(0.25 * np.sum(np.abs(ev).sum(1) ** 2 - ev.sum(1) ** 2))
        return pack(Xc), float(np.sum(np.minimum(ev, 0.0) ** 2)), s, tax, int((ev.min(1) > -1e-9).sum())

    Y = B0.copy()
    hist = []
    for it in range(301):
        Yp, neg, s, tax, npsd = psd_rows(Y)
        if it % 50 == 0:
            hist.append({"iteration": it, "negative_mass_Ha2": neg, "copy_tax": tax, "copies_psd": npsd})
        if it < 300:
            Uo, sv, Vt = np.linalg.svd(Yp @ B0.T)
            Y = (Uo @ Vt) @ B0
    out["rotation_to_psd_copies"] = {
        "history": hist, "e_c_of_every_rotated_factor_mHa": 1e3 * float(tail[r]),
        "negative_mass_decay_last_100": float(hist[-1]["negative_mass_Ha2"] / hist[-3]["negative_mass_Ha2"]),
        "note": "every iterate is an exact factor of the rank-407 optimum (same error); only the copy tax changes",
    }
    tlog("rotation", hist[0], hist[-1])
    Xp = unpack(Yp)
    ev, vec = np.linalg.eigh(Xp)
    L0 = vec * np.sqrt(np.maximum(ev, 0.0))[:, None, :] + 1e-5 * np.random.default_rng(3).standard_normal((r, N, N))
    del V, Y, Yp, Xp, vec
    global _M3
    _M3 = None

    def bm(x):
        L = x.reshape(r, N, N)
        Yb = pack(L @ L.transpose(0, 2, 1))
        K = Yb @ Yb.T
        YM = Yb @ M
        f = float(np.sum(K * K) - 2.0 * np.sum(YM * Yb) + M2)
        g = 2.0 * (unpack(4.0 * (K @ Yb - YM)) @ L)
        return 1e6 * f, 1e6 * g.ravel()

    f0 = bm(L0.ravel())[0]
    resb = minimize(bm, L0.ravel(), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=220, maxfun=270, maxcor=5, ftol=1e-15, gtol=1e-10))
    out["psd_rank407_unstructured"] = {
        "e_start_mHa": math.sqrt(max(f0, 0.0)), "e_final_mHa": math.sqrt(max(float(resb.fun), 0.0)),
        "iterations": int(resb.nit), "unconstrained_floor_mHa": 1e3 * float(tail[r]),
        "note": "407 free PSD copies X_j = L_j L_j^T (no B structure); an upper bound of the PSD-copy floor at rank 407",
    }
    tlog("PSD rank-407 unstructured", out["psd_rank407_unstructured"])
    del B0, L0, resb

    # E3: fixed-frame ladder on the cold frames of the three shapes trained in #83
    lad = {}
    oD = np.load(RUN83 / "runs" / "D" / "continuous" / "gap_corrected" / "o.npy")
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    lad["11_127_37_cold83"] = frame_ladder(uc, wc, (11, 127, 37), pareto=[1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 0.0], o=oD)
    tlog("ladder 11/127/37", {k: v for k, v in lad["11_127_37_cold83"].items() if not isinstance(v, list)})
    for name, run in (("10_127_43_cold83", "B"), ("11_127_42_cold83", "A")):
        p = RUN83 / "runs" / run / "continuous" / "phase5"
        u = np.load(p / "u.npy")
        w = np.load(p / "w.npy")
        lad[name] = frame_ladder(u, w, w.shape, nonneg_iter=300)
        tlog("ladder", name, lad[name])
    # genuinely trained cold frames of smaller-R and smaller-B shapes (later cold runs, read only)
    for name, path in OTHER_COLD.items():
        u = np.load(path / "u.npy")
        w = np.load(path / "w.npy")
        tie = np.load(path / "tie.npy")
        lad[name] = frame_ladder(u[tie.ravel()], w, w.shape, nonneg_iter=300)
        tlog("ladder", name, lad[name])
    out["fixed_frame_ladder"] = lad

    # E4: does the cold state still move? Same budget, PSD cone versus signed weights
    cont = {}
    for mode, nonneg in (("nonneg", True), ("signed", False)):
        mm, hist = relax(uc, wc, maxiter=140, nonneg=nonneg)
        hs = [1e3 * math.sqrt(h) for h in hist]
        cont[mode] = {"evaluations": len(hs), "e_start_mHa": hs[0], "e_end_mHa": mm.e_mHa(),
                      "e_at_40_80_120_evals_mHa": [hs[min(k, len(hs) - 1)] for k in (40, 80, 120)],
                      "copy_tax_h0": WFit.tax(mm.W), "copy_tax_Lambda_units": WFit.tax(mm.W, oD),
                      "negative_weight_fraction": float((mm.W < 0).mean())}
        tlog("continuation", mode, cont[mode])
    out["continuation_from_cold_state"] = cont

    # E5: the tail of Astra's own training log (pure objective phase 5)
    pts = []
    with open(CONTLOG, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("phase") == "tangent" and "step" in d and "e_raw_mHa" in d and d["step"] >= 46000:
                pts.append((d["step"], d["e_raw_mHa"]))
    pts = np.array(pts)
    fits = {}
    for pw in (0.5, 1.0, 2.0):
        A_ = np.c_[np.ones(len(pts)), pts[:, 0] ** (-pw)]
        coef = np.linalg.lstsq(A_, pts[:, 1], rcond=None)[0]
        fits["power_%g" % pw] = {"e_inf_mHa": float(coef[0]),
                                 "rms_residual_mHa": float(np.sqrt(np.mean((A_ @ coef - pts[:, 1]) ** 2))),
                                 "predicted_e_at_2x_steps_mHa": float(coef[0] + coef[1] * 124000.0 ** (-pw)),
                                 "predicted_e_at_4x_steps_mHa": float(coef[0] + coef[1] * 248000.0 ** (-pw))}
    out["training_log_tail"] = {"points": len(pts), "first": pts[0], "last": pts[-1],
                                "slope_last_5000_steps_mHa_per_1000": float((pts[-1, 1] - pts[-6, 1]) / (pts[-1, 0] - pts[-6, 0]) * 1000),
                                "fits_e_inf_plus_c_step_power": fits,
                                "note": "extrapolations of Astra's logged e_raw (62,000-step run); they are projections, not measurements"}
    save_stage("E", out)


# =====================================================================================
# Stage F: tree topology against the quantized Hessian
# =====================================================================================
def tree_edges_from(node):
    """Nested tuples (binary tree over leaves 0..N-1) -> official (parent, child) edge list."""
    out = []

    def visit(nd, depth):
        if not isinstance(nd, tuple):
            return int(nd)
        a, b = sorted([visit(nd[0], depth + 1), visit(nd[1], depth + 1)])
        out.append((depth, a, b))
        return a

    assert visit(node, 0) == 0
    return np.array(sorted(out), dtype=np.int64)[:, 1:].copy()


def huffman(weights):
    heap = [(float(w), i, i) for i, w in enumerate(weights)]
    heapq.heapify(heap)
    cnt = len(weights)
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, cnt, (n1, n2)))
        cnt += 1
    return heap[0][2]


def balanced(order):
    if len(order) == 1:
        return int(order[0])
    h = len(order) // 2
    return (balanced(order[:h]), balanced(order[h:]))


def caterpillar(order):
    node = int(order[-1])
    for x in order[-2::-1]:
        node = (int(x), node)
    return node


def price(h):
    return h / (1.0 + (h / 2.6e-8) ** 0.385)


def carrier_of(U, W):
    m = Model(U, W)
    K = m.Y @ m.Y.T
    Rr, Bb, Cc = W.shape
    return np.concatenate([np.einsum("bc,cd,bd->b", W[r], K[r * Cc:(r + 1) * Cc, r * Cc:(r + 1) * Cc], W[r]) for r in range(Rr)])


def tree_metrics(U, a2, T):
    th = angles(U, T)
    assert np.abs(chart(th[:3], T)[0] - U[:3]).max() < 1e-10
    sub = splitmass(T)
    mass = U ** 2 @ sub.T
    h = 4.0 * a2[:, None] * mass                      # loss = h * dtheta^2 (Astra's stiffness)
    d = th / STEP - np.rint(th / STEP)
    unit = 1e6 * STEP * STEP / 12.0
    dep, nleaf = edge_depths(T)
    leafdepth = sub.sum(0)
    return {"bennett_mHa2": unit * float(h.sum()), "price_law_mHa2": unit * float(price(h).sum()),
            "price_law_grid_aligned_mHa2": unit * float((price(h) * 12.0 * d * d).sum()),
            "bennett_grid_aligned_mHa2": unit * float((h * 12.0 * d * d).sum()),
            "carrier_weighted_depth": float((a2[:, None] * mass).sum() / a2.sum()),
            "max_leaf_depth": int(leafdepth.max()), "mean_leaf_depth": float(leafdepth.mean())}


def stage_F():
    out = {}
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    a2 = carrier_of(uc, wc)
    trees = {k: np.load(p) for k, p in TREES.items()}
    # calibration: each measured tree on its own polished cold state (Astra's probe states)
    cal = {}
    probe = json.loads((RUN83 / "runs" / "D" / "probe" / "report.json").read_text(encoding="utf-8"))
    measured64 = {t_["method"]: t_["extra_mHa"] ** 2 for t_ in probe["trials"]}
    lockrep = {"protected": json.loads((RUN83 / "runs" / "D" / "lock" / "report.json").read_text(encoding="utf-8")),
               "refined": json.loads((RUN83 / "runs" / "D" / "lockR" / "report.json").read_text(encoding="utf-8"))}
    for name in ("protected", "native", "refined"):
        p = RUN83 / "runs" / "D" / "probe" / name
        u = np.load(p / "u.npy")
        w = np.load(p / "w.npy")
        T = np.load(p / "edges.npy")
        ec2 = Model(u, w).f() * 1e6
        met = tree_metrics(u, carrier_of(u, w), T)
        met["e_c_mHa"] = math.sqrt(ec2)
        met["measured_64_wave_extra_mHa2"] = measured64[name]
        if name in lockrep:
            met["measured_SHL320_extra_mHa2"] = lockrep[name]["passes"]["SHL320"] ** 2 - ec2
            met["measured_relock2_extra_mHa2"] = lockrep[name]["passes"]["relock2"] ** 2 - ec2
        met["measured64_over_price_grid"] = met["measured_64_wave_extra_mHa2"] / met["price_law_grid_aligned_mHa2"]
        met["measured64_over_price"] = met["measured_64_wave_extra_mHa2"] / met["price_law_mHa2"]
        cal[name] = met
        tlog("calibration", name, {k: round(v, 3) if isinstance(v, float) else v for k, v in met.items()})
    out["calibration_measured_trees"] = cal
    # candidate topologies on the refined cold state
    pooled = (a2[:, None] * uc ** 2).sum(0)
    pq = (price(4.0 * a2)[:, None] * uc ** 2).sum(0)
    order_ref = None
    seq = [[j] for j in range(N)]
    for p_, c_ in trees["refined"][::-1]:
        seq[p_] += seq[c_]
        seq[c_] = []
    order_ref = seq[0]
    cands = dict(trees)
    cands["balanced_by_index"] = tree_edges_from(balanced(list(range(N))))
    cands["balanced_on_refined_leaf_order"] = tree_edges_from(balanced(order_ref))
    cands["huffman_pooled_carrier"] = tree_edges_from(huffman(pooled))
    cands["huffman_price_weighted"] = tree_edges_from(huffman(pq))
    cands["caterpillar_heavy_first"] = tree_edges_from(caterpillar(list(np.argsort(-pooled))))
    res = {}
    for name, T in cands.items():
        res[name] = tree_metrics(uc, a2, T)
        tlog("tree", name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[name].items()})
    out["candidate_trees_on_refined_cold_state"] = res
    unit = 1e6 * STEP * STEP / 12.0

    def huff_cost(wts):
        Th = tree_edges_from(huffman(wts))
        return float((wts * splitmass(Th).sum(0)).sum())

    ent = float(-(pooled / pooled.sum() * np.log2(pooled / pooled.sum())).sum())
    rows_h = np.array([huff_cost(uc[j] ** 2) for j in range(0, NR, 7)])
    out["bounds_over_all_trees"] = {
        "bennett_exact_minimum_mHa2": unit * 4.0 * huff_cost(pooled),
        "bennett_entropy_bound_mHa2": unit * 4.0 * ent * float(pooled.sum()),
        "price_law_lower_bound_mHa2": unit * huff_cost(pq),
        "private_tree_per_row_bennett_mHa2_sampled": unit * 4.0 * float((a2[::7] * rows_h).sum()) * 7.0,
        "mean_private_huffman_depth_sampled": float(rows_h.mean()),
        "note": "sum_k m_jk is the depth of the row's mass; one shared tree cannot be shallow for all 1,397 near-atomic rows",
    }
    b0 = res["refined"]
    out["verdict_numbers"] = {
        "best_candidate_bennett_gain_vs_refined": 1.0 - min(v["bennett_mHa2"] for v in res.values()) / b0["bennett_mHa2"],
        "max_possible_bennett_gain_vs_refined": 1.0 - out["bounds_over_all_trees"]["bennett_exact_minimum_mHa2"] / b0["bennett_mHa2"],
        "best_candidate_price_gain_vs_refined": 1.0 - min(v["price_law_mHa2"] for v in res.values()) / b0["price_law_mHa2"],
        "price_lower_bound_gain_vs_refined": 1.0 - out["bounds_over_all_trees"]["price_law_lower_bound_mHa2"] / b0["price_law_mHa2"],
    }
    # where extra constraints on the words are cheap: per-edge and per-rank share of the priced loss
    T = trees["refined"]
    mass = uc ** 2 @ splitmass(T).T
    hh = 4.0 * a2[:, None] * mass
    ph = price(hh)
    dep, nleaf = edge_depths(T)
    srt = np.sort(ph.ravel())[::-1]
    cs = np.cumsum(srt) / srt.sum()
    need90 = []
    for j in range(NR):
        c_ = np.cumsum(np.sort(ph[j])[::-1]) / ph[j].sum()
        need90.append(int(np.searchsorted(c_, 0.9) + 1))
    out["check_placement_map_refined_tree"] = {
        "price_share_by_depth": {str(d): float(ph[:, dep == d].sum() / ph.sum()) for d in sorted(set(dep.tolist()))},
        "bennett_share_by_depth": {str(d): float(hh[:, dep == d].sum() / hh.sum()) for d in sorted(set(dep.tolist()))},
        "per_edge_price_share": ph.sum(0) / ph.sum(), "edge_depth": dep, "edge_leaves": nleaf,
        "price_share_of_softest_50pct_words": float(1.0 - cs[int(0.5 * srt.size)]),
        "price_share_of_softest_68pct_words": float(1.0 - cs[int(0.32 * srt.size)]),
        "price_share_of_softest_90pct_words": float(1.0 - cs[int(0.10 * srt.size)]),
        "words_per_row_for_90pct_of_row_price": {"median": float(np.median(need90)), "p10": float(np.percentile(need90, 10)),
                                                 "p90": float(np.percentile(need90, 90))},
        "words_with_stiffness_below_price_knee_fraction": float((hh < 2.6e-8).mean()),
    }
    save_stage("F", out)


# =====================================================================================
# Stage G: a discrete-only quantizer from the cold state (no continuous re-optimisation of angles)
# =====================================================================================
def stage_G():
    out = {}
    uc = np.load(COLD / "u.npy")
    wc = np.load(COLD / "w.npy")
    edges = np.load(TREES["refined"])
    f_c = Model(uc, wc).f()
    wq = np.rint(angles(uc, edges) / STEP).astype(np.int64) % 128
    m = Model(decode(wq, edges), wc)
    a2 = carrier_of(uc, wc)
    rows = np.argsort(-a2)
    traj = [{"step": "nearest_rounding", "e2_mHa": m.e_mHa()}]
    stats = []
    Wk = wc
    for rnd in range(2):
        for sweep in range(2):
            polish_sweep(m, wq, edges, rows, zmax=3, stats=stats)
            m.refresh()
            traj.append({"step": "row_sweep", "e2_mHa": m.e_mHa(), "accepted_rows": stats[-1]["accepted_rows"],
                         "moved_words": stats[-1]["moved_words"]})
            tlog("G", traj[-1])
        wf = WFit(m.U)
        Wk, fk, nit = wf.solve(Wk, maxiter=300, nonneg=True)
        del wf
        m.W = Wk
        m.refresh()
        traj.append({"step": "W_refit_nonneg", "e2_mHa": m.e_mHa()})
        tlog("G", traj[-1])
    out["trajectory"] = traj
    out["final_extra_mHa2"] = 1e6 * (m.f() - f_c)
    out["note"] = "correlated +-1..3 tick moves chosen row by row on the exact objective plus exact non-negative weight refits"
    save_stage("G", out)


STAGES = {"A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D, "E": stage_E, "F": stage_F, "G": stage_G}


def validate_discovery():
    """discovery.json against DISCOVERY_ARCHIVE/SCHEMA.json (required keys, types, pattern, enums)."""
    import re
    p = HERE / "discovery.json"
    if not p.is_file():
        return {"present": False}
    schema = json.loads((ROOT / "sota_strike" / "chem_v4_council" / "DISCOVERY_ARCHIVE" / "SCHEMA.json").read_text(encoding="utf-8"))
    d = json.loads(p.read_text(encoding="utf-8"))
    errs = ["missing " + k for k in schema["required"] if k not in d]
    for k, spec in schema["properties"].items():
        if k not in d:
            continue
        if spec.get("type") == "string" and not isinstance(d[k], str):
            errs.append(k + " is not a string")
        if spec.get("type") == "boolean" and not isinstance(d[k], bool):
            errs.append(k + " is not a boolean")
        if "pattern" in spec and isinstance(d[k], str) and not re.search(spec["pattern"], d[k]):
            errs.append(k + " does not match " + spec["pattern"])
        if "enum" in spec and d[k] not in spec["enum"]:
            errs.append(k + " is not in the enum")
    return {"present": True, "valid": not errs, "errors": errs, "discovery_id": d.get("discovery_id"),
            "sha256": sha256(p)}


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else "".join(STAGES)
    want = "" if want == "-" else want          # "-" only re-assembles the receipt
    failed = []
    for name in want:
        tlog("=== stage", name)
        try:
            STAGES[name]()
        except Exception:
            import traceback
            traceback.print_exc()
            failed.append(name)
    receipt = {"schema": "c3_quant_physics_fable/receipt/v1"}
    for name in "ABCDEFG":
        st = load_stage(name)
        if st is not None:
            receipt[name] = st
    import psutil
    peak = int(psutil.Process().memory_info().peak_wset)
    full = None
    rp = HERE / "receipt.json"
    if rp.is_file():
        try:
            full = json.loads(rp.read_text(encoding="utf-8")).get("full_run")
        except Exception:
            full = None
    if want == "".join(STAGES):
        full = {"stages": want, "failed": failed, "peak_rss_bytes": peak, "wall_s": round(time.monotonic() - T0, 1),
                "check_py_sha256": sha256(Path(__file__).resolve())}
    receipt["full_run"] = full
    receipt["peak_rss_bytes_last_run"] = peak
    receipt["stages_run_last"] = want
    receipt["stages_failed_last"] = failed
    receipt["discovery_schema_check"] = validate_discovery()
    (HERE / "receipt.json").write_text(json.dumps(jsonable(receipt), indent=1), encoding="utf-8")
    tlog("receipt written; peak RSS", receipt["peak_rss_bytes_last_run"])


if __name__ == "__main__":
    main()
