# SPDX-License-Identifier: Apache-2.0
"""Chem Council 4, Seat 2 (Fable 5.2): clean-sheet sub-200M physics and architecture audit.

CPU only, one core, official dfthc_math / costs_prepare / reference kernels, raw FCIDUMP.

Stages (each writes work/stage_<name>.json; receipt.json is assembled from them):
  A  inputs, hashes, raw-FCIDUMP rebuild of the reference, evaluator validation on certified #100 and #60
  B  Question 1: Lambda / lambda_eff anatomy, universal floor, Fock-space bound, offset refit
  C  Question 2a: D-CHEM-0033 diagnostics on the real 28/63/24 state and table of #60
  D  Question 2b: D-CHEM-0026 family audit (bit budgets, measured exchange rates, projections of the #60 table)
  E  Questions 2c and 3: official SpinFreeData_V1 scan, compiler scaling, counting floors, feasibility map

Run (only way):  python -I -B ..\\guard.py check.py [stages]      e.g.  ... check.py AB
"""
import hashlib
import heapq
import importlib.util
import io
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
SOTA = ROOT / "sota_strike"
COUNCIL = SOTA / "chem_v4_council"
CACHE = COUNCIL / "council_01" / "chair" / "femoco_ref_cache.npz"
RUN60 = SOTA / "chem_astra_v4apex_rtx5050_allgreen"
RUN83 = SOTA / "chem_astra_v7apex_rtx5050_allgreen"
RUN96 = SOTA / "chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m"
RUN98 = SOTA / "chem_astra_gpu98_227k_sub256m_and_r9_gamma0"
RUN91 = SOTA / "chem_astra_gpu91_nonthrash_shape_cliff_scout"
RUN101 = SOTA / "chem_astra_gpu101_r10_r9_shape_cliff_sub250m"      # read-only: finished states and receipts
C100 = SOTA / "chem_astra100_certify_gpu98_260m_allgreen" / "release" / "submission.npz"
C97 = SOTA / "chem_astra97_certify_gpu96_262m_allgreen" / "release" / "submission.npz"
C89 = SOTA / "chem_astra89_certify_v7apex_267m_allgreen" / "release" / "submission.npz"
T60 = {"submission_rank426": RUN60 / "submission.npz", "tight": RUN60 / "submission_28_63_24_tight.npz"}
COLD60 = RUN60 / "runs" / "B28" / "continuous"
COLD83 = RUN83 / "runs" / "D" / "probe" / "refined"
END83 = RUN83 / "runs" / "D" / "endgame" / "candidates" / "augmented4" / "candidate.npz"

N = 76
NA = N - 1
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
STEP = np.pi / 64
PIDX = np.zeros((N, N), dtype=np.int64)
PIDX[I, J] = np.arange(D)
PIDX[J, I] = np.arange(D)
E_GAP_FLOOR = 3.914898
LAMBDA_FLOOR = 49.0
EPS2 = 0.020
GUARDED = 243.73e6

CERT100 = {"error_1_mHa": 19.961023485921, "error_2_mHa": 19.996646138330, "Lambda": 283.433156507020,
           "E_gap": 3.914911999997, "lambda_eff": 46.94576866177339, "score": 259432880.4229087,
           "ccx_per_pass": 3603, "toffoli": 13645, "qubits": 405}
REPORT60 = {"submission_rank426": {"error_1_mHa": 18.117687, "error_2_mHa": 19.797210, "lambda_eff": 46.927631401,
                                   "Lambda": 283.215705089},
            "tight": {"error_1_mHa": 12.805340, "error_2_mHa": 19.009134, "lambda_eff": 46.929799768}}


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
cp = load_mod("vq_costs_prepare", VER / "scoreinfra" / "costs_prepare.py")

# =====================================================================================
# Reference in isometric packed form (chair cache; stage A rebuilds it from the raw FCIDUMP)
# =====================================================================================
with np.load(CACHE, allow_pickle=False) as _d:
    assert str(_d["fcidump_sha256"]) == ref.FCIDUMP_SHA256
    M = np.array(_d["M_shifted"])
    H1_THC = np.array(_d["h1_thc"])
    OEI = np.array(_d["oei"])
    S_FIX = np.array(_d["S"])
    BETA1 = float(_d["beta_1"])
    NELEC = int(_d["electrons"])
    ECORE = float(_d["ecore"])
    E_UPPER = float(_d["energy_upper"])
assert M.shape == (D, D) and NELEC == ref.ELECTRONS and E_UPPER == ref.UPPER_ENERGY
M2 = float(np.sum(M * M))
CONST = E_UPPER - ECORE + NELEC * BETA1          # E_gap = CONST + 2 neg(h1') + |W|^2 / 2
H0 = H1_THC - 0.5 * NELEC * S_FIX + BETA1 * np.eye(N)
_M3 = None


def M3():
    """(M z)[a] = sum_rs M3[a,r,s] Z_rs."""
    global _M3
    if _M3 is None:
        _M3 = np.empty((D, N, N))
        _M3[:, I, J] = M / SC
        _M3[:, J, I] = M / SC
    return _M3


def drop_M3():
    global _M3
    _M3 = None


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
    """Official Givens-tree map with exact first derivatives (u, Jac, incoming amplitudes, their derivatives)."""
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


def carrier_of(U, W):
    """|a_j|^2 with a_j = Y^T w_j: the stiffness carrier of row j (row Hessian = 8 |a_j|^2 on the sphere)."""
    m = Model(U, W)
    K = m.Y @ m.Y.T
    Rr, Bb, Cc = m.W.shape
    return np.concatenate([np.einsum("bc,cd,bd->b", m.W[r], K[r * Cc:(r + 1) * Cc, r * Cc:(r + 1) * Cc], m.W[r])
                           for r in range(Rr)])


def official_metrics(words, w, H2_I, edges, want=False):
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
    del E
    lam_h1 = float(np.sum(np.abs(eig)))
    lam_h2 = dm.lambda_h2(w, W_rho_c)
    Lam = lam_h1 + lam_h2
    E_SOS = float(ECORE - NELEC * BETA1 - (lam_h1 - np.sum(eig)) - 0.5 * np.sum(W_rho_c ** 2))
    E_gap = float(E_UPPER - E_SOS)
    ok = 0.0 < E_gap <= 2.0 * Lam
    leff = float(np.sqrt(E_gap * (2.0 * Lam - E_gap))) if ok else float("nan")
    out = {"error_1_mHa": 1e3 * e1, "error_2_mHa": 1e3 * e2, "Lambda": Lam, "lambda_h1": lam_h1, "lambda_h2": lam_h2,
           "E_gap": E_gap, "lambda_eff": leff, "gap_in_domain": bool(ok)}
    if want:
        return out, X, w, W_rho_c
    return out


def load_table(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: np.array(d[k]) for k in d.files}


def costs(R, B, C, brot=7, Jb=5, loader_qubits=128):
    """Official SpinFreeData_V1 numbers exactly as verify.heuristic_costs / resource_costs combine them."""
    model = cp.SpinFreeData_V1(R=int(R), B=int(B), C=int(C), N=N, chi=10, beta=int(brot))
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    t_out, t_in, t_giv = int(model.outer_state_prep()), int(model.inner_state_prep()), int(model.givens_rotations())
    A = N + R * B
    nsel = max(1, math.ceil(math.log2(A)))
    ang_temp = loader_qubits - nsel - Jb * brot
    pers = int(oq["persistent"]) + int(iq["persistent"]) + Jb * brot
    heur_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    return {"A": A, "selection_qubits": nsel, "T_outer": t_out, "T_inner": t_in, "T_givens": t_giv,
            "T_nl": t_out + t_in + t_giv, "persistent": pers, "heuristic_temp": heur_temp,
            "Q": pers + max(heur_temp, ang_temp), "Q_min_width_loader": pers + heur_temp}


def score_of(lam, Q, T_nl, ccx_pass):
    return float(lam) * float(Q) * (float(T_nl) + 2.0 * float(ccx_pass))


def max_ccx(target, lam, Q, T_nl):
    """Largest integer CCX per pass with score strictly below target."""
    x = (target / (lam * Q) - T_nl) / 2.0
    k = math.floor(x)
    if score_of(lam, Q, T_nl, k) >= target:
        k -= 1
    return k


# =====================================================================================
# Exact weight refit for fixed rows, in the row Gram space
# =====================================================================================
class WFit:
    def __init__(self, U, shape):
        self.R, self.B, self.C = shape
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

    def solve(self, W0, maxiter=200, nonneg=False):
        def fun(x):
            f, g = self.fg(x)
            return 1e6 * f, 1e6 * g

        bounds = [(0.0, None)] * W0.size if nonneg else None
        x0 = np.maximum(W0, 0.0).ravel() if nonneg else W0.ravel().copy()
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.3), maxcor=20, ftol=1e-15, gtol=1e-10))
        return res.x.reshape(self.R, self.B, self.C), float(self.fg(res.x)[0]), int(res.nit)


def row_floor(U):
    """e_out = |M - Pi M Pi|: the best error of ANY core on these rows (rigorous for the row set)."""
    P = proj(U)
    Qa = np.linalg.qr(P.T)[0]
    comp = Qa.T @ (M @ Qa)
    ev = np.linalg.eigvalsh(comp)
    return 1e3 * math.sqrt(max(M2 - float(np.sum(ev[ev > 0] ** 2)), 0.0))


def frame_ladder(U, W, shape, nonneg_iter=160, rank_sweep=()):
    """Exact optima of the weights for FIXED rows U (n, N), from the loosest to the tightest model."""
    Rr, Bb, Cc = shape
    P = proj(U)
    res = {"shape": list(shape), "rows": Rr * Bb}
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

    def bcd(rank, Z, sweeps=120):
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
    if rank_sweep:                                   # fewer copies per group on the SAME rows (upper bound of a retrained fit)
        res["e_rank_signed_by_copies_mHa"] = {str(Cc): res["e_rankC_signed_mHa"]}
        Zr = Zc
        for rk in sorted(rank_sweep, reverse=True):
            Zr, Fr, _ = bcd(int(rk), Zr, sweeps=60)
            res["e_rank_signed_by_copies_mHa"][str(int(rk))] = 1e3 * math.sqrt(max(Fr, 0.0))
    del Qg, O
    if nonneg_iter:
        wf = WFit(U, shape)
        Wn, fn, nit = wf.solve(W, maxiter=nonneg_iter, nonneg=True)
        res["e_nonneg_mHa"] = 1e3 * math.sqrt(max(fn, 0.0))
        res["nonneg_iterations"] = nit
    return res


def relax(U0, W0, maxiter, nonneg=False):
    """Preconditioned L-BFGS-B on the exact objective over unit rows and weights."""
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
    if nonneg:
        bounds = [(None, None)] * nU + [(0.0, None)] * (x0.size - nU)
        x0[nU:] = np.maximum(x0[nU:], 0.0)
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter), maxcor=30, ftol=1e-16, gtol=1e-12))
    fun(res.x)
    m.refresh()
    return m, hist


def edge_depths(edges):
    sub = splitmass(edges)
    nleaf = sub.sum(1)
    anc = (sub @ sub.T) >= (nleaf[None, :] - 0.5)
    return np.array([int(anc[:, k].sum() - 1) for k in range(NA)]), nleaf.astype(int)


def price(h):
    """Astra's concave price law for the compensated loss of a word of stiffness h (D-CHEM-0033, stage F)."""
    return h / (1.0 + (h / 2.6e-8) ** 0.385)


def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2.0 * np.sum((np.arange(n) + 1) * x) / (n * np.sum(x))) - (n + 1.0) / n)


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
    heap = [(float(w_), i, i) for i, w_ in enumerate(weights)]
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
    hlf = len(order) // 2
    return (balanced(order[:hlf]), balanced(order[hlf:]))


def leaf_order(edges):
    seq = [[j] for j in range(N)]
    for p_, c_ in edges[::-1]:
        seq[p_] += seq[c_]
        seq[c_] = []
    return seq[0]


def tree_sums(U, a2, T):
    """Uncompensated (Bennett) and priced quantization sums of a tree on a continuous state, in mHa^2."""
    th = angles(U, T)
    assert np.abs(chart(th[:3], T)[0] - U[:3]).max() < 1e-9
    mass = U ** 2 @ splitmass(T).T
    h = 4.0 * a2[:, None] * mass
    unit = 1e6 * STEP * STEP / 12.0
    return {"bennett_mHa2": unit * float(h.sum()), "price_law_mHa2": unit * float(price(h).sum()),
            "carrier_weighted_depth": float((a2[:, None] * mass).sum() / a2.sum())}


def cold_state(folder):
    u = np.load(folder / "u.npy")
    w = np.load(folder / "w.npy")
    tie_p = folder / "tie.npy"
    if tie_p.is_file():
        tie = np.load(tie_p)
        u = u.reshape(-1, N)[tie.ravel()]
    return u.reshape(-1, N), w


# =====================================================================================
# Stage A: inputs, hashes, raw-FCIDUMP rebuild, evaluator validation
# =====================================================================================
def parse_fcidump_raw(path, chunk=1 << 24):
    """Independent chunked reader with the semantics of reference.load_reference (float32 two-electron store).

    Every line writes h2[ii, jj] and then h2[jj, ii] in file order, exactly as the official loop does."""
    h2 = np.zeros((D, D), dtype=np.float32)
    seen = np.zeros((D, D), dtype=bool)
    oei = np.zeros((N, N))
    ecore = 0.0
    lines = two_el = dups = 0
    with open(path, "rb") as fh:
        first = fh.readline().strip()
        assert first.startswith(b"&FCI")
        header = b""
        line = first
        while True:
            header += line + b" "
            if line.endswith(b"&END"):
                break
            line = fh.readline()
            assert line
            line = line.strip()
        vals = ref._parse_header(header.decode("utf-8"))
        norb, nelec = int(vals["NORB"]), int(vals["NELEC"])
        assert norb == N
        while True:
            buf = fh.read(chunk)                              # whole lines only: complete the last one
            if not buf:
                break
            buf += fh.readline()
            data = np.loadtxt(io.BytesIO(buf), dtype=np.float64, ndmin=2)
            del buf
            if data.size == 0:
                continue
            assert data.shape[1] == 5
            lines += len(data)
            coef = data[:, 0]
            idx = np.rint(data[:, 1:]).astype(np.int64)
            assert np.array_equal(idx, data[:, 1:])
            nz = (idx != 0).sum(1)
            assert set(np.unique(nz).tolist()) <= {0, 2, 4}
            four = np.flatnonzero(nz == 4)
            if len(four):
                ii = PIDX[idx[four, 0] - 1, idx[four, 1] - 1]
                jj = PIDX[idx[four, 2] - 1, idx[four, 3] - 1]
                lo, hi = np.minimum(ii, jj), np.maximum(ii, jj)
                dups += int(seen[lo, hi].sum()) + int(len(lo) - len(np.unique(lo * D + hi)))
                seen[lo, hi] = True
                v = coef[four].astype(np.float32)
                h2[np.stack([ii, jj], 1).ravel(), np.stack([jj, ii], 1).ravel()] = np.repeat(v, 2)
                two_el += len(four)
            for k in np.flatnonzero(nz == 2):               # official: zero tokens dropped, the two indices sorted
                pq = idx[k][idx[k] != 0] - 1
                oei[pq[0], pq[1]] = coef[k]
                oei[pq[1], pq[0]] = coef[k]
            zero = np.flatnonzero(nz == 0)
            if len(zero):
                ecore = float(coef[zero[-1]])
    del seen
    return {"norb": norb, "nelec": nelec, "ecore": ecore, "oei": oei, "h2_lower": h2, "lines": int(lines),
            "two_electron_lines": int(two_el), "duplicate_pairs": dups}


def stage_A():
    out = {"inputs_sha256": {}}
    files = {"verify.py": VER / "verify.py", "dfthc_math.py": VER / "scoreinfra" / "dfthc_math.py",
             "costs_prepare.py": VER / "scoreinfra" / "costs_prepare.py", "reference.py": VER / "scoreinfra" / "reference.py",
             "fixed_shifts": ref.PACKAGED_FIXED_SHIFTS, "chair_ref_cache": CACHE,
             "release100_submission": C100, "release97_submission": C97, "release89_submission": C89,
             "v4apex_submission_rank426": T60["submission_rank426"], "v4apex_tight": T60["tight"],
             "v4apex_cold_u": COLD60 / "phase5" / "u.npy", "v4apex_cold_w": COLD60 / "phase5" / "w.npy",
             "v4apex_cold_o_gap_corrected": COLD60 / "gap_corrected" / "o.npy",
             "v4apex_continuous_csv": RUN60 / "continuous.csv",
             "cold83_u": COLD83 / "u.npy", "cold83_w": COLD83 / "w.npy", "endgame83_table": END83,
             "results96_json": RUN96 / "RESULTS.json", "results98_json": RUN98 / "RESULTS.json",
             "d_chem_0026_report": COUNCIL / "council_02" / "c2_nonsep_compiler_astra" / "REPORT.md",
             "d_chem_0026_check": COUNCIL / "council_02" / "c2_nonsep_compiler_astra" / "check.py",
             "guard.py": HERE.parent / "guard.py", "limit.py": HERE.parent / "limit.py",
             "schema": COUNCIL / "DISCOVERY_ARCHIVE" / "SCHEMA.json"}
    for k, p in files.items():
        out["inputs_sha256"][k] = sha256(p)
    assert out["inputs_sha256"]["fixed_shifts"] == ref.FIXED_SHIFTS_SHA256
    assert out["inputs_sha256"]["schema"] == "d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6"

    # ---- A1: the reference rebuilt from the raw FCIDUMP (official size + SHA-256 gate first)
    fc = ref.check_fcidump()
    out["inputs_sha256"]["FCIDUMP"] = ref.FCIDUMP_SHA256
    raw = parse_fcidump_raw(fc)
    tlog("raw FCIDUMP parsed", raw["lines"], "lines", raw["two_electron_lines"], "two-electron", raw["duplicate_pairs"], "dups")
    shifts = ref.load_fixed_shifts()
    S = np.asarray(dm.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    h1 = raw["oei"] - 0.5 * raw["h2_lower"][PIDX[:, :, None], PIDX[None, :, :]].astype(np.float64).sum(1)   # oei - 1/2 sum_q (pq|qs)
    Mu = raw["h2_lower"].astype(np.float64)
    Mu *= np.outer(SC, SC)
    norm_mu = float(np.linalg.norm(Mu))
    s_vec = S[I, J] * SC
    i_vec = np.eye(N)[I, J] * SC
    with np.load(CACHE, allow_pickle=False) as c:
        d_packed = float(np.abs(np.array(c["M_packed"]) - Mu).max())
        Mu += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
        d_shift = float(np.abs(M - Mu).max())
        cmp = {"M_packed_max_abs_diff": d_packed,
               "M_shifted_max_abs_diff": d_shift,
               "oei_max_abs_diff": float(np.abs(np.array(c["oei"]) - raw["oei"]).max()),
               "h1_thc_max_abs_diff": float(np.abs(np.array(c["h1_thc"]) - h1).max()),
               "S_max_abs_diff": float(np.abs(np.array(c["S"]) - S).max()),
               "beta_1_abs_diff": abs(float(c["beta_1"]) - beta_1), "ecore_abs_diff": abs(float(c["ecore"]) - raw["ecore"]),
               "electrons_equal": int(c["electrons"]) == raw["nelec"]}
    out["raw_fcidump_rebuild"] = dict(cmp, lines=raw["lines"], two_electron_lines=raw["two_electron_lines"],
                                      duplicate_pairs=raw["duplicate_pairs"], norm_M_packed=norm_mu)
    tlog("raw rebuild vs chair cache", cmp)
    assert cmp["M_packed_max_abs_diff"] == 0.0 and cmp["M_shifted_max_abs_diff"] < 1e-15 and cmp["oei_max_abs_diff"] == 0.0
    assert cmp["h1_thc_max_abs_diff"] < 1e-12 and cmp["S_max_abs_diff"] == 0.0 and cmp["beta_1_abs_diff"] < 1e-15
    assert cmp["ecore_abs_diff"] == 0.0 and cmp["electrons_equal"]
    del raw, Mu

    out["constants"] = {"N": N, "electrons": NELEC, "ecore": ECORE, "E_upper": E_UPPER, "beta_1": BETA1,
                        "trace_S": float(np.trace(S_FIX)), "H1_I_fixed": float(shifts["H1_I"]),
                        "const_E_upper_minus_ecore_plus_eta_beta1": CONST}

    # ---- A2: certified #100 through the official kernels and the official cost model
    t = load_table(C100)
    met = official_metrics(t["angle_words"], t["W"], t["H2_I"], t["tree_edges"])
    cst = costs(*t["W"].shape)
    T_total = cst["T_nl"] + 2 * CERT100["ccx_per_pass"]
    met.update(shape=list(t["W"].shape), T_nl=cst["T_nl"], Q=cst["Q"], T_total=T_total,
               score=score_of(met["lambda_eff"], cst["Q"], cst["T_nl"], CERT100["ccx_per_pass"]))
    dev = {k: abs(met[k] - CERT100[k]) for k in ("error_1_mHa", "error_2_mHa", "Lambda", "E_gap", "lambda_eff", "score")}
    out["certified_100"] = {"local": met, "certified": CERT100, "abs_deviation": dev}
    tlog("#100", {k: (round(v, 9) if isinstance(v, float) else v) for k, v in met.items()}, "dev", dev)
    assert dev["error_1_mHa"] < 1e-9 and dev["error_2_mHa"] < 1e-9 and dev["Lambda"] < 1e-9 and dev["lambda_eff"] < 1e-10
    assert T_total == CERT100["toffoli"] and cst["Q"] == CERT100["qubits"] and dev["score"] < 1e-3

    # ---- A3: the real 28/63/24 tables of #60
    out["tables_60"] = {}
    for name, path in T60.items():
        t = load_table(path)
        met = official_metrics(t["angle_words"], t["W"], t["H2_I"], t["tree_edges"])
        cst = costs(*t["W"].shape)
        met.update(shape=list(t["W"].shape), T_nl=cst["T_nl"], Q=cst["Q"], A=cst["A"])
        dev = {k: abs(met[k] - v) for k, v in REPORT60[name].items()}
        out["tables_60"][name] = {"local": met, "reported_by_60": REPORT60[name], "abs_deviation": dev}
        tlog("#60", name, {k: (round(v, 9) if isinstance(v, float) else v) for k, v in met.items()}, "dev", dev)
        assert all(v < 5e-7 for v in dev.values()), dev
        w = t["angle_words"].astype(np.int64)
        out["tables_60"][name]["sign_gauge_bit6_equals_bit5_fraction"] = float((((w >> 6) & 1) == ((w >> 5) & 1)).mean())
    assert out["tables_60"]["tight"]["local"]["Q"] == 390 and out["tables_60"]["tight"]["local"]["T_nl"] == 5885

    # ---- A4: the cold 28/63/24 state of #60 and the certified #97 / #89 for the anatomy
    u, w = cold_state(COLD60 / "phase5")
    out["cold_60"] = {"shape": list(w.shape), "e_c_mHa": Model(u, w).e_mHa(), "min_weight": float(w.min()),
                      "negative_weight_fraction": float((w < 0).mean()), "reported_e_c_mHa": 11.835358926297628}
    tlog("cold #60", out["cold_60"])
    assert abs(out["cold_60"]["e_c_mHa"] - 11.835358926297628) < 1e-6
    for name, path in (("certified_97", C97), ("certified_89", C89), ("endgame_83", END83)):
        t = load_table(path)
        out[name] = official_metrics(t["angle_words"], t["W"], t["H2_I"], t["tree_edges"])
        tlog(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[name].items()})
    save_stage("A", out)


# =====================================================================================
# Stage B: Question 1, the lower bound on Lambda and lambda_eff
# =====================================================================================
def lam_anatomy(X, w, Wo):
    """Exact split of Lambda and of the slack D = 2 Lambda - E_gap + const above the universal floor."""
    Rr, Cc = Wo.shape
    h1p = H0 - np.einsum("rc,rcpq->pq", Wo, X)
    ev = np.linalg.eigvalsh(h1p)
    neg = float(-ev[ev < 0].sum())
    pos = float(ev[ev > 0].sum())
    t = np.trace(X, axis1=-2, axis2=-1)
    n1 = np.abs(w).sum(1)
    xe = np.linalg.eigvalsh(X.reshape(-1, N, N)).reshape(Rr, Cc, N)
    nuc = np.abs(xe).sum(-1)
    phi = np.abs(Wo + t) + n1
    phi_nuc = np.abs(Wo + t) + nuc
    lam2 = float(0.25 * np.sum(phi ** 2))
    W2 = float(np.sum(Wo ** 2))
    E_gap = CONST + 2.0 * neg + 0.5 * W2
    Lam = neg + pos + lam2
    Dslack = 2.0 * Lam - E_gap + CONST
    d2_decomp = float(0.5 * np.sum(phi ** 2 - phi_nuc ** 2))
    d2_sign = float(0.5 * np.sum(phi_nuc ** 2 - Wo ** 2))
    # orientation with omega = |W| >= 0: X' = -sign(W) X, p' / m' = positive / negative eigen-sums of X'
    sg = -np.sign(Wo)
    sg[sg == 0] = 1.0
    xs = xe * sg[..., None]
    pp = np.maximum(xs, 0).sum(-1)
    mm = np.maximum(-xs, 0).sum(-1)
    om = np.abs(Wo)
    under = om < (pp - mm)
    term = np.where(under, 2.0 * pp * (pp - om), 2.0 * mm * (om + mm))
    leff = math.sqrt(E_gap * (2.0 * Lam - E_gap))
    return {
        "Lambda": Lam, "lambda_h1": neg + pos, "lambda_h2": lam2, "E_gap": E_gap, "lambda_eff": leff,
        "h1_negative_eigen_sum": neg, "h1_positive_eigen_sum": pos, "h1_positive_eigenvalues": int((ev > 0).sum()),
        "h1_max_eigenvalue": float(ev[-1]), "h1_min_eigenvalue": float(ev[0]),
        "quarter_W_squared": 0.25 * W2, "lambda_h2_minus_quarter_W_squared": lam2 - 0.25 * W2,
        "floor_part_neg_plus_quarter_W2": neg + 0.25 * W2, "floor_part_identity_half_Egap_minus_const": 0.5 * (E_gap - CONST),
        "slack_D": Dslack, "slack_one_body_2pos": 2.0 * pos, "slack_two_body": d2_decomp + d2_sign,
        "slack_two_body_non_eigen_decomposition": d2_decomp, "slack_two_body_sign_and_offset": d2_sign,
        "slack_two_body_check_case_formula": float(term.sum()),
        "copies": int(Rr * Cc), "copies_under_offset": int(under.sum()),
        "copies_indefinite": int(((pp > 1e-9) & (mm > 1e-9)).sum()),
        "negative_part_trace_sum": float(mm.sum()), "sum_trace_squared": float(np.sum(t ** 2)),
        "lambda_eff_if_slack_were_zero": math.sqrt(E_gap * (-CONST)),
        "lambda_eff_excess_over_universal_floor_pct": 100.0 * (leff / math.sqrt(E_GAP_FLOOR * (-CONST)) - 1.0),
        "identity_error": abs(Dslack - 2.0 * pos - d2_decomp - d2_sign),
    }


def table_factors(t):
    met, X, w, Wo = official_metrics(t["angle_words"], t["W"], t["H2_I"], t["tree_edges"], want=True)
    return met, X, w, Wo


def state_factors(u, w, o):
    m = Model(u, w)
    X = unpack(m.Y).reshape(m.R, m.C, N, N)
    return X, np.asarray(w, dtype=np.float64), np.asarray(o, dtype=np.float64)


def offsets_refit(X, w, Wo0, E_target, h1_cap=None, maxiter=500):
    """Minimise lambda_eff over the identity offsets W only (two-body error is independent of W).

    h1_cap: optional cap on |h1'|_F (the size of the one-body operator the 76 quantized rows must encode)."""
    Rr, Cc = Wo0.shape
    Xp = pack(X.reshape(-1, N, N))
    t = np.trace(X, axis1=-2, axis2=-1).ravel()
    n1 = np.abs(w).sum(1).ravel()

    def parts(Wv):
        h = H0 - unpack(Wv @ Xp)
        ev, V = np.linalg.eigh(h)
        Vn = V[:, ev < 0]
        Vp = V[:, ev > 0]
        neg = float(-ev[ev < 0].sum())
        pos = float(ev[ev > 0].sum())
        E = CONST + 2.0 * neg + 0.5 * float(Wv @ Wv)
        s = Wv + t
        phi = np.abs(s) + n1
        Lam = neg + pos + 0.25 * float(phi @ phi)
        dneg = Xp @ pack(Vn @ Vn.T)
        dpos = -(Xp @ pack(Vp @ Vp.T))
        dE = 2.0 * dneg + Wv
        dLam = dneg + dpos + 0.5 * phi * np.sign(s)
        return E, Lam, dE, dLam, pos, float(np.sqrt(np.sum(ev * ev))), h

    def fun(Wv):
        E, Lam, dE, dLam = parts(Wv)[:4]
        return E * (2.0 * Lam - E), dE * (2.0 * Lam - E) + E * (2.0 * dLam - dE)

    cons = [{"type": "ineq", "fun": lambda Wv: parts(Wv)[0] - E_target, "jac": lambda Wv: parts(Wv)[2]}]
    if h1_cap is not None:
        cons.append({"type": "ineq", "fun": lambda Wv: h1_cap ** 2 - parts(Wv)[5] ** 2,
                     "jac": lambda Wv: 2.0 * (Xp @ pack(parts(Wv)[6]))})
    x0 = Wo0.ravel().copy()
    E0, L0, _, _, pos0, n0, _ = parts(x0)
    res = minimize(fun, x0, jac=True, method="SLSQP", constraints=cons, options=dict(maxiter=maxiter, ftol=1e-11))
    E1, L1, _, _, pos1, nn1, _ = parts(res.x)
    return res.x.reshape(Rr, Cc), {
        "E_target": E_target, "h1_frobenius_cap": h1_cap,
        "start": {"E_gap": E0, "Lambda": L0, "lambda_eff": math.sqrt(E0 * (2 * L0 - E0)), "pos": pos0, "h1_frobenius": n0},
        "end": {"E_gap": E1, "Lambda": L1, "lambda_eff": math.sqrt(E1 * (2 * L1 - E1)), "pos": pos1, "h1_frobenius": nn1},
        "iterations": int(res.nit), "status": int(res.status), "max_offset_change": float(np.abs(res.x - x0).max())}


def dual_bound(Xp, mus=None, deltas=(1e-3, 1e-5, 1e-6), iters=220):
    """Certified lower bound on lambda_eff over ALL offsets and copy rotations for the two-body tensor G = Xp^T Xp.

    With Y = -sum_j W_j X_j:  |W|^2 >= <Y, G^+ Y> = |z|^2 (Y = z @ Xp),  slack >= 2 pos(h0 + Y),
    E_gap >= g(z) = const + 2 pos(h0+Y) - 2 tr(h0+Y) + |z|^2/2.  For every mu > 0
        pos >= d(mu) - mu E_gap,   d(mu) = min_z (1 + 2 mu) pos(h0 + Y) + mu (const - 2 tr(h0 + Y) + |z|^2 / 2).
    d(mu) is bounded from below by the Huber-smoothed, mu-strongly convex Lagrangian minus |grad|^2 / (2 mu)."""
    if mus is None:
        mus = np.geomspace(0.5, 2.0e4, 13)
    r = Xp.shape[0]
    t = Xp @ pack(np.eye(N))
    trh0 = float(np.trace(H0))

    def lag(z, mu, delta):
        ev, V = np.linalg.eigh(H0 + unpack(z @ Xp))
        phi = np.where(ev <= 0.0, 0.0, np.where(ev < delta, ev * ev / (2.0 * delta), ev - 0.5 * delta))
        dphi = np.clip(ev / delta, 0.0, 1.0)
        f = (1.0 + 2.0 * mu) * float(phi.sum()) + mu * (CONST - 2.0 * (trh0 + float(z @ t)) + 0.5 * float(z @ z))
        g = (1.0 + 2.0 * mu) * (Xp @ pack((V * dphi) @ V.T)) + mu * (z - 2.0 * t)
        return f, g

    def primal(z):
        ev = np.linalg.eigvalsh(H0 + unpack(z @ Xp))
        pos = float(ev[ev > 0].sum())
        neg = float(-ev[ev < 0].sum())
        return CONST + 2.0 * neg + 0.5 * float(z @ z), pos

    z = 1.5 * t
    recs = []
    for mu in mus:
        for delta in deltas:
            res = minimize(lambda x: lag(x, mu, delta), z, jac=True, method="L-BFGS-B",
                           options=dict(maxiter=iters, maxfun=int(1.3 * iters), maxcor=30, ftol=1e-15, gtol=1e-9))
            z = res.x
        f, g = lag(z, mu, deltas[-1])
        gn2 = float(g @ g)
        E, pos = primal(z)
        recs.append({"mu": float(mu), "lagrangian": f, "grad_norm": math.sqrt(gn2), "d_lower": f - gn2 / (2.0 * mu),
                     "primal_E_gap": E, "primal_pos": pos,
                     "primal_lambda_eff_relaxed": math.sqrt(max(E, E_GAP_FLOOR) * (-CONST + 2.0 * pos))})
    Es = E_GAP_FLOOR + np.arange(0, 3001) * 1e-4
    P = np.zeros(len(Es))
    for rc in recs:
        P = np.maximum(P, rc["d_lower"] - rc["mu"] * Es)
    vals = Es[:-1] * (-CONST + 2.0 * P[1:])                    # E in [E_i, E_i+1]: E >= E_i, P(E) >= P(E_i+1)
    tail = Es[-1] * (-CONST)
    k = int(np.argmin(vals))
    bound2 = min(float(vals[k]), tail)
    kbest = int(np.argmax([rc["d_lower"] - rc["mu"] * E_GAP_FLOOR for rc in recs]))
    return {"rank": int(r), "per_mu": recs, "lambda_eff_lower_bound": math.sqrt(bound2), "active_mu_at_gap_floor": recs[kbest]["mu"],
            "minimum_gap_reachable_Ha": recs[-1]["primal_E_gap"], "Lambda_lower_bound_at_gap_floor": 0.5 * (E_GAP_FLOOR - CONST) + float(P[0]),
            "slack_lower_bound_at_gap_floor_Ha": 2.0 * float(P[0]), "E_gap_at_minimum": float(Es[k]),
            "slack_lower_bound_at_minimum_Ha": 2.0 * float(P[k + 1]),
            "best_relaxed_primal_lambda_eff": min(rc["primal_lambda_eff_relaxed"] for rc in recs)}


class Fock:
    """Hartree-Fock functional of the fixed shifted operator H_s = h0.E + 1/2 M.EE on Slater determinants.

    In the sector with n electrons H_s = H_el + ((n - eta)/2) S.E + beta_1 n, H_el = oei.E + 1/2 (pq|rs) a+a+aa."""

    def __init__(self):
        with np.load(CACHE, allow_pickle=False) as c:
            self.Mu = np.array(c["M_packed"])
        tei = self.Mu / np.outer(SC, SC)
        self.TK = np.empty((N, N, N, N))                     # TK[p, s, q, r] = (pq|rs)
        for p in range(N):
            self.TK[p] = tei[PIDX[p][None, :, None], PIDX[:, None, :]]       # [s, q, r] -> (p q | r s)
        del tei
        self.TK2 = self.TK.reshape(N * N, N * N)

    def jmat(self, g):
        return unpack(self.Mu @ pack(g))

    def kmat(self, P):
        return (self.TK2 @ P.ravel()).reshape(N, N)

    def energy(self, Pa, Pb):
        ne = int(round(np.trace(Pa) + np.trace(Pb)))
        g = Pa + Pb
        hn = OEI + 0.5 * (ne - NELEC) * S_FIX
        Jg = self.jmat(g)
        Ka = self.kmat(Pa)
        Kb = self.kmat(Pb)
        E = float(np.sum(hn * g) + 0.5 * np.sum(Jg * g) - 0.5 * np.sum(Ka * Pa) - 0.5 * np.sum(Kb * Pb) + BETA1 * ne)
        return E, hn + Jg - Ka, hn + Jg - Kb

    def anti_scf(self, na, nb, iters=30, start=None):
        """Self-consistent occupation of the HIGHEST Fock orbitals; returns the best determinant seen."""
        ne = na + nb
        hn = OEI + 0.5 * (ne - NELEC) * S_FIX

        def top(F, k):
            if k == 0:
                return np.zeros((N, N))
            V = np.linalg.eigh(F)[1][:, N - k:]
            return V @ V.T

        if start is None:
            Pa, Pb = top(hn, na), top(hn, nb)
        else:
            Pa, Pb = start
        best = (-np.inf, None, None)
        last = None
        for it in range(iters):
            E, Fa, Fb = self.energy(Pa, Pb)
            if E > best[0]:
                best = (E, Pa, Pb)
            if last is not None and abs(E - last) < 1e-10:
                break
            last = E
            Pa, Pb = top(Fa, na), top(Fb, nb)
        return best + (it + 1,)

    def gamma_packed(self, Pa, Pb):
        """Fully symmetrised <E_pq E_rs> in isometric packed form (D x D), built in row chunks."""
        g = Pa + Pb
        G = np.outer(pack(g), pack(g))
        for P in (Pa, Pb):
            H = np.eye(N) - P
            for a0 in range(0, D, 256):
                ia, ja = I[a0:a0 + 256, None], J[a0:a0 + 256, None]
                ex = (P[ia, J[None, :]] * H[ja, I[None, :]] + P[ja, J[None, :]] * H[ia, I[None, :]]
                      + P[ia, I[None, :]] * H[ja, J[None, :]] + P[ja, I[None, :]] * H[ia, J[None, :]])
                G[a0:a0 + 256] += 0.25 * ex * SC[a0:a0 + 256, None] * SC[None, :]
        return G


def stage_B():
    out = {}
    floor_L = 0.5 * (E_GAP_FLOOR - CONST)
    floor_leff = math.sqrt(E_GAP_FLOOR * (-CONST))
    out["universal_floor"] = {
        "const_Ha": CONST, "minus_const_Ha": -CONST, "E_gap_floor_Ha": E_GAP_FLOOR,
        "Lambda_strict_lower_bound": floor_L, "lambda_eff_strict_lower_bound": floor_leff,
        "statement": "for every (U, w, W), every shape, brot and error level: 2 Lambda - E_gap >= -const, "
                     "hence Lambda > (E_gap_floor - const)/2 and lambda_eff > sqrt(E_gap_floor * (-const))",
        "lambda_eff_needed_for_score_cuts": {"-5%": CERT100["lambda_eff"] * 0.95, "-13M": CERT100["lambda_eff"] * (1 - 13e6 / CERT100["score"]),
                                             "-25%": CERT100["lambda_eff"] * 0.75},
        "Lambda_250_220_180_all_below_floor": [bool(x < floor_L) for x in (250.0, 220.0, 180.0)],
    }
    tlog("universal floor", out["universal_floor"])

    # ---- B1: anatomy of trained tables and states
    an = {}
    tabs = {"certified_100_11_127_37": C100, "certified_97_11_127_37": C97, "certified_89_11_127_37": C89,
            "endgame_83_11_127_37": END83, "v4apex_60_tight_28_63_24": T60["tight"],
            "v4apex_60_rank426_28_63_24": T60["submission_rank426"]}
    keep = {}
    for name, path in tabs.items():
        t = load_table(path)
        met, X, w, Wo = table_factors(t)
        a = lam_anatomy(X, w, Wo)
        assert abs(a["Lambda"] - met["Lambda"]) < 1e-9 and abs(a["E_gap"] - met["E_gap"]) < 1e-9 and a["identity_error"] < 1e-9
        a["official_error_2_mHa"] = met["error_2_mHa"]
        a["min_weight"] = float(w.min())
        a["negative_weight_fraction"] = float((w < 0).mean())
        an[name] = a
        if name in ("certified_100_11_127_37", "v4apex_60_tight_28_63_24"):
            keep[name] = (X, w, Wo)
        tlog("anatomy", name, {k: round(a[k], 6) for k in ("Lambda", "lambda_h1", "lambda_h2", "h1_negative_eigen_sum",
                                                           "h1_positive_eigen_sum", "quarter_W_squared", "slack_D",
                                                           "slack_one_body_2pos", "slack_two_body", "lambda_eff")})
    for name, folder in (("cold_60_28_63_24_gap_corrected", COLD60 / "gap_corrected"),
                         ("cold_83_11_127_37_gap_corrected", RUN83 / "runs" / "D" / "continuous" / "gap_corrected")):
        if not (folder / "o.npy").is_file():
            continue
        u, w = cold_state(folder)
        X, w, Wo = state_factors(u, w, np.load(folder / "o.npy"))
        a = lam_anatomy(X, w, Wo)
        a["e_c_mHa"] = Model(u, w).e_mHa()
        an[name] = a
        tlog("anatomy", name, {k: round(a[k], 6) for k in ("Lambda", "lambda_h1", "lambda_h2", "slack_D",
                                                           "slack_one_body_2pos", "slack_two_body", "lambda_eff", "e_c_mHa")})
    out["anatomy"] = an

    # ---- B2: the semidefinite class: K = h0 + M.I and its positive part
    ivec = pack(np.eye(N))
    MI = unpack(M @ ivec)
    tau = float(ivec @ (M @ ivec))
    K = H0 + MI
    evK = np.linalg.eigvalsh(K)
    posK = float(evK[evK > 0].sum())
    negK = float(-evK[evK < 0].sum())
    ev0 = np.linalg.eigvalsh(H0)
    out["semidefinite_class"] = {
        "tau_sum_trace_squared_exact_M": tau, "trace_h0": float(np.trace(H0)),
        "h0_eigen_min_max": [float(ev0[0]), float(ev0[-1])], "h0_positive_eigen_sum": float(ev0[ev0 > 0].sum()),
        "K_eigen_min_max": [float(evK[0]), float(evK[-1])], "K_positive_eigenvalues": int((evK > 0).sum()),
        "K_positive_eigen_sum": posK, "K_negative_eigen_sum": negK,
        "E_gap_at_omega_equal_trace": CONST + 2.0 * negK + 0.5 * tau,
        "E_gap_unconstrained_minimum_G0": CONST - 2.0 * float(np.trace(H0)) - 2.0 * tau,
        "slack_lower_bound_2posK": 2.0 * posK,
        "lambda_eff_bound_semidefinite_copies_exact_M": math.sqrt(E_GAP_FLOOR * (-CONST + 2.0 * posK)),
        "statement": "if every copy X_j is semidefinite and W_j has the opposite sign with |W_j| >= |tr X_j| (zero two-body slack), "
                     "then h1' = h0 + sum |W_j| |X_j| >= h0 + G.I, so the slack is at least 2 pos(h0 + G.I)",
    }
    for name, (X, w, Wo) in keep.items():
        t = np.trace(X, axis1=-2, axis2=-1)
        KG = H0 + np.einsum("rc,rcpq->pq", t, X)                 # h0 + G.I for the table's own two-body tensor
        e = np.linalg.eigvalsh(KG)
        out["semidefinite_class"]["K_G_positive_eigen_sum_" + name] = float(e[e > 0].sum())
    tlog("semidefinite class", {k: v for k, v in out["semidefinite_class"].items() if k != "statement"})

    # ---- B3: offsets-only refit at fixed two-body factors (convex slack, exact gradients)
    out["offset_refit"] = {}
    for name, (X, w, Wo) in keep.items():
        Wn, info = offsets_refit(X, w, Wo, an[name]["E_gap"])
        info["anatomy_after"] = lam_anatomy(X, w, Wn)
        out["offset_refit"][name] = info
        tlog("offset refit", name, info["start"], "->", info["end"], "it", info["iterations"])
        Wn2, info2 = offsets_refit(X, w, Wo, E_GAP_FLOOR + 1e-9)
        out["offset_refit"][name + "_gap_at_floor"] = info2
        tlog("offset refit to the floor", name, info2["end"])

    # ---- B3c: certified convex bounds: all offsets, all copy rotations, as a function of the two-body error spent
    lamM, VM = np.linalg.eigh(M)
    out["spectrum_M"] = {"min_eigenvalue": float(lamM[0]), "max_eigenvalue": float(lamM[-1]), "negative_eigenvalues": int((lamM < 0).sum()),
                         "norm_of_negative_part_mHa": 1e3 * float(np.sqrt(np.sum(lamM[lamM < 0] ** 2))),
                         "eigenvalues_above_1e-6": int((lamM > 1e-6).sum())}
    assert lamM[0] + EPS2 > 0.0
    pareto = []
    for eps_mHa in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0):
        lam_e = lamM + 1e-3 * eps_mHa
        sel = lam_e > 1e-12
        res = dual_bound(np.sqrt(lam_e[sel])[:, None] * VM[:, sel].T)
        row = {"error_spent_mHa": eps_mHa, "lambda_eff_certified_lower_bound": res["lambda_eff_lower_bound"],
               "best_relaxed_primal_lambda_eff": res["best_relaxed_primal_lambda_eff"],
               "slack_lower_bound_at_gap_floor_Ha": res["slack_lower_bound_at_gap_floor_Ha"],
               "E_gap_at_minimum": res["E_gap_at_minimum"], "minimum_gap_reachable_Ha": res["minimum_gap_reachable_Ha"],
               "active_mu_at_gap_floor": res["active_mu_at_gap_floor"],
               "max_certificate_grad_norm": max(rc["grad_norm"] for rc in res["per_mu"])}
        pareto.append(row)
        tlog("relaxed bound", row)
    del VM
    out["error_versus_lambda_eff_law"] = {
        "rows": pareto,
        "statement": "if error_2 <= eps then G <= M + eps I (operator order), hence |W|^2 >= <Y,(M + eps I)^-1 Y> and "
                     "lambda_eff >= the certified value of this row; conversely a table with lambda_eff below the row value "
                     "must have error_2 above the row's eps",
        "caveat": "the relaxation keeps only |W|^2 >= <Y,G^+ Y> and slack >= 2 pos(h1'); copy definiteness, rank and block structure are ignored"}
    dual = {}
    for name in ("certified_100_11_127_37", "v4apex_60_tight_28_63_24"):
        X, w, Wo = keep[name]
        dual["fixed_two_body_tensor_of_" + name] = dual_bound(pack(X.reshape(-1, N, N)), mus=np.geomspace(0.25, 2.0e3, 14))
        tlog("dual bound, fixed tensor of", name, {k: v for k, v in dual["fixed_two_body_tensor_of_" + name].items() if k != "per_mu"})
    out["dual_bound_fixed_tensor"] = dual

    # ---- B3d: chemistry witness on #100: same two-body words and weights, refitted offsets, fresh one-body rows
    from scipy.optimize import linear_sum_assignment
    t100 = load_table(C100)
    edges = t100["tree_edges"]
    X, w, Wo = keep["certified_100_11_127_37"]
    c11 = costs(11, 127, 37)

    def one_body_fit(Wmat, sweeps=3):
        """Nearest 7-bit rounding of the exact eigenvectors, then greedy exact +-1 word moves (no cluster rotations)."""
        h1p = H0 - np.einsum("rc,rcpq->pq", Wmat, X)
        evn, Vn = np.linalg.eigh(h1p)

        def e1_of(rows):
            i_, j_ = linear_sum_assignment(-np.abs(rows @ Vn))
            return float(np.linalg.norm((rows[i_].T * evn[j_]) @ rows[i_] - h1p))

        q1 = np.rint(angles(Vn.T.copy(), edges) / STEP).astype(np.int64) % 128
        rows1 = decode(q1, edges)
        e_round = e1_of(rows1)
        best1 = e_round
        for sweep in range(sweeps):
            improved = False
            for r_ in range(N):
                for k_ in range(NA):
                    for d_ in (1, -1):
                        q2 = q1[r_].copy()
                        q2[k_] = (q2[k_] + d_) % 128
                        old_row = rows1[r_].copy()
                        rows1[r_] = decode(q2[None], edges)[0]
                        val = e1_of(rows1)
                        if val < best1 - 1e-12:
                            best1 = val
                            q1[r_] = q2
                            improved = True
                        else:
                            rows1[r_] = old_row
            if not improved or best1 < 0.0190:
                break
        return q1, 1e3 * e_round, 1e3 * best1, float(np.sqrt(np.sum(evn * evn)))

    wit = {"certified_e1_mHa_with_the_extractor_of_98": CERT100["error_1_mHa"]}
    trials = [("control_certified_offsets", Wo, None)]
    Wn, info = offsets_refit(X, w, Wo, E_GAP_FLOOR + 1.4e-5)
    trials.append(("offsets_refit_free", Wn, info))
    h1n0 = info["start"]["h1_frobenius"]
    Wc, infoc = offsets_refit(X, w, Wo, E_GAP_FLOOR + 1.4e-5, h1_cap=h1n0)
    trials.append(("offsets_refit_same_one_body_size", Wc, infoc))
    for name, Wmat, inf in trials:
        q1, e_r, e_p, hn = one_body_fit(Wmat)
        words = t100["angle_words"].astype(np.int64).copy()
        words[:N] = q1
        H2n = Wmat + w.sum(1)
        m_w = official_metrics(words, w, H2n, edges)
        passes = bool(m_w["error_1_mHa"] <= 20.0 and m_w["error_2_mHa"] <= 20.0 and m_w["E_gap"] > E_GAP_FLOOR and m_w["Lambda"] > LAMBDA_FLOOR)
        m_keep = official_metrics(t100["angle_words"].astype(np.int64), w, H2n, edges)      # certified one-body words left in place
        dh = np.einsum("rc,rcpq->pq", Wmat - Wo, X)
        wit[name] = {"offset_refit": inf, "h1_frobenius_Ha": hn, "e1_nearest_rounding_mHa": e_r, "e1_greedy_polish_mHa": e_p,
                     "e1_with_the_certified_one_body_words_mHa": m_keep["error_1_mHa"],
                     "change_of_h1_prime_frobenius_Ha": float(np.linalg.norm(dh)),
                     "official_metrics": m_w, "all_chemistry_gates_pass": passes,
                     "score_if_loaders_stay_at_3603": score_of(m_w["lambda_eff"], c11["Q"], c11["T_nl"], 3603)}
        tlog("witness", name, "lambda_eff", round(m_w["lambda_eff"], 6), "e1 round/polish", round(e_r, 3), round(e_p, 3),
             "|h1|_F", round(hn, 4), "passes", passes)
        if name == "offsets_refit_free":
            np.savez(WORK / "witness100_offsets.npz", brot=np.int64(7), tree_edges=edges, angle_words=words.astype(np.uint8),
                     U=t100["U"], W=t100["W"], H2_I=H2n, H1_I=t100["H1_I"], Hsym_lower=t100["Hsym_lower"])
    wit["note"] = ("two-body words and weights are those of the certified table (error_2 unchanged); only offsets and the 76 one-body "
                   "rows change, so all 15 loaders would have to be recompiled; the greedy one-body polish used here is weaker than "
                   "the extractor of #88/#98 (see the control row)")
    out["witness_100_offsets_and_one_body"] = wit

    # ---- B4: Fock-space bound.  For every normalised Fock state Psi:  2 Lambda - E_gap + const >= <Psi| H_G |Psi>
    fk = Fock()
    rng = np.random.default_rng(3)
    # self-tests of the functional: one electron (no self-interaction), two electrons in one orbital, packed contraction
    v = rng.standard_normal(N)
    v /= np.linalg.norm(v)
    P1 = np.outer(v, v)
    Z = np.zeros((N, N))
    e1, _, _ = fk.energy(P1, Z)
    e1_direct = float(v @ (OEI + 0.5 * (1 - NELEC) * S_FIX) @ v + BETA1)
    e2, _, _ = fk.energy(P1, P1)
    pv = pack(P1)
    e2_direct = float(2.0 * v @ (OEI + 0.5 * (2 - NELEC) * S_FIX) @ v + pv @ (fk.Mu @ pv) + 2.0 * BETA1)
    Q_, _ = np.linalg.qr(rng.standard_normal((N, 9)))
    Pa, Pb = Q_[:, :5] @ Q_[:, :5].T, Q_[:, 3:9] @ Q_[:, 3:9].T
    e3, _, _ = fk.energy(Pa, Pb)
    Gp = fk.gamma_packed(Pa, Pb)
    e3_direct = float(np.sum(H0 * (Pa + Pb)) + 0.5 * np.sum(M * Gp))
    out["fock_selftest"] = {"one_electron_abs_error": abs(e1 - e1_direct), "two_electron_abs_error": abs(e2 - e2_direct),
                            "uhf_11_electrons_JK_vs_packed_contraction_abs_error": abs(e3 - e3_direct)}
    tlog("Fock self-test", out["fock_selftest"])
    assert max(out["fock_selftest"].values()) < 1e-8
    del Gp
    # identity <A> = <H_G> + (E_gap - const) on the certified table, same random determinant
    X, w, Wo = keep["certified_100_11_127_37"]
    a100 = an["certified_100_11_127_37"]
    h1p = H0 - np.einsum("rc,rcpq->pq", Wo, X)
    ev, V = np.linalg.eigh(h1p)
    g = Pa + Pb
    occ = np.einsum("pk,pq,qk->k", V, g, V)
    lcu1 = float(np.sum(np.where(ev < 0, -ev * (2.0 - occ), ev * occ)))
    Xf = X.reshape(-1, N, N)
    mean = np.einsum("jpq,pq->j", Xf, g) + Wo.ravel()
    var = sum(np.einsum("jpq,qr,jrs,sp->j", Xf, P, Xf, np.eye(N) - P, optimize=True) for P in (Pa, Pb))
    lcu = lcu1 + 0.5 * float(np.sum(mean ** 2 + var))
    hG = float(np.sum(H0 * g) + 0.5 * np.sum(np.einsum("jpq,pq->j", Xf, g) ** 2 + var))
    out["sos_identity_on_100"] = {"lcu_expectation": lcu, "H_G_plus_Egap_minus_const": hG + a100["E_gap"] - CONST,
                                  "abs_error": abs(lcu - hG - a100["E_gap"] + CONST), "two_Lambda": 2.0 * a100["Lambda"],
                                  "expectation_below_two_Lambda": bool(lcu <= 2.0 * a100["Lambda"])}
    tlog("SOS identity on #100", out["sos_identity_on_100"])
    assert out["sos_identity_on_100"]["abs_error"] < 1e-8
    del X, w, Wo, Xf

    sectors = []
    best = {"E": 0.0, "na": 0, "nb": 0, "P": (Z, Z)}
    todo = [(m, m) for m in range(1, N + 1)] + [(m, 0) for m in range(1, N + 1)] + [(m, m - 1) for m in range(2, N + 1)]
    for na, nb in todo:
        E, Pa, Pb, its = fk.anti_scf(na, nb)
        sectors.append([na, nb, E, its])
        if E > best["E"]:
            best = {"E": E, "na": na, "nb": nb, "P": (Pa, Pb)}
    sec = np.array([(s[0], s[1], s[2]) for s in sectors])
    closed = sec[sec[:, 0] == sec[:, 1]]
    out["fock_scan"] = {
        "sectors": len(sectors), "best_energy_above_vacuum_Ha": best["E"], "best_sector": [best["na"], best["nb"]],
        "closed_shell_profile_electrons_energy": [[int(2 * r[0]), float(r[2])] for r in closed[[0, 1, 2, 3, 4, 7, 11, 19, 37, 55, 56, 57, 65, 75]]],
        "high_spin_first8_electrons_energy": [[int(r[0]), float(r[2])] for r in sec[(sec[:, 1] == 0)][:8]],
        "sectors_above_vacuum": int((sec[:, 2] > 1e-9).sum()),
        "one_electron_top_eigenvalue": float(np.linalg.eigvalsh(OEI + 0.5 * (1 - NELEC) * S_FIX)[-1] + BETA1),
        "eta_sector_closed_shell_like_note": "the eta = 113 sector is odd; (57,56) is in the scan",
        "energy_57_56": float(sec[(sec[:, 0] == 57) & (sec[:, 1] == 56)][0, 2]),
    }
    # local refinement of the best determinant: neighbouring sectors started from it
    if best["E"] > 0:
        Gp = fk.gamma_packed(*best["P"])
        gnorm = float(np.linalg.norm(Gp))
        chk = float(np.sum(H0 * (best["P"][0] + best["P"][1])) + 0.5 * np.sum(M * Gp))
        del Gp
        D0 = best["E"]
        Deps = best["E"] - 0.5 * EPS2 * gnorm
    else:
        gnorm, chk, D0, Deps = 0.0, 0.0, 0.0, 0.0
    D_lb = max(0.0, Deps)
    out["fock_bound"] = {
        "theorem": "for every factorization and every normalised Fock state Psi: 2 Lambda - E_gap + const >= <Psi|H_G|Psi> "
                   ">= <Psi|H_M|Psi> - (error_2 / 2) |Gamma_Psi|_F ; the vacuum gives the universal floor",
        "best_determinant_energy_exact_M_Ha": D0, "packed_contraction_check_Ha": chk,
        "Gamma_norm_of_best_determinant": gnorm, "tolerance_term_at_20mHa_Ha": 0.5 * EPS2 * gnorm,
        "slack_lower_bound_exact_M_Ha": max(D0, 0.0), "slack_lower_bound_with_20mHa_tolerance_Ha": D_lb,
        "lambda_eff_lower_bound_exact_M": math.sqrt(E_GAP_FLOOR * (-CONST + max(D0, 0.0))),
        "lambda_eff_lower_bound_any_error_2_le_20mHa": math.sqrt(E_GAP_FLOOR * (-CONST + D_lb)),
        "Lambda_lower_bound_any_error_2_le_20mHa": 0.5 * (E_GAP_FLOOR - CONST + D_lb),
    }
    tlog("Fock scan", {k: v for k, v in out["fock_scan"].items() if not isinstance(v, list)})
    tlog("Fock bound", {k: v for k, v in out["fock_bound"].items() if k != "theorem"})
    del fk

    # ---- B5: what the multiplier is worth
    lam100 = CERT100["lambda_eff"]
    best_floor = max(out["fock_bound"]["lambda_eff_lower_bound_any_error_2_le_20mHa"],
                     out["error_versus_lambda_eff_law"]["rows"][-1]["lambda_eff_certified_lower_bound"])
    out["value"] = {
        "lambda_eff_100": lam100, "rigorous_floor": best_floor,
        "max_relative_gain_pct": 100.0 * (1.0 - best_floor / lam100),
        "max_score_gain_on_100": CERT100["score"] * (1.0 - best_floor / lam100),
        "score_100_at_floor": CERT100["score"] * best_floor / lam100,
        "universal_floor": floor_leff,
        "known_witnesses": {"cold_states_this_pipeline": 46.9200, "D_CHEM_0010_copy_rescaling_88_passing_tables": [46.8499, 46.8599, 46.8825],
                            "public_9_127_45_prior_measurement_not_reloaded_here": 46.862097},
    }
    tlog("value", out["value"])
    save_stage("B", out)


# =====================================================================================
# Stage C: Question 2a, D-CHEM-0033 diagnostics on the real 28/63/24 state and table of #60
# =====================================================================================
def read_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.readline().strip().split(",")
        for line in fh:
            parts = line.rstrip("\n").split(",")
            rows.append(dict(zip(head, parts)))
    return rows


def stiffness(U, W, edges):
    """Per-word isotropic stiffness h_jk = 4 |a_j|^2 m_jk (loss = h dtheta^2) and its ingredients."""
    a2 = carrier_of(U, W)
    mass = U ** 2 @ splitmass(edges).T
    return 4.0 * a2[:, None] * mass, a2, mass


def last_phase(folder):
    ph = [p_ for p_ in folder.iterdir() if p_.is_dir() and p_.name.startswith("phase")]
    return max(ph, key=lambda p_: int(p_.name[5:]))


def state_anatomy(folder, other_trees=None, tree=None):
    """Exact continuous error and the Bennett / price-law sums of a cold state on its lock tree (and on other trees)."""
    u, w = cold_state(folder)
    T = np.load(folder / "edges.npy") if tree is None else np.load(tree)
    m = Model(u, w)
    f = m.f()
    K = m.Y @ m.Y.T
    Rr, Bb, Cc = m.W.shape
    a2 = np.concatenate([np.einsum("bc,cd,bd->b", m.W[r], K[r * Cc:(r + 1) * Cc, r * Cc:(r + 1) * Cc], m.W[r]) for r in range(Rr)])
    del m, K
    unit = 1e6 * STEP * STEP / 12.0

    def sums(T_):
        mass = u ** 2 @ splitmass(T_).T
        h = 4.0 * a2[:, None] * mass
        return {"bennett_mHa2": float(unit * h.sum()), "price_law_mHa2": float(unit * price(h).sum()),
                "carrier_weighted_depth": float((a2[:, None] * mass).sum() / a2.sum())}

    res = {"folder": str(folder.relative_to(SOTA)).replace("\\", "/"), "shape": [Rr, Bb, Cc], "rows": Rr * Bb, "copies": Rr * Cc,
           "e_c_mHa": 1e3 * math.sqrt(f), "own_tree": sums(T)}
    if other_trees is not None:
        pq = (price(4.0 * a2)[:, None] * u ** 2).sum(0)
        cands = dict(other_trees)
        cands["balanced_by_index"] = tree_edges_from(balanced(list(range(N))))
        cands["huffman_price_weighted"] = tree_edges_from(huffman(pq))
        res["other_trees"] = {k: sums(T_) for k, T_ in cands.items()}
        kb = min(res["other_trees"], key=lambda k_: res["other_trees"][k_]["price_law_mHa2"])
        res["best_other_tree"] = kb
        res["best_other_tree_price_law_mHa2"] = res["other_trees"][kb]["price_law_mHa2"]
    return res


def tax_law():
    """Measured quantization tax of every lock and 64-wave probe on record against the price law of its cold state and tree."""
    r83, r98, r101 = RUN83 / "runs", RUN98 / "runs", RUN101 / "runs"
    cal = [
        # name, cold state folder (with the tree that was locked), measured table error by recipe (mHa), receipts of the runs
        ("60_28_63_24_k55_locktree", COLD60 / "phase5", {"old_pipeline_final": 19.009134383620214, "SHL320": 19.166218228708185}),
        ("60_26_63_25_k151_locktree", last_phase(RUN60 / "runs" / "B26" / "continuous"), {"old_pipeline_final": 20.780157}),
        ("60_10_127_41_k108_locktree", last_phase(RUN60 / "runs" / "R10" / "continuous"), {"old_pipeline_final": 21.043731}),
        ("83_11_127_37_k62_refined", r83 / "D" / "probe" / "refined", {"probe64": 20.929875, "SHL320": 19.018155, "SHL320_endgame": 18.773780942195416}),
        ("83_11_127_37_k62_protected", r83 / "D" / "probe" / "protected", {"probe64": 22.672078, "SHL320": 20.902054}),
        ("83_11_127_37_k62_native", r83 / "D" / "probe" / "native", {"probe64": 21.110270}),
        ("83_11_127_42_k55_protected", r83 / "A" / "probe" / "protected", {"probe64": 21.935998, "SHL320": 19.986051}),
        ("83_11_127_42_k55_refined", r83 / "A" / "probe" / "refined", {"probe64": 19.864268}),
        ("83_10_127_43_k62_protected", r83 / "B" / "probe" / "protected", {"probe64": 24.193966, "SHL320": 22.394286}),
        ("96_11_127_37_k137", RUN96 / "runs" / "depth" / "k137", {"SHL320": 18.01087709836893, "SHL1280": 17.72583009182956, "SHL1280_joint": 17.639197392716685}),
        ("98_11_127_37_k227", r98 / "depth" / "k227", {"SHL1280_joint": 17.420036102454}),
        ("98_9_127_48_k137", r98 / "depth9" / "k137", {"SHL320": 22.273566493883}),
        ("101_10_127_43_k167_archived", r101 / "T167_archived", {"probe64": 20.758908260887, "SHL1280": 18.649307336761, "SHL1280_joint": 18.580175701957}),
        ("101_10_127_43_k167_native", r101 / "T167_native", {"probe64": 22.169960886284}),
        ("101_10_127_43_k167_refined", r101 / "T167_refined", {"probe64": 21.575778117183}),
        ("101_10_127_43_k137_archived", r101 / "T137_archived", {"probe64": 21.120246593279}),
        ("101_10_127_43_k137_native", r101 / "T137_native", {"probe64": 22.329594156299}),
        ("101_10_127_43_k137_refined", r101 / "T137_refined", {"probe64": 21.561018309901}),
        ("101_9_127_48_k212_native", r101 / "T212_native", {"probe64": 24.592932419186}),
        ("101_9_127_48_k212_refined", r101 / "T212_refined", {"probe64": 24.479544344865}),
    ]
    lock60 = {"60_28_63_24_k55_locktree": RUN60 / "runs" / "B28" / "lock" / "tree_edges.npy",
              "60_26_63_25_k151_locktree": RUN60 / "runs" / "B26" / "lock" / "tree_edges.npy",
              "60_10_127_41_k108_locktree": RUN60 / "runs" / "R10" / "lock" / "tree_edges.npy"}
    trees = {"refined_98_R11": np.load(r98 / "depth" / "k227" / "edges.npy"),
             "archived_90_as_used_by_101": np.load(r101 / "T167_archived" / "edges.npy"),
             "lock_tree_of_60_28_63_24": np.load(lock60["60_28_63_24_k55_locktree"]),
             "training_tree_of_60_28_63_24": np.load(COLD60 / "phase5" / "edges.npy")}
    with_trees = {"98_11_127_37_k227", "101_10_127_43_k167_archived", "60_26_63_25_k151_locktree", "98_9_127_48_k137"}
    pts = {}
    for name, folder, meas in cal:
        if not (folder / "u.npy").is_file():
            pts[name] = {"missing": str(folder)}
            continue
        an = state_anatomy(folder, trees if name in with_trees else None, tree=lock60.get(name))
        an["measured_e2_mHa"] = meas
        an["measured_tax_mHa2"] = {k: v ** 2 - an["e_c_mHa"] ** 2 for k, v in meas.items()}
        an["tax_over_price_law"] = {k: v / an["own_tree"]["price_law_mHa2"] for k, v in an["measured_tax_mHa2"].items()}
        an["tax_over_bennett"] = {k: v / an["own_tree"]["bennett_mHa2"] for k, v in an["measured_tax_mHa2"].items()}
        pts[name] = an
        tlog("tax law", name, an["shape"], "e_c", round(an["e_c_mHa"], 4), "price", round(an["own_tree"]["price_law_mHa2"], 1),
             "tax", {k: round(v, 1) for k, v in an["measured_tax_mHa2"].items()},
             "ratio", {k: round(v, 3) for k, v in an["tax_over_price_law"].items()})
    out = {"points": pts}
    kap = {}
    for rec in ("probe64", "SHL320", "SHL320_endgame", "SHL1280", "SHL1280_joint", "old_pipeline_final"):
        vals = [(n_, a_["tax_over_price_law"][rec]) for n_, a_ in pts.items() if "tax_over_price_law" in a_ and rec in a_["tax_over_price_law"]]
        if vals:
            v = np.array([x[1] for x in vals])
            kap[rec] = {"n": len(v), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                        "spread_pct": float(100.0 * (v.max() - v.min()) / v.mean()), "points": dict(vals)}
    out["kappa_tax_over_price_law"] = kap
    # the same law with the plain Bennett sum instead of the price law (how much of the agreement the concave law buys)
    kb = {}
    for rec in ("probe64", "SHL320", "SHL1280_joint", "old_pipeline_final"):
        v = np.array([a_["tax_over_bennett"][rec] for a_ in pts.values() if "tax_over_bennett" in a_ and rec in a_["tax_over_bennett"]])
        if len(v):
            kb[rec] = {"n": len(v), "mean": float(v.mean()), "spread_pct": float(100.0 * (v.max() - v.min()) / v.mean())}
    out["kappa_tax_over_bennett"] = kb
    tlog("tax law kappa (tax / price law):", {k: (v["n"], round(v["mean"], 3), round(v["min"], 3), round(v["max"], 3)) for k, v in kap.items()},
         "against Bennett:", {k: (round(v["mean"], 5), round(v["spread_pct"], 1)) for k, v in kb.items()})
    # the price law ranks trees on one state: the three trees probed by #101 on the same cold state
    rk = {}
    for step in ("k137", "k167"):
        names = ["101_10_127_43_%s_%s" % (step, t_) for t_ in ("archived", "refined", "native")]
        if all("own_tree" in pts.get(n_, {}) for n_ in names):
            rk[step] = {n_.rsplit("_", 1)[1]: {"price_law_mHa2": pts[n_]["own_tree"]["price_law_mHa2"],
                                               "measured_probe64_tax_mHa2": pts[n_]["measured_tax_mHa2"]["probe64"]} for n_ in names}
            order_p = sorted(rk[step], key=lambda k_: rk[step][k_]["price_law_mHa2"])
            order_m = sorted(rk[step], key=lambda k_: rk[step][k_]["measured_probe64_tax_mHa2"])
            rk[step]["price_law_order"] = order_p
            rk[step]["measured_order"] = order_m
            rk[step]["price_law_ranks_trees_correctly"] = order_p == order_m
    out["tree_ranking_test_101"] = rk
    # what moves the tax: the price law of the state is almost shape-independent, the measured tax is not
    full = {n_: a_ for n_, a_ in pts.items() if "own_tree" in a_}
    pl = np.array([a_["own_tree"]["price_law_mHa2"] for a_ in full.values()])
    out["price_law_range_over_all_states_mHa2"] = [float(pl.min()), float(pl.max())]
    # scouts of #91 (30k steps, native comb tree on disk): the price a good tree would pay on these states
    sc = {}
    for name in ("22_63_26", "22_63_30", "14_95_31", "15_95_29", "28_47_28"):
        folder = RUN91 / "runs" / name / "s30000"
        if not (folder / "u.npy").is_file():
            continue
        an = state_anatomy(folder, trees)
        sc[name] = an
        tlog("scout", name, "e_c", round(an["e_c_mHa"], 4), "own (comb) tree price", round(an["own_tree"]["price_law_mHa2"], 1),
             "best tree", an["best_other_tree"], round(an["best_other_tree_price_law_mHa2"], 1))
    out["scouts_91"] = sc
    # how much a state-specific tree beats the generic candidates (the scouts only have generic candidates)
    out["own_tree_over_best_other_tree"] = {n_: a_["own_tree"]["price_law_mHa2"] / a_["best_other_tree_price_law_mHa2"]
                                            for n_, a_ in pts.items() if "best_other_tree_price_law_mHa2" in a_}
    # price law against training depth at fixed shape (own trees)
    out["price_law_versus_depth"] = {
        "11_127_37": {n_: [pts[n_]["e_c_mHa"], pts[n_]["own_tree"]["price_law_mHa2"]]
                      for n_ in ("83_11_127_37_k62_refined", "96_11_127_37_k137", "98_11_127_37_k227") if "own_tree" in pts.get(n_, {})},
        "10_127_43": {n_: [pts[n_]["e_c_mHa"], pts[n_]["own_tree"]["price_law_mHa2"]]
                      for n_ in ("83_10_127_43_k62_protected", "101_10_127_43_k137_archived", "101_10_127_43_k167_archived",
                                 "101_10_127_43_k137_refined", "101_10_127_43_k167_refined") if "own_tree" in pts.get(n_, {})},
        "9_127_48": {n_: [pts[n_]["e_c_mHa"], pts[n_]["own_tree"]["price_law_mHa2"]]
                     for n_ in ("98_9_127_48_k137", "101_9_127_48_k212_refined") if "own_tree" in pts.get(n_, {})}}
    tlog("own tree / best other tree:", {k: round(v, 3) for k, v in out["own_tree_over_best_other_tree"].items()},
         "depth:", out["price_law_versus_depth"])
    return out


def stage_C():
    out = {}
    u, w = cold_state(COLD60 / "phase5")
    shape = tuple(w.shape)
    Rr, Bb, Cc = shape
    t = load_table(T60["tight"])
    edges = t["tree_edges"]
    out["edges_equal_cold_vs_table"] = bool(np.array_equal(edges, np.load(COLD60 / "phase5" / "edges.npy")))
    mc = Model(u, w)
    f_c = mc.f()
    wq = t["angle_words"][N:].astype(np.int64)
    uq = decode(wq, edges)
    f_q = Model(uq, t["W"]).f()
    out["states"] = {"e_c_mHa": 1e3 * math.sqrt(f_c), "e2_table_mHa": 1e3 * math.sqrt(f_q),
                     "extra_quant_mHa2": 1e6 * (f_q - f_c), "extra_quant_mHa": 1e3 * math.sqrt(f_q - f_c),
                     "headroom_mHa2": 400.0 - 1e6 * f_q, "rows": Rr * Bb, "copies": Rr * Cc}
    ov = np.abs(np.einsum("ij,ij->i", u, uq))
    out["cold_vs_table"] = {"median_row_angle_deg": float(np.median(np.degrees(np.arccos(np.clip(ov, 0, 1))))),
                            "half_step_deg": float(np.degrees(STEP / 2))}
    tlog("states", out["states"], out["cold_vs_table"])

    # C1: fixed-frame ladder at the cold frames
    lad = frame_ladder(u, w, shape, nonneg_iter=120, rank_sweep=(22, 20, 18, 16))
    lad["e_trained_mHa"] = 1e3 * math.sqrt(f_c)
    out["fixed_frame_ladder_cold"] = lad
    tlog("ladder", lad)
    out["row_floor_of_the_table_rows_mHa"] = row_floor(uq)

    # C2: Bennett anatomy (isotropic row Hessian 8|a|^2, orthogonal tree chart): per word, per row, per batch
    h, a2, mass = stiffness(u, w, edges)
    unit = 1e6 * STEP * STEP / 12.0                     # h * E[err^2], err uniform in one step, mHa^2
    ben = unit * h
    tot = float(ben.sum())
    pr = unit * price(h)
    ptot = float(pr.sum())
    dep, nleaf = edge_depths(edges)
    flat = np.sort(ben.ravel())[::-1]
    cs = np.cumsum(flat) / tot
    pf = np.sort(pr.ravel())[::-1]
    pcs = np.cumsum(pf) / ptot
    need90 = [int(np.searchsorted(np.cumsum(np.sort(pr[j])[::-1]) / pr[j].sum(), 0.9) + 1) for j in range(Rr * Bb)]
    out["bennett_cold"] = {
        "isotropic_bennett_total_mHa2": tot, "isotropic_bennett_total_mHa": math.sqrt(tot),
        "price_law_total_mHa2": ptot,
        "carrier_weighted_depth": float((a2[:, None] * mass).sum() / a2.sum()),
        "pooled_entropy_bits": float(-(lambda q: (q * np.log2(q)).sum())((a2[:, None] * u ** 2).sum(0) / (a2[:, None] * u ** 2).sum())),
        "median_row_participation_ratio": float(np.median(1.0 / (u ** 4).sum(1))),
        "words": int(flat.size), "words_for_50pct": int(np.searchsorted(cs, 0.5) + 1), "words_for_80pct": int(np.searchsorted(cs, 0.8) + 1),
        "words_for_95pct": int(np.searchsorted(cs, 0.95) + 1),
        "price_share_of_softest_50pct_words": float(1.0 - pcs[int(0.5 * pf.size)]),
        "price_share_of_softest_68pct_words": float(1.0 - pcs[int(0.32 * pf.size)]),
        "words_per_row_for_90pct_of_row_price_median_p10_p90": [float(np.median(need90)), float(np.percentile(need90, 10)),
                                                               float(np.percentile(need90, 90))],
        "share_by_batch_bennett": [float(ben[:, 5 * k:5 * k + 5].sum() / tot) for k in range(15)],
        "share_by_batch_price": [float(pr[:, 5 * k:5 * k + 5].sum() / ptot) for k in range(15)],
        "share_by_edge_depth_price": {str(d): float(pr[:, dep == d].sum() / ptot) for d in sorted(set(dep.tolist()))},
        "edge_depth_by_batch": [dep[5 * k:5 * k + 5].tolist() for k in range(15)],
        "rows_gini": gini(ben.sum(1)),
    }
    tlog("bennett", {k: v for k, v in out["bennett_cold"].items() if not isinstance(v, (list, dict))})
    tlog("price share by batch", [round(x, 4) for x in out["bennett_cold"]["share_by_batch_price"]])
    np.savez(WORK / "stiff60.npz", h=h, a2=a2, theta=angles(u, edges))

    # tree quality: the tree used by #60 against generic candidates and the exact Huffman bound of the Bennett sum
    pooled = (a2[:, None] * u ** 2).sum(0)
    pq = (price(4.0 * a2)[:, None] * u ** 2).sum(0)
    cands = {"tree_of_60": edges, "balanced_by_index": tree_edges_from(balanced(list(range(N)))),
             "balanced_on_60_leaf_order": tree_edges_from(balanced(leaf_order(edges))),
             "huffman_pooled_carrier": tree_edges_from(huffman(pooled)), "huffman_price_weighted": tree_edges_from(huffman(pq))}
    out["tree_candidates_cold_60"] = {k: tree_sums(u, a2, T_) for k, T_ in cands.items()}
    b60 = out["tree_candidates_cold_60"]["tree_of_60"]
    out["tree_headroom_cold_60"] = {
        "bennett_huffman_over_tree_of_60": out["tree_candidates_cold_60"]["huffman_pooled_carrier"]["bennett_mHa2"] / b60["bennett_mHa2"],
        "best_candidate_price_over_tree_of_60": min(v["price_law_mHa2"] for v in out["tree_candidates_cold_60"].values()) / b60["price_law_mHa2"]}
    tlog("trees", {k: (round(v["bennett_mHa2"]), round(v["price_law_mHa2"], 1)) for k, v in out["tree_candidates_cold_60"].items()},
         out["tree_headroom_cold_60"])

    # same anatomy on the cold (11,127,37) state of #83 for a like-for-like comparison
    u83, w83 = cold_state(COLD83)
    e83 = np.load(COLD83 / "edges.npy")
    h83, a283, mass83 = stiffness(u83, w83, e83)
    pr83 = unit * price(h83)
    out["bennett_cold_83_reference"] = {
        "e_c_mHa": Model(u83, w83).e_mHa(), "isotropic_bennett_total_mHa2": float(unit * h83.sum()),
        "price_law_total_mHa2": float(pr83.sum()),
        "share_by_batch_price": [float(pr83[:, 5 * k:5 * k + 5].sum() / pr83.sum()) for k in range(15)],
        "measured_extra_quant_mHa2_83_SHL320_endgame": 18.773780942195416 ** 2 - Model(u83, w83).e_mHa() ** 2,
    }
    out["bennett_ratio_60_over_83"] = {"isotropic": tot / float(unit * h83.sum()), "price_law": ptot / float(pr83.sum()),
                                       "measured_extra_quant": out["states"]["extra_quant_mHa2"]
                                       / out["bennett_cold_83_reference"]["measured_extra_quant_mHa2_83_SHL320_endgame"]}
    tlog("bennett #83 reference", {k: v for k, v in out["bennett_cold_83_reference"].items() if not isinstance(v, list)},
         out["bennett_ratio_60_over_83"])
    del u83, w83, h83

    # C3: is the cold state converged? a short exact continuation on one core
    mm, hist = relax(u, w, maxiter=70, nonneg=True)
    hs = [1e3 * math.sqrt(x) for x in hist]
    out["cpu_continuation_of_cold_state"] = {"evaluations": len(hs), "e_start_mHa": hs[0], "e_end_mHa": mm.e_mHa(),
                                             "e_at_20_40_60_evals_mHa": [hs[min(k, len(hs) - 1)] for k in (20, 40, 60)],
                                             "drop_mHa2": hs[0] ** 2 - mm.e_mHa() ** 2}
    tlog("continuation", out["cpu_continuation_of_cold_state"])
    del mm

    # C4: training records: depth law of the sister shape 26/63/25 (same schedule) and of (11,127,37)
    rows = read_csv(RUN60 / "continuous.csv")
    traj = {}
    for r in rows:
        if r["tag"] == "extend":
            traj.setdefault(r["run"].split("/")[1], []).append([int(r["accepted"]), float(r["raw_e_c_mHa"]), float(r["gamma"])])
    b26, b28 = np.array(traj["B26"]), np.array(traj["B28"])
    ratio = b28[:, 1] / b26[:len(b28), 1]
    r96 = json.loads((RUN96 / "RESULTS.json").read_text(encoding="utf-8"))
    r98 = json.loads((RUN98 / "RESULTS.json").read_text(encoding="utf-8"))
    d11 = [[int(c["steps"]), float(c["e_c_mHa"])] for c in r96["stage1"]["continuous"]] + \
          [[int(c["steps"]), float(c["e_c_mHa"])] for c in r98["track1"]["continuous"][1:]]
    d11 = np.array(d11)
    # tail law e = e_inf + c * steps^-p fitted on the 26/63/25 gamma = 0 tail and on (11,127,37)
    def tail_fit(pts, p):
        A_ = np.c_[np.ones(len(pts)), pts[:, 0] ** (-p)]
        coef = np.linalg.lstsq(A_, pts[:, 1], rcond=None)[0]
        return coef, float(np.sqrt(np.mean((A_ @ coef - pts[:, 1]) ** 2)))

    fits = {}
    g0 = b26[b26[:, 2] == 0.0]
    for p in (0.5, 1.0, 2.0):
        c26, r26 = tail_fit(g0[:, :2], p)
        c11, r11 = tail_fit(d11, p)
        fits["power_%g" % p] = {
            "b26_e_inf": float(c26[0]), "b26_rms": r26, "b26_at_227k": float(c26[0] + c26[1] * 227000.0 ** (-p)),
            "b26_at_500k": float(c26[0] + c26[1] * 500000.0 ** (-p)),
            "r11_e_inf": float(c11[0]), "r11_rms": r11, "r11_at_500k": float(c11[0] + c11[1] * 500000.0 ** (-p))}
    k_ratio = float(ratio[-1])
    proj = {}
    for p, v in fits.items():
        proj[p] = {"e_c_28_63_24_at_151k": k_ratio * float(b26[-1, 1]), "e_c_28_63_24_at_227k": k_ratio * v["b26_at_227k"],
                   "e_c_28_63_24_at_500k": k_ratio * v["b26_at_500k"]}
    out["depth_law"] = {
        "b28_trajectory_steps_e_gamma": b28, "b26_trajectory_steps_e_gamma": b26,
        "ratio_b28_over_b26_same_steps": ratio, "r11_trajectory_steps_e": d11, "tail_fits": fits,
        "projection_28_63_24": proj,
        "last_10k_steps_of_60_drop_mHa": float(b28[-2, 1] - b28[-1, 1]),
        "note": "28/63/24 stopped at 55,500 steps with gamma annealed to 0 only for the last 10,000; its sister 26/63/25 "
                "continued at gamma = 0 to 151,500 steps; the ratio of the two trajectories is stable",
    }
    tlog("depth law", {"ratio": [round(x, 4) for x in ratio], "proj": proj})

    # C5: locking law on (11,127,37): same continuous state, SHL320 vs SHL1280, then the joint refit
    s2 = r96["stage2"]
    ec96 = float(s2["source_e_c_mHa"])
    e320 = float(s2["SHL320_deep"][-1]["e2_mHa"])
    e1280 = float(s2["SHL1280_early"][-1]["e2_mHa"])
    lock = {
        "r11_96_source_e_c_mHa": ec96, "r11_96_SHL320_e2_mHa": e320, "r11_96_SHL1280_e2_mHa": e1280,
        "r11_96_extra_SHL320_mHa2": e320 ** 2 - ec96 ** 2, "r11_96_extra_SHL1280_mHa2": e1280 ** 2 - ec96 ** 2,
        "r11_SHL1280_over_SHL320_extra_ratio": (e1280 ** 2 - ec96 ** 2) / (e320 ** 2 - ec96 ** 2),
        "r11_96_joint_refit_e2_mHa": 17.639197392716685, "r11_96_extra_after_joint_mHa2": 17.639197392716685 ** 2 - ec96 ** 2,
        "r11_98_e_c_mHa": float(r98["track1"]["continuous"][-1]["e_c_mHa"]),
        "r11_98_joint_refit_e2_mHa": 17.420036102454,
        "r11_83_extra_SHL320_endgame_mHa2": out["bennett_cold_83_reference"]["measured_extra_quant_mHa2_83_SHL320_endgame"],
    }
    lock["r11_98_extra_after_joint_mHa2"] = lock["r11_98_joint_refit_e2_mHa"] ** 2 - lock["r11_98_e_c_mHa"] ** 2
    lock["r11_98_headroom_mHa2"] = 400.0 - lock["r11_98_joint_refit_e2_mHa"] ** 2
    lock["joint_over_lock_extra_ratio_96"] = lock["r11_96_extra_after_joint_mHa2"] / lock["r11_96_extra_SHL1280_mHa2"]
    lk = json.loads((RUN60 / "runs" / "B28" / "lock" / "report.json").read_text(encoding="utf-8")) if (RUN60 / "runs" / "B28" / "lock" / "report.json").is_file() else {}
    lock["b28_60_lock_report_passes"] = lk.get("passes")
    e60_320 = 19.166218
    ex60_lock = e60_320 ** 2 - out["states"]["e_c_mHa"] ** 2
    ex60_final = out["states"]["extra_quant_mHa2"]
    lock["b28_60_extra_SHL320_lock_mHa2"] = ex60_lock
    lock["b28_60_extra_final_tight_mHa2"] = ex60_final
    out["locking_law"] = lock
    # projection for 28/63/24 with the #96/#98 recipe (gamma = 0 depth + SHL1280 + joint refit)
    f_wave = lock["r11_SHL1280_over_SHL320_extra_ratio"]
    scen = {}
    for label, ec in (("as_trained_55k", out["states"]["e_c_mHa"]),
                      ("depth_151k", proj["power_1"]["e_c_28_63_24_at_151k"]),
                      ("depth_227k_power1", proj["power_1"]["e_c_28_63_24_at_227k"]),
                      ("depth_227k_power0.5", proj["power_0.5"]["e_c_28_63_24_at_227k"]),
                      ("depth_227k_power2", proj["power_2"]["e_c_28_63_24_at_227k"]),
                      ("depth_500k_power1", proj["power_1"]["e_c_28_63_24_at_500k"])):
        for wl, ex in (("SHL320_as_60", ex60_final), ("SHL1280_joint", min(ex60_final, ex60_lock * f_wave * lock["joint_over_lock_extra_ratio_96"]))):
            e2sq = ec ** 2 + ex
            scen[label + "__" + wl] = {"e_c_mHa": ec, "extra_mHa2": ex, "e2_mHa": math.sqrt(e2sq), "headroom_mHa2": 400.0 - e2sq}
    # a better tree: the price-law ratio of the best generic candidate (the refined trees of #83/#90 did better than these)
    f_tree = min(1.0, out["tree_headroom_cold_60"]["best_candidate_price_over_tree_of_60"])
    base = scen["depth_227k_power1__SHL1280_joint"]
    ex_t = base["extra_mHa2"] * f_tree
    scen["depth_227k_power1__SHL1280_joint_refined_tree"] = {"e_c_mHa": base["e_c_mHa"], "extra_mHa2": ex_t,
                                                               "e2_mHa": math.sqrt(base["e_c_mHa"] ** 2 + ex_t),
                                                               "headroom_mHa2": 400.0 - base["e_c_mHa"] ** 2 - ex_t,
                                                               "tree_price_factor": f_tree}
    out["projection_gamma0_SHL1280"] = {
        "scenarios": scen, "headroom_60_actual_mHa2": out["states"]["headroom_mHa2"],
        "headroom_r11_98_measured_mHa2": lock["r11_98_headroom_mHa2"],
        "central": scen["depth_227k_power1__SHL1280_joint"],
        "gain_central_vs_60_mHa2": scen["depth_227k_power1__SHL1280_joint"]["headroom_mHa2"] - out["states"]["headroom_mHa2"],
        "status": "PROJECTED from VERIFIED receipts of #60, #96 and #98; no 28/63/24 table was retrained here",
    }
    tlog("projection", out["projection_gamma0_SHL1280"]["central"], "gain", out["projection_gamma0_SHL1280"]["gain_central_vs_60_mHa2"])
    del mc, u, w, uq
    # C6: the tax law across shapes and trees
    out["tax_law"] = tax_law()
    # what a state-aligned tree could add on 28/63/24: the three trees that #101 probed on one R10 state, same budget
    tp = out["tax_law"]["points"]
    try:
        pa, pr_, pn = (tp["101_10_127_43_k167_" + t_]["measured_tax_mHa2"]["probe64"] for t_ in ("archived", "refined", "native"))
        base = out["projection_gamma0_SHL1280"]["central"]
        wi = {"probe_tax_archived_refined_native_mHa2": [pa, pr_, pn], "factor_archived_over_refined": pa / pr_,
              "factor_archived_over_native": pa / pn}
        for tag, fct in (("if_the_60_lock_tree_is_like_refined", pa / pr_), ("if_the_60_lock_tree_is_like_native", pa / pn)):
            wi["headroom_mHa2_" + tag] = 400.0 - base["e_c_mHa"] ** 2 - fct * base["extra_mHa2"]
        wi["status"] = ("PROJECTED what-if: the tree effect was measured with 64-wave probes on 10/127/43 only; "
                        "no aligned tree exists for 28/63/24")
        out["projection_gamma0_SHL1280"]["aligned_tree_what_if"] = wi
        tlog("aligned tree what-if", wi)
    except KeyError:
        pass
    save_stage("C", out)


# =====================================================================================
# Stage D: Question 2b, the D-CHEM-0026 family on 28/63/24
# =====================================================================================
BANK_BITS = 480                       # 16 addresses x 30 effective bits of one transition
ORDER26 = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15]
PRIORITY26 = [6 * j + b for b in (5, 4, 3, 2, 1, 0) for j in range(5)]
CH_MASK = [1, 2, 4, 8, 16, 96]        # channel 5 moves bits 5 and 6 together (sign gauge)


def family_bits(kind):
    """Free bits of one transition on one bank of 16 addresses (30 effective output bits per address)."""
    if kind == "free":
        return BANK_BITS
    if isinstance(kind, (int, np.integer)) or str(kind).isdigit():
        m = int(kind)
        return 16 * m + (30 - m)                       # 30-m lane checks, syndrome free per bank
    if kind in ("omega", "L12"):
        return BANK_BITS - 3 * 30                      # three four-address checks: 13 free rows of 16
    if kind in ("local", "d80"):
        return 15 + 80                                 # D-CHEM-0026 family, L16 = 8, d = 80
    if isinstance(kind, tuple) and kind[0] == "d26":
        return 15 + int(kind[1])                       # offset shared by two banks + d local coefficients
    raise ValueError(kind)


def removed_fraction(followers):
    """Share of the 15 x 480 bits per bank that a follower map removes (B0 and leaders are free)."""
    return sum(BANK_BITS - family_bits(v) for v in followers.values()) / (15.0 * BANK_BITS)


def d26_patterns(L):
    def expand(wd):
        return sum(1 << i for i in range(16) if (i & wd) == wd)

    out = []
    for m in ORDER26[:L]:
        a = 65535 ^ expand(m)
        if bin(m).count("1") > 1 and m != 15:
            a ^= expand((~m & 15) & -(~m & 15))
        out.append(a)
    return out


def d26_codes(d, L):
    """Per output channel (6 j + b): all 16-row bit planes the 'local' family of D-CHEM-0026 can write."""
    P = d26_patterns(L)
    rows = [[] for _ in range(30)]
    for i in range(d):
        rows[PRIORITY26[i % 30]].append(P[((i % 30) + (i // 30)) % L])
    codes = []
    for row in rows:
        c = [0]
        for p in row:
            c = c + [x ^ p for x in c]
        assert len(set(c)) == len(c) and 65535 not in c
        codes.append(np.array(c, dtype=np.int64))
    return codes, [len(r) for r in rows]


_BITS16 = ((np.arange(65536)[:, None] >> np.arange(16)) & 1).astype(np.int64)
_POP16 = _BITS16.sum(1)


def d26_project(words, codes, hw, weighted, transitions, first_bank=6, sweeps=2):
    """Put the XOR between consecutive 5-word batches into the family, bank by bank.

    The target of transition k is the original batch k (no drift): delta = new_k xor new_{k-1}.
    weighted=False reproduces the Hamming-nearest fit of D-CHEM-0026; weighted=True refines every
    channel by the stiffness-weighted squared circular word error (coordinate descent, MSB first)."""
    A = words.shape[0]
    nb = A // 16
    assert A % 16 == 0
    out = words.copy()
    banks = np.arange(first_bank, nb)
    par = banks >> 1
    upar, pinv = np.unique(par, return_inverse=True)
    lsl = slice(16 * first_bank, 16 * nb)
    lb = np.arange(16)
    stats = {"words": 0, "changed": 0, "abs_ticks": 0.0}
    for k in transitions:
        for j in range(5):
            T = words[lsl, 5 * k + j].reshape(-1, 16)
            Pv = out[lsl, 5 * (k - 1) + j].reshape(-1, 16)
            Hw = hw[lsl, 5 * k + j].reshape(-1, 16) if hw is not None else None
            goal = T ^ Pv
            assert np.all(((goal >> 6) & 1) == ((goal >> 5) & 1))
            planes = np.zeros((len(banks), 6), dtype=np.int64)
            cands = []
            for b in range(6):
                cb = codes[6 * j + b]
                cand = np.concatenate([cb, cb ^ 65535])                      # offset 0, then offset 1
                cands.append(cand)
                g = (((goal >> b) & 1) << lb).sum(1)
                dist = _POP16[g[:, None] ^ cand[None, :]].reshape(len(banks), 2, len(cb))
                mo = dist.min(2)
                tot = np.zeros((len(upar), 2))
                np.add.at(tot, pinv, mo)
                off = tot.argmin(1)[pinv]
                ci = dist[np.arange(len(banks)), off].argmin(1)
                planes[:, b] = cand[off * len(cb) + ci]
            if weighted:
                for _ in range(sweeps):
                    for b in (5, 4, 3, 2, 1, 0):
                        cand = cands[b]
                        nc = len(cand) // 2
                        base = np.zeros_like(T)
                        for b2 in range(6):
                            if b2 != b:
                                base |= _BITS16[planes[:, b2]] * CH_MASK[b2]
                        new = Pv[:, None, :] ^ (base[:, None, :] | (_BITS16[cand][None, :, :] * CH_MASK[b]))
                        err = ((new - T[:, None, :] + 64) % 128) - 64
                        cost = (Hw[:, None, :] * err * err).sum(2).reshape(len(banks), 2, nc)
                        mo = cost.min(2)
                        tot = np.zeros((len(upar), 2))
                        np.add.at(tot, pinv, mo)
                        off = tot.argmin(1)[pinv]
                        ci = cost[np.arange(len(banks)), off].argmin(1)
                        planes[:, b] = cand[off * nc + ci]
            delta = np.zeros_like(T)
            for b in range(6):
                delta |= _BITS16[planes[:, b]] * CH_MASK[b]
            new = Pv ^ delta
            out[lsl, 5 * k + j] = new.reshape(-1)
            err = ((new - T + 64) % 128) - 64
            stats["words"] += int(err.size)
            stats["changed"] += int((err != 0).sum())
            stats["abs_ticks"] += float(np.abs(err).sum())
    stats["changed_fraction"] = stats["changed"] / max(stats["words"], 1)
    stats["mean_abs_ticks"] = stats["abs_ticks"] / max(stats["words"], 1)
    return out, stats


def family_membership(words, codes, first_bank=6):
    """Share of (bank, channel) bit planes of the real transitions that already are family members."""
    A = words.shape[0]
    nb = A // 16
    lsl = slice(16 * first_bank, 16 * nb)
    lb = np.arange(16)
    per_k = []
    for k in range(1, 15):
        ok = 0
        tot = 0
        for j in range(5):
            goal = (words[lsl, 5 * k + j] ^ words[lsl, 5 * (k - 1) + j]).reshape(-1, 16)
            for b in range(6):
                cb = codes[6 * j + b]
                cand = np.concatenate([cb, cb ^ 65535])
                g = (((goal >> b) & 1) << lb).sum(1)
                ok += int(np.isin(g, cand).sum())
                tot += len(g)
        per_k.append(ok / tot)
    return per_k


def gf2_rank(rows):
    """Rank over GF(2) of integer bit-vectors."""
    piv = {}
    r = 0
    for x in rows:
        x = int(x)
        while x:
            t_ = x.bit_length() - 1
            if t_ not in piv:
                piv[t_] = x
                r += 1
                break
            x ^= piv[t_]
    return r


def table_structure(words):
    """Per transition: GF(2) rank of the 30 effective output channels and the within-bank variation rank."""
    A = words.shape[0]
    w = words.astype(np.int64)
    res = []
    for k in range(1, 15):
        cols = []
        for j in range(5):
            dj = w[:, 5 * k + j] ^ w[:, 5 * (k - 1) + j]
            for b in range(6):
                cols.append(((dj >> b) & 1))
        cols = np.array(cols)                                              # (30, A)
        # centre on pure functions of the bank index (free affine syndromes): xor with the first row of the bank
        cen = cols ^ np.repeat(cols[:, ::16], 16, axis=1)[:, :A]
        col_ints = [int("".join(map(str, c[::-1].tolist())), 2) for c in cen]
        m_rank = gf2_rank(col_ints)
        L16 = []
        for bk in range(A // 16):
            rows = cen[:, 16 * bk:16 * bk + 16].T                          # (16, 30)
            L16.append(gf2_rank([int("".join(map(str, r_[::-1].tolist())), 2) for r_ in rows]))
        res.append({"transition": k, "lane_rank_m": m_rank, "L16_median": float(np.median(L16)), "L16_min": int(min(L16)),
                    "L16_max": int(max(L16))})
    return res


def exchange_rates():
    """Measured chemistry of every follower map tried by #96 and #98 on (11,127,37) (their own receipts)."""
    out = {"arms": []}
    r96 = json.loads((RUN96 / "RESULTS.json").read_text(encoding="utf-8"))
    r98 = json.loads((RUN98 / "RESULTS.json").read_text(encoding="utf-8"))
    base = {"96": 17.639197392716685, "98": 17.420036102454}
    design98 = {a["design"]: a["followers"] for a in r98["arms"]}
    recs = []
    for a in r96["stage3"]:
        recs.append(("96", a["arm"], a["cohort"], a["batches"], a["e1_mHa"], a["e2_mHa"], a["passes"]))
    for a in r96["continuations"]:
        recs.append(("96", a["arm"], "continuation", a["batches"], a["e1_mHa"], a["e2_mHa"], a["passes"]))
    for a in r98["arms"]:
        recs.append(("98", a["arm"], "arms", a["followers"], a["e1_mHa"], a["e2_mHa"], a["passes"]))
    for a in r98["extensions"]:
        if a["design"] in design98:
            recs.append(("98", a["extension"], "extension", design98[a["design"]], a["e1_mHa"], a["e2_mHa"], a["passes"]))
    for run, name, cohort, fol, e1, e2, ok in recs:
        if cohort == "development":
            continue                                    # SHL320 controls sit on a different base grid
        kinds = {}
        for v in fol.values():
            kinds[str(v)] = kinds.get(str(v), 0) + 1
        out["arms"].append({"run": run, "arm": name, "cohort": cohort, "followers": kinds,
                            "removed_fraction": removed_fraction(fol), "e1_mHa": e1, "e2_mHa": e2,
                            "delta_e2_sq_vs_unconstrained_mHa2": e2 ** 2 - base[run] ** 2, "passes": bool(ok)})
    arms = out["arms"]
    ok2 = [a for a in arms if a["e2_mHa"] <= 20.0]
    bad2 = [a for a in arms if a["e2_mHa"] > 20.0]
    out["count"] = len(arms)
    out["unconstrained_base_e2_mHa"] = base
    out["unconstrained_headroom_mHa2"] = {k: 400.0 - v ** 2 for k, v in base.items()}
    out["max_removed_fraction_with_e2_below_20"] = max(a["removed_fraction"] for a in ok2)
    out["max_removed_fraction_all_gates_pass"] = max(a["removed_fraction"] for a in arms if a["passes"])
    out["best_e2_by_removed_fraction"] = {}
    for a in arms:
        key = "%.4f" % a["removed_fraction"]
        cur = out["best_e2_by_removed_fraction"].get(key)
        if cur is None or a["e2_mHa"] < cur["e2_mHa"]:
            out["best_e2_by_removed_fraction"][key] = {"arm": a["arm"], "run": a["run"], "followers": a["followers"],
                                                       "e2_mHa": a["e2_mHa"], "passes": a["passes"],
                                                       "delta_e2_sq_mHa2": a["delta_e2_sq_vs_unconstrained_mHa2"]}
    out["best_e2_by_removed_fraction"] = dict(sorted(out["best_e2_by_removed_fraction"].items()))
    out["arms_with_e2_above_20"] = len(bad2)
    # typical price per follower kind: non-negative least squares on the best table of each distinct map
    best_by_map = {}
    for a in arms:
        key = json.dumps(a["followers"], sort_keys=True) + a["run"]
        if key not in best_by_map or a["e2_mHa"] < best_by_map[key]["e2_mHa"]:
            best_by_map[key] = a
    kinds = sorted({k for a in best_by_map.values() for k in a["followers"]})
    Amat = np.array([[a["followers"].get(k, 0) for k in kinds] for a in best_by_map.values()], dtype=float)
    y = np.array([max(a["delta_e2_sq_vs_unconstrained_mHa2"], 0.0) for a in best_by_map.values()])
    from scipy.optimize import nnls
    coef, rn = nnls(Amat, y)
    out["nnls_price_per_follower_mHa2"] = {k: float(c) for k, c in zip(kinds, coef)}
    out["nnls_rms_residual_mHa2"] = float(rn / math.sqrt(len(y)))
    out["nnls_maps"] = len(y)
    # the same on the feasible frontier only (tables with error_2 <= 20.05 mHa): the headroom they consumed
    fr = [a for a in best_by_map.values() if a["e2_mHa"] <= 20.05]
    Af = np.array([[a["followers"].get(k, 0) for k in kinds] for a in fr], dtype=float)
    yf = np.array([max(a["delta_e2_sq_vs_unconstrained_mHa2"], 0.0) for a in fr])
    cf, rnf = nnls(Af, yf)
    out["frontier_price_per_follower_mHa2"] = {k: float(c) for k, c in zip(kinds, cf) if Af[:, kinds.index(k)].sum() > 0}
    out["frontier_rms_residual_mHa2"] = float(rnf / math.sqrt(len(yf)))
    out["frontier_maps"] = len(yf)
    out["frontier_examples"] = [{"arm": a["arm"], "run": a["run"], "followers": a["followers"], "e2_mHa": a["e2_mHa"],
                                 "passes": a["passes"], "headroom_used_mHa2": a["delta_e2_sq_vs_unconstrained_mHa2"]}
                                for a in sorted(fr, key=lambda a_: a_["delta_e2_sq_vs_unconstrained_mHa2"])]
    out["bits_removed_per_bank_by_kind"] = {k: BANK_BITS - family_bits(int(k) if k.isdigit() else k) for k in kinds}
    out["frontier_price_per_removed_bit_mHa2"] = {
        k: float(c) / (BANK_BITS - family_bits(int(k) if k.isdigit() else k))
        for k, c in out["frontier_price_per_follower_mHa2"].items()}
    # how the price of the L12 family grows with its count (every map with four L12 followers failed)
    by_L = {}
    for a in best_by_map.values():
        nL_ = a["followers"].get("omega", 0)
        cur = by_L.get(nL_)
        if cur is None or a["delta_e2_sq_vs_unconstrained_mHa2"] < cur["headroom_used_mHa2"]:
            by_L[nL_] = {"arm": a["arm"], "run": a["run"], "followers": a["followers"], "e2_mHa": a["e2_mHa"],
                         "passes": a["passes"], "headroom_used_mHa2": a["delta_e2_sq_vs_unconstrained_mHa2"]}
    out["cheapest_map_by_number_of_L12_followers"] = {str(k): v for k, v in sorted(by_L.items())}
    out["maps_with_four_L12_followers"] = {
        "count": sum(1 for a in best_by_map.values() if a["followers"].get("omega", 0) >= 4),
        "passing": sum(1 for a in best_by_map.values() if a["followers"].get("omega", 0) >= 4 and a["passes"]),
        "smallest_headroom_used_mHa2": min([a["delta_e2_sq_vs_unconstrained_mHa2"] for a in best_by_map.values()
                                            if a["followers"].get("omega", 0) >= 4] or [float("nan")])}
    out["nnls_price_per_percent_of_table_bits_mHa2"] = {
        k: float(c) / (100.0 * (BANK_BITS - family_bits(int(k) if k.isdigit() else k)) / (15.0 * BANK_BITS))
        for k, c in zip(kinds, coef)}
    return out


def rd_curve(h, th):
    """Ideal per-word bit allocation (Lagrangian optimum) for the uncompensated loss sum h (theta - Q_b(theta))^2."""
    t = (th + np.pi / 2) % np.pi - np.pi / 2                 # sign gauge: one free bit per angle
    hh = h.ravel()
    tt = t.ravel()
    dtab = np.empty((hh.size, 7))
    for b in range(7):
        st = np.pi / (2 ** b)
        r = tt - np.rint(tt / st) * st
        dtab[:, b] = hh * r * r
    full = float(dtab[:, 6].sum())
    pts = []
    for mu in np.geomspace(1e-16, 1e-3, 131):
        cost = dtab + mu * np.arange(7)[None, :]
        b = cost.argmin(1)
        pts.append((float(b.sum()) / (6.0 * hh.size), float(dtab[np.arange(hh.size), b].sum()) / full))
    pts = np.array(sorted(set(pts)))
    return pts, full, float(dtab[:, 5].sum()) / full, float(dtab[:, 4].sum()) / full


def stage_D():
    out = {}
    # ---- D1: exact bit ledger of the loader families
    kinds = ["free", 22, 20, 18, 16, "L12", "d80", ("d26", 125), ("d26", 186), ("d26", 120), ("d26", 180)]
    out["bits_per_bank_of_16_and_transition"] = {str(k): family_bits(k) for k in kinds}
    out["kept_fraction_per_transition"] = {str(k): family_bits(k) / BANK_BITS for k in kinds}
    maps = {"certified_100_4xm20_3xL12": {4: 20, 5: 20, 7: 20, 8: 20, 10: "L12", 12: "L12", 14: "L12"},
            "96_A1fit_8xm20": {k: 20 for k in (4, 5, 7, 8, 10, 11, 13, 14)},
            "96_A2fit_10xm22": {k: 22 for k in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14)},
            "96_A3wfit_7xm18_missed": {k: 18 for k in (2, 4, 6, 8, 10, 12, 14)},
            "96_B3fit_2xm22_3xm20_1xd80": {4: 22, 6: 22, 8: 20, 10: 20, 12: 20, 14: "d80"},
            "D26_d186_on_14_followers_247ccx_hmr": {k: ("d26", 186) for k in range(1, 15)},
            "D26_d125_on_14_followers_247ccx_unitary": {k: ("d26", 125) for k in range(1, 15)},
            "D26_d186_on_7_followers": {k: ("d26", 186) for k in range(2, 15, 2)},
            "D26_d186_on_3_last_followers": {k: ("d26", 186) for k in (12, 13, 14)}}
    out["table_bit_ledger"] = {k: {"removed_fraction": removed_fraction(v), "kept_fraction": 1.0 - removed_fraction(v)}
                               for k, v in maps.items()}
    out["d26_cost_formula"] = {"hmr_A1840": "51 + 2*L16 - 4 + d  (= 61 + d at L16 = 7)", "unitary_A1840": "2*(51 + L16 - 4 + t) + d + L16 - t  (= 122 + d at L16 = t = 7)",
                               "ccx_247_means": {"hmr": {"L16": 7, "d": 186}, "unitary": {"L16": 7, "d": 125}}}
    tlog("bit ledger", out["table_bit_ledger"])

    # ---- D2: measured exchange rates on (11,127,37)
    ex = exchange_rates()
    out["exchange_rates_11_127_37"] = ex
    tlog("exchange rates", {k: ex[k] for k in ("count", "max_removed_fraction_with_e2_below_20", "max_removed_fraction_all_gates_pass",
                                                "nnls_price_per_follower_mHa2", "nnls_price_per_percent_of_table_bits_mHa2", "nnls_rms_residual_mHa2")})
    tlog("best e2 by removed fraction", {k: (v["e2_mHa"], v["passes"]) for k, v in ex["best_e2_by_removed_fraction"].items()})

    # ---- D3: the real 28/63/24 table of #60 in the family's coordinates
    t = load_table(T60["tight"])
    edges = t["tree_edges"]
    words = t["angle_words"].astype(np.int64)
    W0 = t["W"]
    shape = tuple(W0.shape)
    A = words.shape[0]
    assert A == 1840 and np.all(((words >> 6) & 1) == ((words >> 5) & 1))
    U0 = decode(words[N:], edges)
    f0 = Model(U0, W0).f()
    out["table_60"] = {"e2_mHa": 1e3 * math.sqrt(f0), "row_floor_mHa": row_floor(U0), "addresses": A, "banks_of_16": A // 16}
    out["table_60"]["structure_by_transition"] = table_structure(words)
    tlog("#60 structure", [(s["transition"], s["lane_rank_m"], s["L16_median"]) for s in out["table_60"]["structure_by_transition"]])
    h_t, a2_t, _ = stiffness(U0, W0, edges)
    hw = np.zeros((A, NA))
    hw[N:] = h_t
    unit = 1e6 * STEP * STEP
    share = h_t.reshape(-1, 15, 5).sum((0, 2))
    out["table_60"]["stiffness_share_by_batch"] = (share / share.sum()).tolist()

    def evaluate(new_words, refit):
        U1 = decode(new_words[N:], edges)
        res = {"changed_two_body_words": int((new_words[N:] != words[N:]).sum()),
               "changed_fraction_of_two_body_words": float((new_words[N:] != words[N:]).mean()),
               "e2_frozen_weights_mHa": Model(U1, W0).e_mHa(), "row_floor_any_core_mHa": row_floor(U1),
               "distinct_rows": int(len(np.unique(new_words[N:], axis=0)))}
        if refit:
            wf = WFit(U1, shape)
            Wn, fn, nit = wf.solve(W0, maxiter=refit)
            res["e2_free_signed_weight_refit_mHa"] = 1e3 * math.sqrt(max(fn, 0.0))
            res["refit_iterations"] = nit
            del wf
        return res

    proj = {}
    all_k = list(range(1, 15))
    for d, L in ((186, 7), (125, 7)):
        codes, per_channel = d26_codes(d, L)
        key = "d%d_L%d" % (d, L)
        proj[key] = {"patterns_per_channel_min_max": [min(per_channel), max(per_channel)],
                     "planes_already_in_family_by_transition": family_membership(words, codes)}
        nw, st = d26_project(words, codes, None, False, all_k)
        proj[key]["all14_hamming_nearest"] = dict(st, **evaluate(nw, 0))
        tlog("D26", key, "Hamming", proj[key]["all14_hamming_nearest"])
        nw, st = d26_project(words, codes, hw, True, all_k)
        proj[key]["all14_stiffness_weighted"] = dict(st, **evaluate(nw, 70 if d == 186 else 0))
        tlog("D26", key, "weighted", proj[key]["all14_stiffness_weighted"])
        if d == 186:
            singles = {}
            for k in (1, 4, 7, 10, 12, 14):
                nw, st = d26_project(words, codes, hw, True, [k])
                # later batches keep their original words: the next transition is a free leader
                singles[str(k)] = dict(st, **evaluate(nw, 0))
                tlog("D26 single transition", k, singles[str(k)])
            proj[key]["single_transition_stiffness_weighted"] = singles
            nw, st = d26_project(words, codes, hw, True, [14])
            proj[key]["single_transition_14_with_refit"] = dict(st, **evaluate(nw, 60))
            tlog("D26 k=14 with refit", proj[key]["single_transition_14_with_refit"])
            nw, st = d26_project(words, codes, hw, True, [12, 13, 14])
            proj[key]["last_three_transitions"] = dict(st, **evaluate(nw, 0))
            tlog("D26 last three", proj[key]["last_three_transitions"])
    out["projection_of_real_60_table"] = proj

    # calibration of the same yardstick on unstructured bit removal: drop the LSB of every two-body word (6-bit grid)
    w6 = words.copy()
    low = w6[N:]
    odd = (low & 1) == 1
    up = (low + 1) % 128
    dn = (low - 1) % 128
    # keep the sign gauge: stay inside the same half circle
    keep_up = (((up >> 6) & 1) == ((up >> 5) & 1))
    low6 = np.where(odd, np.where(keep_up, up, dn), low)
    w6[N:] = low6
    out["calibration_six_bit_rounding_of_60"] = dict(evaluate(w6, 60), note="every odd two-body word moved by one tick to an even word "
                                                     "(no co-training); measured co-trained cost of one bit: e_q x 1.66-1.87 (wave-12 refit curve)")
    tlog("6-bit calibration", out["calibration_six_bit_rounding_of_60"])

    # ---- D4: ideal variable-rate allocation on the cold 28/63/24 state (rate-distortion yardstick)
    sp = WORK / "stiff60.npz"
    if sp.is_file():
        with np.load(sp) as z:
            h_c, th_c = np.array(z["h"]), np.array(z["theta"])
    else:
        u, w = cold_state(COLD60 / "phase5")
        h_c, _, _ = stiffness(u, w, edges)
        th_c = angles(u, edges)
    pts, full, r5, r4 = rd_curve(h_c, th_c)
    def at(frac):
        return float(np.interp(frac, pts[:, 0], pts[:, 1]))
    def kept_for(ratio):
        o = np.argsort(pts[:, 1])
        return float(np.interp(ratio, pts[o, 1], pts[o, 0]))
    stC = load_stage("C")
    ec = stC["states"]["e_c_mHa"] if stC else 11.835358926297628
    ex_now = stC["states"]["extra_quant_mHa2"] if stC else 221.27
    cen = stC["projection_gamma0_SHL1280"]["central"] if stC else {"e_c_mHa": 10.2, "extra_mHa2": 212.0}
    rd = {"uncompensated_nearest_rounding_6bit_mHa2": 1e6 * full, "uniform_5bit_over_6bit": r5, "uniform_4bit_over_6bit": r4,
          "distortion_ratio_at_kept_fraction": {str(f): at(f) for f in (0.95, 0.9, 0.879, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4575, 0.4, 0.339)},
          "compensation_exponent_range": [math.log(1.66 ** 2) / math.log(4.0), math.log(1.87 ** 2) / math.log(4.0)]}
    allow = {}
    for label, e_c, exq in (("as_trained_60", ec, ex_now), ("projected_gamma0_SHL1280", cen["e_c_mHa"], cen["extra_mHa2"])):
        realised = (400.0 - e_c ** 2) / exq
        for gname, gam in (("optimistic_0.73", rd["compensation_exponent_range"][0]), ("pessimistic_0.90", rd["compensation_exponent_range"][1])):
            unc = realised ** (1.0 / gam)
            allow[label + "__" + gname] = {"allowed_realised_extra_ratio": realised, "allowed_uncompensated_ratio": unc,
                                            "min_kept_fraction_ideal_allocation": kept_for(unc),
                                            "max_removed_fraction_ideal_allocation": 1.0 - kept_for(unc)}
    rd["ideal_allocation_budget"] = allow
    rd["d26_kept_fraction"] = {"d186": out["table_bit_ledger"]["D26_d186_on_14_followers_247ccx_hmr"]["kept_fraction"],
                               "d125": out["table_bit_ledger"]["D26_d125_on_14_followers_247ccx_unitary"]["kept_fraction"]}
    rd["d26_uncompensated_ratio_if_ideal_allocation"] = {k: at(v) for k, v in rd["d26_kept_fraction"].items()}
    rd["d26_realised_extra_ratio_if_ideal_allocation"] = {
        k: [at(v) ** rd["compensation_exponent_range"][0], at(v) ** rd["compensation_exponent_range"][1]]
        for k, v in rd["d26_kept_fraction"].items()}
    out["rate_distortion_cold_60"] = rd
    tlog("rate-distortion", {k: v for k, v in rd.items() if k != "distortion_ratio_at_kept_fraction"})
    tlog("RD curve", rd["distortion_ratio_at_kept_fraction"])

    # ---- D5: class structure probe: what the words of a real table are made of
    def class_probe(tab):
        wds = tab["angle_words"].astype(np.int64)[N:]
        U_ = decode(wds, tab["tree_edges"])
        h_, _, _ = stiffness(U_, tab["W"], tab["tree_edges"])
        cls = np.argmax(np.abs(U_), axis=1)
        mag = np.where(wds < 64, wds, 127 - wds)                     # w = m xor (sign x 1111111): CNOT-only conversion
        top = mag >> 3                                               # two leading magnitude bits
        def agreement(labels):
            ok = np.zeros(wds.shape, dtype=bool)
            for c_ in np.unique(labels):
                sel = labels == c_
                blk = top[sel]
                maj = np.array([np.bincount(blk[:, k_], minlength=4).argmax() for k_ in range(NA)])
                ok[sel] = blk == maj[None, :]
            return float(ok.mean()), float((ok * h_).sum() / h_.sum())
        a_true = agreement(cls)
        rng = np.random.default_rng(1)
        a_ctrl = agreement(rng.permutation(cls))
        cnt = np.bincount(cls, minlength=N)
        return {"distinct_dominant_orbitals": int((cnt > 0).sum()), "rows_per_class_median_max": [float(np.median(cnt[cnt > 0])), int(cnt.max())],
                "median_dominant_weight": float(np.median(np.max(U_ ** 2, axis=1))),
                "leading_magnitude_bits_equal_class_majority": {"unweighted": a_true[0], "stiffness_weighted": a_true[1]},
                "control_random_class_labels": {"unweighted": a_ctrl[0], "stiffness_weighted": a_ctrl[1]},
                "words_with_magnitude_below_4_ticks_fraction": float((mag < 4).mean()),
                "sign_plane_ones_fraction": float((wds >= 64).mean())}

    out["class_structure_probe"] = {"v4apex_60_tight_28_63_24": class_probe(t), "certified_100_11_127_37": class_probe(load_table(C100))}
    tlog("class probe", out["class_structure_probe"])
    # ideal allocation at the D-CHEM-0026 rate: how the bits would be distributed over the words
    tt = (th_c + np.pi / 2) % np.pi - np.pi / 2
    dtab = np.stack([h_c.ravel() * (tt.ravel() - np.rint(tt.ravel() / (np.pi / 2 ** b_)) * (np.pi / 2 ** b_)) ** 2 for b_ in range(7)], 1)
    lo_mu, hi_mu = 1e-16, 1e-3
    for _ in range(60):
        mu_ = math.sqrt(lo_mu * hi_mu)
        bsel = (dtab + mu_ * np.arange(7)[None, :]).argmin(1)
        if bsel.sum() / (6.0 * len(bsel)) > rd["d26_kept_fraction"]["d186"]:
            lo_mu = mu_
        else:
            hi_mu = mu_
    hist = np.bincount(bsel, minlength=7) / len(bsel)
    per_row = (bsel.reshape(h_c.shape) >= 4).sum(1)
    out["ideal_allocation_at_d26_rate"] = {"kept_fraction": float(bsel.sum() / (6.0 * len(bsel))), "share_of_words_by_bits_0_to_6": hist.tolist(),
                                           "words_per_row_with_4_or_more_bits_median_p90": [float(np.median(per_row)), float(np.percentile(per_row, 90))],
                                           "distortion_ratio": float(dtab[np.arange(len(bsel)), bsel].sum() / dtab[:, 6].sum())}
    tlog("ideal allocation at the D26 rate", out["ideal_allocation_at_d26_rate"])

    # ---- D6: verdict numbers
    head = cen.get("headroom_mHa2", 400.0 - cen["e_c_mHa"] ** 2 - cen["extra_mHa2"])
    fp = ex["frontier_price_per_follower_mHa2"]
    stc = stC or {}
    shareP = (stc.get("bennett_cold") or {}).get("share_by_batch_price") or (share / share.sum()).tolist()
    rel = sum(shareP[k_] for k_ in range(1, 15)) / shareP[14]
    rem186 = out["table_bit_ledger"]["D26_d186_on_14_followers_247ccx_hmr"]["removed_fraction"]
    lm1840 = {"leader": 4 + (math.ceil(1840 / 8) - 15) + 96, "m20": 11 + (math.ceil(1840 / 16) - 14) + 135, "L12": 8 + (math.ceil(1840 / 16) - 14) + 90,
              "d26_d186": 247}
    out["verdict_numbers"] = {
        "projected_headroom_28_63_24_mHa2": head, "measured_headroom_11_127_37_mHa2": ex["unconstrained_headroom_mHa2"]["98"],
        "removed_fraction_d26_d186_x14": rem186,
        "removed_fraction_d26_d125_x14": out["table_bit_ledger"]["D26_d125_on_14_followers_247ccx_unitary"]["removed_fraction"],
        "largest_removed_fraction_that_passed_on_11_127_37": ex["max_removed_fraction_all_gates_pass"],
        "frontier_prices_mHa2": fp,
        "stiffness_weight_of_14_followers_in_units_of_the_last_one": rel,
        "cost_x14_if_every_follower_cost_like_the_last_at_price_of": {
            "m20_price": rel * fp.get("20", 7.5), "L12_price": rel * fp.get("omega", 22.0), "d80_price": rel * fp.get("local", 55.0)},
        "ratio_to_projected_headroom_at_m20_price": rel * fp.get("20", 7.5) / head,
        "ccx_per_loader_at_A1840": lm1840,
        "d26_d186_is_dominated": {"same_ccx_as_m20": lm1840["m20"], "L12_is_cheaper_by_ccx": lm1840["d26_d186"] - lm1840["L12"],
                                  "bits_kept_per_bank": {"m20": family_bits(20), "L12": family_bits("L12"), "d26_d186": family_bits(("d26", 186))}},
    }
    tlog("verdict numbers", out["verdict_numbers"])
    save_stage("D", out)


# =====================================================================================
# Stage E: Questions 2c and 3, costs, compiler scaling, counting floors, feasibility map
# =====================================================================================
LAM_TYP = 46.93                      # lambda_eff of passing cold tables of this pipeline (46.927 .. 46.946)


def mc_floor(bits_needed, n_in, m_out):
    """Smallest T with T^2 + T + 2 n T + m (n + T + 1) >= bits (counting bound of D-CHEM-0025)."""
    b = 1 + 2 * n_in + m_out
    c = m_out * (n_in + 1) - bits_needed
    if c >= 0:
        return 0
    T = max(0, int((-b + math.sqrt(b * b - 4 * c)) / 2) - 2)
    while T * T + T + 2 * n_in * T + m_out * (n_in + T + 1) < bits_needed:
        T += 1
    return T


def loader_model(A):
    """Per-loader CCX of the certified #100 compilers, rescaled to A addresses (unit slope per address bank)."""
    h8 = math.ceil(A / 8) - 15                 # 170 at A = 1,473
    h16 = math.ceil(A / 16) - 14               # 79 at A = 1,473
    leader = 4 + h8 + 96
    b0 = leader + 11
    m20 = 11 + h16 + 135
    l12 = 8 + h16 + 90
    tail32 = 1 if A % 32 == 1 else 0
    H = A // 32 if tail32 else math.ceil(A / 32)
    hi32 = H - 1 - math.ceil(math.log2(H)) + tail32
    return {"B0": b0, "leader": leader, "m20": m20, "L12": l12, "all_leader": b0 + 14 * leader,
            "mix_100": b0 + 7 * leader + 4 * m20 + 3 * l12,
            # m22 / m18: the +-10 CCX offsets of #96's own family table (237 / 227 / 217 at A = 1,473); PROJECTED
            "m22": m20 + 10, "m18": m20 - 10, "local": hi32 + 2 * 8 - 4 + 80,
            "d26_hmr_d186_L7": hi32 + 2 * 7 - 4 + 186, "d26_hmr_d80_L8": hi32 + 2 * 8 - 4 + 80,
            "d26_x15_d186": 15 * (hi32 + 2 * 7 - 4 + 186)}


def floors(A, Jb=5, eff=6):
    nsel = math.ceil(math.log2(A))
    K = -(-NA // Jb)
    wk = [min(Jb, NA - k * Jb) for k in range(K)]
    return {"K": K, "xor_oracle": sum(mc_floor(A * eff * w_, nsel, eff * w_) for w_ in wk),
            "any_involution": sum(mc_floor(A * eff * w_, nsel + eff * w_, eff * w_) for w_ in wk),
            "involution_plus_msb_advice": sum(mc_floor(A * (eff - 1) * w_, nsel + (eff + 1) * w_, eff * w_) for w_ in wk)}


def kept_fraction_needed(A, ccx_per_loader, efficiency):
    """Share of the 30 A table bits a loader of this cost can carry if it runs at `efficiency` x its counting floor."""
    nsel = math.ceil(math.log2(A))
    T = ccx_per_loader / efficiency
    return (T * T + T + 2 * nsel * T + 30 * (nsel + T + 1)) / (30.0 * A)


MEASURED_CHEM = {
    # shape: continuous error, steps, 7-bit table error and schedule, source receipt (all read-only, VERIFIED by their runs)
    "11/127/37": {"e_c": 10.797547815249, "steps": 227000, "e2": 17.420036102454, "lock": "SHL1280 + joint refit, refined tree", "src": "#98"},
    "10/127/43": {"e_c": 11.248133106068, "steps": 167000, "e2": 18.580175701957, "lock": "SHL1280 + joint refit, archived aligned tree", "src": "#101"},
    "9/127/48": {"e_c": 12.961047867728, "steps": 137000, "e2": 22.273566493883, "lock": "SHL320, refined tree", "src": "#98"},
    "9/127/48@212k": {"e_c": 12.759001548475, "steps": 212000, "probe64_e2": 24.479544344865, "lock": "64-wave probe only, gate closed", "src": "#101"},
    "11/127/37@83": {"e_c": 12.515, "steps": 62000, "e2": 18.773780942195416, "lock": "SHL320 + endgame, refined tree", "src": "#83"},
    "10/127/41@60": {"e_c": 12.586044, "steps": 108000, "e2": 21.043731, "lock": "SHL320 + passes + focus, V4 tree", "src": "#60"},
    "28/63/24@60": {"e_c": 11.835358926297628, "steps": 55500, "e2": 19.009134, "lock": "SHL320 + passes + focus, V4 tree", "src": "#60"},
    "26/63/25@60": {"e_c": 11.938226, "steps": 151500, "e2": 20.780157, "lock": "SHL320 + passes + focus, V4 tree", "src": "#60"},
    "22/63/30": {"e_c": 17.014865, "steps": 30000, "src": "#91"},
    "22/63/26": {"e_c": 17.837277, "steps": 30000, "src": "#91"},
    "28/47/28": {"e_c": 22.671077, "steps": 30000, "src": "#91"},
    "15/95/29": {"e_c": 14.739914, "steps": 30000, "src": "#91"},
    "14/95/31": {"e_c": 15.861138, "steps": 30000, "src": "#91"},
}
LOADERS_101 = {"A": 1346, "B0": 273, "leader": 257.5, "L12": 173}       # #98-generation compilers on 10/127/43


KIND_KEY = {"20": "m20", "22": "m22", "18": "m18", "omega": "L12", "local": "local"}
RUN81 = SOTA / "chem_astra81_j6_sixlane_architect"


def best_structure(headroom, lm, p20, pL, max20=8, maxL=3, max_followers=10):
    """Additive price model, capped by what was ever measured to pass: at most 8 m20, at most 3 L12, at most 10 followers.

    Optimistic: mixed maps beyond seven followers were measured to be super-additive (see stage D)."""
    best = (0.0, 0, 0)
    for n20 in range(0, max20 + 1):
        for nL in range(0, maxL + 1):
            if n20 + nL > max_followers or n20 * p20 + nL * pL > headroom:
                continue
            sv = n20 * (lm["leader"] - lm["m20"]) + nL * (lm["leader"] - lm["L12"])
            if sv > best[0]:
                best = (sv, n20, nL)
    return best


def map_saving(followers, lm):
    return sum(n * (lm["leader"] - lm[KIND_KEY[k]]) for k, n in followers.items())


def menu_best(headroom, lm, menu):
    """Largest loader saving among follower maps that passed every gate, at the headroom they were measured to use."""
    best = {"saving": 0.0, "arm": None, "headroom_used_mHa2": 0.0, "followers": {}}
    for m in menu:
        if m["headroom_used_mHa2"] <= headroom:
            sv = map_saving(m["followers"], lm)
            if sv > best["saving"]:
                best = {"saving": sv, "arm": m["arm"], "headroom_used_mHa2": m["headroom_used_mHa2"], "followers": m["followers"]}
    return best


def menu_need(saving, lm, menu):
    """Smallest measured headroom among passing maps whose loader saving reaches `saving` (None: no measured map does)."""
    ok = [m for m in menu if map_saving(m["followers"], lm) >= saving]
    if saving <= 0:
        return {"headroom_needed_mHa2": 0.0, "arm": "all leaders", "followers": {}}
    if not ok:
        return None
    m = min(ok, key=lambda m_: m_["headroom_used_mHa2"])
    return {"headroom_needed_mHa2": m["headroom_used_mHa2"], "arm": m["arm"], "followers": m["followers"]}


def stage_E():
    out = {}
    lam100 = CERT100["lambda_eff"]
    # ---- E1: the six shapes of the brief plus the B = 63 neighbours, official model
    shapes = [(28, 63, 24), (9, 127, 48), (9, 127, 45), (8, 127, 51), (10, 127, 43), (11, 127, 37),
              (12, 127, 34), (13, 127, 32), (26, 63, 25), (24, 63, 26), (22, 63, 26), (22, 63, 30), (15, 95, 29), (14, 95, 31),
              (16, 95, 27), (15, 95, 25), (13, 111, 31), (11, 127, 35), (11, 127, 42)]
    brief = {(28, 63, 24): (390, 5885), (9, 127, 48): (405, 6658), (9, 127, 45): (405, 6422), (8, 127, 51): (404, 6447),
             (10, 127, 43): (405, 6641), (11, 127, 37): (405, 6439)}
    tab = {}
    for shp in shapes:
        c = costs(*shp)
        lm = loader_model(c["A"])
        fl = floors(c["A"])
        lam = lam100 if shp == (11, 127, 37) else LAM_TYP
        row = dict(c)
        row["rows"] = shp[0] * shp[1]
        row["copies"] = shp[0] * shp[2]
        row["lambda_eff_used"] = lam
        row["loader_model"] = lm
        row["counting_floor_ccx_per_pass"] = fl
        row["zero_loader_score"] = score_of(lam, c["Q"], c["T_nl"], 0)
        row["max_ccx_per_pass"] = {str(tg): max_ccx(tg, lam, c["Q"], c["T_nl"]) for tg in (GUARDED, 235e6, 220e6, 200e6, 190e6, 175e6)}
        row["score"] = {k: score_of(lam, c["Q"], c["T_nl"], lm[k]) for k in ("all_leader", "mix_100", "d26_x15_d186")}
        row["score"].update({"floor_" + k: score_of(lam, c["Q"], c["T_nl"], v) for k, v in fl.items() if k != "K"})
        row["leader_ccx_needed_for_guarded_with_mix_followers"] = (
            (row["max_ccx_per_pass"][str(GUARDED)] - 4 * lm["m20"] - 3 * lm["L12"] - 11) / 8.0)
        row["leader_ccx_needed_for_guarded_all_leader"] = (row["max_ccx_per_pass"][str(GUARDED)] - 11) / 15.0
        need = {}
        for tg in (GUARDED, 200e6, 175e6):
            per = row["max_ccx_per_pass"][str(tg)] / 15.0
            need[str(tg)] = {"ccx_per_loader": per, "ratio_to_xor_floor": per / (fl["xor_oracle"] / 15.0),
                             "kept_fraction_at_efficiency_1.00": kept_fraction_needed(c["A"], per, 1.00),
                             "kept_fraction_at_efficiency_1.07": kept_fraction_needed(c["A"], per, 1.07),
                             "kept_fraction_at_efficiency_1.30": kept_fraction_needed(c["A"], per, 1.30)}
        row["information_needed"] = need
        if shp in brief:
            row["brief_Q_Tnl"] = list(brief[shp])
            row["matches_brief"] = (c["Q"], c["T_nl"]) == brief[shp]
        tab["%d/%d/%d" % shp] = row
        tlog("shape", shp, "A", c["A"], "Q", c["Q"], "T_nl", c["T_nl"], "all-leader", lm["all_leader"], "mix", lm["mix_100"],
             "scores(M)", {k: round(v / 1e6, 2) for k, v in row["score"].items()},
             "budget", row["max_ccx_per_pass"])
    out["shapes"] = tab
    chk = loader_model(1473)
    out["loader_model_check_at_1473"] = {"model": chk, "certified_100": {"B0": 281, "leader": 270, "m20": 225, "L12": 177, "pass": 3603}}
    assert chk["leader"] == 270 and chk["B0"] == 281 and chk["m20"] == 225 and chk["L12"] == 177 and abs(chk["mix_100"] - 3603) <= 1
    assert loader_model(1840)["d26_hmr_d186_L7"] == 247 and loader_model(1473)["d26_hmr_d80_L8"] == 132
    c100 = costs(11, 127, 37)
    out["efficiency_of_certified_100_loaders"] = {
        "leader_over_xor_floor": 270.0 / mc_floor(1473 * 30, 11, 30),
        "m20_over_floor_of_its_family": 225.0 / mc_floor(1473 / 16.0 * family_bits(20), 11, 30),
        "L12_over_floor_of_its_family": 177.0 / mc_floor(1473 / 16.0 * family_bits("L12"), 11, 30),
        "pass_over_xor_floor": 3603.0 / floors(1473)["xor_oracle"],
        "public_3210_at_A1219_over_xor_floor": 3210.0 / floors(1219)["xor_oracle"],
    }
    tlog("efficiency", out["efficiency_of_certified_100_loaders"])

    # ---- E2: the measured quantization tax versus shape
    cliff = {}
    for k, v in MEASURED_CHEM.items():
        r = dict(v)
        if "e2" in v:
            r["extra_mHa2"] = v["e2"] ** 2 - v["e_c"] ** 2
            r["extra_mHa"] = math.sqrt(r["extra_mHa2"])
            r["headroom_mHa2"] = 400.0 - v["e2"] ** 2
        shp = tuple(int(x) for x in k.split("@")[0].split("/"))
        r["rows"] = shp[0] * shp[1]
        r["copies"] = shp[0] * shp[2]
        cliff[k] = r
    out["measured_chemistry"] = cliff
    ex = cliff
    h11, h10 = ex["11/127/37"]["headroom_mHa2"], ex["10/127/43"]["headroom_mHa2"]
    out["tax_law_current_pipeline_B127"] = {
        "headroom_R11_mHa2": h11, "headroom_R10_mHa2": h10, "headroom_per_group_mHa2": h11 - h10,
        "tax_R11_mHa2": ex["11/127/37"]["extra_mHa2"], "tax_R10_mHa2": ex["10/127/43"]["extra_mHa2"],
        "tax_R9_SHL320_mHa2": ex["9/127/48"]["extra_mHa2"],
        "d_ln_tax_over_d_ln_rows_R11_R10": math.log(ex["10/127/43"]["extra_mHa2"] / ex["11/127/37"]["extra_mHa2"]) / math.log(1270 / 1397),
        "old_over_new_pipeline_tax_R10": ex["10/127/43"]["extra_mHa2"] / ex["10/127/41@60"]["extra_mHa2"],
        "tree_effect_R11_protected_to_refined_SHL320_tax_ratio_D_CHEM_0033": 205.061 / 280.335,
        "public_9_127_45_tax_including_planted_structure_prior_measurement_mHa2": 400.0 - 14.31 ** 2,
    }
    lm101 = loader_model(LOADERS_101["A"])
    out["loader_model_check_at_1346_vs_101"] = {"model_100_generation": {k: lm101[k] for k in ("B0", "leader", "L12")}, "measured_98_generation": LOADERS_101}
    tlog("tax", {k: round(v["extra_mHa2"], 1) for k, v in cliff.items() if "extra_mHa2" in v}, out["tax_law_current_pipeline_B127"])

    # ---- E3: what every candidate shape can pay for, at the measured prices of the follower families
    stC = load_stage("C") or {}
    stD = load_stage("D") or {}
    exD = stD.get("exchange_rates_11_127_37") or {}
    pr = exD.get("frontier_price_per_follower_mHa2", {})
    p20 = float(pr.get("20") or 8.9)
    pL = float(pr.get("omega") or 17.5)
    out["follower_prices_used_mHa2"] = {"m20": p20, "L12": pL}
    # the menu: every follower map that passed all gates on (11,127,37) (#96 / #98), plus short single-family maps
    menu = [dict(m, source="measured #%s" % m["run"]) for m in exD.get("frontier_examples", []) if m.get("passes")]
    six20 = next((m["headroom_used_mHa2"] for m in menu if m["followers"] == {"20": 6}), 6.0 * p20)
    for k in range(1, 6):
        menu.append({"arm": "%d x m20" % k, "followers": {"20": k}, "headroom_used_mHa2": k * six20 / 6.0,
                     "source": "interpolated below the measured 6 x m20 map"})
    for k in range(1, 4):
        menu.append({"arm": "%d x L12" % k, "followers": {"omega": k}, "headroom_used_mHa2": k * pL,
                     "source": "frontier price; 3 x L12 passed on 10/127/43 inside 54.8 mHa^2 (#101)"})
    lm11 = loader_model(1473)
    out["follower_menu_11_127_37"] = sorted(
        [{"arm": m["arm"], "followers": m["followers"], "headroom_used_mHa2": m["headroom_used_mHa2"], "source": m["source"],
          "ccx_saved_per_pass_at_A1473": map_saving(m["followers"], lm11)} for m in menu], key=lambda m_: m_["headroom_used_mHa2"])
    out["menu_check_11_127_37"] = {"best_at_measured_headroom": menu_best(96.5423, lm11, menu),
                                   "ccx_per_pass": lm11["all_leader"] - menu_best(96.5423, lm11, menu)["saving"], "certified": 3603}
    sc = (stC.get("projection_gamma0_SHL1280") or {}).get("scenarios", {})
    b28c = sc.get("depth_227k_power1__SHL1280_joint", {"headroom_mHa2": 84.26})
    b28lo = sc.get("depth_227k_power2__SHL320_as_60", {"headroom_mHa2": 70.34})
    b28hi = sc.get("depth_500k_power1__SHL1280_joint", {"headroom_mHa2": 90.31})
    per_group = h11 - h10
    # depth factor of the 28/63/24 trajectory between 30k steps and the 227k projection (the #91 scout stopped at 30k)
    dl = stC.get("depth_law") or {}
    tr = np.array(dl.get("b28_trajectory_steps_e_gamma") or [[23500, 14.2704, 0], [34000, 13.0116, 0]], dtype=float)
    e30 = float(np.interp(30000.0, tr[:, 0], tr[:, 1]))
    pj = (dl.get("projection_28_63_24") or {})
    e227 = float((pj.get("power_1") or {}).get("e_c_28_63_24_at_227k", 10.167))
    e227lo = float((pj.get("power_0.5") or {}).get("e_c_28_63_24_at_227k", 9.996))
    e227hi = float((pj.get("power_2") or {}).get("e_c_28_63_24_at_227k", 10.411))
    dr, dr_lo, dr_hi = e227 / e30, e227lo / e30, e227hi / e30
    b26_227 = float(((dl.get("tail_fits") or {}).get("power_1") or {}).get("b26_at_227k", 11.6626))
    r11_tr = np.array(dl.get("r11_trajectory_steps_e") or [[167000, 10.9294]], dtype=float)
    r11_167 = float(np.interp(167000.0, r11_tr[:, 0], r11_tr[:, 1]))

    # the measured tax against rows, two block sizes, all on the SHL1280 + joint scale (stage C calibration table)
    tlw = stC.get("tax_law") or {}
    P_ = tlw.get("points") or {}

    def mt(name, rec, default):
        try:
            return float(P_[name]["measured_tax_mHa2"][rec])
        except Exception:
            return default

    t11 = mt("98_11_127_37_k227", "SHL1280_joint", 187.1)
    t10 = mt("101_10_127_43_k167_archived", "SHL1280_joint", 218.9)
    j_over_320 = mt("96_11_127_37_k137", "SHL1280_joint", 189.1) / mt("96_11_127_37_k137", "SHL320", 202.4)
    t9a = mt("98_9_127_48_k137", "SHL320", 328.4) * j_over_320
    t9b = mt("101_9_127_48_k212_refined", "probe64", 436.7) / mt("101_10_127_43_k167_refined", "probe64", 339.2) * t10
    f60 = b28c.get("extra_mHa2", 212.36) / ex["28/63/24@60"]["extra_mHa2"]
    t28 = mt("60_28_63_24_k55_locktree", "old_pipeline_final", 221.27) * f60
    t26 = mt("60_26_63_25_k151_locktree", "old_pipeline_final", 289.32) * f60
    R127 = [(1397.0, t11), (1270.0, t10), (1143.0, 0.5 * (t9a + t9b))]

    def tax127(rows):
        """Log-linear through the three B = 127 locks; outside them the nearest slope continues."""
        x = np.array([p_[0] for p_ in R127])[::-1]
        y = np.log(np.array([p_[1] for p_ in R127]))[::-1]
        if rows <= x[0]:
            return float(math.exp(y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (rows - x[0])))
        if rows >= x[-1]:
            return float(math.exp(y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (rows - x[-1])))
        return float(math.exp(np.interp(rows, x, y)))

    def rows127_for(tax):
        lo, hi = 400.0, 3000.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if tax127(mid) > tax:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    eq28, eq26 = rows127_for(t28), rows127_for(t26)
    xs = [math.log(eq28 / 1764.0) / math.log(63.0 / 127.0), math.log(eq26 / 1638.0) / math.log(63.0 / 127.0)]
    xB = float(np.mean(xs))

    def tax_shape(rows, B_, x=None):
        return tax127(rows * (B_ / 127.0) ** (xB if x is None else x))

    out["tax_versus_rows"] = {
        "scale": "SHL1280 + joint refit (the #98 / #101 recipe)",
        "B127_rows_tax_mHa2": R127, "R9_two_estimates_mHa2": {"SHL320_lock_of_98_rescaled": t9a, "probe_ratio_of_101_times_R10_lock": t9b},
        "joint_over_SHL320_ratio_96": j_over_320, "B63_rows_tax_mHa2": [(1764.0, t28), (1638.0, t26)], "recipe_factor_for_60": f60,
        "d_ln_tax_per_row": {"B127_R11_R10": math.log(t10 / t11) / 127.0, "B127_R10_R9": math.log(R127[2][1] / t10) / 127.0,
                             "B63_R28_R26": math.log(t26 / t28) / 126.0},
        "B127_rows_with_the_same_tax_as_B63": {"28/63/24": eq28, "26/63/25": eq26},
        "row_ratio_B63_over_B127_at_equal_tax": [1764.0 / eq28, 1638.0 / eq26],
        "exponent_x_in_rows_times_(B/127)^x": xs, "exponent_used": xB,
        "predicted_tax_mHa2": {"%d/%d" % (r_, b_): tax_shape(r_ * b_, b_) for r_, b_ in
                               ((8, 127), (12, 127), (13, 127), (24, 63), (22, 63), (15, 95), (14, 95), (16, 95), (13, 111))},
        "note": "PROJECTED law from five locks: the tax falls with rows, and a 63-row block needs about 1.4 times the rows "
                "of a 127-row block for the same tax; B = 95 and 111 are interpolated with the same exponent (no lock exists)"}
    tlog("tax versus rows", {k: v for k, v in out["tax_versus_rows"].items() if k not in ("note", "scale")})

    def projected(key, e_c, e_lo, e_hi, basis):
        R_, B_, _ = (int(v_) for v_ in key.split("/"))
        rows_ = R_ * B_
        tx = tax_shape(rows_, B_)
        txs = [tax_shape(rows_, B_, x_) * f_ for x_ in (min(xs), max(xs)) for f_ in (0.94, 1.06)]
        return {"headroom": 400.0 - e_c ** 2 - tx, "range": [400.0 - e_hi ** 2 - max(txs), 400.0 - e_lo ** 2 - min(txs)],
                "e_c_projected_mHa": e_c, "tax_projected_mHa2": tx, "status": "PROJECTED", "basis": basis}

    def scout(key, e30k):
        return projected(key, e30k * dr, e30k * dr_lo, e30k * dr_hi,
                         "#91 scout e_c %.3f mHa at 30k x depth factor %.3f of 28/63/24, tax from the row law" % (e30k, dr))

    out["scout_depth_transfer"] = {"b28_e_c_at_30k_interpolated_mHa": e30, "b28_e_c_at_227k_projected_mHa": [e227lo, e227, e227hi],
                                   "depth_factor_30k_to_227k": [dr_lo, dr, dr_hi],
                                   "note": "PROJECTED: assumes a #91 scout shape follows the depth factor of 28/63/24"}
    cpC = 0.5 * ((12.514164 ** 2 - 11.267617 ** 2) / 5.0 + (12.046112164889 ** 2 - 11.248133106068 ** 2) / 2.0)   # mHa^2 per copy
    e9 = 12.759001548475
    e9_45 = math.sqrt(e9 ** 2 + 3.0 * cpC)
    dgrp = r11_167 - 11.248133106068            # error change of one more group at 167k steps (R10 -> R11)
    e11 = ex["11/127/37"]["e_c"]
    cand = {
        "11/127/37": {"headroom": h11, "basis": "MEASURED #98/#100 (headroom fully spent by 4 m20 + 3 L12)", "status": "CERTIFIED table"},
        "10/127/43": {"headroom": h10, "basis": "MEASURED #101 (3 L12 fitted, 264.13M projected by that run)", "status": "VERIFIED table"},
        "9/127/48": dict(projected("9/127/48", e9, e9 - 0.1, e9, "#101 state at 212k (measured e_c), tax from the two R9 estimates"),
                         status="PROJECTED from VERIFIED states"),
        "9/127/45": projected("9/127/45", e9_45, e9_45 - 0.25, e9_45 + 0.25,
                              "9/127/48 state of #101 plus the measured copy price (%.1f mHa^2 per copy) for three copies" % cpC),
        "8/127/51": projected("8/127/51", e9 + 1.2, e9 + 0.6, e9 + 1.8, "no cold fit exists: e_c assumed 0.6 to 1.8 mHa above R9 (R9 is 1.6 above R10)"),
        "12/127/34": projected("12/127/34", e11 + dgrp, e11 + 1.5 * dgrp, e11 + 0.5 * dgrp,
                               "untested: R11 e_c plus the measured R10 -> R11 change per group (%.2f mHa), tax from the row law" % dgrp),
        "13/127/32": projected("13/127/32", e11 + 2 * dgrp, e11 + 3.0 * dgrp, e11 + dgrp, "untested: two groups beyond R11 on the same trend"),
        "28/63/24": {"headroom": b28c["headroom_mHa2"], "range": [b28lo["headroom_mHa2"], b28hi["headroom_mHa2"]],
                     "basis": "stage C central projection (227k steps, gamma = 0, SHL1280 + joint refit)", "status": "PROJECTED"},
        "26/63/25": projected("26/63/25", b26_227, b26_227 - 0.25, b26_227 + 0.25, "#60 trajectory extended to 227k (power-1 tail), tax of its own lock rescaled"),
        "24/63/26": projected("24/63/26", b26_227 + 0.9, b26_227 + 0.4, b26_227 + 1.4, "no cold fit: e_c assumed 0.4 to 1.4 mHa above 26/63/25 (28 -> 26 costs 1.5)"),
        "15/95/29": scout("15/95/29", 14.739914), "14/95/31": scout("14/95/31", 15.861138),
        "22/63/30": scout("22/63/30", 17.014865), "22/63/26": scout("22/63/26", 17.837277),
    }
    cand["16/95/27"] = projected("16/95/27", cand["15/95/29"]["e_c_projected_mHa"], cand["15/95/29"]["e_c_projected_mHa"] - 0.4,
                                 cand["15/95/29"]["e_c_projected_mHa"] + 0.4, "no cold fit: e_c assumed equal to the 15/95/29 projection")
    feas = {}
    for k, v in cand.items():
        shp = tuple(int(x) for x in k.split("/"))
        c = costs(*shp)
        lm = loader_model(c["A"])
        lam = lam100 if shp == (11, 127, 37) else LAM_TYP
        head = v["headroom"]
        budget = max_ccx(GUARDED, lam, c["Q"], c["T_nl"])
        budget200 = max_ccx(200e6, lam, c["Q"], c["T_nl"])
        row = {"headroom_mHa2": head, "headroom_range_mHa2": v.get("range"), "basis": v["basis"], "status": v["status"],
               "e_c_projected_mHa": v.get("e_c_projected_mHa"), "tax_projected_mHa2": v.get("tax_projected_mHa2"),
               "passes_unconstrained": bool(head >= 0), "unconstrained_e2_mHa": math.sqrt(max(400.0 - head, 0.0)),
               "A": c["A"], "Q": c["Q"], "T_nl": c["T_nl"], "ccx_all_leader": lm["all_leader"], "leader_ccx_now": lm["leader"],
               "ccx_budget_guarded": budget, "ccx_budget_200M": budget200,
               "score_all_leader": score_of(lam, c["Q"], c["T_nl"], lm["all_leader"])}
        if head >= 0:
            mb = menu_best(head, lm, menu)
            sv, n20, nL = best_structure(head, lm, p20, pL)
            row["menu"] = {"map": mb["arm"], "followers": mb["followers"], "ccx_per_pass": lm["all_leader"] - mb["saving"],
                           "score": score_of(lam, c["Q"], c["T_nl"], lm["all_leader"] - mb["saving"])}
            row["additive_optimistic"] = {"followers": {"m20": n20, "L12": nL}, "ccx_per_pass": lm["all_leader"] - sv,
                                          "score": score_of(lam, c["Q"], c["T_nl"], lm["all_leader"] - sv)}
            if v.get("range"):
                row["menu_score_range"] = [score_of(lam, c["Q"], c["T_nl"], lm["all_leader"] - menu_best(max(h_, 0.0), lm, menu)["saving"])
                                           if h_ >= 0 else None for h_ in v["range"]]
        # what the public record needs from this shape
        for tag, bud in (("guarded", budget), ("200M", budget200)):
            need = menu_need(lm["all_leader"] - bud, lm, menu)
            r2 = {"ccx_to_remove_from_all_leader": lm["all_leader"] - bud}
            if need is not None:
                r2.update({"cheapest_measured_map": need["arm"], "headroom_needed_mHa2": need["headroom_needed_mHa2"],
                           "unconstrained_e2_needed_mHa": math.sqrt(400.0 - need["headroom_needed_mHa2"]),
                           "headroom_gap_mHa2": need["headroom_needed_mHa2"] - head})
            else:
                best_map = max(menu, key=lambda m_: map_saving(m_["followers"], lm))
                nfol = sum(best_map["followers"].values())
                left = lm["all_leader"] - map_saving(best_map["followers"], lm) - bud       # still to remove with the best map
                r2.update({"cheapest_measured_map": None, "best_measured_map": best_map["arm"],
                           "headroom_needed_mHa2_for_that_map": best_map["headroom_used_mHa2"],
                           "leader_ccx_needed_with_that_map": lm["leader"] - left / (15.0 - nfol),
                           "leader_cut_pct_with_that_map": 100.0 * left / (15.0 - nfol) / lm["leader"],
                           "leader_needed_over_xor_floor": (lm["leader"] - left / (15.0 - nfol)) / (floors(c["A"])["xor_oracle"] / 15.0)})
            row["to_reach_" + tag] = r2
        feas[k] = row
        tlog("feasibility", k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in row.items() if kk != "basis"})
    out["feasibility"] = feas
    # what-if: 28/63/24 with a state-aligned tree (tree effect measured on 10/127/43 by #101, 64-wave probes)
    wi = (stC.get("projection_gamma0_SHL1280") or {}).get("aligned_tree_what_if") or {}
    c28 = costs(28, 63, 24)
    lm28 = loader_model(c28["A"])
    wo = {}
    for tag in ("if_the_60_lock_tree_is_like_refined", "if_the_60_lock_tree_is_like_native"):
        hd = wi.get("headroom_mHa2_" + tag)
        if hd is None:
            continue
        mb = menu_best(hd, lm28, menu)
        sv, n20, nL = best_structure(hd, lm28, p20, pL)
        wo[tag] = {"headroom_mHa2": hd, "menu_map": mb["arm"], "menu_ccx_per_pass": lm28["all_leader"] - mb["saving"],
                   "menu_score": score_of(LAM_TYP, c28["Q"], c28["T_nl"], lm28["all_leader"] - mb["saving"]),
                   "additive_optimistic_followers": {"m20": n20, "L12": nL},
                   "additive_optimistic_score": score_of(LAM_TYP, c28["Q"], c28["T_nl"], lm28["all_leader"] - sv)}
    out["what_if_28_63_24_aligned_tree"] = wo
    tlog("28/63/24 aligned-tree what-if", wo)

    # ---- E3b: the price of a copy (official T_nl per unit C against the measured error it buys)
    cpz = {}
    for shp in ((11, 127, 37), (10, 127, 43), (9, 127, 45), (28, 63, 24), (22, 63, 26), (15, 95, 29)):
        c0 = costs(*shp)
        c1 = costs(shp[0], shp[1], shp[2] - 1)
        c2 = costs(shp[0], shp[1], shp[2] + 1)
        cpz["%d/%d/%d" % shp] = {"T_nl_minus_one_C": c1["T_nl"] - c0["T_nl"], "T_nl_plus_one_C": c2["T_nl"] - c0["T_nl"],
                                 "Q_minus_one_C": c1["Q"] - c0["Q"], "Q_plus_one_C": c2["Q"] - c0["Q"],
                                 "score_per_unit_C": LAM_TYP * (c2["Q"] * (c2["T_nl"] + 2 * loader_model(c2["A"])["mix_100"])
                                                                - c1["Q"] * (c1["T_nl"] + 2 * loader_model(c1["A"])["mix_100"])) / 2.0}
    lad = (stC.get("fixed_frame_ladder_cold") or {}).get("e_rank_signed_by_copies_mHa") or {}
    out["copy_price"] = {
        "official_model": cpz,
        "measured_83_same_recipe": {"11/127/42_e_c_mHa_at_55.5k": 11.267617, "11/127/37_e_c_mHa_at_62k": 12.514164,
                                    "e_c_sq_per_unit_C_mHa2": (12.514164 ** 2 - 11.267617 ** 2) / 5.0,
                                    "protected_tree_table_e2_sq_per_unit_C_mHa2": (20.902054 ** 2 - 19.986051 ** 2) / 5.0},
        "measured_91_at_30k": {"22/63/30_e_c_mHa": 17.014865, "22/63/26_e_c_mHa": 17.837277,
                               "e_c_sq_per_unit_C_mHa2": (17.837277 ** 2 - 17.014865 ** 2) / 4.0},
        "fixed_frames_28_63_24_stage_C": {k: {"e_mHa": v, "e_sq_minus_C24_mHa2": v ** 2 - lad.get("24", v) ** 2} for k, v in lad.items()},
        "score_per_mHa2_of_headroom_via_L12_at_11_127_37": 2.0 * lam100 * 405 * 93.0 / max(pL, 1e-9),
    }
    cp_ = out["copy_price"]
    cp_["net_score_of_one_copy_less_at_11_127_37"] = (
        -cpz["11/127/37"]["score_per_unit_C"] + cp_["measured_83_same_recipe"]["e_c_sq_per_unit_C_mHa2"]
        * cp_["score_per_mHa2_of_headroom_via_L12_at_11_127_37"])
    tlog("copy price", {k: (v["T_nl_minus_one_C"], round(v["score_per_unit_C"] / 1e6, 3)) for k, v in cpz.items()},
         "R11 e_c^2 per C", round(cp_["measured_83_same_recipe"]["e_c_sq_per_unit_C_mHa2"], 2),
         "net of one copy less (M)", round(cp_["net_score_of_one_copy_less_at_11_127_37"] / 1e6, 3), "fixed frames", lad)

    # ---- E4: J and brot at fixed chemistry (official model + counting floor of an incompressible table)
    sweeps = {}
    for shp in ((11, 127, 37), (28, 63, 24), (9, 127, 45)):
        rowsJ = {}
        for brot in (6, 7, 8):
            for Jb in range(3, 17):
                A = N + shp[0] * shp[1]
                nsel = math.ceil(math.log2(A))
                if nsel + Jb * brot > 128 - 8:
                    continue
                try:
                    c = costs(*shp, brot=brot, Jb=Jb)
                except Exception as exc:                       # the official model rejects some corners
                    rowsJ["brot%d_J%d" % (brot, Jb)] = {"error": str(exc)[:80]}
                    continue
                fl = floors(A, Jb, brot - 1)
                rowsJ["brot%d_J%d" % (brot, Jb)] = {
                    "Q": c["Q"], "T_nl": c["T_nl"], "K": fl["K"], "workspace_left": 128 - nsel - Jb * brot,
                    "xor_floor_ccx_pass": fl["xor_oracle"],
                    "score_at_xor_floor": score_of(LAM_TYP, c["Q"], c["T_nl"], fl["xor_oracle"]),
                    "score_at_1.30_xor_floor": score_of(LAM_TYP, c["Q"], c["T_nl"], 1.30 * fl["xor_oracle"])}
        sweeps["%d/%d/%d" % shp] = rowsJ
    out["J_and_brot_sweeps"] = sweeps
    j6p = RUN81 / "j6_vs_j5_equal_bits.csv"
    if j6p.is_file():
        import csv
        with open(j6p, newline="", encoding="utf-8") as fh:
            rows6 = list(csv.DictReader(fh))
        dsc = np.array([float(r["delta_score"]) for r in rows6])
        dcx = np.array([float(r["delta_ccx"]) for r in rows6])
        out["J6_measured_81"] = {
            "comparisons": len(rows6), "J6_better": int((dsc < 0).sum()), "delta_score_min_M": float(dsc.min() / 1e6),
            "delta_score_max_M": float(dsc.max() / 1e6), "delta_ccx_min": float(dcx.min()), "delta_ccx_max": float(dcx.max()),
            "Q_J5": sorted({int(r["J5_Q"]) for r in rows6}), "Q_J6": sorted({int(r["J6_Q"]) for r in rows6}),
            "full_table_11_127_37_ccx_J5_J6": next(([int(r["J5_ccx"]), int(r["J6_ccx"])] for r in rows6
                                                    if r["shape"] == "11/127/37" and r["B_active"] == "450"), None),
            "source": "chem_astra81_j6_sixlane_architect/j6_vs_j5_equal_bits.csv (emitted gates, equal active bits, lambda 46.93)"}
        tlog("J = 6 measured (#81):", out["J6_measured_81"])
    b7 = sweeps["11/127/37"]
    tlog("J sweep (11,127,37) brot 7, score at 1.30 x floor (M):",
         {k: round(v["score_at_1.30_xor_floor"] / 1e6, 1) for k, v in b7.items() if k.startswith("brot7") and "Q" in v})
    tlog("brot sweep (11,127,37) J 5:", {k: (v.get("Q"), v.get("T_nl")) for k, v in b7.items() if k.endswith("_J5")})

    # ---- E5: exhaustive official-model scan (rows >= 1,100, copies >= 400: every passing table so far obeys both)
    scan = {}
    for brot in (6, 7, 8):
        recs = []
        errors = 0
        for R_ in range(4, 61):
            for B_ in range(24, 161):
                rows_ = R_ * B_
                if rows_ < 1100 or rows_ > 2000:
                    continue
                for C_ in range(max(4, -(-400 // R_)), 720 // R_ + 1):
                    try:
                        c = costs(R_, B_, C_, brot=brot)
                    except Exception:
                        errors += 1
                        continue
                    fl = floors(c["A"], 5, brot - 1)["xor_oracle"]
                    lm = loader_model(c["A"])
                    recs.append((R_, B_, C_, c["A"], c["Q"], c["T_nl"], fl, lm["all_leader"], lm["mix_100"]))
        recs = np.array(recs, dtype=np.float64)
        zero = LAM_TYP * recs[:, 4] * recs[:, 5]
        at13 = LAM_TYP * recs[:, 4] * (recs[:, 5] + 2.0 * 1.30 * recs[:, 6])
        lead = LAM_TYP * recs[:, 4] * (recs[:, 5] + 2.0 * recs[:, 7])
        mix = LAM_TYP * recs[:, 4] * (recs[:, 5] + 2.0 * recs[:, 8])

        def top(key, n=12):
            o = np.argsort(key)[:n]
            return [{"shape": [int(recs[i, 0]), int(recs[i, 1]), int(recs[i, 2])], "A": int(recs[i, 3]), "Q": int(recs[i, 4]),
                     "T_nl": int(recs[i, 5]), "zero_loader_M": zero[i] / 1e6, "at_1.30_xor_floor_M": at13[i] / 1e6,
                     "all_leader_law_M": lead[i] / 1e6, "mix_law_M": mix[i] / 1e6} for i in o]

        scan["brot%d" % brot] = {"shapes": int(len(recs)), "model_errors": errors,
                                 "Q_min_max": [int(recs[:, 4].min()), int(recs[:, 4].max())],
                                 "top_by_1.30_xor_floor": top(at13), "top_by_all_leader_law": top(lead) if brot == 7 else None,
                                 "top_by_mix_law": top(mix) if brot == 7 else None, "top_by_zero_loader": top(zero, 6)}
        # best shape per B class at the two address scales that are known to pass
        if brot == 7:
            cls = {}
            for Bc in (47, 63, 79, 95, 111, 127, 143, 159):
                sel = recs[:, 1] == Bc
                if not sel.any():
                    continue
                o = np.flatnonzero(sel)
                i = o[np.argmin(mix[o])]
                cls[str(Bc)] = {"shape": [int(recs[i, 0]), int(recs[i, 1]), int(recs[i, 2])], "A": int(recs[i, 3]), "Q": int(recs[i, 4]),
                                "T_nl": int(recs[i, 5]), "all_leader_law_M": lead[i] / 1e6, "mix_law_M": mix[i] / 1e6}
            scan["brot7"]["best_mix_law_per_B_class"] = cls
        tlog("scan brot", brot, "shapes", len(recs), "errors", errors, "best at 1.30 floor",
             scan["brot%d" % brot]["top_by_1.30_xor_floor"][0])
    out["exhaustive_scan"] = scan
    out["scan_filters"] = {"rows_min": 1100, "rows_max": 2000, "copies_min": 400, "copies_max": 720, "R": [4, 60], "B": [24, 160],
                           "J": 5, "note": "loader laws are the #100 ones (brot 7, J 5); other brot use only the counting floor"}

    # ---- E6: thresholds that decide the blueprint
    c11 = tab["11/127/37"]
    out["thresholds"] = {
        "11_127_37_ccx_for_guarded": c11["max_ccx_per_pass"][str(GUARDED)],
        "11_127_37_ccx_for_200M": c11["max_ccx_per_pass"][str(200e6)],
        "11_127_37_leader_needed_for_guarded_with_100_followers": c11["leader_ccx_needed_for_guarded_with_mix_followers"],
        "11_127_37_leader_cut_pct": 100.0 * (1.0 - c11["leader_ccx_needed_for_guarded_with_mix_followers"] / 270.0),
        "zero_loader_scores_M": {k: v["zero_loader_score"] / 1e6 for k, v in tab.items()},
        "score_per_ccx_per_pass_11_127_37": 2.0 * lam100 * 405,
        "score_per_mHa2_of_headroom_via_m20": 2.0 * lam100 * 405 * 45.0 / max(p20, 1e-9),
        "score_per_mHa2_of_headroom_via_L12": 2.0 * lam100 * 405 * 93.0 / max(pL, 1e-9),
        "flat_optimum_in_R_at_B127": {"extra_ccx_per_group_all_loaders": loader_model(1600)["mix_100"] - loader_model(1473)["mix_100"],
                                      "extra_headroom_per_group_mHa2": per_group,
                                      "ccx_bought_by_that_headroom_at_L12_rate": per_group / max(pL, 1e-9) * 93.0},
    }
    tlog("thresholds", out["thresholds"])
    save_stage("E", out)


STAGES = {"A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D, "E": stage_E}


def validate_discovery():
    """discovery.json against DISCOVERY_ARCHIVE/SCHEMA.json (required keys, types, pattern, enums)."""
    import re
    p = HERE / "discovery.json"
    if not p.is_file():
        return {"present": False}
    schema = json.loads((COUNCIL / "DISCOVERY_ARCHIVE" / "SCHEMA.json").read_text(encoding="utf-8"))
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
    return {"present": True, "valid": not errs, "errors": errs, "discovery_id": d.get("discovery_id"), "sha256": sha256(p)}


def main():
    import os
    import psutil
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1") and "torch" not in sys.modules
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
    receipt = {"schema": "c4_sub200m_physics_fable/receipt/v1", "seat": "Chem Council 4, Seat 2, Fable 5.2",
               "discovery_id": "D-CHEM-0039"}
    for name in STAGES:
        st = load_stage(name)
        if st is not None:
            receipt[name] = st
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
                "check_py_sha256": sha256(Path(__file__).resolve()), "cpu_affinity": psutil.Process().cpu_affinity(),
                "gpu_used": False, "wsl_used": False, "kmb_built": 0, "guarded_npz_read": False}
    receipt["full_run"] = full
    receipt["peak_rss_bytes_last_run"] = peak
    receipt["stages_run_last"] = want
    receipt["stages_failed_last"] = failed
    receipt["discovery_schema_check"] = validate_discovery()
    (HERE / "receipt.json").write_text(json.dumps(jsonable(receipt), indent=1), encoding="utf-8")
    tlog("receipt written; peak RSS", receipt["peak_rss_bytes_last_run"], "failed", failed)


if __name__ == "__main__":
    main()
