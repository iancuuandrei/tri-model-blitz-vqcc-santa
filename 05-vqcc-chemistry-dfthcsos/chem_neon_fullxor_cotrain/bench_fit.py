import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import math, sys, time
from pathlib import Path
import numpy as np

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
sys.path.insert(0, str(BASE / "sota_strike" / "chem_neon_fullxor_cotrain"))
sys.path.insert(0, str(BASE / "data" / "official" / "verifiers"))

N = 76
TRIL_R, TRIL_C = np.tril_indices(N)
PACKW = np.where(TRIL_R == TRIL_C, 1.0, math.sqrt(2.0))
INV_PACKW = 1.0 / PACKW
NP = len(TRIL_R)

e = np.load(BASE / "moonshot_dfthcsos" / "femoco_eigh.npz", allow_pickle=False)
M = np.asarray(e["G_target"], np.float64)
s_npz = np.load(BASE / "data" / "official" / "sample_submission" / "dfthcsos" / "submission.npz", allow_pickle=False)
U_s = np.asarray(s_npz["U"], np.float64)     # (65, 60, 76)
W_s = np.abs(np.asarray(s_npz["W"], np.float64))  # (65, 60, 60), positive cone!


def exact_err2(V, W):
    Vn = V / np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-30)
    P = Vn[:, :, TRIL_R] * Vn[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.einsum("rbc,rbp->rcp", W, P, optimize=True).reshape(-1, NP)
    return float(np.linalg.norm(M - X.T @ X))


def merge_sample_init(R=8, B=127, C=54, seed=42):
    """Merge official Google (65,60,60) positive-cone table into (R,B,C) via cosine clustering + weighted dedup."""
    rng = np.random.default_rng(seed)
    Rs, Bs, Cs = W_s.shape
    Ps = U_s[:, :, TRIL_R] * U_s[:, :, TRIL_C] * PACKW[None, None, :]
    Xs = np.einsum("rbc,rbp->rcp", W_s, Ps, optimize=True)  # (65, 60, NP)
    # Represent each block r by its aggregate matrix sum_c X_{r,c}
    Bprof = Xs.sum(axis=1)  # (65, NP)
    Bprof /= np.maximum(np.linalg.norm(Bprof, axis=1, keepdims=True), 1e-12)
    b_imp = np.linalg.norm(Xs.reshape(Rs, -1), axis=1)

    # Balanced k-means on 65 blocks -> R groups (sizes ~8-9)
    cap = (Rs + R - 1) // R
    cents = Bprof[np.argsort(-b_imp)[:R]].copy()
    groups = [[] for _ in range(R)]
    for _ in range(10):
        sim = Bprof @ cents.T
        groups = [[] for _ in range(R)]
        for r_i in np.argsort(-b_imp):
            for g in np.argsort(-sim[r_i]):
                if len(groups[g]) < cap:
                    groups[g].append(int(r_i))
                    break
        for g in range(R):
            if groups[g]:
                cv = Bprof[groups[g]].mean(axis=0)
                cents[g] = cv / max(np.linalg.norm(cv), 1e-12)

    V = np.zeros((R, B, N), dtype=np.float64)
    W = np.zeros((R, B, C), dtype=np.float64)
    for g in range(R):
        blks = groups[g]
        # Gather all vectors and squares from these blocks
        U_g = U_s[blks].reshape(-1, N)                 # (n_b*60, 76)
        W_flat_cols = []
        for idx_b, r_i in enumerate(blks):
            # W_s[r_i] has shape (60, 60); embed in full (len(blks)*60, 60)
            for c_i in range(Cs):
                col = np.zeros(len(blks) * Bs, dtype=np.float64)
                col[idx_b * Bs : (idx_b + 1) * Bs] = W_s[r_i, :, c_i]
                W_flat_cols.append(col)
        W_all = np.stack(W_flat_cols, axis=1)  # (nv, nc)
        X_g = Xs[blks].reshape(-1, NP)         # (nc, NP)

        # Compress nc squares into C squares by picking top-C norm squares (or NMF-like sum merging!)
        sq_norms = np.linalg.norm(X_g, axis=1)
        # Merge squares by spectral/cosine clustering of X_g into C buckets, summing weights (exact positive cone!)
        Xn = X_g / np.maximum(sq_norms[:, None], 1e-12)
        ord_c = np.argsort(-sq_norms)
        top_c = ord_c[:C]
        # Assign remaining squares to nearest top-C square and sum their W_all columns (Wait: sum of squares != square of sum, so scale by sqrt!)
        W_c = W_all[:, top_c].copy()  # (nv, C)
        # Keep top B vectors by total squared weight (merging near-duplicates!)
        v_imp = (W_c ** 2).sum(axis=1)
        ord_v = np.argsort(-v_imp)
        chosen = []
        assign = np.zeros(len(ord_v), dtype=np.int64)
        for vi in ord_v:
            if len(chosen) < B:
                chosen.append(int(vi))
                assign[vi] = len(chosen) - 1
            else:
                sims = np.abs(U_g[chosen] @ U_g[vi])
                assign[vi] = int(np.argmax(sims))
        V[g] = U_g[chosen]
        V[g] /= np.maximum(np.linalg.norm(V[g], axis=1, keepdims=True), 1e-12)
        for vi in range(len(ord_v)):
            W[g, assign[vi]] += W_c[vi]

    # Optimal global scale
    P3 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.einsum("rbc,rbp->rcp", W, P3, optimize=True).reshape(-1, NP)
    num = float(np.sum((X0 @ M) * X0))
    den = float(np.sum((X0 @ X0.T) ** 2))
    W *= math.sqrt(max(num / max(den, 1e-12), 1e-6))
    return V, W


def bench_lbfgs(V0, W0, steps=80, label=""):
    R, B, C = W0.shape
    V = V0.copy()
    q = np.sqrt(np.maximum(W0, 1e-10)).copy()
    pw32 = PACKW.astype(np.float32)
    inv_pw32 = INV_PACKW.astype(np.float32)
    st = {}

    def recenter():
        nonlocal V, q
        nrm = np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
        V = V / nrm
        q = q * nrm
        Wref = q * q
        P0 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
        X0 = np.einsum("rbc,rbp->rcp", Wref, P0, optimize=True)
        Xf = X0.reshape(-1, NP)
        E0 = M - Xf.T @ Xf
        Kmat = np.einsum("rcp,rdp->rcd", X0, X0, optimize=True)
        z2 = np.einsum("rbc,rcd,rbd->rb", Wref, Kmat, Wref, optimize=True)
        x2 = np.einsum("rcp,rcp->rc", X0, X0)
        st.update(
            V0=V.copy(), W0=Wref.copy(), V0f=V.astype(np.float32), W0f=Wref.astype(np.float32),
            P0f=P0.astype(np.float32), X0f=Xf.astype(np.float32), E0f=E0.astype(np.float32),
            z2=z2, x2=x2,
        )
        return float(np.linalg.norm(E0))

    def eval_fg(Vc, qc):
        dv = (Vc - st["V0"]).astype(np.float32)
        if not np.all(np.isfinite(dv)) or float(np.max(np.abs(dv))) > 20.0:
            return float("inf"), None
        v0f = st["V0f"]
        dP = (dv[:, :, TRIL_R] * v0f[:, :, TRIL_C] + v0f[:, :, TRIL_R] * dv[:, :, TRIL_C] + dv[:, :, TRIL_R] * dv[:, :, TRIL_C]) * pw32[None, None, :]
        Wcur = qc * qc
        dW = (Wcur - st["W0"]).astype(np.float32)
        if not np.all(np.isfinite(dW)) or float(np.max(np.abs(dW))) > 1e4:
            return float("inf"), None
        Wtot = st["W0f"] + dW
        dX = (np.matmul(dW.transpose(0, 2, 1), st["P0f"]) + np.matmul(Wtot.transpose(0, 2, 1), dP)).reshape(-1, NP)
        Xcur = st["X0f"] + dX
        Bm = dX.T @ (st["X0f"] + np.float32(0.5) * dX)
        E = st["E0f"] - Bm - Bm.T
        f = float(np.sum(E.astype(np.float64) ** 2))
        if not math.isfinite(f):
            return float("inf"), None
        gX = (-4.0 * (Xcur @ E)).reshape(R, C, NP)
        Pcur = st["P0f"] + dP
        gw = np.matmul(Pcur, gX.transpose(0, 2, 1)).astype(np.float64)
        gq = 2.0 * qc * gw
        Hs = np.matmul(Wtot, gX) * inv_pw32[None, None, :]
        Hm = np.zeros((R * B, N, N), dtype=np.float32)
        Hs_f = Hs.reshape(R * B, NP)
        Hm[:, TRIL_R, TRIL_C] = Hs_f
        Hm[:, TRIL_C, TRIL_R] = Hs_f
        Vc_f = Vc.reshape(R * B, N, 1).astype(np.float32)
        gV = (2.0 * np.matmul(Hm, Vc_f)[..., 0]).reshape(R, B, N).astype(np.float64)
        return f, np.concatenate([gV.ravel(), gq.ravel()])

    def precond():
        hv = 8.0 * st["z2"] * (st["V0"] ** 2).sum(axis=2)
        hv = np.broadcast_to((hv + 1e-2 * hv.mean())[:, :, None], V.shape)
        hw = 4.0 * st["x2"][:, None, :] * (((st["V0"] ** 2).sum(axis=2)[:, :, None]) ** 2)
        hq = 4.0 * (q ** 2) * hw
        hq = hq + 1e-2 * hq.mean()
        return np.concatenate([1.0 / hv.ravel(), 1.0 / hq.ravel()])

    e0 = recenter()
    f, g = eval_fg(V, q)
    # Finite-diff gradient check on 5 random coords!
    rng = np.random.default_rng(7)
    eps = 1e-5
    x0 = np.concatenate([V.ravel(), q.ravel()])
    nV = V.size
    max_rel = 0.0
    for idx in rng.choice(x0.size, size=6, replace=False):
        xp = x0.copy(); xp[idx] += eps
        xm = x0.copy(); xm[idx] -= eps
        fp = exact_err2(xp[:nV].reshape(V.shape), (xp[nV:].reshape(q.shape))**2)**2
        fm = exact_err2(xm[:nV].reshape(V.shape), (xm[nV:].reshape(q.shape))**2)**2
        g_fd = (fp - fm) / (2.0 * eps)
        rel = abs(g[idx] - g_fd) / max(abs(g_fd), 1e-8)
        max_rel = max(max_rel, rel)
    print(f"[{label}] init={1e3*e0:.2f} mHa | grad FD max_rel={max_rel:.2e}", flush=True)

    h0 = precond()
    S_h, Y_h, R_h = [], [], []
    t0 = time.time()
    for it in range(1, steps + 1):
        qv = g.copy()
        als = []
        for sv, yv, rv in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            a = rv * float(sv @ qv); als.append(a); qv -= a * yv
        if S_h:
            gamma = float(S_h[-1] @ Y_h[-1]) / max(float((Y_h[-1] * h0) @ Y_h[-1]), 1e-30)
            qv *= gamma * h0
        else:
            qv *= h0
        for sv, yv, rv, a in zip(S_h, Y_h, R_h, reversed(als)):
            qv += (a - rv * float(yv @ qv)) * sv
        d = -qv
        gtd = float(g @ d)
        if gtd >= 0.0:
            S_h.clear(); Y_h.clear(); R_h.clear(); d = -(h0 * g); gtd = float(g @ d)
        alpha = 1.0
        acc = False
        for k_ls in range(12):
            Vn = V + alpha * d[:nV].reshape(V.shape)
            qn = q + alpha * d[nV:].reshape(q.shape)
            ft, gt = eval_fg(Vn, qn)
            if gt is not None and math.isfinite(ft) and ft <= f + 1e-4 * alpha * gtd:
                V, q, f_new, g_new = Vn, qn, ft, gt; acc = True; break
            alpha *= 0.5 if k_ls else 0.25
        if not acc:
            S_h.clear(); Y_h.clear(); R_h.clear()
            e_now = recenter(); f, g = eval_fg(V, q); h0 = precond()
            continue
        sv = alpha * d; yv = g_new - g; sy = float(sv @ yv)
        if sy > 1e-12 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
            if len(S_h) >= 20:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(sv); Y_h.append(yv); R_h.append(1.0 / sy)
        f, g = f_new, g_new
        if it % 40 == 0 or it == steps:
            e_now = recenter(); f, g = eval_fg(V, q); h0 = precond()
            print(f"  [{label}] it={it:4d} err2={1e3*e_now:.2f} mHa ({it/(time.time()-t0):.2f} it/s)", flush=True)


V_m, W_m = merge_sample_init(8, 127, 54, seed=42)
bench_lbfgs(V_m, W_m, steps=80, label="sample_merge")

rng = np.random.default_rng(42)
V_r = rng.standard_normal((8, 127, N))
V_r /= np.linalg.norm(V_r, axis=2, keepdims=True)
W_r = 0.05 * np.abs(rng.standard_normal((8, 127, 54)))
bench_lbfgs(V_r, W_r, steps=80, label="random_init")
