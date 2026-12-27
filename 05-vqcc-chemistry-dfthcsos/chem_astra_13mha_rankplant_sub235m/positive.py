# SPDX-License-Identifier: Apache-2.0
# Adapted from Moonshot Research Lab #3, fade_shrink_gpu.py and boost_c48_gpu.py.
import torch, numpy as np, math,time
from scipy.fft import dct
from raw import i as TRIL_R,j as TRIL_C,fac as PACKW,n as N
from dual import makeY
NP=len(PACKW)
INV_PACKW=1/PACKW
def exact_error2(u,w,M):
    y=makeY(u,w)
    return float(np.linalg.norm(M-y.T@y))

def overparam_psd_init(R: int, B: int, C: int, M: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Pivoted Cholesky + Spatial Clustering + Intra-Cluster PSD Procrustes + 600-step GPU PSD Projection."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    K = R * C
    diag = np.diag(M).copy()
    L = np.zeros((NP, K), dtype=np.float64)
    for k in range(K):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        if dp <= 1e-12:
            break
        col = M[:, p].copy()
        if k > 0:
            col -= L[:, :k] @ L[p, :k]
        col /= math.sqrt(dp)
        L[:, k] = col
        diag = np.maximum(diag - col * col, 0.0)
    chol_err = float(np.linalg.norm(M - L @ L.T))

    mats = np.zeros((K, N, N), dtype=np.float64)
    mats[:, TRIL_R, TRIL_C] = L.T * INV_PACKW[None, :]
    mats = mats + mats.swapaxes(1, 2) - np.einsum("kii->ki", mats)[:, None, :] * np.eye(N)[None, :, :]
    tr_all = np.einsum("kii->k", mats)
    sgn_tr = np.where(tr_all < 0.0, -1.0, 1.0)
    mats *= sgn_tr[:, None, None]
    L *= sgn_tr[None, :]
    tr_abs = np.abs(tr_all)

    profs = np.sum(mats * mats, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-12)
    knorms = np.linalg.norm(L, axis=0)
    ord_k = np.argsort(-knorms)

    seeds = [int(ord_k[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ord_k[: min(K, R * 12)]
        sims = profs[pool] @ np.asarray(cents).T
        ms = sims.max(axis=1)
        for si, pk in enumerate(pool):
            if int(pk) in seeds:
                ms[si] = 2.0
        nxt = int(pool[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents, dtype=np.float64)

    groups: list[list[int]] = [[] for _ in range(R)]
    for _ in range(12):
        sim = profs @ cents_arr.T
        groups = [[] for _ in range(R)]
        for ki in ord_k:
            for g in np.argsort(-sim[ki]):
                if len(groups[g]) < C:
                    groups[g].append(int(ki))
                    break
        for g in range(R):
            cv = profs[groups[g]].mean(axis=0)
            cents_arr[g] = cv / max(np.linalg.norm(cv), 1e-12)

    Xp_all = np.zeros((R, C, NP), dtype=np.float64)
    V = np.zeros((R, B, N), dtype=np.float64)
    W = np.zeros((R, B, C), dtype=np.float64)

    for r in range(R):
        Xg = L[:, groups[r]].T
        tg = tr_abs[groups[r]].copy()
        tg /= max(float(np.linalg.norm(tg)), 1e-12)
        e0 = np.zeros(C, dtype=np.float64)
        e0[0] = 1.0
        u = tg - e0
        if float(np.linalg.norm(u)) > 1e-12:
            u /= float(np.linalg.norm(u))
            H_ref = np.eye(C) - 2.0 * np.outer(u, u)
        else:
            H_ref = np.eye(C)
        Xr = dct(H_ref @ Xg, type=2, norm="ortho", axis=0)
        for _ in range(10):
            mg = np.zeros((C, N, N), dtype=np.float64)
            mg[:, TRIL_R, TRIL_C] = Xr * INV_PACKW[None, :]
            mg = mg + mg.swapaxes(1, 2) - np.einsum("kii->ki", mg)[:, None, :] * np.eye(N)[None, :, :]
            w_e, v_e = np.linalg.eigh(mg)
            mp = np.einsum("kij,kj,klj->kil", v_e, np.maximum(w_e, 0.0), v_e)
            Xp_g = mp[:, TRIL_R, TRIL_C] * PACKW[None, :]
            U_s, _, Vt_s = np.linalg.svd(Xp_g @ Xg.T, full_matrices=False)
            Xr = (U_s @ Vt_s) @ Xg

        mg = np.zeros((C, N, N), dtype=np.float64)
        mg[:, TRIL_R, TRIL_C] = Xr * INV_PACKW[None, :]
        mg = mg + mg.swapaxes(1, 2) - np.einsum("kii->ki", mg)[:, None, :] * np.eye(N)[None, :, :]
        w_e, v_e = np.linalg.eigh(mg)
        wp = np.maximum(w_e, 0.0)
        mp = np.einsum("kij,kj,klj->kil", v_e, wp, v_e)
        Xp_all[r] = mp[:, TRIL_R, TRIL_C] * PACKW[None, :]

        cands = []
        for ci in range(C):
            for j in range(N):
                if wp[ci, j] > 1e-5:
                    cands.append((float(wp[ci, j]), v_e[ci, :, j]))
        cands.sort(key=lambda t: -t[0])
        chosen: list[np.ndarray] = []
        for _, vec in cands:
            if all(abs(float(vec @ x)) < 0.96 for x in chosen):
                chosen.append(vec)
                if len(chosen) == B:
                    break
        g_prof = profs[groups[r]].sum(axis=0)
        while len(chosen) < B:
            v = rng.standard_normal(N) * np.sqrt(g_prof + 0.05)
            v /= max(float(np.linalg.norm(v)), 1e-12)
            chosen.append(v)
        V[r] = np.asarray(chosen, dtype=np.float64)
        W[r] = np.maximum(np.einsum("bp,cpq,bq->bc", V[r], mp, V[r], optimize=True), 1e-4)

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    rr_t = torch.tensor(TRIL_R, device=dev)
    cc_t = torch.tensor(TRIL_C, device=dev)
    pw_t = torch.tensor(PACKW, dtype=torch.float32, device=dev)
    Xp_t = torch.tensor(Xp_all, dtype=torch.float32, device=dev)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev, requires_grad=True)
    qt = torch.tensor(np.sqrt(W), dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([Vt, qt], lr=0.05)
    for it in range(600):
        opt.zero_grad()
        Vn = Vt / Vt.norm(dim=2, keepdim=True).clamp_min(1e-8)
        P = Vn[:, :, rr_t] * Vn[:, :, cc_t] * pw_t
        X = torch.matmul((qt * qt).transpose(1, 2), P)
        loss = ((X - Xp_t) ** 2).sum()
        loss.backward()
        opt.step()
        if it in (250, 450):
            for g_opt in opt.param_groups:
                g_opt["lr"] *= 0.35

    V = Vt.detach().cpu().numpy().astype(np.float64)
    V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
    W = (qt.detach().cpu().numpy().astype(np.float64)) ** 2

    P3 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.matmul(W.transpose(0, 2, 1), P3).reshape(R * C, NP)
    num = float(np.sum((X0 @ M) * X0))
    den = float(np.sum((X0 @ X0.T) ** 2))
    W *= math.sqrt(max(num / max(den, 1e-12), 1e-6))
    psd_err = float(np.linalg.norm(M - Xp_all.reshape(R * C, NP).T @ Xp_all.reshape(R * C, NP)))
    e0 = exact_error2(V, W, M)
    print(
        f"[INIT] Overparam PSD ({R},{B},{C}): chol_err={1e3*chol_err:.2f} mHa | "
        f"PSD-cone floor={1e3*psd_err:.1f} mHa | init_err2={1e3*e0:.2f} mHa ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return V, W
def exact_drop_masks(V: np.ndarray, W: np.ndarray, M: np.ndarray, B_next: int, C_next: int) -> tuple[np.ndarray, np.ndarray]:
    """Select weakest (B - B_next) vectors and (C - C_next) squares per group via EXACT leave-one-out damage."""
    R, B, C = W.shape
    P = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X = np.matmul(W.transpose(0, 2, 1), P)
    Xf = X.reshape(R * C, NP)
    E = M - Xf.T @ Xf

    XE = Xf @ E
    imp_c = (2.0 * np.sum(XE * Xf, axis=1) + np.sum(Xf * Xf, axis=1) ** 2).reshape(R, C)
    drop_c = np.zeros((R, C), dtype=bool)
    k_c = C - C_next
    if k_c > 0:
        for r in range(R):
            drop_c[r, np.argsort(imp_c[r])[:k_c]] = True

    Pf = P.reshape(R * B, NP)
    EP = (Pf @ E).reshape(R, B, NP)
    drop_b = np.zeros((R, B), dtype=bool)
    k_b = B - B_next
    if k_b > 0:
        for r in range(R):
            Y = W[r] @ X[r]
            s = np.sum(W[r] * W[r], axis=1)
            py = np.sum(P[r] * Y, axis=1)
            yy = np.sum(Y * Y, axis=1)
            e_py = np.sum(EP[r] * Y, axis=1)
            e_pp = np.sum(EP[r] * P[r], axis=1)
            imp_b = 4.0 * e_py - 2.0 * s * e_pp + 2.0 * yy + 2.0 * (py ** 2) - 4.0 * s * py + (s ** 2)
            drop_b[r, np.argsort(imp_b)[:k_b]] = True
    return drop_b, drop_c


def residual_boost_addc(V: np.ndarray, W: np.ndarray, M: np.ndarray, add_c: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    R, B, C = W.shape
    Vn = V / np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
    P = Vn[:, :, TRIL_R] * Vn[:, :, TRIL_C] * PACKW[None, None, :]  # (R, B, NP)
    X = np.matmul(W.transpose(0, 2, 1), P).reshape(R * C, NP)
    E = M - X.T @ X
    e0 = float(np.linalg.norm(E))

    # Top positive eigenmodes of the exact residual E = M - X^T X
    evals, evecs = np.linalg.eigh(0.5 * (E + E.T))
    ord_e = np.argsort(-evals)
    K_new = R * add_c
    pos_idx = [int(i) for i in ord_e if evals[i] > 1e-10][:K_new]
    print(
        f"[BOOST] start err2={1e3*e0:.4f} mHa | top-{len(pos_idx)} pos residual evals: "
        f"max={1e3*evals[pos_idx[0]]:.4f} mHa, min={1e3*evals[pos_idx[-1]]:.4f} mHa, "
        f"sum_sq={1e6*float(np.sum(evals[pos_idx]**2)):.1f} mHa^2",
        flush=True,
    )

    # Match each residual eigenmode to the group whose positive cone {P[r]} best aligns with it
    gens = []
    for i in pos_idx:
        g = math.sqrt(float(evals[i])) * evecs[:, i]
        # Flip sign so sum of positive projections is maximized
        if float(np.sum(np.maximum(P @ g, 0.0))) < float(np.sum(np.maximum(P @ (-g), 0.0))):
            g = -g
        gens.append(g)
    while len(gens) < K_new:
        g = rng.standard_normal(NP) * 1e-4
        gens.append(g)
    G_arr = np.asarray(gens, dtype=np.float64)  # (K_new, NP)

    # Score (K_new, R) by positive projection norm onto group r's basis P[r]
    scores = np.zeros((K_new, R), dtype=np.float64)
    for r in range(R):
        proj = np.maximum(P[r] @ G_arr.T, 0.0)  # (B, K_new)
        scores[:, r] = np.linalg.norm(proj, axis=0)

    groups: list[list[int]] = [[] for _ in range(R)]
    for ki in range(K_new):
        for r in np.argsort(-scores[ki]):
            if len(groups[r]) < add_c:
                groups[r].append(ki)
                break

    W_new = np.zeros((R, B, C + add_c), dtype=np.float64)
    W_new[:, :, :C] = W
    for r in range(R):
        Pr = P[r]  # (B, NP)
        for j_c, ki in enumerate(groups[r]):
            gk = G_arr[ki]
            # Solve damped positive projection + optimal 1D step along E!
            w_col = np.maximum(Pr @ gk, 0.0) + 1e-4 * np.abs(rng.standard_normal(B))
            xr = w_col @ Pr  # (NP,)
            x2 = float(np.dot(xr, xr))
            xEx = float(xr @ (E @ xr))
            if xEx > 0.0 and x2 > 1e-18:
                alpha = math.sqrt(min(xEx / (x2 * x2), 1.0))
                w_col *= alpha
            else:
                w_col *= 1e-3 / max(math.sqrt(x2), 1e-6)
            W_new[r, :, C + j_c] = w_col

    e_after = exact_error2(Vn, W_new, M)
    print(f"[BOOST] ({R},{B},{C}) -> ({R},{B},{C+add_c}): step-0 err2 = {1e3*e_after:.4f} mHa ({time.time()-t0:.1f}s)", flush=True)
    return Vn, W_new



