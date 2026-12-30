# Colab V8 independent cold seeds
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Adapted from Wave 12 initialize.py for official in-memory V2-APEX inputs."""
from scipy.fft import dct
from apex import np, math, time, t, I as TRIL_R, J as TRIL_C, N, D as NP, SC as PACKW
INV_PACKW = 1/PACKW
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

    seeds = [int(ord_k[0] if seed==42 else rng.choice(ord_k[:R*3]))]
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

    # Seed-dependent initialization even if no random fill was necessary.
    if seed!=42:
        V+=rng.normal(0,.001,V.shape)
        V/=np.linalg.norm(V,axis=-1,keepdims=True)
    t.backends.cuda.matmul.allow_tf32 = False
    dev = t.device("cuda")
    rr_t = t.tensor(TRIL_R, device=dev)
    cc_t = t.tensor(TRIL_C, device=dev)
    pw_t = t.tensor(PACKW, dtype=t.float32, device=dev)
    Xp_t = t.tensor(Xp_all, dtype=t.float32, device=dev)
    Vt = t.tensor(V, dtype=t.float32, device=dev, requires_grad=True)
    qt = t.tensor(np.sqrt(W), dtype=t.float32, device=dev, requires_grad=True)
    lr = .05
    states=[(p,t.zeros_like(p),t.zeros_like(p)) for p in (Vt,qt)]
    for it in range(600):
        Vt.grad=qt.grad=None
        Vn = Vt / Vt.norm(dim=2, keepdim=True).clamp_min(1e-8)
        P = (Vn.unsqueeze(-1)*Vn.unsqueeze(-2)).flatten(-2).index_select(-1,rr_t*N+cc_t) * pw_t
        X = t.matmul((qt * qt).transpose(1, 2), P)
        loss = ((X - Xp_t) ** 2).sum()
        loss.backward()
        with t.no_grad():
            for param,moment,sq in states:
                moment.lerp_(param.grad,0.1)
                sq.mul_(.999).addcmul_(param.grad,param.grad,value=.001)
                param.addcdiv_(moment,(sq.sqrt()/math.sqrt(1-.999**(it+1))).add_(1e-8),value=-lr/(1-.9**(it+1)))
        if it in (250, 450):
            lr *= 0.35

    V = Vt.detach().cpu().numpy().astype(np.float64)
    V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
    W = (qt.detach().cpu().numpy().astype(np.float64)) ** 2

    P3 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.matmul(W.transpose(0, 2, 1), P3).reshape(R * C, NP)
    num = float(np.sum((X0 @ M) * X0))
    den = float(np.sum((X0 @ X0.T) ** 2))
    W *= math.sqrt(max(num / max(den, 1e-12), 1e-6))
    psd_err = float(np.linalg.norm(M - Xp_all.reshape(R * C, NP).T @ Xp_all.reshape(R * C, NP)))
    e0 = float(np.linalg.norm(M - X0.T @ X0 * num/max(den, 1e-12)))
    print(
        f"[INIT] Overparam PSD ({R},{B},{C}): chol_err={1e3*chol_err:.2f} mHa | "
        f"PSD-cone floor={1e3*psd_err:.1f} mHa | init_err2={1e3*e0:.2f} mHa ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return V, W


