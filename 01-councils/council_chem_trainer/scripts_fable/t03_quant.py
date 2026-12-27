"""t03 -- b-bit Givens-tree quantisation lab on a converged tied basin of reduced FeMoCo (n = 24).

Pipelines (every final number is the exact non-linear e2 of an INTEGER table after an exact weight re-solve):
  nearest        round every angle, keep W
  nearest_refit  round every angle, exact W re-solve
  adam_sin       Adam on (theta, W) with the stiffness-weighted annealed sin^2 penalty, snap, refit
  qat_sin        same penalty schedule (wave-12 'Integrated' recipe) but with the LM-CG inner solver
  admm           unweighted ADMM (uniform rho ramp), LM-CG inner solver
  shl_<order>    Sequential Hessian-compensated Locking = non-linear Babai/OBQ:
                 lock a block of angles on the grid, re-optimise ALL remaining angles + W by LM-CG, repeat.
                 order: stiff (marginal stiffness, descending) | soft | near (closest to grid first) | random
  +gls           discrete polish: exact single-word +-1 moves (closed-form rank-two update), exact W re-solve

usage: python t03_quant.py BASIN bits [K] [inner] [pipes]
"""
import sys
import time

import tlab as T
import numpy as np

basin = sys.argv[1]
bits = int(sys.argv[2])
K = int(sys.argv[3]) if len(sys.argv) > 3 else 60
inner = int(sys.argv[4]) if len(sys.argv) > 4 else 10
pipes = sys.argv[5].split(",") if len(sys.argv) > 5 else ["adam_sin", "qat_sin", "admm", "shl_stiff", "shl_soft", "shl_near", "shl_random"]
solver = sys.argv[6] if len(sys.argv) > 6 else "lm"          # inner solver: lm = LM-CG (25 CG), pl = block-preconditioned L-BFGS


def inner_opt(PT, x):
    """Same evaluation budget for both solvers: inner * 26 gradient-equivalents."""
    if solver == "lm":
        return T.lmcg(PT, x, inner, lam=1e-2, cg_max=25, cg_tol=0.1)
    return T.plbfgs(PT, x, 26 * inner, update=40)

z = np.load(T.CACHE / f"basin_{basin}.npz")
m = T.load_m(24)
md = T.Model(m, z["tie"], z["W"].shape[2])
ch = T.Chart(T.balanced_tree(md.n), bits)
U0, W0 = z["U"], z["W"]
th0 = ch.encode(U0)
e_cont = md.e2(U0, W0)
na = md.n - 1
nth = md.N * na
tag = f"t03_quant_{basin}_b{bits}" + (f"_{sys.argv[7]}" if len(sys.argv) > 7 else "")
out = {"basin": basin, "bits": bits, "K": K, "inner": inner, "solver": sys.argv[6] if len(sys.argv) > 6 else "lm", "e_cont_mHa": e_cont, "n_angles": nth, "pipes": {}}
print(f"basin {basin}: e_cont {e_cont:.4f} mHa, N {md.N}, angles {nth}, bits {bits}, step {ch.step:.5f}", flush=True)


def quad(e):
    return float(np.sqrt(max(e * e - e_cont * e_cont, 0.0)))


def refit(q, W):
    U, _ = ch.decode(q * ch.step)
    Wn, f, _ = md.w_solve(U, W, sweeps=400, tol=1e-13)
    return Wn, 1e3 * float(np.sqrt(f))


def stiffness(th, W):
    """sqrt of the marginal GN curvature  (J^T J)_ii = 4 ||a_d||^2 amp^2  (isotropic part)."""
    U, amp = ch.decode(th)
    _, _, Y = md.core(U, W)
    a2 = np.sum(md.carriers(W, Y) ** 2, axis=1)
    return np.abs(amp) * np.sqrt(4.0 * a2)[:, None]


def gls(q, W, rounds=4, sweeps=8, seed=0):
    """Greedy exact local search over single-word +-1 moves with closed-form rank-two residual updates."""
    rng = np.random.default_rng(seed)
    q = q.copy()
    N, R, B, C = md.N, md.R, md.B, md.C
    ar = np.arange(na)
    total = 0
    for rd in range(rounds):
        U, _ = ch.decode(q * ch.step)
        Z = md.pack(U)
        Y3 = np.matmul(W.transpose(0, 2, 1), Z[md.tie])
        Y = Y3.reshape(R * C, -1)
        E = md.m - Y.T @ Y
        f = float(np.sum(E * E))
        A = md.scat @ np.matmul(W, Y3).reshape(R * B, -1)
        Lam = np.zeros((N, N))
        for r in range(R):
            t = md.tie[r]
            Lam[np.ix_(t, t)] += W[r] @ W[r].T
        s = np.diag(Lam).copy()
        moved_rd = 0
        for sw in range(sweeps):
            moved = 0
            for d in rng.permutation(N):
                cand = np.repeat(q[d][None, :], 2 * na, axis=0)
                cand[ar, ar] += 1
                cand[na + ar, ar] -= 1
                dp = md.pack(ch.decode(cand * ch.step)[0]) - Z[d]
                a = A[d]
                q1 = np.sum((dp @ E) * dp, axis=1)
                n2 = np.sum(dp * dp, axis=1)
                da = dp @ a
                df = (-4.0 * (dp @ (E @ a)) - 2.0 * s[d] * q1 + 2.0 * n2 * (a @ a) + 2.0 * da * da
                      + s[d] ** 2 * n2 * n2 + 4.0 * s[d] * da * n2)
                j = int(np.argmin(df))
                if df[j] < -1e-10 * f:
                    dl = dp[j]
                    q[d] = cand[j]
                    E -= np.outer(dl, a) + np.outer(a, dl) + s[d] * np.outer(dl, dl)
                    A += np.outer(Lam[:, d], dl)
                    Z[d] += dl
                    f += df[j]
                    moved += 1
            moved_rd += moved
            if moved == 0:
                break
        total += moved_rd
        W, e = refit(q, W)
        if moved_rd == 0:
            break
    return q, W, e, total


def finish(name, th, W, t0, extra=None):
    q = np.rint(th / ch.step).astype(np.int64)
    e_snap = md.e2(ch.decode(q * ch.step)[0], W)
    Wr, e_ref = refit(q, W)
    t1 = time.time()
    qg, Wg, e_gls, moves = gls(q, Wr)
    rec = {"e_snap": e_snap, "e_refit": e_ref, "q_refit": quad(e_ref), "e_gls": e_gls, "q_gls": quad(e_gls),
           "gls_moves": moves, "seconds": t1 - t0, "gls_seconds": time.time() - t1,
           "grads": md.evals, "hvps": md.hvps}
    if extra:
        rec.update(extra)
    out["pipes"][name] = rec
    print(f"{name:14s} snap {e_snap:9.3f}  refit {e_ref:8.3f} (q {quad(e_ref):7.3f})  +gls {e_gls:8.3f} "
          f"(q {quad(e_gls):7.3f}, {moves} moves)  {t1 - t0:6.0f}s + {time.time() - t1:4.0f}s", flush=True)
    T.dump(tag + ".json", out)
    return qg, Wg


def sin_schedule(k, sen, smax, K):
    """wave-12 'Integrated' ramp: h = 0.008 (sen/tau)^8 clipped to [1e-8, 2]; tau falls geometrically."""
    if k >= K:
        return np.full_like(sen, [2.0, 12.0, 72.0][k - K])
    tau = smax * (1.0 / 1500.0) ** (k / (K - 1))
    return np.clip(0.008 * np.minimum(sen / tau, 15.0) ** 8, 1e-8, 2.0)


def lns(q, W, seconds, frac=0.1, seed=0, n_open=60, n_close=40):
    """Large-neighbourhood search = iterated SHL: re-open all angles of a random 10 % of the vectors, re-optimise
    them continuously (everything else stays integer), re-lock stiff-first in 5 sub-rounds; keep if better."""
    rng = np.random.default_rng(seed)
    PT = T.ProbTheta(md, ch)
    bq, bW = q.copy(), W.copy()
    fb = md.f(ch.decode(bq * ch.step)[0], bW)
    t0 = time.time()
    tried = acc = 0
    cuts = (0.05, 0.2, 0.45, 0.7, 1.0)
    while time.time() - t0 < seconds:
        vecs = rng.choice(md.N, size=max(1, int(frac * md.N)), replace=False)
        free = np.zeros((md.N, na), dtype=bool)
        free[vecs] = True
        free = free.ravel()
        opened = np.flatnonzero(free)
        PT.free = free.copy()
        x = PT.join(bq * ch.step, bW)
        x, _ = T.plbfgs(PT, x, n_open, update=30)
        done = 0
        for c in cuts:
            th, Wc = PT.split(x)
            still = opened[PT.free[opened]]
            cnt = int(round(c * opened.size)) - done
            done += cnt
            if cnt <= 0:
                continue
            key = stiffness(th, Wc).ravel()[still]
            sel = still[np.argsort(-key)[:cnt]]
            thf = th.ravel().copy()
            thf[sel] = np.rint(thf[sel] / ch.step) * ch.step
            PT.free[sel] = False
            x = PT.join(thf.reshape(th.shape), Wc)
            x, _ = T.plbfgs(PT, x, n_close, update=30)
        th, Wc = PT.split(x)
        qn = np.rint(th / ch.step).astype(np.int64)
        fn = md.f(ch.decode(qn * ch.step)[0], Wc)
        tried += 1
        if fn < fb:
            bq, bW, fb = qn, Wc.copy(), fn
            acc += 1
    return bq, bW, tried, acc


# ------------------------------------------------------------------------------------------------ run
md.evals = md.hvps = 0
t0 = time.time()
finish("nearest", th0, W0, t0)

for name in pipes:
    if name == "lns":
        continue
    md.evals = md.hvps = 0
    t0 = time.time()
    PT = T.ProbTheta(md, ch)
    x = PT.join(th0, W0)
    if name in ("qat_sin", "adam_sin", "qat_sin2x"):
        Kp = 2 * K if name.endswith("2x") else K
        smax = float(stiffness(th0, W0).max())
        mom = np.zeros_like(x)
        vel = np.zeros_like(x)
        step_id = 0
        n_adam = 12 * inner                                   # Adam steps per stage (same gradient count as LM-CG)
        for k in range(Kp + 3):
            th, W = PT.split(x)
            sen = stiffness(th, W)
            PT.pen = ("sin", sin_schedule(k, sen, smax, Kp) * sen * sen)
            if name != "adam_sin":
                x, _ = inner_opt(PT, x)
            else:
                for _ in range(n_adam):
                    step_id += 1
                    f, g, _ = PT.fg(x)
                    mom = 0.9 * mom + 0.1 * g
                    vel = 0.999 * vel + 0.001 * g * g
                    lr = 1.5e-3 * 0.5 * (1 + np.cos(np.pi * step_id / ((Kp + 3) * n_adam)))
                    x = x - lr * (mom / (1 - 0.9 ** step_id)) / (np.sqrt(vel / (1 - 0.999 ** step_id)) + 1e-12)
        th, W = PT.split(x)
        finish(name, th.copy(), W.copy(), t0)
    elif name == "admm":
        th, W = PT.split(x)
        sen = stiffness(th, W)
        mean_c = float(np.mean(sen * sen))
        zc = ch.snap(th)
        dual = np.zeros_like(th)
        prev = None
        for k in range(K + 3):
            rho = mean_c * (1e-3 * (3e4) ** (k / (K - 1)) if k < K else [60.0, 300.0, 3000.0][k - K])
            if prev is not None:
                dual *= prev / rho
            PT.pen = ("quad", np.full_like(th, rho), zc - dual)
            x, _ = inner_opt(PT, x)
            th, W = PT.split(x)
            zc = ch.snap(th + dual)
            dual += th - zc
            prev = rho
        finish(name, th.copy(), W.copy(), t0)
    elif name.startswith("shl_"):
        order = name[4:]
        rng = np.random.default_rng(5)
        free = np.ones(nth, dtype=bool)
        # in-the-loop coarse cosets: the softest fraction cf of the words is locked on a 2^ck times coarser grid
        # (their ck low bits are fixed to zero BEFORE everything else re-optimises) -- env COARSE="cf:ck"
        import os
        cf, ck = (float(v) for v in os.environ.get("COARSE", "0:0").split(":"))
        gstep = np.full(nth, ch.step)
        if cf > 0:
            s0 = stiffness(th0, W0).ravel()
            gstep[np.argsort(s0)[: int(cf * nth)]] = ch.step * 2 ** int(ck)
        c1 = 0.003
        prev_cnt = 0
        for k in range(K):
            cnt = nth if k == K - 1 else int(round(nth * c1 * (1.0 / c1) ** (k / (K - 1))))
            take = cnt - prev_cnt
            prev_cnt = cnt
            if take <= 0:
                continue
            th, W = PT.split(x)
            if order in ("stiff", "soft"):
                key = stiffness(th, W).ravel()
                key = -key if order == "stiff" else key
            elif order == "near":
                key = np.abs(th / ch.step - np.rint(th / ch.step)).ravel()
            else:
                key = rng.random(nth)
            key = np.where(free, key, np.inf)
            sel = np.argsort(key)[:take]
            thf = th.ravel().copy()
            thf[sel] = np.rint(thf[sel] / gstep[sel]) * gstep[sel]
            free[sel] = False
            PT.free = free
            x = PT.join(thf.reshape(th.shape), W)
            if free.any():
                x, _ = inner_opt(PT, x)
        th, W = PT.split(x)
        qg, Wg = finish(name, th.copy(), W.copy(), t0)
        if order == "stiff" and "lns" in pipes:
            t1 = time.time()
            ql, Wl, tried, acc = lns(qg, Wg, float(sys.argv[8]) if len(sys.argv) > 8 else 250.0)
            finish("shl_stiff_lns", ql * ch.step, Wl, t0, {"lns_tried": tried, "lns_accepted": acc, "lns_seconds": time.time() - t1})
print("done", flush=True)
