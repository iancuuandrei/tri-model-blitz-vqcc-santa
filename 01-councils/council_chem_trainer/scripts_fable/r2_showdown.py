"""r2_showdown -- Round 2 clash #1: equal start, equal CPU time, 7 bits, S2(6,40,15).

Every arm starts from the SAME converged flat basin and (unless stated) the SAME Givens tree (Astra's pooled
sensitivity Huffman tree built on that basin), runs single-threaded for BUDGET seconds of process CPU time, and is
scored the same way: exact non-linear e2 of the integer table after an exact block Eckart-Young weight re-solve.

Arms
  shl[K]          Fable: stiff-first sequential locking, K geometric rounds (default 160), preconditioned L-BFGS
  shlbabai[K]     same schedule/solver, but each locked block is rounded by Neon's coupled-Hessian LLL-Babai (K=32)
  m5pl            Neon's M5 schedule (10 waves) + Neon's LLL-Babai rounding, Fable's preconditioned inner solver
  m5native        Neon's M5 as written (his functions, his un-preconditioned L-BFGS-B), waves time-sliced
  m4native        Neon's stiff-first control M4a as written (8 waves, nearest rounding)
  m1native        Neon's port of the wave-12 sin^2 QAT as written (39 stages), time-sliced
  qatpl           sin^2 QAT schedule (80+3 stages) with Fable's preconditioned inner solver
  astra_sin / astra_sinpair / astra_lockpair     Astra's quant.py arms (his engine), 80 % path + 20 % integer search
  shl+pair, m5pl+pair     85 % of the budget on the locker, 15 % on Astra's compensated pair polish
  shl2p           two locking passes of 80 rounds (second pass keeps the 2 % stiffest words, frees and re-locks the rest)
Clash #2 (in-the-loop don't-cares; PCT = percentage of the 6 non-gauge bits per word that are fixed in advance)
  shldcPCT        Fable locker (160 rounds) on the strided coset grid q = s*z + p, s = 2^k_dc, p = random fill;
                  k_dc from the per-word water-filling allocation (cheapest first-order bits first, as in Neon's
                  fable_waterfill_dc_bits); lock order by stiffness * stride
  shl2lvl         same engine, Round-1 two-level allocation (softest 50 % of the words lose 3 bits = 25 %)
  neondcPCT       Neon's run_strided_babai_obq as written (fixed 10 waves x 140 iterations), same strides and fills
  neonm5fixed / neonm1fixed    Neon's M5 and sin^2 baseline as written (fixed iteration counts, 0 % don't-cares)
  posthocPCT      take the finished shl160 table, overwrite the don't-care bits with the fill, exact weight re-solve
The NEON / ASTRA code is imported read-only from scripts_neon / scripts_astra; nothing is written there.

usage: python r2_showdown.py BASIN ARM BUDGET [tree=astra|neon|balanced]
"""
import importlib
import sys
import time

import tlab as T
import numpy as np
from scipy.optimize import minimize

basin, arm, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
tree_kind = sys.argv[4] if len(sys.argv) > 4 else "astra"
ROOM = T.HERE.parent
sys.path.insert(0, str(ROOM / "scripts_astra"))
sys.path.insert(0, str(ROOM / "scripts_neon"))
sys.dont_write_bytecode = True
import engine as AE                                   # noqa: E402  (Astra)
import discrete as AD                                 # noqa: E402
m02 = importlib.import_module("02_quantization_arena_m24")     # Neon
clock = time.process_time

z = np.load(T.CACHE / f"basin_{basin}.npz")
m = T.load_m(24)
tie = z["tie"]
md = T.Model(m, tie, z["W"].shape[2])
U0, W0 = z["U"].copy(), z["W"].copy()
e_cont = md.e2(U0, W0)
TA = AE.Tree(U0, W0)
nm = m02.TiedDFTHC(m, md.tp, md.tq, md.sc, md.R, md.B, md.C, tie)
if tree_kind == "astra":
    edges = np.array(TA.ed, dtype=np.int64)
elif tree_kind == "neon":
    _, _, Y0 = md.core(U0, W0)
    edges = m02.build_hub_tree(U0, np.sum(md.carriers(W0, Y0) ** 2, axis=1) ** 0.9)
else:
    edges = T.balanced_tree(md.n)
ch = T.Chart(edges, 7)
step = ch.step
th0 = ch.encode(U0)
na = md.n - 1
nth = md.N * na
assert np.abs(ch.decode(th0)[0] - U0).max() < 1e-12
gstride = np.ones(nth, dtype=np.int64)          # coset stride per word (1 = full 7-bit grid)
gfill = np.zeros(nth, dtype=np.int64)           # coset offset per word


def alloc_waterfill(frac, cap=5, seed=2026):
    """Drop the cheapest first-order bits first: bit j of word i costs 3 * 4^j * h_i (h = marginal stiffness)."""
    h = (stiffness(th0, W0).ravel()) ** 2
    cost = np.concatenate([3.0 * 4.0 ** j * h for j in range(cap)])
    word = np.tile(np.arange(nth), cap)
    take = np.argsort(cost, kind="mergesort")[: int(round(frac * 6 * nth))]
    k = np.bincount(word[take], minlength=nth)
    rng = np.random.default_rng(seed)
    gstride[:] = 1 << k
    gfill[:] = rng.integers(0, 32, size=nth) % gstride
    return float(k.sum()) / (6 * nth)


def alloc_twolevel(f, k, seed=2026):
    h = stiffness(th0, W0).ravel()
    soft = np.argsort(h)[: int(f * nth)]
    gstride[soft] = 1 << k
    gfill[:] = np.random.default_rng(seed).integers(0, 32, size=nth) % gstride
    return f * k / 6.0


def stiffness(th, W):
    U, amp = ch.decode(th)
    _, _, Y = md.core(U, W)
    return np.abs(amp) * np.sqrt(4.0 * np.sum(md.carriers(W, Y) ** 2, axis=1))[:, None]


def babai_round(thf, W, sel, use_lll):
    """Neon's coupled-Hessian (LLL-)Babai rounding of the angles `sel` (flat indices), chunks of 32 / 64."""
    a = thf.reshape(md.N, na)
    residual = nm.eval_and_grad_angles(a, W, edges)[-1]
    csz = 32 if use_lll else 64
    for s0 in range(0, len(sel), csz):
        chunk = sel[s0:s0 + csz]
        idx = [(int(i // na), int(i % na)) for i in chunk]
        H, g = m02.build_coupled_hessian_for_subset(nm, a, W, edges, idx, residual)
        thf[chunk] = m02.babai_cvp_solve(H, g, thf[chunk], step, use_lll=use_lll) * step
        if use_lll and s0 + csz < len(sel):
            residual = nm.eval_and_grad_angles(thf.reshape(md.N, na), W, edges)[-1]


RHO = float(__import__("os").environ.get("R2_RHO", "0"))      # keep the negative-core price on while locking


def my_locker(end, counts, rule, start=None):
    """start = (theta, W, free mask, relax_until): second locking pass over a table whose stiffest words stay fixed."""
    PT = T.ProbTheta(md, ch)
    PT.rho_neg = RHO
    x = PT.join(th0, W0)
    free = np.ones(nth, dtype=bool)
    prev = 0
    if start is not None:
        x = PT.join(start[0], start[1])
        free = start[2].copy()
        prev = int(nth - free.sum())
        PT.free = free
        x, _ = T.plbfgs(PT, x, 10 ** 7, update=40, tmax=max(start[3] - clock(), 0.0), clock=clock)
    for k, cnt in enumerate(counts):
        take = cnt - prev
        prev = cnt
        if take <= 0:
            continue
        th, W = PT.split(x)
        key = -stiffness(th, W).ravel() * gstride
        key[~free] = np.inf
        sel = np.argsort(key)[:take]
        thf = th.ravel().copy()
        if rule == "nearest":
            thf[sel] = step * (gstride[sel] * np.rint((thf[sel] / step - gfill[sel]) / gstride[sel]) + gfill[sel])
        else:
            babai_round(thf, W, sel, use_lll=cnt <= 0.36 * nth)
        free[sel] = False
        PT.free = free
        x = PT.join(thf.reshape(th.shape), W)
        if free.any():
            left = sum(1 for c in counts[k:] if c < nth) or 1
            x, _ = T.plbfgs(PT, x, 10 ** 7, update=40, tmax=max((end - clock()) / left, 0.0), clock=clock)
    th, W = PT.split(x)
    return np.rint(th / step).astype(np.int64), W.copy()


def geo(K):
    c1 = 0.003
    return [nth if k == K - 1 else int(round(nth * c1 * (1.0 / c1) ** (k / (K - 1)))) for k in range(K)]


M5_FRACS = [0.025, 0.055, 0.10, 0.16, 0.24, 0.35, 0.50, 0.68, 0.85, 1.00]
M4_FRACS = [0.05, 0.12, 0.22, 0.35, 0.50, 0.68, 0.85, 1.00]


def lbfgsb_deadline(fg, x0, deadline, maxcor):
    """SciPy L-BFGS-B as in Neon's code, stopped at a CPU deadline; returns the best point evaluated."""
    best = [np.inf, x0.copy()]

    def wrapped(x):
        f, g = fg(x)
        if f < best[0]:
            best[0], best[1] = f, x.copy()
        if clock() > deadline:
            raise StopIteration
        return f, g
    try:
        minimize(wrapped, x0, jac=True, method="L-BFGS-B", options={"maxiter": 10 ** 6, "maxfun": 10 ** 7, "maxcor": maxcor,
                                                                    "ftol": 0.0, "gtol": 0.0})
    except StopIteration:
        pass
    return best[1]


def neon_waves(end, fracs, babai):
    """Port of run_M5_babai_lll_obq / run_M4_obq_progressive (scripts_neon/02): identical rounding and ordering code,
    the fixed `maxiter=140` per wave replaced by an equal share of the CPU budget."""
    a = m02.encode_angles(U0, edges)
    W = W0.copy()
    locked = np.zeros(a.shape, dtype=bool)
    for wi, wf in enumerate(fracs):
        n_lock = int(round(wf * a.size)) - int(locked.sum())
        if n_lock <= 0:
            continue
        h_schur = nm.tied_response_and_stiffness(a, W, edges)[5]
        pick = np.argsort(-np.where(locked.ravel(), -1.0, h_schur.ravel()))[:n_lock]
        a_flat = a.ravel()
        if babai:
            residual = nm.eval_and_grad_angles(a, W, edges)[-1]
            use_lll = wf <= 0.36
            csz = 32 if use_lll else 64
            for s0 in range(0, len(pick), csz):
                chunk = pick[s0:s0 + csz]
                idx = [(int(i // na), int(i % na)) for i in chunk]
                H, g = m02.build_coupled_hessian_for_subset(nm, a, W, edges, idx, residual)
                a_flat[chunk] = m02.babai_cvp_solve(H, g, a_flat[chunk], step, use_lll=use_lll) * step
                if s0 + csz < len(pick) and use_lll:
                    residual = nm.eval_and_grad_angles(a_flat.reshape(a.shape), W, edges)[-1]
        else:
            a_flat[pick] = np.rint(a_flat[pick] / step) * step
        locked.ravel()[pick] = True
        a = a_flat.reshape(a.shape)
        free_idx = np.flatnonzero(~locked.ravel())
        nf = len(free_idx)
        if nf:
            def fg(x):
                ac = a.copy()
                ac.ravel()[free_idx] = x[:nf]
                loss, da, dW, *_ = nm.eval_and_grad_angles(ac, x[nf:].reshape(W.shape), edges)
                return loss, np.concatenate([da.ravel()[free_idx], dW.ravel()])
            left = len(fracs) - wi - 1
            xb = lbfgsb_deadline(fg, np.concatenate([a.ravel()[free_idx], W.ravel()]),
                                 clock() + (end - clock()) / max(left, 1), 25)
            a.ravel()[free_idx] = xb[:nf]
            W = xb[nf:].reshape(W.shape)
    return np.rint(a / step).astype(np.int64), W


def neon_m1(end):
    """Port of run_M1_wave12_sin2 (scripts_neon/02): same ramp and penalty; `maxiter=35` -> equal CPU share."""
    half = 64.0
    a = m02.encode_angles(U0, edges)
    W = W0.copy()
    nt = a.size
    count = 36
    ramp = np.r_[np.geomspace(0.94, 0.048, int(count * 0.53), endpoint=False),
                 np.geomspace(0.048, 0.0007, count - int(count * 0.53)), 0.00025, 0.0001, 0.00004]
    for ks, tau in enumerate(ramp):
        _, mass, _, mu_d, _, _ = nm.tied_response_and_stiffness(a, W, edges)
        sen = np.abs(mass) * np.sqrt(mu_d)[:, None]
        h = np.clip(0.008 * (np.minimum(sen / tau, 15.0) ** 8), 1e-8, 2.0)
        if ks >= count:
            h[:] = [2.0, 12.0, 72.0][ks - count]

        def fg(x):
            ac = x[:nt].reshape(a.shape)
            wc = x[nt:].reshape(W.shape)
            loss, da, dW, _, U, m_amp, Y, _ = nm.eval_and_grad_angles(ac, wc, edges)
            A_d = np.zeros((nm.nd, nm.npair))
            for r in range(nm.R):
                np.add.at(A_d, nm.tie[r], wc[r] @ Y[r])
            mu_c = np.sum(A_d * A_d, axis=1, keepdims=True)
            pen = float(np.sum(mu_c * h * (np.sin(half * ac) ** 2) / half ** 2 * m_amp ** 2))
            da_pen = mu_c * (m_amp ** 2) * h * np.sin(2.0 * half * ac) / half
            return loss + pen, np.concatenate([(da + da_pen).ravel(), dW.ravel()])
        xb = lbfgsb_deadline(fg, np.concatenate([a.ravel(), W.ravel()]), clock() + (end - clock()) / (len(ramp) - ks), 15)
        a = xb[:nt].reshape(a.shape)
        W = xb[nt:].reshape(W.shape)
    return np.rint(a / step).astype(np.int64), W


def my_qat(end, K=80):
    PT = T.ProbTheta(md, ch)
    x = PT.join(th0, W0)
    smax = float(stiffness(th0, W0).max())
    for k in range(K + 3):
        th, W = PT.split(x)
        sen = stiffness(th, W)
        if k >= K:
            hh = np.full_like(sen, [2.0, 12.0, 72.0][k - K])
        else:
            hh = np.clip(0.008 * np.minimum(sen / (smax * (1.0 / 1500.0) ** (k / (K - 1))), 15.0) ** 8, 1e-8, 2.0)
        PT.pen = ("sin", hh * sen * sen)
        x, _ = T.plbfgs(PT, x, 10 ** 7, update=40, tmax=max((end - clock()) / (K + 3 - k), 0.0), clock=clock)
    th, W = PT.split(x)
    return np.rint(th / step).astype(np.int64), W.copy()


def astra_arm(kind, tic, secs):
    """Port of quant.run (scripts_astra): the 'sin' and 'lock' branches with the checkpoint replaced by this basin."""
    assert tree_kind == "astra"
    a = TA.encode(U0)
    w = W0.copy()
    if kind.startswith("lock"):
        stages = 33
        fixed = np.zeros_like(a, dtype=bool)
        for k, size in enumerate(np.rint(np.geomspace(2, a.size, stages)).astype(int)):
            Uc, ctx = TA.decode(a)
            zz, y, e = AE.model(Uc, w)
            score = AE.dots(AE.add(w @ y), AE.add(w @ y)) * ctx[2] ** 2
            score[fixed] = np.inf
            fixed.ravel()[np.argsort(score.ravel())[-size:]] = True
            tgt = step * np.rint(a / step)
            a[fixed] = tgt[fixed]
            lo = np.where(fixed, tgt, -np.inf)
            hi = np.where(fixed, tgt, np.inf)
            w = AE.sweep(TA.decode(a)[0], w)
            a, w, _, _ = AE.solve(a, w, tic + 0.80 * secs * (k + 1) / stages, "row", tree=TA, box=(lo, hi), eps=4.e-5)
    else:
        ramp = np.r_[np.geomspace(.94, .048, 16, endpoint=False), np.geomspace(.048, .0007, 14), .00025, .0001, .00004]
        for k, tau in enumerate(ramp):
            Uc, ctx = TA.decode(a)
            zz, y, e = AE.model(Uc, w)
            s = np.sqrt(AE.dots(AE.add(w @ y), AE.add(w @ y))) * np.abs(ctx[2])
            hh = np.clip(.008 * np.minimum(15, s / tau) ** 8, 1.e-8, 2.)
            if k >= 30:
                hh.fill([2., 12., 72.][k - 30])
            a, w, _, _ = AE.solve(a, w, tic + 0.80 * secs * (k + 1) / 33, "row", tree=TA, pen=(hh, 64., 0.), eps=4.e-5)
    a = step * np.rint(a / step)
    a, w, stats = AD.polish(TA, a, w, tic + secs, "pair" if kind.endswith("pair") else "single")
    return np.rint(a / step).astype(np.int64), w, stats


tic = clock()
stats = {}
base = arm.split("+")[0]
frac = 0.85 if "+pair" in arm else 1.0
end = tic + frac * budget
if base.startswith("shlbabai"):
    q, W = my_locker(end, geo(int(base[8:] or 160)), "babai")
elif base.startswith("shldc") or base == "shl2lvl":
    stats["dc_fraction"] = alloc_twolevel(0.5, 3) if base == "shl2lvl" else alloc_waterfill(float(base[5:]) / 100.0)
    q, W = my_locker(end, geo(160), "nearest")
    assert np.all((q.ravel() - gfill) % gstride == 0)
elif base.startswith("neondc"):
    m06 = importlib.import_module("06_strided_babai_inloop_piggyback_and_iterated_obq")
    stats["dc_fraction"] = alloc_waterfill(float(base[6:]) / 100.0)
    q, W, _ = m06.run_strided_babai_obq(nm, m02.encode_angles(U0, edges), W0.copy(), edges, 7, gstride.reshape(md.N, na),
                                        gfill.reshape(md.N, na), schur_project=False, iter_relax=False)
elif base == "neonm5fixed":
    q, W, _ = m02.run_M5_babai_lll_obq(nm, m02.encode_angles(U0, edges), W0.copy(), edges, 7)
elif base == "neonm1fixed":
    q, W, _ = m02.run_M1_wave12_sin2(nm, m02.encode_angles(U0, edges), W0.copy(), edges, 7)
elif base.startswith("posthoc"):
    stats["dc_fraction"] = alloc_waterfill(float(base[7:]) / 100.0)
    zt = np.load(T.CACHE / f"r2tab_{basin}_shl160_{tree_kind}.npz")
    q = (((zt["q"].ravel() % 128) & ~(gstride - 1)) | gfill).reshape(md.N, na)
    W = zt["W"]
    stats["e_posthoc_no_refit"] = md.e2(ch.decode(q * step)[0], W)
elif base == "shl2p":
    # two locking passes (Opus #3's scheme): after pass 1 keep the 2 % stiffest words on their grid values,
    # free everything else, re-converge, lock again; keep the better table
    q1, W1 = my_locker(tic + 0.47 * frac * budget, geo(80), "nearest")
    e1 = md.e2(ch.decode(q1 * step)[0], W1)
    sen = stiffness(q1 * step, W1).ravel()
    free2 = np.ones(nth, dtype=bool)
    nkeep = int(0.02 * nth)
    free2[np.argsort(-sen)[:nkeep]] = False
    nf = nth - nkeep
    cnt2 = [nkeep + (nf if k == 79 else int(round(nf * 0.003 * (1.0 / 0.003) ** (k / 79.0)))) for k in range(80)]
    q2, W2 = my_locker(end, cnt2, "nearest", start=(q1 * step, W1, free2, tic + 0.57 * frac * budget))
    e2_ = md.e2(ch.decode(q2 * step)[0], W2)
    stats.update(pass1=e1, pass2=e2_)
    q, W = (q2, W2) if e2_ < e1 else (q1, W1)
elif base.startswith("shl"):
    q, W = my_locker(end, geo(int(base[3:] or 160)), "nearest")
elif base == "m5pl":
    q, W = my_locker(end, [int(round(f * nth)) for f in M5_FRACS], "babai")
elif base == "m5native":
    q, W = neon_waves(end, M5_FRACS, True)
elif base == "m4native":
    q, W = neon_waves(end, M4_FRACS, False)
elif base == "m1native":
    q, W = neon_m1(end)
elif base == "qatpl":
    q, W = my_qat(end)
elif base.startswith("astra_"):
    q, W, stats = astra_arm(base[6:], tic, budget)
else:
    raise SystemExit("unknown arm " + arm)
e_lock = md.e2(ch.decode(q * step)[0], W)
if "+pair" in arm:
    assert tree_kind == "astra"
    a, W, stats = AD.polish(TA, q * step, W, tic + budget, "pair")
    q = np.rint(a / step).astype(np.int64)
cpu = clock() - tic
Uq = ch.decode(q * step)[0]
e_method = md.e2(Uq, W)
Wx, fx, _ = md.w_solve(Uq, W, sweeps=400, tol=1e-13)
if RHO:                                                       # an unpriced weight solve would undo the price
    Wx, fx = W, (e_method / 1e3) ** 2
e_final = min(1e3 * float(np.sqrt(fx)), e_method)
Wf = Wx if 1e3 * np.sqrt(fx) <= e_method else W
stats["neg_core_mass"] = float(sum(np.maximum(-(Wf[r] @ Wf[r].T), 0.0).sum() for r in range(md.R)))
rec = {"basin": basin, "arm": arm, "tree": tree_kind, "budget_cpu_s": budget, "cpu_used_s": cpu, "e_cont": e_cont,
       "e_before_polish": e_lock, "e_method": e_method, "e_final": e_final,
       "q_final": float(np.sqrt(max(e_final ** 2 - e_cont ** 2, 0.0))), "stats": stats}
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
np.savez(T.CACHE / f"r2tab_{basin}_{arm.replace('+', '_')}_{tree_kind}.npz", q=q, W=Wx if 1e3 * np.sqrt(fx) <= e_method else W, edges=edges)
T.dump(f"r2_showdown_{basin}_{arm.replace('+', '_')}_{tree_kind}_{int(budget)}" + (f"_rho{RHO:g}" if RHO else "") + ".json", rec)
