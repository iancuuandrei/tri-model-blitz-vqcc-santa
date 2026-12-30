# SPDX-License-Identifier: Apache-2.0
"""Chemistry Council 1 / Pista D (fable_chem): physics & representation degrees of freedom.

Run ONLY as:  python -I -B ..\\guard.py check.py [smoke] [stage ...]

Stages (default: all, in this order)
  probe      environment, input shapes, BLAS timing
  costs      exact SpinFreeData_V1 audit of every cost knob (brot, J, B, R*C) + score budgets
  tables     decode the #78 base and #83 tables, word / sparsity statistics, fast e2 cross-check
  locality   exchange locality of the FCIDUMP basis, pair-truncation floors, spectrum, DF locality
  dense      relax the #78 (11,127,37) 7-bit rows to a continuous dense control (equal-effort baseline)
  p1         per-vector top-k sparse rows (upper envelope of every sparse-support design)
  p2         region-dictionary sparse rows (loader-friendly: region-pure banks)
  p3         hybrid: g dense groups + block-localized groups
  blockfloor rigorous floors of pure block-localized groups (structural zeros, convex PSD, dual bound)
  shared     shared-dictionary experiments (alias clique vs more copies at fixed rows, cross-group twin tying)
  official   unmodified dfthc_math.py helpers on #86 (CERTIFIED), #83, #78 and on the constructed tables,
             compared with the archived outputs of the official verifier
  smallb     the B <= 16 corner of the cost model and a rigorous rank-B floor
  smallb2    constructive small-B test: trained groups split into sub-groups at equal R*C
  conv       longer re-optimization of the sparse tables and of the dense control
  receipt    assemble receipt.json

The numbers in REPORT.md come from two guard runs:  `check.py`  (all stages)  and
`check.py smallb2 conv receipt`  (added afterwards; they only read work/*.npz of the first run).

Everything is CPU only, one thread, read-only on all inputs, writes only next to this file.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
VERIFIERS = ROOT / "data" / "official" / "verifiers"
OFFICIAL = VERIFIERS / "dfthcsos"
CACHE = HERE.parent / "chair" / "femoco_ref_cache.npz"
SOTA = ROOT / "sota_strike"
# Byte-identical snapshots (taken 2026-12-27 21:36) of read-only council archives; the #83 file is rewritten
# by a live run, so the snapshot pins what was analysed.  Sources:
#   78_*  chem_astra_v6apex_rtx5050_allgreen/submission_base_11_127_37.{npz,official.json}
#   83_*  chem_astra_v7apex_rtx5050_allgreen/{submission_best_v7.npz,independent_recheck.json}
#   86_*  chem_astra86_certify_f10_274m_allgreen/release/submission.npz (CERTIFIED 3/3) and
#         chem_astra_v6apex_rtx5050_allgreen/submission_11_127_37_f10_sweep10.official.json
INPUTS = HERE / "inputs"
IN_BASE37 = INPUTS / "78_submission_base_11_127_37.npz"
IN_BEST83 = INPUTS / "83_submission_best_v7.npz"
IN_CERT86 = INPUTS / "86_release_submission.npz"
IN_78_OFFICIAL = INPUTS / "78_official.json"
IN_83_OFFICIAL = INPUTS / "83_independent_recheck.json"
IN_86_OFFICIAL = INPUTS / "86_official.json"
RESULTS = HERE / "results"
WORK = HERE / "work"
sys.path.insert(0, str(VERIFIERS))

SMOKE = "smoke" in sys.argv[1:]
N = 76
NP_ = N * (N + 1) // 2
TI, TJ = np.tril_indices(N)
WP = np.where(TI == TJ, 1.0, np.sqrt(2.0))
DIAGP = np.flatnonzero(TI == TJ)
PIDX = np.empty((N, N), dtype=np.int64)
PIDX[TI, TJ] = np.arange(NP_)
PIDX[TJ, TI] = np.arange(NP_)
LAMBDA_REF = 46.93  # lambda_eff used for PROJECTED budgets (#83/#86 class tables)
LAMBDA_FLOOR_THEOREM = math.sqrt(3.914898 * 559.1324731485038)


# --------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def peak_rss():
    import psutil

    return int(psutil.Process().memory_info().peak_wset)


def save(stage, payload):
    RESULTS.mkdir(exist_ok=True)
    payload = dict(payload)
    payload["stage"] = stage
    payload["smoke"] = SMOKE
    payload["peak_rss_bytes"] = peak_rss()
    name = f"{stage}{'_smoke' if SMOKE else ''}.json"
    (RESULTS / name).write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    print(f"[{stage}] saved {name} peak_rss={payload['peak_rss_bytes']}", flush=True)


def wpath(name):
    WORK.mkdir(exist_ok=True)
    return WORK / (name + ("_smoke" if SMOKE else "") + ".npz")


def load_Ms():
    with np.load(CACHE, allow_pickle=False) as z:
        Ms = np.ascontiguousarray(z["M_shifted"], dtype=np.float64)
    return Ms, float(np.vdot(Ms, Ms))


def load_table(path):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

    with np.load(path, allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in z.files}
    words = d["angle_words"].astype(np.int64)
    edges = d["tree_edges"].astype(np.int64)
    brot = int(d["brot"]) if "brot" in d else 7
    assert words.min() >= 0 and words.max() < (1 << brot)
    vec = reconstruct_u_vectors(words / float(1 << (brot - 1)), edges)
    W = d["W"].astype(np.float64)
    R, B, C = W.shape
    assert vec.shape == (N + R * B, N)
    Unpz = d["U"].astype(np.float64)
    Unpz = Unpz / np.linalg.norm(Unpz, axis=2, keepdims=True)
    return {
        "words": words, "edges": edges, "brot": brot, "vec": vec,
        "U": np.ascontiguousarray(vec[N:].reshape(R, B, N)), "W": W,
        "H2_I": d["H2_I"].astype(np.float64), "Unpz": Unpz,
    }


def pack3(U):
    """(..., 76) unit rows -> isometric packed projectors (..., 2926)."""
    return (U[..., TI] * U[..., TJ]) * WP


def unpack_sym(v):
    L = np.zeros((N, N))
    L[TI, TJ] = v / WP
    L[TJ, TI] = v / WP
    return L


def model_Y(U, W):
    """U (R,B,76), W (R,B,C) -> Y (R*C, 2926) with Mhat = Y^T Y."""
    R, B, C = W.shape
    return np.matmul(W.transpose(0, 2, 1), pack3(U)).reshape(R * C, NP_)


def loss_from_Y(Y, Ms, nM2):
    MY = Y @ Ms
    YY = Y @ Y.T
    return float(nM2 - 2.0 * np.vdot(Y, MY) + np.vdot(YY, YY))


def e2_mHa(U, W, Ms, nM2):
    return 1e3 * math.sqrt(max(loss_from_Y(model_Y(U, W), Ms, nM2), 0.0))


def loss_grad(V, W, idx, mask, Ms, nM2):
    """Exact ||sum_rc X(x)X - M_shifted||_F^2 and gradients.

    V (D,76) dictionary rows (any norm), idx (R,B) -> dictionary row, mask (D,76) bool or None.
    """
    if mask is not None:
        V = V * mask
    nrm = np.linalg.norm(V, axis=1)
    Un = V / nrm[:, None]
    U = Un[idx]
    R, B, C = W.shape
    P = pack3(U)
    Y3 = np.matmul(W.transpose(0, 2, 1), P)
    Y = Y3.reshape(R * C, NP_)
    MY = Y @ Ms
    YY = Y @ Y.T
    L = float(nM2 - 2.0 * np.vdot(Y, MY) + np.vdot(YY, YY))
    E3 = (YY @ Y - MY).reshape(R, C, NP_)
    gW = 4.0 * np.matmul(P, E3.transpose(0, 2, 1))
    Q = 4.0 * np.matmul(W, E3)
    Q *= WP
    S = np.zeros((R, B, N, N))
    S[:, :, TI, TJ] = Q
    S = S + S.transpose(0, 1, 3, 2)
    gU = np.matmul(S, U[..., None])[..., 0]
    gUn = np.zeros_like(Un)
    np.add.at(gUn, idx.ravel(), gU.reshape(-1, N))
    gV = (gUn - (gUn * Un).sum(1)[:, None] * Un) / nrm[:, None]
    if mask is not None:
        gV = gV * mask
    return L, gV, gW


class _Stop(Exception):
    pass


def _lbfgs(fun, x0, maxfun, tmax):
    from scipy.optimize import minimize

    best = {"f": np.inf, "x": x0.copy(), "n": 0}
    t0 = time.time()

    def f(x):
        if best["n"] >= maxfun or time.time() - t0 > tmax:
            raise _Stop
        L, g = fun(x)
        best["n"] += 1
        if L < best["f"]:
            best["f"] = L
            best["x"] = x.copy()
        return L, g

    try:
        minimize(f, x0, jac=True, method="L-BFGS-B",
                 options={"maxiter": maxfun, "maxfun": 10 * maxfun, "maxcor": 20,
                          "ftol": 1e-15, "gtol": 1e-12, "maxls": 30})
    except _Stop:
        pass
    return best["x"], best["f"], best["n"]


def fit(V, W, idx, mask, Ms, nM2, nfev, tmax, refresh=60):
    """Block-preconditioned L-BFGS on (rows, weights); budgets in function evaluations / seconds."""
    from numpy.linalg import eigh

    D = V.shape[0]
    R, B, C = W.shape
    t0 = time.time()
    done = 0
    hist = []
    W = W.copy()
    while done < nfev and time.time() - t0 < tmax:
        Vm = V * mask if mask is not None else V
        Vm = Vm / np.linalg.norm(Vm, axis=1, keepdims=True)
        U = Vm[idx]
        Y3 = np.matmul(W.transpose(0, 2, 1), pack3(U))
        sV2 = np.zeros(D)
        AW, AWi, BW, BWi = [], [], [], []
        for r in range(R):
            YY = Y3[r] @ Y3[r].T
            a2 = np.einsum("bc,cd,bd->b", W[r], YY, W[r])
            np.add.at(sV2, idx[r], 8.0 * a2)
            lg, Qg = eigh((U[r] @ U[r].T) ** 2)
            lg = np.maximum(lg, 0.0) + 1e-3 * lg.max()
            AW.append((Qg / (2.0 * np.sqrt(lg))) @ Qg.T)
            AWi.append((Qg * (2.0 * np.sqrt(lg))) @ Qg.T)
            ly, Qy = eigh(YY)
            ly = np.maximum(ly, 0.0) + 1e-4 * max(ly.max(), 1e-30)
            BW.append((Qy / np.sqrt(ly)) @ Qy.T)
            BWi.append((Qy * np.sqrt(ly)) @ Qy.T)
        pos = sV2[sV2 > 0]
        med = float(np.median(pos)) if pos.size else 1.0
        sV = 1.0 / np.sqrt(np.maximum(sV2, 1e-3 * med))
        x0 = np.concatenate([(Vm / sV[:, None]).ravel()] + [(AWi[r] @ W[r] @ BWi[r]).ravel() for r in range(R)])

        def decode(x):
            V_ = x[: D * N].reshape(D, N) * sV[:, None]
            Wt = x[D * N:].reshape(R, B, C)
            W_ = np.stack([AW[r] @ Wt[r] @ BW[r] for r in range(R)])
            return V_, W_

        def fun(x):
            V_, W_ = decode(x)
            L, gV, gW = loss_grad(V_, W_, idx, mask, Ms, nM2)
            g = np.concatenate([(gV * sV[:, None]).ravel()] + [(AW[r] @ gW[r] @ BW[r]).ravel() for r in range(R)])
            return 1e6 * L, 1e6 * g

        x, f, n = _lbfgs(fun, x0, min(refresh, nfev - done), tmax - (time.time() - t0))
        V, W = decode(x)
        done += max(n, 1)
        hist.append(math.sqrt(max(f, 0.0)))
    Vm = V * mask if mask is not None else V
    Vm = Vm / np.linalg.norm(Vm, axis=1, keepdims=True)
    return Vm, W, hist


def bcd(U, W, Ms, nM2, sweeps, C=None):
    """Exact block coordinate descent on the weights: per group the optimal PSD rank-C core."""
    from numpy.linalg import eigh

    R, B, _ = U.shape
    C = C or W.shape[2]
    P = pack3(U)
    K = [(P[r] @ Ms) @ P[r].T for r in range(R)]
    Uf = U.reshape(R * B, N)
    Gall = (Uf @ Uf.T) ** 2
    Wn = []
    for r in range(R):
        w = np.zeros((B, C))
        c0 = min(C, W.shape[2])
        w[:, :c0] = W[r][:, :c0]
        Wn.append(w)
    Li = []
    for r in range(R):
        lg, Qg = eigh(Gall[r * B:(r + 1) * B, r * B:(r + 1) * B])
        keep = lg > 1e-9 * lg.max()
        Li.append(Qg[:, keep] / np.sqrt(lg[keep]))
    for _ in range(sweeps):
        for r in range(R):
            Kt = K[r].copy()
            for s in range(R):
                if s != r:
                    T = Gall[r * B:(r + 1) * B, s * B:(s + 1) * B] @ Wn[s]
                    Kt -= T @ T.T
            A = Li[r].T @ Kt @ Li[r]
            la, Qa = eigh(0.5 * (A + A.T))
            sel = np.argsort(-la)[:C]
            sel = sel[la[sel] > 0]
            w = np.zeros((B, C))
            w[:, : sel.size] = Li[r] @ (Qa[:, sel] * np.sqrt(la[sel]))
            Wn[r] = w
    Wn = np.stack(Wn)
    return Wn, e2_mHa(U, Wn, Ms, nM2)


def row_floor(Uf, Ms, nM2):
    """THC row floor: best approximation with ANY core on the given distinct rows (free / PSD core)."""
    P = pack3(Uf)
    Kf = (P @ Ms) @ P.T
    G = (Uf @ Uf.T) ** 2
    lg, Qg = np.linalg.eigh(G)
    keep = lg > 1e-10 * lg.max()
    Li = Qg[:, keep] / np.sqrt(lg[keep])
    A = Li.T @ Kf @ Li
    ev = np.linalg.eigvalsh(0.5 * (A + A.T))
    free = 1e3 * math.sqrt(max(nM2 - float(np.sum(ev ** 2)), 0.0))
    psd = 1e3 * math.sqrt(max(nM2 - float(np.sum(ev[ev > 0] ** 2)), 0.0))
    return {"rows": int(Uf.shape[0]), "gram_rank": int(keep.sum()), "free_core_mHa": free, "psd_core_mHa": psd}


def topk_mask(U, k):
    part = np.argpartition(-np.abs(U), k - 1, axis=1)[:, :k]
    m = np.zeros(U.shape, dtype=bool)
    np.put_along_axis(m, part, True, axis=1)
    return m


def exchange_matrix():
    with np.load(CACHE, allow_pickle=False) as z:
        d = np.diag(z["M_packed"]).copy()
    Kx = np.zeros((N, N))
    Kx[TI, TJ] = d / WP ** 2
    Kx[TJ, TI] = Kx[TI, TJ]
    return Kx


def balanced_clusters(aff, levels):
    """Recursive spectral bisection of the exchange affinity graph into 2**levels balanced clusters."""
    groups = [np.arange(N)]
    for _ in range(levels):
        new = []
        for g in groups:
            A = aff[np.ix_(g, g)].copy()
            np.fill_diagonal(A, 0.0)
            Lap = np.diag(A.sum(1)) - A
            _, vec = np.linalg.eigh(Lap)
            order = np.argsort(vec[:, 1])
            h = len(g) // 2
            new += [g[order[:h]], g[order[h:]]]
        groups = new
    return groups


def cluster_tree(order):
    """Balanced binary Givens tree whose subtrees are contiguous chunks of `order` (order[0] must be 0)."""
    edges = []

    def build(lst):
        root = lst[0]
        rest = lst[1:]
        if len(rest) == 0:
            return root
        h = (len(rest) + 1) // 2
        for part in (rest[:h], rest[h:]):
            if len(part):
                edges.append([root, part[0]])
                build(part)
        return root

    build(list(order))
    return np.array(edges, dtype=np.int64)


def live_word_stats(support, edges):
    """Fraction of Givens words that are forced non-trivial for rows with the given boolean supports."""
    children = {}
    for p, c in edges:
        children.setdefault(int(p), []).append(int(c))
    sub = np.zeros((len(edges), N), dtype=bool)
    memo = {}

    def subtree(v):
        if v not in memo:
            s = np.zeros(N, dtype=bool)
            s[v] = True
            for c in children.get(v, []):
                s |= subtree(c)
            memo[v] = s
        return memo[v]

    for e, (p, c) in enumerate(edges):
        sub[e] = subtree(int(c))
    live = (support.astype(np.int32) @ sub.T.astype(np.int32)) > 0  # rows x 75
    nb = (len(edges) + 4) // 5
    lb = np.zeros((support.shape[0], nb), dtype=bool)
    for b in range(nb):
        lb[:, b] = live[:, 5 * b:5 * b + 5].any(1)
    prev = np.concatenate([np.zeros((support.shape[0], 1), dtype=bool), lb[:, :-1]], axis=1)
    live_rows = (lb | prev).sum(0)  # two-body rows that the XOR loader k must really address
    return {
        "zero_word_fraction": float(1.0 - live.mean()),
        "dead_row_batch_fraction": float(1.0 - lb.mean()),
        "dead_row_xor_loader_fraction": float(1.0 - (lb | prev).mean()),
        "live_rows_per_xor_loader": [int(v) for v in live_rows],
        "projected_ccx_pass": projected_loader_ccx([int(v) + N for v in live_rows]),
    }


def projected_loader_ccx(live_addresses):
    """PROJECTED bank-loader model, calibrated on #83: cost_k = min_M ceil(A_k/M) + 0.45 (M-1) m_k.

    Reproduces #83 (7 loaders 3+8 at m=30, 8 followers 4+7 at m=22): 7*(184+94) + 8*(92+148.5) = 3,870
    against the measured 3,892 CCX/pass.  Used only to translate dead (row, batch) cells into a score.
    """
    def cost(A, m):
        return min(math.ceil(A / M) + 0.45 * (M - 1) * m for M in (4, 8, 16, 32))

    ks = len(live_addresses)
    ms = [30.0 if k < ks - 8 else 22.0 for k in range(ks)]
    total = sum(cost(A, m) for A, m in zip(live_addresses, ms))
    base = heur(11, 127, 37)
    return {"ccx_pass": total, "score": LAMBDA_REF * base["Q"] * (base["T_nl"] + 2.0 * total),
            "dense_model_ccx_pass": sum(cost(1473, m) for m in ms)}


def hier_tree(clusters, per_super=2):
    """Givens tree whose edge order keeps every super-cluster (per_super sibling clusters) contiguous.

    Root orbital 0; the other super-clusters hang off the root, each one a balanced subtree.
    """
    supers = [np.concatenate(clusters[i:i + per_super]) for i in range(0, len(clusters), per_super)]
    s0 = next(i for i, s in enumerate(supers) if 0 in s)
    edges = []
    for i, s in enumerate(supers):
        if i != s0:
            lst = [int(p) for p in s]
            edges.append([0, lst[0]])
            edges += [list(e) for e in cluster_tree(lst)]
    lst0 = [0] + [int(p) for p in supers[s0] if p != 0]
    edges += [list(e) for e in cluster_tree(lst0)]
    return np.array(edges, dtype=np.int64), supers


# --------------------------------------------------------------------------------------
# stage: probe
# --------------------------------------------------------------------------------------
def stage_probe():
    t0 = time.time()
    import scipy

    out = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__}
    with np.load(CACHE, allow_pickle=False) as z:
        out["cache_keys"] = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
    for name, path in (("base37", IN_BASE37), ("best83", IN_BEST83)):
        with np.load(path, allow_pickle=False) as z:
            out[name] = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
    a = np.random.default_rng(0).standard_normal((2926, 2926))
    b = np.random.default_rng(1).standard_normal((407, 2926))
    t1 = time.time()
    b @ a
    out["matmul_407x2926x2926_s"] = time.time() - t1
    t1 = time.time()
    np.linalg.eigvalsh(a[:465, :465] + a[:465, :465].T)
    out["eigvalsh_465_s"] = time.time() - t1
    out["time_s"] = time.time() - t0
    print(json.dumps(out, indent=1))
    save("probe", out)


# --------------------------------------------------------------------------------------
# stage: costs  (exact official SpinFreeData_V1; mirrors verify.heuristic_costs / resource_costs)
# --------------------------------------------------------------------------------------
def heur(R, B, C, brot=7, J=5):
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

    m = SpinFreeData_V1(R=int(R), B=int(B), C=int(C), N=N, chi=10, beta=int(brot))
    try:
        oq = m.outer_state_prep_qubit_cost()
        iq = m.inner_state_prep_qubit_cost()
        outer, inner, giv = int(m.outer_state_prep()), int(m.inner_state_prep()), int(m.givens_rotations())
    except ValueError as exc:
        return {"error": str(exc)}
    A = N + R * B
    sel = (A - 1).bit_length()
    persist = int(oq["persistent"]) + int(iq["persistent"]) + J * brot
    htemp = max(int(oq["temporary"]), int(iq["temporary"]))
    return {
        "R": R, "B": B, "C": C, "brot": brot, "J": J, "A": A, "sel": sel, "K": -(-(N - 1) // J),
        "outer": outer, "inner": inner, "givens": giv, "T_nl": outer + inner + giv,
        "persistent": persist, "heur_temp": htemp, "loader_temp_cap": 128 - sel - J * brot,
        "Q": persist + htemp, "inner_temp": int(iq["temporary"]), "outer_temp": int(oq["temporary"]),
    }


def budget(h, target, lam=LAMBDA_REF):
    """Largest integer loader CCX/pass with score strictly below target."""
    return math.floor((target / (lam * h["Q"]) - h["T_nl"]) / 2.0)


def stage_costs():
    out = {"lambda_ref": LAMBDA_REF, "lambda_floor_theorem": LAMBDA_FLOOR_THEOREM}
    base = heur(11, 127, 37)
    out["base_11_127_37"] = base
    cur = {"ccx_pass_83": 3892, "ccx_pass_86": 3996}
    out["score_83_at_lambda_ref"] = LAMBDA_REF * base["Q"] * (base["T_nl"] + 2 * 3892)
    out["zero_loader_score"] = LAMBDA_REF * base["Q"] * base["T_nl"]
    out["zero_loader_score_at_floor"] = LAMBDA_FLOOR_THEOREM * base["Q"] * base["T_nl"]
    out["budgets_ccx_pass"] = {str(t): budget(base, t * 1e6) for t in (270.33, 243.73, 243, 220, 200, 190, 175)}
    out["sensitivity"] = {
        "per_ccx_pass": 2 * LAMBDA_REF * base["Q"], "per_T_nl": LAMBDA_REF * base["Q"],
        "per_qubit": LAMBDA_REF * (base["T_nl"] + 2 * 3892),
        "per_0p001_lambda": 1e-3 * base["Q"] * (base["T_nl"] + 2 * 3892),
    }
    out["current"] = cur
    # brot scan
    out["brot_scan"] = []
    for brot in range(3, 11):
        h = heur(11, 127, 37, brot=brot)
        if "error" not in h:
            h["budget_243p73"] = budget(h, 243.73e6)
            h["budget_200"] = budget(h, 200e6)
            h["zero_loader_score"] = LAMBDA_REF * h["Q"] * h["T_nl"]
        out["brot_scan"].append(h)
    out["brot8_other"] = [heur(8, 143, 44, brot=8), heur(9, 127, 45, brot=8), heur(11, 129, 37, brot=8),
                          heur(11, 127, 37, brot=6), heur(11, 31, 37, brot=6), heur(28, 63, 24, brot=6)]
    # J scan
    out["J_scan"] = []
    for J in range(1, 17):
        h = heur(11, 127, 37, J=J)
        h["budget_243p73_total"] = budget(h, 243.73e6)
        h["budget_243p73_per_loader"] = h["budget_243p73_total"] / h["K"]
        h["budget_200_per_loader"] = budget(h, 200e6) / h["K"]
        out["J_scan"].append(h)
    # B scan at fixed R*C = 407 (C = 37, R = 11)
    out["B_scan"] = []
    for B in (15, 16, 23, 31, 32, 33, 47, 48, 63, 64, 65, 79, 80, 95, 96, 111, 112, 127, 128, 143, 159, 191, 255):
        h = heur(11, B, 37)
        if "error" not in h:
            h["budget_243p73"] = budget(h, 243.73e6)
            h["budget_200"] = budget(h, 200e6)
        out["B_scan"].append(h)
    # identity: T_nl depends on (R*C, B) only; Q on (R*C, B, ceil(log2 R))
    ident = []
    for RC, B in ((400, 127), (406, 127), (407, 127), (420, 127), (432, 127), (462, 127), (672, 63), (432, 63), (420, 95)):
        Ts, Qs = set(), set()
        n = 0
        for R in range(1, RC + 1):
            if RC % R == 0:
                h = heur(R, B, RC // R)
                if "error" in h:
                    continue
                n += 1
                Ts.add(h["T_nl"])
                Qs.add(h["Q"] - math.ceil(math.log2(R)) if R > 1 else h["Q"])
        ident.append({"RC": RC, "B": B, "factorizations": n, "distinct_T_nl": sorted(Ts), "distinct_Q_minus_ceil_log2R": sorted(Qs)})
        assert len(Ts) == 1 and len(Qs) == 1, (RC, B, Ts, Qs)
    out["rc_identity"] = ident
    # notable shapes
    shapes = [(11, 127, 37), (11, 127, 42), (11, 127, 35), (10, 127, 43), (10, 127, 41), (9, 127, 45), (9, 127, 48),
              (8, 127, 51), (7, 127, 58), (6, 127, 68), (5, 127, 81), (4, 127, 101), (1, 127, 407),
              (28, 63, 24), (24, 63, 18), (22, 63, 19), (1, 945, 407), (1, 1397, 407), (12, 127, 37), (11, 127, 41)]
    out["shapes"] = []
    for s in shapes:
        h = heur(*s)
        if "error" not in h:
            for t in (243.73, 220, 200, 190, 175):
                h[f"budget_{t}"] = budget(h, t * 1e6)
            h["zero_loader_score"] = LAMBDA_REF * h["Q"] * h["T_nl"]
        out["shapes"].append(h)
    # sparse-support projection: loader CCX scales with live fraction mu (PROJECTED, model only)
    out["projection_loader_scale"] = [
        {"mu": mu, "ccx_pass": 3892 * mu, "score": LAMBDA_REF * base["Q"] * (base["T_nl"] + 2 * 3892 * mu)}
        for mu in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    ]
    for key in ("base_11_127_37", "budgets_ccx_pass", "score_83_at_lambda_ref", "zero_loader_score"):
        print(key, out[key])
    for h in out["brot_scan"]:
        print("brot", h.get("brot"), h.get("T_nl"), h.get("Q"), h.get("inner"), h.get("inner_temp"), h.get("budget_243p73"), h.get("budget_200"))
    for h in out["J_scan"]:
        print("J", h["J"], "K", h["K"], "Q", h["Q"], "cap", h["loader_temp_cap"], "per-loader 243.73/200:", round(h["budget_243p73_per_loader"], 1), round(h["budget_200_per_loader"], 1))
    for h in out["B_scan"]:
        print("B", h.get("B"), h.get("T_nl"), h.get("Q"), h.get("inner"), h.get("budget_243p73"), h.get("budget_200"), h.get("error", ""))
    for h in out["shapes"]:
        print("shape", (h.get("R"), h.get("B"), h.get("C")), "A", h.get("A"), "T_nl", h.get("T_nl"), "Q", h.get("Q"), "b243.73", h.get("budget_243.73"), "b200", h.get("budget_200"), h.get("error", ""))
    for h in out["brot8_other"]:
        print("other", (h.get("R"), h.get("B"), h.get("C"), h.get("brot")), "T_nl", h.get("T_nl"), "Q", h.get("Q"), "inner_temp", h.get("inner_temp"), h.get("error", ""))
    save("costs", out)


# --------------------------------------------------------------------------------------
# stage: tables
# --------------------------------------------------------------------------------------
def stage_tables():
    Ms, nM2 = load_Ms()
    out = {"norm_M_shifted_Ha": math.sqrt(nM2)}
    for name, path in (("base37_78", IN_BASE37), ("best83", IN_BEST83)):
        t = load_table(path)
        U, W, words, edges = t["U"], t["W"], t["words"], t["edges"]
        R, B, C = W.shape
        o = {"shape": [R, B, C], "brot": t["brot"]}
        o["e2_fast_decoded_mHa"] = e2_mHa(U, W, Ms, nM2)
        o["e2_fast_npzU_mHa"] = e2_mHa(t["Unpz"], W, Ms, nM2)
        o["max_abs_|U_npz|-|U_decoded|"] = float(np.max(np.abs(np.abs(t["Unpz"]) - np.abs(U))))
        w2 = words[N:]
        half = 1 << (t["brot"] - 1)
        o["two_body_word_fraction"] = {
            "eq_0": float(np.mean(w2 == 0)), "eq_0_or_pi": float(np.mean((w2 % half) == 0)),
            "multiple_of_pi_over_2": float(np.mean((w2 % (half // 2)) == 0)),
            "abs_le_1_mod_pi": float(np.mean(np.minimum(w2 % half, half - (w2 % half)) <= 1)),
            "abs_le_3_mod_pi": float(np.mean(np.minimum(w2 % half, half - (w2 % half)) <= 3)),
        }
        o["one_body_word_fraction_eq_0_or_pi"] = float(np.mean((words[:N] % half) == 0))
        Uf = U.reshape(R * B, N)
        u2 = Uf ** 2
        pr = 1.0 / np.sum(u2 ** 2, axis=1)
        srt = -np.sort(-u2, axis=1)
        cum = np.cumsum(srt, axis=1)
        o["participation_ratio"] = {q: float(np.quantile(pr, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
        o["participation_ratio_mean"] = float(pr.mean())
        o["topk_mass_mean"] = {str(k): float(cum[:, k - 1].mean()) for k in (1, 2, 4, 8, 16, 24, 32, 48, 64)}
        o["topk_mass_min"] = {str(k): float(cum[:, k - 1].min()) for k in (8, 16, 24, 32, 48, 64)}
        o["rows_with_top16_mass_ge_0p99"] = float(np.mean(cum[:, 15] >= 0.99))
        o["rows_with_top32_mass_ge_0p99"] = float(np.mean(cum[:, 31] >= 0.99))
        o["rows_with_top1_mass_ge_0p5"] = float(np.mean(cum[:, 0] >= 0.5))
        o["entries_abs_lt_1e-2"] = float(np.mean(np.abs(Uf) < 1e-2))
        o["entries_abs_lt_3e-2"] = float(np.mean(np.abs(Uf) < 3e-2))
        rw = np.sum(W ** 2, axis=2).reshape(R * B)
        gm = (u2 * rw[:, None]).reshape(R, B, N).sum(1)
        gm = gm / gm.sum(1, keepdims=True)
        o["group_orbital_participation"] = [float(1.0 / np.sum(g ** 2)) for g in gm]
        dom = np.argmax(u2, axis=1)
        o["rows_per_dominant_orbital_min_median_max"] = [int(v) for v in np.quantile(np.bincount(dom, minlength=N), (0.0, 0.5, 1.0))]
        ov = np.abs(Uf @ Uf.T)
        grp = np.repeat(np.arange(R), B)
        same = grp[:, None] == grp[None, :]
        nn_cross = np.where(same, 0.0, ov).max(1)
        np.fill_diagonal(ov, 0.0)
        nn_same = np.where(same, ov, 0.0).max(1)
        o["cross_group_nearest_overlap"] = {str(q): float(np.quantile(nn_cross, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
        o["same_group_nearest_overlap"] = {str(q): float(np.quantile(nn_same, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
        o["rows_with_cross_group_twin"] = {str(t): float(np.mean(nn_cross > t)) for t in (0.9, 0.95, 0.99, 0.999)}
        del ov, same
        # tail sensitivity: zero every entry below a global threshold, exact weight refit, no row re-optimization
        tails = []
        for thr in (1e-3, 1e-2, 3e-2):
            mk = np.abs(Uf) >= thr
            mk[np.arange(R * B), dom] = True
            Ut = Uf * mk
            Ut /= np.linalg.norm(Ut, axis=1, keepdims=True)
            Ut = Ut.reshape(R, B, N)
            tails.append({"threshold": thr, "zero_entry_fraction": float(1.0 - mk.mean()),
                          "mass_removed_mean": float(1.0 - (u2 * mk).sum(1).mean()),
                          "e2_no_refit_mHa": e2_mHa(Ut, W, Ms, nM2),
                          "e2_weight_refit_mHa": bcd(Ut, W, Ms, nM2, 1 if SMOKE else 2)[1],
                          "stored_tree": {k_: v_ for k_, v_ in live_word_stats(mk, edges).items() if k_.endswith("fraction")}})
        o["tail_sensitivity"] = tails
        o["row_floor"] = row_floor(Uf, Ms, nM2)
        _, o["block_free_rank_mHa"] = bcd(U, W, Ms, nM2, 1 if SMOKE else 4, C=B)
        _, o["block_rankC_refit_mHa"] = bcd(U, W, Ms, nM2, 1 if SMOKE else 4)
        o["live_word_stats_exact_zero_entries"] = live_word_stats(np.abs(Uf) > 1e-12, edges)
        out[name] = o
        print(name, json.dumps(o, indent=1, default=float), flush=True)
    save("tables", out)


# --------------------------------------------------------------------------------------
# stage: locality
# --------------------------------------------------------------------------------------
def stage_locality():
    with np.load(CACHE, allow_pickle=False) as z:
        Mp = np.array(z["M_packed"])
        S = np.array(z["S"])
    out = {}
    Kx = np.zeros((N, N))
    Kx[TI, TJ] = np.diag(Mp) / WP ** 2
    Kx[TJ, TI] = Kx[TI, TJ]
    Jc = Mp[np.ix_(DIAGP, DIAGP)].copy()
    del Mp
    iu = np.triu_indices(N, 1)
    off = Kx[iu]
    out["exchange_K_offdiag_Ha"] = {
        "quantiles": {str(q): float(np.quantile(off, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)},
        "fraction_gt": {str(t): float(np.mean(off > t)) for t in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5)},
        "self_repulsion_min_mean_max": [float(np.diag(Kx).min()), float(np.diag(Kx).mean()), float(np.diag(Kx).max())],
    }
    out["exchange_neighbours_per_orbital"] = {
        str(t): [int(v) for v in np.quantile(((Kx > t).sum(1) - 1), (0.0, 0.5, 1.0))] for t in (1e-2, 1e-3, 1e-4)
    }
    out["coulomb_J_offdiag_Ha_min_mean_max"] = [float(Jc[iu].min()), float(Jc[iu].mean()), float(Jc[iu].max())]
    out["S_diag_mean"] = float(np.mean(np.diag(S)))
    out["S_offdiag_fro"] = float(np.linalg.norm(S - np.diag(np.diag(S))))
    Ms, nM2 = load_Ms()
    out["norm_M_shifted_Ha"] = math.sqrt(nM2)
    # pair-truncation floors
    rn2 = np.sum(Ms ** 2, axis=1)
    order = np.argsort(-rn2)
    is_diag = np.zeros(NP_, dtype=bool)
    is_diag[DIAGP] = True
    out["diag_pair_rank_in_rownorm_order_max"] = int(np.max(np.flatnonzero(is_diag[order])))
    tail_univ = np.sqrt(np.concatenate([np.cumsum(rn2[order][::-1])[::-1], [0.0]]))  # index n -> sqrt(sum of the NP-n smallest)
    floors = []
    for n in (76, 150, 300, 500, 800, 1000, 1200, 1500, 1800, 2100, 2400, 2700, 2926):
        Pset = order[:n]
        kept = float(np.sum(Ms[np.ix_(Pset, Pset)] ** 2))
        floors.append({"pairs_kept": n, "greedy_floor_mHa": 1e3 * math.sqrt(max(nM2 - kept, 0.0)),
                       "universal_lower_bound_mHa": 1e3 * float(tail_univ[n])})
    out["pair_truncation_floors"] = floors
    out["min_pairs_universal"] = {str(t): int(np.argmax(1e3 * tail_univ <= t)) for t in (20.0, 15.0, 13.3, 10.0, 5.0)}
    # spectrum
    lam, Vec = np.linalg.eigh(Ms)
    desc = np.argsort(-lam)
    pos = lam[desc][lam[desc] > 0]
    neg2 = float(np.sum(lam[lam < 0] ** 2))
    out["eig_top10"] = [float(v) for v in lam[desc[:10]]]
    out["eig_bottom5"] = [float(v) for v in lam[:5]]
    out["negative_tail_mHa"] = 1e3 * math.sqrt(neg2)
    out["trace_M_shifted"] = float(lam.sum())
    tail2 = np.concatenate([np.cumsum((pos ** 2)[::-1])[::-1], [0.0]])
    rank_floor = lambda r: 1e3 * math.sqrt(neg2 + float(tail2[min(r, pos.size)]))  # noqa: E731
    out["psd_rank_floor_mHa"] = {str(r): rank_floor(r) for r in (100, 127, 150, 200, 222, 250, 256, 289, 290, 300, 350, 400, 407, 450, 500, 600, 800, 945, 1016, 1024, 1143, 1270, 1397)}
    out["min_rank_for"] = {str(t): int(next(r for r in range(pos.size + 1) if rank_floor(r) <= t)) for t in (20.0, 15.0, 13.3, 10.0, 5.0, 2.0)}
    RESULTS.mkdir(exist_ok=True)
    if not SMOKE:
        np.save(RESULTS / "eigenvalues_M_shifted.npy", lam)
    # locality of the DF factors (eigenvectors as 76x76 symmetric matrices)
    ks = (16, 24, 32, 48, 64)
    nfac = 290
    stats = []
    F = np.zeros((NP_, nfac))
    Fk = {k: np.zeros((NP_, nfac)) for k in ks}
    for i in range(nfac):
        v = Vec[:, desc[i]]
        Lm = unpack_sym(v)
        lev = np.sum(Lm ** 2, axis=1)
        ordp = np.argsort(-lev)
        row = {"i": i, "lambda": float(lam[desc[i]]), "diag_weight": float(np.sum(v[DIAGP] ** 2)),
               "orbital_participation": float(1.0 / np.sum(lev ** 2)),
               "pair_participation": float(1.0 / np.sum(v ** 4))}
        sq = math.sqrt(max(lam[desc[i]], 0.0))
        F[:, i] = sq * v
        for k in ks:
            Sset = np.zeros(N, dtype=bool)
            Sset[ordp[:k]] = True
            inside = Sset[TI] & Sset[TJ]
            row[f"capture_{k}"] = float(np.sum(v[inside] ** 2))
            Fk[k][:, i] = sq * v * inside
        stats.append(row)
    out["df_factor_locality_first12"] = stats[:12]
    bands = ((0, 1), (1, 10), (10, 50), (50, 150), (150, 290))
    out["df_factor_locality_bands"] = []
    for a, b in bands:
        sel = stats[a:b]
        out["df_factor_locality_bands"].append({
            "band": [a, b],
            "mean_diag_weight": float(np.mean([s["diag_weight"] for s in sel])),
            "mean_orbital_participation": float(np.mean([s["orbital_participation"] for s in sel])),
            **{f"mean_capture_{k}": float(np.mean([s[f"capture_{k}"] for s in sel])) for k in ks},
        })
    FF = F.T @ F
    base2 = float(np.sum(FF ** 2))
    out["df_block_truncation_no_refit"] = {"rank": nfac, "rank_floor_mHa": rank_floor(nfac)}
    for k in ks:
        cross = F.T @ Fk[k]
        kk = Fk[k].T @ Fk[k]
        err2 = base2 - 2.0 * float(np.sum(cross ** 2)) + float(np.sum(kk ** 2))
        out["df_block_truncation_no_refit"][f"k{k}_extra_mHa"] = 1e3 * math.sqrt(max(err2, 0.0))
    del F, Fk
    # support-independent dual certificate for PURE block-localized designs (any R, B, C, any supports of size <= k)
    Md = np.diag(Ms).copy()
    out["diag_M_shifted_min"] = float(Md.min())
    cert = []
    for i in range(6):
        v = Vec[:, desc[i]]
        li = float(lam[desc[i]])
        mfl = np.maximum(Md, 1e-8)
        c = np.abs(v) * np.sqrt(mfl)
        Cm = np.zeros((N, N))
        Cm[TI, TJ] = c
        Cm[TJ, TI] = c
        r = np.diag(Cm) + 0.5 * (Cm.sum(1) - np.diag(Cm))
        rs = -np.sort(-r)
        for k in (16, 24, 32, 40, 48, 56, 64, 76):
            s = float(rs[:k].sum())
            Dd = s * np.abs(v) / np.sqrt(mfl)
            inner = li - float(np.sum(Dd * Md))
            nrm = math.sqrt(max(1.0 - 2.0 * float(np.sum(v ** 2 * Dd)) + float(np.sum(Dd ** 2)), 1e-300))
            cert.append({"eigvec": i, "k": k, "lower_bound_mHa": 1e3 * inner / nrm})
    out["pure_block_local_dual_bound"] = {
        str(k): max(cc["lower_bound_mHa"] for cc in cert if cc["k"] == k) for k in (16, 24, 32, 40, 48, 56, 64, 76)
    }
    print(json.dumps(out, indent=1, default=float), flush=True)
    save("locality", out)


# --------------------------------------------------------------------------------------
# stage: dense  (equal-effort continuous dense control at (11,127,37))
# --------------------------------------------------------------------------------------
def stage_dense():
    Ms, nM2 = load_Ms()
    t = load_table(IN_BASE37)
    W = t["W"]
    R, B, C = W.shape
    out = {"shape": [R, B, C]}
    cands = {"decoded_7bit": t["U"], "npz_U": t["Unpz"]}
    es = {k: e2_mHa(v, W, Ms, nM2) for k, v in cands.items()}
    out["start_e2_mHa"] = es
    start = min(es, key=es.get)
    out["start_used"] = start
    U = cands[start]
    idx = np.arange(R * B).reshape(R, B)
    W, e = bcd(U, W, Ms, nM2, 1 if SMOKE else 6)
    out["after_bcd_mHa"] = e
    nfev, tmax = (4, 30) if SMOKE else (80, 90)
    # finite-difference check of the analytic gradient (one row coordinate, one weight)
    V0 = U.reshape(R * B, N).copy()
    L0, gV, gW = loss_grad(V0, W, idx, None, Ms, nM2)
    fd = []
    rng = np.random.default_rng(7)
    for _ in range(2):
        d, p = int(rng.integers(R * B)), int(rng.integers(N))
        h = 1e-5
        Vp, Vm_ = V0.copy(), V0.copy()
        Vp[d, p] += h
        Vm_[d, p] -= h
        num = (loss_grad(Vp, W, idx, None, Ms, nM2)[0] - loss_grad(Vm_, W, idx, None, Ms, nM2)[0]) / (2 * h)
        fd.append({"kind": "row", "analytic": float(gV[d, p]), "numeric": float(num)})
        r, b, c = int(rng.integers(R)), int(rng.integers(B)), int(rng.integers(C))
        Wp, Wm_ = W.copy(), W.copy()
        Wp[r, b, c] += h
        Wm_[r, b, c] -= h
        num = (loss_grad(V0, Wp, idx, None, Ms, nM2)[0] - loss_grad(V0, Wm_, idx, None, Ms, nM2)[0]) / (2 * h)
        fd.append({"kind": "weight", "analytic": float(gW[r, b, c]), "numeric": float(num)})
    out["gradient_check"] = fd
    t0 = time.time()
    V, W, hist = fit(V0, W, idx, None, Ms, nM2, nfev, tmax)
    out["fit_hist_mHa"] = hist
    out["fit_time_s"] = time.time() - t0
    U = V.reshape(R, B, N)
    W, e = bcd(U, W, Ms, nM2, 1 if SMOKE else 6)
    out["dense_relaxed_mHa"] = e
    out["row_floor"] = row_floor(V, Ms, nM2)
    np.savez(wpath("dense37"), U=U, W=W)
    print(json.dumps(out, indent=1, default=float), flush=True)
    save("dense", out)
    # equal-effort control: the sparse paths start from the checkpoint above and get one more fit of the
    # same budget per level; give the dense table the same extra budget.
    nfev2, tmax2 = (3, 20) if SMOKE else (40, 50)
    t0 = time.time()
    V2, W2, hist2 = fit(V, W, idx, None, Ms, nM2, nfev2, tmax2)
    W2, e2c = bcd(V2.reshape(R, B, N), W2, Ms, nM2, 1 if SMOKE else 5)
    out["dense_control_equal_effort_mHa"] = e2c
    out["dense_control_hist_mHa"] = hist2
    out["dense_control_time_s"] = time.time() - t0
    out["dense_control_row_floor"] = row_floor(V2, Ms, nM2)
    np.savez(wpath("dense37_control"), U=V2.reshape(R, B, N), W=W2)
    print("dense control", e2c, flush=True)
    save("dense", out)


def _load_dense():
    with np.load(wpath("dense37"), allow_pickle=False) as z:
        return np.array(z["U"]), np.array(z["W"])


def _quant_budget(k):
    """Continuous budget if 7-bit rounding noise scales with the number of live angles (optimistic)."""
    q = 14.9 * math.sqrt(max(k - 1, 0) / 75.0)
    return math.sqrt(max(400.0 - q * q, 0.0))


def _sparse_path(tag, Ms, nM2, U, W, masks_fn, levels, nfev, tmax, extra=None):
    R, B, C = W.shape
    idx = np.arange(R * B).reshape(R, B)
    V = U.reshape(R * B, N).copy()
    rows = []
    for lev in levels:
        mask, info = masks_fn(V, W, lev)
        Vm = V * mask
        Vm /= np.linalg.norm(Vm, axis=1, keepdims=True)
        Um = Vm.reshape(R, B, N)
        e_prune = e2_mHa(Um, W, Ms, nM2)
        W1, e_refit = bcd(Um, W, Ms, nM2, 1 if SMOKE else 5)
        t0 = time.time()
        V, W2, hist = fit(Vm, W1, idx, mask, Ms, nM2, nfev, tmax)
        Um = V.reshape(R, B, N)
        W, e_fin = bcd(Um, W2, Ms, nM2, 1 if SMOKE else 5)
        live = float(mask.mean())
        row = {"level": lev, "live_entry_fraction": live, "mean_support": float(mask.sum(1).mean()),
               "e2_after_prune_mHa": e_prune, "e2_after_weight_refit_mHa": e_refit, "e2_after_reopt_mHa": e_fin,
               "fit_hist_mHa": hist, "fit_time_s": time.time() - t0,
               "row_floor": row_floor(V, Ms, nM2)}
        row.update(info)
        if extra is not None:
            row.update(extra(mask))
        rows.append(row)
        np.savez(wpath(f"{tag}_{lev}"), U=Um, W=W, mask=mask)
        print(tag, json.dumps({k: v for k, v in row.items() if k != "fit_hist_mHa"}, default=float), flush=True)
    return rows


def stage_p1():
    Ms, nM2 = load_Ms()
    U, W = _load_dense()
    edges = load_table(IN_BASE37)["edges"]
    out = {"dense_control_mHa": e2_mHa(U, W, Ms, nM2), "pass_gate_same_quant_tax_mHa": math.sqrt(400 - 14.9 ** 2)}

    def masks(V, W_, k):
        return topk_mask(V, k), {"k": k, "optimistic_continuous_budget_mHa": _quant_budget(k)}

    def extra(mask):
        return {"stored_tree": live_word_stats(mask, edges)}

    levels = (48, 16) if SMOKE else (64, 32)
    nfev, tmax = (3, 20) if SMOKE else (45, 60)
    out["per_vector_topk"] = _sparse_path("p1", Ms, nM2, U, W, masks, levels, nfev, tmax, extra)
    save("p1", out)


def _regions(levels_bisect=3):
    Kx = exchange_matrix()
    aff = Kx / np.sqrt(np.outer(np.diag(Kx), np.diag(Kx)))
    clusters = balanced_clusters(aff, levels_bisect)
    ranked = []
    for cl in clusters:
        a = aff[:, cl].mean(1)
        a[cl] = np.inf
        inner = cl[np.argsort(-aff[np.ix_(cl, cl)].mean(1))]
        outer = np.argsort(-a)
        outer = outer[~np.isin(outer, cl)]
        ranked.append(np.concatenate([inner, outer]))
    return clusters, ranked, aff


def stage_p2():
    Ms, nM2 = load_Ms()
    U, W = _load_dense()
    R, B, C = W.shape
    from itertools import combinations

    clusters, _, aff = _regions(3)
    tree, supers = hier_tree(clusters, 2)  # 4 super-clusters of 19 orbitals, each contiguous in the edge order
    out = {"dense_control_mHa": e2_mHa(U, W, Ms, nM2), "clusters": [[int(p) for p in c] for c in clusters],
           "intra_cluster_affinity_mean": float(np.mean([aff[np.ix_(c, c)].mean() for c in clusters])),
           "inter_cluster_affinity_mean": float(aff.mean()),
           "note": "regions = unions of t of the 4 exchange super-clusters: every orbital pair lies in a region "
                   "(pair coverage complete), rows are region-pure, banks can be made region-pure"}
    designs = {"3of4": 3, "2of4": 2}

    def masks(V, W_, name):
        regs = [np.concatenate([supers[i] for i in comb]) for comb in combinations(range(len(supers)), designs[name])]
        mass = np.stack([np.sum(V[:, r] ** 2, axis=1) for r in regs], axis=1)
        assign = np.argmax(mass, axis=1)
        mask = np.zeros(V.shape, dtype=bool)
        for j, r in enumerate(regs):
            mask[np.ix_(np.flatnonzero(assign == j), r)] = True
        k = int(len(regs[0]))
        return mask, {"design": name, "k": k, "regions": len(regs),
                      "rows_per_region": [int(np.sum(assign == j)) for j in range(len(regs))],
                      "mass_kept_mean": float(mass.max(1).mean()), "mass_kept_min": float(mass.max(1).min()),
                      "optimistic_continuous_budget_mHa": _quant_budget(k)}

    def extra(mask):
        return {"hier_tree": live_word_stats(mask, tree)}

    nfev, tmax = (3, 20) if SMOKE else (45, 50)
    out["region_designs"] = []
    for name in designs:
        out["region_designs"] += _sparse_path("p2", Ms, nM2, U, W, masks, (name,), nfev, tmax, extra)
        save("p2", out)


def stage_p3():
    Ms, nM2 = load_Ms()
    U, W = _load_dense()
    R, B, C = W.shape
    rw = np.sum(W ** 2, axis=2)
    gm = ((U ** 2) * rw[:, :, None]).sum(1)
    gm = gm / gm.sum(1, keepdims=True)
    k = 32
    conc = np.sort(gm, axis=1)[:, -k:].sum(1)  # mass a k-orbital block can keep, per group
    order = np.argsort(-conc)  # most localizable groups first
    out = {"dense_control_mHa": e2_mHa(U, W, Ms, nM2), "k": k, "group_top32_mass": [float(v) for v in conc],
           "localize_order": [int(v) for v in order]}

    def masks(V, W_, nloc):
        mask = np.ones(V.shape, dtype=bool)
        Vr = V.reshape(R, B, N)
        rw_ = np.sum(W_ ** 2, axis=2)
        for r in order[:nloc]:
            g = ((Vr[r] ** 2) * rw_[r][:, None]).sum(0)
            Sset = np.argsort(-g)[:k]
            m = np.zeros(N, dtype=bool)
            m[Sset] = True
            mask[r * B:(r + 1) * B] = m
        return mask, {"local_groups": int(nloc), "dense_groups": int(R - nloc)}

    levels = (2, 11) if SMOKE else (6,)
    nfev, tmax = (3, 20) if SMOKE else (45, 60)
    out["hybrid_block_local_k32"] = _sparse_path("p3", Ms, nM2, U, W, masks, levels, nfev, tmax)
    save("p3", out)


# --------------------------------------------------------------------------------------
# stage: blockfloor  (rigorous floors for pure block-localized groups, unlimited B and C)
# --------------------------------------------------------------------------------------
def greedy_cover(imp, R, k):
    unc = imp.copy()
    np.fill_diagonal(unc, 0.0)
    full = unc.copy()
    blocks = []
    for _ in range(R):
        use = unc if unc.max() > 0 else full
        p, q = np.unravel_index(int(np.argmax(use)), use.shape)
        Sset = [int(p), int(q)]
        while len(Sset) < k:
            gain = use[:, Sset].sum(1) + 1e-9 * full[:, Sset].sum(1)
            gain[Sset] = -np.inf
            Sset.append(int(np.argmax(gain)))
        blocks.append(sorted(Sset))
        unc[np.ix_(Sset, Sset)] = 0.0
    return blocks, unc


def stage_blockfloor():
    Ms, nM2 = load_Ms()
    trM = float(np.trace(Ms))
    rn2 = np.sum(Ms ** 2, axis=1)
    imp = np.zeros((N, N))
    imp[TI, TJ] = rn2
    imp[TJ, TI] = rn2
    out = {"configs": []}
    # (a) rigorous structural-zero floors for block-per-group designs whose supports are unions of <= t
    #     exchange clusters (ANY number of groups, ANY B and C): an entry (pq|rs) whose four orbitals touch
    #     more than t clusters is identically zero in every group.
    clusters, _, _ = _regions(3)
    cl8 = np.zeros(N, dtype=np.int64)
    for i, c in enumerate(clusters):
        cl8[c] = i
    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    out["cluster_union_structural_floor"] = []
    for m, lab in ((4, cl8 // 2), (8, cl8)):
        pm = ((1 << lab[TI]) | (1 << lab[TJ])).astype(np.uint8)
        cnt = POP[pm[:, None] | pm[None, :]]
        for t in range(1, m):
            lost = float(np.sum(Ms[cnt > t] ** 2))
            row = {"clusters": m, "t": t, "block_size_k": round(t * N / m, 1), "entries_lost_fraction": float(np.mean(cnt > t)),
                   "structural_zero_floor_mHa": 1e3 * math.sqrt(lost)}
            out["cluster_union_structural_floor"].append(row)
            print("cluster-union", json.dumps(row), flush=True)
        del cnt
    configs = ((11, 32),) if SMOKE else ((11, 32),)
    for R, k in configs:
        t0 = time.time()
        blocks, unc = greedy_cover(imp, R, k)
        npairs_unc = int(np.sum(np.triu(unc, 1) > 0))
        Pi = []
        omega = np.zeros((NP_, NP_), dtype=bool)
        for Sset in blocks:
            m = np.zeros(N, dtype=bool)
            m[Sset] = True
            idxs = np.flatnonzero(m[TI] & m[TJ])
            Pi.append(idxs)
            omega[np.ix_(idxs, idxs)] = True
        struct = 1e3 * math.sqrt(float(np.sum(Ms[~omega] ** 2)))
        del omega
        Mhat = np.zeros_like(Ms)
        Z = [np.zeros((len(i), len(i))) for i in Pi]
        tlim = 10 if SMOKE else 30
        sweeps = 0
        while time.time() - t0 < tlim and sweeps < 60:
            for r, idxs in enumerate(Pi):
                ix = np.ix_(idxs, idxs)
                T = Ms[ix] - Mhat[ix] + Z[r]
                la, Q = np.linalg.eigh(0.5 * (T + T.T))
                pos = la > 0
                Zn = (Q[:, pos] * la[pos]) @ Q[:, pos].T
                Mhat[ix] += Zn - Z[r]
                Z[r] = Zn
            sweeps += 1
        Rm = Ms - Mhat
        val = 1e3 * math.sqrt(float(np.vdot(Rm, Rm)))
        delta = 0.0
        for idxs in Pi:
            delta = max(delta, float(np.linalg.eigvalsh(Rm[np.ix_(idxs, idxs)])[-1]))
        delta = max(delta, 0.0)
        inner = float(np.vdot(Rm, Ms)) - delta * trM
        nrm = math.sqrt(float(np.vdot(Rm, Rm)) - 2.0 * delta * float(np.trace(Rm)) + delta ** 2 * NP_)
        row = {"R": R, "k": k, "uncovered_orbital_pairs": npairs_unc, "structural_zero_floor_mHa": struct,
               "convex_psd_value_mHa": val, "certified_lower_bound_mHa": 1e3 * inner / nrm, "dual_delta": delta,
               "sweeps": sweeps, "time_s": time.time() - t0,
               "orbital_cover_counts_min_max": [int(np.bincount(np.concatenate(blocks), minlength=N).min()),
                                                 int(np.bincount(np.concatenate(blocks), minlength=N).max())]}
        out["configs"].append(row)
        print("blockfloor", json.dumps(row, default=float), flush=True)
        del Mhat, Rm, Z
    save("blockfloor", out)


# --------------------------------------------------------------------------------------
# stage: shared  (dictionary sharing across groups)
# --------------------------------------------------------------------------------------
def _alias_pick(V, Uexp, Wexp, Ms, nM2, n_pick, C):
    """Choose n_pick dictionary rows whose span best captures the current residual (rank-C subspace leverage)."""
    Y = model_Y(Uexp, Wexp)
    P = pack3(V)
    A = (P @ Ms) @ P.T - (P @ Y.T) @ (Y @ P.T)
    G = (V @ V.T) ** 2
    lg, Qg = np.linalg.eigh(G)
    keep = lg > 1e-8 * lg.max()
    Gi = Qg[:, keep] / np.sqrt(lg[keep])
    At = Gi.T @ A @ Gi
    la, Qa = np.linalg.eigh(0.5 * (At + At.T))
    sel = np.argsort(-la)[:C]
    sel = sel[la[sel] > 0]
    coef = Gi @ Qa[:, sel]
    score = np.sum(coef ** 2 * la[sel][None, :], axis=1)
    return np.argsort(-score)[:n_pick]


def stage_shared():
    Ms, nM2 = load_Ms()
    U, W = _load_dense()
    R, B, C = W.shape
    out = {"dense_control_mHa": e2_mHa(U, W, Ms, nM2)}
    nsw = 1 if SMOKE else 6
    nfev, tmax = (3, 20) if SMOKE else (45, 60)
    Vfull = U.reshape(R * B, N)
    # --- (a) fixed rows, D = 1397: is an overlapping (alias) clique a better use of R*C than more copies? ---
    fx = {}
    fx["row_floor"] = row_floor(Vfull, Ms, nM2)
    _, fx["B0_block_rank37_RC407_mHa"] = bcd(U, W, Ms, nM2, nsw)
    _, fx["B1_block_rank41_RC451_mHa"] = bcd(U, W, Ms, nM2, nsw, C=41)
    _, fx["B1b_block_rank40_RC440_mHa"] = bcd(U, W, Ms, nM2, nsw, C=40)
    pick = _alias_pick(Vfull, U, W, Ms, nM2, B, C)
    idx12 = np.concatenate([np.arange(R * B).reshape(R, B), pick[None, :]], axis=0)
    U12 = Vfull[idx12]
    W12 = np.concatenate([W, np.zeros((1, B, C))], axis=0)
    W12, fx["B2_plus_alias_clique_R12_RC444_mHa"] = bcd(U12, W12, Ms, nM2, nsw)
    fx["alias_rows_per_group"] = [int(v) for v in np.bincount(pick // B, minlength=R)]
    _, fx["block_free_rank_mHa"] = bcd(U, W, Ms, nM2, nsw, C=B)
    out["fixed_rows_D1397"] = fx
    print("shared fixed rows", json.dumps(fx, default=float), flush=True)
    # --- (b) latent sharing: tie the closest cross-group twins of the trained table.  Nominal shape stays
    #     (11,127,37) (same T_nl and Q), the dictionary shrinks to D = 1397 - n distinct rows. ---
    ov = np.abs(Vfull @ Vfull.T)
    grp = np.repeat(np.arange(R), B)
    ov[grp[:, None] == grp[None, :]] = 0.0
    iu = np.triu_indices(R * B, 1)
    vals = ov[iu]
    del ov
    cand = np.argsort(-vals)[:60000]
    used = np.zeros(R * B, dtype=bool)
    merges = []
    for c in cand:
        i, j = int(iu[0][c]), int(iu[1][c])
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            merges.append((i, j, float(vals[c])))
            if len(merges) >= 381:
                break
    del vals, iu
    tw = {"merges_found": len(merges), "levels": []}
    levels = (127,) if SMOKE else (254,)
    for n in levels:
        n = min(n, len(merges))
        keepmask = np.ones(R * B, dtype=bool)
        keepmask[[j for (_, j, _) in merges[:n]]] = False
        new_index = -np.ones(R * B, dtype=np.int64)
        new_index[keepmask] = np.arange(int(keepmask.sum()))
        V = Vfull[keepmask].copy()
        for (i, j, _) in merges[:n]:
            sgn = 1.0 if float(Vfull[i] @ Vfull[j]) >= 0 else -1.0
            v = Vfull[i] + sgn * Vfull[j]
            V[new_index[i]] = v / np.linalg.norm(v)
            new_index[j] = new_index[i]
        idxt = new_index.reshape(R, B)
        W0, e0 = bcd(V[idxt], W, Ms, nM2, nsw)
        t0 = time.time()
        V1, W1, hist = fit(V, W0, idxt, None, Ms, nM2, nfev, tmax)
        W1, e1 = bcd(V1[idxt], W1, Ms, nM2, nsw)
        row = {"twins_tied": n, "distinct_rows_D": int(V.shape[0]), "worst_tied_overlap": merges[n - 1][2],
               "best_tied_overlap": merges[0][2], "e2_tied_weight_refit_mHa": e0, "e2_tied_reopt_mHa": e1,
               "fit_hist_mHa": hist, "fit_time_s": time.time() - t0, "row_floor": row_floor(V1, Ms, nM2),
               "capacity_law_direct_shape_same_rows_mHa": 2.17e6 / ((V.shape[0] / 127.0) * 127.0 ** 2)}
        tw["levels"].append(row)
        np.savez(wpath(f"shared_twin_{n}"), V=V1, idx=idxt, W=W1)
        print("shared twin", json.dumps({k: v for k, v in row.items() if k != "fit_hist_mHa"}, default=float), flush=True)
        out["twin_tying"] = tw
        save("shared", out)
    out["twin_tying"] = tw
    save("shared", out)


# --------------------------------------------------------------------------------------
# stage: official  (unmodified dfthc_math.py helpers; cross-validation against archived official receipts)
#
# The full-size evaluate_dfthc_vectors needs three 267 MB N^4 arrays at once (tei, h2_delta and the
# copy made by h2_delta.ravel()), i.e. > 800 MB: it does NOT fit under guard.py's 850 MB commit cap
# (measured: MemoryError).  So error_2 is evaluated (i) in isometric packed form and (ii) literally in
# N^4 form, block by block, and both are compared with the archived outputs of the official verifier.
# Every other quantity uses the unmodified official functions.
# --------------------------------------------------------------------------------------
def _official_metrics(dm, vec_all, w, Woff, S, beta_1, h1_thc, ecore, eta, energy_upper, Mp_unw, Ms, nM2):
    one_body, u2 = dm.split_u_vectors(vec_all / np.linalg.norm(vec_all, axis=1, keepdims=True), w)
    X = dm.reconstruct_x(u2, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1p = dm.build_h1_prime(h1_thc, S, beta_1, eta, Woff, X)
    ev = np.linalg.eigvalsh(h1p)
    e1 = dm.h1_thc_reconstruction_error(one_body, h1_thc, S, beta_1, eta, Woff, X)
    R, B, C = w.shape
    Xf = X.reshape(R * C, N, N)
    # (i) packed
    Y = Xf[:, TI, TJ] * WP
    e2_packed = math.sqrt(max(loss_from_Y(Y, Ms, nM2), 0.0))
    # (ii) literal N^4 residual, in blocks of the first index
    tot = 0.0
    Xflat = Xf.reshape(R * C, N * N)
    dg = np.arange(N)
    for p0 in range(0, N, 8):
        nb = min(8, N - p0)
        h2 = (Xf[:, p0:p0 + nb, :].reshape(R * C, nb * N).T @ Xflat).reshape(nb, N, N, N)
        h2 -= Mp_unw[PIDX[p0:p0 + nb].ravel()][:, PIDX.ravel()].reshape(nb, N, N, N)
        h2[:, :, dg, dg] -= 0.5 * S[p0:p0 + nb, :, None]
        for i in range(nb):
            h2[i, p0 + i, :, :] -= 0.5 * S
        tot += float(np.vdot(h2, h2))
    e2_literal = math.sqrt(tot)
    lam1 = float(np.sum(np.abs(ev)))
    Lambda = lam1 + dm.lambda_h2(w, Woff)
    E_SOS = float(ecore - eta * beta_1 - (lam1 - np.sum(ev)) - 0.5 * np.sum(Woff ** 2))
    E_gap = float(energy_upper - E_SOS)
    ok = 0.0 < E_gap <= 2.0 * Lambda
    return {"error_1": e1, "error_2_packed": e2_packed, "error_2_literal_N4": e2_literal, "Lambda": Lambda,
            "E_SOS": E_SOS, "E_gap": E_gap, "lambda_eff": math.sqrt(E_gap * (2 * Lambda - E_gap)) if ok else float("nan"),
            "gap_in_domain": bool(ok), "positive_eigenvalue_sum": float(np.sum(ev[ev > 0])),
            "negative_eigenvalue_sum": float(np.sum(ev[ev < 0])), "offset_norm2_half": float(0.5 * np.sum(Woff ** 2))}


def stage_official():
    from dfthcsos.scoreinfra import dfthc_math as dm

    with np.load(CACHE, allow_pickle=False) as z:
        Mp = np.array(z["M_packed"])
        oei = np.array(z["oei"])
        eta = int(z["electrons"])
        ecore = float(z["ecore"])
        S = np.array(z["S"], dtype=np.float64)
        beta_1 = float(z["beta_1"])
        energy_upper = float(z["energy_upper"])
        h1_cache = np.array(z["h1_thc"])
    Mp /= WP[:, None]
    Mp /= WP[None, :]
    # H1_THC[p,q] = oei[p,q] - 1/2 sum_r (pr|rq), rebuilt from the cached integrals
    h1_thc = oei.copy()
    for r in range(N):
        h1_thc -= 0.5 * Mp[PIDX[:, r][:, None], PIDX[r, :][None, :]]
    Ms, nM2 = load_Ms()
    const = energy_upper - ecore + eta * beta_1
    out = {"h1_thc_max_abs_diff_vs_cache": float(np.max(np.abs(h1_thc - h1_cache))),
           "const_Eupper_minus_ecore_plus_eta_beta1": const, "lambda_floor_theorem": math.sqrt(3.914898 * -const),
           "full_N4_official_call": "not run: needs > 800 MB (3 x 267 MB), exceeds the 850 MB guard cap (MemoryError measured)"}
    receipts = {
        "base37_78": json.loads(IN_78_OFFICIAL.read_text(encoding="utf-8"))["official"],
        "cert86_release": json.loads(IN_86_OFFICIAL.read_text(encoding="utf-8"))["official"],
        "best83": json.loads(IN_83_OFFICIAL.read_text(encoding="utf-8"))["post"],
    }
    out["words"] = {}
    for name, path in (("cert86_release", IN_CERT86), ("best83", IN_BEST83), ("base37_78", IN_BASE37)):
        if SMOKE and name != "cert86_release":
            continue
        t = load_table(path)
        w = t["W"]
        Woff = t["H2_I"] - np.sum(w, axis=1)
        m = _official_metrics(dm, t["vec"], w, Woff, S, beta_1, h1_thc, ecore, eta, energy_upper, Mp, Ms, nM2)
        m["theorem_slack_2Lambda_minus_Egap_plus_const"] = 2 * m["Lambda"] - m["E_gap"] + const
        m["lambda_eff_over_floor"] = m["lambda_eff"] / out["lambda_floor_theorem"]
        rc = receipts[name]
        m["official_receipt"] = {k: rc[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}
        m["abs_diff_vs_receipt"] = {
            "error_1": abs(m["error_1"] - rc["error_1"]), "error_2_packed": abs(m["error_2_packed"] - rc["error_2"]),
            "error_2_literal_N4": abs(m["error_2_literal_N4"] - rc["error_2"]), "Lambda": abs(m["Lambda"] - rc["Lambda"]),
            "E_gap": abs(m["E_gap"] - rc["E_gap"]), "lambda_eff": abs(m["lambda_eff"] - rc["lambda_eff"]),
        }
        if name == "cert86_release":
            h = heur(11, 127, 37)
            m["score_recomputed_at_3996_ccx"] = m["lambda_eff"] * (h["T_nl"] + 2 * 3996) * h["Q"]
            m["score_certified"] = 274279553.9219718
        out["words"][name] = m
        print("official", name, json.dumps(m, default=float), flush=True)
    out["continuous"] = {}
    todo = [("dense37", None), ("dense37_control", None), ("p1_64", None), ("p1_32", None), ("p2_3of4", None),
            ("p3_6", None), ("shared_twin_254", "tied")]
    if SMOKE:
        todo = [("dense37", None)]
    for name, kind in todo:
        p = wpath(name)
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            U2 = np.array(z["V"])[np.array(z["idx"])] if kind == "tied" else np.array(z["U"])
            w = np.array(z["W"])
        R, B, C = w.shape
        Woff = np.zeros((R, C))
        X = dm.reconstruct_x(U2, w)
        h1p = dm.build_h1_prime(h1_thc, S, beta_1, eta, Woff, X)
        _, evec = np.linalg.eigh(h1p)
        u_all = np.concatenate([evec.T, U2.reshape(R * B, N)], axis=0)
        m = _official_metrics(dm, u_all, w, Woff, S, beta_1, h1_thc, ecore, eta, energy_upper, Mp, Ms, nM2)
        out["continuous"][name] = {
            "shape": [R, B, C], "error_1_mHa": 1e3 * m["error_1"], "error_2_packed_mHa": 1e3 * m["error_2_packed"],
            "error_2_literal_N4_mHa": 1e3 * m["error_2_literal_N4"],
            "note": "continuous rows, exact one-body eigenvectors, zero identity offsets: only error_2 is meaningful",
        }
        print("official continuous", name, out["continuous"][name], flush=True)
    save("official", out)


# --------------------------------------------------------------------------------------
# stage: smallb  (the B <= 16 corner of SpinFreeData_V1: cheap PREPARE, no Q trap; chemistry bound)
# --------------------------------------------------------------------------------------
def stage_smallb():
    out = {"shapes": []}
    for s in ((11, 15, 37), (11, 16, 37), (93, 15, 5), (60, 16, 8), (87, 16, 5), (119, 8, 7), (175, 8, 5),
              (238, 4, 4), (407, 1, 1), (27, 15, 15), (480, 16, 1), (700, 2, 2)):
        h = heur(*s)
        if "error" not in h:
            h["two_body_rows"] = s[0] * s[1]
            h["budget_243p73"] = budget(h, 243.73e6)
            h["budget_200"] = budget(h, 200e6)
            h["zero_loader_score"] = LAMBDA_REF * h["Q"] * h["T_nl"]
            h["capacity_law_e2_mHa_extrapolated"] = 2.17e6 / (s[0] * s[1] ** 2)
        out["shapes"].append(h)
        print("smallb shape", s, {k: h.get(k) for k in ("A", "T_nl", "Q", "budget_243p73", "budget_200", "error")}, flush=True)
    # Rigorous floor for any design with at most B vectors per group (any R, C, any vectors):
    # every factor X^(rho c) has matrix rank <= B, so <v, pack(X)>^2 <= kappa_B(v) ||X||^2 with
    # kappa_B = sum of the B largest squared eigenvalues of unpack(v).  Y = v v^T - kappa_B I is then
    # non-positive on every factor, hence e2 >= <Y, M> / ||Y||_F.
    Ms, _ = load_Ms()
    lam, Vec = np.linalg.eigh(Ms)
    desc = np.argsort(-lam)
    trM = float(lam.sum())
    Bs = (1, 2, 4, 8, 12, 16, 24, 32, 47, 63, 95, 127)
    best = {b: -1e9 for b in Bs}
    detail = []
    for i in range(10):
        v = Vec[:, desc[i]]
        sv2 = np.sort(np.linalg.eigvalsh(unpack_sym(v)) ** 2)[::-1]
        cum = np.cumsum(sv2)
        row = {"eigvec": i, "lambda": float(lam[desc[i]]), "matrix_rank_participation": float(1.0 / np.sum(sv2 ** 2))}
        for b in Bs:
            kappa = float(cum[min(b, N) - 1])
            inner = float(lam[desc[i]]) - kappa * trM
            nrm = math.sqrt((1.0 - kappa) ** 2 + kappa ** 2 * (NP_ - 1))
            bound = 1e3 * inner / nrm
            row[f"kappa_{b}"] = kappa
            row[f"bound_mHa_{b}"] = bound
            best[b] = max(best[b], bound)
        detail.append(row)
    out["rank_B_dual_bound_mHa"] = {str(b): best[b] for b in Bs}
    out["rank_B_dual_bound_detail"] = detail
    print("smallb rank-B dual bound", out["rank_B_dual_bound_mHa"], flush=True)
    save("smallb", out)


# --------------------------------------------------------------------------------------
# stage: smallb2  (constructive test of the small-B corner: split every trained 127-row group into
#                  s sub-groups at ~equal R*C; rows are kept, only the block structure of the core changes)
# --------------------------------------------------------------------------------------
def _split_groups(W, s):
    R, B, _ = W.shape
    size = -(-B // s)
    groups = []
    for r in range(R):
        w = W[r]
        nrm = np.linalg.norm(w, axis=1)
        corr = np.abs(w @ w.T) / (np.outer(nrm, nrm) + 1e-300)
        left = [int(j) for j in np.argsort(-nrm)]
        while left:
            seed = left[0]
            order = sorted(left, key=lambda j: -corr[seed, j])
            order.remove(seed)
            take = [seed] + order[: size - 1]
            groups.append(np.array([r * B + j for j in take], dtype=np.int64))
            tk = set(take)
            left = [j for j in left if j not in tk]
    return groups, size


def stage_smallb2():
    Ms, nM2 = load_Ms()
    with np.load(wpath("dense37_control"), allow_pickle=False) as z:
        U0, W0 = np.array(z["U"]), np.array(z["W"])
    R0, B0, _ = W0.shape
    Vfull = U0.reshape(R0 * B0, N)
    out = {"start_e2_mHa": e2_mHa(U0, W0, Ms, nM2), "distinct_rows": R0 * B0, "levels": [],
           "note": "same 1,397 trained rows in every level; sub-groups chosen by weight-vector correlation"}
    plan = ((8, 5, 3, 20),) if SMOKE else ((1, 37, 0, 0), (2, 19, 120, 70), (4, 10, 0, 0), (8, 5, 240, 130))
    for s, Cn, nf, tmax in plan:
        groups, size = _split_groups(W0, s)
        Rn = len(groups)
        idx = np.zeros((Rn, size), dtype=np.int64)
        dead = 0
        for g, rows in enumerate(groups):
            idx[g, : len(rows)] = rows
            idx[g, len(rows):] = rows[0]  # padding rows: duplicates that end with zero weight
            dead += size - len(rows)
        # start from the parent group's trained weights restricted to the sub-group (best rank-Cn part),
        # then exact block coordinate descent until it stops improving (a zero start does not converge)
        Wn = np.zeros((Rn, size, Cn))
        for g, rows in enumerate(groups):
            r = int(rows[0]) // B0
            uu, ss, _ = np.linalg.svd(W0[r][rows - r * B0], full_matrices=False)
            c = min(Cn, ss.size)
            Wn[g, : len(rows), :c] = uu[:, :c] * ss[:c]
        e_init = e2_mHa(Vfull[idx], Wn, Ms, nM2)
        e_prev, sweeps_done = None, 0
        for _ in range(1 if SMOKE else 8):
            Wn, e_fix = bcd(Vfull[idx], Wn, Ms, nM2, 1 if SMOKE else 10)
            sweeps_done += 10
            if e_prev is not None and e_prev - e_fix < 2e-3 * e_fix:
                break
            e_prev = e_fix
        row = {"split": s, "shape": [Rn, size, Cn], "RC": Rn * Cn, "padding_rows": dead,
               "e2_restricted_parent_weights_mHa": e_init, "bcd_sweeps": sweeps_done,
               "e2_fixed_rows_exact_weights_mHa": e_fix}
        h = heur(Rn, size, Cn)
        if "error" not in h:
            row.update({"A": h["A"], "T_nl": h["T_nl"], "Q": h["Q"], "budget_243p73": budget(h, 243.73e6),
                        "budget_200": budget(h, 200e6),
                        "score_if_chemistry_passed_at_3892_ccx": LAMBDA_REF * h["Q"] * (h["T_nl"] + 2 * 3892)})
        else:
            row["cost_error"] = h["error"]
        if nf:
            t0 = time.time()
            V1, W1, hist = fit(Vfull, Wn, idx, None, Ms, nM2, nf, tmax)
            W1, e1 = bcd(V1[idx], W1, Ms, nM2, 1 if SMOKE else 15)
            row.update({"e2_after_reopt_mHa": e1, "fit_hist_mHa": hist, "fit_time_s": time.time() - t0,
                        "row_floor_after_reopt": row_floor(V1, Ms, nM2)})
            np.savez(wpath(f"smallb_split{s}"), V=V1, idx=idx, W=W1)
        out["levels"].append(row)
        print("smallb2", json.dumps({k: v for k, v in row.items() if k != "fit_hist_mHa"}, default=float), flush=True)
        save("smallb2", out)


# --------------------------------------------------------------------------------------
# stage: conv  (longer re-optimization of the sparse tables and of the dense control: convergence trend)
# --------------------------------------------------------------------------------------
def stage_conv():
    Ms, nM2 = load_Ms()
    out = {"runs": []}
    plan = (("dense37_control", 200, 110), ("p1_32", 300, 160), ("p2_3of4", 200, 110))
    if SMOKE:
        plan = (("dense37_control", 3, 20),)
    for name, nf, tmax in plan:
        with np.load(wpath(name), allow_pickle=False) as z:
            U, W = np.array(z["U"]), np.array(z["W"])
            mask = np.array(z["mask"]) if "mask" in z.files else None
        R, B, C = W.shape
        idx = np.arange(R * B).reshape(R, B)
        e0 = e2_mHa(U, W, Ms, nM2)
        t0 = time.time()
        V, W1, hist = fit(U.reshape(R * B, N), W, idx, mask, Ms, nM2, nf, tmax)
        W1, e1 = bcd(V.reshape(R, B, N), W1, Ms, nM2, 1 if SMOKE else 5)
        row = {"table": name, "start_mHa": e0, "final_mHa": e1, "hist_per_60_evals_mHa": hist,
               "time_s": time.time() - t0, "row_floor": row_floor(V, Ms, nM2),
               "zero_entry_fraction": float(1.0 - mask.mean()) if mask is not None else 0.0}
        out["runs"].append(row)
        np.savez(wpath(name + "_long"), U=V.reshape(R, B, N), W=W1)
        print("conv", json.dumps(row, default=float), flush=True)
        save("conv", out)


# --------------------------------------------------------------------------------------
# stage: receipt
# --------------------------------------------------------------------------------------
def stage_receipt():
    inputs = {
        "femoco_ref_cache.npz": CACHE, "submission_base_11_127_37.npz (#78)": IN_BASE37,
        "submission_best_v7.npz (#83, snapshot)": IN_BEST83, "release/submission.npz (#86 CERTIFIED)": IN_CERT86,
        "78_official.json": IN_78_OFFICIAL, "83_independent_recheck.json": IN_83_OFFICIAL, "86_official.json": IN_86_OFFICIAL,
        "dfthc_math.py": OFFICIAL / "scoreinfra" / "dfthc_math.py",
        "costs_prepare.py": OFFICIAL / "scoreinfra" / "costs_prepare.py",
        "circuits.py": OFFICIAL / "scoreinfra" / "circuits.py",
        "reference.py": OFFICIAL / "scoreinfra" / "reference.py",
        "verify.py": OFFICIAL / "verify.py",
        "FeMoCo76o113e.fixed_shifts.npz": OFFICIAL / "FeMoCo76o113e.fixed_shifts.npz",
        "guard.py": HERE.parent / "guard.py", "limit.py": HERE.parent / "limit.py", "check.py": HERE / "check.py",
    }
    rec = {"track": "fable_chem / Pista D", "inputs_sha256": {k: sha256(v) for k, v in inputs.items()}}
    with np.load(CACHE, allow_pickle=False) as z:
        rec["fcidump_sha256_from_cache"] = str(z["fcidump_sha256"])
    rec["guarded_npz_used"] = False
    rec["gpu_used"] = False
    rec["wsl_used"] = False
    stages = {}
    peak = 0
    for p in sorted(RESULTS.glob("*.json")):
        if p.name.endswith("_smoke.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        stages[d["stage"]] = d
        peak = max(peak, int(d.get("peak_rss_bytes", 0)))
    rec["peak_rss_bytes_max_over_stages"] = peak
    rec["stages"] = stages
    (HERE / "receipt.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    print("receipt.json written; stages:", sorted(stages), "peak", peak)


STAGES = {
    "probe": stage_probe, "costs": stage_costs, "tables": stage_tables, "locality": stage_locality,
    "dense": stage_dense, "p1": stage_p1, "p2": stage_p2, "p3": stage_p3, "blockfloor": stage_blockfloor,
    "shared": stage_shared, "official": stage_official, "smallb": stage_smallb, "smallb2": stage_smallb2,
    "conv": stage_conv, "receipt": stage_receipt,
}

if __name__ == "__main__":
    import traceback

    args = sys.argv[1:]
    plan = HERE / "run_plan.txt"  # optional: one line of stage names; lets an already queued guard job run them
    if plan.exists():
        args = plan.read_text(encoding="utf-8").split()
        SMOKE = "smoke" in args
    todo = [a for a in args if a != "smoke"] or list(STAGES)
    failed = []
    for name in todo:
        t_stage = time.time()
        print(f"=== stage {name}{' (smoke)' if SMOKE else ''} ===", flush=True)
        try:
            STAGES[name]()
        except Exception:  # keep going: one guard slot should deliver as many stages as possible
            failed.append(name)
            RESULTS.mkdir(exist_ok=True)
            (RESULTS / f"{name}{'_smoke' if SMOKE else ''}_ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
            traceback.print_exc()
        print(f"=== stage {name} finished in {time.time() - t_stage:.1f}s, peak_rss={peak_rss()} ===", flush=True)
    print("FAILED STAGES:", failed, flush=True)
