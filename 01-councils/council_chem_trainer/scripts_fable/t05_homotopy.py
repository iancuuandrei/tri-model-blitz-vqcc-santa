"""t05 -- how should TIED frames be trained?  Same wall-clock budget T, same optimiser (block-preconditioned L-BFGS).

  (a) tied0      tied from step 0 (U = U_distinct[tie])
  (b) penalty    train unshared -> match slots to the coset design -> quadratic homotopy mu * ||u_a - s u_b||^2
                 (mu ramped over 5 decades) -> hard tie -> tied polish
  (c) rankcont   tied from step 0 with full-rank cores C = B, then exact Eckart-Young truncation 40 -> 28 -> 20 -> 15
                 with re-optimisation after each cut
  (d) tied0_2x   two independent tied-from-0 runs of T/2 each, keep the better (control: restarts vs homotopy)

usage: python t05_homotopy.py DESIGN T seeds
"""
import sys
import time

import tlab as T
import numpy as np

name = sys.argv[1]
budget = float(sys.argv[2])
seeds = [int(s) for s in sys.argv[3].split(",")]
m = T.load_m(24)
R, B, C = 6, 40, 15
tie = {"S2": T.subset2(R, B), "S3": T.subset3(R, B)}[name]
out = {"design": name, "T": budget, "runs": []}


class ProbUPen(T.ProbU):
    """Unshared model + quadratic tie penalty  mu * sum_{pairs} ||u_a - s_ab u_b||^2  (s = current sign)."""

    def __init__(self, model, pairs):
        super().__init__(model)
        self.ia, self.ib = pairs[:, 0], pairs[:, 1]
        self.mu = 0.0
        self.deg = np.bincount(np.concatenate([self.ia, self.ib]), minlength=model.N).astype(float)

    def fg(self, x):
        f, g, cache = super().fg(x)
        U, W = self.split(x)
        s = np.sign(np.sum(U[self.ia] * U[self.ib], axis=1))
        s[s == 0] = 1.0
        d = U[self.ia] - s[:, None] * U[self.ib]
        gU = np.zeros_like(U)
        np.add.at(gU, self.ia, 2.0 * self.mu * d)
        np.add.at(gU, self.ib, -2.0 * self.mu * s[:, None] * d)
        gU -= U * np.sum(gU * U, axis=1, keepdims=True)
        g = g.copy()
        g[:self.md.nu] += gU.ravel()
        return f + self.mu * float(np.sum(d * d)), g, cache

    def metric(self, x, cache, kron=True):
        U, W = self.split(x)
        dU = self.md.diag_gn(U, W, cache)[0] + 2.0 * self.mu * self.deg[:, None]
        return T.kron_metric(self.md, self, W, cache, np.maximum(dU, 1e-12 * float(dU.max())), None)

    def gap(self, x):
        U, _ = self.split(x)
        return float(np.sqrt(np.mean(1.0 - np.sum(U[self.ia] * U[self.ib], axis=1) ** 2)))


def match(Uun, Wun, rng):
    """Permute the slots of every group so that slots sharing an id carry the most parallel trained vectors."""
    nd = int(tie.max()) + 1
    classes = [np.argwhere(tie == d) for d in range(nd)]                 # rows (r, b)
    Ug = Uun.reshape(R, B, -1)
    best = None
    for trial in range(12):
        avail = [list(range(B)) for _ in range(R)]
        assign = np.zeros((R, B), dtype=int)
        score = 0.0
        for d in rng.permutation(nd):
            mem = classes[d]
            r0, r1 = mem[0, 0], mem[1, 0]
            O = np.abs(Ug[r0][avail[r0]] @ Ug[r1][avail[r1]].T)
            i, j = np.unravel_index(np.argmax(O), O.shape)
            pick = {r0: avail[r0][i], r1: avail[r1][j]}
            score += O[i, j]
            for r2 in mem[2:, 0]:
                O2 = sum(np.abs(Ug[r2][avail[r2]] @ Ug[r][pick[r]]) for r in pick)
                k = int(np.argmax(O2))
                score += O2[k]
                pick[r2] = avail[r2][k]
            for (r, b) in mem:
                assign[r, b] = pick[r]
                avail[r].remove(pick[r])
        if best is None or score > best[0]:
            best = (score, assign.copy())
    assign = best[1]
    U2 = np.stack([Ug[r][assign[r]] for r in range(R)]).reshape(R * B, -1)
    W2 = np.stack([Wun[r][assign[r]] for r in range(R)])
    return U2, W2, best[0]


def run_tied(seed, secs, U=None, W=None, Cc=C):
    md = T.Model(m, tie, Cc)
    P = T.ProbU(md)
    if U is None:
        U, W = md.random_init(1000 * seed + 17)
    x, f = T.plbfgs(P, P.join(U, W), 10 ** 7, tmax=secs)
    U, W = P.split(x)
    return 1e3 * np.sqrt(f), U.copy(), W.copy()


for seed in seeds:
    rec = {"seed": seed}
    t0 = time.time()
    rec["tied0"] = run_tied(seed, budget)[0]
    print(name, seed, "tied0", rec["tied0"], flush=True)
    rec["tied0_2x"] = min(run_tied(seed, budget / 2)[0], run_tied(seed + 50, budget / 2)[0])
    print(name, seed, "tied0_2x", rec["tied0_2x"], flush=True)

    # ---- (b) penalty homotopy
    mdu = T.Model(m, T.unshared(R, B), C)
    Pu = T.ProbU(mdu)
    Uu, Wu = mdu.random_init(1000 * seed + 17)
    x, f = T.plbfgs(Pu, Pu.join(Uu, Wu), 10 ** 7, tmax=0.35 * budget)
    Uu, Wu = Pu.split(x)
    e_un = 1e3 * np.sqrt(f)
    rng = np.random.default_rng(seed)
    Um, Wm, score = match(Uu.copy(), Wu.copy(), rng)
    pairs = []
    nd = int(tie.max()) + 1
    flat = tie.ravel()
    for d in range(nd):
        idx = np.flatnonzero(flat == d)
        pairs += [(idx[i], idx[j]) for i in range(len(idx)) for j in range(i + 1, len(idx))]
    pairs = np.array(pairs)
    Pp = ProbUPen(mdu, pairs)
    x = Pp.join(Um, Wm)
    gap0 = Pp.gap(x)
    _, _, cache = T.ProbU.fg(Pp, x)
    scale = float(np.mean(mdu.diag_gn(Um, Wm, cache)[0])) / 2.0
    stages = 10
    for k in range(stages):
        Pp.mu = scale * 1e-3 * (1e5) ** (k / (stages - 1))
        x, _ = T.plbfgs(Pp, x, 10 ** 7, tmax=0.35 * budget / stages)
    Up, Wp = Pp.split(x)
    gap1 = Pp.gap(x)
    e_pen = mdu.e2(Up, Wp)
    Ut = np.zeros((nd, mdu.n))
    for d in range(nd):
        idx = np.flatnonzero(flat == d)
        ref = Up[idx[0]]
        Ut[d] = T.unit(sum(np.sign(Up[i] @ ref) * Up[i] for i in idx))
    mdt = T.Model(m, tie, C)
    e_tie = mdt.e2(Ut, Wp)
    e_fin, _, _ = run_tied(seed, 0.30 * budget, Ut, Wp.copy())
    rec["penalty"] = {"final": e_fin, "unshared": e_un, "match_mean_overlap": score / len(pairs) if name == "S2" else None,
                      "sin_gap_before": gap0, "sin_gap_after": gap1, "e_after_penalty": e_pen, "e_at_hard_tie": e_tie}
    print(name, seed, "penalty", rec["penalty"], flush=True)

    # ---- (c) rank continuation
    ranks = [40, 28, 20, 15]
    share = [0.4, 0.2, 0.2, 0.2]
    U = W = None
    trace = []
    for Cc, sh in zip(ranks, share):
        if U is not None:
            mdc = T.Model(m, tie, Cc)
            W, fcut, _ = mdc.w_solve(U, None, sweeps=300, tol=1e-12)
            trace.append(("cut", Cc, 1e3 * np.sqrt(fcut)))
        e, U, W = run_tied(seed, sh * budget, U, W, Cc)
        trace.append(("opt", Cc, e))
    rec["rankcont"] = {"final": trace[-1][2], "trace": trace}
    print(name, seed, "rankcont", rec["rankcont"], flush=True)
    rec["seconds"] = time.time() - t0
    out["runs"].append(rec)
    T.dump(f"t05_homotopy_{name}.json", out)
print("done")
