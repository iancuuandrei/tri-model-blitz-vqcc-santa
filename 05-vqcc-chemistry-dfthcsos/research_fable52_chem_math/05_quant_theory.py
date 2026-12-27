"""Perturbation theory of brot-bit Givens-tree quantisation, checked on real FeMoCo basins.

Theory (proved in the dossier, verified numerically here):
  (Q1) The Givens-tree chart theta -> u(theta) is an ORTHOGONAL coordinate system on S^75:
           <du/dtheta_j, du/dtheta_k> = delta_jk a_k^2,
       a_k = amplitude sitting on the parent when edge k fires.  Hence, to first order,
           ||du||^2 = sum_k a_k^2 dtheta_k^2,   E||du||^2 = (Delta^2/12) A(u),   Delta = pi / 2^(brot-1),
           A(u) = sum_k a_k^2 = sum_p u_p^2 d_p     (d_p = split depth of orbital p in the tree).
  (Q2) Kraft: sum_p 2^(-d_p) <= 1, so for any tree and any mass profile m:  sum_p m_p d_p >= H_2(m).
  (Q3) Two-body response of one vector (group rho, index b), Z_b = sum_c w_bc X^(rho c):
           ||dM||^2 = 4 ||Z_b||_F^2 ||du||^2 + 8 (du . Z_b u_b)^2            (du orthogonal to u_b)
       so independent nearest rounding without refit gives
           E||dM||^2 = (Delta^2/12) T,   T = sum_b [ 4 ||Z_b||_F^2 A_b + 8 ||J_b^T Z_b u_b||^2 ].
  (Q4) e2(brot) ~ sqrt(e_c^2 + (Delta^2/12) T): doubles per removed bit once the noise dominates.

usage: python 05_quant_theory.py [basin ...]     basins: guarded_relaxed w12_13x127x33
"""
import sys
import time

import numpy as np

import fx_common as fx
from fx_frame import Frames

W12 = fx.ROOT / "sota_strike" / "chem_astra_wave12_allgreen_b7_sub220m" / "work"
OP56 = fx.ROOT / "sota_strike" / "chem_opus56_femoco_physics_basin" / "work"


def load_basin(name):
    if name == "guarded_relaxed":            # public (9,127,45) table relaxed to its continuous basin (sibling, read-only)
        z = np.load(OP56 / "cont-guarded.npz")
        w = np.array(z["w"])
        edges = np.array(z["edges"])
        u = fx.reconstruct_u_vectors(np.array(z["theta"]) / np.pi, edges).reshape(w.shape[0], w.shape[1], fx.N)
        return u, w, edges
    if name == "w12_13x127x33":              # wave-12 cold 13-group continuous fit + its priority tree
        best = None
        for f in sorted(W12.glob("s13_127_33*.npz")):
            z = np.load(f)
            if "V" in z.files and (best is None or float(z["err2"]) < best[0]):
                best = (float(z["err2"]), np.array(z["V"]), np.array(z["W"]))
        edges = np.array(np.load(W12 / "d13beam.npz")["tree_edges"])
        return fx.unit(best[1]), best[2], edges
    raise SystemExit("unknown basin " + name)


def split_depths(edges):
    """d_p for every orbital: number of rotations the amplitude that ends on p passes through."""
    n = fx.N
    owner_sets = {0: set(range(n))}           # not needed explicitly; compute by simulation with basis masses
    depth = np.zeros(n)
    # simulate with indicator bookkeeping: desc[x] = set of final orbitals whose mass currently sits on x
    children = {}
    for parent, child in edges:
        children.setdefault(int(parent), []).append(int(child))
    subtree = {}

    def collect(x):
        s = {x}
        for c in children.get(x, []):
            s |= collect(c)
        subtree[x] = s
        return s

    collect(0)
    here = {0: set(range(n))}
    for parent, child in edges:
        parent, child = int(parent), int(child)
        for p in here[parent]:
            depth[p] += 1
        moved = here[parent] & subtree[child]
        here[parent] = here[parent] - moved
        here[child] = moved
    return depth


def incoming_amplitudes(theta, edges):
    """a[b, k] = |amplitude on the parent just before edge k| for angles theta (radians)."""
    nv, na = theta.shape
    vec = np.zeros((nv, na + 1))
    vec[:, 0] = 1.0
    a = np.zeros((nv, na))
    for k, (parent, child) in enumerate(edges):
        pv = vec[:, parent].copy()
        cv = vec[:, child].copy()
        a[:, k] = np.abs(pv)
        c, s = np.cos(theta[:, k]), np.sin(theta[:, k])
        vec[:, parent] = c * pv - s * cv
        vec[:, child] = s * pv + c * cv
    return a, vec


def jacobian(theta_row, edges, h=1e-6):
    """Numerical d u / d theta (76 x 75) of one vector, central differences."""
    na = theta_row.shape[0]
    tp = np.repeat(theta_row[None, :], 2 * na, axis=0)
    idx = np.arange(na)
    tp[idx, idx] += h
    tp[na + idx, idx] -= h
    u = fx.reconstruct_u_vectors(tp / np.pi, edges)
    return ((u[:na] - u[na:]) / (2 * h)).T


def analyse(name, m):
    t0 = time.time()
    u, w, edges = load_basin(name)
    R, B, C = w.shape
    uf = u.reshape(R * B, fx.N)
    out = {"basin": name, "shape": [R, B, C], "words": R * B * (fx.N - 1)}
    e_c = fx.e2_of(m, u, w)
    out["e_cont_mHa"] = 1e3 * e_c

    theta = fx.angles_from_vectors(uf, edges)
    back = fx.reconstruct_u_vectors(theta / np.pi, edges)
    sign = np.sign(np.sum(back * uf, axis=1, keepdims=True))
    out["angle_round_trip_max_err"] = float(np.abs(back * sign - uf).max())

    # (Q1) orthogonal chart
    rng = np.random.default_rng(0)
    worst = 0.0
    a_all, _ = incoming_amplitudes(theta, edges)
    for b in rng.choice(R * B, 5, replace=False):
        j = jacobian(theta[b], edges)
        g = j.T @ j
        off = g - np.diag(np.diag(g))
        worst = max(worst, float(np.abs(off).max()), float(np.abs(np.diag(g) - a_all[b] ** 2).max()))
    out["chart_metric_max_deviation_from_diag_a2"] = worst

    # (Q2) tree action and Kraft / entropy bound
    depth = split_depths(edges)
    act = np.sum(a_all ** 2, axis=1)
    out["tree_action_identity_max_err"] = float(np.abs(act - (uf ** 2) @ depth).max())
    out["kraft_sum"] = float(np.sum(2.0 ** (-depth)))
    out["tree_action_mean"] = float(act.mean())

    # (Q3) sensitivities
    s2 = np.zeros(R * B)
    extra = np.zeros(R * B)
    for r in range(R):
        x = np.einsum("bc,bp,bq->cpq", w[r], u[r], u[r], optimize=True)          # X^(rho c)
        z = np.einsum("bc,cpq->bpq", w[r], x, optimize=True)                      # Z_b (B,76,76)
        s2[r * B:(r + 1) * B] = 4.0 * np.sum(z * z, axis=(1, 2))
        zu = np.einsum("bpq,bq->bp", z, u[r])
        for b in range(B):
            j = jacobian(theta[r * B + b], edges)
            extra[r * B + b] = 8.0 * float(np.sum((j.T @ zu[b]) ** 2))
    trace = float(np.sum(s2 * act) + np.sum(extra))
    out["sum_s2"] = float(s2.sum())
    out["trace_T"] = trace
    out["rank_one_share_of_trace"] = float(extra.sum() / trace)
    mass = (s2[:, None] * uf ** 2).sum(axis=0)
    mass /= mass.sum()
    ent = float(-(mass * np.log2(mass)).sum())
    out["s2_weighted_action"] = float(np.sum(s2 * act) / s2.sum())
    out["entropy_bound_bits"] = ent
    out["uniform_log2_76"] = float(np.log2(76))
    # per-word stiffness h = a^2 s^2 (isotropic part) : concentration
    hw = np.sort((a_all ** 2 * s2[:, None]).ravel())[::-1]
    cum = np.cumsum(hw) / hw.sum()
    out["words_for_50_90_99_999_pct_of_trace"] = [int(np.searchsorted(cum, q) + 1) for q in (0.5, 0.9, 0.99, 0.999)]
    out["stiffness_quantiles"] = {str(q): float(hw[int(q * (hw.size - 1))]) for q in (0.0, 0.001, 0.01, 0.1, 0.5, 0.9)}

    # (Q4) measured nearest rounding, with and without exact weight refit
    rows = []
    for brot in (9, 8, 7, 6, 5):
        delta = np.pi / 2 ** (brot - 1)
        words = np.rint(theta / delta)
        uq = fx.reconstruct_u_vectors(words * delta / np.pi, edges).reshape(R, B, fx.N)
        e_naive = fx.e2_of(m, uq, w)
        pred = float(np.sqrt(e_c ** 2 + delta ** 2 / 12.0 * trace))
        fr = Frames(m, uq)
        h0 = [fr.l[r].T @ (w[r] @ w[r].T) @ fr.l[r] for r in range(R)]
        _, hist = fr.bcd(rank=C, init=h0, sweeps=80)
        rows.append({"brot": brot, "delta": delta, "rms_du": float(np.sqrt(np.mean(np.sum((uq.reshape(-1, fx.N) * np.sign(np.sum(uq.reshape(-1, fx.N) * uf, axis=1, keepdims=True)) - uf) ** 2, axis=1)))),
                     "rms_du_predicted": float(np.sqrt(delta ** 2 / 12.0 * act.mean())),
                     "e2_naive_mHa": 1e3 * e_naive, "e2_naive_predicted_mHa": 1e3 * pred,
                     "e2_refit_mHa": 1e3 * hist[-1],
                     "quant_part_refit_mHa": 1e3 * float(np.sqrt(max(hist[-1] ** 2 - e_c ** 2, 0.0)))})
        print(name, rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    out["rounding"] = rows
    out["seconds"] = time.time() - t0
    return out


def main():
    m = fx.build_mpack()
    names = sys.argv[1:] or ["guarded_relaxed", "w12_13x127x33"]
    res = []
    for n in names:
        res.append(analyse(n, m))
        fx.dump_json(fx.HERE / "results" / "05_quant_theory.json", res)
        print({k: v for k, v in res[-1].items() if k != "rounding"}, flush=True)


if __name__ == "__main__":
    main()
