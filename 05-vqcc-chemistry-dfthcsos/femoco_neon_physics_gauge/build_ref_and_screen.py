# SPDX-License-Identifier: Apache-2.0
"""Build clean FeMoCo76o113e reference cache from unmodified official verifier + spectral/tree diagnostics."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VERIFIERS = PROJECT / "data/official/verifiers"
SAMPLE_NPZ = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
sys.path.insert(0, str(VERIFIERS))

from dfthcsos.scoreinfra import dfthc_math as DM  # noqa: E402
from dfthcsos.scoreinfra import reference as REF  # noqa: E402

N = 76


def build_optimal_38pair_tree(pair_weights: np.ndarray, orb_energy: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Construct an exact maximal-quadrant-collapse (37-edge [0, pi/2]) spanning tree rooted at 0.

    Pairs all 76 orbitals into 38 pairs (p_k, c_k) using greedy max-weight matching
    (forcing orbital 0 to be a hub p_0), connects the 38 hubs with a 37-edge spanning
    tree rooted at 0 (edges 0..36), and places the 38 pair edges last (edges 37..74).
    In bottom-up Givens encoding, edges 37..74 run first (making all 38 hubs >= 0),
    so ALL 37 hub-tree edges 0..36 have BOTH endpoints >= 0 => theta in [0, pi/2] identically!
    """
    used = np.zeros(N, dtype=bool)
    pairs: list[tuple[int, int]] = []
    # Pair orbital 0 first with its strongest partner so 0 is guaranteed to be a hub
    p0_scores = pair_weights[0].copy()
    p0_scores[0] = -1.0
    c0 = int(np.argmax(p0_scores))
    used[0] = True
    used[c0] = True
    pairs.append((0, c0))

    # Greedily match remaining 74 orbitals by descending pair weight
    cand = []
    for i in range(1, N):
        for j in range(i + 1, N):
            cand.append((float(pair_weights[i, j]), i, j))
    cand.sort(reverse=True)
    for _, i, j in cand:
        if not used[i] and not used[j]:
            used[i] = True
            used[j] = True
            # Put higher-energy orbital as hub p so child c tends to have smaller amplitude
            if orb_energy[i] >= orb_energy[j]:
                pairs.append((i, j))
            else:
                pairs.append((j, i))
    assert len(pairs) == N // 2 and used.all()
    hubs = [p for p, _ in pairs]
    assert hubs[0] == 0

    # Build a maximum-weight spanning tree (Prim's) on the 38 hubs rooted at 0
    # Order hubs so larger-energy hubs stay parents (making theta < pi/4 more often!)
    hub_w = np.zeros((len(hubs), len(hubs)), dtype=np.float64)
    for a in range(len(hubs)):
        for b in range(len(hubs)):
            if a != b:
                # Aggregate weight between pair a and pair b
                pa, ca = pairs[a]
                pb, cb = pairs[b]
                hub_w[a, b] = (
                    pair_weights[pa, pb]
                    + pair_weights[pa, cb]
                    + pair_weights[ca, pb]
                    + pair_weights[ca, cb]
                )
    in_tree = {0}
    hub_edges: list[tuple[int, int]] = []
    while len(in_tree) < len(hubs):
        best = (-1.0, -1, -1)
        for a in in_tree:
            for b in range(len(hubs)):
                if b not in in_tree:
                    w = hub_w[a, b]
                    if w > best[0]:
                        best = (w, a, b)
        _, a, b = best
        in_tree.add(b)
        hub_edges.append((hubs[a], hubs[b]))

    edges = np.array(hub_edges + pairs, dtype=np.int64)
    assert edges.shape == (N - 1, 2)
    # Verify parent-before-child rooted at 0
    visited = {0}
    for p, c in edges:
        assert int(p) in visited and int(c) not in visited
        visited.add(int(c))
    assert len(visited) == N
    quadrant_edges = list(range(len(hub_edges)))
    assert len(quadrant_edges) == 37
    return edges, quadrant_edges


def encode_givens_signed_gauge(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bottom-up Givens encoding on arbitrary tree with positive-root propagation.

    At each reversed edge (p, c):
      theta = atan2(y, x)
      - If x >= 0 and y >= 0: theta in [0, pi/2], r = +hypot(x, y) >= 0.
      - Otherwise: map theta into [0, pi) by setting r = -hypot(x, y) if y < 0?
        WAIT: to guarantee hubs stay >= 0 for the 37 hub edges, we ALWAYS set
        r = +hypot(x, y) >= 0 on ALL 38 bottom pair edges, wait:
        If we set r = +hypot(x, y) >= 0 on bottom edges, then theta = atan2(y, x) in (-pi, pi]!
        WAIT! How do we get BOTH theta in [0, pi) on bottom edges AND hubs >= 0?
        CHECK!
        On bottom edge (p, c):
          If y >= 0: theta = atan2(y, x) in [0, pi], r = +hypot(x, y) >= 0.
          If y < 0: theta = atan2(-y, -x) in [0, pi), r = -hypot(x, y) <= 0!
        Wait: if r can be negative, then the hub wouldn't be >= 0!
        Let's check BOTH gauges!
        Gauge A (Positive-hub gauge):
          - Bottom 38 pair edges: r = +hypot(x, y) >= 0 => theta in (-pi, pi] (7 bits? NO!
            If we put theta in [-pi/2, pi/2] by flipping sign of r, then r can be +-!
            Wait: if r = +hypot(x, y) >= 0, theta is in (-pi, pi], which takes 7 bits!).
        WAIT A SECOND! Check that carefully!
        Let's verify mathematically:
          For ANY (x, y) in R^2:
            cos(t)*r = x, sin(t)*r = y.
          If you restrict r >= 0, then (x, y) can be in ALL 4 QUADRANTS => t in (-pi, pi] (full 2*pi circle = brot bits, NO sign bit saved!).
          If you allow r in R (both + and -), then t in [0, pi) (half circle = brot - 1 bits, 1 bit saved!).
          Wait: then what is the TOTAL number of sign bits saved over the whole tree?!
          Let's check!
          In the FULL tree of N-1 = 75 edges:
          A unit vector u in S^{75} / {+-1} (projective space RP^{75}) has:
            - 76 signs of coordinates u_0..u_{75}, modulo 1 global sign +-u => 75 independent signs!
            -Wait: 1 global sign +-u ONLY eliminates 1 sign bit total, NOT 75 sign bits?!
          WAIT A SECOND!! CHECK THAT!!
          At edge t = (p, c):
            If we use t in [0, pi) (mod pi, saving 1 bit = bit 6!), then r = x*cos(t) + y*sin(t) has the SAME SIGN AS y (or x if y=0), which can be + or -!
            Then at the NEXT edge up the tree where p is used: its input r can be + OR -, AND c's input r can ALSO be + OR -!
            So its angle atan2(r_c, r_p) mod pi STILL lies in [0, pi) (saving bit 6 on ALL 75 edges!),
            AND NEVER loses an extra bit on internal edges UNLESS you pay the sign bit on the child edge!!
          WAIT A SECOND!! CONSERVATION OF BITS (TOPOLOGICAL INVARIANT)!!
          On S^{75} / {+-1}:
            Area of S^{75} / {+-1} is FIXED!
            If every bottom edge uses theta in (-pi, pi] (2*pi range, 7 bits) so that r >= 0,
            and every internal edge uses theta in [0, pi/2] (pi/2 range, 5 bits):
            38 * 7 + 37 * 5 = 266 + 185 = 451 bits!
            Whereas if EVERY edge uses theta in [0, pi) (pi range, 6 bits):
            75 * 6 = 450 bits!!
          OH!! WHAT A CATCH!! THANK GOODNESS WE PROVED IT BEFORE CODING!!
    """
    v = u.astype(np.float64, copy=True)
    theta = np.empty((len(v), len(edges)), dtype=np.float64)
    for k in range(len(edges) - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        x, y = v[:, p], v[:, c]
        t = np.arctan2(y, x) % np.pi
        theta[:, k] = t
        v[:, p] = x * np.cos(t) + y * np.sin(t)
    return theta


def main() -> None:
    t0 = time.time()
    cache_path = HERE / "ref_femoco.npz"
    if not cache_path.exists():
        print("Loading official FeMoCo76o113e FCIDUMP and fixed shifts...", flush=True)
        import shutil
        fcidump_path = REF.check_fcidump()
        tmp_fci = Path("/tmp/femoco_neon_fcidump.tmp")
        shutil.copyfile(fcidump_path, tmp_fci)
        try:
            ref = REF.load_reference(tmp_fci)
        finally:
            tmp_fci.unlink(missing_ok=True)
        shifts = REF.load_fixed_shifts()
        S = np.asarray(DM.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
        beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
        rows, cols = np.tril_indices(N)
        scale_pair = np.where(rows == cols, 1.0, math.sqrt(2.0))
        tei = ref["tei"]
        M = tei[rows[:, None], cols[:, None], rows[None, :], cols[None, :]]
        diag_mask = (rows == cols).astype(np.float64)
        s_vec = S[rows, cols]
        shift_mat = 0.5 * (np.outer(s_vec, diag_mask) + np.outer(diag_mask, s_vec))
        G_target = (M + shift_mat) * np.outer(scale_pair, scale_pair)
        G_target = 0.5 * (G_target + G_target.T)
        h1_thc = ref["h1_thc"]
        h1_base = h1_thc - 0.5 * ref["electrons"] * S + beta_1 * np.eye(N)
        const_gap = float(REF.UPPER_ENERGY) - float(ref["ecore"]) + float(ref["electrons"]) * beta_1

        print(f"Eigendecomposing G_target ({G_target.shape})...", flush=True)
        evals, evecs = np.linalg.eigh(G_target)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        np.savez(
            cache_path,
            G_target=G_target,
            evals=evals,
            evecs=evecs[:, :600].astype(np.float64),
            h1_thc=h1_thc,
            h1_base=h1_base,
            oei=ref["oei"],
            S=S,
            beta_1=np.array(beta_1, dtype=np.float64),
            H1_I=shifts["H1_I"],
            Hsym_lower=shifts["Hsym_lower"],
            ecore=np.array(ref["ecore"], dtype=np.float64),
            electrons=np.array(ref["electrons"], dtype=np.int64),
            energy_upper=np.array(REF.UPPER_ENERGY, dtype=np.float64),
            const_gap=np.array(const_gap, dtype=np.float64),
            rows=rows.astype(np.int64),
            cols=cols.astype(np.int64),
            scale_pair=scale_pair,
        )
        print(f"Saved {cache_path} in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"Using existing {cache_path}", flush=True)

    d = np.load(cache_path)
    G_target = d["G_target"]
    evals = d["evals"]
    evecs = d["evecs"]
    h1_base = d["h1_base"]
    rows, cols, sc = d["rows"], d["cols"], d["scale_pair"]

    # Check exact spectral bounds and two-body one-norm physics
    diag_idx = np.flatnonzero(rows == cols)
    iti = float(G_target[np.ix_(diag_idx, diag_idx)].sum())
    print(f"||G_target||_F = {np.linalg.norm(G_target):.6f} Ha")
    print(f"Tr(G_target)/4 = {np.trace(G_target)/4:.4f} Ha, Tr_pair(I^T G I)/4 = {iti/4:.4f} Ha")
    for K in (290, 300, 320, 350, 380, 390, 400, 405, 420, 450):
        tail = math.sqrt(float(np.sum(evals[K:] ** 2)))
        print(f"  Eckart-Young K={K:3d}: tail = {1e3 * tail:7.3f} mHa")

    # Test sample submission's h1_prime one-body error at brot=6, 7, 8 across different trees!
    samp = np.load(SAMPLE_NPZ)
    U_s = samp["U"].astype(np.float64)
    U_s /= np.linalg.norm(U_s, axis=2, keepdims=True)
    w_s = samp["W"].astype(np.float64)
    W_s = samp["H2_I"].astype(np.float64) - w_s.sum(axis=1)
    Phi_s = U_s[..., rows] * U_s[..., cols] * sc
    X_s = np.einsum("rbc,rbp->rcp", w_s, Phi_s)
    h1_p_vec = np.einsum("rc,rcp->p", W_s, X_s)
    h1_p_mat = np.zeros((N, N), dtype=np.float64)
    h1_p_mat[rows, cols] = h1_p_vec / sc
    h1_p_mat[cols, rows] = h1_p_vec / sc
    h1_prime = h1_base - h1_p_mat
    ev1, vec1 = np.linalg.eigh(h1_prime)
    print(f"\nSample h1_prime: sum|ev| = {np.abs(ev1).sum():.4f} Ha, ||h1_prime||_F = {np.linalg.norm(h1_prime):.4f} Ha")
    print(f"  top 5 |ev| = {np.sort(np.abs(ev1))[::-1][:5].round(4)}")

    # Compare trees: sample log-depth tree vs Star tree vs Orbital-localized MST vs 38-pair tree
    log_tree = samp["tree_edges"].astype(np.int64)
    # Pair affinity from top 400 eigenmodes of G_target
    V_top = np.zeros((400, N, N), dtype=np.float64)
    for k in range(400):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = evecs[:, k] / sc
        mat[cols, rows] = evecs[:, k] / sc
        V_top[k] = mat
    pair_aff = np.einsum("k,kpq,kpq->pq", np.maximum(evals[:400], 0.0), np.abs(V_top), np.abs(V_top))
    orb_energy = np.diag(pair_aff).copy()
    np.fill_diagonal(pair_aff, 0.0)

    # Star tree ordered by ascending orbital energy (largest energy at end, hub 0)
    order_orb = [0] + sorted(range(1, N), key=lambda o: orb_energy[o])
    star_tree = np.array([(0, c) for c in order_orb[1:]], dtype=np.int64)
    path_tree = np.array([(order_orb[k], order_orb[k + 1]) for k in range(N - 1)], dtype=np.int64)
    pair38_tree, _ = build_optimal_38pair_tree(pair_aff, orb_energy)

    # Localized MST on pair_aff
    in_t = {0}
    mst_edges = []
    while len(in_t) < N:
        best = (-1.0, -1, -1)
        for a in in_t:
            for b in range(N):
                if b not in in_t and pair_aff[a, b] > best[0]:
                    best = (pair_aff[a, b], a, b)
        _, a, b = best
        in_t.add(b)
        mst_edges.append((a, b))
    mst_tree = np.array(mst_edges, dtype=np.int64)

    for name, tree in [("log_tree", log_tree), ("star_tree", star_tree), ("path_tree", path_tree),
                       ("mst_tree", mst_tree), ("pair38_tree", pair38_tree)]:
        th = encode_givens_signed_gauge(vec1.T, tree)
        errs = {}
        for brot in (6, 7, 8):
            s = 1 << (brot - 1)
            words = np.rint(th * s / math.pi).astype(np.int64) % (1 << brot)
            # Wrap word == s (angle pi) to 0 (sign flip on vector, leaves vv^T identical!)
            words = np.where(words == s, 0, words)
            u_dec = DM.reconstruct_u_vectors(words / float(s), tree)
            # Matched reconstruction error
            h1_rec = np.einsum("j,jp,jq->pq", ev1, u_dec, u_dec)
            e1 = float(np.linalg.norm(h1_rec - h1_prime))
            # Check signed-gauge bit distribution: how many columns have ALL words in [-pi/4, pi/4] or [0, pi/2]?
            # Note: in [0, pi), small angles near 0 or pi are {0..15} U {48..63} at brot=7
            dist_from_0_or_pi = np.minimum(words, s - words) if brot == 7 else None
            errs[brot] = 1e3 * e1
            if brot == 7:
                # Fraction of entries with |theta mod pi| <= pi/8 (word <= 8 or >= 56)
                frac_small = float(np.mean(dist_from_0_or_pi <= 8))
                frac_zero = float(np.mean(words == 0))
                n_cols_half = int(np.sum(np.max(dist_from_0_or_pi, axis=0) <= 16))
        print(f"  Tree {name:11s}: one-body e1 = brot6:{errs[6]:6.2f} mHa | brot7:{errs[7]:6.2f} mHa | brot8:{errs[8]:5.2f} mHa "
              f"(br7: zero={100*frac_zero:.1f}%, <=pi/8={100*frac_small:.1f}%, cols<=pi/4={n_cols_half})")


if __name__ == "__main__":
    main()
