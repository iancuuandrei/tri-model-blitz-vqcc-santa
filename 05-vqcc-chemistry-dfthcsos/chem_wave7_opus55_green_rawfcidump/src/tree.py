# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Givens-tree design: choose the (75, 2) tree (rooted at orbital 0) for a continuous table.

Cost of a tree = importance-weighted Frobenius damage of the rank-one projectors after
nearest 7-bit rounding of the exact tree angles of every vector:
    cost = sum_v s_v || q(u_v) q(u_v)^T - u_v u_v^T ||_F^2,   s_v = sum_c w_vc^2
Deterministic simulated annealing (numpy Generator seeded) over parent/child-order moves.
"""
from __future__ import annotations

import numpy as np

from common import N
from core import encode, decode_np, theta_to_words, words_to_theta


def edges_from_parent(parent: np.ndarray, order: dict) -> np.ndarray:
    """BFS from root 0, children in the given order -> (75, 2) edge list."""
    out = []
    queue = [0]
    while queue:
        p = queue.pop(0)
        for c in order[p]:
            out.append((p, c))
            queue.append(c)
    assert len(out) == N - 1
    return np.asarray(out, dtype=np.int64)


def proj_damage(u: np.ndarray, edges: np.ndarray, s: np.ndarray, brot: int = 7) -> float:
    th = encode(u, edges)
    q = decode_np(words_to_theta(theta_to_words(th, brot), brot), edges)
    # ||qq^T - uu^T||^2 = 2 - 2 (q.u)^2 for unit vectors
    d = 2.0 - 2.0 * np.einsum("vi,vi->v", q, u) ** 2
    return float(np.dot(s, d))


def initial_tree(u: np.ndarray, s: np.ndarray):
    """Maximum spanning tree (Prim from root 0) on the weighted co-occurrence of orbitals."""
    m = u * u
    S = (m * s[:, None]).T @ m
    np.fill_diagonal(S, -np.inf)
    parent = -np.ones(N, dtype=np.int64)
    in_tree = np.zeros(N, dtype=bool)
    in_tree[0] = True
    best = S[0].copy()
    best_from = np.zeros(N, dtype=np.int64)
    order = {k: [] for k in range(N)}
    for _ in range(N - 1):
        cand = np.where(~in_tree, best, -np.inf)
        k = int(np.argmax(cand))
        parent[k] = best_from[k]
        order[int(best_from[k])].append(k)
        in_tree[k] = True
        upd = (~in_tree) & (S[k] > best)
        best[upd] = S[k][upd]
        best_from[upd] = k
    return parent, order


def subtree(order, k):
    out = [k]
    i = 0
    while i < len(out):
        out.extend(order[out[i]])
        i += 1
    return set(out)


def anneal_tree(u: np.ndarray, s: np.ndarray, iters: int = 4000, seed: int = 7, T0: float = None,
                log=print, brot: int = 7):
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    parent, order = initial_tree(u, s)
    edges = edges_from_parent(parent, order)
    cur = proj_damage(u, edges, s, brot)
    best = (cur, parent.copy(), {k: list(v) for k, v in order.items()})
    T = T0 if T0 is not None else 0.02 * cur
    log(f"[tree] initial MST cost {cur:.6f}")
    for it in range(iters):
        temp = T * (1.0 - it / iters) + 1e-12
        newp = parent.copy()
        newo = {k: list(v) for k, v in order.items()}
        r = rng.random()
        if r < 0.6:
            k = int(rng.integers(1, N))
            sub = subtree(newo, k)
            cands = [x for x in range(N) if x not in sub]
            q = int(cands[rng.integers(len(cands))])
            newo[int(newp[k])].remove(k)
            pos = int(rng.integers(len(newo[q]) + 1))
            newo[q].insert(pos, k)
            newp[k] = q
        else:
            ps = [x for x in range(N) if len(newo[x]) >= 2]
            if not ps:
                continue
            q = ps[rng.integers(len(ps))]
            i, j = rng.choice(len(newo[q]), 2, replace=False)
            newo[q][i], newo[q][j] = newo[q][j], newo[q][i]
        e = edges_from_parent(newp, newo)
        c = proj_damage(u, e, s, brot)
        if c < cur or rng.random() < np.exp(-(c - cur) / temp):
            parent, order, cur = newp, newo, c
            if c < best[0]:
                best = (c, newp.copy(), {k: list(v) for k, v in newo.items()})
        if (it + 1) % 500 == 0:
            log(f"[tree] it {it+1} cur {cur:.6f} best {best[0]:.6f}")
    c, parent, order = best
    return edges_from_parent(parent, order), c


def binomial_edges(perm):
    """Log-depth (binomial) tree on a permutation of the orbitals, root perm[0] = 0:
    node at position a gets children at positions a + 2^k (2^k > a), edges listed by span."""
    perm = np.asarray(perm)
    assert perm[0] == 0
    return np.array([(perm[a], perm[a + s]) for s in (1, 2, 4, 8, 16, 32, 64)
                     for a in range(min(s, N - s))], dtype=np.int64)


def anneal_perm(u, s, iters=4000, seed=11, log=print, brot=7, u1=None, beta=0.0):
    """Simulated annealing over orbital permutations of the binomial tree (orbital 0 stays the
    root).  Cost: importance-weighted projector damage of nearest rounding (two-body rows) plus
    beta * the same for one-body rows u1 (if given)."""
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)

    def cost(perm):
        e = binomial_edges(perm)
        c = proj_damage(u, e, s, brot)
        if u1 is not None and beta > 0:
            c += beta * proj_damage(u1, e, np.ones(len(u1)), brot)
        return c

    # start: orbitals ordered by co-occurrence (Prim order of the MST)
    parent, order = initial_tree(u, s)
    seq = [0]
    i = 0
    while i < len(seq):
        seq.extend(order[seq[i]])
        i += 1
    perm = np.array(seq)
    cur = cost(perm)
    best = (cur, perm.copy())
    T0 = 0.02 * cur
    log(f"[perm] start cost {cur:.6f}")
    for it in range(iters):
        temp = T0 * (1 - it / iters) + 1e-12
        a, b = rng.integers(1, N, 2)
        if a == b:
            continue
        cand = perm.copy()
        cand[a], cand[b] = cand[b], cand[a]
        c = cost(cand)
        if c < cur or rng.random() < np.exp(-(c - cur) / temp):
            perm, cur = cand, c
            if c < best[0]:
                best = (c, cand.copy())
        if (it + 1) % 1000 == 0:
            log(f"[perm] it {it+1} cur {cur:.6f} best {best[0]:.6f}")
    return binomial_edges(best[1]), best[0], best[1]
