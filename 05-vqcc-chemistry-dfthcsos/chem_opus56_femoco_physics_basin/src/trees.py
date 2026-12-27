# SPDX-License-Identifier: Apache-2.0
"""Givens-tree topologies and their two quantization costs.

Every ordered Givens tree is a full binary splitting tree with the 76 orbitals as leaves.
Rotation k splits a node holding mass m_bk = a_bk^2 of row b. With row stiffness 4 s_b^2:
  naive rounding   E ||dY^T Y + Y^T dY||^2 = D^2/12 * sum_b 4 s_b^2 sum_k m_bk          (linear)
  ideal lattice    exponent = mean over (b, k) of log2(4 s_b^2 m_bk)                    (concave)
The linear cost depends on the average masses only, so Huffman is exactly optimal. The
log cost depends on which orbitals are small together, row by row.
"""
import femoco as f
import guard

import heapq
import json
import sys
import time

import numpy as np

N = f.N
FLOOR = 1e-9  # stiffness below which an angle carries no usable information


# ---- binary tree <-> ordered edges -------------------------------------------------------


class Tree:
    """Full binary tree: nodes 0..75 are leaves, internal nodes have two children."""

    def __init__(self, kids, root):
        self.kids, self.root = kids, root

    def leaves(self, x):
        return [x] if x not in self.kids else self.leaves(self.kids[x][0]) + self.leaves(self.kids[x][1])

    def edges(self):
        rep = {}

        def fill(x):
            if x not in self.kids:
                rep[x] = x
                return x
            a, b = (fill(c) for c in self.kids[x])
            rep[x] = 0 if 0 in (a, b) else a
            return rep[x]

        fill(self.root)
        out, queue = [], [self.root]
        while queue:
            x = queue.pop(0)
            if x in self.kids:
                a, b = self.kids[x]
                if rep[b] == rep[x]:
                    a, b = b, a
                out.append((rep[a], rep[b]))
                queue += [a, b]
        return np.array(out, np.int64)

    @staticmethod
    def from_edges(edges):
        """Undo the ordered rotations last to first."""
        cur, kids, nxt = {v: v for v in range(N)}, {}, N
        for p, c in np.asarray(edges)[::-1]:
            kids[nxt] = [cur[int(p)], cur.pop(int(c))]
            cur[int(p)] = nxt
            nxt += 1
        return Tree(kids, cur[0])


def starter():
    from compare import starter_edges

    return starter_edges()


def chain():
    return np.array([(i, i + 1) for i in range(N - 1)])


def star():
    return np.array([(0, i) for i in range(1, N)])


def heap():
    return np.array([((i - 1) // 2, i) for i in range(1, N)])


def relabel(edges, order):
    """Put orbital order[r] at the position whose split depth has rank r (0 stays the root)."""
    d = f.split_depth(edges)
    slots = [v for v in np.argsort(d, kind="stable") if v != 0]
    orb = [v for v in order if v != 0]
    m = np.zeros(N, int)
    m[slots] = orb
    return m[edges]


def huffman(mass):
    h = [(float(m), i) for i, m in enumerate(mass)]
    heapq.heapify(h)
    kids, nxt = {}, N
    while len(h) > 1:
        a, b = heapq.heappop(h), heapq.heappop(h)
        kids[nxt] = [a[1], b[1]]
        heapq.heappush(h, (a[0] + b[0], nxt))
        nxt += 1
    return Tree(kids, h[0][1]).edges()


def spanning(u, s):
    """Maximum spanning tree on co-amplitude sum_b s_b^2 |u_p u_q|, rooted at 0, heavy subtrees first."""
    x = abs(u) * s[:, None]
    c = x.T @ x
    np.fill_diagonal(c, -1)
    inside, out = {0}, []
    while len(inside) < N:
        i = np.array(sorted(inside))
        j = np.array([v for v in range(N) if v not in inside])
        sub = c[np.ix_(i, j)]
        a, b = np.unravel_index(sub.argmax(), sub.shape)
        out.append((int(i[a]), int(j[b])))
        inside.add(int(j[b]))
    return np.array(out)


# ---- log-mass tree -----------------------------------------------------------------------


def node_cost(m, k):
    """sum_b log2(k_b m_b + FLOOR); m may have leading axes, rows on the last axis."""
    return np.log2(m * k + FLOOR).sum(-1)


def cluster(mass, k):
    """Greedy agglomeration: always merge the pair whose new node has the lowest log cost."""
    m = {i: mass[:, i] for i in range(N)}
    kids, nxt = {}, N
    ids = list(m)
    cost = {}
    for a in range(N):
        block = np.stack([m[b] for b in range(a)]) if a else None
        if a:
            for b, c in enumerate(node_cost(block + m[a], k)):
                cost[(b, a)] = c
    while len(ids) > 1:
        a, b = min(cost, key=cost.get)
        new = m.pop(a) + m.pop(b)
        kids[nxt] = [a, b]
        ids = [i for i in ids if i not in (a, b)]
        cost = {p: c for p, c in cost.items() if a not in p and b not in p}
        if ids:
            for i, c in zip(ids, node_cost(np.stack([m[i] for i in ids]) + new, k)):
                cost[(i, nxt)] = c
        m[nxt] = new
        ids.append(nxt)
        nxt += 1
    return Tree(kids, ids[0])


def regraft(tree, mass, k, sweeps=400, log=None):
    """Steepest-descent subtree prune-and-regraft on the log cost."""
    kids = {a: list(b) for a, b in tree.kids.items()}
    root = tree.root

    def masses():
        m = {}

        def go(x):
            m[x] = mass[:, x] if x not in kids else go(kids[x][0]) + go(kids[x][1])
            return m[x]

        go(root)
        return m

    total = None
    for sweep in range(sweeps):
        m = masses()
        parent = {c: p for p, cs in kids.items() for c in cs}
        cost = {x: float(node_cost(m[x], k)) for x in kids}
        total = sum(cost.values())
        best = (-1e-6, None, None)
        for x in list(parent):
            p = parent[x]
            sib = kids[p][0] if kids[p][1] == x else kids[p][1]
            mx = m[x]
            # Remove x: node p disappears and its ancestors lose mx.
            red, base, y = {}, -cost[p], p
            while y in parent:
                y = parent[y]
                red[y] = m[y] - mx
                base += float(node_cost(red[y].clip(0), k)) - cost[y]
            inside = set()
            stack = [x]
            while stack:
                y = stack.pop()
                inside.add(y)
                stack += kids.get(y, [])
            nodes = [y for y in m if y not in inside and y != p]
            arr = np.stack([red.get(y, m[y]).clip(0) for y in nodes])
            plus = node_cost(arr + mx, k)
            grow = dict(zip(nodes, plus - node_cost(arr, k)))
            put = dict(zip(nodes, plus))
            top = root if root != p else sib
            stack = [(top, 0.0)]
            while stack:
                y, acc = stack.pop()
                val = base + acc + put[y]
                if y != sib and val < best[0]:
                    best = (val, x, y)
                if y in kids:
                    for c in kids[y]:
                        c = sib if c == p else c
                        if c != x:
                            stack.append((c, acc + grow[y]))
        if best[1] is None:
            break
        _, x, z = best
        p = parent[x]
        sib = kids[p][0] if kids[p][1] == x else kids[p][1]
        if p in parent:
            g = parent[p]
            kids[g][kids[g].index(p)] = sib
        else:
            root = sib
        pz = next((a for a, cs in kids.items() if z in cs and a != p), None)
        kids[p] = [z, x]
        if pz is None:
            root = p
        else:
            kids[pz][kids[pz].index(z)] = p
        if log and sweep % 25 == 0:
            log(f"     regraft {sweep} cost/angle {total / mass.shape[0] / (N - 1):.4f}")
    return Tree(kids, root), total


def rate_tree(u, s, starts=("cluster", "starter", "huffman"), log=None):
    """Best log-mass tree from several starts."""
    mass, k = u**2, 4.0 * s**2
    init = dict(cluster=lambda: cluster(mass, k), starter=lambda: Tree.from_edges(starter()),
                huffman=lambda: Tree.from_edges(huffman((s[:, None] ** 2 * mass).sum(0))))
    best = None
    for name in starts:
        t, c = regraft(init[name](), mass, k, log=log)
        if log:
            log(f"   start {name}: mean log2 stiffness {c / mass.shape[0] / (N - 1):.4f}")
        if best is None or c < best[1]:
            best = (t, c)
    return best[0].edges()


def costs(u, s, edges):
    a2 = f.amplitudes(u, edges) ** 2
    k = 4.0 * s**2
    return dict(naive=float((a2 * k[:, None]).sum()), log=float(np.log2(a2 * k[:, None] + FLOOR).mean()),
                depth=float((s**2 @ a2.sum(1)) / (s**2).sum()))


def rows_of(name):
    """Unit rows and sensitivities of a continuous solution in work/."""
    import gn

    z = np.load(guard.WORK / f"cont-{name}.npz")
    u = gn.kern.frames(z["theta"], z["edges"], False)[0]
    R, B, C = z["w"].shape
    y = f.make_y(u.reshape(R, B, N), z["w"])
    s = np.concatenate([np.linalg.norm(z["w"][r] @ y[r * C : (r + 1) * C], axis=1) for r in range(R)])
    return u, s, z


def family(u, s):
    """All named competitor trees for one solution (the data-driven ones use that solution)."""
    mass = (s[:, None] ** 2 * u**2).sum(0)
    heavy = np.argsort(-mass)
    out = dict(starter=starter(), chain=chain(), star=star(), heap=heap(), starter_by_mass=relabel(starter(), heavy),
               star_light_last=np.array([(0, v) for v in heavy if v != 0]), max_spanning=spanning(u, s), huffman=huffman(mass),
               guarded=np.load(f.TABLES["guarded"])["tree_edges"], hub43=np.load(f.TABLES["cold43"])["tree_edges"])
    return out


if __name__ == "__main__":
    res = {}
    fams = {}
    names = sys.argv[1:]
    data = {n: rows_of(n) for n in names}
    for n in names:
        u, s, _ = data[n]
        t0 = time.time()
        fams[n] = family(u, s)
        fams[n]["rate"] = rate_tree(u, s, log=lambda x: print(x, flush=True))
        print(n, "rate tree built in", round(time.time() - t0, 1), "s", flush=True)
        np.save(guard.WORK / f"tree-rate-{n}.npy", fams[n]["rate"])
    for n in names:
        u, s, _ = data[n]
        res[n] = {}
        base = costs(u, s, starter())
        for src in names:
            for label, e in fams[src].items():
                if src != n and label not in ("rate", "huffman"):
                    continue
                key = label if src == n else f"{label}[{src}]"
                c = costs(u, s, e)
                c["naive_amplitude_vs_starter"] = (c["naive"] / base["naive"]) ** 0.5
                c["ideal_amplitude_vs_starter"] = 2 ** ((c["log"] - base["log"]) / 2)
                res[n][key] = c
        print(f"\n{n}: tree                 depth   naive mHa ratio   mean log2   ideal mHa ratio")
        for key, c in sorted(res[n].items(), key=lambda t: t[1]["log"]):
            print(f"  {key:24s} {c['depth']:7.3f} {c['naive_amplitude_vs_starter']:12.4f} {c['log']:14.4f} {c['ideal_amplitude_vs_starter']:12.4f}")
    (guard.WORK / "trees.json").write_text(json.dumps(res, indent=2))
