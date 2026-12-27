# SPDX-License-Identifier: Apache-2.0
"""Structural statistics of quantized tables: tree, localization, weights, sensitivity, one-body."""
import femoco as f
import gn
import guard

import json
import sys

import numpy as np

STARTER = guard.ROOT.parents[1] / "data" / "official" / "sample_submission" / "dfthcsos" / "submission.npz"


def starter_edges():
    return np.load(STARTER)["tree_edges"]


def huffman_cost(p):
    """Expected split depth of the Huffman tree on masses p (the exact minimum of sum p_v depth_v)."""
    import heapq

    h = list(map(float, p))
    heapq.heapify(h)
    total = 0.0
    while len(h) > 1:
        x = heapq.heappop(h) + heapq.heappop(h)
        total += x
        heapq.heappush(h, x)
    return total


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def tree_stats(edges):
    d = f.split_depth(edges)
    rooted = {0: 0}
    for a, b in edges:
        rooted[int(b)] = rooted[int(a)] + 1
    deg = np.bincount(np.ravel(edges), minlength=f.N)
    return dict(split_min=int(d.min()), split_mean=float(d.mean()), split_max=int(d.max()), rooted_max=max(rooted.values()),
                rooted_mean=float(np.mean(list(rooted.values()))), leaves=int((deg == 1).sum()), degree_max=int(deg.max()))


def stats(name, tab, ref):
    R, B, C = tab["shape"]
    u, w, W, e = tab["u"].reshape(-1, f.N), tab["w"], tab["W"], tab["edges"]
    prob = gn.Problem(ref, e)
    th = f.angles_of(u, e)
    val, _ = prob.value(th, w, grad=True)
    diag, s, a = prob.diagonal()
    p = u**2
    s2 = s**2
    pbar = (s2[:, None] * p).sum(0) / s2.sum()
    out = dict(shape=[R, B, C], tree=tree_stats(e), same_tree_as_starter=bool(np.array_equal(e, starter_edges())))
    # Localization
    part = 1 / (p**2).sum(1)
    out["participation"] = dict(median=float(np.median(part)), mean=float(part.mean()), s2_weighted=float((part * s2).sum() / s2.sum()))
    out["row_entropy_bits"] = dict(mean=float(np.mean([entropy(x) for x in p])), s2_weighted=float(sum(entropy(x) * y for x, y in zip(p, s2)) / s2.sum()))
    # Tree quality on this table's own rows
    depth = f.split_depth(e)
    out["split_depth_weighted"] = float(pbar @ depth)
    out["split_depth_starter"] = float(pbar @ f.split_depth(starter_edges()))
    out["split_depth_huffman_optimum"] = huffman_cost(pbar)
    out["entropy_lower_bound"] = entropy(pbar)
    # Sensitivity
    srt = np.sort(s2)[::-1]
    out["sensitivity"] = dict(sum_s2=float(s2.sum()), sum_s=float(s.sum()), max_s=float(s.max()), share_top_1pct=float(srt[: len(srt) // 100].sum() / srt.sum()),
                              share_top_10pct=float(srt[: len(srt) // 10].sum() / srt.sum()), median_s=float(np.median(s)), trace_H=float(diag.sum()))
    out["log2_mean_stiffness"] = float(np.mean(np.log2(diag + 1e-12)))
    # Weights
    yy = f.make_y(tab["u"], w)
    g = np.array([np.linalg.eigvalsh(yy[r * C : (r + 1) * C] @ yy[r * C : (r + 1) * C].T)[::-1] for r in range(R)])
    out["weights"] = dict(l1=float(abs(w).sum()), l2=float(np.linalg.norm(w)), negative_fraction=float((w < 0).mean()),
                          negative_l1_share=float(-w[w < 0].sum() / abs(w).sum()), near_zero_fraction=float((abs(w) < 1e-3 * abs(w).max()).mean()),
                          trace_over_l1=float(w.sum() / abs(w).sum()))
    out["copies"] = dict(group_norm=[round(float(x), 4) for x in g.sum(1)], effective_rank=[round(float(x.sum() ** 2 / (x**2).sum()), 2) for x in g],
                         smallest_copy_norm=[round(float(np.sqrt(x[-1])), 5) for x in g], copies_above_10mHa=[int((x > 0.01).sum()) for x in g])
    # Word usage
    words = tab["words"][f.N :]
    live = a > 0.02
    out["angles"] = dict(dead_fraction=float((a < 1e-9).mean()), below_2pct_amplitude=float((~live).mean()), axis_aligned_live=float(np.isin(words[live] % 32, [0]).mean()),
                         zero_words=float((words == 0).mean()), entering_amplitude_mean=float(a.mean()))
    # One body
    h = f.one_body(ref, yy, W)
    ev = np.linalg.eigvalsh(h)
    out["one_body"] = dict(lambda_h1=float(abs(ev).sum()), h_fro=float(np.linalg.norm(h)), negative=int((ev < 0).sum()), min_abs=float(abs(ev).min()),
                           offsets_l2=float(np.linalg.norm(W)), base_fro=float(np.linalg.norm(ref.base)))
    m = f.metrics(ref, tab["u"], w, W, tab["one"])
    out["metrics"] = m
    return out


if __name__ == "__main__":
    ref = f.Ref()
    path = guard.WORK / "compare.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name in sys.argv[1:]:
        res[name] = stats(name, f.load_table(f.TABLES[name]), ref)
        print("==", name)
        for k, v in res[name].items():
            print("  ", k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else v)
        sys.stdout.flush()
    path.write_text(json.dumps(res, indent=2))
