"""synth_k_classifiers.py — Synthesize exact 0-error 255-row Boolean classifiers (active ONLY when s3 == 7, i.e. x = 1..255!):
  1. `f8_div2`: recover f8 = [k in {8,9}] at DIV2_UNDO from (v7[0..6], f9, D_div2[0..17])!
  2. `f9_ho`  : recover f9 = [k in {9,10}] at HO_UNDO from (v7[0..6], N20[0..19])!
  3. `f8_end` : recover f8 = [k in {8,9}] at END from (v7[0..4], y[3..27], rem[0..1])!
  4. `f9_end` : recover f9 = [k in {9,10}] at END from (v7[0..4], y[3..27], rem[0..1], f8)!
Saves exact JSON `k_classifiers.json`!
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import numpy as np

from compare_q35_champions import norm_root_m
from synth_bool import BoolNet, _synth_shannon_esop
from verify_ho_undo_3m import eval_2zone_ho_h4_local

sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def net_to_dict(net: BoolNet, in_names):
    return {
        "k": net.k,
        "in_names": list(in_names),
        "nodes": [
            {"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)}
            for nd in net.nodes
        ],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def find_tiny_classifier(cols: list[np.ndarray], names: list[str], target: np.ndarray, max_k: int = 8):
    """Find minimum-AND exact Boolean classifier on 255 rows using greedy feature selection + exhaustive small-k search."""
    N = len(target)
    M = len(cols)
    # 1. Try exhaustive k = 1..3 first
    for kk in range(1, min(4, M + 1)):
        best = None
        for comb in itertools.combinations(range(M), kk):
            keys = np.zeros(N, dtype=np.int64)
            for b, ci in enumerate(comb):
                keys |= cols[ci] << b
            order = np.argsort(keys, kind="mergesort")
            ks = keys[order]; ts = target[order]
            same = (ks[1:] == ks[:-1])
            if np.any(same & (ts[1:] != ts[:-1])):
                continue
            u = np.concatenate(([0], np.nonzero(~same)[0] + 1))
            X_u = np.column_stack([cols[ci][order[u]] for ci in comb]).astype(np.uint8)
            net = _synth_shannon_esop(X_u, ts[u].astype(np.uint8))
            if best is None or len(net.nodes) < best[0]:
                best = (len(net.nodes), [names[ci] for ci in comb], net)
                if best[0] <= 2:
                    return best
        if best is not None:
            return best

    # 2. Check GF(2) affine on ALL cols first! (0 Toffolis if affine!!)
    from synth_bool import solve_gf2_affine
    X_all = np.column_stack(cols).astype(np.uint8)
    aff = solve_gf2_affine(X_all, target.astype(np.uint8))
    if aff is not None:
        c0, idxs = aff
        net = BoolNet(k=len(idxs), nodes=[], out_const=c0, out_lin=tuple(range(len(idxs))))
        return (0, [names[i] for i in idxs], net)

    # 3. Greedy conflict-minimization to find small separating subsets (size 4..max_k), plus multi-start!
    best = None
    # Score every single feature by number of conflicting pairs left, then try top-15 in combinations of size 4, 5, 6!
    def conflicts(feat_list):
        keys = np.zeros(N, dtype=np.int64)
        for b, ci in enumerate(feat_list):
            keys |= cols[ci] << b
        order = np.argsort(keys, kind="mergesort")
        ks = keys[order]; ts = target[order]
        # Count groups that have BOTH 0 and 1
        splits = np.concatenate(([0], np.nonzero(ks[1:] != ks[:-1])[0] + 1, [N]))
        c = 0
        for a, b_idx in zip(splits[:-1], splits[1:]):
            if b_idx - a > 1:
                s = int(np.sum(ts[a:b_idx]))
                if 0 < s < (b_idx - a):
                    c += s * (b_idx - a - s)
        return c

    # Multi-start greedy from every starting feature (plus forced XOR-partner seed if present)!
    seen_sets = set()
    for start in range(M):
        chosen = [start]
        while len(chosen) < max_k:
            c_cur = conflicts(chosen)
            if c_cur == 0:
                break
            best_f = -1; best_c = c_cur + 1
            for f in range(M):
                if f in chosen: continue
                cf = conflicts(chosen + [f])
                if cf < best_c:
                    best_c = cf; best_f = f
            if best_f < 0:
                break
            chosen.append(best_f)
            if best_c == c_cur and len(chosen) >= 12:
                break
        if conflicts(chosen) == 0:
            # Prune redundant features!
            pruned = list(chosen)
            for f in list(pruned):
                cand = [x for x in pruned if x != f]
                if cand and conflicts(cand) == 0:
                    pruned = cand
            key_s = tuple(sorted(pruned))
            if key_s in seen_sets:
                continue
            seen_sets.add(key_s)
            X_u = np.column_stack([cols[ci] for ci in key_s]).astype(np.uint8)
            # Deduplicate X_u
            keys = np.zeros(N, dtype=np.int64)
            for b, ci in enumerate(key_s): keys |= cols[ci] << b
            _, u = np.unique(keys, return_index=True)
            net = _synth_shannon_esop(X_u[u], target[u].astype(np.uint8))
            cand_res = (len(net.nodes), [names[ci] for ci in key_s], net)
            if best is None or cand_res[0] < best[0]:
                best = cand_res
    assert best is not None, "Failed to find separating classifier!"
    return best


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, 256, dtype=np.int64)  # ALL 255 inputs where s3 == 7 (k in {7, 8, 9, 10})!
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2_folded = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)

    z2, _ = imodel.div2(Q, D_div2_folded, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4_local(P19, off=0, za_shift=2)
    N20_folded = imodel._wrap(raw_N ^ f9, 20)
    y_m, V_rem = imodel.main_div(Q, N20_folded, tail=7, top=18)

    out = {}

    # 1. f8 at DIV2_UNDO from (v7[0..6], f9, D_div2_folded[0..17])
    cols1 = [(v7 >> i) & 1 for i in range(7)] + [f9] + [(D_div2_folded >> i) & 1 for i in range(18)]
    names1 = [f"v{i}" for i in range(7)] + ["f9"] + [f"d2_{i}" for i in range(18)]
    r1 = find_tiny_classifier(cols1, names1, f8, max_k=14)
    print(f"f8_div2 : {r1[0]:2d} Tof on {r1[1]}", flush=True)
    out["f8_div2"] = net_to_dict(r1[2], r1[1])

    # 2. f9 at HO_UNDO from (v7[0..6], N20_folded[0..19])
    cols2 = [(v7 >> i) & 1 for i in range(7)] + [(N20_folded >> i) & 1 for i in range(20)]
    names2 = [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)]
    r2 = find_tiny_classifier(cols2, names2, f9, max_k=14)
    print(f"f9_ho   : {r2[0]:2d} Tof on {r2[1]}", flush=True)
    out["f9_ho"] = net_to_dict(r2[2], r2[1])

    # 3. f8 at END from (v7[0..4], y[3..27], rem[0..1])
    # Note: after emit_end_y35_fwd, v7[5] (q20) is clean |0> and v7[6] (q21) holds y[5], so v7[0..4] are live!
    cols3 = (
        [(v7 >> i) & 1 for i in range(5)]
        + [y_m[j] for j in range(3, 28)]
        + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]
    )
    names3 = [f"v{i}" for i in range(5)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"]
    r3 = find_tiny_classifier(cols3, names3, f8, max_k=14)
    print(f"f8_end  : {r3[0]:2d} Tof on {r3[1]}", flush=True)
    out["f8_end"] = net_to_dict(r3[2], r3[1])

    # 4. f9 at END from (v7[0..4], y[3..27], rem[0..1]) (independent of f8, or also check with f8!)
    r4 = find_tiny_classifier(cols3, names3, f9, max_k=14)
    print(f"f9_end  : {r4[0]:2d} Tof on {r4[1]}", flush=True)
    out["f9_end"] = net_to_dict(r4[2], r4[1])

    with open("k_classifiers.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved k_classifiers.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
