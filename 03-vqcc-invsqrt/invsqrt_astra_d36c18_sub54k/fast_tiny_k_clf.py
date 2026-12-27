"""fast_tiny_k_clf.py — 2-second exact search for <= 6-AND classifiers on x=1..255 using full-wire GF(2) affine leaves!
Key idea: on 255 rows with 26..32 columns, any subset of <= 30 rows is ALMOST ALWAYS GF(2)-affine (0 ANDs!!)!
So a depth-3 Shannon tree (splitting 255 -> 128 -> 64 -> 32 -> 16 rows) has ONLY 2..7 ANDs TOTAL!!
"""
from __future__ import annotations

import json, sys, time
import numpy as np
from compare_q35_champions import norm_root_m
from synth_bool import BoolNet, BoolNode, solve_gf2_affine
from verify_ho_undo_3m import eval_2zone_ho_h4_local

sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def gf2_rank_ok(X: np.ndarray, y: np.ndarray) -> bool:
    return solve_gf2_affine(X, y) is not None


def synth_full_affine_tree(X: np.ndarray, y: np.ndarray, names: list[str], max_nodes: int = 12):
    """Build a TINY depth-<=4 decision-XOR tree with GF(2)-affine leaves over ALL columns of X!
    Every internal split is `x_i & (diff_expr)`:
      - When `len(sub_y) <= M - 2` (<= 24..30 rows!), GF(2) affine is almost ALWAYS exact (0 ANDs!)!
      - Even better: we can split on ANY single variable `x_i` OR XOR of two variables `(x_i ^ x_j)`
        that maximizes the chance of an affine child (or minimizes the non-affine residual size)!
    Returns a standard `BoolNet` (over the subset of columns actually used!) AND reports exact AND count + max ESOP degree!
    """
    N, M = X.shape
    # Quick exact check: 0 ANDs?
    aff = solve_gf2_affine(X, y)
    if aff is not None:
        c0, cols = aff
        return BoolNet(k=len(cols), nodes=[], out_const=c0, out_lin=tuple(range(len(cols)))), [names[i] for i in cols]

    # Build a flat XOR of `(cube of <=3 vars) & affine(X)`!
    # Wait: even simpler! Recursive Shannon split on balanced/pure variables with FULL-X affine base case!
    # Each leaf is an affine form (c, cols) on X; each split on var i computes:
    #   f = f0 ^ (x_i & (f0 ^ f1))!
    # Notice: if f0 is affine on m0 and we extend f0 to ALL rows, then on m1 we only need to synthesize
    # `diff = y ^ f0` on m1! And if `diff` on m1 is affine -> ONLY 1 AND TOTAL!!
    nodes: list[BoolNode] = []

    def eval_net_expr(c_e: int, l_e: tuple[int, ...], sub_X: np.ndarray) -> np.ndarray:
        nr = sub_X.shape[0]
        vals = [sub_X[:, j] for j in range(M)]
        for nd in nodes:
            a = np.full(nr, nd.const_a, dtype=np.uint8)
            for j in nd.lin_a: a ^= vals[j]
            b = np.full(nr, nd.const_b, dtype=np.uint8)
            for j in nd.lin_b: b ^= vals[j]
            vals.append(a & b)
        out = np.full(nr, c_e, dtype=np.uint8)
        for j in l_e: out ^= vals[j]
        return out

    def rec(mask: np.ndarray, target_y: np.ndarray, used: set[int]) -> tuple[int, tuple[int, ...]]:
        sub_X = X[mask]; sub_y = target_y[mask]
        if len(sub_y) == 0:
            return 0, ()
        aff = solve_gf2_affine(sub_X, sub_y)
        if aff is not None:
            return aff[0], tuple(aff[1])

        # 1. Check if ANY single var gives BOTH sides affine (1 AND!) or ONE side affine!
        best_i = -1
        best_sc = (10**9, 10**9)
        for i in range(M):
            if i in used: continue
            m0 = mask & (X[:, i] == 0); m1 = mask & (X[:, i] == 1)
            n0 = int(np.sum(m0)); n1 = int(np.sum(m1))
            if n0 == 0 or n1 == 0: continue
            a0 = solve_gf2_affine(X[m0], target_y[m0])
            a1 = solve_gf2_affine(X[m1], target_y[m1])
            if a0 is not None and a1 is not None:
                best_i = i; best_sc = (0, 0); break
            if a0 is not None:
                sc = (1, n1)
                if sc < best_sc: best_sc = sc; best_i = i
            elif a1 is not None:
                sc = (1, n0)
                if sc < best_sc: best_sc = sc; best_i = i
            else:
                # Prefer splitting into smaller chunks (balanced) OR isolating all-1 / all-0!
                s0 = int(np.sum(target_y[m0])); s1 = int(np.sum(target_y[m1]))
                sc = (2, max(n0, n1) + min(s0, n0 - s0) + min(s1, n1 - s1))
                if sc < best_sc: best_sc = sc; best_i = i

        assert best_i >= 0
        m0 = mask & (X[:, best_i] == 0); m1 = mask & (X[:, best_i] == 1)
        # Put the AFFINE (or smaller!) side on m0 (flip var if m1 is affine and m0 isn't!)
        a0 = solve_gf2_affine(X[m0], target_y[m0])
        a1 = solve_gf2_affine(X[m1], target_y[m1])
        flip_i = (a0 is None and a1 is not None) or (a0 is None and a1 is None and int(np.sum(m0)) > int(np.sum(m1)))
        if flip_i:
            m_base, m_rem = m1, m0
            const_var = 1  # ~x_i fires on m0!
        else:
            m_base, m_rem = m0, m1
            const_var = 0  # x_i fires on m1!

        c0, l0 = rec(m_base, target_y, used | {best_i})
        f0_rem = eval_net_expr(c0, l0, X[m_rem])
        diff = target_y.copy()
        diff[m_rem] = target_y[m_rem] ^ f0_rem
        if not np.any(diff[m_rem]):
            return c0, l0
        cd, ld = rec(m_rem, diff, used | {best_i})
        if cd == 0 and len(ld) == 0:
            return c0, l0
        if cd == 1 and len(ld) == 0:
            nl = list(l0)
            if best_i in nl: nl.remove(best_i)
            else: nl.append(best_i)
            return c0 ^ const_var, tuple(sorted(nl))
        nid = M + len(nodes)
        nodes.append(BoolNode(const_var, (best_i,), cd, tuple(sorted(set(ld)))))
        return c0, tuple(sorted(list(l0) + [nid]))

    oc, ol = rec(np.ones(N, dtype=bool), y, set())
    # Compact used input variables!
    used_in = set()
    for nd in nodes:
        for j in nd.lin_a + nd.lin_b:
            if j < M: used_in.add(j)
    for j in ol:
        if j < M: used_in.add(j)
    used_list = sorted(used_in)
    remap = {old: new for new, old in enumerate(used_list)}
    k_new = len(used_list)
    new_nodes = []
    for nd in nodes:
        la = tuple(sorted(remap[j] if j < M else (j - M + k_new) for j in nd.lin_a))
        lb = tuple(sorted(remap[j] if j < M else (j - M + k_new) for j in nd.lin_b))
        new_nodes.append(BoolNode(nd.const_a, la, nd.const_b, lb))
    new_ol = tuple(sorted(remap[j] if j < M else (j - M + k_new) for j in ol))
    net = BoolNet(k=k_new, nodes=new_nodes, out_const=oc, out_lin=new_ol)
    X_sub = X[:, used_list]
    assert np.array_equal(net.eval(X_sub), y), "Mismatch!"
    return net, [names[j] for j in used_list]


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, 256, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.uint8)
    f9 = ((k == 9) | (k == 10)).astype(np.uint8)
    c8 = (k >= 8).astype(np.uint8)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D2 = (1 - s1[1]) << 17
    for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
    D2_f = imodel._wrap(D2 + (s1[18] ^ f8.astype(np.int64)), 18)
    z2, _ = imodel.div2(Q, D2_f, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4_local(P19, off=0, za_shift=2)
    N20_f = imodel._wrap(raw_N ^ f9.astype(np.int64), 20)
    y_m, V_rem = imodel.main_div(Q, N20_f, tail=7, top=18)

    from synth_bool import bool_net_to_esop
    out = {}
    cases = [
        ("f8_div2", np.column_stack([(v7 >> i) & 1 for i in range(7)] + [f9] + [(D2_f >> i) & 1 for i in range(18)]).astype(np.uint8),
         [f"v{i}" for i in range(7)] + ["f9"] + [f"d2_{i}" for i in range(18)], f8),
        ("f9_ho", np.column_stack([(v7 >> i) & 1 for i in range(7)] + [(N20_f >> i) & 1 for i in range(20)]).astype(np.uint8),
         [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)], f9),
        ("f8_end", np.column_stack([(v7 >> i) & 1 for i in range(5)] + [y_m[j] for j in range(3, 28)] + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]).astype(np.uint8),
         [f"v{i}" for i in range(5)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"], f8),
        ("f9_end", np.column_stack([(v7 >> i) & 1 for i in range(4)] + [y_m[j] for j in range(3, 28)] + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]).astype(np.uint8),
         [f"v{i}" for i in range(4)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"], f9),
    ]
    for cname, Xc, nms, tgt in cases:
        net, unms = synth_full_affine_tree(Xc, tgt, nms)
        cubes = bool_net_to_esop(net)
        maxdeg = max((len(c) for c in cubes), default=0)
        print(f"  {cname:10s}: {len(net.nodes):2d} ANDs! (k={net.k}, cubes={len(cubes):2d}, maxdeg={maxdeg})", flush=True)
        out[cname] = {
            "k": net.k, "in_names": unms,
            "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
            "out_const": net.out_const, "out_lin": list(net.out_lin),
        }
    with open("k_classifiers.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved ultra-tiny k_classifiers.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
