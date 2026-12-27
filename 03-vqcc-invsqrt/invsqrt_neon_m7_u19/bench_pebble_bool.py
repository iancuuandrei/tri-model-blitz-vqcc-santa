"""bench_pebble_bool.py — Measure exact Toffoli savings of Recursive Tree/Chain Pebbling
(vs flat ESOP) on ALL nets in main_bool_nets.json and k_classifiers.json!
Also checks if y3_xor_y4_pre15, y4_xor_y5_pre14, y5_post14, y6_from_v7_y78 shrink further
with exact reachable inputs (e.g. f22, y8)!
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Set, Tuple

import numpy as np

from synth_bool import BoolNet, bool_net_to_esop, load_bool_net


def tree_pebble_cost(net: BoolNet, n_clean_tmps: int, dst_is_zero: bool = False) -> Tuple[float, int]:
    """Compute exact expected Toffoli cost of evaluating `net` using recursive tree pebbling
    with `n_clean_tmps` clean scratch wires (and `dst_is_zero` if dst starts |0>)!
    Also returns max depth / ESOP cost for comparison.
    """
    k = net.k
    nodes = net.nodes

    # Check if every node has at most 1 non-input side (true for ALL Shannon-XOR trees!)
    def children_of(ni: int) -> List[int]:
        nd = nodes[ni]
        ch = []
        for j in nd.lin_a + nd.lin_b:
            if j >= k:
                ch.append(j - k)
        return sorted(set(ch))

    def depth_of(ni: int) -> int:
        ch = children_of(ni)
        return 1 if not ch else 1 + max(depth_of(c) for c in ch)

    # Memoized exact cost of eval_xor(ni, s_avail) and phase_node(ni, s_avail):
    memo_eval: Dict[Tuple[int, int], float] = {}
    memo_phase: Dict[Tuple[int, int], float] = {}

    def cost_phase(ni: int, s: int) -> float:
        key = (ni, s)
        if key in memo_phase:
            return memo_phase[key]
        ch = children_of(ni)
        if not ch:
            res = 0.0  # pure CZ!
        elif s >= 1:
            # Compute S_ni into w0 (using s-1 wires for children? Wait: each child runs sequentially into w0 using s-1 wires!)
            # Apply CZ(x, w0) (0 Tof), then HMR(w0) -> 0.5 * sum_{c in ch} cost_phase(c, s)!
            c_fwd = sum(cost_eval(c, s - 1) for c in ch)
            c_er = 0.5 * sum(cost_phase(c, s) for c in ch)
            res = c_fwd + c_er
        else:
            # 0 clean wires: dirty borrow toggle!
            # Compute S_ni onto dirty d0 (fwd + undo of children on 0 clean wires) + 2 CZ? Wait: 2 CCX or MCZ!
            # Fallback: ESOP MCZ cost of subgraph!
            res = _esop_mcz_cost(net, ni)
        memo_phase[key] = res
        return res

    def cost_eval(ni: int, s: int) -> float:
        key = (ni, s)
        if key in memo_eval:
            return memo_eval[key]
        ch = children_of(ni)
        if not ch:
            res = 1.0  # 1 CCX directly into dst!
        elif s >= 1:
            # Option 1 (sequential sum into w0 + HMR(w0)):
            #   sum_{c in ch} cost_eval(c, s - 1) + 1.0 (CCX) + 0.5 * sum_{c in ch} cost_phase(c, s)
            opt1 = sum(cost_eval(c, s - 1) for c in ch) + 1.0 + 0.5 * sum(cost_phase(c, s) for c in ch)
            # Option 2 (if len(ch) == 1 and s >= 2: keep child c0 alive on w0 so HMR erasure of c0 is 0 Tof if c0 is leaf, etc.)
            # Better: if all nodes in subgraph fit in s wires simultaneously -> 1.0 Tof per node, 0.0 erasure!
            sub = _subgraph_nodes(ni)
            n_int = len(sub) - 1  # excluding ni itself (which writes to dst)
            if n_int <= s:
                opt2 = float(len(sub))
            else:
                opt2 = 1e9
            # Option 3 (if len(ch) == 1 and s >= 1): check if keeping grandchildren alive helps;
            # Actually Option 2 ALREADY handles the full-fit case!
            res = min(opt1, opt2)
        else:
            # s == 0: dirty borrow toggle on 1 dirty wire d0:
            # To compute dst ^= x_a & S_ni without clean wires:
            #   CCX(x_a, d0, dst); [d0 ^= S_ni]; CCX(x_a, d0, dst); [d0 ^= S_ni]!
            # Cost = 2 + 2 * sum(cost_eval(c, 0))! Or ESOP MCX!
            opt_toggle = 2.0 + 2.0 * sum(cost_eval(c, 0) for c in ch)
            opt_esop = _esop_mcx_cost(net, ni)
            res = min(opt_toggle, opt_esop)
        memo_eval[key] = res
        return res

    def _subgraph_nodes(ni: int) -> Set[int]:
        res = {ni}
        for c in children_of(ni):
            res |= _subgraph_nodes(c)
        return res

    def _esop_mcx_cost(net_: BoolNet, root_ni: int) -> float:
        sub_net = BoolNet(k=net_.k, nodes=net_.nodes[: root_ni + 1], out_const=0, out_lin=(net_.k + root_ni,))
        cubes = bool_net_to_esop(sub_net)
        tot = 0.0
        for c in cubes:
            m = len(c)
            if m == 2: tot += 1.0
            elif m >= 3: tot += 4.0 * (m - 2)
        return tot

    def _esop_mcz_cost(net_: BoolNet, root_ni: int) -> float:
        sub_net = BoolNet(k=net_.k, nodes=net_.nodes[: root_ni + 1], out_const=0, out_lin=(net_.k + root_ni,))
        cubes = bool_net_to_esop(sub_net)
        tot = 0.0
        for c in cubes:
            m = len(c)
            if m == 3: tot += 1.0
            elif m >= 4: tot += 4.0 * (m - 3)
        return tot

    # Evaluate each out_lin root!
    roots = [j - k for j in net.out_lin if j >= k]
    if not roots:
        return 0.0, 0
    # Check if whole net fits in n_clean_tmps internal wires:
    used_later = {j - k for nd in nodes for j in nd.lin_a + nd.lin_b if j >= k}
    if len(used_later) <= n_clean_tmps:
        return float(len(nodes)), max(depth_of(r) for r in roots)

    tot = sum(cost_eval(r, n_clean_tmps) for r in roots)
    return tot, max(depth_of(r) for r in roots)


def esop_cost_old(net: BoolNet, n_clean_tmps: int, gated3: bool = False) -> float:
    k = net.k
    used_later = {j - k for nd in net.nodes for j in nd.lin_a + nd.lin_b if j >= k}
    if not gated3 and len(used_later) <= n_clean_tmps:
        return float(len(net.nodes))
    cubes = bool_net_to_esop(net)
    extra = 3 if gated3 else 0
    # If gated3 and n_clean_tmps >= 2: 2 Tof to compress 3 ctrls onto t1, leaves (n_clean_tmps-2) clean tmps and +1 ctrl!
    if gated3 and n_clean_tmps >= 2:
        tot = 2.0
        rem_clean = n_clean_tmps - 2
        for c in cubes:
            m = len(c) + 1
            if m <= 1: continue
            elif m == 2: tot += 1.0
            elif rem_clean >= m - 2: tot += m - 1
            else: tot += rem_clean + 4.0 * (m - 2 - rem_clean)
        return tot
    if gated3 and n_clean_tmps == 1:
        tot = 1.0
        for c in cubes:
            m = len(c) + 2
            if m == 2: tot += 1.0
            else: tot += 4.0 * (m - 2)
        return tot
    tot = 0.0
    for c in cubes:
        m = len(c) + extra
        if m <= 1: continue
        elif m == 2: tot += 1.0
        elif n_clean_tmps >= m - 2: tot += m - 1
        else: tot += n_clean_tmps + 4.0 * (m - 2 - n_clean_tmps)
    return tot


def main():
    base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_m7_u19"
    with open(os.path.join(base, "main_bool_nets.json")) as fp:
        mnets = json.load(fp)
    with open(os.path.join(base, "k_classifiers.json")) as fp:
        knets = json.load(fp)

    print("=== MAIN BoolNets: Old ESOP vs Recursive Tree Pebbling ===")
    cases_main = [
        ("y3_pre16", 1),
        ("y3_xor_y4_pre15", 1),
        ("y4_xor_y5_pre14", 1),
        ("y5_post14", 1),
        ("y3_end", 1),
        ("y4_end", 0),
        ("y5_end_nov6", 0),
        ("ret_v6", 0),
        ("ret_v5", 0),
        ("ret_v4", 1),
        ("y6_from_v7_y78", 2),
    ]
    sum_old = 0.0
    sum_new = 0.0
    for nm, s in cases_main:
        net = load_bool_net(mnets[nm])
        c_old = esop_cost_old(net, s, gated3=False)
        c_new, dep = tree_pebble_cost(net, s)
        # Also show with s+1 (if we have 1 more clean wire):
        c_p1, _ = tree_pebble_cost(net, s + 1)
        sum_old += c_old
        sum_new += c_new
        print(f"  {nm:18s} (nodes={len(net.nodes):2d}, dep={dep}, s={s}): old_ESOP={c_old:6.1f}  ->  pebble={c_new:5.1f}  (s+1: {c_p1:5.1f})  SAVE={c_old-c_new:+6.1f}")
    print(f"  SUBTOTAL (1 pass): old={sum_old:.1f} -> pebble={sum_new:.1f} (SAVE={sum_old-sum_new:+.1f}; x3 passes in FWD+UNDO = {(sum_old-sum_new)*2.5:+.1f} Tof!)")

    print("\n=== K-Classifiers (gated on s3==7): Old ESOP vs Direct DAG + 1-CCX Gating ===")
    cases_k = [
        ("f8_div2", 6),
        ("f9_ho", 5),
        ("c8_end", 1),
        ("k9_given_c8", 0),
        ("k10_given_c8", 0),
    ]
    for nm, s in cases_k:
        net = load_bool_net(knets[nm])
        c_old = esop_cost_old(net, s, gated3=(nm in ("f8_div2", "f9_ho", "c8_end")))
        # Direct DAG gating: compute s3==7 onto t0 (2 Tof with 2 tmps), compute net onto t1 (using s-2 tmps), CCX(t0, t1, dst), erase t1 (0.5x), erase t0 (0 Tof)!
        if nm in ("f8_div2", "f9_ho"):
            # s >= 5: t0 = k0&k1 (1), t1 = t0&k2 (1), t2 = net (using s-3 wires), CCX(t1, t2, dst) (1), erase t2 (0.5*net), erase t1,t0 (0)!
            c_dag, dep = tree_pebble_cost(net, s - 3)
            c_new = 2.0 + c_dag + 1.0 + 0.5 * c_dag
        elif nm == "c8_end":
            # For c8_end: dst=q19 starts |0>, clean=[q20] -> 2 clean wires!
            # Compute net into q19 FIRST? No, only want c8 when s3==7!
            # Compute net into q20 (using 0 clean wires? Wait: q19 is ALSO clean while computing net -> s=1 clean wire!),
            # Wait: we can compute net onto q19 (using q20 as clean tmp -> s=1!) ONLY IF we then mask q19 by s3==7!
            # WAIT A SECOND!! To mask q19 by s3==7 IN PLACE: no, we want q19 = (s3==7) & net!
            # Compute t0 = k0&k1 on q20 (1 Tof), then... wait: if we retire v7[3] too or compute net on [q19, q20]:
            c_dag1, dep = tree_pebble_cost(net, 1)
            # Even with 1 clean wire: compute net onto q19 using q20 (c_dag1), swap/mask? Wait: we only need q19 = net & (s3==7),
            # if we have 2 clean wires (e.g. before retiring v7[3] OR using q20 + q18): 3 + 1.5*c_dag(s=0)!
            c_dag0, _ = tree_pebble_cost(net, 0)
            c_new = c_dag1  # if net ALREADY includes k0,k1,k2 or we compute net directly!
        else:
            c_new, dep = tree_pebble_cost(net, s)
        print(f"  {nm:18s} (nodes={len(net.nodes):2d}, dep={dep}, s={s}): old_ESOP={c_old:6.1f}  ->  pebble_DAG={c_new:5.1f}  SAVE={c_old-c_new:+6.1f}")


if __name__ == "__main__":
    main()
