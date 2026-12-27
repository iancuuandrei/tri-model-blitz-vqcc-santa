"""synth_hard_nets.py — Fast CaDiCaL MC synth with larger budget + 1-bit Shannon split for:
  - ret_v4_y37_v3 (currently 11 ANDs -> target <= 6 ANDs!)
  - y6_from_v61_y7 (currently 20 ANDs -> target <= 8 ANDs!)
  - ret_v3_v4_y38_v2 & ret_v3_y38_v2 (currently 18 ANDs -> target <= 8 ANDs to unlock 2 clean wires in END!)
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

from sat_mc_synth import synth_mc_exact


def split_tt_on_var(k: int, tt: List[int], var_idx: int):
    """Split k-var truth table `tt` into two (k-1)-var truth tables tt0 (var=0), tt1 (var=1)."""
    n2 = 1 << (k - 1)
    tt0 = [-1] * n2
    tt1 = [-1] * n2
    for idx, val in enumerate(tt):
        if val < 0:
            continue
        b = (idx >> var_idx) & 1
        low = idx & ((1 << var_idx) - 1)
        high = idx >> (var_idx + 1)
        idx2 = low | (high << var_idx)
        if b == 0:
            tt0[idx2] = val
        else:
            tt1[idx2] = val
    return tt0, tt1


def combine_split_nets(k: int, var_idx: int, net0: dict, net1: dict) -> dict:
    """Combine `f0(x')` and `f1(x')` into `f(x) = f0 ^ (x_{var_idx} & (f0 ^ f1))` (adds +1 AND!)."""
    def map_idx(j: int, n_in_sub: int, g_offset: int) -> int:
        if j < k - 1:
            return j if j < var_idx else j + 1
        return k + g_offset + (j - (k - 1))

    nodes = []
    # Add net0 nodes:
    for nd in net0["nodes"]:
        nodes.append({
            "ca": nd["ca"],
            "la": [map_idx(j, k - 1, 0) for j in nd["la"]],
            "cb": nd["cb"],
            "lb": [map_idx(j, k - 1, 0) for j in nd["lb"]],
        })
    g1_off = len(nodes)
    # Add net1 nodes:
    for nd in net1["nodes"]:
        nodes.append({
            "ca": nd["ca"],
            "la": [map_idx(j, k - 1, g1_off) for j in nd["la"]],
            "cb": nd["cb"],
            "lb": [map_idx(j, k - 1, g1_off) for j in nd["lb"]],
        })
    # Final mux node: x_{var_idx} & (f0 ^ f1)!
    # Compute f0 ^ f1 as XOR list:
    c_diff = net0["out_const"] ^ net1["out_const"]
    s_diff = set()
    for j in net0["out_lin"]:
        mj = map_idx(j, k - 1, 0)
        if mj in s_diff: s_diff.remove(mj)
        else: s_diff.add(mj)
    for j in net1["out_lin"]:
        mj = map_idx(j, k - 1, g1_off)
        if mj in s_diff: s_diff.remove(mj)
        else: s_diff.add(mj)
    mux_idx = k + len(nodes)
    nodes.append({
        "ca": 0, "la": [var_idx],
        "cb": c_diff, "lb": sorted(s_diff),
    })
    out_const = net0["out_const"]
    out_lin = sorted([map_idx(j, k - 1, 0) for j in net0["out_lin"]] + [mux_idx])
    return {"k": k, "nodes": nodes, "out_const": out_const, "out_lin": out_lin}


def verify_net_tt(net: dict, tt: List[int]) -> None:
    k = net["k"]
    for idx, tgt in enumerate(tt):
        if tgt < 0: continue
        vals = [(idx >> j) & 1 for j in range(k)]
        for nd in net["nodes"]:
            va = nd["ca"]
            for j in nd["la"]: va ^= vals[j]
            vb = nd["cb"]
            for j in nd["lb"]: vb ^= vals[j]
            vals.append(va & vb)
        got = net["out_const"]
        for j in net["out_lin"]: got ^= vals[j]
        assert got == tgt, f"Verify failed at idx={idx}: got {got} != {tgt}"


def synth_via_best_split(name: str, item: dict, max_t_sub: int = 5, budget_s: float = 15.0) -> Optional[dict]:
    k = item["k"]
    tt = item["tt"]
    names = item["in_names"]
    best = None
    best_n = 999
    # Try direct with 3x budget first if k <= 6:
    if k <= 6:
        for t in range(4, 9):
            t0 = time.perf_counter()
            res = synth_mc_exact(k, tt, t, timeout_s=budget_s * 3.0)
            dt = time.perf_counter() - t0
            if res is not None:
                res["in_names"] = names
                print(f"  DIRECT {name:20s}: EXACT {t:2d} ANDs ({dt:.2f}s)!", flush=True)
                best = res
                best_n = t
                break
            print(f"    direct {name:20s} t={t}: no ({dt:.2f}s)", flush=True)

    # Also try splitting on each variable (often finds tiny halves in < 1s!):
    for vi in range(k):
        tt0, tt1 = split_tt_on_var(k, tt, vi)
        n0 = None
        for t in range(0, min(max_t_sub, best_n - 1) + 1):
            res0 = synth_mc_exact(k - 1, tt0, t, timeout_s=budget_s)
            if res0 is not None:
                n0 = res0
                break
        if n0 is None:
            continue
        rem = min(max_t_sub, best_n - 2 - len(n0["nodes"]))
        if rem < 0:
            continue
        n1 = None
        for t in range(0, rem + 1):
            res1 = synth_mc_exact(k - 1, tt1, t, timeout_s=budget_s)
            if res1 is not None:
                n1 = res1
                break
        if n1 is not None:
            comb = combine_split_nets(k, vi, n0, n1)
            comb["in_names"] = names
            verify_net_tt(comb, tt)
            tot = len(comb["nodes"])
            print(f"  SPLIT  {name:20s} on {names[vi]:3s}: {len(n0['nodes'])}+{len(n1['nodes'])}+1 = {tot:2d} ANDs!", flush=True)
            if tot < best_n:
                best = comb
                best_n = tot
    return best


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "_main_tts_dc.json")) as fp:
        m_tts = json.load(fp)
    with open(os.path.join(base_dir, "_retv3_tts.json")) as fp:
        r3_tts = json.load(fp)

    out = {}
    for nm, src in [
        ("ret_v4_y37_v3", m_tts),
        ("y6_from_v61_y7", m_tts),
        ("ret_v3_y38_v2", r3_tts),
    ]:
        print(f"\n=== Synthesizing {nm} ===", flush=True)
        res = synth_via_best_split(nm, src[nm], max_t_sub=5, budget_s=12.0)
        if res is not None:
            out[nm] = res

    out_p = os.path.join(base_dir, "_sat_mc_hard_nets.json")
    with open(out_p, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {len(out)} hard nets to {out_p}!", flush=True)


if __name__ == "__main__":
    main()
