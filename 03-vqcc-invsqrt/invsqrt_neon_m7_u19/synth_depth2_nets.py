"""synth_depth2_nets.py — Depth-2 Single-Side-DAG SAT Synthesizer + Gate-Level Benchmark!
Guaranteed ZERO pebbling blowup even on 1 clean wire:
  - t1 Depth-1 gates read ONLY primary inputs (0..k-1) -> 1 Tof compute, 0 Tof HMR phase!
  - t2 Depth-2 gates have side A = primary inputs ONLY, side B = primary inputs + Depth-1 gates ONLY!
  -> Every Depth-2 gate costs ONLY `1 + |ch(g)|` Tof compute and `0.5 * |ch(g)|` Tof HMR erase!
Target nets: `y5_post14` (21.5 -> ~8), `y6_from_v7_y78` (36.9 -> ~12), `ret_v3` (42 -> ~14),
`v5_xor_y5` (15 -> ~8), `y4_end_first` (10 -> ~6), `y4_xor_y5_pre14` (7.9 -> ~5)!
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import numpy as np
from pysat.solvers import Solver

from sat_mc_synth import _add_xor_clauses
from bench_and_pick_best_nets import bench_net


def synth_mc_depth2(
    k: int,
    tt: List[int],
    t1: int,
    t2: int,
    timeout_s: float = 20.0,
) -> Optional[dict]:
    """Find an exact Depth-2 Single-Side XOR-AND DAG with `t1` Depth-1 gates and `t2` Depth-2 gates!"""
    rows = [(idx, val) for idx, val in enumerate(tt) if val in (0, 1)]
    t_tot = t1 + t2
    nv = 0
    def new_var() -> int:
        nonlocal nv
        nv += 1
        return nv

    cnf: List[List[int]] = []
    a_c = [new_var() for _ in range(t_tot)]
    b_c = [new_var() for _ in range(t_tot)]
    # Depth-1 gates (0..t1-1): both sides read ONLY 0..k-1
    # Depth-2 gates (t1..t_tot-1): side A reads ONLY 0..k-1; side B reads 0..k-1 AND Depth-1 gates 0..t1-1!
    a_s = [[new_var() for _ in range(k)] for _ in range(t_tot)]
    b_s = [
        [new_var() for _ in range(k)] if g < t1 else [new_var() for _ in range(k + t1)]
        for g in range(t_tot)
    ]
    o_c = new_var()
    o_s = [new_var() for _ in range(k + t_tot)]

    # Symmetry breaking: every Depth-2 gate MUST go to output (o_s[k+g] == True)!
    for g in range(t1, t_tot):
        cnf.append([o_s[k + g]])
        # Every Depth-2 gate must read at least one Depth-1 gate (else it's Depth-1!)
        if t1 > 0:
            cnf.append([b_s[g][k + p] for p in range(t1)])
    # Every Depth-1 gate must be used in output OR a Depth-2 gate:
    for p in range(t1):
        cnf.append([o_s[k + p]] + [b_s[g][k + p] for g in range(t1, t_tot)])

    for idx, target in rows:
        x_bits = [(idx >> j) & 1 for j in range(k)]
        g_val = [new_var() for _ in range(t_tot)]
        for g in range(t_tot):
            la = new_var()
            lb = new_var()
            la_lits = [a_c[g]]
            lb_lits = [b_c[g]]
            for j in range(k):
                if x_bits[j]:
                    la_lits.append(a_s[g][j])
                    lb_lits.append(b_s[g][j])
            if g >= t1:
                for p in range(t1):
                    tb = new_var()
                    cnf.append([-tb, b_s[g][k + p]])
                    cnf.append([-tb, g_val[p]])
                    cnf.append([tb, -b_s[g][k + p], -g_val[p]])
                    lb_lits.append(tb)
            _add_xor_clauses(cnf, la_lits + [la], 0, new_var)
            _add_xor_clauses(cnf, lb_lits + [lb], 0, new_var)
            cnf.append([-g_val[g], la])
            cnf.append([-g_val[g], lb])
            cnf.append([g_val[g], -la, -lb])

        out_lits = [o_c]
        for j in range(k):
            if x_bits[j]:
                out_lits.append(o_s[j])
        for g in range(t_tot):
            to = new_var()
            cnf.append([-to, o_s[k + g]])
            cnf.append([-to, g_val[g]])
            cnf.append([to, -o_s[k + g], -g_val[g]])
            out_lits.append(to)
        _add_xor_clauses(cnf, out_lits, target, new_var)

    with Solver(name="cadical195", bootstrap_with=cnf) as slv:
        slv.conf_budget(int(timeout_s * 6000))
        sat = slv.solve_limited()
        if sat is not True:
            return None
        mod = set(v for v in slv.get_model() if v > 0)
        nodes = []
        for g in range(t_tot):
            la_idx = [j for j in range(len(a_s[g])) if a_s[g][j] in mod]
            lb_idx = [j for j in range(len(b_s[g])) if b_s[g][j] in mod]
            nodes.append({
                "ca": 1 if a_c[g] in mod else 0,
                "la": la_idx,
                "cb": 1 if b_c[g] in mod else 0,
                "lb": lb_idx,
            })
        out_const = 1 if o_c in mod else 0
        out_lin = [j for j in range(k + t_tot) if o_s[j] in mod]
        for idx, target in rows:
            vals = [(idx >> j) & 1 for j in range(k)]
            for nd in nodes:
                va = nd["ca"]
                for j in nd["la"]: va ^= vals[j]
                vb = nd["cb"]
                for j in nd["lb"]: vb ^= vals[j]
                vals.append(va & vb)
            got = out_const
            for j in out_lin: got ^= vals[j]
            assert got == target
        return {"k": k, "nodes": nodes, "out_const": out_const, "out_lin": out_lin}


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    m_tts = json.load(open(os.path.join(base, "_main_tts_dc.json")))
    r3_tts = json.load(open(os.path.join(base, "_retv3_tts.json")))
    cur_nets = json.load(open(os.path.join(base, "main_bool_nets.json")))

    jobs = [
        # (target_key_in_main_json, tt_dict, tt_key, n_clean, dst_is_zero, list_of_(t1,t2)_to_try)
        ("y4_xor_y5_pre14", m_tts, "y45_pre14", 1, True, [(3, 0), (4, 0), (2, 1), (3, 1)]),
        ("y4_end_first", m_tts, "y4_end_v62_y6", 1, True, [(4, 0), (3, 1), (4, 1), (5, 1)]),
        ("v5_xor_y5", m_tts, "v5_xor_y5_6in", 1, False, [(4, 0), (5, 0), (3, 1), (4, 1), (4, 2)]),
        ("y5_post14", m_tts, "y5_p14_v62_f23", 1, True, [(4, 1), (5, 1), (4, 2), (5, 2), (6, 1), (6, 2)]),
        ("y6_from_v7_y78", m_tts, "y6_from_v61_y7", 2, True, [(5, 1), (6, 1), (5, 2), (6, 2), (7, 1), (7, 2)]),
        ("ret_v3", r3_tts, "ret_v3_y38_v2", 1, True, [(5, 1), (6, 1), (5, 2), (6, 2), (7, 2), (8, 2)]),
    ]

    updated = False
    for mkey, tsrc, tkey, nc, diz, shapes in jobs:
        item = tsrc[tkey]
        cur_nd = cur_nets[mkey]
        tf0, te0, bad0 = bench_net(cur_nd, nc, diz)
        best_rt = tf0 + te0
        best_nd = cur_nd
        print(f"\n=== {mkey} (cur: {len(cur_nd['nodes'])} ANDs, fwd={tf0:.2f}, er={te0:.2f}, RT={best_rt:.2f}) ===", flush=True)

        for t1, t2 in shapes:
            if t1 + t2 >= best_rt:
                continue
            t0 = time.perf_counter()
            res = synth_mc_depth2(item["k"], item["tt"], t1, t2, timeout_s=15.0)
            dt = time.perf_counter() - t0
            if res is None:
                print(f"  d2({t1},{t2}): no ({dt:.1f}s)", flush=True)
                continue
            res["in_names"] = item["in_names"]
            tf, te, bad = bench_net(res, nc, diz)
            rt = tf + te
            print(f"  d2({t1},{t2}): SOLVED ({dt:.1f}s) -> fwd={tf:.2f}, er={te:.2f}, RT={rt:.2f}, bad={bad}!", flush=True)
            if bad == 0 and rt < best_rt - 0.05:
                best_rt = rt
                best_nd = res
                updated = True
                cur_nets[mkey] = best_nd
                with open(os.path.join(base, "main_bool_nets.json"), "w") as fp:
                    json.dump(cur_nets, fp, indent=2)
                print(f"    *** NEW BEST {mkey}: RT {tf0+te0:.2f} -> {rt:.2f} (SAVED {(tf0+te0)-rt:.2f} Tof!) ***", flush=True)

    print(f"\nDone! updated={updated}", flush=True)


if __name__ == "__main__":
    main()
