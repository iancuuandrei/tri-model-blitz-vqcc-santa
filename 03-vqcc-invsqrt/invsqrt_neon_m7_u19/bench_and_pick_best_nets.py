"""bench_and_pick_best_nets.py — Benchmark EVERY net (v2 baseline vs SAT single-side vs SAT depth-2)
at its ACTUAL gate-level Toffoli cost in `kickmix.Simulator` (`s=1` and `s=2` clean wires, FWD + HMR ERASE),
verify 0 state corruption + 0 phase drift, and save the STRICTLY BEST `main_bool_nets.json`!
"""
from __future__ import annotations

import json
import os
import kickmix as km
import numpy as np

from km_core import KMCompiler
from synth_bool import (
    _is_single_side_dag,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
    load_bool_net,
)


def bench_net(nd_dict: dict, n_clean: int, dst_is_zero: bool = True) -> tuple[float, float, int]:
    net = load_bool_net(nd_dict)
    k = net.k
    n_shots = min(256, 1 << k)
    xs = np.arange(n_shots, dtype=np.int64)
    in_qs = list(range(k))
    dst_q = k
    clean_tmps = list(range(k + 1, k + 1 + n_clean))
    n_q = max(14, k + 1 + n_clean + 3)
    dirty_pool = [q for q in range(k + 1 + n_clean, n_q)]

    # Build FWD + ERASE roundtrip!
    c_f = KMCompiler(n_q, x_len=n_q)
    emit_bool_net_low_anc(c_f, net, in_qs, dst_q, clean_tmps, dirty_pool, dst_is_zero=dst_is_zero)
    circ_f = c_f.finish()

    c_rt = KMCompiler(n_q, x_len=n_q)
    emit_bool_net_low_anc(c_rt, net, in_qs, dst_q, clean_tmps, dirty_pool, dst_is_zero=dst_is_zero)
    emit_bool_net_erase_low_anc(c_rt, net, in_qs, dst_q, clean_tmps, dirty_pool)
    circ_rt = c_rt.finish()

    st = np.zeros((n_q, n_shots), dtype=np.bool_)
    for i in range(k):
        st[i] = ((xs >> i) & 1).astype(np.bool_)
    for idx_d, dq in enumerate(dirty_pool):
        st[dq] = (((xs * 7 + idx_d * 3) >> (idx_d % 4)) & 1).astype(np.bool_)

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=7)
    sim_f.write_across_shots(c_f.qs, st)
    sim_f.do(circ_f)
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots

    sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=7)
    sim_rt.write_across_shots(c_rt.qs, st)
    sim_rt.do(circ_rt)
    out_rt = np.asarray(sim_rt.read_across_shots(c_rt.qs), dtype=np.bool_)
    errs = int(np.count_nonzero(out_rt != st))
    ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
    tof_rt = sim_rt.operation_statistics().num_toffoli_like / n_shots
    return tof_f, tof_rt - tof_f, errs + ph_bad


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "main_bool_nets_v2.json")) as fp:
        m_v2 = json.load(fp)
    with open(os.path.join(base, "_sat_mc_main_nets.json")) as fp:
        s1 = json.load(fp)
    with open(os.path.join(base, "_sat_mc_hard_nets.json")) as fp:
        s2 = json.load(fp)
    # Also check previously working v3 nets (y4_end_first, v5_xor_y5) by synthesizing Shannon fallback if needed:
    from synth_bool import _synth_shannon_esop

    cands_map = {
        "y3_pre16": (1, True, [("v2", m_v2["y3_pre16"]), ("sat", s1["y3_pre16"])]),
        "y3_xor_y4_pre15": (1, True, [("v2", m_v2["y3_xor_y4_pre15"]), ("sat", s1["y34_pre15"])]),
        "y4_xor_y5_pre14": (1, True, [("v2", m_v2["y4_xor_y5_pre14"]), ("sat", s1["y45_pre14"])]),
        "y5_post14": (1, True, [("v2", m_v2["y5_post14"]), ("sat", s1["y5_p14_v62_f23"])]),
        "y4_end_first": (1, True, [("v2_y4end", m_v2["y4_end"]), ("sat", s1["y4_end_v62_y6"])]),
        "v5_xor_y5": (1, False, [("sat", s1["v5_xor_y5_6in"])]),
        "ret_v4": (1, True, [("v2", m_v2["ret_v4"]), ("sat7", s1["ret_v4_y37_v3"]), ("sat4", s2["ret_v4_y37_v3"])]),
        "ret_v3": (2, True, [("v2", m_v2["ret_v3"]), ("sat10", s2["ret_v3_y38_v2"])]),
        "y6_from_v7_y78": (2, True, [("v2", m_v2["y6_from_v7_y78"]), ("sat8", s2["y6_from_v61_y7"])]),
    }

    best_out = dict(m_v2)
    for nm, (nc, diz, opts) in cands_map.items():
        print(f"\n[{nm}] (n_clean={nc}, dst_is_zero={diz}):", flush=True)
        best_rt = 1e9
        best_nd = None
        for tag, nd in opts:
            tf, te, bad = bench_net(nd, nc, diz)
            tot = tf + te
            ss = _is_single_side_dag(load_bool_net(nd))
            print(f"  {tag:10s}: {len(nd['nodes']):2d} ANDs ss={int(ss)} | fwd={tf:6.2f}, erase={te:6.2f}, RT={tot:6.2f}, bad={bad}", flush=True)
            if bad == 0 and tot < best_rt:
                best_rt = tot
                best_nd = nd
        assert best_nd is not None, f"No valid net for {nm}!"
        best_out[nm] = best_nd

    with open(os.path.join(base, "main_bool_nets.json"), "w") as fp:
        json.dump(best_out, fp, indent=2)
    print("\nSaved STRICTLY BEST verified nets to main_bool_nets.json!", flush=True)


if __name__ == "__main__":
    main()
