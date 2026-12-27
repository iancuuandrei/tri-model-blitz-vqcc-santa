"""profile_bm_end.py — Exact gate-level sub-block Toffoli breakdown of V3 stage_bm.py and stage_end.py."""
from __future__ import annotations

import json
import sys
import kickmix as km
import numpy as np

from km_core import KMCompiler
import stage_bm as bm
import stage_end as end
from compare_q35_champions import MAX_X, norm_root_m
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from verify_ho_c18_h4_3m import eval_2zone_ho_h4


def main():
    rng = np.random.default_rng(1)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=257, dtype=np.int64)])
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    s3 = np.minimum(k, 7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D2 = D2 + (s1[j] << (18 - j))
    D2 = imodel._wrap(D2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, *_ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y, Vrem = imodel.main_div(Q, N20, tail=7, top=18)

    init_bm = np.zeros((36, len(xs)), dtype=np.bool_)
    for i in range(20):
        init_bm[bm.N20_QS[i]] = ((N20 >> i) & 1).astype(np.bool_)
    for i in range(7):
        init_bm[bm.Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3):
        init_bm[bm.Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)

    def run_t(fn, init):
        c = KMCompiler(36)
        fn(c)
        circ = c.finish()
        sim = km.Simulator(batch_size=len(xs), counting_operations=True, seed=7)
        sim.write_across_shots(c.qs, init)
        sim.do(circ)
        return sim.operation_statistics().num_toffoli_like / len(xs)

    t_mf = run_t(lambda c: bm.emit_main_fwd(c), init_bm)
    t_mf_y = run_t(lambda c: (bm.emit_main_fwd(c), bm.emit_end_y35_fwd(c)), init_bm)
    t_mf_yrt = run_t(lambda c: (bm.emit_main_fwd(c), bm.emit_end_y35_fwd(c), bm.emit_end_y35_undo(c)), init_bm)
    def full_bm(c):
        r = bm.emit_main_fwd(c); bm.emit_end_y35_fwd(c); bm.emit_end_y35_undo(c); bm.emit_main_undo(c, r)
    t_bm_all = run_t(full_bm, init_bm)
    print(f"MAIN_fwd       = {t_mf:.2f}")
    print(f"END_Y35_fwd    = {t_mf_y - t_mf:.2f}")
    print(f"END_Y35_undo   = {t_mf_yrt - t_mf_y:.2f}  (Y35 RT = {t_mf_yrt - t_mf:.2f})")
    print(f"MAIN_undo      = {t_bm_all - t_mf_yrt:.2f}  (MAIN RT = {t_bm_all - (t_mf_yrt - t_mf):.2f})")

    # Now measure each individual net in main_bool_nets.json on ANC2!
    nets = bm._get_main_nets()
    from synth_bool import emit_bool_net_low_anc, emit_bool_net_erase_low_anc
    for nm, (net, in_names) in nets.items():
        if nm in ("y3_pre16", "y3_xor_y4_pre15", "y4_xor_y5_pre14", "y5_post14", "y4_end_first", "v5_xor_y5", "ret_v4", "y6_from_v7_y78"):
            # Measure fwd (s=1, dst_is_zero=True) + erase (s=1) on dummy 36q state
            def _f(c, nn=net):
                emit_bool_net_low_anc(c, nn, list(range(nn.k)), 31, [32], list(range(20)), dst_is_zero=True)
            def _fe(c, nn=net):
                emit_bool_net_low_anc(c, nn, list(range(nn.k)), 31, [32], list(range(20)), dst_is_zero=True)
                emit_bool_net_erase_low_anc(c, nn, list(range(nn.k)), 31, [32], list(range(20)))
            def _f2(c, nn=net):
                emit_bool_net_low_anc(c, nn, list(range(nn.k)), 30, [31, 32], list(range(20)), dst_is_zero=True)
            tf1 = run_t(_f, init_bm)
            te1 = run_t(_fe, init_bm) - tf1
            tf2 = run_t(_f2, init_bm)
            print(f"  net {nm:18s} ({len(net.nodes):2d} ANDs): s=1 fwd={tf1:5.2f}, er={te1:5.2f} (tot={tf1+te1:5.2f}) | s=2 fwd={tf2:5.2f}")


if __name__ == "__main__":
    main()
