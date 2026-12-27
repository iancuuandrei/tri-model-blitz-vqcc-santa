"""profile_ho_end.py — Exact gate-level sub-block Toffoli breakdown of V2 stage_ho_c18.py and V3 stage_end.py."""
from __future__ import annotations

import json
import sys
import kickmix as km
import numpy as np

from km_core import KMCompiler, add_bits_undo
import stage_ho_c18 as ho
import stage_end as end
import stage_bm as bm
from compare_q35_champions import MAX_X, norm_root_m
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from verify_ho_c18_h4_3m import eval_2zone_ho_h4


def main():
    rng = np.random.default_rng(1)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=257, dtype=np.int64)])
    n_shots = len(xs)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128; s3 = np.minimum(k, 7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64); f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D2 = (1 - s1[1]) << 17
    for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
    D2 = imodel._wrap(D2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, *_ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    # 1. Profile HO_UNDO step by step!
    init_ho = np.zeros((36, n_shots), dtype=np.bool_)
    for i in range(19): init_ho[ho.P19_QS[i]] = ((P19 >> i) & 1).astype(np.bool_)
    for i in range(7): init_ho[ho.Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3): init_ho[ho.Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)

    def run_t(fn, init):
        c = KMCompiler(36)
        fn(c)
        circ = c.finish()
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=7)
        sim.write_across_shots(c.qs, init)
        sim.do(circ)
        return sim.operation_statistics().num_toffoli_like / n_shots

    def ho_steps(stop_after: int):
        def _fn(c: KMCompiler):
            hr = ho.emit_ho_c18_fwd(c)
            if stop_after == 0: return
            ho._compute_c12_via_f11(c, 30, 23, [28, 29, 31])
            if stop_after == 1: return
            add_bits_undo(c, hr.c12_rec, [23, 28, 29, 31])
            with c.cond(hr.m_c12): c.z(30)
            if stop_after == 2: return
            for cb_idx, rec in reversed(hr.zb_recs):
                if cb_idx >= 0:
                    ho._compute_cube_xor_s(c, cb_idx, 23, [28, 29, 31], erase=False)
                    add_bits_undo(c, rec, [28, 29, 31])
                    ho._compute_cube_xor_s(c, cb_idx, 23, [28, 29, 31], erase=True)
                else:
                    add_bits_undo(c, rec, [23, 28, 29, 31])
            if stop_after == 3: return
            ho._compute_b_za_lo6(c, 28, [23, 29, 31], phase_only=False)
            c.cx(30, 23); c.x(23); c.ccx(30, 28, 23)
            if stop_after == 4: return
            mb = c.hmr(28)
            with c.cond(mb): ho._compute_b_za_lo6_phase_3w(c, [28, 29, 31])
            if stop_after == 5: return
            add_bits_undo(c, hr.c6_rec, [28, 29, 31]); c.x(30)
            with c.cond(hr.m_c6): c.z(23)
            ho._rebuild_g0_g1_from_h8_eh6(c, 30, 31, 28, 29)
            with c.cond(hr.m_g0): c.z(30)
            with c.cond(hr.m_g1): c.z(31)
            for rec in reversed(hr.za_w51_recs): add_bits_undo(c, rec, [28, 29])
            add_bits_undo(c, hr.za_w6_rec, [28, 29])
            c.x(31); c.x(30)
        return _fn

    names = ["HO_FWD", "U1:c12_f11", "U2:H8_undo", "U3:B4..B1_undo", "U4:b_za_fwd", "U5:b_za_phase", "U6:c6+ZA_undo"]
    prev = 0.0
    print("=== HO_RT EXACT BREAKDOWN ===", flush=True)
    for st, nm in enumerate(names):
        val = run_t(ho_steps(st), init_ho)
        print(f"  {nm:18s}: {val - prev:7.2f} Tof  (cum = {val:7.2f})", flush=True)
        prev = val

    # 2. Profile END step by step!
    init_end = np.zeros((36, n_shots), dtype=np.bool_)
    init_end[bm.Q_Y3] = y_m[3].astype(np.bool_)
    init_end[bm.Q_Y4] = y_m[4].astype(np.bool_)
    init_end[bm.Q_Y5] = y_m[5].astype(np.bool_)
    for j in range(6, 28): init_end[bm.Y_SIGN_QS_6_27[j]] = y_m[j].astype(np.bool_)
    init_end[bm.FIELD[0]] = (V_rem & 1).astype(np.bool_)
    init_end[bm.FIELD[1]] = ((V_rem >> 1) & 1).astype(np.bool_)
    for i in range(5): init_end[bm.Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3): init_end[bm.Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)
    with open("angles_d36_c18_h4_off0_32r.json") as fp:
        angs = [int(s) for s in json.load(fp)["angles_u128"]]
    from fractions import Fraction
    hts = [Fraction(u, 1 << 127) for u in angs]
    kclfs = end._get_k_classifiers()
    mnets = bm._get_main_nets()
    net_c8, n_c8 = kclfs["c8_end"]; in_c8 = end._resolve_end_wires(n_c8)
    net_k9, n_k9 = kclfs["k9_given_c8"]; in_k9 = end._resolve_end_wires(n_k9)
    net_k10, n_k10 = kclfs["k10_given_c8"]; in_k10 = end._resolve_end_wires(n_k10)
    net_rv4, n_rv4 = mnets["ret_v4"]; in_rv4 = end._resolve_end_wires(n_rv4)
    da = [end.Q_V7[0], end.Q_V7[1], end.Q_V7[2], end.Q_V7[3], end.FIELD[0], end.FIELD[1]] + list(end.Y25_QS[:12])
    print("\n=== END EXACT BREAKDOWN ===", flush=True)
    print(f"  END TOTAL          = {run_t(lambda c: end.emit_end_phase(c, angs), init_end):.2f}", flush=True)
    print(f"  ret_v4 HMR erase   = {run_t(lambda c: end.emit_bool_net_erase_low_anc(c, net_rv4, in_rv4, end.Q_C8, [end.Q_TMP], da), init_end):.2f}", flush=True)
    print(f"  ret_v4 rebuild     = {run_t(lambda c: end.emit_bool_net_low_anc(c, net_rv4, in_rv4, end.Q_C8, [end.Q_TMP], da, dst_is_zero=True), init_end):.2f}", flush=True)
    print(f"  c8_end fwd         = {run_t(lambda c: end._apply_gated_clf_xor(c, net_c8, in_c8, end.Q_C8, [end.Q_TMP], da, dst_is_zero=True), init_end):.2f}", flush=True)
    print(f"  c8_end HMR erase   = {run_t(lambda c: end._apply_gated_clf_erase_hmr(c, net_c8, in_c8, end.Q_C8, [end.Q_TMP], da), init_end):.2f}", flush=True)
    print(f"  w=4..11 (8 top w)  = {run_t(lambda c: ([end._rot_top_weight(c, r, True, end.Y25_QS, hts[r]) for r in range(4)], [end._rot_top_weight(c, r, False, end.Y25_QS, hts[4+r]) for r in range(4)]), init_end):.2f}", flush=True)


if __name__ == "__main__":
    main()
