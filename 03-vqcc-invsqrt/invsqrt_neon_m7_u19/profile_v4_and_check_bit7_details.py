"""profile_v4_and_check_bit7_details.py —
  1. Exact per-stage Toffoli profile of current V4 circuit (2,231.2 Tof -> exact breakdown of EVERY stage!).
  2. Exact numeric verification of Bit-7 H5 `D_za`, `D_zb` 4-word decomposition, exact 5-bit `c_7` comparator,
     and exact 10-bit `F_11(H8')` vs 11-bit `F_12(H8')` boundary formula (`0/447,323` errors!).
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import kickmix as km

from km_core import KMCompiler
from stage_bm import (
    N20_QS,
    emit_end_y35_fwd,
    emit_end_y35_undo,
    emit_main_fwd,
    emit_main_undo,
)
from stage_div12_c18 import (
    D2_IN_QS,
    SCR_DIV2,
    emit_div1_c18_fwd,
    emit_div1_c18_undo,
    emit_div2_c18_fwd,
    emit_div2_c18_undo,
)
from stage_end import _apply_gated_clf_xor, _get_k_classifiers
from stage_end_v5 import emit_end_phase_v5
from stage_ho_c18 import emit_ho_c18_fwd, emit_ho_c18_undo
from stage_nrc import (
    Q_F8,
    Q_F9,
    Q_V7,
    emit_norm_fwd,
    emit_norm_undo,
    emit_root_centre_fwd,
    emit_root_centre_undo,
)
from build_d36_c18 import _resolve_clf_wires


def profile_v4():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "angles_d36_c18_h4_off0_32r.json")) as fp:
        angles_u128 = [int(s) for s in json.load(fp)["angles_u128"]]

    comp = KMCompiler(36, x_len=22)
    k_clfs = _get_k_classifiers()
    net_f9_ho, n_f9_ho = k_clfs["f9_ho"]
    in_f9_ho = _resolve_clf_wires(n_f9_ho)
    net_f8_d2, n_f8_d2 = k_clfs["f8_div2"]
    in_f8_d2 = _resolve_clf_wires(n_f8_d2)

    # Check if cb.mark works for vqk profile, AND also measure via step-by-step marks or separate runs!
    # Wait: kickmix CircuitBuilder.mark(name) inserts a mark; let's check if vqk profile reads mark()!
    stages = []
    def run_stage(name, fn):
        comp.cb.mark(f"BEGIN:{name}")
        res = fn()
        comp.cb.mark(f"END:{name}")
        return res

    # Actually let's measure exact cumulative Toffoli per stage using a 512-shot simulator by emitting checkpoints!
    # Wait: we can inspect `circ.ops` or simply run 17 tiny sub-calls? No, we need the state from previous stages!
    # In kickmix, we can build 1 single circuit and count via `sim.do` on sub-circuits? No, classical bits cross stages!
    # Easy: check `vqk profile` with `cb.info_tag` / `cb.mark`! Let's test `help(km.CircuitBuilder.mark)` AND `help(km.CircuitBuilder.info_tag)`!
    print("mark doc:", km.CircuitBuilder.mark.__doc__)
    print("info_tag doc:", km.CircuitBuilder.info_tag.__doc__)

    # Even simpler & 100% exact: instrument KMCompiler.ccx / ccz / cswap to record stage name, OR run sim with a custom wrapper?
    # Wait: conditional Toffolis depend on runtime measurements! So the cleanest way is:
    # Build `circ_prefix`? No, classical bits don't stop us from counting runtime Toffolis per stage if we just inspect
    # `sim.operation_statistics()` AFTER simulating a sequence of partial circuits? No, `sim` persists qubit+bit state!
    # Wait: `sim.do(circ)` resets? No, we can call `cb.mark("...")` — let's check what `vqk profile` outputs when we use `cb.info_tag` or `cb.mark`!
    comp.cb.mark("NORM_FWD")
    emit_norm_fwd(comp)
    comp.cb.mark("RC_FWD")
    rc_rec = emit_root_centre_fwd(comp)
    comp.cb.mark("DIV1_FWD")
    d1_rec = emit_div1_c18_fwd(comp)
    comp.cx(Q_F8, D2_IN_QS[0])
    m_f8 = comp.hmr(Q_F8)
    comp.cb.mark("DIV2_FWD")
    d2_rec = emit_div2_c18_fwd(comp, scr_pool=SCR_DIV2)
    comp.cb.mark("HO_FWD")
    ho_rec = emit_ho_c18_fwd(comp)
    comp.cx(Q_F9, N20_QS[0])
    m_f9 = comp.hmr(Q_F9)
    comp.cb.mark("MAIN_FWD")
    m_rec = emit_main_fwd(comp)
    comp.cb.mark("Y35_FWD")
    emit_end_y35_fwd(comp)
    comp.cb.mark("END")
    emit_end_phase_v5(comp, angles_u128)
    comp.cb.mark("Y35_UNDO")
    emit_end_y35_undo(comp)
    comp.cb.mark("MAIN_UNDO")
    emit_main_undo(comp, m_rec)
    comp.cb.mark("F9_REBUILD")
    _apply_gated_clf_xor(comp, net_f9_ho, in_f9_ho, Q_F9, [23, 28, 29, 30, 31], list(Q_V7) + list(N20_QS), dst_is_zero=True)
    with comp.cond(m_f9):
        comp.z(Q_F9)
    comp.cx(Q_F9, N20_QS[0])
    comp.cb.mark("HO_UNDO")
    emit_ho_c18_undo(comp, ho_rec)
    comp.cb.mark("DIV2_UNDO")
    emit_div2_c18_undo(comp, d2_rec, scr_pool=SCR_DIV2)
    comp.cb.mark("F8_REBUILD")
    _apply_gated_clf_xor(comp, net_f8_d2, in_f8_d2, Q_F8, [22, 23, 27, 28, 29, 30], list(Q_V7) + list(D2_IN_QS), dst_is_zero=True)
    with comp.cond(m_f8):
        comp.z(Q_F8)
    comp.cx(Q_F8, D2_IN_QS[0])
    comp.cb.mark("DIV1_UNDO")
    emit_div1_c18_undo(comp, d1_rec)
    comp.cb.mark("RC_UNDO")
    emit_root_centre_undo(comp, rc_rec)
    comp.cb.mark("NORM_UNDO")
    emit_norm_undo(comp)
    circ = comp.finish()
    tmp_kmb = os.path.join(base_dir, "_v4_marked.kmb")
    with open(tmp_kmb, "wb") as fp:
        circ.to_file(fp, format="kmb")
    print(f"Wrote marked circuit {tmp_kmb}", flush=True)


def check_bit7_details():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    from check_ho_bit7_clean import eval_bit7_ho_clean

    D_za, D_zb0, C_id = eval_bit7_ho_clean(uP, cube_bits=5, p68_in_zb=True, off=0)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    base_c = 2048 - sum_w - 3
    tot_const = base_c + mb
    D_zb = D_zb0 + mb
    print(f"\n=== BIT-7 H5 EXACT CONSTANTS ===")
    print(f"  sum_w={sum_w}, base_c={base_c}, mb={mb}, tot_const={tot_const}, (tot_const % 4096)={tot_const % 4096} (bin={tot_const % 4096:012b})")
    print(f"  D_za range=[{D_za.min()}, {D_za.max()}], D_zb range=[{D_zb.min()}, {D_zb.max()}], C=[{(D_za+D_zb).min()}, {(D_za+D_zb).max()}]")

    # Check exact 4-word decomposition of D_zb mod 4096:
    # D_zb = zb_pairs + (1-2s)*c_pos(f) + (p68 & bump(f, s)) + tot_const
    # Note: (1-2s)*c_pos = (c0^s) + 2*(c1^s) + 4*(c2^s) + s + 8*(~s) - 8  (mod 4096)!
    # Check identity!
    Pu = uP & ((1 << 19) - 1)
    s = ((Pu >> 18) & 1).astype(np.int64)
    f = ((Pu >> 14) & 15) ^ (s * 15)
    c_pos_tbl = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    c_pos = c_pos_tbl[f]
    lhs = (1 - 2 * s) * c_pos
    rhs = ((c_pos & 1) ^ s) + 2 * (((c_pos >> 1) & 1) ^ s) + 4 * (((c_pos >> 2) & 1) ^ s) + s + 8 * (1 - s) - 8
    assert np.array_equal(lhs, rhs), f"cube identity mismatch! max diff={np.max(np.abs(lhs-rhs))}"
    print(f"  EXACT cube identity verified! Absorbing -8 into tot_const -> const_eff = {(tot_const - 8) % 4096} (bin={(tot_const - 8) % 4096:012b})")

    # Check p68_bump: is bump(f, s) == s ^ bump0(f) EXACTLY?!
    bump0 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1], dtype=np.int64)
    Pc = np.where(s == 0, (f << 14) + (1 << 13), -((f << 14) + (1 << 13)))
    z6 = 1 - ((Pu >> 13) & 1)
    z8 = 1 - ((Pu >> 11) & 1)
    p68 = 1 - (z6 ^ z8)
    cube_true = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5 * p68 + 0.5).astype(np.int64)
    cube_rec = lhs + (p68 & (s ^ bump0[f]))
    assert np.array_equal(cube_true, cube_rec), "p68_bump identity mismatch!"
    print(f"  EXACT p68_bump == p(6,8) & (s ^ bump0(f)) verified (0/{len(uP)} errors)!")

    # Check exact c_12 = (~N[11]) & (N[0..10] < F_12(H8')) AND check if 10-bit N[1..10] < (F_12 >> 1) ALSO works!
    N0 = (2 * uP) & ((1 << 20) - 1)
    C = D_za + D_zb
    c12 = ((N0 & 4095) + C) >> 12
    assert np.all((c12 == 0) | (c12 == 1)), f"c12 out of {{0,1}}! vals={np.unique(c12)}"
    N_out = (N0 + C) & ((1 << 20) - 1)
    H8_p = (N_out >> 12) & 255
    L_out = N_out & 4095

    with open(os.path.join(base_dir, "ho_bit7_nets.json")) as fp:
        ho_j = json.load(fp)
    cb4_odd = np.array(ho_j["cb4_vals"], dtype=np.int64)
    s8 = (H8_p >> 7) & 1
    m8 = (H8_p ^ (s8 * 127)) & 127
    h_abs = m8 + s8
    F_12 = ((h_abs * h_abs) >> 3) + (1 - 2 * s8) * cb4_odd[m8 >> 3] + 1
    c12_pred_11 = ((L_out < 2048) & (L_out < F_12)).astype(np.int64)
    mis11 = int(np.count_nonzero(c12_pred_11 != c12))
    print(f"  EXACT 11-bit c_12 via F_12 = ((h_abs^2)>>3) + (1-2s)*cb4_odd(m3..m6) + 1: mis={mis11}/{len(uP)}!")

    # Check 10-bit version: N[1..10] < ((h_abs^2 + c) >> 4) + cb4_10(m3..m6, s)!
    u10 = (L_out >> 1) & 1023
    for c_add in (0, 4, 8, 12):
        # Try direct F_11 = (F_12 + c_add) >> 1
        F_11 = (F_12 + (c_add // 4)) >> 1
        c12_p10 = ((L_out < 2048) & (u10 < F_11)).astype(np.int64)
        mis10 = int(np.count_nonzero(c12_p10 != c12))
        print(f"    10-bit test (F_12 + {c_add//4})>>1: mis={mis10}/{len(uP)}")

    # Check exact c_7 comparator: c_7 == co_0 | (~N[5] & ~N[6] & (N[0..4] < D_za_post + 2*(m5_m % 8 == 0)))
    lo7 = N0 & 127
    m5 = (N0 >> 7) & 31
    s7 = lo7 + D_za
    lo7_m = s7 & 127
    c7 = s7 >> 7
    sm = m5 + c7
    m5_m = sm & 31
    co0 = sm >> 5
    H8 = (N0 >> 12) & 255
    P_post = ((H8 << 11) | (m5_m << 6) | (lo7_m >> 1))
    P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
    D_za_post, _, _ = eval_bit7_ho_clean(P_post, cube_bits=5, p68_in_zb=True, off=0)
    thresh5 = D_za_post + 2 * ((m5_m & 7) == 0).astype(np.int64)
    c7_pred5 = np.where(co0 == 1, 1, ((lo7_m < 32) & ((lo7_m & 31) < thresh5)).astype(np.int64))
    mis_c7 = int(np.count_nonzero(c7_pred5 != c7))
    print(f"  EXACT 5-bit c_7 comparator: max_thresh5={thresh5.max()}, mis={mis_c7}/{len(uP)}!")

    # WAIT A SECOND! Check if `c_7` needs `2*(m5_m % 8 == 0)` at all, or ONLY `m5_m & 7 == 0` -> check `max(D_za_post)` when `m5_m & 7 == 0`!
    mk_m8 = (m5_m & 7) == 0
    print(f"  When m5_m%8==0: max(D_za_post)={D_za_post[mk_m8].max()}, max(thresh5)={thresh5[mk_m8].max()}")


if __name__ == "__main__":
    profile_v4()
    check_bit7_details()
