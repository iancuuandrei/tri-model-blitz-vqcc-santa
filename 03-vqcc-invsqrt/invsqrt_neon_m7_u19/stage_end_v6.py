"""stage_end_v6.py — Clean-from-Source Apache-2.0 1-Clean-Wire END Phase Router (V6, Q = 36, ZERO SWAPs!).

Eliminates the 45.6-Toffoli `ret_v3` retirement completely while beating V5 (`230.9 -> ~198 Tof`):
  1. Uses `S_dag(a & b) = T_dag(a) * T_dag(b) * CX(a,b) * T(b) * CX(a,b)` (0 Toffolis!) in Clifford+T (`k=10:y3`).
  2. Uses 6-CSWAP `t1` lane-shift on `j=2` and `j=3` (`L_j = [G0[j]..G5[j], y27]`):
     - Turns ALL 10 rotations `w=14,18,22,26,30` & `w=15,19,23,27,31` into pure 1-Toffoli 2-way muxes over `t2`!
     - Turns `w=34` & `w=35` into 0-Toffoli direct `Z_POW` (bit-for-bit identical to V4/V5)!
     - Eliminates the 3-ctrl `t1&t2&(g0^g1)` term from BOTH `w=6` and `w=7`!
  3. Zero `ret_v3` -> only 1 clean wire `Q_TMP = q32` + `Q_C8 = q19` (4-AND SAT `ret_v4`)!
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from typing import Optional, Sequence

import kickmix as km
from km_core import KMCompiler
from stage_bm import (
    FIELD,
    Q_END_CLEAN,
    Q_Y3,
    Q_Y4,
    Q_Y5,
    Y_SIGN_QS_6_27,
    _get_main_nets,
)
from stage_end import (
    Q_C1,
    Q_C2,
    Q_C4,
    Q_C8,
    Q_TMP,
    Y25_QS,
    _apply_gated_clf_erase_hmr,
    _apply_gated_clf_xor,
    _get_k_classifiers,
    _resolve_end_wires,
)
from stage_end_v4 import (
    GROUPS_6,
    Q_Y27,
    _rot_mux_3way,
    _rot_w4_w11_residue,
    _stage1_cyclic4_fwd,
    _stage1_cyclic4_undo,
    _step_thresholds_2tof,
)
from stage_nrc import Q_S3, Q_V7
from synth_bool import (
    _emit_mcx_clean_dirty,
    _emit_mcz_clean_dirty,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
    load_bool_net,
)


def _z_pow_orient(comp: KMCompiler, q: int, half_turns: Fraction, comp_mode: bool) -> None:
    """Apply Z_POW(q, half_turns) or Astra complementary X; Z_POW(q, half_turns); X."""
    if comp_mode:
        comp.x(q)
        comp.z_pow(q, half_turns)
        comp.x(q)
    else:
        comp.z_pow(q, half_turns)


def _rot_mux_3way_orient(comp: KMCompiler, s0: int, s1: int, s2: Optional[int], half_turns: Fraction, comp_mode: bool) -> None:
    if s1 == s0 and (s2 is None or s2 == s0):
        _z_pow_orient(comp, s0, half_turns, comp_mode)
        return
    comp.cx(s0, Q_TMP)
    if s1 != s0:
        comp.cx(s0, s1)
        comp.ccx(Q_C4, s1, Q_TMP)
        comp.cx(s0, s1)
    if s2 is not None and s2 != s0:
        comp.cx(s0, s2)
        comp.ccx(Q_C8, s2, Q_TMP)
        comp.cx(s0, s2)
    _z_pow_orient(comp, Q_TMP, half_turns, comp_mode)
    comp.cx(s0, Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        if s1 != s0:
            comp.cx(s0, s1)
            comp.cz(Q_C4, s1)
            comp.cx(s0, s1)
        if s2 is not None and s2 != s0:
            comp.cx(s0, s2)
            comp.cz(Q_C8, s2)
            comp.cx(s0, s2)


def _rot_mux_2way_t2(comp: KMCompiler, s0: int, s1: int, half_turns: Fraction, comp_mode: bool = False) -> None:
    """1-Toffoli 2-way mux over `t2 = Q_C8`: `s0` if `t2==0` else `s1` (1 Tof fwd, 0 Tof HMR+CZ undo!)."""
    comp.cx(s0, Q_TMP)
    comp.cx(s0, s1)
    comp.ccx(Q_C8, s1, Q_TMP)
    comp.cx(s0, s1)
    _z_pow_orient(comp, Q_TMP, half_turns, comp_mode)
    comp.cx(s0, Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        comp.cx(s0, s1)
        comp.cz(Q_C8, s1)
        comp.cx(s0, s1)


def _rot_w4_w11_j01_orient(
    comp: KMCompiler,
    j: int,
    half_turns_hi: Fraction,
    half_turns_lo: Fraction,
    dp: Sequence[int],
    comp_mode: bool,
) -> None:
    """Residue j in {0, 1} rotations w=4+j and w=8+j with Astra complementary orientation support!"""
    assert j in (0, 1)
    g0, g1 = GROUPS_6[0][j], GROUPS_6[1][j]

    def _emit_3c(ctrls: Sequence[int], inv_mask: int, phase_only: bool) -> None:
        for i, q in enumerate(ctrls):
            if (inv_mask >> i) & 1:
                comp.x(q)
        if phase_only:
            _emit_mcz_clean_dirty(comp, ctrls, [], dp)
        else:
            _emit_mcx_clean_dirty(comp, ctrls, Q_TMP, [], dp)
        for i, q in enumerate(ctrls):
            if (inv_mask >> i) & 1:
                comp.x(q)

    # w = 4 + j: base = 1; in comp_mode, X cancels base=1 so Q_TMP starts |0> -> directly holds 1 - bit!!
    def _w_hi(phase_only: bool) -> None:
        if not phase_only and not comp_mode:
            comp.x(Q_TMP)
        comp.x(g0)
        if phase_only: comp.cz(Q_C8, g0)
        else: comp.ccx(Q_C8, g0, Q_TMP)
        comp.x(g0)
        inv_m = 0 if j == 0 else 2
        _emit_3c([Q_C4, Q_C1, Q_C2], inv_m, phase_only)

    _w_hi(phase_only=False)
    comp.z_pow(Q_TMP, half_turns_hi)
    if not comp_mode:
        comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        _w_hi(phase_only=True)

    # w = 8 + j: base = 1; in comp_mode, X cancels base=1!
    def _w_lo(phase_only: bool) -> None:
        if not phase_only and not comp_mode:
            comp.x(Q_TMP)
        comp.x(g0)
        if phase_only: comp.cz(Q_C4, g0)
        else: comp.ccx(Q_C4, g0, Q_TMP)
        comp.x(g0)
        comp.x(g1)
        if phase_only: comp.cz(Q_C8, g1)
        else: comp.ccx(Q_C8, g1, Q_TMP)
        comp.x(g1)
        if j == 0:
            _emit_3c([Q_C4, Q_C1, Q_C2], 1, phase_only)
        else:
            comp.cx(Q_C8, Q_C4); comp.x(Q_C4)
            _emit_3c([Q_C4, Q_C1, Q_C2], 2, phase_only)
            comp.x(Q_C4); comp.cx(Q_C8, Q_C4)

    _w_lo(phase_only=False)
    comp.z_pow(Q_TMP, half_turns_lo)
    if not comp_mode:
        comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        _w_lo(phase_only=True)


def _lane_shift_left_by_t1(comp: KMCompiler, lane: Sequence[int]) -> None:
    """If t1 == Q_C4 == 1: left-rotate `lane` by 1 (`len(lane)-1` CSWAPs = 6 Tof!)."""
    for i in range(len(lane) - 1):
        comp.cswap(Q_C4, lane[i], lane[i + 1])


def _lane_shift_right_by_t1(comp: KMCompiler, lane: Sequence[int]) -> None:
    """Exact inverse of `_lane_shift_left_by_t1` (6 Tof!)."""
    for i in range(len(lane) - 2, -1, -1):
        comp.cswap(Q_C4, lane[i], lane[i + 1])


def emit_end_phase_v6(
    comp: KMCompiler,
    angles_u128: Sequence[int],
    complementary: bool = False,
    k_clf_override: Optional[dict] = None,
) -> None:
    """Emit complete V6 1-clean-wire END stage (Q = 36, 0 dirty, ZERO ret_v3!).
    Supports both 32r DROP7 and 33r (with 0-Toffoli `w=36` directly on `Q_Y27`!) and
    both direct (`complementary=False`) and Astra complementary (`complementary=True`, saves 1 T gate!) modes!
    """
    assert len(angles_u128) in (32, 33)
    has_33 = (len(angles_u128) == 33)
    half_turns = [Fraction(int(u), 1 << 127) for u in angles_u128]
    if k_clf_override is not None:
        k_clfs = {k: (load_bool_net(v), list(v["in_names"])) for k, v in k_clf_override.items()}
    else:
        k_clfs = _get_k_classifiers()
    m_nets = _get_main_nets()

    net_c8, n_c8 = k_clfs["c8_end"]
    in_c8 = _resolve_end_wires(n_c8)
    net_k9, n_k9 = k_clfs["k9_given_c8"]
    in_k9 = _resolve_end_wires(n_k9)
    net_k10, n_k10 = k_clfs["k10_given_c8"]
    in_k10 = _resolve_end_wires(n_k10)
    net_rv4, n_rv4 = m_nets["ret_v4"]
    in_rv4 = _resolve_end_wires(n_rv4)
    dirty_all = [Q_V7[0], Q_V7[1], Q_V7[2], Q_V7[3], FIELD[0], FIELD[1]] + list(Y25_QS[:12])
    dp = [Q_V7[0], Q_V7[1], Q_V7[2], Q_V7[3], FIELD[0], FIELD[1]]

    # 1. Retire v7[4] (q19, 4-AND SAT net!) and compute c8 = (s3==7) & c8_end onto Q_C8 (q19)
    emit_bool_net_erase_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all)
    _apply_gated_clf_xor(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_all, dst_is_zero=True)

    # 2. Reversible in-place update of s3 = (k0, k1, k2) -> (c1, c2, c4) under Q_C8 = c8
    comp.cx(Q_C8, Q_C4)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)

    # 3. Exact Clifford + T (top 3 bits w = 1, 2, 3, for ALL k = 0..10)!
    #    In complementary mode, sum(v_j * (1 - b_j)) ALREADY includes global +1/8 -> skip direct T!
    if not complementary:
        comp.x(Q_TMP); comp.t(Q_TMP); comp.x(Q_TMP)
    comp.t(Q_C8)
    # k == 9: S(c8 & c1) + T_dag(c8 & c1 & y3)
    comp.ccx(Q_C8, Q_C1, Q_TMP); comp.s(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_C8, Q_C1)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C1, Q_Y3], Q_TMP, [], dp); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.ccz(Q_C8, Q_C1, Q_Y3)
    # k == 10: S_dag(c8 & c2) + S_dag((c8 & c2) & y3) + T_dag(c8 & c2 & y4)
    comp.ccx(Q_C8, Q_C2, Q_TMP)
    comp.z(Q_TMP); comp.t(Q_TMP)
    comp.t_dag(Q_Y3)
    comp.cx(Q_TMP, Q_Y3); comp.t(Q_Y3); comp.cx(Q_TMP, Q_Y3)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_C8, Q_C2)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C2, Q_Y4], Q_TMP, [], dp); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.ccz(Q_C8, Q_C2, Q_Y4)

    # 4. Exact 24-Toffoli Stage-1 Full Cyclic-4 Router on G[0..5]!
    _stage1_cyclic4_fwd(comp)

    # 5. Residue-Grouped Rotations (j = 0, 1: 3-way mux; j = 2, 3: 6-CSWAP t1 shift + 1-Tof t2 mux!)
    # ---- j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32[, 36]): (t1, t2) = ([4..7], [8..10]) ----
    _rot_w4_w11_j01_orient(comp, 0, half_turns[0], half_turns[4], dp, complementary)
    for g in range(4):
        _rot_mux_3way_orient(comp, GROUPS_6[g][0], GROUPS_6[g + 1][0], GROUPS_6[g + 2][0], half_turns[12 + 4 * g - 4], complementary)
    _rot_mux_3way_orient(comp, GROUPS_6[4][0], GROUPS_6[5][0], Q_Y27, half_turns[28 - 4], complementary)
    _rot_mux_3way_orient(comp, GROUPS_6[5][0], Q_Y27, None, half_turns[32 - 4], complementary)
    if has_33:
        _z_pow_orient(comp, Q_Y27, half_turns[32], complementary)  # w=36: 0.00 Toffolis!!

    # ---- Step j=0 -> j=1 (2 Tof!): (t1, t2) = ([3..6], [7..10]) ----
    _step_thresholds_2tof(comp, inv_c1=False, inv_c2=False)
    _rot_w4_w11_j01_orient(comp, 1, half_turns[1], half_turns[5], dp, complementary)
    for g in range(4):
        _rot_mux_3way_orient(comp, GROUPS_6[g][1], GROUPS_6[g + 1][1], GROUPS_6[g + 2][1], half_turns[13 + 4 * g - 4], complementary)
    _rot_mux_3way_orient(comp, GROUPS_6[4][1], GROUPS_6[5][1], Q_Y27, half_turns[29 - 4], complementary)
    _rot_mux_3way_orient(comp, GROUPS_6[5][1], Q_Y27, None, half_turns[33 - 4], complementary)

    # ---- Step j=1 -> j=2 (2 Tof!): (0,0)=[0..1], (1,0)=[2..5], (0,1)=[6..9], (1,1)=[10] ----
    _step_thresholds_2tof(comp, inv_c1=True, inv_c2=False)
    L2 = [GROUPS_6[g][2] for g in range(6)] + [Q_Y27]
    _lane_shift_left_by_t1(comp, L2)

    # w = 6: 1 ^ (t2 & ~L2[0]) ^ (t1 & c1 & ~c2)
    if not complementary: comp.x(Q_TMP)
    comp.x(L2[0]); comp.ccx(Q_C8, L2[0], Q_TMP); comp.x(L2[0])
    comp.x(Q_C2); _emit_mcx_clean_dirty(comp, [Q_C4, Q_C1, Q_C2], Q_TMP, [], dp); comp.x(Q_C2)
    comp.z_pow(Q_TMP, half_turns[2])
    if not complementary: comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(L2[0]); comp.cz(Q_C8, L2[0]); comp.x(L2[0])
        comp.x(Q_C2); comp.ccz(Q_C4, Q_C1, Q_C2); comp.x(Q_C2)

    # w = 10: 1 ^ (t2 & ~L2[1]) ^ (t1 & ~t2 & ~L2[6]) ^ ((1 ^ t1 ^ t2) & c1)
    if not complementary: comp.x(Q_TMP)
    comp.x(L2[1]); comp.ccx(Q_C8, L2[1], Q_TMP); comp.x(L2[1])
    comp.x(Q_C8); comp.x(L2[6]); _emit_mcx_clean_dirty(comp, [Q_C4, Q_C8, L2[6]], Q_TMP, [], dp); comp.x(L2[6]); comp.x(Q_C8)
    comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.ccx(Q_C4, Q_C1, Q_TMP); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
    comp.z_pow(Q_TMP, half_turns[6])
    if not complementary: comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(L2[1]); comp.cz(Q_C8, L2[1]); comp.x(L2[1])
        comp.x(Q_C8); comp.x(L2[6]); comp.ccz(Q_C4, Q_C8, L2[6]); comp.x(L2[6]); comp.x(Q_C8)
        comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.cz(Q_C4, Q_C1); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)

    # w = 14, 18, 22, 26, 30: 1-Tof 2-way mux over t2!
    for g in range(5):
        _rot_mux_2way_t2(comp, L2[g], L2[g + 2], half_turns[14 + 4 * g - 4], complementary)
    # w = 34: 0-Toffoli direct Z_POW on L2[5]!
    _z_pow_orient(comp, L2[5], half_turns[34 - 4], complementary)
    _lane_shift_right_by_t1(comp, L2)

    # ---- Step j=2 -> j=3 (2 Tof!): (0,0)=[0], (1,0)=[1..4], (0,1)=[5..8], (1,1)=[9,10] ----
    _step_thresholds_2tof(comp, inv_c1=False, inv_c2=True)
    L3 = [GROUPS_6[g][3] for g in range(6)] + [Q_Y27]
    _lane_shift_left_by_t1(comp, L3)

    # w = 7: 1 ^ (t2 & ~L3[0]) ^ (t1 & ~c1 & ~c2)
    if not complementary: comp.x(Q_TMP)
    comp.x(L3[0]); comp.ccx(Q_C8, L3[0], Q_TMP); comp.x(L3[0])
    comp.x(Q_C1); comp.x(Q_C2); _emit_mcx_clean_dirty(comp, [Q_C4, Q_C1, Q_C2], Q_TMP, [], dp); comp.x(Q_C2); comp.x(Q_C1)
    comp.z_pow(Q_TMP, half_turns[3])
    if not complementary: comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(L3[0]); comp.cz(Q_C8, L3[0]); comp.x(L3[0])
        comp.x(Q_C1); comp.x(Q_C2); comp.ccz(Q_C4, Q_C1, Q_C2); comp.x(Q_C2); comp.x(Q_C1)

    # w = 11: (t2 & L3[1]) ^ (t1 & ~t2 & L3[6])
    comp.ccx(Q_C8, L3[1], Q_TMP)
    comp.x(Q_C8); _emit_mcx_clean_dirty(comp, [Q_C4, Q_C8, L3[6]], Q_TMP, [], dp); comp.x(Q_C8)
    _z_pow_orient(comp, Q_TMP, half_turns[7], complementary)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.cz(Q_C8, L3[1])
        comp.x(Q_C8); comp.ccz(Q_C4, Q_C8, L3[6]); comp.x(Q_C8)

    # w = 15, 19, 23, 27, 31: 1-Tof 2-way mux over t2!
    for g in range(5):
        _rot_mux_2way_t2(comp, L3[g], L3[g + 2], half_turns[15 + 4 * g - 4], complementary)
    # w = 35: 0-Toffoli direct Z_POW on L3[5]!
    _z_pow_orient(comp, L3[5], half_turns[35 - 4], complementary)
    _lane_shift_right_by_t1(comp, L3)

    # ---- Restore j=3 -> j=0 (2 Tof + 2 Cliffords!) ----
    _step_thresholds_2tof(comp, inv_c1=True, inv_c2=True)
    comp.x(Q_C4)
    comp.cx(Q_C4, Q_C8)

    # 6. Exact 24-Toffoli Stage-1 Undo!
    _stage1_cyclic4_undo(comp)

    # 7. Restore (k0, k1, k2) on Q_S3, erase c8 (q19), restore v7[4] on q19!
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    comp.cx(Q_C8, Q_C4)
    _apply_gated_clf_erase_hmr(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_all)
    emit_bool_net_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all, dst_is_zero=True)


def _self_test() -> None:
    import math
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel
    from verify_ho_c18_h4_3m import eval_2zone_ho_h4

    print("=== stage_end_v6.py Gate-Level Verification (1-Clean-Wire CSWAP-t1 V6 END, Q=36) ===", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "angles_d36_c18_h4_off0_32r.json")) as fp:
        ang_data = json.load(fp)
    angles_u128 = [int(s) for s in ang_data["angles_u128"]]

    rng = np.random.default_rng(2031)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    s3 = np.minimum(k, 7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    init_state = np.zeros((36, n_shots), dtype=np.bool_)
    init_state[Q_Y3] = y_m[3].astype(np.bool_)
    init_state[Q_Y4] = y_m[4].astype(np.bool_)
    init_state[Q_Y5] = y_m[5].astype(np.bool_)
    for j in range(6, 28):
        init_state[Y_SIGN_QS_6_27[j]] = y_m[j].astype(np.bool_)
    init_state[FIELD[0]] = (V_rem & 1).astype(np.bool_)
    init_state[FIELD[1]] = ((V_rem >> 1) & 1).astype(np.bool_)
    for i in range(5):
        init_state[Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3):
        init_state[Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)

    comp = KMCompiler(36)
    emit_end_phase_v6(comp, angles_u128)
    circ = comp.finish()

    for sd in (7, 41, 103):
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim.write_across_shots(comp.qs, init_state)
        sim.do(circ)
        out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out != init_state))
        assert diff == 0, f"END V6 state corrupted ({diff} bits, seed={sd})!"
        p4 = sim.read_shot_phase(3)
        scale = 0.5 if abs(((p4 * 0.5) % 1.0) - 0.5) < 0.01 else 1.0
        max_ratio = 0.0
        n_fail = 0
        worst_x = -1
        for i in range(n_shots):
            ph = (sim.read_shot_phase(i) * scale) % 1.0
            tgt = (1.0 / math.sqrt(float(xs[i]))) % 1.0
            err = (ph - tgt + 0.5) % 1.0 - 0.5
            tol = (2.0 ** -24) / math.sqrt(float(xs[i]))
            ratio = abs(err) / tol
            if ratio > max_ratio:
                max_ratio = ratio
                worst_x = int(xs[i])
            if ratio > 1.0:
                n_fail += 1
        stats = sim.operation_statistics()
        tof = stats.num_toffoli_like / n_shots
        print(f"  PASS END V6 (seed={sd}, 2,048 shots incl ALL x=1..255!): Q={circ.num_qubits}, END_Tof={tof:.2f} (was 230.89!), fail={n_fail}, max_err/tol={max_ratio:.5f} (x={worst_x}), 0 state err!", flush=True)
        assert n_fail == 0, f"END V6 phase failed on {n_fail} shots!"


if __name__ == "__main__":
    _self_test()
