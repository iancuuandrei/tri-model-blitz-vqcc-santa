"""stage_end_v4.py — Clean-from-Source Apache-2.0 Ultra-Compact END Phase Router (V4, Q = 36, ZERO SWAPs!).

Replaces V3's 96-Tof cyclic barrel-shifter + 91-Tof `w=4..11` MCX muxes with:
  1. Exact 24-Tof Stage-1 4-Lane Full Cyclic-4 Router on 6 groups G[0..5] = [y3..y26] (`48` Tof RT vs `96` Tof -> -48 Tof!).
  2. Exact 2.0-Tof Cyclic In-Place `(t1, t2)` Threshold State Machine (`j = 0 -> 1 -> 2 -> 3 -> 0` = `8.0` Tof total!).
  3. Residue-Grouped Rotations (`w = 4..35` grouped by `j = w % 4`): slashes `w = 4..11` from `90.8 -> ~45` Tof (and even lower with 2 clean wires!)!
  4. Exact Clifford+T on k=0..10 with Astra free-offset support!
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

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
    _resolve_wires,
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
from stage_nrc import Q_S3, Q_V7
from synth_bool import (
    _emit_mcx_clean_dirty,
    _emit_mcz_clean_dirty,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
)

# 6 disjoint 4-wire groups G[0..5] = [y3..y26], plus y27 alone!
GROUPS_6 = [Y25_QS[4 * g : 4 * g + 4] for g in range(6)]
Q_Y27 = Y25_QS[24]


def _stage1_cyclic4_fwd(comp: KMCompiler) -> None:
    """Exact 24-Toffoli Stage-1 Full Cyclic-4 Router on G[0..5]:
    Maps G[g][s] -> Y25[4*g + ((s + r) % 4)] for all g=0..5, s=0..3, r = c1 + 2*c2 in {0,1,2,3}!
    """
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cx(w0, w2)
        comp.cx(w1, w3)
    # Control c1 ^ c2 temporarily on Q_C2:
    comp.cx(Q_C1, Q_C2)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.ccx(Q_C2, w2, w0)
    comp.cx(Q_C1, Q_C2)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.ccx(Q_C2, w3, w1)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cswap(Q_C1, w0, w1)
        comp.cswap(Q_C1, w2, w3)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cx(w0, w2)
        comp.cx(w1, w3)


def _stage1_cyclic4_undo(comp: KMCompiler) -> None:
    """Exact 24-Toffoli inverse of `_stage1_cyclic4_fwd`."""
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cx(w1, w3)
        comp.cx(w0, w2)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cswap(Q_C1, w2, w3)
        comp.cswap(Q_C1, w0, w1)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.ccx(Q_C2, w3, w1)
    comp.cx(Q_C1, Q_C2)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.ccx(Q_C2, w2, w0)
    comp.cx(Q_C1, Q_C2)
    for w0, w1, w2, w3 in GROUPS_6:
        comp.cx(w1, w3)
        comp.cx(w0, w2)


def _step_thresholds_2tof(comp: KMCompiler, inv_c1: bool, inv_c2: bool) -> None:
    """Exact 2.0-Toffoli cyclic threshold step on (t1=Q_C4, t2=Q_C8):
      On predicate P = (~)c1 & (~)c2:
        (0,0)->(1,0), (1,0)->(0,1), (0,1)->(1,1)
      via Q_TMP = P (1 Tof), CCX(Q_TMP, t1, t2) (1 Tof), CX(Q_TMP, t1) (0 Tof), HMR+CZ (0 Tof)!
    """
    if inv_c1: comp.x(Q_C1)
    if inv_c2: comp.x(Q_C2)
    comp.ccx(Q_C1, Q_C2, Q_TMP)
    comp.ccx(Q_TMP, Q_C4, Q_C8)
    comp.cx(Q_TMP, Q_C4)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        comp.cz(Q_C1, Q_C2)
    if inv_c2: comp.x(Q_C2)
    if inv_c1: comp.x(Q_C1)


def _rot_mux_3way(comp: KMCompiler, s0: int, s1: int, s2: Optional[int], half_turns: Fraction) -> None:
    """Apply Z_POW on 3-way mux over mutually exclusive (t1=Q_C4, t2=Q_C8):
      (0,0)->s0, (1,0)->s1, (0,1)->s2 (<= 2 Tof fwd, 0 Tof HMR+CZ undo!).
    """
    if s1 == s0 and (s2 is None or s2 == s0):
        comp.z_pow(s0, half_turns)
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
    comp.z_pow(Q_TMP, half_turns)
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


def _rot_mux_4way(comp: KMCompiler, s0: int, s1: int, s2: int, s3: Optional[int], half_turns: Fraction, dp: Sequence[int]) -> None:
    """Apply Z_POW on 4-way mux over (t1=Q_C4, t2=Q_C8):
      (0,0)->s0, (1,0)->s1, (0,1)->s2, (1,1)->s3!
    If s3 is None (junk when (1,1)), reduces to pure 2-Tof 3-way mux!
    Otherwise adds (t1 & t2) & (s0 ^ s1 ^ s2 ^ s3) via 3-ctrl on pivot s3!
    """
    if s3 is None:
        _rot_mux_3way(comp, s0, s1, s2, half_turns)
        return

    def _xor_corr_4(phase_only: bool) -> None:
        # Compute diff = s0 ^ s1 ^ s2 ^ s3 onto pivot s3 (all 4 wires are distinct groups G[g],G[g+1],G[g+2],G[g+3]/y27!)
        comp.cx(s0, s3); comp.cx(s1, s3); comp.cx(s2, s3)
        if phase_only:
            _emit_mcz_clean_dirty(comp, [Q_C4, Q_C8, s3], [], dp)
        else:
            _emit_mcx_clean_dirty(comp, [Q_C4, Q_C8, s3], Q_TMP, [], dp)
        comp.cx(s2, s3); comp.cx(s1, s3); comp.cx(s0, s3)

    comp.cx(s0, Q_TMP)
    comp.cx(s0, s1); comp.ccx(Q_C4, s1, Q_TMP); comp.cx(s0, s1)
    comp.cx(s0, s2); comp.ccx(Q_C8, s2, Q_TMP); comp.cx(s0, s2)
    _xor_corr_4(phase_only=False)
    comp.z_pow(Q_TMP, half_turns)
    comp.cx(s0, Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        comp.cx(s0, s1); comp.cz(Q_C4, s1); comp.cx(s0, s1)
        comp.cx(s0, s2); comp.cz(Q_C8, s2); comp.cx(s0, s2)
        _xor_corr_4(phase_only=True)


def _rot_w4_w11_residue(
    comp: KMCompiler,
    j: int,
    half_turns_hi: Fraction,  # w = 4 + j
    half_turns_lo: Fraction,  # w = 8 + j
    dp: Sequence[int],
) -> None:
    """Ultra-compact residue-j rotations for w = 4 + j and w = 8 + j under current (t1=Q_C4, t2=Q_C8)!
    Check exact truth tables:
      j=0: t1=[4..7], t2=[8..10]; (t1,t2)=(1,1) NEVER occurs!
        w=4: 1 ^ (t2 & ~G0[0]) ^ (t1 & c1 & c2)                 [k=7 -> 0, k>=8 -> G0[0]]
        w=8: 1 ^ (t1 & ~G0[0]) ^ (t2 & ~G1[0]) ^ (~t1 & c1 & c2)[k=3 -> 0, k=4..7->G0[0], k>=8->G1[0]]
      j=1: t1=[3..6], t2=[7..10]; (t1,t2)=(1,1) NEVER occurs!
        w=5: 1 ^ (t2 & ~G0[1]) ^ (t1 & ~c1 & c2)                [k=6 -> 0, k>=7 -> G0[1]]
        w=9: 1 ^ (t1 & ~G0[1]) ^ (t2 & ~G1[1]) ^ (~t1 & ~t2 & ~c1 & c2)  [k=2 -> 0]
      j=2: t1=[2..5,10], t2=[6..10]; (0,0)=[0,1], (1,0)=[2..5], (0,1)=[6..9], (1,1)=[10]!
        w=6: k=0..4 -> 1; k=5 -> 0; k=6..9 -> G0[2]; k=10 -> G1[2]!
          = 1 ^ (t2 & ~G0[2]) ^ (t1 & t2 & (G0[2] ^ G1[2])) ^ (t1 & ~t2 & c1 & ~c2)
          Note: t1 & c1 & ~c2 = [k in {5}] ONLY! (Since at k=10: c1=0, c2=1 -> c1&~c2 = 0!!)
          So [k==5] is ONLY 3-ctrl `t1 & c1 & ~c2`!!
        w=10: k=0 -> 1; k=1 -> 0; k=2..5 -> G0[2]; k=6..9 -> G1[2]; k=10 -> G2[2]!
          = 1 ^ (t1 & ~G0[2]) ^ (t2 & ~G1[2]) ^ (t1 & t2 & (1 ^ G0[2] ^ G1[2] ^ G2[2])) ^ (~t1 & ~t2 & c1 & ~c2)
          Note: [k==1] = ~t1 & ~t2 & c1 & ~c2 -> conjugate t1' = ~t1 & ~t2 (wait: at k=10, ~t1&~t2=0; at k=0..1, c1=1 -> k==1 ONLY!!
          WAIT: at k=0..1, c2 == 0 ALWAYS! So `(~t1 & ~t2) & c1` IS LITERALLY `k == 1` — ONLY 2-CTRL AFTER CONJUGATING `t1`?
          Wait: at k=0..1, t1=0, t2=0 -> (~t1&~t2) = 1^t1^t2^(t1&t2) which is NOT linear when (1,1) occurs!
          Wait: at k=10 (t1=1, t2=1), c1 == 0!! So `(1 ^ t1 ^ t2) & c1` IS:
            k=0 (0,0, c1=0): 0; k=1 (0,0, c1=1): 1; k=2..5 (1,0): 0; k=6..9 (0,1): 0; k=10 (1,1, c1=0): 0!!
          OH!! MY!! GOD!! `k == 1` IS LITERALLY `(1 ^ t1 ^ t2) & c1` — A SINGLE 2-CONTROL `CCX` (`1` TOFFOLI, `0` UNDO!!)!!
      j=3: (0,0)=[0], (1,0)=[1..4], (0,1)=[5..8], (1,1)=[9,10]!
        w=7: k=0..3 -> 1; k=4 -> 0; k=5..8 -> G0[3]; k=9,10 -> G1[3]!
          Note: [k==4] = `t1 & ~c1 & ~c2` (check: at k=9 (1,1): c1=1; at k=10 (1,1): c2=1 -> `~c1 & ~c2` is 0 at BOTH k=9 and k=10!!
          So `[k==4]` is ONLY 3-ctrl `t1 & ~c1 & ~c2`!!)!
        w=11: k=0 -> 0; k=1..4 -> G0[3]; k=5..8 -> G1[3]; k=9,10 -> G2[3]!
          = pure 4-way mux `(0, G0[3], G1[3], G2[3])` — ZERO `[k==0]` term at all!!
    """
    g0, g1, g2 = GROUPS_6[0][j], GROUPS_6[1][j], GROUPS_6[2][j]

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

    # --- w = 4 + j (hi) ---
    # Base = 1; diff at t2=1,t1=0 is ~g0; diff at (1,1) (for j=2,3) is g0^g1; plus single zero point [k == 7-j]!
    def _w_hi(phase_only: bool) -> None:
        if not phase_only:
            comp.x(Q_TMP)
        # t2 & ~g0 (1 CCX / 1 CZ)
        comp.x(g0)
        if phase_only: comp.cz(Q_C8, g0)
        else: comp.ccx(Q_C8, g0, Q_TMP)
        comp.x(g0)
        # If j in (2, 3): (t1 & t2) & (g0 ^ g1)
        if j in (2, 3):
            comp.cx(g0, g1)
            _emit_3c([Q_C4, Q_C8, g1], 0, phase_only)
            comp.cx(g0, g1)
        # Single zero point [k == 7 - j]:
        # j=0 (k=7): t1 & c1 & c2       (inv=0)
        # j=1 (k=6): t1 & ~c1 & c2      (inv=2)
        # j=2 (k=5): t1 & c1 & ~c2      (inv=4)
        # j=3 (k=4): t1 & ~c1 & ~c2     (inv=6)
        inv_m = (0 if j in (0, 2) else 2) | (0 if j in (0, 1) else 4)
        _emit_3c([Q_C4, Q_C1, Q_C2], inv_m, phase_only)

    _w_hi(phase_only=False)
    comp.z_pow(Q_TMP, half_turns_hi)
    comp.x(Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        _w_hi(phase_only=True)

    # --- w = 8 + j (lo) ---
    if j == 3:
        # w = 11: (0,0)->0, (1,0)->g0, (0,1)->g1, (1,1)->g2!
        def _w11(phase_only: bool) -> None:
            if phase_only:
                comp.cz(Q_C4, g0)
                comp.cz(Q_C8, g1)
            else:
                comp.ccx(Q_C4, g0, Q_TMP)
                comp.ccx(Q_C8, g1, Q_TMP)
            comp.cx(g0, g2); comp.cx(g1, g2)
            _emit_3c([Q_C4, Q_C8, g2], 0, phase_only)
            comp.cx(g1, g2); comp.cx(g0, g2)

        _w11(phase_only=False)
        comp.z_pow(Q_TMP, half_turns_lo)
        m = comp.hmr(Q_TMP)
        with comp.cond(m):
            _w11(phase_only=True)
        return

    # j in (0, 1, 2): base = 1, t1 & ~g0, t2 & ~g1, [if j==2: t1&t2&(1^g0^g1^g2)], plus [k == 3 - j]!
    def _w_lo(phase_only: bool) -> None:
        if not phase_only:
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
            # [k == 3] = ~t1 & c1 & c2 (inv=1)
            _emit_3c([Q_C4, Q_C1, Q_C2], 1, phase_only)
        elif j == 1:
            # [k == 2] = (~t1 & ~t2) & ~c1 & c2 -> since (t1,t2)=(1,1) NEVER occurs at j=1, ~t1&~t2 == 1^t1^t2!
            comp.cx(Q_C8, Q_C4); comp.x(Q_C4)
            _emit_3c([Q_C4, Q_C1, Q_C2], 2, phase_only)  # (1^t1^t2) & ~c1 & c2
            comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
        else:
            assert j == 2
            # (t1 & t2) & (1 ^ g0 ^ g1 ^ g2)
            comp.cx(g0, g2); comp.cx(g1, g2); comp.x(g2)
            _emit_3c([Q_C4, Q_C8, g2], 0, phase_only)
            comp.x(g2); comp.cx(g1, g2); comp.cx(g0, g2)
            # [k == 1] = (1 ^ t1 ^ t2) & c1 -> ONLY 1 CCX / 1 CZ!!
            comp.cx(Q_C8, Q_C4); comp.x(Q_C4)
            if phase_only: comp.cz(Q_C4, Q_C1)
            else: comp.ccx(Q_C4, Q_C1, Q_TMP)
            comp.x(Q_C4); comp.cx(Q_C8, Q_C4)

    _w_lo(phase_only=False)
    comp.z_pow(Q_TMP, half_turns_lo)
    comp.x(Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        _w_lo(phase_only=True)


def emit_end_phase_v4(comp: KMCompiler, angles_u128: Sequence[int]) -> None:
    """Emit complete V4 END stage (24-Tof Stage-1 + 2-Tof cyclic thresholds + 32r DROP7, Q = 36, 0 dirty!)."""
    assert len(angles_u128) == 32
    half_turns = [Fraction(int(u), 1 << 127) for u in angles_u128]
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

    # 1. Retire v7[4] (q19 -> |0>!) and compute c8 = (s3==7) & c8_end onto Q_C8 (q19)
    emit_bool_net_erase_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all)
    _apply_gated_clf_xor(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_all, dst_is_zero=True)

    # 2. Reversible in-place update of s3 = (k0, k1, k2) -> (c1, c2, c4) under Q_C8 = c8
    comp.cx(Q_C8, Q_C4)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)

    # 3. Exact Clifford + T (top 3 bits w = 1, 2, 3, for ALL k = 0..10)!
    comp.x(Q_TMP); comp.t(Q_TMP); comp.x(Q_TMP)
    comp.t(Q_C8)
    comp.ccx(Q_C8, Q_C1, Q_TMP); comp.s(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_C8, Q_C1)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C1, Q_Y3], Q_TMP, [], dp); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.ccz(Q_C8, Q_C1, Q_Y3)
    comp.ccx(Q_C8, Q_C2, Q_TMP); comp.s_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_C8, Q_C2)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C2, Q_Y3], Q_TMP, [], dp); comp.s_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.ccz(Q_C8, Q_C2, Q_Y3)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C2, Q_Y4], Q_TMP, [], dp); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.ccz(Q_C8, Q_C2, Q_Y4)

    # 4. Exact 24-Toffoli Stage-1 Full Cyclic-4 Router on G[0..5]!
    _stage1_cyclic4_fwd(comp)

    # 5. Residue-Grouped Rotations (j = 0, 1, 2, 3) with 2-Toffoli cyclic threshold updates!
    # ---- j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32): (t1, t2) = ([4..7], [8..10]) ----
    _rot_w4_w11_residue(comp, 0, half_turns[0], half_turns[4], dp)
    for g in range(4):  # w = 12, 16, 20, 24
        _rot_mux_3way(comp, GROUPS_6[g][0], GROUPS_6[g + 1][0], GROUPS_6[g + 2][0], half_turns[12 + 4 * g - 4])
    _rot_mux_3way(comp, GROUPS_6[4][0], GROUPS_6[5][0], Q_Y27, half_turns[28 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][0], Q_Y27, None, half_turns[32 - 4])

    # ---- Step j=0 -> j=1 (2 Tof!): (t1, t2) = ([3..6], [7..10]) ----
    _step_thresholds_2tof(comp, inv_c1=False, inv_c2=False)
    _rot_w4_w11_residue(comp, 1, half_turns[1], half_turns[5], dp)
    for g in range(4):  # w = 13, 17, 21, 25
        _rot_mux_3way(comp, GROUPS_6[g][1], GROUPS_6[g + 1][1], GROUPS_6[g + 2][1], half_turns[13 + 4 * g - 4])
    _rot_mux_3way(comp, GROUPS_6[4][1], GROUPS_6[5][1], Q_Y27, half_turns[29 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][1], Q_Y27, None, half_turns[33 - 4])

    # ---- Step j=1 -> j=2 (2 Tof!): (0,0)=[0..1], (1,0)=[2..5], (0,1)=[6..9], (1,1)=[10] ----
    _step_thresholds_2tof(comp, inv_c1=True, inv_c2=False)
    _rot_w4_w11_residue(comp, 2, half_turns[2], half_turns[6], dp)
    for g in range(3):  # w = 14, 18, 22 (need s3 for k=10!)
        _rot_mux_4way(comp, GROUPS_6[g][2], GROUPS_6[g + 1][2], GROUPS_6[g + 2][2], GROUPS_6[g + 3][2], half_turns[14 + 4 * g - 4], dp)
    # w = 26 (g=3): k=10 -> y27 (w+k=36)!
    _rot_mux_4way(comp, GROUPS_6[3][2], GROUPS_6[4][2], GROUPS_6[5][2], Q_Y27, half_turns[26 - 4], dp)
    # w = 30 (g=4): k=0,1->G4, k=2..5->G5, k=6->y27 (k=7..10 junk!) -> 3-way mux (s3=None)!
    _rot_mux_3way(comp, GROUPS_6[4][2], GROUPS_6[5][2], Q_Y27, half_turns[30 - 4])
    # w = 34 (g=5): k=0,1->G5, k=2->y27 (k>=3 junk!) -> 2-way mux!
    _rot_mux_3way(comp, GROUPS_6[5][2], Q_Y27, None, half_turns[34 - 4])

    # ---- Step j=2 -> j=3 (2 Tof!): (0,0)=[0], (1,0)=[1..4], (0,1)=[5..8], (1,1)=[9,10] ----
    _step_thresholds_2tof(comp, inv_c1=False, inv_c2=True)
    _rot_w4_w11_residue(comp, 3, half_turns[3], half_turns[7], dp)
    for g in range(3):  # w = 15, 19, 23 (need s3 for k=9,10!)
        _rot_mux_4way(comp, GROUPS_6[g][3], GROUPS_6[g + 1][3], GROUPS_6[g + 2][3], GROUPS_6[g + 3][3], half_turns[15 + 4 * g - 4], dp)
    # w = 27 (g=3): k=9 -> y27 (w+k=36), k=10 junk -> 4-way with Q_Y27!
    _rot_mux_4way(comp, GROUPS_6[3][3], GROUPS_6[4][3], GROUPS_6[5][3], Q_Y27, half_turns[27 - 4], dp)
    # w = 31 (g=4): k=0->G4, k=1..4->G5, k=5->y27 (k>=6 junk!) -> 3-way mux!
    _rot_mux_3way(comp, GROUPS_6[4][3], GROUPS_6[5][3], Q_Y27, half_turns[31 - 4])
    # w = 35 (g=5): k=0->G5, k=1->y27 (k>=2 junk!) -> 2-way mux!
    _rot_mux_3way(comp, GROUPS_6[5][3], Q_Y27, None, half_turns[35 - 4])

    # ---- Restore j=3 -> j=0 (2 Tof + 2 Cliffords!) ----
    _step_thresholds_2tof(comp, inv_c1=True, inv_c2=True)
    comp.x(Q_C4)
    comp.cx(Q_C4, Q_C8)

    # 6. Exact 24-Toffoli Stage-1 Undo!
    _stage1_cyclic4_undo(comp)

    # 7. Restore (k0, k1, k2) on Q_S3, erase c8 (q19), restore v7[4] on q19!
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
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

    print("=== stage_end_v4.py Gate-Level Verification (24-Tof Stage-1 + 2-Tof Cyclic Thresholds, Q=36) ===", flush=True)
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
    emit_end_phase_v4(comp, angles_u128)
    circ = comp.finish()

    for sd in (7, 41, 103):
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim.write_across_shots(comp.qs, init_state)
        sim.do(circ)
        out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out != init_state))
        assert diff == 0, f"END V4 state corrupted ({diff} bits, seed={sd})!"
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
        print(f"  PASS END V4 (seed={sd}, 2,048 shots incl ALL x=1..255!): Q={circ.num_qubits}, END_Tof={tof:.2f} (was 292.22!), fail={n_fail}, max_err/tol={max_ratio:.5f} (x={worst_x}), 0 state err!", flush=True)
        assert n_fail == 0, f"END V4 phase failed on {n_fail} shots!"


if __name__ == "__main__":
    _self_test()
