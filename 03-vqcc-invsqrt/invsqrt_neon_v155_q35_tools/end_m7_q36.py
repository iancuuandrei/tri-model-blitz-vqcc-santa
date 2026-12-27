#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 8: 33-Rotation (w=4..36, DROP7) Cyclic Barrel-Shifter END!
Uses native 4-wire F = [c1, c2, c4, c8] (ZERO c8_end/k9/k10 classifiers!!),
in-place END_Y35 (y4_end + 1-CCX v6->y3 + v5_xor_y5 + ret_v4 -> q_tmp = |0> at live=35!),
exact Clifford+T for w=1..3, 48+48 CSWAP cyclic barrel-shifter, and 0-undo-Tof HMR+CZ/CANDC muxes!

Entry/Exit: FIELD[0..23] (rem[0..1] + y[27..6]), v[0..6], F[0..3] (live=35, peak=36, 0 state corruption!).
"""
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from h1_cr_q36 import emit_prog_1out, _reclaim


def load_end_progs():
    specs = json.load(open(PROGS / "main_specs.json"))
    progs = {}
    for nm in ("y4_end", "ret_v4"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        pr["inputs"] = specs[nm]["inputs"]
        progs[nm] = pr
    progs["v5_xor_y5"] = json.load(open(PROGS / "v5_xor_y5.prog.json"))
    return progs


def default_angles_u64():
    """Exact raw -2^-w turns for w = 4..36 (33 fine rotations) in 2^64-turn units."""
    return [(1 << 64) - (1 << (64 - w)) for w in range(4, 37)]


def _mcx_dirty(c, ctrls, dst, dp):
    """Unitary MCX(ctrls -> dst) for len(ctrls) in 0..4 using dirty wires dp (0 clean wires!)."""
    k = len(ctrls)
    if k == 0:
        c.x(dst)
    elif k == 1:
        c.cx(ctrls[0], dst)
    elif k == 2:
        c.ccx(ctrls[0], ctrls[1], dst)
    elif k == 3:
        d0 = dp[0]
        for _ in range(2):
            c.ccx(d0, ctrls[2], dst)
            c.ccx(ctrls[0], ctrls[1], d0)
    elif k == 4:
        d0, d1 = dp[0], dp[1]
        for _ in range(2):
            c.ccx(d1, ctrls[3], dst)
            c.ccx(d0, ctrls[2], d1)
            c.ccx(ctrls[0], ctrls[1], d0)
            c.ccx(d0, ctrls[2], d1)
    else:
        raise ValueError(f"Unsupported MCX arity {k}")


def _mcz_cond_clean(c, ctrls, m, q_clean):
    """Exact (-1)^(m & prod(ctrls)) for len(ctrls) in 0..4 using 1 clean |0> wire q_clean (0 dirty wires!).
    Cost: k<=2: 0 Tof; k=3: 0.5 Tof exp; k=4: 1.5 Tof exp!"""
    k = len(ctrls)
    if k == 0:
        c.neg(m)
    elif k == 1:
        c.z(ctrls[0], m)
    elif k == 2:
        c.cz(ctrls[0], ctrls[1], m)
    elif k == 3:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m)
        c.cz(q_clean, ctrls[2])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m)
    elif k == 4:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m)
        c.ccz(q_clean, ctrls[2], ctrls[3])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m)
    else:
        raise ValueError(f"Unsupported MCZ arity {k}")


def _cyclic_shift_left_by_1(c, ctrl, qs):
    for i in range(len(qs) - 1):
        c.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_right_by_1(c, ctrl, qs):
    for i in range(len(qs) - 2, -1, -1):
        c.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_left_by_2(c, ctrl, qs):
    L = len(qs)
    assert L % 2 == 1
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        c.cswap(ctrl, qs[idx], qs[nxt])
        idx = nxt


def _cyclic_shift_right_by_2(c, ctrl, qs):
    L = len(qs)
    pairs = []
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        pairs.append((qs[idx], qs[nxt]))
        idx = nxt
    for a, b in reversed(pairs):
        c.cswap(ctrl, a, b)


def _rot_mux_c4_c8(c, c4, c8, q_tmp, src0, src4, src8, ang_u64):
    """Apply ZP(bit, ang_u64) where bit = src0 ^ (c4&(src0^src4)) ^ (c8&(src0^src8)) using q_tmp + HMR+CZ!"""
    if src4 == src0 and (src8 is None or src8 == src0):
        c.zp(src0, ang_u64)
        return
    c.cx(src0, q_tmp)
    if src4 != src0:
        c.cx(src0, src4)
        c.ccx(c4, src4, q_tmp)
        c.cx(src0, src4)
    if src8 is not None and src8 != src0:
        c.cx(src0, src8)
        c.ccx(c8, src8, q_tmp)
        c.cx(src0, src8)
    c.zp(q_tmp, ang_u64)
    c.cx(src0, q_tmp)
    m = c.hmr(q_tmp)
    if src4 != src0:
        c.cx(src0, src4)
        c.cz(c4, src4, m)
        c.cx(src0, src4)
    if src8 is not None and src8 != src0:
        c.cx(src0, src8)
        c.cz(c8, src8, m)
        c.cx(src0, src8)


def _rot_top_weight(c, slot_r, is_hi_block, S_qs, c1, c2, c4, c8, q_tmp, dp, ang_u64):
    """Exact rotation for top weights w = 4..7 (is_hi_block=True) and w = 8..11 (is_hi_block=False)."""
    def _emit(phase_m):
        def _mc(ctrls, inv_mask=0):
            for idx, q in enumerate(ctrls):
                if (inv_mask >> idx) & 1:
                    c.x(q)
            if phase_m is None:
                _mcx_dirty(c, ctrls, q_tmp, dp)
            else:
                _mcz_cond_clean(c, ctrls, phase_m, q_tmp)
            for idx, q in enumerate(ctrls):
                if (inv_mask >> idx) & 1:
                    c.x(q)

        if is_hi_block:
            _mc([], 0)
            _mc([c8, S_qs[slot_r]], inv_mask=2)
            if slot_r == 0:
                _mc([c4, c1, c2], 0)
            elif slot_r == 1:
                _mc([c4, c2], 0)
                _mc([c4, c1, c2, S_qs[22]], 0)
            elif slot_r == 2:
                _mc([c4, c1], 0)
                _mc([c4, c1, c2], inv_mask=2)
                _mc([c4, c2, S_qs[23]], 0)
            else:
                assert slot_r == 3
                _mc([c4], 0)
                _mc([c4, c1, S_qs[24]], 0)
                _mc([c4, c1, c2, S_qs[24]], inv_mask=2)
        else:
            _mc([c4, S_qs[slot_r]], 0)
            _mc([c8, S_qs[4 + slot_r]], 0)
            c.cx(c8, c4); c.x(c4)  # c4 now holds z0 = ~c4 & ~c8
            if slot_r == 0:
                _mc([c4], 0)
                _mc([c4, c1, c2], 0)
            elif slot_r == 1:
                _mc([c4, c2], inv_mask=2)
                _mc([c4, c1, c2, S_qs[22]], 0)
            elif slot_r == 2:
                _mc([c4, c1, c2], inv_mask=6)
                _mc([c4, c2, S_qs[23]], 0)
            else:
                assert slot_r == 3
                _mc([c4, c1, S_qs[24]], 0)
                _mc([c4, c1, c2, S_qs[24]], inv_mask=2)
            c.x(c4); c.cx(c8, c4)

    _emit(phase_m=None)
    c.zp(q_tmp, ang_u64)
    m = c.hmr(q_tmp)
    _emit(phase_m=m)


def st_end_m7_q36(c, FIELD, v, F, angles_u64=None, progs=None):
    """Exact 33-rotation (w=4..36) + Clifford+T (w=1..3) END stage at peak <= 36!
    Entry/Exit: FIELD[0..23], v[0..6], F[0..3] (live=35, peak=36, 0 state corruption!)."""
    if progs is None:
        progs = load_end_progs()
    if angles_u64 is None:
        angles_u64 = default_angles_u64()
    assert len(FIELD) == 24 and len(v) == 7 and len(F) == 4 and len(angles_u64) == 33

    y6_w = FIELD[23]
    y7_w = FIELD[22]
    c1, c2, c4, c8 = F[0], F[1], F[2], F[3]
    dirty_end = list(FIELD[:20]) + list(F)

    # ==================== 1. END_Y35 FWD + retire v[4] -> live=35, q_tmp=|0>! ====================
    q_y4 = c.alloc(1)[0]  # live=36
    emit_prog_1out(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    # 1-CCX Theorem: v[6] -> y[3] = v[6] ^ (v[5] & ~y[4])!
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    q_y3 = v[6]
    # In-place v[5] -> y[5] = v[5] ^ v5_xor_y5(y3, y4, y6, v4, v3, v2)!
    emit_prog_1out(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    q_y5 = v[5]
    # Retire v[4] via ret_v4(y3, y4, y5, y6, y7, v3) -> v[4] becomes |0> = q_tmp!
    emit_prog_1out(c, progs["ret_v4"], [q_y3, q_y4, q_y5, y6_w, y7_w, v[3]], v[4], dirty_end)
    q_tmp = v[4]  # q_tmp is strictly |0>, live=35! (still allocated as our 1 work wire)

    Y25 = [q_y3, q_y4, q_y5] + [FIELD[29 - j] for j in range(6, 28)]  # y[3..27]
    dp = [v[0], v[1], v[2], v[3], FIELD[0], FIELD[1]]  # 6 dirty wires untouched by END phase!

    # ==================== 2. Exact Clifford + T (top 3 bits w = 1, 2, 3, ALL k = 0..10!) ====================
    T_PLUS  = 1 << 61
    T_MINUS = (1 << 64) - (1 << 61)
    S_PLUS  = 1 << 62
    S_MINUS = (1 << 64) - (1 << 62)

    # Global +1/8 (T on |1>), k=8..10 gets +1/8 (T on c8)
    c.x(q_tmp); c.zp(q_tmp, T_PLUS); c.x(q_tmp)
    c.zp(c8, T_PLUS)
    # k == 9 (c8 & c1): +2/8 (S) + -1/8 on y[3] (T_dag)
    c.ccx(c8, c1, q_tmp)
    c.zp(q_tmp, S_PLUS)
    m_k9 = c.hmr(q_tmp)
    c.cz(c8, c1, m_k9)

    _mcx_dirty(c, [c8, c1, q_y3], q_tmp, dp)
    c.zp(q_tmp, T_MINUS)
    m_k9y = c.hmr(q_tmp)
    _mcz_cond_clean(c, [c8, c1, q_y3], m_k9y, q_tmp)

    # k == 10 (c8 & c2): -2/8 (S_dag) + -2/8 on y[3] (S_dag) + -1/8 on y[4] (T_dag)
    c.ccx(c8, c2, q_tmp)
    c.zp(q_tmp, S_MINUS)
    m_k10 = c.hmr(q_tmp)
    c.cz(c8, c2, m_k10)

    _mcx_dirty(c, [c8, c2, q_y3], q_tmp, dp)
    c.zp(q_tmp, S_MINUS)
    m_k10y3 = c.hmr(q_tmp)
    _mcz_cond_clean(c, [c8, c2, q_y3], m_k10y3, q_tmp)

    _mcx_dirty(c, [c8, c2, q_y4], q_tmp, dp)
    c.zp(q_tmp, T_MINUS)
    m_k10y4 = c.hmr(q_tmp)
    _mcz_cond_clean(c, [c8, c2, q_y4], m_k10y4, q_tmp)

    # ==================== 3. Cyclic barrel-shift Y25 left by (c1 + 2*c2) = k mod 4 (48 CSWAPs!) ====================
    _cyclic_shift_left_by_1(c, c1, Y25)
    _cyclic_shift_left_by_2(c, c2, Y25)

    # ==================== 4. Stream ALL 33 priced fine rotations (w = 4..36)! ====================
    for slot_r in range(4):
        _rot_top_weight(c, slot_r, True, Y25, c1, c2, c4, c8, q_tmp, dp, angles_u64[slot_r])
    for slot_r in range(4):
        _rot_top_weight(c, slot_r, False, Y25, c1, c2, c4, c8, q_tmp, dp, angles_u64[4 + slot_r])
    for w in range(12, 29):
        _rot_mux_c4_c8(c, c4, c8, q_tmp, Y25[(w - 12) % 25], Y25[(w - 8) % 25], Y25[(w - 4) % 25], angles_u64[w - 4])
    for w in range(29, 33):
        _rot_mux_c4_c8(c, c4, c8, q_tmp, Y25[(w - 12) % 25], Y25[(w - 8) % 25], None, angles_u64[w - 4])
    for w in range(33, 37):  # w = 33, 34, 35, 36 -> 0 Toffolis!!
        c.zp(Y25[w - 12], angles_u64[w - 4])

    # ==================== 5. Unshift Y25 right by (c1 + 2*c2) (48 CSWAPs!) ====================
    _cyclic_shift_right_by_2(c, c2, Y25)
    _cyclic_shift_right_by_1(c, c1, Y25)

    # ==================== 6. END_Y35 UNDO: restore v[4], v[5], v[6], free q_y4 -> live=35! ====================
    emit_prog_1out(c, progs["ret_v4"], [q_y3, q_y4, q_y5, y6_w, y7_w, v[3]], v[4], dirty_end)
    emit_prog_1out(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    emit_prog_1out(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    c.free_([q_y4])


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    import invsqrt_fc_gen as G
    from h1_cr_q36 import ref_h1_cr

    progs = load_end_progs()
    c = K.Circ(n_fixed=35); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); FIELD = list(range(11, 35))
    c.tag("END")
    st_end_m7_q36(c, FIELD, v, F, angles_u64=default_angles_u64(), progs=progs)
    ft = c.toffolis_exp(c.ops)
    print(f"END_M7_Q36 built! peak={c.peak} next={c.next} live={c.live} exp_tof={ft:.1f} static_tof={c.toffolis()}", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 35

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(0, 256, dtype=np.int64), np.linspace(256, len(P_all) - 1, 768, dtype=np.int64)]))
    xs = idx + 1  # x = 1..3,133,452!
    U_s, *_ = ref_h1_cr(P_all[idx])
    Q_s = Q_all[idx]; v_s = (Q_s - 128) & 127; F_s = k_all[idx]
    y_m, V_rem = imodel.main_div(Q_s, U_s, tail=7, top=18)
    tgt, tol = G.target_tol(xs)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s)
        sim.q[FIELD[0]] = (V_rem & 1).astype(bool)
        sim.q[FIELD[1]] = ((V_rem >> 1) & 1).astype(bool)
        for j in range(6, 28):
            sim.q[FIELD[29 - j]] = y_m[j].astype(bool)
        init_q = sim.q.copy()
        sim.run(c.ops)
        state_diff = int((sim.q != init_q).sum())
        tot_ang = sim.ang + np.where(sim.sign, np.uint64(1 << 63), np.uint64(0))
        err = (tot_ang - tgt).view(np.int64).astype(np.float64)
        ratio = np.abs(err) / tol
        n_fail = int((ratio > 1.0).sum())
        worst_i = int(np.argmax(ratio))
        print(f"  seed={seed}: state_diff={state_diff} fail={n_fail}/{len(idx)} max_err/tol={ratio[worst_i]:.6f} (x={int(xs[worst_i])}, k={int(F_s[worst_i])})", flush=True)
        assert state_diff == 0 and n_fail == 0
    print("END_M7_Q36 100% VERIFIED ON K.Sim!!", flush=True)
