#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 7 V2: Ultra-Lean 24-Wire MAIN Division!
Upgrades over V1 (1,155 Tof -> ~595 Tof, -560 Tof!):
  1. GF(2)-reduced programs + 0.5x HMR+ESOP phase erasure on ALL 4 framing steps (t=16, 15, 14, post14),
     wrapped in BBEG/BEND so BOTH fwd & undo use 0.5x HMR+ESOP!
  2. Ultra-fast _emit_y6_into with 0.5x HMR+ESOP erasure on t_m (59 Tof vs 152 Tof!).
  3. FCPOL + C1UNDO + C1ADD (c1_add at C=1 on t=18..13 & C=2 hybrid/c1_add on t=12..-7!).
  4. Verified bit-exact against imodel.main_div(Q, U, tail=7, top=18) on K.Sim (2 seeds)!
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["C1ADD"] = "1"
os.environ["C1UNDO"] = "1"
os.environ["C1CCZ"] = "1"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fw_fcpol as P
import invsqrt_fw_c1add as C1
from h1_cr_q36 import _reclaim
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase

_PATCHED = False


def apply_c1_patches():
    global _PATCHED
    if not _PATCHED:
        P.apply()
        C1.apply(A, NW)
        C1.apply_undo(NW)
        _PATCHED = True


def load_main_progs_v2():
    specs = json.load(open(PROGS / "main_specs.json"))
    names = ["y3_pre16", "y3_xor_y4_pre15", "y4_xor_y5_pre14", "y5_post14", "y6_v6_0", "y6_v6_1"]
    progs = {}
    for nm in names:
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = specs[nm]["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    return progs


def _c1_add_specs(c, src_specs, tgt, cin=None, top_target=None):
    """Exact 1-clean-wire c1_add wrapper (uses 1 clean wire for top carry -> 1 CCX/bit instead of 2 CCX!).
    Handles ("inv", w) cleanly and appends top_target onto tgt if provided."""
    invs = []
    src = []
    for sp in src_specs:
        if sp == NW.ONE or sp is None:
            src.append(sp)
        elif isinstance(sp, tuple) and sp[0] == "inv":
            invs.append(sp[1])
            src.append(sp[1])
        else:
            src.append(sp)
    full_tgt = list(tgt) + ([top_target] if top_target is not None else [])
    for w in invs:
        c.x(w)
    C1.c1_add(c, src, full_tgt, cin)
    for w in reversed(invs):
        c.x(w)


def _main_digit_spec(pos, t, v):
    i = pos - t
    if i == 0 or i == 8:
        return NW.ONE
    if 1 <= i <= 7:
        return v[i - 1]
    return None


def _emit_frame_block(c, prog, ins, targets, dirty_base, invert_mode):
    """Self-inverse framing block (alloc t_m, compute prog(ins)->t_m, frame targets, HMR+ESOP erase t_m, free t_m)!
    Wrapped in BBEG/BEND so UNDO ALSO uses 0.5x HMR+ESOP erasure (not unitary uncompute)!
      invert_mode == 'pre_neg':  for w in targets: X(w); CX(t_m, w)    [inverse: CX(t_m, w); X(w)]
      invert_mode == 'post_neg': for w in targets: CX(t_m, w); X(w)    [inverse: X(w); CX(t_m, w)]
      invert_mode == 'flip':     for w in targets: CX(t_m, w)          [self-inverse!]
    """
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    t_m = c.alloc(1)[0]
    emit_prog_opt(c, prog, ins, t_m, dirty_base)
    if invert_mode == "pre_neg":
        for w in targets: c.x(w); c.cx(t_m, w)
    elif invert_mode == "post_neg":
        for w in targets: c.cx(t_m, w); c.x(w)
    else:
        for w in targets: c.cx(t_m, w)
    emit_prog_hmr_erase(c, prog, ins, t_m, dirty_base)
    c.free_([t_m])
    c.ops.append(("BEND", bid))

    # Build exact undo block (recomputes t_m, unframes targets, HMR+ESOP erases t_m!)
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    t_u = c.alloc(1)[0]
    emit_prog_opt(c, prog, ins, t_u, dirty_base)
    if invert_mode == "pre_neg":
        for w in targets: c.cx(t_u, w); c.x(w)
    elif invert_mode == "post_neg":
        for w in targets: c.x(w); c.cx(t_u, w)
    else:
        for w in targets: c.cx(t_u, w)
    emit_prog_hmr_erase(c, prog, ins, t_u, dirty_base)
    c.free_([t_u])
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def _emit_y6_into_v2(c, progs, v, y7, dst, dirty_pool):
    """Toggle dst ^= y[6](v[1..6], y7) using 1 clean temp wire + 0.5x HMR+ESOP erasure (~29.5 Tof vs 76 Tof!)."""
    ins = [v[1], v[2], v[3], v[4], v[5], y7]
    t_m = c.alloc(1)[0]
    dp = [w for w in dirty_pool if w not in ins and w != dst and w != t_m and w != v[6]]
    # Branch v6 == 1 (5.0 + 1 + 0.5 = 6.5 Tof!)
    emit_prog_opt(c, progs["y6_v6_1"], ins, t_m, dp)
    c.ccx(v[6], t_m, dst)
    emit_prog_hmr_erase(c, progs["y6_v6_1"], ins, t_m, dp)
    # Branch v6 == 0 (19.0 + 1 + 3.0 = 23.0 Tof!)
    emit_prog_opt(c, progs["y6_v6_0"], ins, t_m, dp)
    c.x(v[6]); c.ccx(v[6], t_m, dst); c.x(v[6])
    emit_prog_hmr_erase(c, progs["y6_v6_0"], ins, t_m, dp)
    c.free_([t_m])


def st_main_m7_q36_v2(c, U, v, F, progs=None):
    """Exact 26-row imodel.main_div(Q, U, tail=7, top=18) at peak <= 36 (~595 Tof total!)."""
    apply_c1_patches()
    if progs is None:
        progs = load_main_progs_v2()
    assert len(U) == 20 and len(v) == 7 and len(F) == 4

    ext = c.alloc(4)
    for w in ext:
        c.cx(U[19], w)
    FIELD = list(U) + ext  # 24 wires: pos 0..23; live = 35 (1 clean wire!)
    dirty_base = list(FIELD[:14]) + list(F)

    def _resolve_in(nm_list):
        return [v[int(nm[1:])] if nm.startswith("v") else FIELD[23] for nm in nm_list]

    # Fused t=18 & t=17 (c1_add at C=1!)
    _c1_add_specs(c, [NW.ONE] + [("inv", v[i]) for i in range(6)], FIELD[17:24])
    _c1_add_specs(c, [NW.ONE] + [("inv", v[i]) for i in range(5)], FIELD[18:24])

    # Row t=16
    _emit_frame_block(c, progs["y3_pre16"], _resolve_in(progs["y3_pre16"]["inputs"]), FIELD[14:23], dirty_base, "pre_neg")
    _c1_add_specs(c, [NW.ONE] + list(v), FIELD[16:24])

    # Row t=15
    _emit_frame_block(c, progs["y3_xor_y4_pre15"], _resolve_in(progs["y3_xor_y4_pre15"]["inputs"]), FIELD[14:23], dirty_base, "flip")
    d_spec = [NW.ONE] + list(v) + [NW.ONE]
    _c1_add_specs(c, d_spec, FIELD[15:24])

    # Row t=14
    _emit_frame_block(c, progs["y4_xor_y5_pre14"], _resolve_in(progs["y4_xor_y5_pre14"]["inputs"]), FIELD[14:23], dirty_base, "flip")
    _c1_add_specs(c, d_spec, FIELD[14:23], top_target=FIELD[23])
    _emit_frame_block(c, progs["y5_post14"], _resolve_in(progs["y5_post14"]["inputs"]), FIELD[14:23], dirty_base, "post_neg")

    # Row t=13 (sign_q = FIELD[23] = y[6], win = FIELD[13..22])
    sign_13 = FIELD[23]; win_13 = FIELD[13:23]
    for w in win_13: c.x(w); c.cx(sign_13, w)
    _c1_add_specs(c, d_spec, win_13[:-1], top_target=win_13[-1])
    for w in win_13: c.cx(sign_13, w); c.x(w)

    # Retire y[6] (FIELD[23]) via HMR -> live drops 35 -> 34 (C = 2 free wires!)
    y6_wire = FIELD[23]; y7_wire = FIELD[22]
    bid_ret = len(c.blocks); c.blocks[bid_ret] = None; c.ops.append(("BBEG", bid_ret))
    m_ret = c.hmr(y6_wire)
    c.free_([y6_wire])
    c.ops.append(("BEND", bid_ret))

    # Rows t = 12..0 (13 full rows at C = 2 -> NW.block with C1UNDO!)
    for t in range(12, -1, -1):
        sign_q = FIELD[t + 10]
        win = FIELD[t : t + 10]
        for w in win: c.x(w); c.cx(sign_q, w)
        NW.block(c, d_spec, win, None)
        for w in win: c.cx(sign_q, w); c.x(w)

    # Tail rows t = -1..-7
    yref_q = FIELD[8]  # y[21]
    for t in range(-1, -8, -1):
        sp = 10 + t
        p = 1 if t == -7 else 0
        sign_q = FIELD[sp]
        win = FIELD[p:sp]
        addend = [_main_digit_spec(pos, t, v) for pos in range(p, sp - 1)]

        if t == -1:
            for w in win: c.x(w); c.cx(sign_q, w)
            NW.block(c, addend, win, sign_q)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t == -2:
            for w in win: c.x(w); c.cx(sign_q, w)
            c.x(sign_q); NW.block(c, addend, win, sign_q); c.x(sign_q)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t in (-3, -4):
            d_eq = _main_digit_spec(-2, t, v)
            d_neq = _main_digit_spec(-1, t, v)
            q_cin = c.alloc(1)[0]
            c.cx(yref_q, sign_q); c.x(sign_q); c.cx(d_neq, d_eq)
            c.and_compute(sign_q, d_eq, q_cin)
            c.cx(d_neq, d_eq); c.x(sign_q); c.cx(yref_q, sign_q)
            c.cx(d_neq, q_cin)
            for w in win: c.x(w); c.cx(sign_q, w)
            _c1_add_specs(c, addend, win[:-1], cin=q_cin, top_target=win[-1])
            for w in win: c.cx(sign_q, w); c.x(w)
            c.cx(d_neq, q_cin)
            c.cx(yref_q, sign_q); c.x(sign_q); c.cx(d_neq, d_eq)
            c.and_erase(sign_q, d_eq, q_cin)
            c.cx(d_neq, d_eq); c.x(sign_q); c.cx(yref_q, sign_q)
        elif t == -5:
            d_m2 = _main_digit_spec(-2, t, v)
            d_m1 = _main_digit_spec(-1, t, v)
            q_cin = c.alloc(1)[0]
            c.cx(sign_q, d_m2); c.cx(yref_q, d_m2); c.x(d_m2); c.x(d_m1)
            c.and_compute(d_m1, d_m2, q_cin)
            c.x(q_cin)
            c.x(d_m1); c.x(d_m2); c.cx(yref_q, d_m2); c.cx(sign_q, d_m2)
            for w in win: c.x(w); c.cx(sign_q, w)
            _c1_add_specs(c, addend, win[:-1], cin=q_cin, top_target=win[-1])
            for w in win: c.cx(sign_q, w); c.x(w)
            c.cx(sign_q, d_m2); c.cx(yref_q, d_m2); c.x(d_m2); c.x(d_m1)
            c.x(q_cin)
            c.and_erase(d_m1, d_m2, q_cin)
            c.x(d_m1); c.x(d_m2); c.cx(yref_q, d_m2); c.cx(sign_q, d_m2)
        elif t == -6:
            cin_w = _main_digit_spec(-1, t, v)
            for w in win: c.x(w); c.cx(sign_q, w)
            NW.block(c, addend, win, cin_w)
            for w in win: c.cx(sign_q, w); c.x(w)
        else:
            assert t == -7
            cin_w = _main_digit_spec(0, t, v)
            for w in win: c.x(w); c.cx(sign_q, w)
            c.x(win[0]); c.x(cin_w)
            c.ccx(win[0], cin_w, win[1])
            c.x(win[1]); c.x(cin_w); c.x(win[0])
            c.cx(cin_w, win[0]); c.x(win[0])
            for w in win: c.cx(sign_q, w); c.x(w)

    # Rebuild y[6] onto y6_wire via BBEG/BEND
    bid_reb = len(c.blocks); c.blocks[bid_reb] = None; c.ops.append(("BBEG", bid_reb))
    _reclaim(c, y6_wire)
    _emit_y6_into_v2(c, progs, v, y7_wire, y6_wire, dirty_base)
    c.ops.append(("BEND", bid_reb))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    m_reb = c.hmr(y6_wire)
    c.free_([y6_wire])
    c.blocks[bid_reb] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    c.live = 34
    c.free = [y6_wire] + [w for w in range(36) if w not in FIELD and w not in v and w not in F]
    _reclaim(c, y6_wire)
    _emit_y6_into_v2(c, progs, v, y7_wire, y6_wire, dirty_base)
    c.z(y6_wire, m_ret)
    c.z(y6_wire, m_reb)
    c.blocks[bid_ret] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    return FIELD


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    from h1_cr_q36 import ref_h1_cr

    progs = load_main_progs_v2()
    c = K.Circ(n_fixed=31); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); U = list(range(11, 31))
    c.tag("MAIN")
    FIELD = st_main_m7_q36_v2(c, U, v, F, progs=progs)
    fwd_ops = list(c.ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    ft = c.toffolis_exp(fwd_ops); ut = c.toffolis_exp(mir_ops)
    print(f"MAIN_M7_Q36_V2 built! peak={c.peak} next={c.next} live={c.live} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f} (V1 was 1155.0!)", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 35

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(0, 256, dtype=np.int64), np.linspace(256, len(P_all) - 1, 768, dtype=np.int64)]))
    U_s, *_ = ref_h1_cr(P_all[idx])
    Q_s = Q_all[idx]; v_s = (Q_s - 128) & 127; F_s = k_all[idx]
    y_exp, V_exp = imodel.main_div(Q_s, U_s, tail=7, top=18)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s); sim.set_word(U, U_s & ((1 << 20) - 1))
        sim.run(fwd_ops)
        bad_y = sum(int((sim.q[FIELD[29 - j]].astype(np.int64) != y_exp[j]).sum()) for j in range(6, 28))
        rem_got = sim.q[FIELD[0]].astype(np.int64) + 2 * sim.q[FIELD[1]].astype(np.int64)
        bad_rem = int((rem_got != (V_exp & 3)).sum())
        sim.run(mir_ops)
        ok_u = np.array_equal(sim.get_word(U), U_s & ((1 << 20) - 1))
        ok_v = np.array_equal(sim.get_word(v), v_s)
        ok_F = np.array_equal(sim.get_word(F), F_s)
        others = [w for w in range(31, c.next)]
        ok_a = not sim.q[others].any() if others else True
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: bad_y={bad_y} bad_rem={bad_rem} undo=(U={ok_u}, v={ok_v}, F={ok_F}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_y == 0 and bad_rem == 0 and ok_u and ok_v and ok_F and ok_a and ok_s
    print("MAIN_M7_Q36_V2 100% VERIFIED ON K.Sim!!", flush=True)
