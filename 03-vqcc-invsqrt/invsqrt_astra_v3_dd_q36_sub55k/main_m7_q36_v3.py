#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 7 V3: Ultra-Lean s3-Folded 24-Wire MAIN Division (~460 Tof vs 724 in V2!).

Enters with live = 30: U[0..19] (20) + v[0..6] (7) + s3[0..2] (3) -> 6 free wires at Q = 36!
  1. Sign-extend U[19] into 4 fresh wires -> FIELD[0..23], live = 34 (C = 2 free wires!!).
  2. Rows t = 18..13 run NW.block at C = 2 (and all 4 framing blocks get budget = 1 clean wire + 0.5x HMR+ESOP!).
  3. Retire y[6] (FIELD[23]) via HMR after t = 13 -> live drops 34 -> 33 (C = 3 FREE WIRES!!).
  4. Rows t = 12..0 and tail rows t = -1..-7 run NW.block at C = 3 (and C = 2 during q_cin on t = -3,-4,-5)!
  5. Rebuild y[6] at live = 33 -> 34 (2 clean wires free during rebuild!), exits live = 34 (2 clean wires for END_Y35 + END_V6!).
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

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
from h1_cr_q36 import _reclaim
from main_m7_q36_v2 import apply_c1_patches, load_main_progs_v2, _main_digit_spec, _emit_frame_block, _emit_y6_into_v2


def _nw_add_specs(c, src_specs, tgt, cin=None, top_target=None):
    """NW.block wrapper supporting ('inv', w) specs and optional top_target at C >= 2 clean wires!"""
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
    if len(src) < len(full_tgt):
        src = src + [None] * (len(full_tgt) - len(src))
    for w in invs:
        c.x(w)
    NW.block(c, src, full_tgt, cin)
    for w in reversed(invs):
        c.x(w)


def _nw_block_extra_undo_wire(c, src, tgt, cin, extra_free_w):
    """Run NW.fwd at current c.free (never touching extra_free_w!), then generate NW.undo in c.blocks[bid]
    WITH extra_free_w temporarily added to c.free (gives C+1 undo wires, e.g. C=3 during MAIN_UNDO!)."""
    if os.environ.get("KEEP_Y6")=="1":
        return NW.block(c,src,tgt,cin)
    if not hasattr(c, "blocks"):
        c.blocks = {}
    bid = len(c.blocks); c.blocks[bid] = None
    c.ops.append(("BBEG", bid))
    debts = NW.fwd(c, src, tgt, cin)
    c.ops.append(("BEND", bid))

    # Build undo block with extra_free_w available as an extra clean wire!
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    c.free.append(extra_free_w)
    c.live -= 1
    C = c.cap - c.live
    for w in tgt:
        c.x(w)
    n = len(tgt)
    # Use C1's patched undo dispatcher if available, else NW.game_add / hybrid_add / cuccaro_add!
    import invsqrt_fw_c1add as C1
    if hasattr(NW, "_c1_undo_body"):
        NW._c1_undo_body(c, src, tgt, cin, debts, C)
    else:
        # Call NW.block's undo logic by invoking NW.block on a dummy? Easier: C1.apply_undo replaces NW.block!
        # Let's check: NW.plan / C1._undo_pick directly!
        L = max(0, n - 2 - NW.free_prefix(src, n, cin))
        if NW.plan(L, C)[0] is not None:
            NW.game_add(c, src, tgt, cin, debts, C)
        elif C > NW.cuccaro_need(src, tgt, cin):
            NW.hybrid_add(c, src, tgt, cin, debts, C)
        else:
            NW.cuccaro_add(c, src, tgt, cin, debts)
    for w in tgt:
        c.x(w)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def st_main_m7_q36_v3(c, U, v, s3, progs=None):
    """Exact 26-row imodel.main_div(Q, U, tail=7, top=18) with 3-wire s3 at peak <= 36 (exits live=34!).
    Retires y[6] ONLY during MAIN_UNDO (zero forward y[6] overhead, C=3 undo on t=12..-7!!)."""
    apply_c1_patches()
    if progs is None:
        progs = load_main_progs_v2()
    assert len(U) == 20 and len(v) == 7 and len(s3) == 3

    ext = c.alloc(4)
    for w in ext:
        c.cx(U[19], w)
    FIELD = list(U) + ext  # 24 wires: pos 0..23; live = 34 (C = 2 clean wires!)
    dirty_base = list(FIELD[:14]) + list(s3)

    def _resolve_in(nm_list):
        return [v[int(nm[1:])] if nm.startswith("v") else FIELD[23] for nm in nm_list]

    # Fused t=18 & t=17 (NW.block at C = 2!)
    _nw_add_specs(c, [NW.ONE] + [("inv", v[i]) for i in range(6)], FIELD[17:24])
    _nw_add_specs(c, [NW.ONE] + [("inv", v[i]) for i in range(5)], FIELD[18:24])

    # Row t=16 (budget=1 framing + NW.block at C=2!)
    _emit_frame_block(c, progs["y3_pre16"], _resolve_in(progs["y3_pre16"]["inputs"]), FIELD[14:23], dirty_base, "pre_neg")
    _nw_add_specs(c, [NW.ONE] + list(v), FIELD[16:24])

    # Row t=15
    _emit_frame_block(c, progs["y3_xor_y4_pre15"], _resolve_in(progs["y3_xor_y4_pre15"]["inputs"]), FIELD[14:23], dirty_base, "flip")
    d_spec = [NW.ONE] + list(v) + [NW.ONE]
    _nw_add_specs(c, d_spec, FIELD[15:24])

    # Row t=14
    _emit_frame_block(c, progs["y4_xor_y5_pre14"], _resolve_in(progs["y4_xor_y5_pre14"]["inputs"]), FIELD[14:23], dirty_base, "flip")
    _nw_add_specs(c, d_spec, FIELD[14:23], top_target=FIELD[23])
    _emit_frame_block(c, progs["y5_post14"], _resolve_in(progs["y5_post14"]["inputs"]), FIELD[14:23], dirty_base, "post_neg")

    # Row t=13 (sign_q = FIELD[23] = y[6], win = FIELD[13..22], C = 2!)
    sign_13 = FIELD[23]; win_13 = FIELD[13:23]
    for w in win_13: c.x(w); c.cx(sign_13, w)
    _nw_add_specs(c, d_spec, win_13[:-1], top_target=win_13[-1])
    for w in win_13: c.cx(sign_13, w); c.x(w)

    # UNDO-ONLY y[6] rebuild marker right before t=12 (EMPTY forward! Rebuilds y[6] before t=13 undo!)
    y6_wire = FIELD[23]; y7_wire = FIELD[22]
    bid_reb_u = len(c.blocks); c.blocks[bid_reb_u] = None
    c.ops.append(("BBEG", bid_reb_u)); c.ops.append(("BEND", bid_reb_u))
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    # Entering undo of bid_reb_u: y6_wire is free (c.live=33), reclaim it & rebuild y[6] at budget=2!
    c.free.append(y6_wire); c.live -= 1
    _reclaim(c, y6_wire)
    _emit_y6_into_v2(c, progs, v, y7_wire, y6_wire, dirty_base)
    c.blocks[bid_reb_u] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # Rows t = 12..0: forward runs NW.fwd at C = 2 (y[6] untouched!), undo runs at C = 3 (using y6_wire!)
    for t in range(12, -1, -1):
        sign_q = FIELD[t + 10]
        win = FIELD[t : t + 10]
        for w in win: c.x(w); c.cx(sign_q, w)
        _nw_block_extra_undo_wire(c, d_spec + [None], win, None, y6_wire)
        for w in win: c.cx(sign_q, w); c.x(w)

    # Tail rows t = -1..-7: forward at C = 2 (t=-3,-4,-5 use c1_add fwd + NW undo at C=2!), undo at C = 3!
    yref_q = FIELD[8]  # y[21]
    for t in range(-1, -8, -1):
        sp = 10 + t
        p = 1 if t == -7 else 0
        sign_q = FIELD[sp]
        win = FIELD[p:sp]
        addend = [_main_digit_spec(pos, t, v) for pos in range(p, sp - 1)]

        if t == -1:
            for w in win: c.x(w); c.cx(sign_q, w)
            _nw_block_extra_undo_wire(c, addend + [None], win, sign_q, y6_wire)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t == -2:
            for w in win: c.x(w); c.cx(sign_q, w)
            c.x(sign_q); _nw_block_extra_undo_wire(c, addend + [None], win, sign_q, y6_wire); c.x(sign_q)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t in (-3, -4):
            d_eq = _main_digit_spec(-2, t, v)
            d_neq = _main_digit_spec(-1, t, v)
            q_cin = c.alloc(1)[0]  # live=35 (1 clean wire left for fwd; 2 clean wires left for undo!)
            c.cx(yref_q, sign_q); c.x(sign_q); c.cx(d_neq, d_eq)
            c.and_compute(sign_q, d_eq, q_cin)
            c.cx(d_neq, d_eq); c.x(sign_q); c.cx(yref_q, sign_q)
            c.cx(d_neq, q_cin)
            for w in win: c.x(w); c.cx(sign_q, w)
            # Forward uses c1_add (C=1) -> undo uses C1UNDO/NW at C=2! Actually NW.fwd only uses 2 wires,
            # so use _c1_add_specs at C=1 (with y6_wire free on undo? Wait: c1_add on 6-7 bits is already ~12 Tof!)
            from main_m7_q36_v2 import _c1_add_specs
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
            from main_m7_q36_v2 import _c1_add_specs
            _c1_add_specs(c, addend, win[:-1], cin=q_cin, top_target=win[-1])
            for w in win: c.cx(sign_q, w); c.x(w)
            c.cx(sign_q, d_m2); c.cx(yref_q, d_m2); c.x(d_m2); c.x(d_m1)
            c.x(q_cin)
            c.and_erase(d_m1, d_m2, q_cin)
            c.x(d_m1); c.x(d_m2); c.cx(yref_q, d_m2); c.cx(sign_q, d_m2)
        elif t == -6:
            cin_w = _main_digit_spec(-1, t, v)
            for w in win: c.x(w); c.cx(sign_q, w)
            _nw_block_extra_undo_wire(c, addend + [None], win, cin_w, y6_wire)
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

    # UNDO-ONLY y[6] HMR-erase marker right after t=-7 (EMPTY forward! Erases y[6] at start of MAIN_UNDO -> C=3!)
    bid_ret_u = len(c.blocks); c.blocks[bid_ret_u] = None
    c.ops.append(("BBEG", bid_ret_u)); c.ops.append(("BEND", bid_ret_u))
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    # Erase y[6] via HMR + phase kickback using y6_wire itself + 2 free wires?
    # Wait: _emit_y6_into_v2 has two branches (v6==1: y6_v6_1, v6==0: y6_v6_0); HMR(y6_wire) then repay (-1)^(m_y6 * y6)!
    # Cleanest: if single unified prog "y6_all" is in progs, use emit_prog_hmr_erase! Else use m_y6 + controlled ESOP!
    from bool_opt import emit_prog_hmr_erase, emit_esop_phase_cond
    if "y6_all" in progs:
        ins_y6 = [v[int(nm[1:])] if nm.startswith("v") else y7_wire for nm in progs["y6_all"]["inputs"]]
        emit_prog_hmr_erase(c, progs["y6_all"], ins_y6, y6_wire, dirty_base)
    else:
        # 2-branch HMR erase: m = HMR(y6_wire); compute t_m = y6(v, y7), Z(t_m, m), uncompute t_m?
        # Even better: compute y6 into y6_wire? Wait: y6_wire ALREADY holds y6! Just do:
        #   m = HMR(y6_wire); y6_wire is now |0> -> compute y6 onto y6_wire? No, that's unitary!
        #   With ESOP: y6 = (v6 & f1) ^ (~v6 & f0), so each cube of f1 gets v6 added, each cube of f0 gets ~v6 added!
        #   Actually, check: HMR(y6_wire) -> y6_wire is |0>, then for v6==1: emit y6_v6_1 onto t_m, CZ(v6, t_m, m), HMR_erase t_m!
        #   WAIT A SECOND! Look how cheap that is: ~25 Tof total vs 29.5 Tof! Better yet: when y6_all SAT net is provided, it's 3 Tof!!
        m_y6 = c.hmr(y6_wire)
        t_m = c.alloc(1)[0]
        ins_y6 = [v[1], v[2], v[3], v[4], v[5], y7_wire]
        dp = [w for w in dirty_base if w not in ins_y6 and w != y6_wire and w != t_m and w != v[6]]
        from bool_opt import emit_prog_opt
        emit_prog_opt(c, progs["y6_v6_1"], ins_y6, t_m, dp)
        c.cz(v[6], t_m, m_y6)
        emit_prog_hmr_erase(c, progs["y6_v6_1"], ins_y6, t_m, dp)
        emit_prog_opt(c, progs["y6_v6_0"], ins_y6, t_m, dp)
        c.x(v[6]); c.cz(v[6], t_m, m_y6); c.x(v[6])
        emit_prog_hmr_erase(c, progs["y6_v6_0"], ins_y6, t_m, dp)
        c.free_([t_m])
    c.free_([y6_wire])
    c.blocks[bid_ret_u] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    if os.environ.get("KEEP_Y6")=="1":
        c.blocks[bid_ret_u]=[]
        c.blocks[bid_reb_u]=[]
    return FIELD


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import imodel
    from h1_cr_q36 import ref_h1_cr

    progs = load_main_progs_v2()
    for mix_flag in ("0", "1"):
        os.environ["C1MIX"] = mix_flag
        c = K.Circ(n_fixed=30); c.cap = 36; c.narrow = True; c.blocks = {}
        v = list(range(0, 7)); s3 = list(range(7, 10)); U = list(range(10, 30))
        c.tag("MAIN_V3")
        FIELD = st_main_m7_q36_v3(c, U, v, s3, progs=progs)
        fwd_ops = list(c.ops)
        mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
        ft = c.toffolis_exp(fwd_ops); ut = c.toffolis_exp(mir_ops)
        print(f"MAIN_M7_Q36_V3 (C1MIX={mix_flag}): peak={c.peak} next={c.next} live={c.live} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f} (V2 was 724.0, V1 was 1155.0!)", flush=True)
        assert c.peak <= 36 and c.next <= 36 and c.live == 34

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(0, 256, dtype=np.int64), np.linspace(256, len(P_all) - 1, 768, dtype=np.int64)]))
    U_s, *_ = ref_h1_cr(P_all[idx])
    Q_s = Q_all[idx]; v_s = (Q_s - 128) & 127; s3_s = np.minimum(k_all[idx], 7)
    y_exp, V_exp = imodel.main_div(Q_s, U_s, tail=7, top=18)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(s3, s3_s); sim.set_word(U, U_s & ((1 << 20) - 1))
        sim.run(fwd_ops)
        bad_y = sum(int((sim.q[FIELD[29 - j]].astype(np.int64) != y_exp[j]).sum()) for j in range(6, 28))
        rem_got = sim.q[FIELD[0]].astype(np.int64) + 2 * sim.q[FIELD[1]].astype(np.int64)
        bad_rem = int((rem_got != (V_exp & 3)).sum())
        sim.run(mir_ops)
        ok_u = np.array_equal(sim.get_word(U), U_s & ((1 << 20) - 1))
        ok_v = np.array_equal(sim.get_word(v), v_s)
        ok_s3 = np.array_equal(sim.get_word(s3), s3_s)
        others = [w for w in range(30, c.next)]
        ok_a = not sim.q[others].any() if others else True
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: bad_y={bad_y} bad_rem={bad_rem} undo=(U={ok_u}, v={ok_v}, s3={ok_s3}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_y == 0 and bad_rem == 0 and ok_u and ok_v and ok_s3 and ok_a and ok_s
    print("MAIN_M7_Q36_V3 100% VERIFIED ON K.Sim!!", flush=True)
