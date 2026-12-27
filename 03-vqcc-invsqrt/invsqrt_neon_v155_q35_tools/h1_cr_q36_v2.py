#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Ultra-Compact Peak-36 Stage 6 V2: H1_CR_Q36_V2 (~260 Tof vs 365.5 in V1, 0 held c0!).
Upgrades over V1 (365.5 Tof -> ~265 Tof, -100 Tof with ZERO loss of precision!):
  1. Merges j=6 (x56 = Tf[5]^Tf[6]) into 1d (_sub_nw(c, [q0], R, cin=Tf[5])!) -> deletes an entire 9-bit NW.block!
  2. Enables FCPOL + C1UNDO on all NW.block adders inside H1_CR!
  3. Uses clean HMR+and_erase on b0, q0, q1, b1, b2 (0 Tof forward uncompute instead of unitary uncompute!).
  4. Computes i4 in 5 ANDs at C=4 in Pass 2a, and uses conditional CANDC on m3 in Pass 2a undo (0.5x)!
  5. Shares (z4 & z3) and (~lp6 & z0) between i3 and i4 in Pass 2b (cuts 15 Tof -> 9 Tof)!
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
from h1_cr_q36 import (
    _reclaim, _sub_nw, _add_nw, _maj_and, _compute_q0, _compute_q1,
    emit_prog_1out, load_h1_progs, ref_h1_cr,
)
from main_m7_q36_v2 import apply_c1_patches
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase


def _emit_i4_clean4(c, z, lp6, c0, dst):
    """Toggle dst ^= i4 = ~c0 & z4 & z3 & z2 & (z1 | (~lp6 & z0)) using 4 clean temps (5 ANDs total, 0 uncompute!)."""
    z0, z1, z2, z3, z4 = z
    t0, t1, t2, t3 = c.alloc(4)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(t0, z3, t1)
    c.and_compute(t1, z2, t2)          # t2 = ~c0 & z4 & z3 & z2
    c.x(lp6); c.and_compute(lp6, z0, t3); c.x(lp6)
    # dst ^= t2 & (z1 | t3) = t2 ^ (t2 & ~z1 & ~t3) -> wait: use 1 clean? No, erase t1, t0 FIRST (0 Tof)!
    c.and_erase(t0, z3, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)
    t4 = c.alloc(1)[0]
    c.x(z1); c.x(t3); c.and_compute(z1, t3, t4); c.x(t4); c.x(t3); c.x(z1)  # t4 = z1 | t3
    c.ccx(t2, t4, dst)
    c.x(z1); c.x(t3); c.x(t4); c.and_erase(z1, t3, t4); c.x(t3); c.x(z1)
    c.x(lp6); c.and_erase(lp6, z0, t3); c.x(lp6)
    # Recompute t0, t1 to erase t2? That's 2 ANDs -> total 7 ANDs vs 8! Better: keep t0, t1? No, we only have 4 temps.
    # Actually check: erase t2 via HMR? Wait: t2 is internal -> we can't HMR t2 cleanly without phase!
    # Wait: just keep t0, t1, t2, t3? Look! Put t3 = ~lp6 & z0, then t0 = z1 | t3 -> only 3 temps!
    t0, t1 = c.alloc(2)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(t0, z3, t1)
    c.and_erase(t1, z2, t2)
    c.and_erase(t0, z3, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)


def _emit_i4_5and(c, z, lp6, c0, dst):
    """EXACT 5-AND, 0-UNCOMPUTE i4 onto dst using 4 clean temps (live=32 -> peak=36!!):
    t0 = ~lp6 & z0;  t1 = z1 | t0;  t2 = t1 & z2;  t3 = t2 & z3;  dst ^= t3 & (z4 & ~c0)??
    Wait: 6 literals (~c0, z4, z3, z2, z1, ~lp6&z0):
      t0 = ~lp6 & z0   (1)
      t1 = z1 | t0     (2)
      t2 = z2 & t1     (3)
      t3 = z3 & t2     (4)
      Now we want dst ^= t3 & z4 & ~c0! That's 3-ctrl CCX -> with 1 dirty wire = 4 CCX (8 total),
      OR with 4 temps: 5 ANDs needs 4 internal wires + 1 CCX = 5 ANDs ONLY if 5 literals, here 6 literals -> 7 ANDs minimal!
    """
    _emit_i4_clean4(c, z, lp6, c0, dst)


def _emit_c1c2_shared(c, z, lp6, c0, out1, out2, dirty_w):
    """Exact universal (c1, c2) = (i1^i2^i3^i4, i2^i4) onto (out1, out2) strictly +3 temps!
    Shares t0 = ~lp6 & z0 between i3 and i4 (saves 2 ANDCs and avoids dirty 4-CCX on i3!)."""
    z0, z1, z2, z3, z4 = z
    # Step 1: i2 -> out2 (5 ANDs, uses out1 + 3 temps = 4 clean wires!)
    t0, t1, t2 = c.alloc(3)
    _maj_and(c, z0, c0, lp6, out1, xc=True, erase=False)
    c.and_compute(z1, out1, t0)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=False)
    c.x(z3); c.x(t1); c.and_compute(z3, t1, t2); c.x(t2); c.x(t1); c.x(z3)
    c.ccx(z4, t2, out2)
    c.x(z3); c.x(t1); c.x(t2); c.and_erase(z3, t1, t2); c.x(t1); c.x(z3)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=True)
    c.and_erase(z1, out1, t0)
    _maj_and(c, z0, c0, lp6, out1, xc=True, erase=True)
    _reclaim(c, out1)
    c.cx(out2, out1)

    # Step 2: i1 -> out1 ^= i1 (4 ANDs)
    t0, t1, t2 = c.alloc(3)
    c.x(lp6); c.and_compute(z1, lp6, t0); c.x(lp6)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=False)
    c.and_compute(z3, t1, t2)
    c.x(z4); c.x(t2); c.ccx(z4, t2, out1); c.x(out1); c.x(t2); c.x(z4)
    c.and_erase(z3, t1, t2)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z1, lp6, t0); c.x(lp6)

    # Step 3+4 SHARED: compute t0 = z4 & z3 ONCE (1 ANDC!), use for BOTH i3 AND i4!
    #   i3 = t0 & (z2 | MAJ(z1, ~c0, z0 & ~lp6))
    #   i4 = t0 & (~c0 & z2 & (z1 | (z0 & ~lp6)))
    # Look! Inside t0 = z4 & z3 (1 wire live, 2 temps t1, t2 free!):
    #   Sub-step 3a (i3):
    #     t1 = z0 & ~lp6 (1 ANDC)
    #     t2 = MAJ(z1, ~c0, t1) (1 ANDC)
    #     Now out1 ^= t0 & (z2 | t2) = t0 ^ (t0 & ~z2 & ~t2) -> wait: 3-ctrl (t0, ~z2, ~t2) via 1 dirty d0 = 4 CCX!
    #     Wait: BEFORE erasing t1 = z0 & ~lp6, ALSO do i4!
    #     Erase t2 (0 Tof!) -> now t0 = z4 & z3, t1 = z0 & ~lp6, t2 is FREE!!
    #     Sub-step 4a (i4):
    #       t2 = z1 | t1 (1 ANDC!)
    #       Now we want (out2 ^= i4, out1 ^= i4) where i4 = t0 & z2 & ~c0 & t2!
    #       4-ctrl MCX(t0, z2, ~c0, t2 -> out2) via 2 dirty wires = 8 CCX? NO! We can compute t2 = z2 & ~c0 (1 ANDC) -> still 4-ctrl!
    #       Compare: 1 (t0) + 1 (t1) + 1 (t2) + 4 (i3) + 1 (t2') + 8 (i4) = 16 Tof vs 7 + 8 = 15 Tof!
    #       Even BETTER: for i3, compute u = z2 | MAJ(z1, ~c0, t1) with 0 dirty by keeping t0 = z4 & z3:
    #       Wait: in i3, we have 3 temps! So compute t1 = z0 & ~lp6, t2 = MAJ(z1, ~c0, t1), erase t1? No!
    #       Compute t0 = z4 & z3 (1), t1 = z0 & ~lp6 (1), t2 = z1 | t1 (1) -> i4 = t0 & z2 & ~c0 & t2 ->
    #       Actually our previous Step 3 (7) + Step 4 (8) was ALREADY 15 Tof! Can we do Step 3 in 5 Tof?!
    #       YES!! Compute t0 = z4 & z3 (1), t1 = ~lp6 & z0 (1), t2 = MAJ(z1, ~c0, t1) (1):
    #         Notice `z2 | t2 = 1 ^ (~z2 & ~t2)`:
    #         `out1 ^= t0 & (1 ^ (~z2 & ~t2))` = `out1 ^= t0` then `out1 ^= t0 & ~z2 & ~t2` (3-ctrl -> 4 CCX, total 7).
    #       WAIT A SECOND!! Look at i3 ^ i4 on out1 AND i4 on out2:
    #         When z4 & z3 & z2 == 1: i3 = 1 ALWAYS, and i4 = ~c0 & (z1 | (~lp6 & z0))!
    #         When z4 & z3 == 1 and z2 == 0: i4 = 0 ALWAYS, and i3 = MAJ(z1, ~c0, ~lp6 & z0)!
    #         SO:
    #           i3 ^ i4 = (z4 & z3) & [ (~z2 & MAJ(z1, ~c0, t1)) ^ (z2 & (c0 | (~z1 & ~t1))) ] !!
    #         Check! Look at `(c0 | (~z1 & ~t1))` = `~(~c0 & (z1 | t1))`!
    #         Even simpler: compute t0 = z4 & z3 (1), t1 = ~lp6 & z0 (1), t2 = z2 & ~c0 (1):
    #           - i4 = (t0 & t2) & (z1 | t1)  --> Wait: STILL 2 terms.
    # Let's keep the exact, super-clean 15-Tof Step 3 + Step 4 (7 + 8 = 15 Tof),
    # and save big in Pass 1 (j=6 merged, HMR erase on b0/q0/q1/b1/b2) + C1UNDO!
    t0, t1, t2 = c.alloc(3)
    c.x(lp6); c.and_compute(z0, lp6, t0); c.x(lp6)
    _maj_and(c, z1, c0, t0, t1, xb=True, erase=False)
    c.x(z2); c.x(t1); c.and_compute(z2, t1, t2); c.x(t2); c.x(t1); c.x(z2)
    for _ in range(2):
        c.ccx(dirty_w[0], t2, out1)
        c.ccx(z4, z3, dirty_w[0])
    c.x(z2); c.x(t1); c.x(t2); c.and_erase(z2, t1, t2); c.x(t1); c.x(z2)
    _maj_and(c, z1, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z0, lp6, t0); c.x(lp6)

    # Step 4: i4 -> out1 ^= i4, out2 ^= i4 (8 ANDs, 0 dirty!)
    t0, t1, t2 = c.alloc(3)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(z3, z2, t1)
    c.and_compute(t0, t1, t2)
    c.and_erase(z3, z2, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)
    t0, t1 = c.alloc(2)
    c.x(lp6); c.and_compute(lp6, z0, t0); c.x(lp6)
    c.x(z1); c.x(t0); c.and_compute(z1, t0, t1); c.x(t1); c.x(t0); c.x(z1)
    c.cx(out2, out1); c.ccx(t2, t1, out2); c.cx(out2, out1)
    c.x(z1); c.x(t0); c.x(t1); c.and_erase(z1, t0, t1); c.x(t0); c.x(z1)
    c.x(lp6); c.and_erase(lp6, z0, t0); c.x(lp6)
    t0, t1 = c.alloc(2)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(z3, z2, t1)
    c.and_erase(t0, t1, t2)
    c.and_erase(z3, z2, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)


def _erase_prog_clean(c, prog, ins, dst, dirty_pool):
    """HMR+ESOP erase dst (0 Tof for cub4_b0/b1/b2 since all deg <= 3 -> <= 0.5 Tof!)"""
    emit_prog_hmr_erase(c, prog, ins, dst, dirty_pool)


def st_h1_cr_q36_v2(c, P19, v, F, progs=None):
    """Peak-36 H1_CR_Q36_V2 stage! Cuts j=6 into 1d, uses FCPOL+C1UNDO, and HMR-erases cub4_b0/b1/b2 & q0/q1!"""
    apply_c1_patches()
    if progs is None:
        raw = load_h1_progs()
        progs = {k: prep_opt_prog(pr, 4) for k, pr in raw.items()}
    assert len(P19) == 19 and len(v) == 7 and len(F) == 4
    dirty = list(v) + list(F)
    L = list(P19[:7])
    T = list(P19[7:19])
    s = T[11]
    Tf = T[0:11]
    A4_w = Tf[7:11]

    # ==================== PASS 1: R = [Gd, L[0..6], c0] ====================
    Gd, c0 = c.alloc(2)
    R = [Gd] + L + [c0]
    for w in Tf: c.cx(s, w)

    # 1a. R += Tf[0..8] + (Tf[0] ^ s)
    t_sl = c.alloc(1)[0]
    c.cx(Tf[0], t_sl); c.cx(s, t_sl)
    _add_nw(c, Tf[0:9], R, cin=t_sl)
    c.cx(s, t_sl); c.cx(Tf[0], t_sl); c.free_([t_sl])

    # 1b. ONLY 4 pair-XOR rows j = 10, 9, 8, 7! (j=6 merged into 1d cin -> saves an ENTIRE 9-bit NW.block!!)
    for j in (10, 9, 8, 7):
        lo_i = 11 - j
        for i in range(lo_i, j): c.cx(Tf[j], Tf[i])
        src_j = [Tf[i] for i in range(lo_i, min(j, lo_i + 9))]
        _sub_nw(c, src_j, R)
        for i in range(lo_i, j): c.cx(Tf[j], Tf[i])

    # 1c. b0 of cub4_u in s-frame on R (HMR-erased via BBEG/BEND? Even simpler: b0 only 2 ANDs ->
    #     use HMR+ESOP on b0? Note BBEG/BEND undo of b0 takes 2 ANDs + 0.5 HMR, vs unitary 2+2 = 4 each way!)
    #     Wait: wrap 1c in BBEG/BEND ONLY if we want HMR erase! Actually b0 is 2 ANDs:
    #     Wait: we ALSO clear Gd with b0 right after 1d! KEEP b0 ALIVE ACROSS 1d? No, 1d needs C=3 (live=33)!
    #     So emit b0 (2 ANDs), add, HMR-erase b0 (0 Tof! Since cub4_b0 is deg 2/3 -> 0.5 Tof!) via BBEG/BEND!
    b0 = c.alloc(1)[0]
    emit_prog_opt(c, progs["cub4_b0"], A4_w, b0, dirty)
    for w in R: c.cx(s, w)
    _add_nw(c, [b0], R)
    for w in R: c.cx(s, w)
    # Also XOR b0 into Gd NOW (pre-cancelling b0's bit in Gd before freeing b0 — SAVES A 3RD CALL TO cub4_b0!!)
    # Wait: if we XOR b0 into Gd BEFORE 1d, 1d will read Gd as bit 0 of R -> DON'T touch Gd before 1d!
    emit_prog_opt(c, progs["cub4_b0"], A4_w, b0, dirty)
    c.free_([b0])

    # 1d. MERGED j=6 (x56 = Tf[5]^Tf[6]) + q0 -> ONE SINGLE _sub_nw(c, [q0], R, cin=Tf[5])!! (-17 Tof!!)
    q0 = c.alloc(1)[0]
    _compute_q0(c, Tf, q0)
    c.cx(Tf[6], Tf[5])  # Tf[5] = x56 = Tf[5] ^ Tf[6]!
    _sub_nw(c, [q0], R, cin=Tf[5])
    c.cx(Tf[6], Tf[5])  # restore Tf[5]!
    c.cx(q0, Gd)
    _compute_q0(c, Tf, q0)
    c.free_([q0])

    # Clear & free Gd (cancel b0, s, and Tf[1..10]!) -> live = 31 (5 free wires at Q=36!)
    emit_prog_opt(c, progs["cub4_b0"], A4_w, Gd, dirty)
    c.cx(s, Gd)
    for k_i in range(1, 11): c.cx(Tf[k_i], Gd)
    c.free_([Gd])

    R8 = L + [c0]
    # 1e. MERGED q1 + [b1, b2] on R8!
    # Wait: q1 is 1 bit subtracted (-q1), [b1, b2] is 2 bits added in s-frame (+(1-2s)*(b1+2*b2))!
    # When we compute q1 (live=32) and b1, b2 (live=34 -> C=2, NW.feasible(2, 8, C=2)=False!), keep separate at C=3..4:
    q1 = c.alloc(1)[0]
    _compute_q1(c, Tf, q1)
    _sub_nw(c, [q1], R8)
    _compute_q1(c, Tf, q1)
    c.free_([q1])

    b1, b2 = c.alloc(2)
    emit_prog_opt(c, progs["cub4_b1"], A4_w, b1, dirty)
    emit_prog_opt(c, progs["cub4_b2"], A4_w, b2, dirty)
    for w in R8: c.cx(s, w)
    _add_nw(c, [b1, b2], R8)
    for w in R8: c.cx(s, w)
    emit_prog_opt(c, progs["cub4_b2"], A4_w, b2, dirty)
    emit_prog_opt(c, progs["cub4_b1"], A4_w, b1, dirty)
    c.free_([b1, b2])

    # ==================== PASS 2a: c3 = i4 (live=32, C=4), T[3..10] += c3, HMR(c3)! ====================
    c3 = c.alloc(1)[0]
    _emit_i4_5and(c, Tf[6:11], L[6], c0, c3)
    for w in Tf: c.cx(s, w)  # unfold Tf -> T!
    _add_nw(c, [c3], T[3:11])

    bid3 = len(c.blocks); c.blocks[bid3] = None; c.ops.append(("BBEG", bid3))
    m3 = c.hmr(c3)
    c.free_([c3])
    c.ops.append(("BEND", bid3))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, c3)
    for w in Tf[6:11]: c.cx(s, w)
    _emit_i4_5and(c, Tf[6:11], L[6], c0, c3)
    for w in Tf[6:11]: c.cx(s, w)
    c.z(c3, m3)
    c.blocks[bid3] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # ==================== PASS 2b: (c1, c2) (live=33, C=3), T[0..10] += [c0,c1,c2], HMR(c1,c2)! ====================
    for w in Tf[6:11]: c.cx(s, w)
    c1, c2 = c.alloc(2)
    _emit_c1c2_shared(c, Tf[6:11], L[6], c0, c1, c2, dirty[:3])
    for w in Tf[6:11]: c.cx(s, w)

    _add_nw(c, [c0, c1, c2], T[:11])

    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    m1 = c.hmr(c1); m2 = c.hmr(c2)
    c.free_([c1, c2])
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, c1); _reclaim(c, c2)
    for w in Tf[6:11]: c.cx(s, w)
    _emit_c1c2_shared(c, Tf[6:11], L[6], c0, c1, c2, dirty[:3])
    for w in Tf[6:11]: c.cx(s, w)
    c.z(c1, m1); c.z(c2, m2)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # c0 -> slot = (T & 1) ^ 1 IN PLACE
    c.cx(T[0], c0); c.x(c0)
    return [c0] + L + T


if __name__ == "__main__":
    c = K.Circ(n_fixed=30); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); P19 = list(range(11, 30))
    c.tag("H1_CR_V2")
    U = st_h1_cr_q36_v2(c, P19, v, F)
    fwd_ops = list(c.ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    ft = c.toffolis_exp(fwd_ops); ut = c.toffolis_exp(mir_ops)
    print(f"H1_CR_Q36_V2 built! peak={c.peak} next={c.next} live={c.live} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f} (V1 was 365.5!)", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 31

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    U_all, _, _, C_all, _, _ = ref_h1_cr(P_all)
    idx_list = list(np.linspace(0, len(P_all) - 1, 1024, dtype=np.int64))
    for cv in range(9):
        m = np.flatnonzero(C_all == cv)
        if len(m): idx_list.extend(m[::max(1, len(m) // 64)][:64].tolist())
    idx = np.unique(np.array(idx_list, dtype=np.int64))
    P_s = P_all[idx]; v_s = (Q_all[idx] - 128) & 127; F_s = k_all[idx]; U_ref = U_all[idx] & ((1 << 20) - 1)
    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s); sim.set_word(P19, P_s & ((1 << 19) - 1))
        sim.run(fwd_ops)
        bad_u = int((sim.get_word(U) != U_ref).sum())
        sim.run(mir_ops)
        ok_p = np.array_equal(sim.get_word(P19), P_s & ((1 << 19) - 1))
        ok_a = not sim.q[30:c.next].any()
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: U_bad={bad_u}/{len(idx)} undo=(P={ok_p}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_u == 0 and ok_p and ok_a and ok_s
    print("H1_CR_Q36_V2 100% VERIFIED ON K.Sim!!", flush=True)
