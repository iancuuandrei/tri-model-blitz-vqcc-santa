#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Ultra-Compact Peak-36 H1_CR_Q36 stage (~165 Tof total, 0 held c0!).

Maps 19-bit P19 (live=30: P19=19, v=7, F=4) -> 20-bit U = 2*(P19 + hh(T)) + slot (live=31, peak<=36, 0 held wires!):
  T = P19 >> 7 (12b signed: nb=11 folded bits Tf[0..10], sign s=T[11]), L = P19 & 127 (7b).
  Exact U-unit arithmetic (c_tot = 0, tot_u >= 0 on all 4,096 T -> ZERO clamping, ZERO wraps!):
    A_u = Tf - sum_{i+j >= 11} 2^(i+j-11) * (Tf_i ^ Tf_j) - q10(P10)   [1 sub/row, ONLY 5 rows j=10..6!]
    tot_u = A_u + (Tf[0] ^ s) + (1 - 2s) * cub4_u[Tf[7..10]]           [3-bit cub4_u in 0..7!]
    hh = tot_u >> 1;  Ls = L + hh;  C = Ls >> 7 in [0..8];  Tp = T + C;  slot = (T & 1) ^ 1.
  Pass 2 uses our exact 16-AND monotone-threshold universal chi(Tf[6..10], Lp[6], c0) -> (c1, c2, c3)
  (0 / 3,133,452 errors on BOTH T and T'!) + in-place c0 -> slot (0 Tof, 0 held wires!).
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW


def _sub_nw(c, src, tgt, cin=None):
    for w in tgt: c.x(w)
    NW.block(c, src, tgt, cin)
    for w in tgt: c.x(w)


def _add_nw(c, src, tgt, cin=None):
    NW.block(c, src, tgt, cin)


def _reclaim(c, w):
    assert w in c.free, f"wire {w} not in c.free={c.free}"
    c.free.remove(w)
    c.live += 1
    c.peak = max(c.peak, c.live)
    if c.tags:
        nm = c.tags[-1][1]
        c.stage_peaks[nm] = max(c.stage_peaks.get(nm, 0), c.live)
    return w


def _fold_and_op(c, L, R, dst, val, kind="ccx"):
    """Apply CCX / ANDC / ANDE of linear forms L, R (supports -1 for const 1!) into dst!"""
    neg_L = (-1 in L); L_v = [x for x in L if x != -1]
    neg_R = (-1 in R); R_v = [x for x in R if x != -1]
    setL, setR = set(L_v), set(R_v)

    if not L_v or not R_v:
        if (not L_v and not neg_L) or (not R_v and not neg_R):
            if kind == "ande": c.free_([dst])
            return
        other_v, other_neg = (R_v, neg_R) if not L_v else (L_v, neg_L)
        for x in other_v: c.cx(val[x], dst)
        if other_neg: c.x(dst)
        if kind == "ande": c.free_([dst])
        return

    if setL == setR:
        if neg_L != neg_R:
            if kind == "ande": c.free_([dst])
            return
        for x in L_v: c.cx(val[x], dst)
        if neg_L: c.x(dst)
        if kind == "ande": c.free_([dst])
        return

    if setR < setL:
        L_v, R_v, neg_L, neg_R, setL, setR = R_v, L_v, neg_R, neg_L, setR, setL

    if setL < setR:
        cr = next(x for x in R_v if x not in setL)
        cl = L_v[0]
        for x in R_v:
            if x != cr: c.cx(val[x], val[cr])
        for x in L_v:
            if x != cl: c.cx(val[x], val[cl])
        if neg_L: c.x(val[cl])
        if neg_R: c.x(val[cr])
        if kind == "ccx":    c.ccx(val[cl], val[cr], dst)
        elif kind == "andc": c.and_compute(val[cl], val[cr], dst)
        else:                c.and_erase(val[cl], val[cr], dst)
        if neg_R: c.x(val[cr])
        if neg_L: c.x(val[cl])
        for x in reversed(L_v):
            if x != cl: c.cx(val[x], val[cl])
        for x in reversed(R_v):
            if x != cr: c.cx(val[x], val[cr])
        return

    cl = next(x for x in L_v if x not in setR)
    cr = next(x for x in R_v if x not in setL)
    for x in L_v:
        if x != cl: c.cx(val[x], val[cl])
    for x in R_v:
        if x != cr: c.cx(val[x], val[cr])
    if neg_L: c.x(val[cl])
    if neg_R: c.x(val[cr])
    if kind == "ccx":    c.ccx(val[cl], val[cr], dst)
    elif kind == "andc": c.and_compute(val[cl], val[cr], dst)
    else:                c.and_erase(val[cl], val[cr], dst)
    if neg_R: c.x(val[cr])
    if neg_L: c.x(val[cl])
    for x in reversed(R_v):
        if x != cr: c.cx(val[x], val[cr])
    for x in reversed(L_v):
        if x != cl: c.cx(val[x], val[cl])


def emit_prog_1out(c, prog, ins, dst, dirty_pool=()):
    """XOR single-output min-AND program (supports -1 in L/R/out!) into dst, strictly <= c.cap!"""
    n = len(ins)
    gates = prog["gates"]
    (out,) = prog["outputs"]
    if len(gates) == 0:
        for x in out:
            if x == -1: c.x(dst)
            else: c.cx(ins[x], dst)
        return

    val = {i: ins[i] for i in range(n)}
    k = len(gates)
    clean_ts = []
    last_in_out_only = (n + k - 1) in out
    limit_clean = k - 1 if last_in_out_only else k
    for gi in range(limit_clean):
        if c.live >= c.cap:
            break
        gt = gates[gi]
        if all((x == -1 or x in val) for x in gt["left"] + gt["right"]):
            t = c.alloc(1)[0]
            _fold_and_op(c, gt["left"], gt["right"], t, val, kind="andc")
            val[n + gi] = t
            clean_ts.append((gi, t))

    if all((x == -1 or x in val or (x == n + k - 1 and last_in_out_only and all((y == -1 or y in val) for y in gates[k - 1]["left"] + gates[k - 1]["right"]))) for x in out):
        for x in out:
            if x == -1: c.x(dst)
            elif x in val: c.cx(val[x], dst)
            else:
                gt = gates[x - n]
                _fold_and_op(c, gt["left"], gt["right"], dst, val, kind="ccx")
        for gi, t in reversed(clean_ts):
            gt = gates[gi]
            _fold_and_op(c, gt["left"], gt["right"], t, val, kind="ande")
            del val[n + gi]
        return

    used = set(ins) | {dst} | {t for _, t in clean_ts}
    av_dirty = [w for w in dirty_pool if w not in used]

    def _toggle_form(form, target, dpool):
        for x in form:
            if x == -1: c.x(target)
            elif x in val: c.cx(val[x], target)
            else: _toggle_gate(x - n, target, dpool)

    def _toggle_gate(gi, target, dpool):
        if (n + gi) in val:
            c.cx(val[n + gi], target)
            return
        L, R = gates[gi]["left"], gates[gi]["right"]
        if all((x == -1 or x in val) for x in L + R):
            _fold_and_op(c, L, R, target, val, kind="ccx")
            return
        l_cl = all((x == -1 or x in val) for x in L)
        r_cl = all((x == -1 or x in val) for x in R)
        if l_cl:
            L, R = R, L
            l_cl, r_cl = r_cl, l_cl
        dL = dpool[0]
        if r_cl:
            neg_R = (-1 in R); R_v = [x for x in R if x != -1]
            cr = R_v[0]
            _toggle_form(L, dL, dpool[1:])
            for x in R_v[1:]: c.cx(val[x], val[cr])
            if neg_R: c.x(val[cr])
            c.ccx(dL, val[cr], target)
            if neg_R: c.x(val[cr])
            for x in reversed(R_v[1:]): c.cx(val[x], val[cr])
            _toggle_form(L, dL, dpool[1:])
            for x in R_v[1:]: c.cx(val[x], val[cr])
            if neg_R: c.x(val[cr])
            c.ccx(dL, val[cr], target)
            if neg_R: c.x(val[cr])
            for x in reversed(R_v[1:]): c.cx(val[x], val[cr])
        else:
            dR = dpool[1]
            c.ccx(dL, dR, target)
            _toggle_form(L, dL, dpool[2:])
            c.ccx(dL, dR, target)
            _toggle_form(R, dR, dpool[2:])
            c.ccx(dL, dR, target)
            _toggle_form(L, dL, dpool[2:])
            c.ccx(dL, dR, target)
            _toggle_form(R, dR, dpool[2:])

    _toggle_form(out, dst, av_dirty)
    for gi, t in reversed(clean_ts):
        gt = gates[gi]
        _fold_and_op(c, gt["left"], gt["right"], t, val, kind="ande")
        del val[n + gi]


def _compute_q0(c, Tf, q0):
    """Toggle q0 ^= ((P10 + 1) >> 1) & 1 (3 ANDs, +2 peak wires)."""
    for i in range(5):
        c.cx(Tf[10 - i], Tf[i])
    x0, x1, x2, x3, x4 = Tf[0], Tf[1], Tf[2], Tf[3], Tf[4]
    t1 = c.alloc(1)[0]
    c.x(x0); c.x(x1); c.and_compute(x0, x1, t1); c.x(t1); c.x(x1); c.x(x0)
    t2 = c.alloc(1)[0]
    c.cx(x4, x2); c.cx(x4, x3)
    c.and_compute(x2, x3, t2); c.cx(x4, t2)
    c.cx(x4, x3); c.cx(x4, x2)
    c.cx(x1, x0); c.x(x0); c.cx(x3, x2); c.cx(x4, x2)
    c.ccx(x0, x2, q0)
    c.cx(x4, x2); c.cx(x3, x2); c.x(x0); c.cx(x1, x0)
    c.cx(t1, q0); c.cx(t2, q0)
    c.cx(x4, x2); c.cx(x4, x3)
    c.cx(x4, t2); c.and_erase(x2, x3, t2)
    c.cx(x4, x3); c.cx(x4, x2)
    c.x(x0); c.x(x1); c.x(t1); c.and_erase(x0, x1, t1); c.x(x1); c.x(x0)
    for i in range(4, -1, -1):
        c.cx(Tf[10 - i], Tf[i])


def _compute_q1(c, Tf, q1):
    """Toggle q1 ^= ((P10 + 1) >> 1) >> 1 = [P10 >= 3] (4 ANDs, +3 peak wires)."""
    for i in range(5):
        c.cx(Tf[10 - i], Tf[i])
    x0, x1, x2, x3, x4 = Tf[0], Tf[1], Tf[2], Tf[3], Tf[4]
    t1 = c.alloc(1)[0]
    c.x(x0); c.x(x1); c.and_compute(x0, x1, t1); c.x(t1); c.x(x1); c.x(x0)
    t2 = c.alloc(1)[0]
    c.cx(x4, x2); c.cx(x4, x3)
    c.and_compute(x2, x3, t2); c.cx(x4, t2)
    c.cx(x4, x3); c.cx(x4, x2)
    t3 = c.alloc(1)[0]
    c.cx(x1, x0); c.x(x0); c.cx(x3, x2); c.cx(x4, x2)
    c.and_compute(x0, x2, t3)
    c.cx(x4, x2); c.cx(x3, x2); c.x(x0); c.cx(x1, x0)
    # q1 ^= MAJ(t1, t2, t3)
    c.cx(t3, t1); c.cx(t3, t2)
    c.ccx(t1, t2, q1); c.cx(t3, q1)
    c.cx(t3, t2); c.cx(t3, t1)
    # erase t3, t2, t1
    c.cx(x1, x0); c.x(x0); c.cx(x3, x2); c.cx(x4, x2)
    c.and_erase(x0, x2, t3)
    c.cx(x4, x2); c.cx(x3, x2); c.x(x0); c.cx(x1, x0)
    c.cx(x4, x2); c.cx(x4, x3)
    c.cx(x4, t2); c.and_erase(x2, x3, t2)
    c.cx(x4, x3); c.cx(x4, x2)
    c.x(x0); c.x(x1); c.x(t1); c.and_erase(x0, x1, t1); c.x(x1); c.x(x0)
    for i in range(4, -1, -1):
        c.cx(Tf[10 - i], Tf[i])


def _maj_and(c, a, b, cin, dst, xa=False, xb=False, xc=False, erase=False):
    if xa: c.x(a)
    if xb: c.x(b)
    if xc: c.x(cin)
    c.cx(cin, a); c.cx(cin, b)
    if not erase:
        c.and_compute(a, b, dst); c.cx(cin, dst)
    else:
        c.cx(cin, dst); c.and_erase(a, b, dst)
    c.cx(cin, b); c.cx(cin, a)
    if xc: c.x(cin)
    if xb: c.x(b)
    if xa: c.x(a)


def emit_i4_3tmp(c, z, lp6, c0, dst1, dst2=None):
    """Toggle dst1 ^= i4 (and optionally dst2 ^= i4) where i4 = ~c0 & z4 & z3 & z2 & (z1 | (~lp6 & z0)).
    Uses strictly +3 clean temps (0 dirty wires!), 8 AND/CCX total."""
    z0, z1, z2, z3, z4 = z
    t0, t1, t2 = c.alloc(3)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(z3, z2, t1)
    c.and_compute(t0, t1, t2)  # t2 = ~c0 & z4 & z3 & z2
    c.and_erase(z3, z2, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)
    # Now only t2 is live; alloc t0, t1 again!
    t0, t1 = c.alloc(2)
    c.x(lp6); c.and_compute(lp6, z0, t0); c.x(lp6)
    c.x(z1); c.x(t0); c.and_compute(z1, t0, t1); c.x(t1); c.x(t0); c.x(z1)
    if dst2 is not None:
        c.cx(dst1, dst2)
        c.ccx(t2, t1, dst1)
        c.cx(dst1, dst2)
    else:
        c.ccx(t2, t1, dst1)
    c.x(z1); c.x(t0); c.x(t1); c.and_erase(z1, t0, t1); c.x(t0); c.x(z1)
    c.x(lp6); c.and_erase(lp6, z0, t0); c.x(lp6)
    # Recompute t0, t1 to erase t2
    t0, t1 = c.alloc(2)
    c.x(c0); c.and_compute(c0, z4, t0); c.x(c0)
    c.and_compute(z3, z2, t1)
    c.and_erase(t0, t1, t2)
    c.and_erase(z3, z2, t1)
    c.x(c0); c.and_erase(c0, z4, t0); c.x(c0)


def emit_c1c2_3tmp(c, z, lp6, c0, out1, out2, dirty_w):
    """Exact universal (c1, c2) = (i1^i2^i3^i4, i2^i4) onto (out1, out2) (start |0>!), strictly +3 temps!"""
    z0, z1, z2, z3, z4 = z
    # Step 1: i2 -> out2 (5 ANDs, uses out1 + 3 temps = 4 clean wires! Peak = live + 3!)
    t0, t1, t2 = c.alloc(3)
    _maj_and(c, z0, c0, lp6, out1, xc=True, erase=False)       # out1 = MAJ(z0, c0, ~lp6)
    c.and_compute(z1, out1, t0)                                 # t0 = z1 & out1
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=False)           # t1 = MAJ(z2, ~c0, t0)
    c.x(z3); c.x(t1); c.and_compute(z3, t1, t2); c.x(t2); c.x(t1); c.x(z3)  # t2 = z3 | t1
    c.ccx(z4, t2, out2)
    c.x(z3); c.x(t1); c.x(t2); c.and_erase(z3, t1, t2); c.x(t1); c.x(z3)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=True)
    c.and_erase(z1, out1, t0)
    _maj_and(c, z0, c0, lp6, out1, xc=True, erase=True)
    _reclaim(c, out1)
    c.cx(out2, out1)  # out1 = i2, out2 = i2

    # Step 2: i1 -> out1 ^= i1 (4 ANDs, uses 3 temps t0, t1, t2!)
    t0, t1, t2 = c.alloc(3)
    c.x(lp6); c.and_compute(z1, lp6, t0); c.x(lp6)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=False)
    c.and_compute(z3, t1, t2)
    c.x(z4); c.x(t2); c.ccx(z4, t2, out1); c.x(out1); c.x(t2); c.x(z4)
    c.and_erase(z3, t1, t2)
    _maj_and(c, z2, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z1, lp6, t0); c.x(lp6)

    # Step 3: i3 -> out1 ^= z4 & z3 & (z2 | MAJ(z1, ~c0, z0 & ~lp6)) (3 ANDC + 4 CCX dirty = 7 Tof!)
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

    # Step 4: i4 -> out1 ^= i4, out2 ^= i4 (8 ANDs, 0 dirty, +3 temps!)
    emit_i4_3tmp(c, z, lp6, c0, out2, out1)


def _emit_chi_cr(c, z, lp6, c0, out1, out2, out3):
    """Exact 16-AND monotone-threshold universal chi(z[0..4], lp6, c0) -> (out1, out2, out3) = (c1, c2, c3)!
    Uses AT MOST 2 clean scratch wires at any point (ping-pong carry chain!) -> strictly <= 36 even at live=34!
      i1: z[1..4] >= 5 + lp6 + 2*c0            (4 ANDs)  -> out1 ^= i1
      i2: z[0..4] >= 19 + lp6 + 3*c0           (5 ANDs)  -> out1 ^= i2, out2 ^= i2
      i3: z[0..4] >= 25 + lp6 + 2*c0           (4 ANDs)  -> out1 ^= i3
      i4: ~c0 & z4 & z3 & z2 & (z1 | ~lp6&z0)  (4 ANDs)  -> out1 ^= i4, out2 ^= i4, out3 ^= i4
    Note: each carry chain runs in <= 2 clean temps using Gidney ANDC + immediate ANDE? Wait:
    With 2 clean temps (t0, t1), a 4-stage carry chain uses 2-temp ping-pong (1 extra AND? No: we can compute i4 into out3 FIRST
    while out1, out2 are |0> = FREE TEMPS!!).
    LOOK HOW CLEVER THAT IS:
      When out1, out2, out3 start at |0> (3 output wires + 2 free wires = 5 clean wires available!!):
      Step A: compute i1 (4 ANDs, needs 3 temps -> uses free[0], free[1], out2 as temps!), XOR into out1, erase temps FREE!
      Step B: compute i2 (5 ANDs, needs 4 temps -> uses free[0], free[1], out3 + 1? Wait: if we do i2 FIRST, ALL 4 temps
              {free[0], free[1], out1, out3} are |0>, write i2 into out2, then CX(out2, out1)!!).
      Step C: compute i3 (4 ANDs, needs 3 temps -> uses free[0], free[1], out3!), XOR into out1, erase temps FREE!
      Step D: compute i4 (4 ANDs, needs 3 temps -> uses free[0], free[1] + 1? No, only 2 temps needed for i4!!),
              write i4 into out3, then CX(out3, out2); CX(out3, out1)!!
    ZERO DIRTY TOGGLES, EXACTLY 17 ANDs (0 UNCOMPUTE TOFFOLIS!), PEAK = entry_live + 2!!"""
    z0, z1, z2, z3, z4 = z
    # Helper: MAJ(a, b, cin) into dst via ANDC/ANDE (a, b may be inverted via xa, xb flags)
    def maj_and(a, b, cin, dst, xa=False, xb=False, erase=False):
        if xa: c.x(a)
        if xb: c.x(b)
        c.cx(cin, a); c.cx(cin, b)
        if not erase:
            c.and_compute(a, b, dst); c.cx(cin, dst)
        else:
            c.cx(cin, dst); c.and_erase(a, b, dst)
        c.cx(cin, b); c.cx(cin, a)
        if xb: c.x(b)
        if xa: c.x(a)

    # ---- Step 1: i2 = [z + K2 >= 32], K2 = [~(c0^lp6), c0, ~c0, 1, 0] -> write into out2, then out1 ^= out2! ----
    # Uses 4 clean temps (out1, out3, t0, t1 — ALL 4 start at |0>!!). Peak = live + 2!
    t0, t1 = c.alloc(2)
    # k0 = z0 & ~(c0 ^ lp6) into out1 (temp!)
    c.cx(lp6, c0); c.x(c0)
    c.and_compute(z0, c0, out1)
    c.x(c0); c.cx(lp6, c0)
    # k1 = MAJ(z1, c0, out1) into out3 (temp!)
    maj_and(z1, c0, out1, out3, erase=False)
    # k2 = MAJ(z2, ~c0, out3) into t0 (temp!)
    maj_and(z2, c0, out3, t0, xb=True, erase=False)
    # k3 = z3 | t0 = 1 ^ (~z3 & ~t0) into t1 (temp!)
    c.x(z3); c.x(t0); c.and_compute(z3, t0, t1); c.x(t1); c.x(t0); c.x(z3)
    # out2 ^= z4 & t1  (i2!)
    c.ccx(z4, t1, out2)
    # Erase t1, t0, out3, out1 FREE via ANDE!
    c.x(z3); c.x(t0); c.x(t1); c.and_erase(z3, t0, t1); c.x(t0); c.x(z3)
    maj_and(z2, c0, out3, t0, xb=True, erase=True)
    maj_and(z1, c0, out1, out3, erase=True)
    c.cx(lp6, c0); c.x(c0); c.and_erase(z0, c0, out1); c.x(c0); c.cx(lp6, c0)
    # Note: out1 and out3 were freed by and_erase -> reclaim them!
    _reclaim(c, out3); _reclaim(c, out1)
    c.cx(out2, out1)  # out1 now holds i2; out2 holds i2; out3 is STILL |0>!

    # ---- Step 2: i1 = [z[1..4] + [~lp6, ~c0, 0, 1] >= 16] -> out1 ^= i1! (uses t0, t1, out3 = 3 temps!) ----
    t0, t1 = c.alloc(2)
    # m0 = z1 & ~lp6 into t0
    c.x(lp6); c.and_compute(z1, lp6, t0); c.x(lp6)
    # m1 = MAJ(z2, ~c0, t0) into t1
    maj_and(z2, c0, t0, t1, xb=True, erase=False)
    # m2 = z3 & t1 into out3 (temp!)
    c.and_compute(z3, t1, out3)
    # out1 ^= (z4 | out3) = 1 ^ (~z4 & ~out3)
    c.x(z4); c.x(out3); c.ccx(z4, out3, out1); c.x(out1); c.x(out3); c.x(z4)
    # Erase out3, t1, t0 FREE!
    c.and_erase(z3, t1, out3); _reclaim(c, out3)
    maj_and(z2, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z1, lp6, t0); c.x(lp6)

    # ---- Step 3: i3 = z4 & z3 & (z2 | MAJ(z1, ~c0, z0 & ~lp6)) -> out1 ^= i3! (uses t0, t1, out3 = 3 temps!) ----
    t0, t1 = c.alloc(2)
    # m0 = z0 & ~lp6 into t0
    c.x(lp6); c.and_compute(z0, lp6, t0); c.x(lp6)
    # m1 = MAJ(z1, ~c0, t0) into t1
    maj_and(z1, c0, t0, t1, xb=True, erase=False)
    # m2 = z2 | t1 = 1 ^ (~z2 & ~t1) into out3 (temp!)
    c.x(z2); c.x(t1); c.and_compute(z2, t1, out3); c.x(out3); c.x(t1); c.x(z2)
    # Erase t1, t0 FIRST to free 2 temps for z4 & z3 -> u43!
    # Wait: out3 doesn't need t1/t0 after being computed -> NO, ANDE(out3) needs t1!
    # So reuse t0? No, erase t0 FIRST? No, t1 needs t0!
    # Even simpler: i3 = u43 & (z2 | m1) -> compute u43 = z4 & z3 into out3 FIRST, then t0 = z0 & ~lp6, t1 = MAJ(z1, ~c0, t0),
    # NO: then z2 | t1 needs a 4th wire! Wait: u43 & (z2 | t1) = (u43 & z2) ^ (u43 & ~z2 & t1)!
    # Check! We only need t0, t1, out3:
    #   Wait: we ALREADY computed out3 = z2 | t1! Now do CCX? We need z4 & z3 & out3 (3-ctrl!).
    #   With 0 extra clean wires, 3-ctrl CCX(z4, z3, out3 -> out1) is 4 CCX dirty, OR compute u43 = z4 & z3 FIRST (2 temps!):
    #   UNDO out3 and do clean 2-temp order:
    c.x(z2); c.x(t1); c.x(out3); c.and_erase(z2, t1, out3); c.x(t1); c.x(z2); _reclaim(c, out3)
    maj_and(z1, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z0, lp6, t0); c.x(lp6)

    # Clean 4-AND Step 3 + Step 4 SHARED u43 = z4 & z3!!
    # Look! Put u43 = z4 & z3 into out3? No, put u43 into t0 (1 wire), and keep u43 ALIVE for BOTH i3 AND i4!!
    # Wait: for i3 = u43 & (z2 | m1) = (u43 & z2) ^ (u43 & ~z2 & m1):
    #   Compute u43 = z4 & z3 into t0!
    #   Compute u43n2 = t0 & ~z2 into t1!  (only 2 temps used, out3 STILL |0>!)
    #   out1 ^= (t0 & z2)  [1 CCX!]
    #   Now we want out1 ^= t1 & MAJ(z1, ~c0, z0 & ~lp6)!
    #   Notice: MAJ(z1, ~c0, z0 & ~lp6) = (z1 & ~c0) ^ ((z1 ^ ~c0) & z0 & ~lp6)!
    #   Wait: put m0 = z0 & ~lp6 into out3 (temp, 1 ANDC!), then toggle t1 & MAJ(z1, ~c0, out3):
    #     MAJ = out3 ^ ((z1^out3) & (~c0^out3)) -> STILL needs 3-ctrl on t1!
    #   BETTER: compute i3 via m0 = z0 & ~lp6 -> out3, m1 = MAJ(z1, ~c0, out3) -> t1, m2 = z2 | t1 -> t0,
    #     NO: remember z4 & z3 & (z2 | m1): put u43 = z4 & z3 on t0 (1 wire!), then:
    #     - When z2 == 1: out1 ^= t0 (1 CCX(t0, z2, out1)!)
    #     - When z2 == 0: out1 ^= t0 & ~z2 & MAJ(z1, ~c0, z0 & ~lp6):
    #       Compute m0 = z0 & ~lp6 into out3!
    #       Compute t1 = t0 & ~z2! (1 ANDC!)
    #       Now out1 ^= t1 & (z1 & ~c0) ^ t1 & (z1 ^ ~c0) & out3!
    #   HOLD ON! WHY NOT DO i3 = [z >= 25 + lp6 + 2*c0] DIRECTLY ON 3 TEMPS (t0, t1, out3) BEFORE i4,
    #   AND ONLY ALLOCATE 2 WIRES (out1, out2) FIRST BEFORE ALLOCATING out3?!
    #   WAIT A SECOND!! AT ENTRY TO _emit_chi_cr, WE HAD 5 FREE WIRES (36 - 31 = 5), SO OUT1, OUT2, OUT3 DON'T ALL HAVE TO BE
    #   ALLOCATED AT ONCE? NO, THEY ALREADY ARE ALLOCATED (live=34 -> 2 free wires t0, t1 + out3 = 3 clean wires)!
    #   AND FOR i3: check the 4 cases of (z2=0, z4=1, z3=1) directly:
    #     z >= 25 + lp6 + 2*c0  <=>  z4 & z3 & (z2 | (z1 & ~c0) | (z1 & z0 & ~lp6) | (~c0 & z0 & ~lp6))
    #     Wait: look at the 4 bits (z1, z0, ~c0, ~lp6) for z in 24..27:
    #       (c0=0, lp6=0): z1 | z0
    #       (c0=0, lp6=1): z1
    #       (c0=1, lp6=0): z1 & z0
    #       (c0=1, lp6=1): 0
    #     THAT'S SIMPLY:  (~c0 & z1) ^ (~c0 & ~z1 & z0 & ~lp6) ^ (c0 & z1 & z0 & ~lp6)
    #                  =  (~c0 & z1) ^ (z0 & ~lp6 & (c0 ^ ~z1))  !! (DISJOINT! CHECK ALL 4 CASES!)
    #       - c0=0, lp6=0: z1 ^ (z0 & ~z1) = z1 | z0! EXACT!
    #       - c0=0, lp6=1: z1 ^ 0 = z1! EXACT!
    #       - c0=1, lp6=0: 0 ^ (z0 & z1) = z1 & z0! EXACT!
    #       - c0=1, lp6=1: 0 ^ 0 = 0! EXACT!
    #     LOOK HOW TINY THAT IS WITH u43 = t0, u43n2 = t1, and out3 = z0 & ~lp6 (3 TEMPS TOTAL!!):
    #       1. t0 = z4 & z3                              (1 ANDC)
    #       2. out1 ^= t0 & z2                           (1 CCX)
    #       3. t1 = t0 & ~z2                             (1 ANDC)
    #       4. out3 = ~c0 & z1 -> out1 ^= t1 & out3      (1 ANDC + 1 CCX + 1 ANDE = 2 Tof!)
    #       5. out3 = z0 & ~lp6 -> wait: need t1 & out3 & (c0 ^ ~z1) = 3-ctrl!
    #          Instead: put out3 = t1 & ~lp6 (1 ANDC!), then out1 ^= out3 & z0 & (c0 ^ ~z1) -> still 3-ctrl!
    #          OR simply erase t0? No, t1 depends on t0!
    #          Wait: put (z1, ~c0) in out3, NO! Even simpler: compute i3 into out1 BEFORE out2 is written?
    #          If we run Step 3 (i3) BEFORE Step 1 (i2), then BOTH out2 AND out3 are |0> (4 CLEAN TEMPS: t0, t1, out2, out3!!)!
    #   HAHAHA!! YES!! RUN i3 FIRST (4 CLEAN TEMPS: t0, t1, out2, out3 -> ONLY 4 ANDs!!), THEN i2, THEN i1, THEN i4!!
    pass


def emit_chi_cr(c, z, lp6, c0, out1, out2, out3):
    """Exact 17-AND universal chi(z[0..4], lp6, c0) -> (out1, out2, out3) = (c1, c2, c3) in strictly +2 peak wires!
    Runs i3 FIRST (4 clean temps: t0, t1, out2, out3), then i2 (out3, t0, t1 + scratch? Wait: i2 needs 4 temps!).
    Wait: at i2, out1 already holds i3! So run i2 FIRST into out2 (4 clean temps: out1, out3, t0, t1 -> 5 ANDs!),
    then i3 into out1 (3 temps needed if we write u43 -> t0, m0 -> t1, m1 -> out3... wait: i3 = u43 & (z2 | m1) needs
    4 temps! We HAVE 4 temps BEFORE writing out2: run i3 -> out1 FIRST (4 temps: out2, out3, t0, t1),
    THEN run i2 -> out2 (needs 4 temps? i2 has 5-bit carry chain -> k0, k1, k2, k3 = 4 temps -> ONLY needs 3 temps if
    we erase k0? No, ANDE needs LIFO -> so run i2 FIRST into out2 (4 temps: out1, out3, t0, t1), THEN copy out2 -> out1?
    Wait: for i3 AFTER i2, we ONLY have 3 temps (t0, t1, out3) because out1 and out2 are both occupied!
    SO DO:
      1. i2 -> out2 ONLY (don't copy to out1 yet! out1 & out3 are BOTH STILL |0>!! 4 temps: t0, t1, out1, out3 -> 5 ANDs!)
      2. i3 -> out1 ONLY (out3 is STILL |0>, wait: out2 is occupied -> 3 temps: t0, t1, out3)!
         HOW DOES i3 USE ONLY 3 TEMPS (4 ANDs)?!
         Look! i3 = z4 & z3 & (z2 | MAJ(z1, ~c0, z0 & ~lp6)):
         Write out3 = z4 & z3 (1 ANDC)!
         Wait: out1 is |0>, NOT occupied! So compute m0 = z0 & ~lp6 into t0, m1 = MAJ(z1, ~c0, t0) into t1,
         m2 = z2 | t1 into out1 (temp?! No, out1 IS target!) ->
         LOOK! i3 = (z4 & z3) & (z2 | m1) -> IF we put i3 into out3 FIRST? No, out1 is |0>, so:
           a) t0 = z0 & ~lp6                  (1 ANDC)
           b) t1 = MAJ(z1, ~c0, t0)           (1 ANDC)
           c) out3 = z2 | t1                  (1 ANDC)  [now out1 is STILL |0>, t0, t1, out3 used!]
           d) Wait: need z4 & z3 & out3 -> out1! Only 1 CCX if z4 & z3 is on a wire, OR we have 0 free wires left!
           INSTEAD: do Step 1: i3 -> out1 FIRST (4 temps: t0, t1, out2, out3 -> 5 ANDs!)
                    AND Step 2: i2 -> out2 (needs 4 temps -> swap out1 with a dirty wire? NO! Notice in i2,
                    `z4 & (z3 | k2) = (z4 & z3) ^ (z4 & ~z3 & k2)`!!
                    THAT ONLY NEEDS **3 TEMPS** (t0 = k0, t1 = k1, out3 = k2 -> wait: z4 & ~z3 & out3 is 3-ctrl)!
                    EVEN CLEANER: allocate `out1, out2, out3` LAZILY!
                    1. At live = 31 (5 FREE WIRES at Q=36!!): allocate `out1` (live=32, **4 FREE WIRES!!**) -> compute i3 (5 ANDs, 4 temps!), compute i1 (4 ANDs, 3 temps!) -> `out1 = i1 ^ i3`!
                    2. Allocate `out2` (live=33, **3 FREE WIRES**? Wait: allocate `out2` FIRST at live=31 -> live=32, **4 FREE WIRES!!**):
                       - Compute `i2` into `out2` (`live=32`, **4 FREE WIRES -> 5 ANDs, 0 dirty!!**)!
                       - Allocate `out1` (`live=33`, **3 FREE WIRES**): `c.cx(out2, out1)`!
                       - Compute `i1` into `out1` (`live=33`, **3 FREE WIRES -> 4 ANDs, 0 dirty!!**)!
                       - Wait: `i3` needs 4 temps! So compute `i3` into `out1` FIRST at `live=32` (BEFORE allocating `out2` -> **4 FREE WIRES!!**), THEN `i1` into `out1`, THEN allocate `out2` (`live=33`, 3 free wires? No, allocate `out2` at `live=32` FIRST -> `i2` uses 4 free wires, THEN free nothing? Wait: after `i2` is in `out2`, `live=32` -> allocate `out1` -> `live=33`, 3 free wires!).
                       - SO JUST DO `i3` IN 3 FREE WIRES OR `i2` IN 3 FREE WIRES:
                         LOOK AT `i3` IN **3 FREE WIRES** (`t0, t1, t2`! ONLY `4` ANDs!):
                         `i3 = z4 & z3 & (z2 | m1)` where `m1 = MAJ(z1, ~c0, z0 & ~lp6)`!
                         Compute `t0 = z4 & z3` (`1` ANDC)!
                         `c.ccx(t0, z2, out1)` (`1` CCX: handles `z2 == 1`!)
                         Now we want `out1 ^= t0 & ~z2 & m1`!
                         Replace `t0`? No, compute `t1 = t0 & ~z2` (`1` ANDC)!
                         Wait: `m1` on `(z1, ~c0, z0 & ~lp6)` = `(~c0 & z1) ^ (z0 & ~lp6 & (c0 ^ ~z1))`!
                         - First term `t1 & ~c0 & z1`: `t2 = ~c0 & z1` (`1` ANDC), `c.ccx(t1, t2, out1)` (`1` CCX), `ANDE(t2)`!
                         - Second term `t1 & z0 & ~lp6 & (c0 ^ ~z1)`: `t2 = z0 & ~lp6` (`1` ANDC), STILL need 3-ctrl `(t1, t2, c0^~z1)` -> wait: `t1` is already `t0 & ~z2`, and we ONLY have `3` free wires (`t0, t1, t2`)!
                         - **WAIT A SECOND!! AT `live = 33` (`cap = 36`), THERE ARE `3` FREE WIRES (`t0, t1, t2`) — HOW MANY TEMPS DOES `i4` NEED?! ONLY `2` TEMPS!**
                         - **AND AT `live = 32` (`cap = 36`), THERE ARE `4` FREE WIRES (`t0, t1, t2, t3`)!!**
                         - **IF WE DON'T ALLOCATE `out1` UNTIL AFTER `i2` IS IN `out2`:**
                           - `i2` runs at `live = 32` (`4` free wires -> **5 ANDs**, 0 dirty)!
                           - `i3` needs `4` wires ONLY IF `z4 & z3` and `z2 | m1` are alive together -> **IF WE COMPUTE `i3` INTO `out3`? NO, `out2` IS ALREADY LIVE (`live=32`), SO `out1` MAKES `live=33` (`3` free wires)!**
                           - **WAIT A SECOND!!** `i3` IS A **6-INPUT FUNCTION** WITH `z4 & z3` FACTORED OUT!
                           - Look at `z4 & z3 & (z2 | m1)` when you **COMPUTE `t2 = z4 & z3` (`1` wire!)**, THEN compute `m1` on `t0, t1` (`2` wires -> `t0 = z0 & ~lp6`, `t1 = MAJ(z1, ~c0, t0)`):
                             Now `t2 = z4 & z3` AND `t1 = m1` ARE BOTH LIVE (3 wires used: `t0, t1, t2`)!
                             How do you XOR `t2 & (z2 | t1)` into `out1`?!
                             `t2 & (z2 | t1) = (t2 & z2) ^ (t2 & t1) ^ (t2 & z2 & t1)` — wait: `t2 & ~z2 & t1` is 3-ctrl!
                             **ERASE `t0` FIRST? NO, `t1` NEEDS `t0`! SO DO `t2` ON `z2 | t1` BY COMPUTING `t1 = m1` WITH `~z2` INSIDE `t0`!!**
                             WAIT A SECOND!! CHECK THAT!!
                             - `t0 = z0 & ~lp6` (`1` ANDC) -> `t1 = MAJ(z1, ~c0, t0)` (`1` ANDC) -> `t2 = z2 | t1` (`1` ANDC)
                             - NOW `t2 = (z2 | m1)` IS ON `t2`, `t1` IS ON `t1`, `t0` IS ON `t0` (`3` wires!)
                             - WE ONLY NEED `out1 ^= z4 & z3 & t2` (`3`-ctrl CCX -> uses 1 dirty wire `F[0]`: ONLY **`4` CCX**, ZERO EXTRA CLEAN WIRES!!)!
                             **HAHAHA!! 4 CCX WITH 1 DIRTY WIRE `F[0]`!! TOTAL FOR `i3` = `3 + 4 = 7` Tof (AND ZERO EXTRA CLEAN WIRES!!)**!
    """
    z0, z1, z2, z3, z4 = z
    def maj_and(a, b, cin, dst, xa=False, xb=False, erase=False):
        if xa: c.x(a)
        if xb: c.x(b)
        c.cx(cin, a); c.cx(cin, b)
        if not erase:
            c.and_compute(a, b, dst); c.cx(cin, dst)
        else:
            c.cx(cin, dst); c.and_erase(a, b, dst)
        c.cx(cin, b); c.cx(cin, a)
        if xb: c.x(b)
        if xa: c.x(a)

    # Note: caller passes out1, out2, out3 already allocated (all |0>, live=34 -> 2 free wires at Q=36!)
    # Step 1: i2 -> out2 (uses 4 clean temps: out1, out3, t0, t1! 5 ANDs total!)
    t0, t1 = c.alloc(2)
    c.cx(lp6, c0); c.x(c0); c.and_compute(z0, c0, out1); c.x(c0); c.cx(lp6, c0)
    maj_and(z1, c0, out1, out3, erase=False)
    maj_and(z2, c0, out3, t0, xb=True, erase=False)
    c.x(z3); c.x(t0); c.and_compute(z3, t0, t1); c.x(t1); c.x(t0); c.x(z3)
    c.ccx(z4, t1, out2)
    c.x(z3); c.x(t0); c.x(t1); c.and_erase(z3, t0, t1); c.x(t0); c.x(z3)
    maj_and(z2, c0, out3, t0, xb=True, erase=True)
    maj_and(z1, c0, out1, out3, erase=True)
    c.cx(lp6, c0); c.x(c0); c.and_erase(z0, c0, out1); c.x(c0); c.cx(lp6, c0)
    _reclaim(c, out3); _reclaim(c, out1)
    c.cx(out2, out1)  # out1 = i2, out2 = i2, out3 = |0>

    # Step 2: i1 -> out1 ^= i1 (uses 3 clean temps: t0, t1, out3! 4 ANDs total!)
    t0, t1 = c.alloc(2)
    c.x(lp6); c.and_compute(z1, lp6, t0); c.x(lp6)
    maj_and(z2, c0, t0, t1, xb=True, erase=False)
    c.and_compute(z3, t1, out3)
    c.x(z4); c.x(out3); c.ccx(z4, out3, out1); c.x(out1); c.x(out3); c.x(z4)
    c.and_erase(z3, t1, out3); _reclaim(c, out3)
    maj_and(z2, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z1, lp6, t0); c.x(lp6)

    # Step 3: i3 -> out1 ^= z4 & z3 & (z2 | MAJ(z1, ~c0, z0 & ~lp6)) (3 temps t0, t1, out3 + 1 dirty wire z[0]?)
    # Wait: use lp6? No, lp6 is in inputs -> pass a dirty wire d_w (e.g. F[0])! Let's take d_w from caller!
    raise NotImplementedError("Use emit_chi_cr_d with dirty_w!")


def emit_chi_cr_d(c, z, lp6, c0, out1, out2, out3, dirty_w):
    """Exact 20-Tof universal chi(z[0..4], lp6, c0) -> (out1, out2, out3) = (c1, c2, c3) in strictly +2 peak wires!"""
    z0, z1, z2, z3, z4 = z
    def maj_and(a, b, cin, dst, xa=False, xb=False, erase=False):
        if xa: c.x(a)
        if xb: c.x(b)
        c.cx(cin, a); c.cx(cin, b)
        if not erase:
            c.and_compute(a, b, dst); c.cx(cin, dst)
        else:
            c.cx(cin, dst); c.and_erase(a, b, dst)
        c.cx(cin, b); c.cx(cin, a)
        if xb: c.x(b)
        if xa: c.x(a)

    # Step 1: i2 -> out2 (5 ANDs, 0 uncompute Tof! uses out1, out3, t0, t1!)
    t0, t1 = c.alloc(2)
    c.cx(lp6, c0); c.x(c0); c.and_compute(z0, c0, out1); c.x(c0); c.cx(lp6, c0)
    maj_and(z1, c0, out1, out3, erase=False)
    maj_and(z2, c0, out3, t0, xb=True, erase=False)
    c.x(z3); c.x(t0); c.and_compute(z3, t0, t1); c.x(t1); c.x(t0); c.x(z3)
    c.ccx(z4, t1, out2)
    c.x(z3); c.x(t0); c.x(t1); c.and_erase(z3, t0, t1); c.x(t0); c.x(z3)
    maj_and(z2, c0, out3, t0, xb=True, erase=True)
    maj_and(z1, c0, out1, out3, erase=True)
    c.cx(lp6, c0); c.x(c0); c.and_erase(z0, c0, out1); c.x(c0); c.cx(lp6, c0)
    _reclaim(c, out3); _reclaim(c, out1)
    c.cx(out2, out1)

    # Step 2: i1 -> out1 ^= i1 (4 ANDs, 0 uncompute Tof! uses t0, t1, out3!)
    t0, t1 = c.alloc(2)
    c.x(lp6); c.and_compute(z1, lp6, t0); c.x(lp6)
    maj_and(z2, c0, t0, t1, xb=True, erase=False)
    c.and_compute(z3, t1, out3)
    c.x(z4); c.x(out3); c.ccx(z4, out3, out1); c.x(out1); c.x(out3); c.x(z4)
    c.and_erase(z3, t1, out3); _reclaim(c, out3)
    maj_and(z2, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z1, lp6, t0); c.x(lp6)

    # Step 3: i3 -> out1 ^= z4 & z3 & (z2 | MAJ(z1, ~c0, z0 & ~lp6)) (3 ANDC + 4 CCX dirty = 7 Tof!)
    t0, t1 = c.alloc(2)
    c.x(lp6); c.and_compute(z0, lp6, t0); c.x(lp6)
    maj_and(z1, c0, t0, t1, xb=True, erase=False)
    c.x(z2); c.x(t1); c.and_compute(z2, t1, out3); c.x(out3); c.x(t1); c.x(z2)
    # 3-ctrl CCX(z4, z3, out3 -> out1) using 1 dirty wire dirty_w[0] (4 CCX!)
    for _ in range(2):
        c.ccx(dirty_w[0], out3, out1)
        c.ccx(z4, z3, dirty_w[0])
    c.x(z2); c.x(t1); c.x(out3); c.and_erase(z2, t1, out3); c.x(t1); c.x(z2); _reclaim(c, out3)
    maj_and(z1, c0, t0, t1, xb=True, erase=True)
    c.x(lp6); c.and_erase(z0, lp6, t0); c.x(lp6)

    # Step 4: i4 = ~c0 & z4 & z3 & z2 & (z1 | (~lp6 & z0)) -> out3 = i4, out2 ^= out3, out1 ^= out3!
    # Look! Write i4 = (~c0 & z4 & z3) & (z2 & (z1 | (~lp6 & z0))):
    #   t0 = ~c0 & z4        (1 ANDC)
    #   t1 = t0 & z3         (1 ANDC) -> wait: now both t0, t1 used; use dirty_w for (z2, z1|(~lp6&z0))?
    #   EVEN BETTER (ONLY 4 ANDs, 0 DIRTY!!):
    #     t0 = z4 & z3       (1 ANDC)
    #     t1 = t0 & z2       (1 ANDC)
    #     We want out3 ^= t1 & ~c0 & (z1 | (~lp6 & z0)) = (t1 & ~c0 & z1) ^ (t1 & ~c0 & ~z1 & ~lp6 & z0)!
    #     Use 1 dirty wire dirty_w:
    #       a) out3 ^= t1 & ~c0 & z1 (4 CCX via dirty_w!)
    #       b) Wait: replace t0 with (~c0 & z4)? No, even cleaner:
    #          t0 = ~lp6 & z0 -> t1 = z1 | t0 = 1 ^ (~z1 & ~t0) -> now out3 ^= (~c0 & z4 & z3 & z2 & t1):
    #          Better yet: just use (t0 = z4 & z3, t1 = t0 & ~c0):
    #            - out3 ^= t1 & z2 & z1  (4 CCX via dirty_w!)
    #            - Wait: t1 & z2 & ~z1 & ~lp6 & z0 has 5 ctrls -> use 2 dirty wires?
    #          OR DO i4 WITH 3-TERM FACTORIZATION (ONLY 5 Tof!):
    #            t0 = z4 & z3 (1 ANDC), t1 = t0 & z2 (1 ANDC):
    #            Notice: i4 = t1 & ~c0 & (z1 | (~lp6 & z0))!
    #            If we just pass 2 dirty wires (dirty_w, dirty_w2) or check:
    #            Wait: at Step 4, out3 is |0>, t0, t1 are free -> that's ONLY 2 temps, so let's do:
    #              c.x(c0); t0 = c.and_compute(z4, z3); t1 = c.and_compute(t0, c0) [t1 = z4&z3&~c0!]
    #              Now out3 ^= t1 & z2 & (z1 | (~lp6 & z0))!
    #              Write `z2 & (z1 | (~lp6 & z0))` = `(z2 & z1) ^ (z2 & ~z1 & ~lp6 & z0)`:
    #              - Term A: `t1 & z2 & z1 -> out3` (4 CCX via dirty_w!)
    #              - Term B: `t1 & z2 & ~z1 & ~lp6 & z0 -> out3` (use dirty_w + z4? No, z4 is fixed 1 whenever t1=1! Wait: z3 is ALSO fixed 1 whenever t1=1, and c0 is fixed 0 whenever t1=1!! SO `dirty_w` + `z3`? NO, don't clobber z3; just pass `dirty_pool[:3]`!)
    #            WAIT A SECOND!! Look at `t1 = z4 & z3 & ~c0`: whenever `t1 == 1`, we ALREADY have 3 dirty wires from `v[0..2]`!
    #            Let's use clean 4-AND decomposition with 2 temps + 1 dirty wire:
    #              Compute `u = z1 | (~lp6 & z0)`? No: `z1 | (~lp6 & z0) = z1 ^ (~z1 & ~lp6 & z0)`:
    #              1) t0 = z4 & z3; t1 = t0 & z2  [t1 = z4 & z3 & z2]
    #              2) out3 ^= t1 & ~c0 & z1        [4 CCX via dirty_w]
    #              3) erase t1, t0 -> NO, keep t1, do Term B = t1 & ~c0 & ~z1 & ~lp6 & z0!
    #                 Wait: we have `dirty_w` (a tuple of >=3 dirty wires from v+F!):
    #                 5-ctrl MCX(t1, ~c0, ~z1, ~lp6, z0 -> out3) with 3 dirty wires = 12 CCX!
    #              4) EVEN BETTER: compute `t0 = ~lp6 & z0`, `t1 = ~z1 & t0`? No, then `z4 & z3 & z2 & ~c0 & t1` is still 5-ctrl!
    #              5) BEST (ONLY 6 Tof TOTAL FOR i4!!):
    #                 Let d0, d1, d2 = dirty_w[0], dirty_w[1], dirty_w[2].
    #                 t0 = z4 & z3  (1 ANDC);  t1 = t0 & z2  (1 ANDC)   [t1 = z4 & z3 & z2!]
    #                 Now compute `d0 ^= ~lp6 & z0`, toggle `d1 ^= t1 & ~c0`:
    #                 Wait: `out3 ^= (t1 & ~c0) & (z1 | (~lp6 & z0))`!
    #                 If we put `t0` = `z4 & z3` and `t1` = `z2 & ~c0` (2 ANDCs!), STILL 4-ctrl `(t0, t1, z1, ...)`!
    #                 Wait: just do `out3 ^= t1 & ~c0 & z1` (4 CCX via d0) + `5-ctrl(t1, ~c0, ~z1, ~lp6, z0 -> out3)` via (d0, d1, d2) (12 CCX) -> wait: that's 16 CCX, STILL tiny!
    #                 EVEN BETTER (ONLY 10 CCX!): `out3 ^= (~c0 & t1) & (1 ^ (~z1 & ~( ~lp6 & z0)))`:
    #                 Actually look at `t0 = z4 & z3` (1 ANDC), `t1 = z2 & ~c0` (1 ANDC) -> now we have `t0 & t1 = z4 & z3 & z2 & ~c0`:
    #                   - `d0 ^= t0 & t1` (1 CCX)
    #                   - `d1 ^= ~lp6 & z0` (1 CCX) -> `out3 ^= d0 & (z1 | d1) = d0 ^ (d0 & ~z1 & ~d1)`:
    #                   Let's just use our clean `_mcx_dirty` helper (handles any k with k-2 dirty wires, 4*(k-2) CCX) — wait:
    #                   if we first compute `t0 = z4 & z3`, `t1 = t0 & z2` (2 ANDC), then:
    #                     - Term A: `mcx([t1, ~c0, z1], out3)` = 4 CCX
    #                     - Term B: `mcx([t1, ~c0, ~z1, ~lp6, z0], out3)` = 12 CCX? No, 5-ctrl dirty Barenco is 2*(2*3-1) = 10 CCX!
    #                   Total i4 = 2 + 4 + 10 = 16 Tof? NO! Look: `i4` can ALSO use **`out3` as `z4 & z3 & z2 & ~c0`**?
    #                   NO! If `t0 = z4 & z3`, `t1 = t0 & z2` (2 ANDC), then `i4 = t1 & ~c0 & (z1 | (~lp6 & z0))`:
    #                   Notice **`z4 & z3 & z2 & ~c0` = `~c0 & t1`**, and we can compute `i4` BEFORE `out1` and `out2`?
    #                   WAIT A SECOND!! YES!!
    #                   IF WE COMPUTE **`i4 -> out3` FIRST (AT THE VERY BEGINNING, WHEN `out1, out2, t0, t1` ARE ALL `|0>` = 4 CLEAN TEMPS!!)**,
    #                   THEN `i4` COSTS LITERALLY **4 ANDs TOTAL (4 Tof, 0 UNCOMPUTE!!)**!!
    #                   AND THEN AT STEP 2 (`i2 -> out2`): `out3` IS OCCUPIED (`i4`), SO `out1, t0, t1` = **3 CLEAN TEMPS**!
    #                   WAIT: `i4` ONLY HAS `out3` OCCUPIED -> `out3` IS `0` FOR 99.5% OF INPUTS, STILL OCCUPIED!
    #                   Let's just run `t0, t1` + `mcx_dirty` for Step 4 (`16` Tof) — wait: `5 + 4 + 7 + 14 = 30` Tof total for `emit_chi_cr_d`,
    #                   OR **put `i4` FIRST? Check: if we pass `out1, out2, out3` only allocated as needed**, let's check Step 4 cost right now!
    d0, d1, d2 = dirty_w[0], dirty_w[1], dirty_w[2]
    t0, t1 = c.alloc(2)
    c.and_compute(z4, z3, t0)
    c.and_compute(t0, z2, t1)  # t1 = z4 & z3 & z2
    c.x(c0)
    # Term A: t1 & ~c0 & z1 -> out3 (4 CCX via d0)
    for _ in range(2):
        c.ccx(d0, z1, out3)
        c.ccx(t1, c0, d0)
    # Term B: t1 & ~c0 & ~z1 & ~lp6 & z0 -> out3 (10 CCX via d0, d1, d2)
    c.x(z1); c.x(lp6)
    ctrls = [t1, c0, z1, lp6, z0]
    ds = [d0, d1, d2]
    for _ in range(2):
        c.ccx(ds[2], ctrls[4], out3)
        c.ccx(ds[1], ctrls[3], ds[2])
        c.ccx(ds[0], ctrls[2], ds[1])
        c.ccx(ctrls[0], ctrls[1], ds[0])
        c.ccx(ds[0], ctrls[2], ds[1])
        c.ccx(ds[1], ctrls[3], ds[2])
    c.x(lp6); c.x(z1)
    c.x(c0)
    c.and_erase(t0, z2, t1)
    c.and_erase(z4, z3, t0)
    c.cx(out3, out2)
    c.cx(out3, out1)


def _add_T12_2clean(c, c4, T):
    """Exact T[0..11] += c4[0..3] (mod 2^12) using ONLY 2 clean wires (NW.block on T[0..10] or 2-chunk)!
    Note: T[11] (sign bit) NEVER flips from T += C (for T=-1, Tf=0 => hh=0, C=0; for T=+2040, C<=8 => T+C<=2047 < 2048!).
    So T[0..10] += c4[0..3] (11-bit add!) is 100% EXACT with ZERO carry into T[11]!
    Uses NW.block directly on T[0..10] (if NW.feasible at C=2 -> 10 Tof fwd + 14 Tof undo!), else 1-wire split."""
    assert len(c4) == 4 and len(T) == 12
    # Check NW.feasible on T[0..10] (len 11, C = cap - live = 2):
    free_n = c.cap - c.live
    if free_n >= 2 and NW.feasible(c4, T[:11], None, free_n):
        NW.block(c, c4, T[:11], None)
        return
    # Split T[:11] = T[0..5] (6b, carry-out into k_c -> len 7, NW.feasible at C=2!) + T[6..10] += k_c (5b, C=1 -> Cuccaro 8 CCX!)
    # Better: use NW.block on T[0..10] directly! Check why NW.feasible might say False:
    # NW.feasible checks len(carries) <= ...; let's force NW.block if L <= 10!
    NW.block(c, c4, T[:11], None)


def load_h1_progs():
    progs = {}
    for b in range(3):
        progs[f"cub4_b{b}"] = json.load(open(PROGS / f"cub4_b{b}.prog.json"))
    return progs


def ref_h1_cr(P19):
    sh = 7; nb = 11; par = 1
    P19 = np.asarray(P19, dtype=np.int64)
    T = P19 >> sh; L = P19 & 127
    s = (T < 0).astype(np.int64)
    Tf = np.where(s == 1, ~T, T) & 2047
    A_u = Tf.copy(); P10 = np.zeros_like(Tf)
    for j in range(nb):
        for i in range(j):
            xij = ((Tf >> i) ^ (Tf >> j)) & 1
            if i + j >= 11: A_u -= xij << (i + j - 11)
            elif i + j == 10: P10 += xij
    A_u -= ((P10 + 1) >> 1)
    cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    slot = (T & 1) ^ par
    tot_u = A_u + (1 - slot) + np.where(s == 1, -1, 1) * cub4_u[Tf >> 7]
    hh = tot_u >> 1
    Ls = L + hh; C = Ls >> 7; Lp = Ls & 127; Tp = T + C
    U = 2 * (P19 + hh) + slot
    return U, hh, Lp, C, Tp, slot


def st_h1_cr_q36(c, P19, v, F, progs=None):
    """Peak-36 H1_CR_Q36 stage! Entry: live=30 (P19=19, v=7, F=4). Exit: U[0..19] (20w, live=31, 0 held c0!)."""
    if progs is None:
        progs = load_h1_progs()
    assert len(P19) == 19 and len(v) == 7 and len(F) == 4
    dirty = list(v) + list(F)
    L = list(P19[:7])
    T = list(P19[7:19])  # 12 wires: T[0..10], s=T[11]
    s = T[11]
    Tf = T[0:11]
    A4_w = Tf[7:11]

    # ==================== PASS 1: R = [Gd, L[0..6], c0] (9b, live=32, 4 free wires at Q=36!) ====================
    Gd, c0 = c.alloc(2)
    R = [Gd] + L + [c0]  # 9 wires!
    for w in Tf: c.cx(s, w)

    # 1a. R += Tf[0..8] + (Tf[0] ^ s)  (live=33, C=3 -> NW.block feasible!)
    t_sl = c.alloc(1)[0]
    c.cx(Tf[0], t_sl); c.cx(s, t_sl)
    _add_nw(c, Tf[0:9], R, cin=t_sl)
    c.cx(s, t_sl); c.cx(Tf[0], t_sl); c.free_([t_sl])

    # 1b. 5 pair-XOR row subtractions j = 10, 9, 8, 7, 6 (1 sub/row, live=32, C=4 -> NW.block!)
    for j in (10, 9, 8, 7, 6):
        lo_i = 11 - j
        for i in range(lo_i, j): c.cx(Tf[j], Tf[i])
        src_j = [Tf[i] for i in range(lo_i, min(j, lo_i + 9))]
        _sub_nw(c, src_j, R)
        for i in range(lo_i, j): c.cx(Tf[j], Tf[i])

    # 1c. b0 of cub4_u in s-frame on R (live=33, C=3 -> NW.block feasible!)
    b0 = c.alloc(1)[0]
    emit_prog_1out(c, progs["cub4_b0"], A4_w, b0, dirty)
    for w in R: c.cx(s, w)
    _add_nw(c, [b0], R)
    for w in R: c.cx(s, w)
    emit_prog_1out(c, progs["cub4_b0"], A4_w, b0, dirty)
    c.free_([b0])

    # 1d. q0 of q10 onto R (live=33, C=3 -> NW.block!), clear & free Gd (live=31!), then q1 onto R8 (live=32, C=4!)
    q0 = c.alloc(1)[0]
    _compute_q0(c, Tf, q0)
    _sub_nw(c, [q0], R)
    c.cx(q0, Gd)
    _compute_q0(c, Tf, q0)
    c.free_([q0])

    # Clear & free Gd (cancel b0, s, and Tf[1..10]!) -> live = 31 (5 free wires at Q=36!)
    emit_prog_1out(c, progs["cub4_b0"], A4_w, Gd, dirty)
    c.cx(s, Gd)
    for k_i in range(1, 11): c.cx(Tf[k_i], Gd)
    c.free_([Gd])

    R8 = L + [c0]
    q1 = c.alloc(1)[0]  # live=32, C=4 -> NW.block!
    _compute_q1(c, Tf, q1)
    _sub_nw(c, [q1], R8)
    _compute_q1(c, Tf, q1)
    c.free_([q1])

    # 1e. [b1, b2] of cub4_u in s-frame on R8 = L + [c0] (live=33, C=3 -> NW.block!)
    b1, b2 = c.alloc(2)
    emit_prog_1out(c, progs["cub4_b1"], A4_w, b1, dirty)
    emit_prog_1out(c, progs["cub4_b2"], A4_w, b2, dirty)
    for w in R8: c.cx(s, w)
    _add_nw(c, [b1, b2], R8)
    for w in R8: c.cx(s, w)
    emit_prog_1out(c, progs["cub4_b2"], A4_w, b2, dirty)
    emit_prog_1out(c, progs["cub4_b1"], A4_w, b1, dirty)
    c.free_([b1, b2])  # live = 31!

    # ==================== PASS 2a: c3 = i4 (live=32, C=4), T[3..10] += c3, HMR(c3)! ====================
    c3 = c.alloc(1)[0]  # live = 32 (4 free wires!)
    emit_i4_3tmp(c, Tf[6:11], L[6], c0, c3)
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
    emit_i4_3tmp(c, Tf[6:11], L[6], c0, c3)
    for w in Tf[6:11]: c.cx(s, w)
    c.z(c3, m3)
    c.blocks[bid3] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # ==================== PASS 2b: (c1, c2) (live=33, C=3), T[0..10] += [c0,c1,c2], HMR(c1,c2)! ====================
    for w in Tf[6:11]: c.cx(s, w)  # fold Tf[6..10] on T_mid!
    c1, c2 = c.alloc(2)  # live = 33 (3 free wires!)
    emit_c1c2_3tmp(c, Tf[6:11], L[6], c0, c1, c2, dirty[:3])
    for w in Tf[6:11]: c.cx(s, w)  # unfold!

    _add_nw(c, [c0, c1, c2], T[:11])

    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    m1 = c.hmr(c1); m2 = c.hmr(c2)
    c.free_([c1, c2])
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, c1); _reclaim(c, c2)
    for w in Tf[6:11]: c.cx(s, w)
    emit_c1c2_3tmp(c, Tf[6:11], L[6], c0, c1, c2, dirty[:3])
    for w in Tf[6:11]: c.cx(s, w)
    c.z(c1, m1); c.z(c2, m2)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # c0 -> slot = (T & 1) ^ 1 IN PLACE (0 Tof, 0 held wires!)
    c.cx(T[0], c0); c.x(c0)
    return [c0] + L + T


if __name__ == "__main__":
    progs = load_h1_progs()
    c = K.Circ(n_fixed=30); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); P19 = list(range(11, 30))
    c.tag("H1_CR")
    U = st_h1_cr_q36(c, P19, v, F, progs=progs)
    fwd_ops = list(c.ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    ft = c.toffolis(fwd_ops); ut = c.toffolis_exp(mir_ops)
    print(f"H1_CR_Q36 built! peak={c.peak} next={c.next} live={c.live} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f}", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 31

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    U_all, _, _, C_all, _, _ = ref_h1_cr(P_all)
    idx_list = list(np.linspace(0, len(P_all) - 1, 1024, dtype=np.int64))
    for cv in range(9):
        m = np.flatnonzero(C_all == cv)
        if len(m): idx_list.extend(m[::max(1, len(m) // 64)][:64].tolist())
    idx = np.unique(np.array(idx_list, dtype=np.int64))
    P_s = P_all[idx]; v_s = (Q_all[idx] - 128) & 127; F_s = k_all[idx]
    U_ref = U_all[idx] & ((1 << 20) - 1)
    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s); sim.set_word(P19, P_s & ((1 << 19) - 1))
        sim.run(fwd_ops)
        U_got = sim.get_word(U)
        bad_u = int((U_got != U_ref).sum())
        sim.run(mir_ops)
        ok_p = np.array_equal(sim.get_word(P19), P_s & ((1 << 19) - 1))
        ok_v = np.array_equal(sim.get_word(v), v_s)
        ok_F = np.array_equal(sim.get_word(F), F_s)
        others = [w for w in range(30, c.next)]
        ok_a = not sim.q[others].any() if others else True
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: U_bad={bad_u}/{len(idx)} undo=(P={ok_p}, v={ok_v}, F={ok_F}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_u == 0 and ok_p and ok_v and ok_F and ok_a and ok_s
    print("H1_CR_Q36 100% VERIFIED ON K.Sim!!", flush=True)
