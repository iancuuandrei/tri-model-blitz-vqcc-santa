# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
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


