# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fw_fcpol as FCP
import invsqrt_fc2_patch_norm as PN
from test_main_end_m6_q36 import st_norm_q34


def _reclaim(c, w):
    assert w in c.free, f"wire {w} not in c.free={c.free}"
    c.free.remove(w)
    c.live += 1
    c.peak = max(c.peak, c.live)
    if c.tags:
        nm = c.tags[-1][1]
        c.stage_peaks[nm] = max(c.stage_peaks.get(nm, 0), c.live)
    return w


# BitSpec helpers on K.Circ: spec is None (0) | A.ONE (1) | int (wire w) | ("inv", w)
def _xor_spec(c, sp, dst):
    if sp is None:
        return
    if sp == A.ONE:
        c.x(dst)
    elif isinstance(sp, int):
        c.cx(sp, dst)
    else:
        assert sp[0] == "inv"
        c.cx(sp[1], dst); c.x(dst)


def _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst):
    """dst ^= (d_eq if sel_eq_a == sel_eq_b else d_neq) in <= 1 CCX (sel_eq_b=None means sel_eq_a == 1!)."""
    if d_eq == d_neq:
        _xor_spec(c, d_eq, dst)
        return
    def _unp(sp):
        if sp is None: return None, 0
        if sp == A.ONE: return None, 1
        if isinstance(sp, int): return sp, 0
        return sp[1], 1
    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xc = c1 ^ c2
    if q1 == q2:
        # d_eq ^ d_neq == xc (constant!)
        _xor_spec(c, d_neq, dst)
        if xc:
            if sel_eq_b is None:
                c.cx(sel_eq_a, dst)
            else:
                c.x(dst); c.cx(sel_eq_a, dst); c.cx(sel_eq_b, dst)
        return
    # Compute eq_bit on sel_eq_a
    if sel_eq_b is not None:
        c.cx(sel_eq_b, sel_eq_a); c.x(sel_eq_a)
    if q1 is not None and q2 is not None:
        c.cx(q1, q2)
        if xc: c.x(q2)
        c.ccx(sel_eq_a, q2, dst)
        if xc: c.x(q2)
        c.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        if xc: c.x(qb)
        c.ccx(sel_eq_a, qb, dst)
        if xc: c.x(qb)
    if sel_eq_b is not None:
        c.x(sel_eq_a); c.cx(sel_eq_b, sel_eq_a)
    _xor_spec(c, d_neq, dst)


def _mux_cin_erase_hmr(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst):
    """0-Toffoli HMR + CZ erasure of dst computed by _mux_cin_compute! (Wrapped in BBEG/BEND for mirror_blocks!)"""
    if d_eq == d_neq:
        _xor_spec(c, d_eq, dst)
        c.free_([dst])
        return
    def _unp(sp):
        if sp is None: return None, 0
        if sp == A.ONE: return None, 1
        if isinstance(sp, int): return sp, 0
        return sp[1], 1
    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xc = c1 ^ c2
    if q1 == q2:
        _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst)
        c.free_([dst])
        return
    # BBEG/BEND: fwd erases dst by HMR+CZ (0 Tof!), undo recomputes dst cleanly via _mux_cin_compute (<=1 Tof)!
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    _xor_spec(c, d_neq, dst)
    m = c.hmr(dst)
    c.free_([dst])
    if sel_eq_b is not None:
        c.cx(sel_eq_b, sel_eq_a); c.x(sel_eq_a)
    if q1 is not None and q2 is not None:
        c.cx(q1, q2)
        if xc: c.x(q2)
        c.cz(sel_eq_a, q2, m)
        if xc: c.x(q2)
        c.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        if xc: c.x(qb)
        c.cz(sel_eq_a, qb, m)
        if xc: c.x(qb)
    if sel_eq_b is not None:
        c.x(sel_eq_a); c.cx(sel_eq_b, sel_eq_a)
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, dst)
    _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def _fadd_specs(c, ctl, src_specs, tgt, cin_spec=None):
    """Exact framed add `tgt += src_specs + cin_spec` under `ctl` (`U -= (1-2*ctl)*(T+cin)`),
    handling ('inv', w) specs cleanly by toggling X around A.fadd!"""
    invs = []
    seen_inv = set()
    src = []
    for sp in src_specs:
        if isinstance(sp, tuple) and sp[0] == "inv":
            w = sp[1]
            assert w not in tgt, f"inv wire {w} overlaps tgt {tgt}"
            if w not in seen_inv:
                invs.append(w); seen_inv.add(w)
            src.append(w)
        else:
            src.append(sp)
    cin = cin_spec
    if isinstance(cin_spec, tuple) and cin_spec[0] == "inv":
        w = cin_spec[1]
        assert w not in tgt
        if w not in seen_inv:
            invs.append(w); seen_inv.add(w)
        cin = w
    # Check no wire appears both inverted and non-inverted in src/cin!
    non_inv = {x for x in src_specs if isinstance(x, int)} | ({cin_spec} if isinstance(cin_spec, int) else set())
    both = seen_inv & non_inv
    assert not both, f"Wire(s) {both} appear both plain and inverted!"
    A.frame(c, ctl, tgt)
    for w in invs:
        c.x(w)
    A.add(c, src, tgt, cin=cin)
    for w in reversed(invs):
        c.x(w)
    A.frame(c, ctl, tgt)


def _add_2bit_mod4(c, a0, a1, cin_sp, b0, b1):
    """In-place 2-bit add (b0, b1) += (a0, a1) + cin_sp (mod 4) inside a frame (0 clean ancillas, <=1 CCX!)."""
    # b1 ^= a1 ^ MAJ(a0, b0, cin_sp); b0 ^= a0 ^ cin_sp!
    # Normalize any ('inv', w) by toggling X around!
    invs = []
    def _norm(sp):
        if isinstance(sp, tuple) and sp[0] == "inv":
            w = sp[1]
            if w not in invs: invs.append(w)
            return w
        return sp
    # Check no conflict between a0 and cin_sp!
    na0 = _norm(a0); ncin = _norm(cin_sp)
    assert not (isinstance(a0, int) and isinstance(cin_sp, tuple) and a0 == cin_sp[1])
    assert not (isinstance(cin_sp, int) and isinstance(a0, tuple) and cin_sp == a0[1])
    for w in invs: c.x(w)
    # Toggle MAJ(na0, b0, ncin) into b1 (0 ancillas!)
    if not isinstance(na0, int) and not isinstance(ncin, int):
        v0 = 1 if na0 == A.ONE else 0
        vc = 1 if ncin == A.ONE else 0
        if v0 == vc:
            if v0: c.x(b1)
        else:
            c.cx(b0, b1)
    elif not isinstance(na0, int):
        c.ccx(b0, ncin, b1)
        if na0 == A.ONE:
            c.cx(b0, b1); c.cx(ncin, b1)
    elif not isinstance(ncin, int):
        c.ccx(na0, b0, b1)
        if ncin == A.ONE:
            c.cx(na0, b1); c.cx(b0, b1)
    else:
        c.cx(ncin, na0); c.cx(ncin, b0)
        c.ccx(na0, b0, b1)
        c.cx(ncin, b1)
        c.cx(ncin, b0); c.cx(ncin, na0)
    # b0 ^= na0 ^ ncin
    if isinstance(na0, int): c.cx(na0, b0)
    elif na0 == A.ONE: c.x(b0)
    if isinstance(ncin, int): c.cx(ncin, b0)
    elif ncin == A.ONE: c.x(b0)
    for w in reversed(invs): c.x(w)
    _xor_spec(c, a1, b1)


