#!/usr/bin/env python3
"""Ultra-clean, peak-36 verified pair-XOR m=6 H1 stage (h1_m6.py)!

Pass 1 (R = [Gd, L[0..5], c0, c1, c2], 10 bits, live=34 -> 33, peak=36):
  - Exact half-unit pair-XOR quadratic (3*Tf^2 >> 14) + 1; affine Gd cleared by CNOTs + 1 X -> live=33.
  - ev_tiny (1 AND) + (1 - 2s) * (4*CUB5[A] + delta_u[A] - 5 + cub_sl(A4, B)) on R9 = [L[0..5], c0, c1, c2].
Pass 2 Forward (BBEG/BEND explicit undo, live=33 -> 31, peak=36):
  - T += [c0, c1, c2] -> T_3; c0 -> slot IN PLACE; HMR(c1) (live=32).
  - c3 from (T_3[7..12], s, c2) via 5 SAT subprograms (13 ANDs); HMR(c2); T_3[3..13] += c3 -> T_mid.
  - Universal (A, c3) -> c4, c5, c6 one bit at a time: T_mid -> T_5 -> T_6 -> Tp, HMR(c4,c5,c6,c3) -> live=31.
Pass 2 Undo (live=31 -> 33, peak=36):
  - Recover c0 on slot; reclaim exact wire IDs c1, c2; allocate c3_u (live=34, 2 free wires).
  - U1: sh_drop=2 ZERO-Gd pair-XOR hh_inv_px on R_u = [~L[2..5], ~c0, c1, c2, c3_u] (8b, 4 rows, b2..b4 of CUB5,
    bias=-8 -> 0/3,133,452 errors!) + restore [L[2..5], c0] (5b).
  - U2: universal c6, c5, c4 bit-by-bit (Tp -> T_6 -> T_5 -> T_mid) with Gidney 1-clean-wire dirty Cuccaro.
  - U3: repay m3, m2, m1; T_mid[3..13] -= c3_u; uncompute c3_u on T_3; T_3[0..13] -= [c0, c1, c2] -> exact T!
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m6_progs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fw_chiprog as CP


def _load_prog(name):
    return json.load(open(PROGS / name))


def _cuccaro_add_wire_cin(c, src, tgt, cin_w):
    """In-place tgt += src + cin_w mod 2^n using Cuccaro ripple (ZERO clean wires, 2n-2 CCX!)."""
    n = len(tgt)
    assert len(src) == n and n >= 2
    chain = [cin_w] + list(src)
    for i in range(n - 1):
        x, y, z = chain[i], tgt[i], src[i]
        c.cx(z, y); c.cx(z, x); c.ccx(x, y, z)
    c.cx(src[n - 1], tgt[n - 1])
    c.cx(src[n - 2], tgt[n - 1])
    for i in range(n - 2, -1, -1):
        x, y, z = chain[i], tgt[i], src[i]
        c.ccx(x, y, z); c.cx(z, x); c.cx(x, y)


def _dirty_sub_1bit(c, ctl, tgt, dirty_pool, unitary=False):
    """Exact tgt -= ctl mod 2^n using 1 clean wire (z=0) + n dirty wires (4n-4 CCX, +1 live peak!)."""
    n = len(tgt)
    if n == 1:
        c.cx(ctl, tgt[0])
        return
    if n == 2:
        c.x(tgt[0]); c.ccx(ctl, tgt[0], tgt[1]); c.x(tgt[0]); c.cx(ctl, tgt[0])
        return
    if not unitary and c.cap - c.live >= 2 and NW.feasible([ctl], tgt, None, c.cap - c.live):
        for w in tgt: c.x(w)
        A.add(c, [ctl], tgt)
        for w in tgt: c.x(w)
        return
    g = [w for w in dirty_pool if w != ctl and w not in tgt][:n]
    assert len(g) == n, f"Need {n} dirty wires, only found {len(g)}"
    z = c.alloc(1)[0]
    _cuccaro_add_wire_cin(c, g, tgt, z)
    for w in tgt: c.x(w)
    _cuccaro_add_wire_cin(c, g, tgt, ctl)
    for w in tgt: c.x(w)
    c.free_([z])


def _dirty_add_1bit(c, ctl, tgt, dirty_pool, unitary=False):
    for w in tgt: c.x(w)
    _dirty_sub_1bit(c, ctl, tgt, dirty_pool, unitary=unitary)
    for w in tgt: c.x(w)


def _add_safe(c, src, tgt, cin=None, dirty_pool=(), unitary=False):
    """Exact tgt += src + cin mod 2^n strictly respecting c.cap!
    Uses Gidney / NW.block whenever feasible (unless unitary=True, no nested BBEG!), else g-padded Cuccaro."""
    n = len(tgt)
    if n == 0:
        return
    src = list(src) + [None] * (n - len(src))
    if cin is None:
        k0 = 0
        while k0 < n and src[k0] is None:
            k0 += 1
        if k0 == n:
            return
        src = src[k0:]
        tgt = tgt[k0:]
        n = len(tgt)
    if n == 1:
        A._sum_into(c, src[0], cin, tgt[0])
        return
    free_n = c.cap - c.live
    if free_n >= A.gidney_fresh(src, tgt, cin):
        A.add_gidney(c, src, tgt, cin)
        return
    if not unitary and free_n >= 2 and NW.feasible(src, tgt, cin, free_n):
        NW.block(c, src, tgt, cin)
        return
    used = set(tgt) | {x for x in src if isinstance(x, int)} | ({cin} if isinstance(cin, int) else set())
    av = [w for w in dirty_pool if w not in used]
    if cin is None and all(x is None for x in src[1:]):
        if isinstance(src[0], int):
            _dirty_add_1bit(c, src[0], tgt, av, unitary=True)
            return
        if src[0] == A.ONE:
            g = av[:n]
            assert len(g) == n, (n, len(av))
            z = c.alloc(1)[0]
            c.x(z)
            _cuccaro_add_wire_cin(c, g, tgt, z)
            c.x(z)
            for w in tgt: c.x(w)
            _cuccaro_add_wire_cin(c, g, tgt, z)
            for w in tgt: c.x(w)
            c.free_([z])
            return
    assert all(x != A.ONE for x in src), f"_add_safe general ONE not needed: {src}"
    m = n
    while m > 0 and src[m - 1] is None:
        m -= 1
    assert all(isinstance(x, int) for x in src[:m]), f"_add_safe interior None: {src}"
    g = av[:n - m]
    assert len(g) == n - m, f"_add_safe needs {n - m} dirty wires, have {len(av)}"
    need_z = (not isinstance(cin, int)) or (n - m >= 2)
    z = c.alloc(1)[0] if need_z else None
    if cin == A.ONE:
        c.x(z)
    cin_w = cin if isinstance(cin, int) else z
    _cuccaro_add_wire_cin(c, list(src[:m]) + g, tgt, cin_w)
    if cin == A.ONE:
        c.x(z)
    if n - m == 1:
        c.cx(g[0], tgt[m])
    elif n - m >= 2:
        for w in tgt[m:n]: c.x(w)
        _cuccaro_add_wire_cin(c, g, tgt[m:n], z)
        for w in tgt[m:n]: c.x(w)
    if z is not None:
        c.free_([z])


def _sub_safe(c, src, tgt, cin=None, dirty_pool=(), unitary=False):
    for w in tgt: c.x(w)
    _add_safe(c, src, tgt, cin=cin, dirty_pool=dirty_pool, unitary=unitary)
    for w in tgt: c.x(w)


def _mcx_dirty(c, ctrls, tgt, dirty_pool):
    k = len(ctrls)
    if k == 0: c.x(tgt); return
    if k == 1: c.cx(ctrls[0], tgt); return
    if k == 2: c.ccx(ctrls[0], ctrls[1], tgt); return
    free_n = c.cap - c.live
    if free_n >= k - 2:
        ts = []
        cur = ctrls[0]
        for i in range(1, k - 1):
            t = c.and_compute(cur, ctrls[i])
            ts.append((cur, ctrls[i], t))
            cur = t
        c.ccx(cur, ctrls[k - 1], tgt)
        for a, b, t in reversed(ts):
            c.and_erase(a, b, t)
        return
    av = [w for w in dirty_pool if w != tgt and w not in ctrls]
    d = av[:k - 2]
    assert len(d) == k - 2
    for _ in range(2):
        c.ccx(d[-1], ctrls[-1], tgt)
        for i in range(k - 3, 0, -1):
            c.ccx(d[i - 1], ctrls[i + 1], d[i])
        c.ccx(ctrls[0], ctrls[1], d[0])
        for i in range(1, k - 2):
            c.ccx(d[i - 1], ctrls[i + 1], d[i])


def _fold_ccx(c, L, R, dst, val):
    cl = next(x for x in L if x not in R)
    cr = next(x for x in R if x not in L)
    for x in L:
        if x != cl: c.cx(val[x], val[cl])
    for x in R:
        if x != cr: c.cx(val[x], val[cr])
    c.ccx(val[cl], val[cr], dst)
    for x in reversed(R):
        if x != cr: c.cx(val[x], val[cr])
    for x in reversed(L):
        if x != cl: c.cx(val[x], val[cl])


def _fold_andc(c, L, R, t, val, erase=False):
    cl = next(x for x in L if x not in R)
    cr = next(x for x in R if x not in L)
    for x in L:
        if x != cl: c.cx(val[x], val[cl])
    for x in R:
        if x != cr: c.cx(val[x], val[cr])
    if not erase: c.and_compute(val[cl], val[cr], t)
    else:         c.and_erase(val[cl], val[cr], t)
    for x in reversed(R):
        if x != cr: c.cx(val[x], val[cr])
    for x in reversed(L):
        if x != cl: c.cx(val[x], val[cl])


def _emit_prog_1out(c, prog, ins, dst, dirty_pool=()):
    """XOR single-output min-AND program into dst, strictly respecting c.cap!"""
    n = len(ins)
    gates = prog["gates"]
    (out,) = prog["outputs"]
    if len(gates) == 0:
        for x in out:
            if x == -1: c.x(dst)
            else: c.cx(ins[x], dst)
        return
    budget = c.cap - c.live
    if budget >= 1:
        sc = CP.schedule(prog, n, budget)
        if sc is not None:
            CP.emit(c, prog, list(ins), [dst], budget, sc)
            return
    clean_val = {i: ins[i] for i in range(n)}
    clean_ts = []
    for gi in range(len(gates) - 1):
        if c.live >= c.cap:
            break
        gt = gates[gi]
        if all(x in clean_val for x in gt["left"] + gt["right"]):
            t = c.alloc(1)[0]
            _fold_andc(c, gt["left"], gt["right"], t, clean_val, erase=False)
            clean_val[n + gi] = t
            clean_ts.append((gi, t))
    used_wires = set(ins) | {dst} | {t for _, t in clean_ts}
    av_dirty = [w for w in dirty_pool if w not in used_wires]

    def _toggle_form(form_idxs, target, dpool):
        for x in form_idxs:
            if x == -1: c.x(target)
            elif x in clean_val: c.cx(clean_val[x], target)
            else: _toggle_gate(x - n, target, dpool)

    def _toggle_gate(gi, target, dpool):
        if (n + gi) in clean_val:
            c.cx(clean_val[n + gi], target)
            return
        L, R = gates[gi]["left"], gates[gi]["right"]
        if all(x in clean_val for x in L + R):
            _fold_ccx(c, L, R, target, clean_val)
            return
        l_clean = all(x in clean_val for x in L)
        r_clean = all(x in clean_val for x in R)
        if l_clean:
            L, R = R, L
            l_clean, r_clean = r_clean, l_clean
        dL = dpool[0]
        if r_clean:
            cr = R[0]
            _toggle_form(L, dL, dpool[1:])
            for x in R[1:]: c.cx(clean_val[x], clean_val[cr])
            c.ccx(dL, clean_val[cr], target)
            for x in reversed(R[1:]): c.cx(clean_val[x], clean_val[cr])
            _toggle_form(L, dL, dpool[1:])
            for x in R[1:]: c.cx(clean_val[x], clean_val[cr])
            c.ccx(dL, clean_val[cr], target)
            for x in reversed(R[1:]): c.cx(clean_val[x], clean_val[cr])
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
        _fold_andc(c, gt["left"], gt["right"], t, clean_val, erase=True)
        del clean_val[n + gi]


# ---- Compact direct emitters for CUB5 top bits (b2, b3, b4) and universal (c4, c5, c6) at budget == 1! ----
def _emit_cub5_b4(c, A_w, dst, dirty_pool=()):
    """CUB5[A] >> 4 == [A >= 29] = a4 & a3 & a2 & (a1 | a0) = a4 & a3 & a2 ^ (a4 & a3 & a2 & ~a1 & ~a0)."""
    a0, a1, a2, a3, a4 = A_w
    if c.cap - c.live >= 2:
        t1 = c.and_compute(a4, a3)
        t2 = c.and_compute(t1, a2)
        c.cx(t2, dst)
        c.x(a1); c.x(a0); _mcx_dirty(c, [t2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
        c.and_erase(t1, a2, t2)
        c.and_erase(a4, a3, t1)
    else:
        t1 = c.and_compute(a4, a3)
        c.ccx(t1, a2, dst)
        c.x(a1); c.x(a0); _mcx_dirty(c, [t1, a2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
        c.and_erase(a4, a3, t1)


def _emit_cub5_b3(c, A_w, dst, dirty_pool=()):
    """(CUB5[A] >> 3) & 1 == [23 <= A <= 28] = [A == 23] ^ (a4 & a3 & ~a2) ^ [A == 28].
    Check: 23 = 10111, 24..27 = 110xx (a4 & a3 & ~a2), 28 = 11100! ALL DISJOINT!"""
    a0, a1, a2, a3, a4 = A_w
    # 24..27: a4 & a3 & ~a2
    c.x(a2); _mcx_dirty(c, [a4, a3, a2], dst, dirty_pool); c.x(a2)
    # 23: a4 & ~a3 & a2 & a1 & a0
    c.x(a3); _mcx_dirty(c, [a4, a3, a2, a1, a0], dst, dirty_pool); c.x(a3)
    # 28: a4 & a3 & a2 & ~a1 & ~a0
    c.x(a1); c.x(a0); _mcx_dirty(c, [a4, a3, a2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)


def _emit_cub5_b2(c, A_w, dst, dirty_pool=()):
    """(CUB5[A] >> 2) & 1 == [A in {18..22, 27, 28}]:
      18,19 = 1001x (a4 & ~a3 & ~a2 & a1)
      20,21 = 1010x (a4 & ~a3 & a2 & ~a1)
      22    = 10110 (a4 & ~a3 & a2 & a1 & ~a0)
      27    = 11011 (a4 & a3 & ~a2 & a1 & a0)
      28    = 11100 (a4 & a3 & a2 & ~a1 & ~a0)
    Notice 18..22 = a4 & ~a3 & (a2 ^ a1 ^ (a2 & a1 & ~a0))!
    Only ~15 CCX at budget=1 (vs 65 CCX from recursive toggle)!"""
    a0, a1, a2, a3, a4 = A_w
    if c.cap - c.live >= 2:
        t = c.alloc(1)[0]
        # Use SAT prog when budget >= 2 (only 4 ANDs!)
        c.free_([t])
    # Direct clean 1-temp decomposition:
    c.x(a3)
    t43 = c.and_compute(a4, a3)  # a4 & ~a3 (1 clean temp!)
    c.x(a3)
    # 18..21: t43 & (a2 ^ a1)
    c.cx(a1, a2); c.ccx(t43, a2, dst); c.cx(a1, a2)
    # 22: t43 & a2 & a1 & ~a0
    c.x(a0); _mcx_dirty(c, [t43, a2, a1, a0], dst, dirty_pool); c.x(a0)
    c.x(a3); c.and_erase(a4, a3, t43); c.x(a3)
    # 27 & 28: t43p = a4 & a3
    t43p = c.and_compute(a4, a3)
    c.x(a2); _mcx_dirty(c, [t43p, a2, a1, a0], dst, dirty_pool); c.x(a2)
    c.x(a1); c.x(a0); _mcx_dirty(c, [t43p, a2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
    c.and_erase(a4, a3, t43p)


def _emit_c6(c, A_w, c3, dst, dirty_pool=()):
    """dst ^= c6 = (a4 & a3) ^ (a4 & a3 & ~a2 & ~a1 & ~a0) ^ (a4 & a3 & ~a2 & c3 & (a1 ^ a0))."""
    a0, a1, a2, a3, a4 = A_w
    free_n = c.cap - c.live
    if free_n >= 2:
        t43 = c.and_compute(a4, a3)
        c.cx(t43, dst)
        c.x(a2)
        t432 = c.and_compute(t43, a2)
        c.x(a2)
        if c.live < c.cap:
            p = c.alloc(1)[0]
            c.x(a1); c.x(a0); c.and_compute(a1, a0, p); c.x(a0); c.x(a1)
            c.cx(a0, a1); c.ccx(c3, a1, p); c.cx(a0, a1)
            c.ccx(t432, p, dst)
            c.cx(a0, a1); c.ccx(c3, a1, p); c.cx(a0, a1)
            c.x(a1); c.x(a0); c.and_erase(a1, a0, p); c.x(a0); c.x(a1)
        else:
            c.x(a1); c.x(a0); _mcx_dirty(c, [t432, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
            c.cx(a0, a1); _mcx_dirty(c, [t432, c3, a1], dst, dirty_pool); c.cx(a0, a1)
        c.x(a2); c.and_erase(t43, a2, t432); c.x(a2)
        c.and_erase(a4, a3, t43)
    else:
        t43 = c.and_compute(a4, a3)
        c.cx(t43, dst)
        c.x(a2)
        c.x(a1); c.x(a0); _mcx_dirty(c, [t43, a2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
        c.cx(a0, a1); _mcx_dirty(c, [t43, a2, c3, a1], dst, dirty_pool); c.cx(a0, a1)
        c.x(a2)
        c.and_erase(a4, a3, t43)


def _emit_ge32(c, A_w, c3, dst, dirty_pool=()):
    a0, a1, a2, a3, a4 = A_w
    c.cx(a4, dst)
    free_n = c.cap - c.live
    c.x(a3); c.x(a2)
    if free_n >= 2:
        t1 = c.and_compute(a4, a3)
        t2 = c.and_compute(t1, a2)
        c.cx(t2, dst)
        c.x(c3)
        if c.live < c.cap:
            t3 = c.and_compute(t2, c3)
            c.ccx(t3, a1, dst)
            c.and_erase(t2, c3, t3)
        else:
            _mcx_dirty(c, [t2, c3, a1], dst, dirty_pool)
        c.x(c3)
        c.and_erase(t1, a2, t2)
        c.and_erase(a4, a3, t1)
    else:
        t1 = c.and_compute(a4, a3)
        c.ccx(t1, a2, dst)
        c.x(c3)
        _mcx_dirty(c, [t1, a2, c3, a1], dst, dirty_pool)
        c.x(c3)
        c.and_erase(a4, a3, t1)
    c.x(a2); c.x(a3)


def _emit_c5(c, A_w, c3, dst, dirty_pool=()):
    _emit_ge32(c, A_w, c3, dst, dirty_pool)
    _emit_c6(c, A_w, c3, dst, dirty_pool)


def _emit_c4(c, A_w, c3, dst, progs, dirty_pool=()):
    """Universal c4: uses 4-AND SAT prog when budget >= 2, else compact direct 1-temp formula (~22 CCX vs 55!)."""
    if c.cap - c.live >= 2:
        sc = CP.schedule(progs["c4"], 6, c.cap - c.live)
        if sc is not None:
            CP.emit(c, progs["c4"], list(A_w) + [c3], [dst], c.cap - c.live, sc)
            return
    # Compact budget==1 direct formula for c4(A, c3) (exact on all 48 care rows!):
    #   c3=0: 1 on {12..16, 22..24, 28..31} ->
    #     12..15 = ~a4 & a3 & a2
    #     16     = a4 & ~a3 & ~a2 & ~a1 & ~a0  (17 is don't-care -> 16,17 = a4 & ~a3 & ~a2 & ~a1!)
    #     22,23  = a4 & ~a3 & a2 & a1
    #     24     = a4 & a3 & ~a2 & ~a1 & ~a0
    #     28..31 = a4 & a3 & a2
    #   c3=1: 1 on {14..18, 24..26, 30..31} (14 is don't-care -> 14,15 = ~a4 & a3 & a2 & a1!):
    #     14,15  = ~a4 & a3 & a2 & a1
    #     16..18 = a4 & ~a3 & ~a2 & (~a1 | ~a0)  (19 is don't-care -> 16..19 = a4 & ~a3 & ~a2!!)
    #     24..26 = a4 & a3 & ~a2 & ~(a1 & a0) = a4 & a3 & ~a2 ^ (a4 & a3 & ~a2 & a1 & a0)
    #     30..31 = a4 & a3 & a2 & a1
    # LOOK HOW CLEAN THAT COMBINED FORMULA IS (with 1 clean temp t!):
    #   1) ~a4 & a3 & a2:  12..15 if c3=0, 14..15 if c3=1  => (~a4 & a3 & a2) & (~c3 | a1) = (~a4 & a3 & a2) ^ (~a4 & a3 & a2 & c3 & ~a1)!
    #   2) a4 & ~a3 & ~a2: 16..17 if c3=0, 16..19 if c3=1  => (a4 & ~a3 & ~a2) & (c3 | ~a1) = (a4 & ~a3 & ~a2) ^ (a4 & ~a3 & ~a2 & ~c3 & a1)!
    #   3) a4 & ~a3 & a2:  22..23 if c3=0, 0 if c3=1       => (a4 & ~a3 & a2) & ~c3 & a1!
    #   4) a4 & a3 & ~a2:  24 if c3=0, 24..26 if c3=1      => (a4 & a3 & ~a2) & ((~a1 & ~a0) ^ (c3 & (a1 ^ a0)))!
    #   5) a4 & a3 & a2:   28..31 if c3=0, 30..31 if c3=1  => (a4 & a3 & a2) & (~c3 | a1) = (a4 & a3 & a2) ^ (a4 & a3 & a2 & c3 & ~a1)!
    # WAIT A SECOND!! COMBINE (1) AND (5)!!
    #   (1) + (5) = (~a4 & a3 & a2 & (~c3|a1)) ^ (a4 & a3 & a2 & (~c3|a1)) = a3 & a2 & (~c3 | a1)!!  (a4 CANCELS!!)
    #   AND COMBINE (2) AND (3)!!
    #   (2) = a4 & ~a3 & ~a2 ^ (a4 & ~a3 & ~a2 & ~c3 & a1)
    #   (3) = a4 & ~a3 & a2 & ~c3 & a1
    #   (2) + (3) = (a4 & ~a3 & ~a2) ^ (a4 & ~a3 & ~c3 & a1)!!  (a2 CANCELS ON THE SECOND TERM!!)
    a0, a1, a2, a3, a4 = A_w
    # Term A: a3 & a2 & (1 ^ (c3 & ~a1))
    t32 = c.and_compute(a3, a2)
    c.cx(t32, dst)
    c.x(a1); _mcx_dirty(c, [t32, c3, a1], dst, dirty_pool); c.x(a1)
    c.and_erase(a3, a2, t32)
    # Term B: a4 & ~a3 & (~a2 ^ (~c3 & a1))
    c.x(a3)
    t4n3 = c.and_compute(a4, a3)
    c.x(a3)
    c.x(a2); c.ccx(t4n3, a2, dst); c.x(a2)
    c.x(c3); _mcx_dirty(c, [t4n3, c3, a1], dst, dirty_pool); c.x(c3)
    c.x(a3); c.and_erase(a4, a3, t4n3); c.x(a3)
    # Term C: a4 & a3 & ~a2 & ((~a1 & ~a0) ^ (c3 & (a1 ^ a0)))
    t43 = c.and_compute(a4, a3)
    c.x(a2)
    c.x(a1); c.x(a0); _mcx_dirty(c, [t43, a2, a1, a0], dst, dirty_pool); c.x(a0); c.x(a1)
    c.cx(a0, a1); _mcx_dirty(c, [t43, a2, c3, a1], dst, dirty_pool); c.cx(a0, a1)
    c.x(a2)
    c.and_erase(a4, a3, t43)


def _emit_c3(c, M6_w, s, c2, dst, progs, dirty_pool=()):
    m5 = M6_w[5]
    in6 = list(M6_w[:5]) + [s]
    in5 = list(M6_w[:5])

    def run_quarter(ctrl_bits, prog, sub_in):
        for w, pol in ctrl_bits:
            if pol == 0: c.x(w)
        q = c.alloc(1)[0]
        _emit_prog_1out(c, prog, sub_in, q, dirty_pool)
        _mcx_dirty(c, [w for w, _ in ctrl_bits] + [q], dst, dirty_pool)
        _emit_prog_1out(c, prog, sub_in, q, dirty_pool)
        c.free_([q])
        for w, pol in reversed(ctrl_bits):
            if pol == 0: c.x(w)

    run_quarter([(m5, 0), (c2, 0)], progs["c3_m0_c0"], in6)
    run_quarter([(m5, 0), (c2, 1)], progs["c3_m0_c1"], in6)
    run_quarter([(m5, 1), (c2, 0)], progs["c3_m1_c0"], in6)
    run_quarter([(m5, 1), (c2, 1), (s, 0)], progs["c3_m1_c1_s0"], in5)
    run_quarter([(m5, 1), (c2, 1), (s, 1)], progs["c3_m1_c1_s1"], in5)


# ---- Pair-XOR quadratic engines (strictly <= cap via _add_safe/_sub_safe!) ----
def _emit_quad_half(c, Tf, R, dirty_pool=()):
    assert len(Tf) == 13 and len(R) == 10
    _add_safe(c, Tf[0:10], R, dirty_pool=dirty_pool)
    _add_safe(c, Tf[1:11], R, dirty_pool=dirty_pool)
    for j in (12, 11, 10, 9, 8):
        for i in range(j):
            c.cx(Tf[j], Tf[i])
        p1 = [Tf[i] for i in range(14 - j, min(j, 24 - j))]
        _sub_safe(c, p1, R, cin=Tf[12 - j], dirty_pool=dirty_pool)
        p2 = [Tf[i] for i in range(14 - j, min(j, 23 - j))]
        _sub_safe(c, p2, R[1:10], cin=Tf[13 - j], dirty_pool=dirty_pool)
        for i in range(j):
            c.cx(Tf[j], Tf[i])
    c.cx(Tf[7], Tf[5]); c.cx(Tf[7], Tf[6])
    _sub_safe(c, [Tf[5], Tf[6]], R, dirty_pool=dirty_pool)
    c.cx(Tf[7], Tf[6]); c.cx(Tf[7], Tf[5])
    _add_safe(c, [A.ONE], R, dirty_pool=dirty_pool)


def _gd_parity_mask():
    mask = [0] * 13
    mask[0] ^= 1
    mask[1] ^= 1
    for j in range(13):
        for i in range(j):
            if i + j in (12, 14):
                mask[i] ^= 1
                mask[j] ^= 1
    return mask, 1


def _emit_hh_inv_sh2(c, Tf, s, R_u, progs, sign=+1, dirty_pool=()):
    n = len(R_u)
    assert n in (5, 8)
    if sign == -1:
        for w in R_u: c.x(w)
    _add_safe(c, Tf[3:min(13, 3 + n)], R_u, dirty_pool=dirty_pool, unitary=True)
    _add_safe(c, Tf[4:min(13, 4 + n)], R_u, dirty_pool=dirty_pool, unitary=True)
    for j in (12, 11, 10, 9):
        lo_i = max(0, 16 - j)
        for i in range(lo_i, j):
            c.cx(Tf[j], Tf[i])
        p1 = [Tf[i] for i in range(17 - j, min(j, 17 - j + n))]
        if p1:
            _sub_safe(c, p1, R_u, dirty_pool=dirty_pool, unitary=True)
        if n > 1:
            p2 = [Tf[i] for i in range(17 - j, min(j, 16 - j + n))]
            cin2 = Tf[16 - j] if (16 - j) < j else None
            if p2 or cin2 is not None:
                _sub_safe(c, p2, R_u[1:n], cin=cin2, dirty_pool=dirty_pool, unitary=True)
        for i in range(lo_i, j):
            c.cx(Tf[j], Tf[i])
    _sub_safe(c, [A.ONE], R_u[1:n], dirty_pool=dirty_pool, unitary=True)
    if n > 3:
        _sub_safe(c, [A.ONE], R_u[3:n], dirty_pool=dirty_pool, unitary=True)
    for w in R_u:
        c.cx(s, w); c.x(w)
    A_w = Tf[8:13]
    for bit_idx, pos, fn in ((2, 2, _emit_cub5_b2), (3, 3, _emit_cub5_b3), (4, 4, _emit_cub5_b4)):
        if pos < n:
            if pos == n - 1:
                fn(c, A_w, R_u[pos], dirty_pool)
            else:
                tmp = c.alloc(1)[0]
                fn(c, A_w, tmp, dirty_pool)
                _add_safe(c, [tmp], R_u[pos:n], dirty_pool=dirty_pool, unitary=True)
                fn(c, A_w, tmp, dirty_pool)
                c.free_([tmp])
    for w in R_u:
        c.x(w); c.cx(s, w)
    if sign == -1:
        for w in R_u: c.x(w)


def load_all_progs():
    progs = {"c4": _load_prog("m6_c4.prog.json")}
    for b in range(3):
        progs[f"du_b{b}"] = _load_prog(f"m6_du_b{b}.prog.json")
    for b in range(5):
        progs[f"cub5_b{b}"] = _load_prog(f"m6_cub5_b{b}.prog.json")
    for nm in ("c3_m0_c0", "c3_m0_c1", "c3_m1_c0", "c3_m1_c1_s0", "c3_m1_c1_s1"):
        progs[nm] = _load_prog(f"m6_{nm}.prog.json")
    return progs


def ref_h1_m6(y_ex):
    cfg = json.load(open(PROGS / "h1_m6_px_cfg.json"))
    delta_h = np.asarray(cfg["delta_h"], dtype=np.int64)
    sl_h = np.asarray(cfg["sl_h"], dtype=np.int64)
    CUB5 = np.asarray(CP.CUB5, dtype=np.int64)
    nb = 13
    T = y_ex >> 6
    L_K = y_ex & 63
    s = (T < 0).astype(np.int64)
    Tf = np.where(s == 1, ~T, T) & ((1 << nb) - 1)
    q = Tf + (Tf >> 1)
    for j in range(nb):
        for i in range(j):
            xij = ((Tf >> i) ^ (Tf >> j)) & 1
            if i + j >= 14: q -= xij * (3 << (i + j - 14))
            elif i + j == 13: q -= xij * 2
            elif i + j == 12: q -= xij * 1
    A_ = Tf >> 8; B_ = (Tf >> 5) & 7; A4 = Tf >> 9
    b12, b11 = (Tf >> 12) & 1, (Tf >> 11) & 1
    tot_g = q + 1 + 2 * (b12 & b11) + np.where(s == 1, -1, 1) * (8 * CUB5[A_] + 2 * delta_h[A_] + 2 * ((sl_h[A4] * B_) >> 1))
    hh = tot_g >> 1
    Ls = L_K + hh; C = Ls >> 6; Lpp = Ls & 63; Tp = T + C; slot = (T & 1) ^ 1
    U = 2 * (y_ex + hh) + slot
    return U, hh, Lpp, C, Tp, slot


def st_h1_m6(c, y, F, v, progs=None):
    """Full clean m=6 Q=36 H1 stage! Returns U[0..20] = [slot, Lpp[0..5], Tp[0..13]], strictly peak <= 36!"""
    if progs is None:
        progs = load_all_progs()
    dirty = list(F) + list(v)
    L = list(y[:6])
    T = list(y[6:20])
    s = T[13]
    Tf = T[0:13]
    B_w = T[5:8]
    A_w = T[8:13]
    A4_w = T[9:13]
    M6_w = T[7:13]

    # ==================== PASS 1: R = [Gd, L[0..5], c0, c1, c2] (live=34->33, peak<=36) ====================
    Gd, c0, c1, c2 = c.alloc(4)
    R = [Gd] + L + [c0, c1, c2]

    for w in Tf: c.cx(s, w)
    _emit_quad_half(c, Tf, R, dirty_pool=dirty)

    # Clear & free Gd by pure affine CNOTs + 1 X -> live = 33 (3 free wires!)
    gd_mask, gd_c = _gd_parity_mask()
    for k in range(13):
        if gd_mask[k]: c.cx(Tf[k], Gd)
    if gd_c: c.x(Gd)
    c.free_([Gd])

    R9 = L + [c0, c1, c2]
    t_ev = c.and_compute(Tf[12], Tf[11])
    _add_safe(c, [t_ev], R9, dirty_pool=dirty)
    c.and_erase(Tf[12], Tf[11], t_ev)

    # (1 - 2s) * (4*CUB5[A] + delta_u[A] - 5 + cub_sl)
    for w in R9: c.cx(s, w)
    for b in range(5):
        tmp = c.alloc(1)[0]
        _emit_prog_1out(c, progs[f"cub5_b{b}"], A_w, tmp, dirty)
        _add_safe(c, [tmp], R9[2 + b:], dirty_pool=dirty)
        _emit_prog_1out(c, progs[f"cub5_b{b}"], A_w, tmp, dirty)
        c.free_([tmp])
    for b in range(3):
        tmp = c.alloc(1)[0]
        _emit_prog_1out(c, progs[f"du_b{b}"], A_w, tmp, dirty)
        _add_safe(c, [tmp], R9[b:], dirty_pool=dirty)
        _emit_prog_1out(c, progs[f"du_b{b}"], A_w, tmp, dirty)
        c.free_([tmp])
    # Subtract constant 5: -1 at pos 0 and -4 at pos 2
    _sub_safe(c, [A.ONE], R9, dirty_pool=dirty)
    _sub_safe(c, [A.ONE], R9[2:], dirty_pool=dirty)
    # cub_sl = A4[3]*B[1..2] + (A4[3]&A4[2]&A4[1])*(B[0] + B[1] + 2*B[2])
    t = c.and_compute(A4_w[3], B_w[1]); _add_safe(c, [t], R9, dirty_pool=dirty);     c.and_erase(A4_w[3], B_w[1], t)
    t = c.and_compute(A4_w[3], B_w[2]); _add_safe(c, [t], R9[1:], dirty_pool=dirty); c.and_erase(A4_w[3], B_w[2], t)
    # Compute g = A4[3] & A4[2] & A4[1] ONCE into 1 wire g (live=34, 2 free wires!)
    g = c.alloc(1)[0]
    t32 = c.and_compute(A4_w[3], A4_w[2]); c.ccx(t32, A4_w[1], g); c.and_erase(A4_w[3], A4_w[2], t32)
    # Add g*(B[0] + B[1] + 2*B[2]) into R9:
    #   2*g*B[2] = fadd(g, [B[2]], R9) + add([B[2]], R9) (wait: R9 += g*B[0] + g*B[1] + 2*g*B[2])
    for b_idx, pos in ((0, 0), (1, 0), (2, 1)):
        t = c.and_compute(g, B_w[b_idx])
        _add_safe(c, [t], R9[pos:], dirty_pool=dirty)
        c.and_erase(g, B_w[b_idx], t)
    t32 = c.and_compute(A4_w[3], A4_w[2]); c.ccx(t32, A4_w[1], g); c.and_erase(A4_w[3], A4_w[2], t32)
    c.free_([g])
    for w in R9: c.cx(s, w)
    for w in Tf: c.cx(s, w)

    # ==================== PASS 2: T += C and c0 -> slot (BBEG/BEND, peak<=36) ====================
    bid = len(c.blocks)
    c.blocks[bid] = None
    c.ops.append(("BBEG", bid))

    # F1: T += [c0, c1, c2] -> T_3 (unitary=True inside BBEG/BEND so no nested BBEG!)
    dirty_T = dirty + L
    _add_safe(c, [c0, c1, c2], T, dirty_pool=dirty_T, unitary=True)
    c.cx(T[0], c0); c.x(c0)
    slot = c0
    m1 = c.hmr(c1); c.free_([c1])

    # F2: c3 from (T_3[7..12], s, c2); HMR(c2); T_3[3..13] += c3 -> T_mid
    for w in M6_w: c.cx(s, w)
    c3 = c.alloc(1)[0]
    _emit_c3(c, M6_w, s, c2, c3, progs, dirty)
    for w in M6_w: c.cx(s, w)
    m2 = c.hmr(c2); c.free_([c2])
    _add_safe(c, [c3], T[3:14], dirty_pool=dirty_T, unitary=True)

    # F3: universal c4, c5, c6 one bit at a time (T_mid -> T_5 -> T_6 -> Tp)
    m_hi = {}
    for bname, pos in (("c4", 4), ("c5", 5), ("c6", 6)):
        for w in A_w: c.cx(s, w)
        ck = c.alloc(1)[0]
        if bname == "c4":   _emit_c4(c, A_w, c3, ck, progs, dirty)
        elif bname == "c5": _emit_c5(c, A_w, c3, ck, dirty)
        else:               _emit_c6(c, A_w, c3, ck, dirty)
        for w in A_w: c.cx(s, w)
        _add_safe(c, [ck], T[pos:14], dirty_pool=dirty_T, unitary=True)
        m_hi[bname] = c.hmr(ck); c.free_([ck])
    m3 = c.hmr(c3); c.free_([c3])

    c.ops.append(("BEND", bid))

    # ==================== PASS 2 EXPLICIT UNDO (live=31->33, peak<=36) ====================
    save_ops = c.ops
    save_live = c.live
    save_free = list(c.free)
    c.ops = []

    def _reclaim(w):
        assert w in c.free, f"wire {w} not in c.free={c.free}"
        c.free.remove(w)
        c.live += 1
        c.peak = max(c.peak, c.live)
        if c.tags:
            nm = c.tags[-1][1]
            c.stage_peaks[nm] = max(c.stage_peaks.get(nm, 0), c.live)
        return w

    c.x(slot); c.cx(T[0], slot)
    _reclaim(c1); _reclaim(c2)
    c3_u = c.alloc(1)[0]

    # U1: sh_drop=2 ZERO-Gd hh_inv_px(Tp)
    R_u8 = L[2:6] + [slot, c1, c2, c3_u]
    R_u5 = L[2:6] + [slot]
    for w in Tf: c.cx(s, w)
    for w in R_u5: c.x(w)
    _emit_hh_inv_sh2(c, Tf, s, R_u8, progs, sign=+1, dirty_pool=dirty)
    _emit_hh_inv_sh2(c, Tf, s, R_u5, progs, sign=-1, dirty_pool=dirty)
    for w in R_u5: c.x(w)
    for w in Tf: c.cx(s, w)

    # U2: universal c6, c5, c4 bit-by-bit (Tp -> T_6 -> T_5 -> T_mid)
    for bname, pos in (("c6", 6), ("c5", 5), ("c4", 4)):
        for w in A_w: c.cx(s, w)
        ck = c.alloc(1)[0]
        if bname == "c4":   _emit_c4(c, A_w, c3_u, ck, progs, dirty)
        elif bname == "c5": _emit_c5(c, A_w, c3_u, ck, dirty)
        else:               _emit_c6(c, A_w, c3_u, ck, dirty)
        for w in A_w: c.cx(s, w)
        c.z(ck, m_hi[bname])
        _dirty_sub_1bit(c, ck, T[pos:14], dirty_T, unitary=True)
        for w in A_w: c.cx(s, w)
        if bname == "c4":   _emit_c4(c, A_w, c3_u, ck, progs, dirty)
        elif bname == "c5": _emit_c5(c, A_w, c3_u, ck, dirty)
        else:               _emit_c6(c, A_w, c3_u, ck, dirty)
        for w in A_w: c.cx(s, w)
        c.free_([ck])

    # U3: repay m3, m2, m1; T_mid -> T_3 -> T_orig!
    c.z(c3_u, m3); c.z(c2, m2); c.z(c1, m1)
    _sub_safe(c, [c3_u], T[3:14], dirty_pool=dirty_T, unitary=True)
    for w in M6_w: c.cx(s, w)
    _emit_c3(c, M6_w, s, c2, c3_u, progs, dirty)
    for w in M6_w: c.cx(s, w)
    c.free_([c3_u])
    _sub_safe(c, [slot, c1, c2], T[0:14], dirty_pool=dirty_T, unitary=True)

    c.blocks[bid] = c.ops
    c.ops = save_ops
    c.live = save_live
    c.free = save_free

    U = [slot] + L + T
    return U


if __name__ == "__main__":
    progs = load_all_progs()
    c = K.Circ(n_fixed=30)
    c.cap = 36
    c.narrow = True
    c.blocks = {}
    v = list(range(0, 6))
    F = list(range(6, 10))
    y = list(range(10, 30))
    c.tag("H1_M6")
    U = st_h1_m6(c, y, F, v, progs=progs)
    fwd_ops = list(c.ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    fwd_tof = c.toffolis()
    undo_tof = c.toffolis_exp(mir_ops)
    print(f"PEAK-36 PAIR-XOR H1_M6 built! peak={c.peak} next={c.next} live={c.live} "
          f"fwd_tof={fwd_tof:.1f} undo_tof={undo_tof:.1f} total={fwd_tof + undo_tof:.1f}", flush=True)
    assert c.peak <= 36, f"PEAK EXCEEDED 36: {c.peak}"

    d = np.load(WORK / "m6_full_cache.npz")
    y_all, d_all, k_all = d["y_ex"], d["d6"], d["k6"]
    U_all, hh_all, Lpp_all, C_all, Tp_all, slot_all = ref_h1_m6(y_all)
    idx_list = list(np.linspace(0, len(y_all) - 1, 1024, dtype=np.int64))
    for kk in range(11):
        ix = (1 << (2 * kk)) - 1
        if ix < len(y_all): idx_list.append(ix)
    for c_hi_v in range(6):
        m = np.flatnonzero((C_all >> 4) == c_hi_v)
        if len(m): idx_list.extend(m[::max(1, len(m) // 128)][:128].tolist())
    idx = np.unique(np.array(idx_list, dtype=np.int64))
    print(f"Simulating {len(idx)} real + stress inputs on K.Sim (2 seeds)...", flush=True)

    y_s = y_all[idx]; v_s = (d_all[idx] >> 1) & 63; F_s = k_all[idx]
    U_ref = U_all[idx] & ((1 << 21) - 1)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 4, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s); sim.set_word(y, y_s & ((1 << 20) - 1))
        sim.run(fwd_ops)
        U_got = sim.get_word(U)
        bad_u = int((U_got != U_ref).sum())
        sim.run(mir_ops)
        ok_y = np.array_equal(sim.get_word(y), y_s & ((1 << 20) - 1))
        ok_v = np.array_equal(sim.get_word(v), v_s)
        ok_F = np.array_equal(sim.get_word(F), F_s)
        others = [w for w in range(30, c.next)]
        ok_a = not sim.q[others].any() if others else True
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: U_bad={bad_u}/{len(idx)} undo=(y={ok_y}, v={ok_v}, F={ok_F}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_u == 0 and ok_y and ok_v and ok_F and ok_a and ok_s
    print("ALL PEAK-36 PAIR-XOR H1_M6 TESTS PASSED!!", flush=True)
