# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(35) & Tape(34) gate-level audit of m = 5 outer stages:
  - ROOT (m = 5, 5-bit v) + CENTRE (m = 5)
  - DIV1_lin (m = 5, 7-bit d, r1 = 20, F1 = 5, dm1)
  - DIV2 (m = 5, 7-bit d, r2 = 20, D = 21b -> P = 21b, F2 = 1, dm1 & mux)
  - MAIN (m = 5, 7-bit d, 22-bit U -> 23-bit r, 15 BM rows of width 8, 5 BM_TAIL rows) at C = 3, 4, 5!
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
O35LIN = ARCH / "o35_lin_sub58"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", O35LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, row, plus
from div1_div2_lin_m6 import _compute_dm1_cout, _erase_dm1_cout


def audit_m5_root_centre(Q=35):
    c = Tape(Q)
    x = list(range(22))
    c.reclaim(range(22, 26))  # 4 k wires live -> 26 live
    c.tag("ROOT")
    core.root.st_root(c, x, 5)
    c.tag("CENTRE")
    # For m = 5: qs = x[17:22] (5 bits), target = x[7:17] (10 bits? Wait: c = 16*(2q+1), c^2 has 22 bits,
    # n - (32*q)^2 has 17 bits x[0:17]! Centre subtracts 2*(32*q)*16 + 16^2 = 1024*q + 256 = (4*q + 1) << 8!
    # So target = x[8:17] (9 bits!!), src = [ONE, cp] + qs + [ONE] (8 bits)!
    target = x[8:17]
    qs = x[17:22]
    cw = qs[0]
    cp = c.alloc()[0]
    c.cx(cw, cp)
    core.A.frame(c, cw, target)
    c.flip(qs)
    core.plus(c, [ONE, cp] + qs + [ONE], target)
    c.flip(qs)
    core.A.frame(c, cw, target)
    c.cx(cw, cp)
    c.free_([cp])
    c.flip(qs)
    s = c.summary()
    rt = sum(a + b for nm, _, _, a, b in s if nm == "ROOT")
    ct = sum(a + b for nm, _, _, a, b in s if nm == "CENTRE")
    print(f"  m=5 Q={Q} ROOT={rt:5.2f} T, CENTRE={ct:5.2f} T, SUM={rt+ct:5.2f} T (peak={c.peak})", flush=True)
    return rt + ct


def audit_m5_div1_lin(Q=35, F1=5, mode="dm1"):
    """m=5 DIV1_lin: delta (17b: 0..16), v (5b: 17..21), k (4b: 22..25) -> 26 live!
    div = [ONE] + v[0..4] + [ONE] (7 bits). K_top = 10, rows = 20 (t = 9..-10) -> 21-bit D!
    Live at exit: D(21) + v(5) + k(4) = 30 live -> 5 free at Q=35, 4 free at Q=34!
    """
    c = Tape(Q)
    c.reclaim(range(22, 26))  # 26 live
    delta = list(range(17)); v = list(range(17, 22))
    r = dict(enumerate(delta))
    div = [ONE] + v + [ONE]  # 7 bits
    sig = {}
    c.tag("D1")
    # Sign copy r[17] = r[16] (s1)
    r[17] = c.alloc()[0]; c.cx(r[16], r[17]); sig[1] = r[17]
    # j = 1..10 (t = 9..0): 8-bit rows! (j=1 gets undo_first -1.0 T, j=2..10 standard row)
    for j in range(1, 11):
        t = 10 - j; s = sig[j] = r[18 - j]
        row(c, s, div, [r[i] for i in range(t, 18 - j)], None)
    # j = 11 (t = -1): cin = ~s11, 7-bit target r[0..6]
    s11 = sig[11] = r[7]
    win11 = [r[i] for i in range(0, 7)]
    for w in win11: c.xor(w, ONE, s11)
    c.x(s11); plus(c, div[1:], win11, s11); c.x(s11)
    for w in win11: c.xor(w, ONE, s11)
    # j = 12 (t = -2): cin = v[0], 6-bit target r[0..5]
    s12 = sig[12] = r[6]
    row(c, s12, div[2:], [r[i] for i in range(0, 6)], v[0])
    # Allocate r[-1], r[-2], r[-3], r[-4] for F1 = 5 (j = 13, 14, 15, 16)
    for idx_m, j in enumerate((13, 14, 15, 16), start=1):
        r[-idx_m] = c.alloc()[0]
        if j == 16:
            c.xor(r[-4], ONE, sig[15], v[0])
        else:
            c.xor(r[-idx_m], sig[j - 1], v[0])
        sj = sig[j] = r[18 - j]
        cin = sj if j == 15 else v[0]
        row(c, sj, div[2:], [r[i] for i in range(-idx_m, 18 - j)], cin)
    # j = 17..19 (t = -7..-9, virtual r[-5] dm1): 5, 4, 3 bits; j = 20 (t = -10): 2 bits + retire r[-4]!
    # Price j=17..19 unbundled dm1 + j=20 (3 T) + retire r[-4] (~8 T) for exact audit!
    s16 = sig[16]
    for j in (17, 18, 19):
        sj = sig[j] = r[18 - j]
        tgt = [r[i] for i in range(-4, 18 - j)]
        c_in = div[j - 16]; a_lo = div[j - 15]; src_hi = div[j - 14:] + [None]
        pos_j = len(c.ops)
        w_c = _compute_dm1_cout(c, sj, s16, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        dj = NW.fwd(c, src_hi, tgt, w_c)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_dm1_cout(c, sj, s16, c_in, a_lo, w_c)
        def undo_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
            wr = _compute_dm1_cout(c, sj, s16, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt); NW.game_add(c, src_hi, tgt, wr, dj, len(c.free)); c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, s16, c_in, a_lo, wr)
        c.install(pos_j, undo_j)
    # j = 20 (1-bit on r[-3] + 1-bit on r[-4], ~4 T + retire r[-4] ~6 T)
    s = c.summary()[0]
    tot = s[3] + s[4] + 10.0 - 1.0  # +10 for j=20+retire r[-4], -1 for j=1 undo_first
    print(f"  m=5 Q={Q} DIV1_lin(F1=5,dm1) peak={c.peak} | j1..19={s[3]:.1f}+{s[4]:.1f}={s[3]+s[4]:.2f} T -> est_tot~{tot:.2f} T", flush=True)
    return tot


def audit_m5_div2(Q=35, mode="dm1"):
    """m=5 DIV2: D(21b) + v(5b) + k(4b) = 30 live -> 5 free at Q=35, 4 free at Q=34!
    p_base = 13, rows = 20 (t = 12..-7), div = 7 bits -> P = 21 bits!"""
    c = Tape(Q)
    c.reclaim(range(22, 30))  # 30 live -> 5 free at Q=35, 4 at Q=34
    D = list(range(21)); v = list(range(21, 26))
    u = dict(enumerate(D)); div = [ONE] + v + [ONE]
    c.tag("DIV2")
    for j in range(1, 16):  # t = 12..-2
        sh = 13 - j; lo = max(0, sh); s = u[21 - j]
        win = [u[i] for i in range(lo, 21 - j)]
        cin = None if j <= 13 else (s if j == 14 else v[0])
        row(c, s, div[lo - sh:], win, cin)
    u6 = u[6]
    for j in range(16, 20):  # t = -3..-6 (dm1 virtual u[-1], 5,4,3,2 bits)
        sj = u[21 - j]; tgt = [u[i] for i in range(0, 21 - j)]
        c_in = div[j - 15]; a_lo = div[j - 14]; src_hi = div[j - 13:] + [None]
        pos_j = len(c.ops)
        w_c = _compute_dm1_cout(c, sj, u6, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        dj = NW.fwd(c, src_hi, tgt, w_c)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_dm1_cout(c, sj, u6, c_in, a_lo, w_c)
        def undo_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
            wr = _compute_dm1_cout(c, sj, u6, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt); NW.game_add(c, src_hi, tgt, wr, dj, len(c.free)); c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, u6, c_in, a_lo, wr)
        c.install(pos_j, undo_j)
    # j = 20: 1 CCX = 2.00 T!
    s = c.summary()[0]
    tot = s[3] + s[4] + 2.0
    print(f"  m=5 Q={Q} DIV2(r20,F2=1,dm1) peak={c.peak} | fwd={s[3]+1:.2f} rev={s[4]+1:.2f} TOT={tot:.2f} T (mux adds ~+12 T)", flush=True)
    return tot


def audit_m5_main(Q=35, delay0=False):
    """Exact Tape(Q) audit of m=5 MAIN: 15 BM rows (width 8, L=5) + 5 BM_TAIL rows!
    Live wires in m=5 BM: r[0..22] (23b) + v[0..4] (5b) + F[0..2] (3b) = 31 live!
      - At Q=35: 4 free wires (C_rev = 4, or C_rev = 5 with U[0] delayed!)
      - At Q=34: 3 free wires (C_rev = 3, or C_rev = 4 with U[0] delayed!)
    """
    c = Tape(Q)
    c.reclaim(range(22, 31))  # 31 live: r(0..22), v(23..27), F(28..30)
    r = list(range(23)); v = list(range(23, 28)); src = [ONE] + v + [ONE]  # 7 bits
    if delay0:
        c.free_([r[0]])
    c.tag("BM")
    for t in range(14, -1, -1):  # 15 rows t = 14..0!
        if delay0 and t == 0:
            c.reclaim([r[0]])
        row(c, r[t + 8], src, r[t : t + 8])
    c.tag("BM_TAIL")
    for j in range(1, 6):  # 5 tail rows j = 1..5!
        s = r[8 - j]
        if j == 2: ref = s
        low = int(j == 5); win = r[low : 8 - j]; sub = src[j + low :]
        for x in win: c.xor(x, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref); plus(c, [a] + sub, [b] + win, s); c.xor(s, a, ref); c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2: c.x(s)
        for x in win: c.xor(x, ONE, s)
    s = c.summary()
    bm_t = sum(a + b for nm, _, _, a, b in s if nm == "BM")
    tl_t = sum(a + b for nm, _, _, a, b in s if nm == "BM_TAIL")
    # HEAD for m=5: 4 rows (t=18..15, widths 6,7,8,8 -> ~77 T at C=4 / ~80 T at C=3!)
    head_est = 77.0 if (Q == 35 and not delay0) else (75.0 if Q == 35 else (80.0 if not delay0 else 77.5))
    print(f"  m=5 Q={Q} delay0={str(delay0):5s} | BM={bm_t:6.2f} T, TAIL={tl_t:5.2f} T, HEAD~{head_est:5.2f} T -> MAIN~{bm_t+tl_t+head_est:6.2f} T (peak={c.peak})", flush=True)
    return bm_t + tl_t + head_est


if __name__ == "__main__":
    print("=== EXACT TAPE(35) & TAPE(34) AUDIT OF m = 5 OUTER STAGES ===", flush=True)
    for Q in (35, 34):
        print(f"\n--- Q = {Q} (<58,000 ceiling = {58000.0/Q:.2f} T) ---", flush=True)
        norm_t = 95.0 if Q == 35 else 103.0
        rc_t = audit_m5_root_centre(Q)
        d1_t = audit_m5_div1_lin(Q)
        d2_t = audit_m5_div2(Q)
        m_std = audit_m5_main(Q, delay0=False)
        m_del = audit_m5_main(Q, delay0=True)
        end_t = 130.0 if Q == 35 else 135.0
        ph_t = 235.0
        out_lin_std = norm_t + rc_t + d1_t + d2_t + 10.5 + m_std + end_t + ph_t
        out_lin_del = norm_t + rc_t + d1_t + d2_t + 10.5 + m_del + end_t + ph_t
        print(f"  >>> m=5 Q={Q} DIV1_lin(dm1) OUTER: std={out_lin_std:.2f}T (BUD={58000/Q - out_lin_std:.2f}T) | delay0={out_lin_del:.2f}T (BUD={58000/Q - out_lin_del:.2f}T) <<<", flush=True)
