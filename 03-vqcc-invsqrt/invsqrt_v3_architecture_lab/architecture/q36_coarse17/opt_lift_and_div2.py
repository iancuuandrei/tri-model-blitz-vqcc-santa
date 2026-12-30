# SPDX-License-Identifier: Apache-2.0
"""Benchmark two exact cost reductions:
  1. Optimize div2_coarse.py at C = 6 (test j=12 linear free + keep_js tuning for D2_m17 & D2_m18!).
  2. Exact minimal-AND synthesis check for L = 6 LIFT C[2..4](A5, c1, c0) AND C[1](A7, l5, l4, c0)
     AND L = 7 LIFT C[1..3](A6, l6, c0) (checking piecewise-linear & factored AND counts!).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from front import _compute_s_carry, _erase_s_carry
from div1_coarse import _row_1ms


def bench_div2_c6_opt():
    """Test div2_coarse at C = 6 with:
      - j=12 mid-adder linear free of u[-1] (-0.50 T!)
      - j=13..17 bundled (holding w13, w14, w15, w16 on 4 of 5 free wires, recomputing w17 at 1 AND!)
      - j=1..11 check if any ghost savings exist!
    """
    print("=== 1. DIV2_COARSE AT C = 6 OPTIMIZATION BENCHMARK ===", flush=True)
    for mode in ("m17", "m18"):
        mu = int(mode[1:])
        for strat in ("base_k4_14..17", "j12lin_k4_14..17", "j12lin_k4_13..16_re17"):
            c = Tape(36); c.tag(f"D2_{mode}_{strat}")
            c.reclaim(range(22, 30))  # 6 free!
            D = list(range(19)); v = list(range(19, 26))
            u = dict(enumerate(D))
            div = [ONE] + list(v) + [ONE]
            for j in range(1, 12):
                t = 9 - j; lo = t if j <= 9 else 0; s = u[19 - j]
                win = [u[i] for i in range(lo, 19 - j)]
                if j <= 9: row(c, s, div[lo - t:], win, None)
                elif j == 10: _row_1ms(c, s, div[1:], win)
                else: row(c, s, div[2:], win, v[0])
            u8 = u[8]
            u[-1] = c.alloc()[0]  # 5 free!
            c.xor(u[-1], u8, v[0])

            if strat == "j12lin_k4_13..16_re17":
                keep_js = [16, 15, 14, 13]
                j_bun_start = 13
            else:
                keep_js = [17, 16, 15, 14]
                j_bun_start = 14

            for j_pre in range(12, j_bun_start):
                t = 9 - j_pre; s = u[19 - j_pre]; win = [u[i] for i in range(-1, 19 - j_pre)]
                a, b = div[-3 - t: -1 - t]; sub = div[-1 - t:]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                if j_pre == 12 and "j12lin" in strat:
                    src12 = [a] + sub; tgt12 = [b] + win
                    pos12 = len(c.ops)
                    d12 = NW.fwd(c, src12, tgt12, s)
                    def undo_j12(src12=src12, tgt12=tgt12, s=s, d12=d12, b=b, u8=u8, um1=u[-1]):
                        c.flip(tgt12)
                        NW._xor_src(c, src12[0], tgt12[0]); NW._xor_lit(c, NW._lit(s), tgt12[0])
                        c1 = _compute_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), d12.get(1))
                        NW._xor_src(c, src12[1], tgt12[1]); c.cx(c1, tgt12[1])
                        c2 = _compute_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), d12.get(2))
                        c.xor(um1, u8, b, s); c.free_([um1])
                        NW.game_add(c, src12[2:], tgt12[2:], c2, {k - 2: m for k, m in d12.items() if k > 2}, len(c.free))
                        c.reclaim([um1]); c.xor(um1, u8, b, s)
                        _erase_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), c2)
                        _erase_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), c1)
                        c.flip(tgt12)
                    c.install(pos12, undo_j12)
                else:
                    plus(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            bundle_start = len(c.ops)
            debts2 = {}
            for j in range(j_bun_start, 18):
                t = 9 - j; s = u[19 - j]; win = [u[i] for i in range(-1, 19 - j)]
                a, b = div[-3 - t: -1 - t]; sub = div[-1 - t:]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            s18 = u[1]; x18, y18 = u[-1], u[0]; a18, b18 = div[6], div[7]
            if mu < 18:
                def do_j18(s18=s18, x18=x18, y18=y18, b18=b18):
                    c.xor(x18, ONE, s18); c.xor(y18, x18, b18); c.ccx(x18, b18, y18); c.xor(x18, ONE, s18)
            else:
                def do_j18(s18=s18, x18=x18, y18=y18, a18=a18, b18=b18):
                    i18 = len(c.ops); c.cx(a18, b18); h18 = c.and_compute(s18, b18); c.xor(h18, a18)
                    c.xor(x18, ONE, s18); undo18 = c.mirror(c.ops[i18:])
                    c.xor(y18, x18, h18); c.ccx(x18, h18, y18); c.ops.extend(undo18); c.free_([h18])
            do_j18()
            b_um1 = c.hmr(u[-1]); c.free_([u[-1]])

            def restore_div2(keep_js=keep_js, j_bun_start=j_bun_start, debts2=debts2, b_um1=b_um1, do_j18=do_j18):
                c.reclaim([u[-1]]); c.xor(u[-1], u8, v[0])
                kept = {}
                for j in range(12, 18):
                    pos = j - 10; a, b = div[pos - 2], div[pos - 1]; sj = u[19 - j]
                    if j in keep_js:
                        c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                        c.xor(u[-1], wj, div[pos]); kept[j] = wj
                    else:
                        c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
                c.z(u[-1], b_um1)
                do_j18()
                for j in range(17, j_bun_start - 1, -1):
                    t = 9 - j; s = u[19 - j]; win = [u[i] for i in range(-1, 19 - j)]
                    a, b = div[-3 - t: -1 - t]; sub = div[-1 - t:]; dj = debts2[j]
                    if j in kept:
                        wj = kept[j]
                        for w in win: c.xor(w, ONE, s)
                        c.flip(win)
                        if 1 in dj: c.z(wj, dj[1])
                        NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                        c.flip(win)
                        for w in win: c.xor(w, ONE, s)
                        c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)
                    else:
                        # Recompute w17 on the fly (1 free wire available -> plus on [a]+sub, [b]+win, s!)
                        for w in win: c.xor(w, ONE, s)
                        c.flip(win)
                        c.xor(s, a)
                        NW.game_add(c, [a] + sub, [b] + win, s, dj, len(c.free))
                        c.xor(s, a); c.cx(s, b)
                        c.flip(win)
                        for w in win: c.xor(w, ONE, s)
            c.install(bundle_start, restore_div2)
            c.flip(D[:-1])
            s = c.summary()[0]
            print(f"  {mode} {strat:22s}: fwd={s[3]:6.2f} rev={s[4]:6.2f} TOT={s[3]+s[4]:6.2f} T (peak={c.peak})", flush=True)


def check_c24_and_c1_thresholds():
    """Exact threshold / AND-gate analysis for L=6 C[2..4] (7b) and C[1] (10b)."""
    from synth_lift_l6_arith import make_hp_s1024_jt6
    hp = make_hp_s1024_jt6()
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1

    # Check EXACT 4-input/5-input/7-input Boolean structure of C[4], C[3], C[2] from (a5, c1, c0)!
    # Notice: for EACH (c1, c0) in {00, 01, 10, 11}, C2 is a MONOTONE STEP FUNCTION of 5-bit a5!
    # Check the exact threshold t_k(c1, c0) where C2 >= k (for k = 1, 2, 3, 4, 5, 6)!
    print("\n=== 2. EXACT MONOTONE THRESHOLDS OF C>>2 ON (a5, c1, c0) ===")
    ao5 = mo >> 7; an5 = mn >> 7
    tab = np.full(128, -1, dtype=np.int64)
    for k_arr in ((ao5 << 2) | (c1 << 1) | c0, (an5 << 2) | (c1 << 1) | c0):
        tab[k_arr] = C2
    for thresh in range(1, 7):
        ts = []
        for cc in range(4):
            # Find valid range [lo, hi] of threshold T such that a5 >= T iff tab[(a5<<2)|cc] >= thresh!
            lo = 0; hi = 32
            for a5 in range(32):
                v = tab[(a5 << 2) | cc]
                if v != -1:
                    if v < thresh: lo = max(lo, a5 + 1)
                    else: hi = min(hi, a5)
            ts.append((lo, hi))
        print(f"  C>>2 >= {thresh}: valid a5 thresholds [lo,hi] for c1c0=(00,01,10,11): {ts}")

    # Check EXACT monotone thresholds of C>>1 on (a7, c0, l5, l4)!!
    print("\n=== 3. EXACT MONOTONE THRESHOLDS OF C>>1 (Chi in 0..12) ON (a7, c0, l5, l4) ===")
    ao7 = mo >> 5; an7 = mn >> 5
    Chi = C >> 1
    # Pack 10-bit key = (a7 << 3) | (c0 << 2) | (l5 << 1) | l4 -> 1024 entries!
    t10 = np.full(1024, -1, dtype=np.int64)
    for k_arr in ((ao7 << 3) | (c0 << 2) | (l5 << 1) | l4, (an7 << 3) | (c0 << 2) | (l5 << 1) | l4):
        t10[k_arr] = Chi
    for thresh in range(1, 13):
        ts = []
        for cl in range(8):  # cl = 4*c0 + 2*l5 + l4 (0..7)
            lo = 0; hi = 128
            for a7 in range(128):
                v = t10[(a7 << 3) | cl]
                if v != -1:
                    if v < thresh: lo = max(lo, a7 + 1)
                    else: hi = min(hi, a7)
            ts.append((lo, hi))
        # Check if ONE single shift `a7 + shift(cl)` fits ALL 8 cl values with constant threshold T_k!!
        # Wait: shift(cl) = round(-coeff * cl) -> check span of (lo_0 - hi_7) etc.!
        print(f"  Chi >= {thresh:2d}: {[f'{lo}..{hi}' for lo,hi in ts]}")


if __name__ == "__main__":
    bench_div2_c6_opt()
    check_c24_and_c1_thresholds()
