# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(36) DIV2_coarse taking 19-bit signed D in-place (m=7, rows=18 -> 19-bit signed P).

Supports:
  - j10_mode='s' or '1ms' (0-T centering at j=10!)
  - mode='dm1'   : Telescoping virtual u[-1] for j=12..18 (230.00 T)
  - mode='m15'   : mux j=12..15, free u[-1] after j=15, dm1 j=16..18 (~239-240 T!)
  - mode='m16'   : mux j=12..16, free u[-1] after j=16, dm1 j=17..18 (~241-242 T!)
  - mode='m17'   : mux j=12..17, dm1 j=18 (243.50 T)
  - mode='m18'   : full mux j=12..18 (245.50 T)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36_LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, SKIP, SKIP / "vendor", Q36_LIN):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from front import _compute_s_carry, _erase_s_carry
from div1_lin import _compute_dm1_cout, _erase_dm1_cout
from div1_coarse import _row_1ms


def div2_coarse(c, D, v, mode="m18", j10_mode="1ms"):
    """Emit DIV2 taking 19-bit signed D (LSB..MSB) -> 19-bit signed P (LSB..MSB).
    Entry: 30 live wires (D:19, v:7, F:4) -> 6 free wires (or 7 if F saturated).
    """
    assert len(D) == 19 and len(v) == 7
    assert mode in ("dm1", "m15", "m16", "m17", "m18") and j10_mode in ("s", "1ms")
    c.tag("DIV2")
    u = dict(enumerate(D))  # u[0..18]
    div = [ONE] + list(v) + [ONE]  # [1, v0..v6, 1]

    # j = 1..11 (t = 8..-2)
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        if j <= 9:
            row(c, s, div[lo - t :], win, None)
        elif j == 10:
            if j10_mode == "s":
                row(c, s, div[1:], win, s)
            else:
                _row_1ms(c, s, div[1:], win)
        else:
            row(c, s, div[2:], win, v[0])

    u8 = u[8]  # z[11]

    if mode == "dm1":
        for j in range(12, 18):
            sj = u[19 - j]
            tgt = [u[i] for i in range(0, 19 - j)]
            c_in = div[j - 11]; a_lo = div[j - 10]; src_hi = div[j - 9:] + [None]
            pos_j = len(c.ops)
            w_c = _compute_dm1_cout(c, sj, u8, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            dj = NW.fwd(c, src_hi, tgt, w_c)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, u8, c_in, a_lo, w_c)

            def undo_dm1_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                wr = _compute_dm1_cout(c, sj, u8, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                c.flip(tgt)
                NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                c.flip(tgt)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, u8, c_in, a_lo, wr)

            c.install(pos_j, undo_dm1_j)

        s18 = u[1]
        c.cx(v[6], u[0])
        c.cx(u8, s18); c.x(s18); c.x(v[6])
        c.ccx(s18, v[6], u[0])
        c.x(v[6]); c.x(s18); c.cx(u8, s18)

    else:
        mu = int(mode[1:])  # 15, 16, 17, or 18
        u[-1] = c.alloc()[0]
        c.xor(u[-1], u8, v[0])

        # For j in 12..17:
        #   if j <= mu: mux (uses physical u[-1] + a, b mux)
        #   if j > mu:  dm1 using PHYSICAL u[-1] (NO mux! cin = b = div[j-11] directly!)
        # Wait: CHECK phase1_deep.div2_lin_tuned for j > mux_upto when F2 == 1!
        # Let's match phase1_deep.py EXACTLY:
        #   In phase1_deep.py, when F2 == 1 and j > mux_upto:
        #   p = -1, cin = dig_d(-2) = div[j-11] (i.e. NO mux, still updates u[-1]!)
        #   Let's emit j=12 unbundled (or j<=min_keep unbundled), and bundle keep_js + j=18 + erase(u[-1])!
        # Keep up to len(c.free)-1 mux wires if j=17 is kept (L=1 needs 1 wire), else len(c.free)-2 (j<=16 needs 2 wires)!
        max_k = len(c.free) - (1 if mu >= 17 else 2)
        n_keep = min(5, max(1, max_k))
        # Which rows among 13..17 need mux? Only j <= mu!
        mux_js = [j for j in (17, 16, 15, 14, 13) if j <= mu]
        keep_js = mux_js[:n_keep]
        # Wait: bundle ALL rows from min(keep_js) to 18!
        j_bun_start = min(keep_js) if keep_js else 18

        # Emit j = 12 .. j_bun_start - 1 unbundled (with j=12 mid-adder linear free of u[-1]: -0.50 T at C=6!)
        for j_pre in range(12, j_bun_start):
            t = 9 - j_pre
            s = u[19 - j_pre]
            win = [u[i] for i in range(-1, 19 - j_pre)]
            a, b = div[-3 - t : -1 - t]
            sub = div[-1 - t :]
            for w in win: c.xor(w, ONE, s)
            c.xor(s, a)
            if j_pre == 12:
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
            t = 9 - j
            s = u[19 - j]
            win = [u[i] for i in range(-1, 19 - j)]
            a, b = div[-3 - t : -1 - t]
            sub = div[-1 - t :]
            if j <= mu:
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)
            else:
                # dm1 step (cin = b directly, NO mux!)
                for w in win: c.xor(w, ONE, s)
                debts2[j] = NW.fwd(c, sub, win, b)
                for w in win: c.xor(w, ONE, s)

        # j = 18
        s18 = u[1]
        x18, y18 = u[-1], u[0]
        a18, b18 = div[6], div[7]  # v[5], v[6]

        if mu < 18:
            def do_j18():
                c.xor(x18, ONE, s18)
                c.xor(y18, x18, b18)
                c.ccx(x18, b18, y18)
                c.xor(x18, ONE, s18)
        else:
            def do_j18():
                i18 = len(c.ops)
                c.cx(a18, b18)
                h18 = c.and_compute(s18, b18)
                c.xor(h18, a18)
                c.xor(x18, ONE, s18)
                undo18 = c.mirror(c.ops[i18:])
                c.xor(y18, x18, h18)
                c.ccx(x18, h18, y18)
                c.ops.extend(undo18)
                c.free_([h18])

        do_j18()
        b_um1 = c.hmr(u[-1])
        c.free_([u[-1]])

        def restore_div2():
            c.reclaim([u[-1]])
            c.xor(u[-1], u8, v[0])
            kept = {}
            for j in range(12, 18):
                pos = j - 10
                a, b = div[pos - 2], div[pos - 1]
                sj = u[19 - j]
                if j <= mu:
                    if j in keep_js:
                        c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                        c.xor(u[-1], wj, div[pos]); kept[j] = wj
                    else:
                        c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
                else:
                    # dm1 step: u[-1] ^= b ^ div[pos] (0 T!!)
                    c.xor(u[-1], b, div[pos])
            c.z(u[-1], b_um1)
            do_j18()
            for j in range(17, j_bun_start - 1, -1):
                t = 9 - j
                s = u[19 - j]
                win = [u[i] for i in range(-1, 19 - j)]
                a, b = div[-3 - t : -1 - t]
                sub = div[-1 - t :]
                dj = debts2[j]
                if j <= mu:
                    wj = kept[j]
                    for w in win: c.xor(w, ONE, s)
                    c.flip(win)
                    if 1 in dj: c.z(wj, dj[1])
                    NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                    c.flip(win)
                    for w in win: c.xor(w, ONE, s)
                    c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)
                else:
                    for w in win: c.xor(w, ONE, s)
                    c.flip(win)
                    NW.game_add(c, sub, win, b, dj, len(c.free))
                    c.flip(win)
                    for w in win: c.xor(w, ONE, s)

        c.install(bundle_start, restore_div2)

    # P[18] = z[1] = u[18], P[17..0] = ~z[2..19] = ~u[17..0]
    c.flip(D[:-1])
    return list(D)


def self_test():
    import phase1_screen as ps
    import phase1_deep as pd
    rng = np.random.default_rng(20261231)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, ps.MAX_X + 1, 2000, dtype=np.int64),
    ])
    k, n, q, d, dl = ps.norm_root_m7(xs)
    D_in, w1 = pd.div1_lin_tuned(q, dl, 18, 5, "dm1", "1ms")
    assert not w1
    v_val = q - 128

    for C_in in (7, 6):
        print(f"\n--- DIV2_coarse with C_entry = {C_in} ---", flush=True)
        for mode in ("dm1", "m15", "m16", "m17", "m18"):
            c = Tape(36)
            c.reclaim(range(22, 36 - C_in))
            D_wires = list(range(19))
            v_wires = list(range(19, 26))
            P_wires = div2_coarse(c, D_wires, v_wires, mode=mode, j10_mode="1ms")
            assert len(P_wires) == 19 and c.peak <= 36 and len(c.free) == C_in
            s = c.summary()
            fwd_t, rev_t = s[0][3], s[0][4]

            m2 = "dm1" if mode == "dm1" else "mux"
            mu = 0 if mode == "dm1" else int(mode[1:])
            P_ref, w2 = pd.div2_lin_tuned(q, D_in, 19, 18, 1, m2, "1ms", mu)
            assert not w2
            undo = c.rev(c.ops)
            for seed in (11, 22, 33):
                sim = K.Sim(len(xs), 36, seed=seed)
                sim.set_word(D_wires, D_in & ((1 << 19) - 1))
                sim.set_word(v_wires, v_val)
                q0 = sim.q.copy()
                sim.run(c.ops)
                P_got = np.zeros(len(xs), dtype=np.int64)
                for bi, w in enumerate(P_wires):
                    P_got |= sim.q[w].astype(np.int64) << bi
                P_got = np.where(P_got >= (1 << 18), P_got - (1 << 19), P_got)
                assert np.array_equal(P_got, P_ref), f"DIV2 {mode} MISMATCH: max={np.max(np.abs(P_got-P_ref))}"
                sim.run(undo)
                assert np.array_equal(sim.q, q0) and not np.any(sim.sign)
            print(
                f"VERIFIED DIV2_coarse {mode:4s} 1ms (C={C_in}): peak={c.peak} | "
                f"fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOTAL={fwd_t+rev_t:6.2f} T (vs skip 243.00 -> {fwd_t+rev_t-243.00:+6.2f} T)",
                flush=True,
            )


if __name__ == "__main__":
    self_test()
