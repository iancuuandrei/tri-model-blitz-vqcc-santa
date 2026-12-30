# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(36) DIV2 variants taking 19-bit signed D directly in-place (m=7, rows=18 -> 19-bit signed P).

Supports (verified on Tape(36) + K.Sim at both C_entry=7 [pre-DIV2 FOLD_K] and C_entry=6 [post-DIV2 FOLD_K]):
  - mode='dm1'   : Telescoping wire-elimination of u[-1] (0.00 T DIV2_LOW! C7: 230.00 T, C6: 235.00 T)
  - mode='mux17' : j=18 dm1, bundled j=13..17 + u[-1] erase (C7: 243.50 T, C6: 250.50 T)
  - mode='mux18' : full mux j=12..18, bundled j=13..18 + u[-1] erase (C7: 245.50 T, C6: 252.50 T)
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from div1_lin import _compute_dm1_cout, _erase_dm1_cout


def div2_from_D19(c, D, v, mode="dm1"):
    """Emit DIV2 taking 19-bit signed D (LSB..MSB) and returning 19-bit signed P (LSB..MSB).
    Live at entry: 19 (D) + 7 (v) + 3 (F) = 29 wires -> 7 free wires!
    """
    assert len(D) == 19 and len(v) == 7 and mode in ("dm1", "mux17", "mux18")
    c.tag("DIV2")
    u = dict(enumerate(D))  # u[0..18], u[18] = z[1]
    div = [ONE] + list(v) + [ONE]  # 9 bits: [1, v0..v6, 1]

    # j = 1..11 (t = 8..-2): all L <= 7 in C = 7 -> 0 ghosts!
    # j = 1..9: 16.00 T each (144.00 T); j = 10: 16.00 T; j = 11: 14.00 T -> 174.00 T
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        if j <= 9:
            cin = None
        elif j == 10:
            cin = s
        else:
            cin = v[0]
        row(c, s, div[lo - t :], win, cin)

    u8 = u[8]  # z[11]

    if mode == "dm1":
        # j = 12..17 (virtual u[-1] = u[8] ^ v[j-12], ZERO physical u[-1], 0.00 T DIV2_LOW!)
        for j in range(12, 18):
            sj = u[19 - j]
            tgt = [u[i] for i in range(0, 19 - j)]  # len 7, 6, 5, 4, 3, 2
            c_in = div[j - 11]   # v[0]..v[5]
            a_lo = div[j - 10]   # v[1]..v[6]
            src_hi = div[j - 9:] + [None]
            pos_j = len(c.ops)
            w_c = _compute_dm1_cout(c, sj, u8, c_in, a_lo)
            for z in tgt:
                c.xor(z, ONE, sj)
            dj = NW.fwd(c, src_hi, tgt, w_c)
            for z in tgt:
                c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, u8, c_in, a_lo, w_c)

            def undo_dm1_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                wr = _compute_dm1_cout(c, sj, u8, c_in, a_lo)
                for z in tgt:
                    c.xor(z, ONE, sj)
                c.flip(tgt)
                NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                c.flip(tgt)
                for z in tgt:
                    c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, u8, c_in, a_lo, wr)

            c.install(pos_j, undo_dm1_j)

        # j = 18 (virtual u[-1], 1-bit update on u[0] -> 1 CCX = 2.00 T!)
        # Bit -1 has a_lo = div[8] = ONE, c_in = div[7] = v[6]; bit 0 has src = None!
        # u[0] ^= c_out(18) = v[6] ^ ((1 ^ s18 ^ u8) & (1 ^ v[6]))
        s18 = u[1]
        c.cx(v[6], u[0])
        c.cx(u8, s18); c.x(s18); c.x(v[6])
        c.ccx(s18, v[6], u[0])
        c.x(v[6]); c.x(s18); c.cx(u8, s18)

    else:
        # mux17 or mux18: physical u[-1] = u[8] ^ v[0], bundled j=13..18 + erase(u[-1])!
        u[-1] = c.alloc()[0]
        c.xor(u[-1], u8, v[0])
        # After allocating u[-1], we have len(c.free) wires; leave >= 1 wire for j=17 game_add!
        # C_entry=7 -> 6 free -> keep 5 ([17,16,15,14,13]); C_entry=6 -> 5 free -> keep 4 ([17,16,15,14])!
        n_keep = min(5, max(1, len(c.free) - 1))
        keep_js = [17, 16, 15, 14, 13][:n_keep]
        unkept_js = [j for j in (13, 14, 15, 16, 17) if j not in keep_js]

        # j = 12 (and any unkept j < min(keep_js)) emitted UNBUNDLED before bundle_start!
        for j_pre in [12] + unkept_js:
            t = 9 - j_pre
            s = u[19 - j_pre]
            win = [u[i] for i in range(-1, 19 - j_pre)]
            a, b = div[-3 - t : -1 - t]
            sub = div[-1 - t :]
            for w in win: c.xor(w, ONE, s)
            c.xor(s, a)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a); c.cx(s, b)
            for w in win: c.xor(w, ONE, s)

        bundle_start = len(c.ops)
        debts2 = {}
        for j in reversed(keep_js):
            t = 9 - j
            s = u[19 - j]
            win = [u[i] for i in range(-1, 19 - j)]
            a, b = div[-3 - t : -1 - t]
            sub = div[-1 - t :]
            for w in win: c.xor(w, ONE, s)
            c.xor(s, a)
            debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s)
            c.xor(s, a); c.cx(s, b)
            for w in win: c.xor(w, ONE, s)

        # j = 18
        s18 = u[1]
        x18, y18 = u[-1], u[0]
        a18, b18 = div[6], div[7]  # v[5], v[6]

        if mode == "mux17":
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
                if j in keep_js:
                    c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                    c.xor(u[-1], wj, div[pos]); kept[j] = wj
                else:
                    c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
            c.z(u[-1], b_um1)
            do_j18()
            for j in keep_js:
                t = 9 - j
                s = u[19 - j]
                win = [u[i] for i in range(-1, 19 - j)]
                a, b = div[-3 - t : -1 - t]
                sub = div[-1 - t :]
                wj = kept[j]; dj = debts2[j]
                for w in win: c.xor(w, ONE, s)
                c.flip(win)
                if 1 in dj: c.z(wj, dj[1])
                NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                c.flip(win)
                for w in win: c.xor(w, ONE, s)
                c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

        c.install(bundle_start, restore_div2)

    # P[18] = z[1] = u[18], P[17..0] = ~z[2..19] = ~u[17..0] -> flip D[:-1] = u[0..17]!
    c.flip(D[:-1])
    return list(D)


def self_test():
    from screen_front import norm_root_m7_full, div1_lin_m7, div2_m7_from_D19
    rng = np.random.default_rng(2027)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, 3133453, 2000, dtype=np.int64),
    ])
    k, q, dl = norm_root_m7_full(xs)
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    _, D_raw, w1 = div1_lin_m7(q, dl, F1=5, rows=18, mux_upto=0)
    assert not w1
    D_in = D_raw ^ code_xor
    v_val = q - 128

    for C_entry in (7, 6):
        for mode, mu in [("dm1", 0), ("mux17", 17), ("mux18", 18)]:
            c = Tape(36)
            # C_entry=7 -> 29 live (D19+v7+F3), C_entry=6 -> 30 live (D19+v7+F4, post-DIV2 FOLD_K)!
            c.reclaim(range(22, 36 - C_entry))
            D_wires = list(range(19))
            v_wires = list(range(19, 26))
            P_wires = div2_from_D19(c, D_wires, v_wires, mode=mode)
            assert len(P_wires) == 19 and c.peak <= 36 and len(c.free) == C_entry
            s = c.summary()
            fwd_t, rev_t = s[0][3], s[0][4]

            _, P_ref, w2 = div2_m7_from_D19(q, D_in, F2=1, mux_upto=mu)
            assert not w2
            undo = c.rev(c.ops)
            for seed in (1, 2, 3):
                sim = K.Sim(len(xs), 36, seed=seed)
                sim.set_word(D_wires, D_in & ((1 << 19) - 1))
                sim.set_word(v_wires, v_val)
                start_q = sim.q.copy()
                sim.run(c.ops)
                P_got = np.zeros(len(xs), dtype=np.int64)
                for bi, w in enumerate(P_wires):
                    P_got |= sim.q[w].astype(np.int64) << bi
                P_got = np.where(P_got >= (1 << 18), P_got - (1 << 19), P_got)
                assert np.array_equal(P_got, P_ref), f"DIV2 {mode}@C{C_entry} MISMATCH: max={np.max(np.abs(P_got-P_ref))}"
                sim.run(undo)
                assert np.array_equal(sim.q, start_q), f"DIV2 {mode}@C{C_entry} state not restored!"
                assert not np.any(sim.sign), f"DIV2 {mode}@C{C_entry} residual signs: {np.sum(sim.sign)}"
            print(
                f"VERIFIED DIV2 {mode:5s}@C{C_entry}: peak={c.peak}, fwd={fwd_t:6.2f}, rev={rev_t:6.2f}, "
                f"TOTAL={fwd_t+rev_t:6.2f} T (vs skip 243.00 T -> {fwd_t+rev_t-243.00:+6.2f} T!) [3 seeds x {len(xs)} PASS]",
                flush=True,
            )


if __name__ == "__main__":
    self_test()
