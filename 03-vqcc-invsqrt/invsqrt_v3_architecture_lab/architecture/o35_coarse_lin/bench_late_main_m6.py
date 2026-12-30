# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(35) + K.Sim benchmark of porting grid/late.py (delayed constant low U bits)
to Q = 35, m = 6 MAIN (BM_HEAD + BM + BM_TAIL) + r160-style tap rank audit on m = 6!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
O35END = ARCH / "o35_end"
O35MAIN = ARCH / "o35_main"
O35LIN = ARCH / "o35_lin_sub58"
SHORT = ARCH / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", O35END, O35MAIN, O35LIN, SHORT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K, row, plus
from head import init
from reduced import rotate, SPEC
from program import via, program
from formulae import frame16, frame15, frame14
import explore_short as E
import full_domain_verify as FD
from phase1_screen import SN0


def build_m6_main_late(delayed_bits=(), delayed_vals=(), taps=()):
    """Build Q = 35, m = 6 MAIN (BM_HEAD + BM + BM_TAIL) with `delayed_bits` in subset of {0, 1, 2}.
    Any wire in `delayed_bits` enters MAIN in |0> (clean!), is borrowed throughout BM_HEAD and
    BM[13 .. b+1], and is reclaimed & set to `delayed_vals[b]` right before BM row `t = b`!
    """
    delayed_map = dict(zip(delayed_bits, delayed_vals))
    c = Tape(35)
    c.reclaim(range(22, 32))  # 0..20 = U, 21..22 = r21..r22 (|0>), 23..28 = v, 29..31 = F_sat; free = 32, 33, 34
    r = list(range(23))
    v = list(range(23, 29))
    k = list(range(29, 32))
    src = [ONE] + v + [ONE]

    # Allocate z = 32 FIRST, then free delayed U bits so z stays 32 and r[b] stays in c.free!
    dirty3 = r[3:6]

    # --- BM_HEAD (with C_rev = 3 + len(delayed_bits)) ---
    tables = {17: frame16, 16: frame15, 15: frame14}
    z = c.alloc()[0]
    assert z == 32
    for b in delayed_bits:
        c.free_([r[b]])
    reg = r + [z]
    debts = {}
    c.owed = {15: c.bit(), 14: c.bit()}
    c.top_measure = c.bit()
    c.join_sign = c.bit()
    c.tag("BM_HEAD")
    i_head = len(c.ops)
    init(c, v, reg[1:])

    def frame(p, ins, flip=False):
        a = r[15]
        for x in r[16:]:
            c.cx(a, x)
        if flip:
            c.x(a)
        via(c, ins, a, p, dirty3, initial_zero=False)
        for x in r[16:]:
            c.cx(a, x)

    for t in (17, 16, 15):
        frame(tables[t], v[::-1][:4] + [z], t == 17)
        debts[t] = NW.fwd(c, src, reg[t:], None)
    c.x(z)
    frame(program("w23"), v[::-1][:5] + [z])
    c.x(z)
    for x in r[14:]:
        c.xor(x, ONE, z)
    debts[14] = NW.fwd(c, src, r[14:], None)
    for x in r[14:]:
        c.xor(x, ONE, z)

    def reverse_head():
        c.free_([z])
        pivot = r[14]

        def side():
            for x in r[15:22]:
                c.cx(pivot, x)
            c.z(pivot, c.top_measure)
            for x in (v[2], v[3], r[22]):
                c.cz(pivot, x, c.join_sign)

        side()
        c.x(r[22])
        via(c, v[::-1] + [r[22]], pivot, program("w22"), dirty3, initial_zero=False)
        c.x(r[22])
        side()
        c_rev = len(c.free)
        for t in range(14, 18):
            tgt = r[t:]
            debt = debts[t]
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debt, c_rev, last_debt=debt.get(len(tgt) - 1))
            c.flip(tgt)

            def cofactor():
                for x in r[15:22]:
                    c.cx(pivot, x)
                for b_m, m in c.owed.items():
                    if t >= b_m + 1:
                        c.z(pivot, m)

            cofactor()
            g = SPEC[t - 1]
            rotate(c, v[7 - g[1] :] + [r[22]], pivot, g)
            if t == 17:
                c.x(pivot)
            cofactor()
        q0 = len(c.ops)
        init(c, v, r[1:])
        restore = c.rev(c.ops[q0:])
        del c.ops[q0:]
        c.ops.extend(restore)
        c.reclaim([z])

    c.install(i_head, reverse_head)
    c.extra.append(z)

    # --- BM (14 rows t = 13..0) ---
    def tap(key):
        for name, i in taps:
            if key != name:
                continue
            if name == "const":
                c.x(r[0])
            else:
                c.cx((v if name == "v" else k if name == "k" else r)[i], r[0])

    c.tag("BM")
    if 0 not in delayed_map:
        for key in ("const", "v", "k", "input", "post14"):
            tap(key)
    for t in range(13, -1, -1):
        if t in delayed_map:
            c.reclaim([r[t]])
            if delayed_map[t]:
                c.x(r[t])
            if t == 0:
                # Can still apply t=0 taps right before row t=0 if r[0] was delayed!
                tap("t0")
        row(c, r[t + 9], src, r[t : t + 9])
        if t and 0 not in delayed_map:
            tap("post" + str(t))

    # --- BM_TAIL (6 rows j = 1..6) ---
    c.tag("BM_TAIL")
    for j in range(1, 7):
        s = r[9 - j]
        if j == 2:
            ref = s
        low = int(j == 6)
        win = r[low : 9 - j]
        sub = src[j + low :]
        for x in win:
            c.xor(x, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for x in win:
            c.xor(x, ONE, s)

    return c, z


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    xs = np.concatenate([np.arange(1, 300, dtype=np.int64), rng.integers(1, 3133453, 1500, dtype=np.int64)])
    k, n, q, dl = FD.norm_root_full_m(xs, 6, small_n=SN0)
    v = q - 64
    c0 = (2 * q + 1) << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = np.clip(
        np.rint((1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)).astype(np.int64),
        -(1 << 20) + 16,
        (1 << 20) - 16,
    )

    import endpoint
    print("=== AUDITING & K.Sim-VERIFYING grid/late.py PORTED TO Q = 35, m = 6 MAIN ===", flush=True)
    configs = [
        ("baseline (no delay, C=3)", (), ()),
        ("delay U[0]=1 (C=4, 13 BM rows)", (0,), (1,)),
        ("delay U[1]=1 (C=4, 12 BM rows, U[0] LIVE!)", (1,), (1,)),
        ("delay U[2]=1 (C=4, 11 BM rows, U[0..1] LIVE!)", (2,), (1,)),
        ("delay U[0,1]=(0,1) (C=5, 12 BM rows)", (0, 1), (0, 1)),
        ("delay U[1,2]=(0,1) (C=5, 11 BM rows, U[0] LIVE!)", (1, 2), (0, 1)),
        ("delay U[0,1,2]=(0,0,1) (C=6, 11 BM rows)", (0, 1, 2), (0, 0, 1)),
    ]
    base_tot = None
    for name, dbits, dvals in configs:
        c, z_w = build_m6_main_late(dbits, dvals)
        undo = c.rev(c.ops)
        parts = c.summary()
        head_t = sum(a + b for nm, _, _, a, b in parts if nm == "BM_HEAD")
        bm_t = sum(a + b for nm, _, _, a, b in parts if nm == "BM")
        tail_t = sum(a + b for nm, _, _, a, b in parts if nm == "BM_TAIL")
        tot_t = head_t + bm_t + tail_t
        if base_tot is None:
            base_tot = tot_t

        # Add endpoint.recode + restore + undo to verify full sign-clean roundtrip!
        v_w = list(range(23, 29))
        reg = list(range(23)) + [z_w]
        c.extra = []
        n_fwd = len(c.ops)
        word, restore = endpoint.recode(c, [None] + v_w, reg)
        n_mid = len(c.ops)
        restore()
        c.ops.extend(undo)

        U_log = U_exact.copy()
        for b, val in zip(dbits, dvals):
            U_log = (U_log & ~(1 << b)) | (val << b)
        U_in = U_log.copy()
        for b in dbits:
            U_in &= ~(1 << b)

        y_ref, res_ref = E.main_m(q, U_log, 6)
        for seed in (1, 2, 3):
            sim = K.Sim(len(xs), 35, seed=seed)
            sim.set_word(range(21), U_in & ((1 << 21) - 1))
            sim.set_word(range(23, 29), v)
            sim.set_word(range(29, 32), np.minimum(k, 7))
            q0 = sim.q.copy()
            sim.run(c.ops[:n_mid])
            y_got = sim.get_word(word) | (1 << 25)
            r_got = sim.get_word([0, 1])
            assert np.array_equal(y_got, y_ref), f"{name}: y mismatch!"
            assert np.array_equal(r_got, res_ref & 3), f"{name}: r mismatch!"
            sim.run(c.ops[n_mid:])
            assert np.array_equal(sim.q, q0) and not np.any(sim.sign), f"{name}: reverse mismatch! signs={int(sim.sign.sum())}"

        print(
            f"  PASS {name:48s} | peak={c.peak} | HEAD={head_t:5.2f} BM={bm_t:6.2f} TAIL={tail_t:5.2f} | "
            f"TOT={tot_t:6.2f} T (delta={tot_t - base_tot:+6.2f} T)",
            flush=True,
        )

    print(f"\nDone in {time.time()-t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
